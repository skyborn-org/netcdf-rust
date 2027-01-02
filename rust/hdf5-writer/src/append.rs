//! Incremental HDF5 updater supporting superblock v2/v3 mutations, read-only
//! superblock v0/v1 metadata inspection, bounded-batch compression, coalescing
//! free-space reuse, superblock v3 consistency flags, OCHK continuation edits,
//! attribute CRUD, and `hdf5-reader` parser reuse for v1/v2 metadata, SOHM, and
//! layout v4/v5 chunk indexes.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use hdf5_core::{
    jenkins_lookup3, ChunkIndexing, DataLayout, DataspaceType, Datatype, FillTime,
    FilterDescription, ReferenceType, StringSize, VarLenKind, UNLIMITED,
};
pub use hdf5_core::{
    SB_CONSISTENCY_DIRTY_MASK, SB_CONSISTENCY_SWMR_WRITE_ACCESS, SB_CONSISTENCY_WRITE_ACCESS,
};
use hdf5_reader::io::Cursor as HdfCursor;
use hdf5_reader::messages::{
    attribute as reader_attr, dataspace as reader_ds, datatype as reader_dt,
    fill_value as reader_fv, filter_pipeline as reader_fp, layout as reader_layout,
    link as reader_link, shared as reader_shared,
};
use hdf5_reader::storage::{BytesStorage, DynStorage, RangeRequestStorage};
use hdf5_reader::superblock::Superblock;
use hdf5_reader::{Hdf5File, OpenOptions as ReaderOpenOptions};
use io_guard::{FileLockingMode, WriterGuards};

use crate::btree_v1_mut::{apply_sibling_patches, BTreeV1Mutator};
use crate::filters::{
    encode_chunks_batched, reverse_write_filters, CompressionBatchConfig, DeflateProfile,
};
use crate::free_space::{FreeSpaceConfig, FreeSpaceList};
use crate::streaming::{fill_slice_in_place, make_fill_buffer, StreamingDatasetDef};
use crate::{
    align_u64, checked_add_u64, checked_mul_u64, checked_usize, copy_chunk_rows,
    datatype_element_size, encode_attribute_message, encode_btree_v1_chunk_index_abs,
    encode_committed_datatype_header, encode_dataset_header_raw_with_committed, encode_global_heap,
    encode_superblock_with_version, expected_data_len, increment_row_major_index, pad_sink_to,
    parent_path, path_basename, plan_attribute_list, row_major_strides,
    validate_writer_filters_raw, AllocTime, AttributeBuilder, ChunkLocation, GlobalHeapObjectPlan,
    HeaderMessage, HeapLayout, PlannedLayout, MSG_ATTRIBUTE_INFO, MSG_FLAG_SHARED,
    SUPERBLOCK_V2_SIZE, UNDEFINED_ADDRESS,
};
use crate::{Error, Result};

const MSG_NIL: u8 = 0x00;
const MSG_DATASPACE: u8 = 0x01;
const MSG_LINK_INFO: u8 = 0x02;
const MSG_DATATYPE: u8 = 0x03;
const MSG_FILL_VALUE_OLD: u8 = 0x04;
const MSG_FILL_VALUE: u8 = 0x05;
const MSG_LINK: u8 = 0x06;
const MSG_DATA_LAYOUT: u8 = 0x08;
const MSG_FILTER_PIPELINE: u8 = 0x0b;
const MSG_ATTRIBUTE: u8 = 0x0c;
const MSG_CONTINUATION: u8 = 0x10;
const MSG_SHARED_MSG_TABLE: u8 = 0x0f;

/// Default maximum file byte size snapshotted into memory when a generic
/// non-`File` sink needs `hdf5-reader` storage access for superblock v0/v1,
/// SOHM, or layout v4/v5 index discovery.
pub const DEFAULT_MAX_READER_SNAPSHOT_BYTES: u64 = 64 * 1024 * 1024;

/// Default v1 B-tree indexed-storage `K` parameter for superblock v2/v3 files.
const BTREE_V1_DEFAULT_K: usize = 32;
const BTREE_V1_MAX_CHILDREN: usize = BTREE_V1_DEFAULT_K * 2;
const MAX_HEADER_CHUNKS: usize = 256;
const MAX_BTREE_NODES: usize = 1_000_000;
const MAX_SUPERBLOCK_PROBE_BYTES: usize = 256;

/// Configuration options for [`Hdf5Appender`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppenderOptions {
    /// Permit opening files whose superblock consistency flags have bit `0x01`
    /// or `0x04` set (for inspection or recovery).
    pub allow_dirty_consistency_flags: bool,
    /// Toggle superblock v3 `consistency_flags` bit `0x01` around mutations,
    /// clearing it after metadata updates succeed.
    pub toggle_consistency_flags: bool,
    /// Flush (and call `sync_all` when opened via
    /// [`Hdf5Appender::open_file_with_options`]) around consistency-flag
    /// transitions.
    pub sync_on_mutation: bool,
    /// Bounded-window chunk compression settings for `write_slab`.
    pub batch_config: CompressionBatchConfig,
    /// Coalescing free-space interval reuse settings.
    pub free_space: FreeSpaceConfig,
    /// Maximum byte size snapshotted in memory if a generic `Read + Write + Seek`
    /// stream requires `hdf5-reader` storage access (v0/v1, SOHM, or v4/v5
    /// indexed layouts). Ignored when opened via `open_file_with_options` or
    /// `open_with_storage`.
    pub max_reader_snapshot_bytes: u64,
    /// Optional archival profile enforcing Superblock v2, v1 B-tree chunking,
    /// and standard archival filters on incremental edits.
    pub archival_profile: Option<crate::ArchivalProfile>,
    /// Verify superblock, object-header, and Fletcher-32 checksums on [`Hdf5Appender::finish_verified`].
    pub verify_on_close: bool,
    /// Default [`DeflateProfile`] governing `FILTER_DEFLATE` encoding effort.
    pub deflate_profile: DeflateProfile,
}

impl Default for AppenderOptions {
    fn default() -> Self {
        Self {
            allow_dirty_consistency_flags: false,
            toggle_consistency_flags: true,
            sync_on_mutation: false,
            batch_config: CompressionBatchConfig::default(),
            free_space: FreeSpaceConfig::default(),
            max_reader_snapshot_bytes: DEFAULT_MAX_READER_SNAPSHOT_BYTES,
            archival_profile: None,
            verify_on_close: false,
            deflate_profile: DeflateProfile::Balanced,
        }
    }
}

/// Parsed metadata for an existing attribute stored inside an `OHDR` or SOHM.
#[derive(Debug, Clone)]
pub struct ExistingAttribute {
    pub name: String,
    pub datatype: Datatype,
    pub shape: Vec<u64>,
    pub raw_data: Vec<u8>,
}

/// Parsed metadata for an existing dataset discovered by [`Hdf5Appender`].
#[derive(Debug, Clone)]
pub struct ExistingDatasetInfo {
    pub path: String,
    pub address: u64,
    pub datatype: Datatype,
    pub element_size: usize,
    pub shape: Vec<u64>,
    pub max_shape: Option<Vec<u64>>,
    pub chunk_shape: Option<Vec<u64>>,
    pub filters: Vec<FilterDescription>,
    pub fill_value: Option<Vec<u8>>,
    pub fill_time: FillTime,
    pub attributes: Vec<ExistingAttribute>,
}

impl ExistingDatasetInfo {
    pub fn is_unlimited_dim(&self, dim: usize) -> bool {
        self.max_shape
            .as_ref()
            .and_then(|m| m.get(dim))
            .is_some_and(|&v| v == UNLIMITED)
    }

    pub fn attribute(&self, name: &str) -> Option<&ExistingAttribute> {
        self.attributes.iter().find(|a| a.name == name)
    }
}

#[derive(Debug, Clone)]
struct ParsedSuperblock {
    version: u8,
    consistency_flags: u8,
    base_address: u64,
    extension_addr: u64,
    eof_address: u64,
    root_address: u64,
}

#[derive(Debug, Clone)]
struct ParsedMessage {
    type_id: u8,
    flags: u8,
    creation_order: Option<u16>,
    payload: Vec<u8>,
    chunk_index: usize,
    msg_offset: u64,
    msg_total_len: usize,
    payload_offset: u64,
}

#[derive(Debug, Clone)]
struct ParsedHeaderChunk {
    address: u64,
    header_body_len: usize,
    body_start: u64,
    body_len: usize,
    is_ochk: bool,
    parent_cont_payload_offset: Option<u64>,
    continuation_count: usize,
}

#[derive(Debug, Clone)]
struct ParsedHeader {
    address: u64,
    track_order: bool,
    chunks: Vec<ParsedHeaderChunk>,
    messages: Vec<ParsedMessage>,
}

#[derive(Debug, Clone)]
struct ParsedLink {
    name: String,
    target_address: u64,
    target_address_offset: u64,
}

#[derive(Debug, Clone)]
struct ParsedGroup {
    address: u64,
    links: Vec<ParsedLink>,
    attributes: Vec<ExistingAttribute>,
    header: Option<ParsedHeader>,
}

#[derive(Debug, Clone)]
enum LayoutKind {
    Compact,
    Contiguous {
        address: u64,
    },
    V3BTree {
        btree_address: u64,
        btree_address_offset: u64,
    },
    V4SingleChunk {
        address: u64,
        address_offset: u64,
        filtered_size_offset: Option<u64>,
        filter_mask_offset: Option<u64>,
        chunk_size_len: u8,
        filtered_size: u64,
        filter_mask: u32,
    },
    V4Implicit {
        base_address: u64,
    },
    V4FixedArray {
        address: u64,
        address_offset: u64,
        chunk_size_len: u8,
    },
    V4ExtensibleArray,
    V4BTreeV2,
    ReadOnly,
}

#[derive(Debug, Clone)]
struct ParsedDatasetLayout {
    chunk_shape: Option<Vec<u64>>,
    kind: LayoutKind,
    dataspace_shape_offset: Option<u64>,
}

#[derive(Debug, Clone)]
struct DatasetEntry {
    info: ExistingDatasetInfo,
    layout: ParsedDatasetLayout,
    header: Option<ParsedHeader>,
}

pub(crate) struct BaseOffsetStream<F> {
    pub(crate) inner: F,
    pub(crate) base_address: u64,
}

impl<F: Read> Read for BaseOffsetStream<F> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl<F: Write> Write for BaseOffsetStream<F> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl<F: Seek> Seek for BaseOffsetStream<F> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        if self.base_address == 0 {
            return self.inner.seek(pos);
        }
        let translated = match pos {
            SeekFrom::Start(offset) => {
                let target = self.base_address.checked_add(offset).ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "userblock seek overflow")
                })?;
                SeekFrom::Start(target)
            }
            other => other,
        };
        let abs = self.inner.seek(translated)?;
        Ok(abs.saturating_sub(self.base_address))
    }
}

struct ReaderState<F: Read + Seek> {
    reader: Option<Hdf5File>,
    storage: Option<DynStorage>,
    max_snapshot_bytes: u64,
    reopen_storage: Option<fn(&F) -> Result<DynStorage>>,
}

impl<F: Read + Seek> ReaderState<F> {
    fn invalidate(&mut self) {
        self.reader = None;
        self.storage = None;
    }

    fn ensure_storage(
        &mut self,
        file: &mut BaseOffsetStream<F>,
        file_len: u64,
    ) -> Result<DynStorage> {
        if let Some(st) = self.storage.as_ref() {
            return Ok(st.clone());
        }
        let st = match self.reopen_storage {
            Some(reopen) => reopen(&file.inner)?,
            None => ensure_reader_storage(file, file_len, None, self.max_snapshot_bytes, None)?,
        };
        self.storage = Some(st.clone());
        Ok(st)
    }

    fn ensure_loaded(&mut self, file: &mut BaseOffsetStream<F>, file_len: u64) -> Result<()> {
        if self.reader.is_none() {
            let st = self.ensure_storage(file, file_len)?;
            let r = Hdf5File::from_storage_lazy(st, ReaderOpenOptions::default())
                .map_err(reader_err)?;
            self.reader = Some(r);
        }
        Ok(())
    }

    fn ensure_for_header(
        &mut self,
        file: &mut BaseOffsetStream<F>,
        file_len: u64,
        header: &ParsedHeader,
    ) -> Result<()> {
        if header
            .messages
            .iter()
            .any(|m| (m.flags & MSG_FLAG_SHARED) != 0)
        {
            self.ensure_loaded(file, file_len)?;
        }
        Ok(())
    }
}

enum AttributeUpsertPlan {
    InPlace {
        msg_offset: u64,
        msg_total_len: usize,
        chunk_index: usize,
        creation_order: Option<u16>,
        rem: usize,
        next_attr_info_ci: Option<(u64, u16)>,
    },
    ReplaceSoloOchk {
        chunk_address: u64,
        chunk_old_span: u64,
        parent_cont_payload_offset: u64,
        creation_order: Option<u16>,
    },
    NewOchk {
        target_chunk_index: usize,
        kept_prefix_raw: Vec<u8>,
        evicted_prefix: Vec<RawHeaderMessage>,
        creation_order: Option<u16>,
        extra_nil_prev: Option<(u64, usize, usize)>,
        next_attr_info_ci: Option<(u64, u16)>,
    },
}

/// Build an unleased positional reader over a cloned handle of the appender's
/// own file so `Hdf5Appender` never self-conflicts with its exclusive
/// `io-guard` writer lease while keeping external cross-handle isolation intact.
fn clone_file_storage(file: &File) -> Result<DynStorage> {
    let len = file.metadata()?.len();
    let reader_file = file.try_clone()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        Ok(Arc::new(RangeRequestStorage::new(
            len,
            move |offset, count| {
                let mut buf = vec![0u8; count];
                reader_file.read_exact_at(&mut buf, offset)?;
                Ok(buf)
            },
        )))
    }
    #[cfg(not(unix))]
    {
        let guarded = std::sync::Mutex::new(reader_file);
        Ok(Arc::new(RangeRequestStorage::new(
            len,
            move |offset, count| {
                let mut f = guarded.lock().map_err(|_| {
                    hdf5_reader::error::Error::Io(std::io::Error::other(
                        "appender reader lock poisoned",
                    ))
                })?;
                let saved = f.stream_position()?;
                let mut buf = vec![0u8; count];
                let res = f
                    .seek(SeekFrom::Start(offset))
                    .and_then(|_| f.read_exact(&mut buf));
                let _ = f.seek(SeekFrom::Start(saved));
                res?;
                Ok(buf)
            },
        )))
    }
}

/// Active global heap (`GCOL`) collection with remaining free space that can
/// accept additional small objects (e.g. `DIMENSION_LIST` or vlen string
/// attribute entries) without allocating a fresh 4 KiB collection per call.
#[derive(Debug, Clone, Copy)]
struct ActiveGlobalHeap {
    address: u64,
    collection_size: u64,
    used_bytes: u64,
    object_count: u16,
}

struct WrittenGlobalHeap {
    address: u64,
    collection_offsets: Vec<u64>,
    index_offset: u16,
}

impl WrittenGlobalHeap {
    fn layout(&self) -> HeapLayout<'_> {
        HeapLayout {
            address: self.address,
            collection_offsets: &self.collection_offsets,
            index_offset: self.index_offset,
        }
    }
}

#[derive(Debug, Clone)]
struct CommittedDatatypeEntry {
    address: u64,
    datatype: Datatype,
}

/// Incremental updater over an existing HDF5 superblock v2/v3 file (with
/// read-only metadata discovery for superblock v0/v1 files).
pub struct Hdf5Appender<F: Read + Write + Seek> {
    file: BaseOffsetStream<F>,
    sb: ParsedSuperblock,
    groups: BTreeMap<String, ParsedGroup>,
    datasets: BTreeMap<String, DatasetEntry>,
    committed_datatypes: BTreeMap<String, CommittedDatatypeEntry>,
    eof: u64,
    guards: Option<WriterGuards>,
    options: AppenderOptions,
    free_space: FreeSpaceList,
    session_allocs: BTreeMap<u64, u64>,
    sync_fn: Option<fn(&mut F) -> std::io::Result<()>>,
    read_only_reason: Option<String>,
    mutation_failed: bool,
    swmr_active: bool,
    swmr_deferred_frees: Vec<(u64, u64)>,
    reader_state: ReaderState<F>,
    dataset_deflate_profiles: BTreeMap<String, DeflateProfile>,
    active_global_heap: Option<ActiveGlobalHeap>,
}

impl Hdf5Appender<File> {
    fn open_path_internal(
        path: &Path,
        locking: Option<FileLockingMode>,
        options: AppenderOptions,
    ) -> Result<Self> {
        let (file, guards) = io_guard::open_writer_for_append(path, locking)?;
        Self::open_file_guarded(file, options, Some(guards))
    }

    /// Open an existing HDF5 v2/v3 file path for incremental updates with
    /// exclusive in-process reader/writer isolation. Respects
    /// `HDF5_USE_FILE_LOCKING` (defaults to lockless `None`).
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_path_internal(path.as_ref(), None, AppenderOptions::default())
    }

    /// Open an existing HDF5 v2/v3 file path with custom [`AppenderOptions`]
    /// and exclusive in-process reader/writer isolation. Respects
    /// `HDF5_USE_FILE_LOCKING` (defaults to lockless `None`).
    pub fn open_path_with_options(
        path: impl AsRef<Path>,
        options: AppenderOptions,
    ) -> Result<Self> {
        Self::open_path_internal(path.as_ref(), None, options)
    }

    /// Open an existing HDF5 v2/v3 file path with an explicit advisory lock mode.
    pub fn open_path_with_locking(
        path: impl AsRef<Path>,
        locking: FileLockingMode,
    ) -> Result<Self> {
        Self::open_path_internal(path.as_ref(), Some(locking), AppenderOptions::default())
    }

    /// Adopt an already-opened read-write [`File`] with exclusive in-process isolation.
    pub fn open_file(file: File) -> Result<Self> {
        Self::open_file_with_locking(file, None, None)
    }

    /// Adopt an already-opened read-write [`File`] with an explicit optional lock mode.
    pub fn open_file_with_locking(
        file: File,
        path: Option<&Path>,
        locking: Option<FileLockingMode>,
    ) -> Result<Self> {
        let guards = io_guard::guard_writer_file(&file, path, locking)?;
        Self::open_file_guarded(file, AppenderOptions::default(), Some(guards))
    }

    /// Open an `std::fs::File` with custom [`AppenderOptions`], using lazy
    /// unleased positional `RangeRequestStorage` reads (zero full-file
    /// snapshot, no reader-lease self-conflict) and wiring `File::sync_all`
    /// for [`AppenderOptions::sync_on_mutation`].
    pub fn open_file_with_options(file: File, options: AppenderOptions) -> Result<Self> {
        Self::open_file_guarded(file, options, None)
    }

    /// Open an existing HDF5 file path for SWMR write mode without acquiring an
    /// in-process exclusive `io-guard` lease (allowing concurrent
    /// `Hdf5File::open_swmr` readers in the same or separate processes).
    pub fn open_file_swmr(file: File, mut options: AppenderOptions) -> Result<Self> {
        options.sync_on_mutation = true;
        Self::open_file_guarded(file, options, None)
    }

    fn open_file_guarded(
        file: File,
        options: AppenderOptions,
        guards: Option<WriterGuards>,
    ) -> Result<Self> {
        let storage = clone_file_storage(&file)?;
        let mut app = Self::open_internal(
            file,
            Some(storage),
            options,
            guards,
            Some(clone_file_storage),
        )?;
        app.sync_fn = Some(|f| f.sync_all());
        Ok(app)
    }

    /// Sync buffered metadata/EOF writes and open an unleased range-backed
    /// [`DynStorage`] handle over the same file without self-conflicting with
    /// this appender's exclusive writer lease.
    pub fn open_reader_storage(&mut self) -> Result<DynStorage> {
        self.sync()?;
        clone_file_storage(&self.file.inner)
    }
}

impl<F: Read + Write + Seek> Hdf5Appender<F> {
    /// Open and index the metadata tree of an existing HDF5 file using default
    /// [`AppenderOptions`]. Raw chunk payloads are never read on open.
    pub fn open(file: F) -> Result<Self> {
        Self::open_with_options(file, AppenderOptions::default())
    }

    /// Open an HDF5 stream with custom [`AppenderOptions`].
    pub fn open_with_options(file: F, options: AppenderOptions) -> Result<Self> {
        Self::open_internal(file, None, options, None, None)
    }

    /// Open an HDF5 stream alongside an explicit `hdf5-reader` storage handle
    /// for zero-snapshot v0/v1, SOHM, and layout v4/v5 metadata inspection.
    pub fn open_with_storage(
        file: F,
        storage: DynStorage,
        options: AppenderOptions,
    ) -> Result<Self> {
        Self::open_internal(file, Some(storage), options, None, None)
    }

    fn open_internal(
        mut file: F,
        provided_storage: Option<DynStorage>,
        options: AppenderOptions,
        guards: Option<WriterGuards>,
        reopen_storage: Option<fn(&F) -> Result<DynStorage>>,
    ) -> Result<Self> {
        options.batch_config.validate()?;
        let free_space = FreeSpaceList::new(options.free_space)?;
        let raw_len = file.seek(SeekFrom::End(0))?;
        let sb = read_superblock(&mut file, raw_len, options.allow_dirty_consistency_flags)?;
        let actual_len = raw_len.saturating_sub(sb.base_address);
        let mut file = BaseOffsetStream {
            inner: file,
            base_address: sb.base_address,
        };
        if let Some(profile) = options.archival_profile.as_ref() {
            if profile.lock_superblock_v2 && sb.version != 2 {
                return Err(Error::UnsupportedFeature(format!(
                    "archival profile requires Superblock v2, found v{}",
                    sb.version
                )));
            }
            if profile.forbid_swmr_and_onion && sb.consistency_flags != 0 {
                return Err(Error::UnsupportedFeature(format!(
                    "archival profile forbids dirty/SWMR consistency flags ({:#x})",
                    sb.consistency_flags
                )));
            }
        }
        let mut reader_state = ReaderState {
            reader: None,
            storage: provided_storage,
            max_snapshot_bytes: options.max_reader_snapshot_bytes,
            reopen_storage,
        };

        if sb.version < 2 {
            reader_state.ensure_loaded(&mut file, actual_len)?;
            let reader = reader_state
                .reader
                .as_ref()
                .ok_or_else(|| Error::InvalidDefinition("reader unavailable".into()))?;
            let mut groups = BTreeMap::new();
            let mut datasets = BTreeMap::new();
            index_via_reader(reader, &mut groups, &mut datasets)?;
            let eof = sb.eof_address.max(actual_len);
            let version = reader.superblock().version;
            return Ok(Self {
                file,
                sb,
                groups,
                datasets,
                committed_datatypes: BTreeMap::new(),
                eof,
                guards,
                options,
                free_space,
                session_allocs: BTreeMap::new(),
                sync_fn: None,
                read_only_reason: Some(format!(
                    "incremental mutation requires HDF5 superblock v2 or v3 (opened v{version} file for read-only metadata inspection)",
                )),
                mutation_failed: false,
                swmr_active: false,
                swmr_deferred_frees: Vec::new(),
                reader_state,
                dataset_deflate_profiles: BTreeMap::new(),
                active_global_heap: None,
            });
        }

        let eof = sb.eof_address.max(actual_len);
        if superblock_has_sohm(&mut file, actual_len, sb.extension_addr)? {
            reader_state.ensure_loaded(&mut file, actual_len)?;
        }

        let mut groups = BTreeMap::new();
        let mut datasets = BTreeMap::new();
        let mut committed_datatypes = BTreeMap::new();
        let mut visited = BTreeSet::new();
        let mut read_only_reason = None;
        walk_group(
            &mut file,
            actual_len,
            "",
            sb.root_address,
            &mut visited,
            &mut groups,
            &mut datasets,
            &mut committed_datatypes,
            &mut reader_state,
            &mut read_only_reason,
        )?;
        Ok(Self {
            file,
            sb,
            groups,
            datasets,
            committed_datatypes,
            eof,
            guards,
            options,
            free_space,
            session_allocs: BTreeMap::new(),
            sync_fn: None,
            read_only_reason,
            mutation_failed: false,
            swmr_active: false,
            swmr_deferred_frees: Vec::new(),
            reader_state,
            dataset_deflate_profiles: BTreeMap::new(),
            active_global_heap: None,
        })
    }

    /// Return the default [`DeflateProfile`] configured on this appender.
    pub fn deflate_profile(&self) -> DeflateProfile {
        self.options.deflate_profile
    }

    /// Update the default [`DeflateProfile`] used for subsequent chunk writes.
    pub fn set_deflate_profile(&mut self, profile: DeflateProfile) {
        self.options.deflate_profile = profile;
        self.options.batch_config.deflate_profile = profile;
    }

    /// Override the [`DeflateProfile`] for a single dataset path.
    pub fn set_dataset_deflate_profile(&mut self, path: &str, profile: DeflateProfile) {
        self.dataset_deflate_profiles
            .insert(normalize_path(path), profile);
    }

    fn dataset_deflate_profile(&self, normalized_key: &str) -> DeflateProfile {
        self.dataset_deflate_profiles
            .get(normalized_key)
            .copied()
            .unwrap_or(self.options.deflate_profile)
    }

    fn batch_config_for(&self, normalized_key: &str) -> CompressionBatchConfig {
        CompressionBatchConfig {
            deflate_profile: self.dataset_deflate_profile(normalized_key),
            ..self.options.batch_config
        }
    }

    fn scratch_for(&self, normalized_key: &str) -> crate::filters::FilterScratch {
        crate::filters::FilterScratch::with_deflate_profile(
            self.dataset_deflate_profile(normalized_key),
        )
    }

    /// Active advisory write-locking mode, if opened via a guarded file constructor.
    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.guards
            .as_ref()
            .map_or(FileLockingMode::None, |g| g.locking_mode)
    }

    pub fn dataset_info(&self, path: &str) -> Option<&ExistingDatasetInfo> {
        let key = normalize_path(path);
        self.datasets.get(&key).map(|e| &e.info)
    }

    pub fn dataset_paths(&self) -> Vec<String> {
        self.datasets.keys().cloned().collect()
    }

    pub fn dataset_address(&self, path: &str) -> Option<u64> {
        let key = normalize_path(path);
        self.datasets.get(&key).map(|e| e.info.address)
    }

    pub fn group_paths(&self) -> Vec<String> {
        self.groups.keys().cloned().collect()
    }

    pub fn group_attributes(&self, path: &str) -> Option<&[ExistingAttribute]> {
        let key = normalize_path(path);
        self.groups.get(&key).map(|g| g.attributes.as_slice())
    }

    pub fn current_eof(&self) -> u64 {
        self.eof
    }

    pub fn free_space_bytes(&self) -> u64 {
        self.free_space.free_bytes()
    }

    pub fn free_space_block_count(&self) -> usize {
        self.free_space.block_count()
    }

    pub fn consistency_flags(&self) -> u8 {
        self.sb.consistency_flags
    }

    pub fn superblock_version(&self) -> u8 {
        self.sb.version
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only_reason.is_some()
    }

    /// Returns `true` when this appender is actively in SWMR write mode.
    pub fn is_swmr_active(&self) -> bool {
        self.swmr_active
    }

    /// Upgrade a newly created superblock v2 file to v3 in place (identical
    /// 48-byte wire layout; required before entering SWMR write mode).
    pub fn promote_superblock_v2_to_v3(&mut self) -> Result<()> {
        self.ensure_writable()?;
        if self
            .options
            .archival_profile
            .is_some_and(|p| p.lock_superblock_v2 || p.forbid_swmr_and_onion)
        {
            return Err(Error::UnsupportedFeature(
                "archival profile forbids superblock v2->v3 promotion".into(),
            ));
        }
        if self.sb.version == 3 {
            return Ok(());
        }
        if self.sb.version != 2 {
            return Err(Error::UnsupportedFeature(format!(
                "cannot promote HDF5 superblock v{} to v3 for SWMR write mode",
                self.sb.version
            )));
        }
        self.sb.version = 3;
        self.write_superblock()?;
        self.flush_or_sync()?;
        Ok(())
    }

    /// Transition an HDF5 superblock v3 file into SWMR write mode: sets
    /// `consistency_flags = 0x01 | 0x04`, updates the `jenkins_lookup3`
    /// checksum, syncs, and enables strict copy-on-write write-before-publish
    /// ordering with deferred free-space reclamation until [`Self::exit_swmr_write`].
    pub fn enter_swmr_write(&mut self) -> Result<()> {
        self.ensure_writable()?;
        if self
            .options
            .archival_profile
            .is_some_and(|p| p.forbid_swmr_and_onion || p.lock_superblock_v2)
        {
            return Err(Error::UnsupportedFeature(
                "archival profile forbids SWMR write mode".into(),
            ));
        }
        if self.swmr_active {
            return Ok(());
        }
        if self.sb.version != 3 {
            return Err(Error::UnsupportedFeature(format!(
                "SWMR write mode requires HDF5 superblock v3 (found v{})",
                self.sb.version
            )));
        }
        self.options.sync_on_mutation = true;
        self.sb.consistency_flags |= SB_CONSISTENCY_DIRTY_MASK;
        self.write_superblock()?;
        self.flush_or_sync()?;
        self.swmr_active = true;
        self.active_global_heap = None;
        Ok(())
    }

    /// Flush buffered metadata/data and update superblock EOF while keeping
    /// SWMR consistency flags (`0x01 | 0x04`) asserted.
    pub fn swmr_flush(&mut self) -> Result<()> {
        self.ensure_writable()?;
        self.update_eof(self.eof)?;
        self.flush_or_sync()?;
        Ok(())
    }

    /// Exit SWMR write mode cleanly: sync pending writes, release deferred
    /// free-space spans, clear `consistency_flags` (`0x01 | 0x04`) with an
    /// updated `jenkins_lookup3` checksum, and sync the superblock.
    pub fn exit_swmr_write(&mut self) -> Result<()> {
        if !self.swmr_active {
            return Ok(());
        }
        self.flush_or_sync()?;
        let deferred = std::mem::take(&mut self.swmr_deferred_frees);
        self.swmr_active = false;
        for (addr, len) in deferred {
            self.free_span(addr, len);
        }
        if !self.mutation_failed {
            self.sb.consistency_flags &= !SB_CONSISTENCY_DIRTY_MASK;
        }
        self.update_eof(self.eof)?;
        self.flush_or_sync()?;
        Ok(())
    }

    /// Update the bounded-window compression batch settings for subsequent writes.
    pub fn set_batch_config(&mut self, config: CompressionBatchConfig) -> Result<()> {
        config.validate()?;
        self.options.batch_config = config;
        Ok(())
    }

    /// Read raw bytes from a global heap object referenced by an attribute
    /// (used by NetCDF-4 discovery for `DIMENSION_LIST` object references).
    pub fn read_global_heap_object(
        &mut self,
        collection_addr: u64,
        obj_index: u16,
    ) -> Result<Vec<u8>> {
        let file_len = self.file.seek(SeekFrom::End(0))?;
        let hdr = read_exact_at(&mut self.file, file_len, collection_addr, 16)?;
        if &hdr[..4] != b"GCOL" || hdr[4] != 1 {
            return Err(Error::InvalidDefinition(
                "invalid global heap collection header".into(),
            ));
        }
        let collection_size = read_u64_le(&hdr[8..16])?;
        let body_len = collection_size
            .checked_sub(16)
            .ok_or_else(|| Error::InvalidDefinition("global heap collection too small".into()))?;
        let body = read_exact_at(
            &mut self.file,
            file_len,
            checked_add_u64(collection_addr, 16, "gcol body")?,
            checked_usize(body_len, "gcol body")?,
        )?;
        let mut pos = 0usize;
        while pos + 16 <= body.len() {
            let idx = u16::from_le_bytes([body[pos], body[pos + 1]]);
            let obj_len_u64 = read_u64_le(&body[pos + 8..pos + 16])?;
            let obj_len = checked_usize(obj_len_u64, "global heap object length")?;
            pos += 16;
            if idx == 0 {
                break;
            }
            let end = pos
                .checked_add(obj_len)
                .ok_or_else(|| Error::InvalidDefinition("global heap object overflow".into()))?;
            if end > body.len() {
                return Err(Error::InvalidDefinition(
                    "global heap object exceeds collection bounds".into(),
                ));
            }
            if idx == obj_index {
                return Ok(body[pos..end].to_vec());
            }
            let padded = usize::try_from(align_u64(obj_len_u64, 8))
                .map_err(|_| Error::InvalidDefinition("global heap alignment overflow".into()))?;
            pos = pos
                .checked_add(padded)
                .ok_or_else(|| Error::InvalidDefinition("global heap cursor overflow".into()))?;
        }
        Err(Error::InvalidDefinition(format!(
            "global heap object {obj_index} not found at {collection_addr:#x}"
        )))
    }

    /// Write an N-D hyperslab (`origin`, `slab_shape`) into an existing chunked
    /// or contiguous dataset, optionally extending unlimited dimensions.
    ///
    /// Pre-validates header patchability and layout constraints before mutating
    /// any file bytes, `self.eof`, or superblock consistency flags.
    pub fn write_slab(
        &mut self,
        path: &str,
        origin: &[u64],
        slab_shape: &[u64],
        raw_bytes: &[u8],
    ) -> Result<()> {
        self.ensure_writable()?;
        let key = normalize_path(path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();

        let rank = entry.info.shape.len();
        if origin.len() != rank || slab_shape.len() != rank {
            return Err(Error::InvalidDefinition(format!(
                "slab rank mismatch for dataset '{key}': expected {rank}"
            )));
        }
        let expected = expected_data_len(slab_shape, entry.info.element_size)?;
        if raw_bytes.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{key}' slab"),
                expected,
                actual: raw_bytes.len(),
            });
        }
        if expected == 0 {
            return Ok(());
        }

        // Pre-validate header chunk locations before any disk mutation.
        let header = entry.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "dataset '{key}' uses a read-only object header and cannot be modified in place"
            ))
        })?;
        let Some(chunk_shape) = entry.layout.chunk_shape.clone() else {
            return self.with_mutation_guard(|this| {
                this.write_contiguous_slab(&entry, origin, slab_shape, raw_bytes)
            });
        };

        let shape_offset = entry.layout.dataspace_shape_offset.ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "dataset '{key}' has no patchable dataspace shape field"
            ))
        })?;
        let _ = find_header_chunk_index(header, shape_offset)?;

        let mut slab_end = Vec::with_capacity(rank);
        let mut new_shape = entry.info.shape.clone();
        let mut first_chunk = Vec::with_capacity(rank);
        let mut chunk_counts = Vec::with_capacity(rank);
        for d in 0..rank {
            let end = checked_add_u64(origin[d], slab_shape[d], "slab end")?;
            if entry.info.is_unlimited_dim(d) {
                if end > new_shape[d] {
                    new_shape[d] = end;
                }
            } else if end > entry.info.shape[d] {
                return Err(Error::InvalidDefinition(format!(
                    "slab range {}..{end} exceeds fixed dimension {d} size {} of dataset '{key}'",
                    origin[d], entry.info.shape[d]
                )));
            }
            let c_start = origin[d] / chunk_shape[d];
            let c_last = (end - 1) / chunk_shape[d];
            slab_end.push(end);
            first_chunk.push(c_start);
            chunk_counts.push(c_last - c_start + 1);
        }

        let chunk_bytes = checked_chunk_bytes(&chunk_shape, entry.info.element_size)?;

        let layout_kind = entry.layout.kind.clone();
        match &layout_kind {
            LayoutKind::V3BTree {
                btree_address_offset,
                ..
            } => {
                let _ = find_header_chunk_index(header, *btree_address_offset)?;
            }
            LayoutKind::V4SingleChunk {
                address_offset,
                filtered_size_offset,
                filter_mask_offset,
                ..
            } => {
                let _ = find_header_chunk_index(header, *address_offset)?;
                if let Some(off) = filtered_size_offset {
                    let _ = find_header_chunk_index(header, *off)?;
                }
                if let Some(off) = filter_mask_offset {
                    let _ = find_header_chunk_index(header, *off)?;
                }
                for d in 0..rank {
                    if slab_end[d] > chunk_shape[d] {
                        return Err(Error::UnsupportedFeature(format!(
                            "dataset '{key}' uses v4 SingleChunk layout and cannot extend past chunk dimension {d} ({})",
                            chunk_shape[d]
                        )));
                    }
                }
            }
            LayoutKind::V4Implicit { base_address } => {
                if *base_address == UNDEFINED_ADDRESS {
                    return Err(Error::InvalidDefinition(format!(
                        "implicit chunked dataset '{key}' has no allocated storage"
                    )));
                }
                if !entry.info.filters.is_empty() {
                    return Err(Error::InvalidDefinition(format!(
                        "implicit chunked dataset '{key}' cannot use filters"
                    )));
                }
                let allocated_chunks: Vec<u64> = entry
                    .info
                    .shape
                    .iter()
                    .zip(&chunk_shape)
                    .map(|(&s, &c)| s.div_ceil(c))
                    .collect();
                for d in 0..rank {
                    let needed = slab_end[d].div_ceil(chunk_shape[d]);
                    if needed > allocated_chunks[d] {
                        return Err(Error::UnsupportedFeature(format!(
                            "dataset '{key}' uses v4 Implicit layout and cannot allocate new chunks along dimension {d}"
                        )));
                    }
                }
            }
            LayoutKind::V4FixedArray { .. }
            | LayoutKind::V4ExtensibleArray
            | LayoutKind::V4BTreeV2 => {}
            LayoutKind::Compact | LayoutKind::Contiguous { .. } | LayoutKind::ReadOnly => {
                return Err(Error::UnsupportedFeature(format!(
                    "dataset '{key}' layout cannot be updated via chunked write_slab"
                )));
            }
        }

        // Pre-check that filters are supported for partial reads/writes before
        // modifying disk or consistency flags.
        let file_len = self.file.seek(SeekFrom::End(0))?;
        let plan = SlabPlan {
            key: &key,
            entry: &entry,
            header,
            chunk_shape: &chunk_shape,
            chunk_bytes,
            origin,
            slab_shape,
            slab_end: &slab_end,
            new_shape: &new_shape,
            first_chunk: &first_chunk,
            chunk_counts: &chunk_counts,
            raw_bytes,
            shape_offset,
            file_len,
        };

        match layout_kind {
            LayoutKind::V3BTree {
                btree_address,
                btree_address_offset,
            } => self.write_slab_v3_btree(&plan, btree_address, btree_address_offset),
            LayoutKind::V4SingleChunk {
                address,
                address_offset,
                filtered_size_offset,
                filter_mask_offset,
                chunk_size_len,
                filtered_size,
                filter_mask,
            } => self.write_slab_v4_single_chunk(
                &plan,
                address,
                address_offset,
                filtered_size_offset,
                filter_mask_offset,
                chunk_size_len,
                filtered_size,
                filter_mask,
            ),
            LayoutKind::V4Implicit { base_address } => {
                self.write_slab_v4_implicit(&plan, base_address)
            }
            LayoutKind::V4FixedArray {
                address,
                address_offset,
                chunk_size_len,
            } => self.write_slab_v4_fixed_array(&plan, address, address_offset, chunk_size_len),
            LayoutKind::V4ExtensibleArray | LayoutKind::V4BTreeV2 => {
                self.write_slab_v4_in_place_indexed(&plan)
            }
            LayoutKind::Compact | LayoutKind::Contiguous { .. } | LayoutKind::ReadOnly => {
                unreachable!("validated above")
            }
        }
    }

    /// Write an N-D hyperslab into an existing variable-length string or `VarLen`
    /// dataset by appending new global-heap (`GCOL`) collection(s) and updating
    /// only the touched 16-byte heap descriptors via [`Self::write_slab`].
    pub fn write_vlen_slab(
        &mut self,
        path: &str,
        origin: &[u64],
        slab_shape: &[u64],
        payloads: &[Vec<u8>],
        elem_size: usize,
    ) -> Result<()> {
        self.ensure_writable()?;
        if elem_size == 0 {
            return Err(Error::InvalidDefinition(
                "variable-length element size must be non-zero".into(),
            ));
        }
        let key = normalize_path(path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        let is_var_string = match &entry.info.datatype {
            Datatype::String {
                size: StringSize::Variable,
                ..
            }
            | Datatype::VarLen {
                kind: VarLenKind::String,
                ..
            } => {
                if elem_size != 1 {
                    return Err(Error::InvalidDefinition(format!(
                        "variable-length string dataset '{key}' expects element size 1, got {elem_size}"
                    )));
                }
                true
            }
            Datatype::VarLen { base, .. } => {
                let expected_base = datatype_element_size(base)?;
                if elem_size != expected_base {
                    return Err(Error::InvalidDefinition(format!(
                        "vlen dataset '{key}' expects base element size {expected_base}, got {elem_size}"
                    )));
                }
                false
            }
            other => {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{key}' is not variable-length string or vlen (got {other:?})"
                )));
            }
        };

        let rank = entry.info.shape.len();
        if origin.len() != rank || slab_shape.len() != rank {
            return Err(Error::InvalidDefinition(format!(
                "slab rank mismatch for dataset '{key}': expected {rank}"
            )));
        }
        let expected_elems = checked_usize(
            slab_shape.iter().try_fold(1u64, |acc, &d| {
                checked_mul_u64(acc, d, "vlen slab element count")
            })?,
            "vlen slab element count",
        )?;
        if payloads.len() != expected_elems {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{key}' vlen slab"),
                expected: expected_elems,
                actual: payloads.len(),
            });
        }
        if expected_elems == 0 {
            return Ok(());
        }

        // Pre-validate patchable layout constraints before allocating heap space.
        let header = entry.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "dataset '{key}' uses a read-only object header and cannot be modified in place"
            ))
        })?;
        match &entry.layout.kind {
            LayoutKind::Compact | LayoutKind::ReadOnly => {
                return Err(Error::UnsupportedFeature(format!(
                    "dataset '{key}' layout cannot be updated via write_vlen_slab"
                )));
            }
            LayoutKind::Contiguous { address } => {
                if *address == UNDEFINED_ADDRESS {
                    return Err(Error::InvalidDefinition(format!(
                        "contiguous dataset '{key}' has no allocated storage"
                    )));
                }
                for d in 0..rank {
                    let end = checked_add_u64(origin[d], slab_shape[d], "vlen slab end")?;
                    if end > entry.info.shape[d] {
                        return Err(Error::InvalidDefinition(format!(
                            "slab range {}..{end} exceeds fixed dimension {d} size {} of dataset '{key}'",
                            origin[d], entry.info.shape[d]
                        )));
                    }
                }
            }
            kind => {
                let shape_offset = entry.layout.dataspace_shape_offset.ok_or_else(|| {
                    Error::UnsupportedFeature(format!(
                        "dataset '{key}' has no patchable dataspace shape field"
                    ))
                })?;
                let _ = find_header_chunk_index(header, shape_offset)?;
                for d in 0..rank {
                    let end = checked_add_u64(origin[d], slab_shape[d], "vlen slab end")?;
                    if !entry.info.is_unlimited_dim(d) && end > entry.info.shape[d] {
                        return Err(Error::InvalidDefinition(format!(
                            "slab range {}..{end} exceeds fixed dimension {d} size {} of dataset '{key}'",
                            origin[d], entry.info.shape[d]
                        )));
                    }
                    if let (LayoutKind::V4SingleChunk { .. }, Some(cs)) =
                        (kind, entry.layout.chunk_shape.as_deref())
                    {
                        if end > cs[d] {
                            return Err(Error::UnsupportedFeature(format!(
                                "dataset '{key}' uses v4 SingleChunk layout and cannot extend past chunk dimension {d} ({})",
                                cs[d]
                            )));
                        }
                    }
                }
            }
        }

        let mut heap_items: Vec<&[u8]> = Vec::new();
        let mut refs: Vec<(u32, usize)> = Vec::with_capacity(expected_elems);
        for item in payloads {
            if item.len() % elem_size != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "vlen payload byte length {} is not divisible by element size {elem_size}",
                    item.len()
                )));
            }
            if item.is_empty() {
                if is_var_string {
                    let slot = heap_items.len();
                    heap_items.push(b"\0");
                    refs.push((1, slot));
                } else {
                    refs.push((0, usize::MAX));
                }
            } else {
                let seq_len = u32::try_from(item.len() / elem_size).map_err(|_| {
                    Error::UnsupportedFeature(format!(
                        "dataset '{key}' vlen sequence exceeds u32 element count"
                    ))
                })?;
                let slot = heap_items.len();
                heap_items.push(item.as_slice());
                refs.push((seq_len, slot));
            }
        }

        let (gcol_bytes, item_locations) = encode_gcol_collections(&heap_items)?;
        let heap_base = if gcol_bytes.is_empty() {
            0u64
        } else {
            let len_u64 = u64::try_from(gcol_bytes.len())
                .map_err(|_| Error::InvalidDefinition("global heap collection overflow".into()))?;
            self.with_mutation_guard(|this| {
                let addr = this.alloc_space(len_u64)?;
                this.file.seek(SeekFrom::Start(addr))?;
                this.file.write_all(&gcol_bytes)?;
                Ok(addr)
            })?
        };

        let mut ref_bytes = Vec::with_capacity(expected_elems * 16);
        for (seq_len, slot) in refs {
            if slot == usize::MAX {
                ref_bytes.extend_from_slice(&[0u8; 16]);
                continue;
            }
            let (rel_coll_off, obj_idx) = item_locations[slot];
            let coll_addr = checked_add_u64(heap_base, rel_coll_off, "global heap address")?;
            ref_bytes.extend_from_slice(&seq_len.to_le_bytes());
            ref_bytes.extend_from_slice(&coll_addr.to_le_bytes());
            ref_bytes.extend_from_slice(&obj_idx.to_le_bytes());
            ref_bytes.extend_from_slice(&0u16.to_le_bytes());
        }
        self.write_slab(path, origin, slab_shape, &ref_bytes)
    }

    fn write_slab_v3_btree(
        &mut self,
        plan: &SlabPlan<'_>,
        btree_address: u64,
        btree_address_offset: u64,
    ) -> Result<()> {
        let mut mutator = if btree_address == UNDEFINED_ADDRESS {
            None
        } else {
            Some(BTreeV1Mutator::new(btree_address, plan.chunk_shape)?)
        };
        let mut chunk_map = BTreeMap::new();
        if let Some(ref mut m) = mutator {
            let rank = plan.chunk_shape.len();
            let total_touched = checked_usize(
                plan.chunk_counts
                    .iter()
                    .try_fold(1u64, |acc, &c| checked_mul_u64(acc, c, "slab chunk count"))?,
                "slab chunk count",
            )?;
            let mut rel = vec![0u64; rank];
            let mut coords = vec![0u64; rank];
            for _ in 0..total_touched {
                for d in 0..rank {
                    coords[d] = checked_add_u64(plan.first_chunk[d], rel[d], "chunk coordinate")?;
                }
                if let Some(loc) = m.lookup(&mut self.file, plan.file_len, &coords)? {
                    chunk_map.insert(coords.clone(), loc);
                }
                increment_row_major_index(&mut rel, plan.chunk_counts);
            }
        }
        let (full_jobs, partial_jobs) = classify_slab_chunks(plan, &chunk_map)?;

        let mut pending_frees: Vec<(u64, u64)> = Vec::new();
        let slab_strides = row_major_strides(plan.slab_shape, "slab stride")?;
        let chunk_strides = row_major_strides(plan.chunk_shape, "chunk stride")?;
        let batch_config = self.batch_config_for(&plan.key);

        let (write_filter_mask, active_filters) = effective_write_filters(plan.entry);
        self.with_mutation_guard(|this| {
            // Stream full-overwrite chunks in bounded compression windows.
            if !full_jobs.is_empty() {
                let _ = encode_chunks_batched(
                    full_jobs.len(),
                    plan.chunk_bytes,
                    &batch_config,
                    |scratch, idx| {
                        encode_full_job(
                            scratch,
                            &full_jobs[idx],
                            plan.entry,
                            &active_filters,
                            plan.chunk_shape,
                            plan.chunk_bytes,
                            plan.raw_bytes,
                            &slab_strides,
                            &chunk_strides,
                        )
                    },
                    |start, encoded| {
                        for (rel, payload) in encoded.into_iter().enumerate() {
                            let coords = full_jobs[start + rel].coords.clone();
                            let prev = chunk_map.get(&coords).copied();
                            let loc = this.write_chunk_payload(
                                &active_filters,
                                write_filter_mask,
                                prev,
                                &payload,
                                &mut pending_frees,
                            )?;
                            chunk_map.insert(coords, loc);
                        }
                        Ok(())
                    },
                )?;
            }

            // Stream partial-update chunks in bounded windows so decoded bytes
            // never exceed the configured batch window.
            this.apply_partial_jobs_batched(
                plan,
                &active_filters,
                write_filter_mask,
                &partial_jobs,
                &slab_strides,
                &chunk_strides,
                &mut chunk_map,
                &mut pending_frees,
            )?;

            // SWMR write-before-publish stage 1: persist all new chunk payloads before index nodes.
            if this.swmr_active {
                this.flush_or_sync()?;
            }

            let (btree_addr, old_btree_nodes) = match mutator.as_mut() {
                None => {
                    // Initial B-tree creation for a previously empty dataset.
                    let btree_entries: Vec<(Vec<u64>, ChunkLocation)> =
                        chunk_map.into_iter().collect();
                    let node_size = crate::btree_v1_chunk_node_size(plan.chunk_shape.len())?;
                    let est_nodes: usize = crate::btree_v1_level_widths(btree_entries.len())
                        .into_iter()
                        .sum();
                    let est_len = checked_mul_u64(
                        u64::try_from(est_nodes).unwrap_or(0),
                        node_size,
                        "B-tree byte length",
                    )?;
                    let btree_addr = this.alloc_space(est_len)?;
                    this.split_session_alloc(btree_addr, est_nodes, node_size)?;
                    let btree_bytes = encode_btree_v1_chunk_index_abs(
                        plan.chunk_shape,
                        &btree_entries,
                        btree_addr,
                    )?;
                    debug_assert_eq!(u64::try_from(btree_bytes.len()).unwrap_or(0), est_len);
                    this.file.seek(SeekFrom::Start(btree_addr))?;
                    this.file.write_all(&btree_bytes)?;

                    // SWMR write-before-publish stage 2: persist B-tree nodes and advance
                    // superblock EOF before publishing the new root pointer in OHDR.
                    if this.swmr_active {
                        this.update_eof(this.eof)?;
                        this.flush_or_sync()?;
                    }

                    this.patch_dataset_shape_and_btree(
                        plan.key,
                        plan.new_shape,
                        btree_address_offset,
                        btree_addr,
                    )?;

                    // SWMR write-before-publish stage 3: persist published OHDR before freeing.
                    if this.swmr_active {
                        this.flush_or_sync()?;
                    }
                    (btree_addr, Vec::new())
                }
                Some(m) => {
                    let swmr_cow = this.swmr_active;
                    let read_len = plan.file_len.max(this.eof);
                    for (coords, loc) in chunk_map {
                        m.upsert(&mut this.file, read_len, &coords, loc, swmr_cow)?;
                    }
                    let flush_plan = m.plan_flush(swmr_cow, |size| this.alloc_space(size))?;
                    for (addr, bytes) in &flush_plan.node_writes {
                        this.file.seek(SeekFrom::Start(*addr))?;
                        this.file.write_all(bytes)?;
                    }
                    if !swmr_cow {
                        apply_sibling_patches(&mut this.file, &flush_plan.sibling_patches)?;
                    } else {
                        // SWMR write-before-publish stage 2: persist CoW path nodes and advance
                        // superblock EOF before publishing the new root pointer in OHDR.
                        this.update_eof(this.eof)?;
                        this.flush_or_sync()?;
                    }

                    this.patch_dataset_shape_and_btree(
                        plan.key,
                        plan.new_shape,
                        btree_address_offset,
                        flush_plan.new_root_addr,
                    )?;

                    // SWMR write-before-publish stage 3: persist published OHDR before
                    // updating untouched boundary neighbor sibling links and defer-freeing.
                    if swmr_cow {
                        this.flush_or_sync()?;
                        if !flush_plan.sibling_patches.is_empty() {
                            apply_sibling_patches(&mut this.file, &flush_plan.sibling_patches)?;
                            this.flush_or_sync()?;
                        }
                    }
                    (flush_plan.new_root_addr, flush_plan.old_nodes)
                }
            };

            // Defer freeing superseded chunks and B-tree nodes until after the
            // header pointer patch commits successfully.
            for (addr, len) in old_btree_nodes {
                this.free_span(addr, len);
            }
            for (addr, len) in pending_frees {
                this.free_span(addr, len);
            }

            let ds_addr = plan.entry.info.address;
            for ds in this.datasets.values_mut() {
                if ds.info.address == ds_addr {
                    ds.info.shape = plan.new_shape.to_vec();
                    if let LayoutKind::V3BTree {
                        btree_address: ref mut b,
                        ..
                    } = ds.layout.kind
                    {
                        *b = btree_addr;
                    }
                }
            }
            Ok(())
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single-chunk v4 metadata fields come directly from LayoutKind::V4SingleChunk"
    )]
    fn write_slab_v4_single_chunk(
        &mut self,
        plan: &SlabPlan<'_>,
        existing_addr: u64,
        address_offset: u64,
        filtered_size_offset: Option<u64>,
        filter_mask_offset: Option<u64>,
        chunk_size_len: u8,
        filtered_size: u64,
        filter_mask: u32,
    ) -> Result<()> {
        let mut chunk_map = BTreeMap::new();
        let zero_coords = vec![0u64; plan.chunk_shape.len()];
        if existing_addr != UNDEFINED_ADDRESS {
            let stored_len = if filtered_size_offset.is_some() {
                filtered_size
            } else {
                u64::try_from(plan.chunk_bytes)
                    .map_err(|_| Error::InvalidDefinition("single chunk size exceeds u64".into()))?
            };
            chunk_map.insert(
                zero_coords.clone(),
                ChunkLocation {
                    address: existing_addr,
                    size: stored_len,
                    filter_mask,
                },
            );
        }
        let (full_jobs, partial_jobs) = classify_slab_chunks(plan, &chunk_map)?;
        let slab_strides = row_major_strides(plan.slab_shape, "slab stride")?;
        let chunk_strides = row_major_strides(plan.chunk_shape, "chunk stride")?;
        let mut pending_frees = Vec::new();
        let mut scratch = self.scratch_for(&plan.key);

        let (write_filter_mask, active_filters) = effective_write_filters(plan.entry);
        let payload = if let Some(job) = full_jobs.first() {
            encode_full_job(
                &mut scratch,
                job,
                plan.entry,
                &active_filters,
                plan.chunk_shape,
                plan.chunk_bytes,
                plan.raw_bytes,
                &slab_strides,
                &chunk_strides,
            )?
        } else if let Some(job) = partial_jobs.first() {
            self.decode_merge_encode_partial(
                &mut scratch,
                plan,
                &active_filters,
                job,
                &slab_strides,
                &chunk_strides,
            )?
        } else {
            return Ok(());
        };
        if filtered_size_offset.is_some() {
            let max_val = if chunk_size_len >= 8 {
                u64::MAX
            } else {
                (1u64 << (u32::from(chunk_size_len) * 8)) - 1
            };
            if u64::try_from(payload.len()).unwrap_or(u64::MAX) > max_val {
                return Err(Error::UnsupportedFeature(format!(
                    "filtered single chunk size {} exceeds {chunk_size_len}-byte layout field",
                    payload.len()
                )));
            }
        }

        self.with_mutation_guard(|this| {
            let prev = chunk_map.get(&zero_coords).copied();
            let loc = this.write_chunk_payload(
                &active_filters,
                write_filter_mask,
                prev,
                &payload,
                &mut pending_frees,
            )?;
            if this.swmr_active {
                // Persist new chunk payload and advance superblock EOF before OHDR publish.
                this.update_eof(this.eof)?;
                this.flush_or_sync()?;
            }
            this.patch_v4_single_chunk_header(
                plan.header,
                plan.shape_offset,
                plan.new_shape,
                address_offset,
                filtered_size_offset,
                filter_mask_offset,
                chunk_size_len,
                loc,
            )?;
            for (addr, len) in pending_frees {
                this.free_span(addr, len);
            }
            this.update_v4_single_chunk_entries(plan.entry.info.address, plan.new_shape, loc);
            Ok(())
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "v4 single-chunk header patch writes shape, address, optional filtered size, and filter mask atomically"
    )]
    fn patch_v4_single_chunk_header(
        &mut self,
        header: &ParsedHeader,
        shape_offset: u64,
        new_shape: &[u64],
        address_offset: u64,
        filtered_size_offset: Option<u64>,
        filter_mask_offset: Option<u64>,
        chunk_size_len: u8,
        loc: ChunkLocation,
    ) -> Result<()> {
        let mut shape_bytes = Vec::with_capacity(new_shape.len() * 8);
        for &dim in new_shape {
            shape_bytes.extend_from_slice(&dim.to_le_bytes());
        }
        let addr_bytes = loc.address.to_le_bytes();
        let size_bytes = loc.size.to_le_bytes();
        let mask_bytes = loc.filter_mask.to_le_bytes();
        let mut patches: Vec<(u64, &[u8])> =
            vec![(shape_offset, &shape_bytes), (address_offset, &addr_bytes)];
        let mut touched_chunks = BTreeSet::new();
        touched_chunks.insert(find_header_chunk_index(header, shape_offset)?);
        touched_chunks.insert(find_header_chunk_index(header, address_offset)?);
        if let Some(fs_off) = filtered_size_offset {
            let width = usize::from(chunk_size_len);
            patches.push((fs_off, &size_bytes[..width]));
            touched_chunks.insert(find_header_chunk_index(header, fs_off)?);
        }
        if let Some(fm_off) = filter_mask_offset {
            patches.push((fm_off, &mask_bytes));
            touched_chunks.insert(find_header_chunk_index(header, fm_off)?);
        }
        for idx in touched_chunks {
            self.write_header_chunk_atomic(&header.chunks[idx], &patches)?;
        }
        if self.swmr_active {
            self.flush_or_sync()?;
        }
        Ok(())
    }

    fn update_v4_single_chunk_entries(
        &mut self,
        ds_addr: u64,
        new_shape: &[u64],
        loc: ChunkLocation,
    ) {
        for ds in self.datasets.values_mut() {
            if ds.info.address == ds_addr {
                ds.info.shape = new_shape.to_vec();
                if let LayoutKind::V4SingleChunk {
                    address: ref mut a,
                    filtered_size: ref mut fs,
                    filter_mask: ref mut fm,
                    ..
                } = ds.layout.kind
                {
                    *a = loc.address;
                    *fs = loc.size;
                    *fm = loc.filter_mask;
                }
            }
        }
    }

    fn write_slab_v4_implicit(&mut self, plan: &SlabPlan<'_>, base_address: u64) -> Result<()> {
        if self.swmr_active {
            return Err(Error::UnsupportedFeature(format!(
                "SWMR write mode does not support in-place mutation of dataset '{}' v4 Implicit layout; use v3 B-tree, V4SingleChunk, or V4FixedArray",
                plan.key
            )));
        }
        let grid_dims: Vec<u64> = plan
            .entry
            .info
            .max_shape
            .as_deref()
            .unwrap_or(&plan.entry.info.shape)
            .iter()
            .zip(plan.chunk_shape)
            .map(|(&s, &c)| s.div_ceil(c))
            .collect();
        let grid_strides = row_major_strides(&grid_dims, "implicit chunk grid stride")?;
        let mut chunk_map = BTreeMap::new();
        let rank = plan.chunk_shape.len();
        let mut rel = vec![0u64; rank];
        let total_touched = checked_usize(
            plan.chunk_counts.iter().try_fold(1u64, |acc, &c| {
                checked_mul_u64(acc, c, "implicit chunk count")
            })?,
            "implicit chunk count",
        )?;
        for _ in 0..total_touched {
            let coords: Vec<u64> = (0..rank).map(|d| plan.first_chunk[d] + rel[d]).collect();
            let linear = coords
                .iter()
                .zip(&grid_strides)
                .try_fold(0u64, |acc, (&c, &s)| {
                    checked_add_u64(acc, checked_mul_u64(c, s, "implicit idx")?, "implicit idx")
                })?;
            let addr = checked_add_u64(
                base_address,
                checked_mul_u64(
                    linear,
                    u64::try_from(plan.chunk_bytes).unwrap_or(0),
                    "implicit offset",
                )?,
                "implicit addr",
            )?;
            chunk_map.insert(
                coords,
                ChunkLocation {
                    address: addr,
                    size: u64::try_from(plan.chunk_bytes).map_err(|_| {
                        Error::InvalidDefinition("implicit chunk size exceeds u64".into())
                    })?,
                    filter_mask: 0,
                },
            );
            increment_row_major_index(&mut rel, plan.chunk_counts);
        }

        let (full_jobs, partial_jobs) = classify_slab_chunks(plan, &chunk_map)?;
        let slab_strides = row_major_strides(plan.slab_shape, "slab stride")?;
        let chunk_strides = row_major_strides(plan.chunk_shape, "chunk stride")?;
        let (_, active_filters) = effective_write_filters(plan.entry);
        let mut scratch = self.scratch_for(&plan.key);
        self.with_mutation_guard(|this| {
            for job in &full_jobs {
                let payload = encode_full_job(
                    &mut scratch,
                    job,
                    plan.entry,
                    &active_filters,
                    plan.chunk_shape,
                    plan.chunk_bytes,
                    plan.raw_bytes,
                    &slab_strides,
                    &chunk_strides,
                )?;
                let loc = chunk_map[&job.coords];
                this.file.seek(SeekFrom::Start(loc.address))?;
                this.file.write_all(&payload)?;
            }
            for job in &partial_jobs {
                let payload = this.decode_merge_encode_partial(
                    &mut scratch,
                    plan,
                    &active_filters,
                    job,
                    &slab_strides,
                    &chunk_strides,
                )?;
                this.file.seek(SeekFrom::Start(job.existing.address))?;
                this.file.write_all(&payload)?;
            }
            if plan.new_shape != plan.entry.info.shape.as_slice() {
                this.file.seek(SeekFrom::Start(plan.shape_offset))?;
                for &dim in plan.new_shape {
                    this.file.write_all(&dim.to_le_bytes())?;
                }
                this.recompute_chunk_checksum_for_offset(plan.header, plan.shape_offset)?;
                let ds_addr = plan.entry.info.address;
                for ds in this.datasets.values_mut() {
                    if ds.info.address == ds_addr {
                        ds.info.shape = plan.new_shape.to_vec();
                    }
                }
            }
            Ok(())
        })
    }

    fn write_slab_v4_fixed_array(
        &mut self,
        plan: &SlabPlan<'_>,
        fahd_addr: u64,
        fahd_address_offset: u64,
        chunk_size_len: u8,
    ) -> Result<()> {
        let header_len = 4 + 1 + 1 + 1 + 1 + 8 + 8 + 4;
        let fahd = read_exact_at(&mut self.file, plan.file_len, fahd_addr, header_len)?;
        if &fahd[..4] != b"FAHD" || fahd[4] != 0 {
            return Err(Error::InvalidDefinition("invalid FAHD header".into()));
        }
        let stored_sum = read_u32_le(&fahd[header_len - 4..])?;
        if jenkins_lookup3(&fahd[..header_len - 4]) != stored_sum {
            return Err(Error::InvalidDefinition("FAHD checksum mismatch".into()));
        }
        let client_id = fahd[5];
        let entry_size = usize::from(fahd[6]);
        let page_bits = fahd[7];
        let num_entries = checked_usize(read_u64_le(&fahd[8..16])?, "FAHD entry count")?;
        let dblk_addr = read_u64_le(&fahd[16..24])?;
        if dblk_addr == UNDEFINED_ADDRESS {
            return Err(Error::UnsupportedFeature(format!(
                "dataset '{}' Fixed Array data block is unallocated",
                plan.key
            )));
        }
        let is_paged = page_bits != 0
            && 1usize
                .checked_shl(u32::from(page_bits))
                .is_some_and(|per_page| num_entries > per_page);
        if is_paged {
            return self.write_slab_v4_in_place_indexed(plan);
        }
        let dblk_hdr_len = 4 + 1 + 1 + 8;
        let dblk_body_len = checked_add_u64(
            u64::try_from(dblk_hdr_len).unwrap_or(0),
            checked_mul_u64(
                u64::try_from(num_entries).unwrap_or(0),
                u64::try_from(entry_size).unwrap_or(0),
                "FADB entries",
            )?,
            "FADB body",
        )?;
        let dblk_total = checked_usize(
            checked_add_u64(dblk_body_len, 4, "FADB total")?,
            "FADB total",
        )?;
        let mut dblk = read_exact_at(&mut self.file, plan.file_len, dblk_addr, dblk_total)?;
        if &dblk[..4] != b"FADB" || dblk[4] != 0 {
            return Err(Error::InvalidDefinition("invalid FADB block".into()));
        }
        let dblk_chk_pos = dblk_total - 4;
        if jenkins_lookup3(&dblk[..dblk_chk_pos]) != read_u32_le(&dblk[dblk_chk_pos..])? {
            return Err(Error::InvalidDefinition("FADB checksum mismatch".into()));
        }
        let is_filtered = client_id == 1;
        let size_width = if is_filtered {
            let w = entry_size.checked_sub(12).ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "filtered FADB entry_size {entry_size} is shorter than 12 bytes"
                ))
            })?;
            if w == 0 || w > 8 {
                return Err(Error::InvalidDefinition(format!(
                    "filtered FADB chunk size width {w} is out of range"
                )));
            }
            w
        } else {
            0
        };
        let _ = chunk_size_len;
        let grid_dims: Vec<u64> = plan
            .entry
            .info
            .max_shape
            .as_deref()
            .unwrap_or(&plan.entry.info.shape)
            .iter()
            .zip(plan.chunk_shape)
            .map(|(&s, &c)| s.div_ceil(c))
            .collect();
        let grid_strides = row_major_strides(&grid_dims, "fixed array grid stride")?;
        let mut chunk_map = BTreeMap::new();
        for linear in 0..num_entries {
            let off = dblk_hdr_len + linear * entry_size;
            let addr = read_u64_le(&dblk[off..off + 8])?;
            if addr == UNDEFINED_ADDRESS {
                continue;
            }
            let (size, filter_mask) = if is_filtered {
                let sz = read_uvar_le(&dblk[off + 8..off + 8 + size_width])?;
                let fm = read_u32_le(&dblk[off + 8 + size_width..off + 12 + size_width])?;
                (sz, fm)
            } else {
                (u64::try_from(plan.chunk_bytes).unwrap_or(0), 0)
            };
            let coords = unlinearize(u64::try_from(linear).unwrap_or(0), &grid_strides);
            chunk_map.insert(
                coords,
                ChunkLocation {
                    address: addr,
                    size,
                    filter_mask,
                },
            );
        }

        let (full_jobs, partial_jobs) = classify_slab_chunks(plan, &chunk_map)?;
        // Validate every touched coordinate fits in the Fixed Array before mutating disk.
        for coords in full_jobs
            .iter()
            .map(|j| &j.coords)
            .chain(partial_jobs.iter().map(|j| &j.coords))
        {
            let linear = linearize(coords, &grid_strides)?;
            if usize::try_from(linear).unwrap_or(usize::MAX) >= num_entries {
                return Err(Error::UnsupportedFeature(format!(
                    "dataset '{}' Fixed Array index {linear} exceeds capacity {num_entries}",
                    plan.key
                )));
            }
        }

        let slab_strides = row_major_strides(plan.slab_shape, "slab stride")?;
        let chunk_strides = row_major_strides(plan.chunk_shape, "chunk stride")?;
        let mut pending_frees = Vec::new();
        let batch_config = self.batch_config_for(&plan.key);

        let (write_filter_mask, active_filters) = effective_write_filters(plan.entry);
        self.with_mutation_guard(|this| {
            let mut updated: Vec<(Vec<u64>, ChunkLocation)> = Vec::new();
            if !full_jobs.is_empty() {
                let _ = encode_chunks_batched(
                    full_jobs.len(),
                    plan.chunk_bytes,
                    &batch_config,
                    |scratch, idx| {
                        encode_full_job(
                            scratch,
                            &full_jobs[idx],
                            plan.entry,
                            &active_filters,
                            plan.chunk_shape,
                            plan.chunk_bytes,
                            plan.raw_bytes,
                            &slab_strides,
                            &chunk_strides,
                        )
                    },
                    |start, encoded| {
                        for (rel, payload) in encoded.into_iter().enumerate() {
                            let coords = full_jobs[start + rel].coords.clone();
                            let prev = chunk_map.get(&coords).copied();
                            let loc = this.write_chunk_payload(
                                &active_filters,
                                write_filter_mask,
                                prev,
                                &payload,
                                &mut pending_frees,
                            )?;
                            updated.push((coords, loc));
                        }
                        Ok(())
                    },
                )?;
            }
            this.apply_partial_jobs_batched(
                plan,
                &active_filters,
                write_filter_mask,
                &partial_jobs,
                &slab_strides,
                &chunk_strides,
                &mut chunk_map,
                &mut pending_frees,
            )?;
            for job in &partial_jobs {
                if let Some(&loc) = chunk_map.get(&job.coords) {
                    updated.push((job.coords.clone(), loc));
                }
            }

            for (coords, loc) in updated {
                let linear = usize::try_from(linearize(&coords, &grid_strides)?).unwrap_or(0);
                let off = dblk_hdr_len + linear * entry_size;
                dblk[off..off + 8].copy_from_slice(&loc.address.to_le_bytes());
                if is_filtered {
                    let max_val = if size_width >= 8 {
                        u64::MAX
                    } else {
                        (1u64 << (size_width * 8)) - 1
                    };
                    if loc.size > max_val {
                        return Err(Error::UnsupportedFeature(format!(
                            "filtered chunk size {} exceeds {size_width}-byte FADB field",
                            loc.size
                        )));
                    }
                    let sz_bytes = loc.size.to_le_bytes();
                    dblk[off + 8..off + 8 + size_width].copy_from_slice(&sz_bytes[..size_width]);
                    dblk[off + 8 + size_width..off + 12 + size_width]
                        .copy_from_slice(&loc.filter_mask.to_le_bytes());
                }
            }
            if this.swmr_active {
                // Stage 1: persist all newly written chunks before publishing index nodes.
                this.flush_or_sync()?;
                let new_fahd_addr = this.alloc_space(u64::try_from(header_len).unwrap_or(28))?;
                let new_dblk_addr = this.alloc_space(u64::try_from(dblk_total).unwrap_or(0))?;
                dblk[6..14].copy_from_slice(&new_fahd_addr.to_le_bytes());
                let new_dblk_sum = jenkins_lookup3(&dblk[..dblk_chk_pos]);
                dblk[dblk_chk_pos..].copy_from_slice(&new_dblk_sum.to_le_bytes());
                this.file.seek(SeekFrom::Start(new_dblk_addr))?;
                this.file.write_all(&dblk)?;
                let mut new_fahd = fahd;
                new_fahd[16..24].copy_from_slice(&new_dblk_addr.to_le_bytes());
                let new_fahd_sum = jenkins_lookup3(&new_fahd[..header_len - 4]);
                new_fahd[header_len - 4..].copy_from_slice(&new_fahd_sum.to_le_bytes());
                this.file.seek(SeekFrom::Start(new_fahd_addr))?;
                this.file.write_all(&new_fahd)?;
                // Stage 2: persist new FAHD + FADB and advance superblock EOF before patching OHDR.
                this.update_eof(this.eof)?;
                this.flush_or_sync()?;
                let mut shape_bytes = Vec::with_capacity(plan.new_shape.len() * 8);
                for &dim in plan.new_shape {
                    shape_bytes.extend_from_slice(&dim.to_le_bytes());
                }
                let addr_bytes = new_fahd_addr.to_le_bytes();
                let mut touched = BTreeSet::new();
                touched.insert(find_header_chunk_index(plan.header, plan.shape_offset)?);
                touched.insert(find_header_chunk_index(plan.header, fahd_address_offset)?);
                let patches: [(u64, &[u8]); 2] = [
                    (plan.shape_offset, &shape_bytes),
                    (fahd_address_offset, &addr_bytes),
                ];
                for idx in touched {
                    this.write_header_chunk_atomic(&plan.header.chunks[idx], &patches)?;
                }
                // Stage 3: persist published OHDR before deferring old blocks.
                this.flush_or_sync()?;
                this.free_span(fahd_addr, u64::try_from(header_len).unwrap_or(28));
                this.free_span(dblk_addr, u64::try_from(dblk_total).unwrap_or(0));
                let ds_addr = plan.entry.info.address;
                for ds in this.datasets.values_mut() {
                    if ds.info.address == ds_addr {
                        ds.info.shape = plan.new_shape.to_vec();
                        if let LayoutKind::V4FixedArray {
                            address: ref mut a, ..
                        } = ds.layout.kind
                        {
                            *a = new_fahd_addr;
                        }
                    }
                }
            } else {
                let new_sum = jenkins_lookup3(&dblk[..dblk_chk_pos]);
                dblk[dblk_chk_pos..].copy_from_slice(&new_sum.to_le_bytes());
                this.file.seek(SeekFrom::Start(dblk_addr))?;
                this.file.write_all(&dblk)?;

                if plan.new_shape != plan.entry.info.shape.as_slice() {
                    this.file.seek(SeekFrom::Start(plan.shape_offset))?;
                    for &dim in plan.new_shape {
                        this.file.write_all(&dim.to_le_bytes())?;
                    }
                    this.recompute_chunk_checksum_for_offset(plan.header, plan.shape_offset)?;
                    let ds_addr = plan.entry.info.address;
                    for ds in this.datasets.values_mut() {
                        if ds.info.address == ds_addr {
                            ds.info.shape = plan.new_shape.to_vec();
                        }
                    }
                }
            }
            for (addr, len) in pending_frees {
                this.free_span(addr, len);
            }
            Ok(())
        })
    }

    fn write_slab_v4_in_place_indexed(&mut self, plan: &SlabPlan<'_>) -> Result<()> {
        if self.swmr_active {
            return Err(Error::UnsupportedFeature(format!(
                "SWMR write mode does not support in-place mutation of dataset '{}' v4 chunk index; use v3 B-tree, V4SingleChunk, or V4FixedArray",
                plan.key
            )));
        }
        let storage = self
            .reader_state
            .ensure_storage(&mut self.file, plan.file_len)?;
        let reader = Hdf5File::from_storage_lazy(storage, ReaderOpenOptions::default())
            .map_err(reader_err)?;
        let manifest = reader.chunk_manifest(plan.key).map_err(reader_err)?;
        let mut chunk_map = BTreeMap::new();
        for ch in manifest.chunks {
            chunk_map.insert(
                ch.chunk_coords,
                ChunkLocation {
                    address: ch.offset,
                    size: ch.length,
                    filter_mask: ch.filter_mask,
                },
            );
        }
        let (full_jobs, partial_jobs) = classify_slab_chunks(plan, &chunk_map)?;
        let slab_strides = row_major_strides(plan.slab_shape, "slab stride")?;
        let chunk_strides = row_major_strides(plan.chunk_shape, "chunk stride")?;

        // Encode all chunks in bounded windows first and verify every touched
        // chunk already exists with matching byte length before overwriting.
        let (write_filter_mask, active_filters) = effective_write_filters(plan.entry);
        let mut scratch = self.scratch_for(&plan.key);
        let mut writes: Vec<(u64, Vec<u8>)> = Vec::new();
        for job in &full_jobs {
            let Some(&prev) = chunk_map.get(&job.coords) else {
                return Err(Error::UnsupportedFeature(format!(
                    "allocating new chunks in dataset '{}' v4 chunk index is not yet supported",
                    plan.key
                )));
            };
            let payload = encode_full_job(
                &mut scratch,
                job,
                plan.entry,
                &active_filters,
                plan.chunk_shape,
                plan.chunk_bytes,
                plan.raw_bytes,
                &slab_strides,
                &chunk_strides,
            )?;
            if u64::try_from(payload.len()).ok() != Some(prev.size) {
                return Err(Error::UnsupportedFeature(format!(
                    "resizing filtered chunk in dataset '{}' v4 chunk index is not yet supported",
                    plan.key
                )));
            }
            if prev.filter_mask != write_filter_mask {
                return Err(Error::UnsupportedFeature(format!(
                    "changing filter_mask ({:#x} -> {write_filter_mask:#x}) in dataset '{}' v4 chunk index is not yet supported",
                    prev.filter_mask, plan.key
                )));
            }
            writes.push((prev.address, payload));
        }
        for job in &partial_jobs {
            let payload = self.decode_merge_encode_partial(
                &mut scratch,
                plan,
                &active_filters,
                job,
                &slab_strides,
                &chunk_strides,
            )?;
            if u64::try_from(payload.len()).ok() != Some(job.existing.size) {
                return Err(Error::UnsupportedFeature(format!(
                    "resizing filtered chunk in dataset '{}' v4 chunk index is not yet supported",
                    plan.key
                )));
            }
            if job.existing.filter_mask != write_filter_mask {
                return Err(Error::UnsupportedFeature(format!(
                    "changing filter_mask ({:#x} -> {write_filter_mask:#x}) in dataset '{}' v4 chunk index is not yet supported",
                    job.existing.filter_mask, plan.key
                )));
            }
            writes.push((job.existing.address, payload));
        }

        self.with_mutation_guard(|this| {
            for (addr, payload) in writes {
                this.file.seek(SeekFrom::Start(addr))?;
                this.file.write_all(&payload)?;
            }
            if plan.new_shape != plan.entry.info.shape.as_slice() {
                this.file.seek(SeekFrom::Start(plan.shape_offset))?;
                for &dim in plan.new_shape {
                    this.file.write_all(&dim.to_le_bytes())?;
                }
                this.recompute_chunk_checksum_for_offset(plan.header, plan.shape_offset)?;
                let ds_addr = plan.entry.info.address;
                for ds in this.datasets.values_mut() {
                    if ds.info.address == ds_addr {
                        ds.info.shape = plan.new_shape.to_vec();
                    }
                }
            }
            Ok(())
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "batched partial-update loop shares precomputed active filters and filter_mask"
    )]
    fn apply_partial_jobs_batched(
        &mut self,
        plan: &SlabPlan<'_>,
        active_filters: &[FilterDescription],
        write_filter_mask: u32,
        partial_jobs: &[PartialJob],
        slab_strides: &[u64],
        chunk_strides: &[u64],
        chunk_map: &mut BTreeMap<Vec<u64>, ChunkLocation>,
        pending_frees: &mut Vec<(u64, u64)>,
    ) -> Result<()> {
        if partial_jobs.is_empty() {
            return Ok(());
        }
        let batch_config = self.batch_config_for(&plan.key);
        let window = batch_config.resolve_batch_size(plan.chunk_bytes)?;
        for slice in partial_jobs.chunks(window) {
            let mut decoded_batch = Vec::with_capacity(slice.len());
            for job in slice {
                let decoded = self.decode_merge_partial(plan, job, slab_strides, chunk_strides)?;
                decoded_batch.push((job.coords.clone(), decoded));
            }
            let _ = encode_chunks_batched(
                decoded_batch.len(),
                plan.chunk_bytes,
                &batch_config,
                |scratch, idx| {
                    let mut out = Vec::new();
                    scratch.apply_filters_into(
                        &decoded_batch[idx].1,
                        active_filters,
                        plan.entry.info.element_size,
                        &mut out,
                    )?;
                    Ok(out)
                },
                |start, encoded| {
                    for (rel, payload) in encoded.into_iter().enumerate() {
                        let coords = decoded_batch[start + rel].0.clone();
                        let prev = chunk_map.get(&coords).copied();
                        let loc = self.write_chunk_payload(
                            active_filters,
                            write_filter_mask,
                            prev,
                            &payload,
                            pending_frees,
                        )?;
                        chunk_map.insert(coords, loc);
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }

    fn decode_merge_partial(
        &mut self,
        plan: &SlabPlan<'_>,
        job: &PartialJob,
        slab_strides: &[u64],
        chunk_strides: &[u64],
    ) -> Result<Vec<u8>> {
        let stored_len = checked_usize(job.existing.size, "existing chunk size")?;
        let stored = read_exact_at(
            &mut self.file,
            plan.file_len,
            job.existing.address,
            stored_len,
        )?;
        let mut decoded = reverse_write_filters(
            &stored,
            &plan.entry.info.filters,
            job.existing.filter_mask,
            plan.entry.info.element_size,
            plan.chunk_bytes,
        )?;
        if decoded.len() != plan.chunk_bytes {
            return Err(Error::InvalidDefinition(format!(
                "decoded chunk size mismatch in dataset '{}': expected {} bytes, got {}",
                plan.key,
                plan.chunk_bytes,
                decoded.len()
            )));
        }
        copy_chunk_rows(
            plan.raw_bytes,
            &mut decoded,
            plan.entry.info.element_size,
            slab_strides,
            chunk_strides,
            &job.counts,
            0,
            job.src_elem,
            job.dst_elem,
            0,
        )?;
        Ok(decoded)
    }

    fn decode_merge_encode_partial(
        &mut self,
        scratch: &mut crate::filters::FilterScratch,
        plan: &SlabPlan<'_>,
        active_filters: &[FilterDescription],
        job: &PartialJob,
        slab_strides: &[u64],
        chunk_strides: &[u64],
    ) -> Result<Vec<u8>> {
        let decoded = self.decode_merge_partial(plan, job, slab_strides, chunk_strides)?;
        let mut out = Vec::new();
        scratch.apply_filters_into(
            &decoded,
            active_filters,
            plan.entry.info.element_size,
            &mut out,
        )?;
        Ok(out)
    }

    fn write_chunk_payload(
        &mut self,
        filters: &[FilterDescription],
        filter_mask: u32,
        prev: Option<ChunkLocation>,
        payload: &[u8],
        pending_frees: &mut Vec<(u64, u64)>,
    ) -> Result<ChunkLocation> {
        let size = u64::try_from(payload.len()).map_err(|_| {
            Error::InvalidDefinition("encoded chunk byte length exceeds u64 capacity".into())
        })?;
        let target_addr = match prev {
            Some(p)
                if !self.swmr_active
                    && filters.is_empty()
                    && p.filter_mask == filter_mask
                    && usize::try_from(p.size).ok() == Some(payload.len()) =>
            {
                p.address
            }
            Some(p) => {
                pending_frees.push((p.address, p.size));
                self.alloc_space(size)?
            }
            None => self.alloc_space(size)?,
        };
        self.file.seek(SeekFrom::Start(target_addr))?;
        self.file.write_all(payload)?;
        Ok(ChunkLocation {
            address: target_addr,
            size,
            filter_mask,
        })
    }

    fn patch_dataspace_shape_only(&mut self, key: &str, new_shape: &[u64]) -> Result<()> {
        let entry = self
            .datasets
            .get(key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        let header = entry.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!("dataset '{key}' uses a read-only object header"))
        })?;
        let shape_offset = entry.layout.dataspace_shape_offset.ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "dataset '{key}' has no patchable dataspace shape field"
            ))
        })?;
        let _ = find_header_chunk_index(header, shape_offset)?;

        self.with_mutation_guard(|this| {
            this.file.seek(SeekFrom::Start(shape_offset))?;
            for &dim in new_shape {
                this.file.write_all(&dim.to_le_bytes())?;
            }
            this.recompute_chunk_checksum_for_offset(header, shape_offset)?;
            let ds_addr = entry.info.address;
            for ds in this.datasets.values_mut() {
                if ds.info.address == ds_addr {
                    ds.info.shape = new_shape.to_vec();
                    if let Some(ref mut hdr) = ds.header {
                        for msg in &mut hdr.messages {
                            if msg.type_id == MSG_DATASPACE && shape_offset >= msg.payload_offset {
                                if let Ok(base) = usize::try_from(shape_offset - msg.payload_offset)
                                {
                                    for (i, &dim) in new_shape.iter().enumerate() {
                                        let pos = base + i * 8;
                                        if pos + 8 <= msg.payload.len() {
                                            msg.payload[pos..pos + 8]
                                                .copy_from_slice(&dim.to_le_bytes());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// Extend a dataset's logical dataspace shape along unlimited dimensions
    /// without allocating or rewriting chunks.
    pub fn extend_dataset_shape(&mut self, path: &str, new_shape: &[u64]) -> Result<()> {
        self.ensure_writable()?;
        let key = normalize_path(path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        if new_shape.len() != entry.info.shape.len() {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{key}' shape rank mismatch: expected {}, got {}",
                entry.info.shape.len(),
                new_shape.len()
            )));
        }
        for (d, (&old_dim, &new_dim)) in entry.info.shape.iter().zip(new_shape).enumerate() {
            if new_dim < old_dim {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{key}' dimension {d} cannot shrink from {old_dim} to {new_dim}"
                )));
            }
            if !entry.info.is_unlimited_dim(d) && new_dim != old_dim {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{key}' fixed dimension {d} cannot change from {old_dim} to {new_dim}"
                )));
            }
        }
        if new_shape == entry.info.shape.as_slice() {
            return Ok(());
        }
        self.patch_dataspace_shape_only(&key, new_shape)
    }

    /// Resize a chunked dataset's logical dataspace shape (growing or shrinking
    /// within `max_shape`), dropping out-of-bounds chunks and resetting
    /// truncated boundary chunk elements to the dataset's fill value.
    pub fn resize_dataset_shape(&mut self, path: &str, new_shape: &[u64]) -> Result<()> {
        self.ensure_writable()?;
        let key = normalize_path(path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        if new_shape.len() != entry.info.shape.len() {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{key}' shape rank mismatch: expected {}, got {}",
                entry.info.shape.len(),
                new_shape.len()
            )));
        }
        if new_shape == entry.info.shape.as_slice() {
            return Ok(());
        }
        let is_unallocated_scale = entry.info.chunk_shape.is_none()
            && entry.info.attribute("CLASS").is_some()
            && matches!(
                entry.layout.kind,
                LayoutKind::Contiguous { address } if address == UNDEFINED_ADDRESS
            );
        if is_unallocated_scale {
            return self.patch_dataspace_shape_only(&key, new_shape);
        }
        for (d, (&old_dim, &new_dim)) in entry.info.shape.iter().zip(new_shape).enumerate() {
            let max_allowed = entry
                .info
                .max_shape
                .as_ref()
                .and_then(|m| m.get(d).copied())
                .unwrap_or(old_dim);
            if new_dim > max_allowed {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{key}' dimension {d} resize to {new_dim} exceeds max_shape {max_allowed}"
                )));
            }
        }
        if entry.info.chunk_shape.is_none() {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{key}' is not chunked and cannot be resized"
            )));
        }
        let chunk_shape =
            entry.info.chunk_shape.clone().ok_or_else(|| {
                Error::InvalidDefinition(format!("dataset '{key}' is not chunked"))
            })?;
        if matches!(entry.layout.kind, LayoutKind::V4SingleChunk { .. }) {
            for (d, (&new_dim, &cs_dim)) in new_shape.iter().zip(&chunk_shape).enumerate() {
                if new_dim > cs_dim {
                    return Err(Error::UnsupportedFeature(format!(
                        "dataset '{key}' uses v4 SingleChunk layout and cannot extend past chunk dimension {d} ({cs_dim})"
                    )));
                }
            }
        }
        let shrinks = new_shape
            .iter()
            .zip(&entry.info.shape)
            .any(|(&n, &o)| n < o);
        if !shrinks {
            return self.patch_dataspace_shape_only(&key, new_shape);
        }

        let chunk_bytes = checked_chunk_bytes(&chunk_shape, entry.info.element_size)?;
        let header = entry.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!("dataset '{key}' uses a read-only object header"))
        })?;
        let shape_offset = entry.layout.dataspace_shape_offset.ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "dataset '{key}' has no patchable dataspace shape field"
            ))
        })?;
        let _ = find_header_chunk_index(header, shape_offset)?;

        match entry.layout.kind {
            LayoutKind::V3BTree {
                btree_address,
                btree_address_offset,
            } => {
                if btree_address == UNDEFINED_ADDRESS {
                    return self.patch_dataspace_shape_only(&key, new_shape);
                }
                let _ = find_header_chunk_index(header, btree_address_offset)?;
                let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
                let (mut chunk_map, old_btree_nodes) =
                    read_btree_v1_chunks(&mut self.file, file_len, btree_address, &chunk_shape)?;
                let rank = chunk_shape.len();
                let mut pending_frees = Vec::new();
                let mut dropped_coords = Vec::new();
                let mut boundary_coords = Vec::new();
                for (coords, loc) in &chunk_map {
                    let out_of_bounds =
                        (0..rank).any(|d| coords[d].saturating_mul(chunk_shape[d]) >= new_shape[d]);
                    if out_of_bounds {
                        dropped_coords.push(coords.clone());
                        pending_frees.push((loc.address, loc.size));
                        continue;
                    }
                    let straddles = !new_shape.contains(&0)
                        && (0..rank).any(|d| {
                            let start = coords[d].saturating_mul(chunk_shape[d]);
                            let end = start.saturating_add(chunk_shape[d]);
                            new_shape[d] < entry.info.shape[d]
                                && start < new_shape[d]
                                && end > new_shape[d]
                        });
                    if straddles {
                        boundary_coords.push((coords.clone(), *loc));
                    }
                }
                for coords in dropped_coords {
                    chunk_map.remove(&coords);
                }

                let (write_filter_mask, active_filters_cow) = effective_write_filters(&entry);
                let active_filters: Vec<FilterDescription> = active_filters_cow.into_owned();
                let mut decoded_boundaries = Vec::with_capacity(boundary_coords.len());
                for (coords, loc) in boundary_coords {
                    let stored_len = checked_usize(loc.size, "existing chunk size")?;
                    let stored = read_exact_at(&mut self.file, file_len, loc.address, stored_len)?;
                    let mut decoded = reverse_write_filters(
                        &stored,
                        &entry.info.filters,
                        loc.filter_mask,
                        entry.info.element_size,
                        chunk_bytes,
                    )?;
                    if decoded.len() != chunk_bytes {
                        return Err(Error::InvalidDefinition(format!(
                            "decoded chunk size mismatch in dataset '{key}': expected {chunk_bytes} bytes, got {}",
                            decoded.len()
                        )));
                    }
                    mask_shrunk_chunk_tail(
                        &mut decoded,
                        &coords,
                        &chunk_shape,
                        new_shape,
                        entry.info.element_size,
                        entry.info.fill_value.as_deref(),
                    )?;
                    let mut scratch = self.scratch_for(&key);
                    let mut encoded = Vec::new();
                    scratch.apply_filters_into(
                        &decoded,
                        &active_filters,
                        entry.info.element_size,
                        &mut encoded,
                    )?;
                    decoded_boundaries.push((coords, loc, encoded));
                }

                self.with_mutation_guard(|this| {
                    for (coords, prev, payload) in decoded_boundaries {
                        let new_loc = this.write_chunk_payload(
                            &active_filters,
                            write_filter_mask,
                            Some(prev),
                            &payload,
                            &mut pending_frees,
                        )?;
                        chunk_map.insert(coords, new_loc);
                    }
                    if this.swmr_active {
                        this.flush_or_sync()?;
                    }
                    let new_btree_addr = if chunk_map.is_empty() {
                        UNDEFINED_ADDRESS
                    } else {
                        let entries: Vec<(Vec<u64>, ChunkLocation)> =
                            chunk_map.into_iter().collect();
                        let node_size = crate::btree_v1_chunk_node_size(rank)?;
                        let est_nodes: usize = crate::btree_v1_level_widths(entries.len())
                            .into_iter()
                            .sum();
                        let est_len = checked_mul_u64(
                            u64::try_from(est_nodes).unwrap_or(0),
                            node_size,
                            "B-tree byte length",
                        )?;
                        let addr = this.alloc_space(est_len)?;
                        this.split_session_alloc(addr, est_nodes, node_size)?;
                        let bytes = encode_btree_v1_chunk_index_abs(&chunk_shape, &entries, addr)?;
                        this.file.seek(SeekFrom::Start(addr))?;
                        this.file.write_all(&bytes)?;
                        if this.swmr_active {
                            this.update_eof(this.eof)?;
                            this.flush_or_sync()?;
                        }
                        addr
                    };
                    this.patch_dataset_shape_and_btree(
                        &key,
                        new_shape,
                        btree_address_offset,
                        new_btree_addr,
                    )?;
                    if this.swmr_active {
                        this.flush_or_sync()?;
                    }
                    for (addr, len) in old_btree_nodes {
                        this.free_span(addr, len);
                    }
                    for (addr, len) in pending_frees {
                        this.free_span(addr, len);
                    }
                    let ds_addr = entry.info.address;
                    for ds in this.datasets.values_mut() {
                        if ds.info.address == ds_addr {
                            ds.info.shape = new_shape.to_vec();
                            if let LayoutKind::V3BTree {
                                btree_address: ref mut b,
                                ..
                            } = ds.layout.kind
                            {
                                *b = new_btree_addr;
                            }
                        }
                    }
                    Ok(())
                })
            }
            LayoutKind::V4SingleChunk {
                address,
                address_offset,
                filtered_size_offset,
                filter_mask_offset,
                chunk_size_len,
                filtered_size,
                filter_mask,
            } => {
                if address == UNDEFINED_ADDRESS {
                    return self.patch_dataspace_shape_only(&key, new_shape);
                }
                let _ = find_header_chunk_index(header, address_offset)?;
                if let Some(fs_off) = filtered_size_offset {
                    let _ = find_header_chunk_index(header, fs_off)?;
                }
                if let Some(fm_off) = filter_mask_offset {
                    let _ = find_header_chunk_index(header, fm_off)?;
                }
                let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
                let stored_len_u64 = if filtered_size_offset.is_some() {
                    filtered_size
                } else {
                    u64::try_from(chunk_bytes).map_err(|_| {
                        Error::InvalidDefinition("single chunk size exceeds u64".into())
                    })?
                };
                let stored_len = checked_usize(stored_len_u64, "existing single chunk size")?;
                let stored = read_exact_at(&mut self.file, file_len, address, stored_len)?;
                let mut decoded = reverse_write_filters(
                    &stored,
                    &entry.info.filters,
                    filter_mask,
                    entry.info.element_size,
                    chunk_bytes,
                )?;
                if decoded.len() != chunk_bytes {
                    return Err(Error::InvalidDefinition(format!(
                        "decoded chunk size mismatch in dataset '{key}': expected {chunk_bytes} bytes, got {}",
                        decoded.len()
                    )));
                }
                let zero_coords = vec![0u64; chunk_shape.len()];
                mask_shrunk_chunk_tail(
                    &mut decoded,
                    &zero_coords,
                    &chunk_shape,
                    new_shape,
                    entry.info.element_size,
                    entry.info.fill_value.as_deref(),
                )?;
                let (write_filter_mask, active_filters_cow) = effective_write_filters(&entry);
                let active_filters: Vec<FilterDescription> = active_filters_cow.into_owned();
                let mut scratch = self.scratch_for(&key);
                let mut encoded = Vec::new();
                scratch.apply_filters_into(
                    &decoded,
                    &active_filters,
                    entry.info.element_size,
                    &mut encoded,
                )?;
                if filtered_size_offset.is_some() {
                    let max_val = if chunk_size_len >= 8 {
                        u64::MAX
                    } else {
                        (1u64 << (u32::from(chunk_size_len) * 8)) - 1
                    };
                    if u64::try_from(encoded.len()).unwrap_or(u64::MAX) > max_val {
                        return Err(Error::UnsupportedFeature(format!(
                            "filtered single chunk size {} exceeds {chunk_size_len}-byte layout field",
                            encoded.len()
                        )));
                    }
                }
                let prev = ChunkLocation {
                    address,
                    size: stored_len_u64,
                    filter_mask,
                };
                let mut pending_frees = Vec::new();
                self.with_mutation_guard(|this| {
                    let new_loc = this.write_chunk_payload(
                        &active_filters,
                        write_filter_mask,
                        Some(prev),
                        &encoded,
                        &mut pending_frees,
                    )?;
                    if this.swmr_active {
                        this.update_eof(this.eof)?;
                        this.flush_or_sync()?;
                    }
                    this.patch_v4_single_chunk_header(
                        header,
                        shape_offset,
                        new_shape,
                        address_offset,
                        filtered_size_offset,
                        filter_mask_offset,
                        chunk_size_len,
                        new_loc,
                    )?;
                    for (addr, len) in pending_frees {
                        this.free_span(addr, len);
                    }
                    this.update_v4_single_chunk_entries(entry.info.address, new_shape, new_loc);
                    Ok(())
                })
            }
            _ => Err(Error::UnsupportedFeature(format!(
                "shrinking dataset '{key}' with its current chunk index layout is not supported"
            ))),
        }
    }

    /// Extend a 1-D unlimited dataset by appending fill-valued elements.
    pub fn extend_unlimited_zeros(&mut self, path: &str, new_len: u64) -> Result<()> {
        let key = normalize_path(path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        if entry.info.shape.len() != 1 || !entry.info.is_unlimited_dim(0) {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{key}' is not a 1-D unlimited dataset"
            )));
        }
        let old_len = entry.info.shape[0];
        if new_len <= old_len {
            return Ok(());
        }
        let add_elems = checked_usize(new_len - old_len, "dimension scale extension")?;
        let zeros = make_fill_buffer(
            add_elems.saturating_mul(entry.info.element_size),
            entry.info.fill_value.as_deref(),
            entry.info.element_size,
        );
        self.write_slab(&key, &[old_len], &[new_len - old_len], &zeros)
    }

    /// Return the discovered or committed datatype at `path`, if present.
    pub fn committed_datatype(&self, path: &str) -> Option<&Datatype> {
        let key = normalize_path(path);
        self.committed_datatypes.get(&key).map(|e| &e.datatype)
    }

    /// Return the HDF5 object-header address of a committed datatype at `path`, if present.
    pub fn committed_datatype_address(&self, path: &str) -> Option<u64> {
        let key = normalize_path(path);
        self.committed_datatypes.get(&key).map(|e| e.address)
    }

    /// Commit (persist) a named HDF5 datatype (`H5Tcommit`) at `path`.
    ///
    /// If an identical committed datatype already exists at `path`, its existing
    /// object-header address is returned without creating duplicate links. If a
    /// different committed datatype or another HDF5 object already occupies `path`,
    /// an error is returned.
    pub fn commit_datatype(&mut self, path: &str, datatype: Datatype) -> Result<u64> {
        self.ensure_writable()?;
        let key = normalize_path(path);
        if key.is_empty() {
            return Err(Error::InvalidDefinition(
                "committed datatype path must not be empty".into(),
            ));
        }
        Self::validate_path_segments(&key, path)?;
        if let Some(existing) = self.committed_datatypes.get(&key) {
            if existing.datatype == datatype {
                return Ok(existing.address);
            }
            return Err(Error::InvalidDefinition(format!(
                "committed datatype '{key}' already exists with a different definition"
            )));
        }
        if self.datasets.contains_key(&key) || self.groups.contains_key(&key) {
            return Err(Error::InvalidDefinition(format!(
                "HDF5 object '{key}' already exists"
            )));
        }
        if let Some(parent) = parent_path(&key) {
            self.validate_group_path_creatable(parent)?;
        }
        let header_bytes = encode_committed_datatype_header(&datatype, 1)?;
        let hdr_len = u64::try_from(header_bytes.len())
            .map_err(|_| Error::InvalidDefinition("committed datatype header overflow".into()))?;
        let dt_addr = self.with_mutation_guard(|this| {
            if let Some(parent) = parent_path(&key) {
                this.ensure_group_path(parent)?;
            }
            let addr = this.alloc_space(hdr_len)?;
            this.file.seek(SeekFrom::Start(addr))?;
            this.file.write_all(&header_bytes)?;

            let parent_key = parent_path(&key).unwrap_or("").to_string();
            let link_name = path_basename(&key).to_string();
            let link_payload = this.encode_group_link_message(&parent_key, &link_name, addr)?;
            this.append_group_message(&parent_key, MSG_LINK, link_payload)?;

            this.reader_state.invalidate();
            this.committed_datatypes.insert(
                key.clone(),
                CommittedDatatypeEntry {
                    address: addr,
                    datatype,
                },
            );
            Ok(addr)
        })?;
        Ok(dt_addr)
    }

    /// Add a brand-new dataset to an existing root or nested group without
    /// moving or rewriting existing datasets' chunks.
    pub fn add_dataset(
        &mut self,
        def: &StreamingDatasetDef,
        raw_data: Option<&[u8]>,
        target_addresses: &BTreeMap<String, u64>,
    ) -> Result<u64> {
        self.ensure_writable()?;
        def.validate()?;
        let key = normalize_path(&def.name);
        if self.datasets.contains_key(&key)
            || self.groups.contains_key(&key)
            || self.committed_datatypes.contains_key(&key)
        {
            return Err(Error::InvalidDefinition(format!(
                "HDF5 object '{key}' already exists"
            )));
        }
        let committed_datatype_addr = if let Some(dt_path) = def.committed_datatype_name() {
            let dt_key = normalize_path(dt_path);
            let entry = self.committed_datatypes.get(&dt_key).ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "dataset '{key}' references unknown committed datatype '{dt_key}'"
                ))
            })?;
            if entry.datatype != def.datatype {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{key}' datatype does not match committed datatype '{dt_key}'"
                )));
            }
            Some(entry.address)
        } else {
            None
        };
        let element_size = datatype_element_size(&def.datatype)?;
        let filters =
            validate_writer_filters_raw(&def.layout, &def.shape, &def.filters, element_size)?;
        if let Some(profile) = self.options.archival_profile.as_ref() {
            profile.validate_dataset_constraints(&key, &def.layout, &filters, None)?;
        }
        let fill_time = def.fill_time.unwrap_or(FillTime::IfSet);
        let alloc_time = def.alloc_time.unwrap_or(match def.layout {
            PlannedLayout::Compact => AllocTime::Early,
            PlannedLayout::Contiguous => AllocTime::Late,
            PlannedLayout::Chunked { .. } | PlannedLayout::Virtual(_) => AllocTime::Incremental,
        });
        if matches!(
            def.layout,
            PlannedLayout::Compact | PlannedLayout::Virtual(_)
        ) {
            return Err(Error::UnsupportedFeature(
                "appending compact or virtual datasets is not supported".into(),
            ));
        }

        if let Some(parent) = parent_path(&key) {
            self.validate_group_path_creatable(parent)?;
        }

        let ds_deflate_profile = def.deflate_profile.unwrap_or(self.options.deflate_profile);
        let ds_addr = self.with_mutation_guard(|this| {
            if let Some(parent) = parent_path(&key) {
                this.ensure_group_path(parent)?;
            }

            let materialize_early_fill = raw_data.is_none()
                && !def.unallocated
                && alloc_time == AllocTime::Early
                && fill_time == FillTime::Always
                && !def.shape.contains(&0);
            let early_fill_buf = if materialize_early_fill {
                let expected = expected_data_len(&def.shape, element_size)?;
                Some(make_fill_buffer(
                    expected,
                    def.fill_value.as_deref(),
                    element_size,
                ))
            } else {
                None
            };
            let effective_raw = raw_data.or(early_fill_buf.as_deref());
            let (layout_address, contiguous_size) = match &def.layout {
                PlannedLayout::Contiguous => {
                    let expected = expected_data_len(&def.shape, element_size)?;
                    let size_u64 = u64::try_from(expected)
                        .map_err(|_| Error::InvalidDefinition("contiguous size overflow".into()))?;
                    if def.unallocated && effective_raw.is_some_and(|bytes| !bytes.is_empty()) {
                        return Err(Error::InvalidDefinition(format!(
                            "unallocated dataset '{key}' cannot accept non-empty raw data"
                        )));
                    }
                    let addr = match effective_raw {
                        Some(bytes) => {
                            if bytes.len() != expected {
                                return Err(Error::DataLengthMismatch {
                                    context: format!("dataset '{key}'"),
                                    expected,
                                    actual: bytes.len(),
                                });
                            }
                            if bytes.is_empty() || def.unallocated {
                                UNDEFINED_ADDRESS
                            } else {
                                let addr = this.alloc_space(size_u64)?;
                                this.file.seek(SeekFrom::Start(addr))?;
                                this.file.write_all(bytes)?;
                                addr
                            }
                        }
                        None if def.unallocated
                            || def.fill_value.is_some()
                            || fill_time == FillTime::Never =>
                        {
                            UNDEFINED_ADDRESS
                        }
                        None => {
                            return Err(Error::InvalidDefinition(format!(
                                "dataset '{key}' has no raw data"
                            )));
                        }
                    };
                    (addr, size_u64)
                }
                PlannedLayout::Chunked { chunk_shape } => {
                    let addr = match effective_raw {
                        Some(bytes) if !def.shape.contains(&0) => {
                            let expected = expected_data_len(&def.shape, element_size)?;
                            if bytes.len() != expected {
                                return Err(Error::DataLengthMismatch {
                                    context: format!("dataset '{key}'"),
                                    expected,
                                    actual: bytes.len(),
                                });
                            }
                            let chunk_cursor = align_u64(this.eof, 8);
                            let (chunks_bytes, entries) = crate::encode_chunked_raw_abs(
                                bytes,
                                &def.shape,
                                chunk_shape,
                                element_size,
                                &filters,
                                def.fill_value.as_deref(),
                                chunk_cursor,
                                ds_deflate_profile,
                            )?;
                            let data_end = checked_add_u64(
                                chunk_cursor,
                                u64::try_from(chunks_bytes.len()).map_err(|_| {
                                    Error::InvalidDefinition("chunk bytes overflow".into())
                                })?,
                                "chunk data end",
                            )?;
                            this.file.seek(SeekFrom::Start(chunk_cursor))?;
                            this.file.write_all(&chunks_bytes)?;
                            let btree_addr = align_u64(data_end, 8);
                            let btree_bytes =
                                encode_btree_v1_chunk_index_abs(chunk_shape, &entries, btree_addr)?;
                            this.file.seek(SeekFrom::Start(btree_addr))?;
                            this.file.write_all(&btree_bytes)?;
                            this.eof = align_u64(
                                checked_add_u64(
                                    btree_addr,
                                    u64::try_from(btree_bytes.len()).map_err(|_| {
                                        Error::InvalidDefinition("B-tree overflow".into())
                                    })?,
                                    "B-tree end",
                                )?,
                                8,
                            );
                            btree_addr
                        }
                        _ => UNDEFINED_ADDRESS,
                    };
                    (addr, 0u64)
                }
                PlannedLayout::Compact | PlannedLayout::Virtual(_) => unreachable!("checked above"),
            };

            let mut targets = target_addresses.clone();
            for (p, entry) in &this.datasets {
                targets.entry(p.clone()).or_insert(entry.info.address);
            }
            for (p, g) in &this.groups {
                targets.entry(p.clone()).or_insert(g.address);
            }
            for (p, dt) in &this.committed_datatypes {
                targets.entry(p.clone()).or_insert(dt.address);
            }
            let mut heap_objects = Vec::new();
            let planned_attrs =
                plan_attribute_list(def.attributes.iter(), &targets, &mut heap_objects)?;
            let written_heap = this.write_global_heap_objects(&heap_objects)?;
            let heap = written_heap.layout();

            let header_bytes = encode_dataset_header_raw_with_committed(
                &def.datatype,
                committed_datatype_addr,
                &def.shape,
                def.max_shape.as_deref(),
                &def.layout,
                &filters,
                def.fill_value.as_deref(),
                fill_time,
                alloc_time,
                contiguous_size,
                &[],
                layout_address,
                None,
                &planned_attrs,
                heap,
                false,
                1,
            )?;
            let hdr_len = u64::try_from(header_bytes.len())
                .map_err(|_| Error::InvalidDefinition("dataset header overflow".into()))?;
            let dataset_addr = this.alloc_space(hdr_len)?;
            this.file.seek(SeekFrom::Start(dataset_addr))?;
            this.file.write_all(&header_bytes)?;

            let parent_key = parent_path(&key).unwrap_or("").to_string();
            let link_name = path_basename(&key).to_string();
            let link_payload =
                this.encode_group_link_message(&parent_key, &link_name, dataset_addr)?;
            this.append_group_message(&parent_key, MSG_LINK, link_payload)?;

            this.reader_state.invalidate();
            let file_len = this.file.seek(SeekFrom::End(0))?;
            let mut dummy_groups = BTreeMap::new();
            let mut dummy_datasets = BTreeMap::new();
            let mut dummy_committed = BTreeMap::new();
            let mut active_stack = BTreeSet::new();
            let mut ro_reason = None;
            walk_object(
                &mut this.file,
                file_len,
                &key,
                dataset_addr,
                &mut active_stack,
                &mut dummy_groups,
                &mut dummy_datasets,
                &mut dummy_committed,
                &mut this.reader_state,
                &mut ro_reason,
            )?;
            if let Some(entry) = dummy_datasets.remove(&key) {
                this.datasets.insert(key.clone(), entry);
            }
            Ok(dataset_addr)
        })?;
        if let Some(profile) = def.deflate_profile {
            self.dataset_deflate_profiles.insert(key, profile);
        }
        Ok(ds_addr)
    }

    /// Create a group path (and any missing intermediate groups) in place without
    /// modifying existing datasets or chunk payloads.
    pub fn create_group(&mut self, path: &str) -> Result<()> {
        self.ensure_writable()?;
        let key = normalize_path(path);
        if key.is_empty() {
            return Ok(());
        }
        Self::validate_path_segments(&key, path)?;
        if self.groups.contains_key(&key) {
            return Ok(());
        }
        self.validate_group_path_creatable(&key)?;
        self.with_mutation_guard(|this| this.ensure_group_path(&key))
    }

    /// Add or replace an attribute on an existing dataset or group (pass `""`
    /// or `"/"` for the root group), preserving existing `OCHK` continuation
    /// blocks and keeping the object's base `OHDR` address fixed.
    pub fn set_attribute(&mut self, path: &str, attr: &AttributeBuilder) -> Result<()> {
        self.ensure_writable()?;
        attr.validate()?;
        let key = normalize_path(path);
        let (is_dataset, obj_addr, header) = self.lookup_editable_header(&key)?;

        let mut targets = BTreeMap::new();
        for (p, entry) in &self.datasets {
            targets.entry(p.clone()).or_insert(entry.info.address);
        }
        for (p, g) in &self.groups {
            targets.entry(p.clone()).or_insert(g.address);
        }
        let mut heap_objects = Vec::new();
        let planned = plan_attribute_list(std::iter::once(attr), &targets, &mut heap_objects)?;
        let target_name = attr.name().to_string();
        let preview_payload = encode_attribute_message(&planned[0], HeapLayout::PLACEHOLDER)?;
        let upsert_plan =
            self.plan_attribute_upsert(&header, &target_name, &preview_payload, &key)?;

        self.with_mutation_guard(|this| {
            let written_heap = this.write_global_heap_objects(&heap_objects)?;
            let attr_payload = encode_attribute_message(&planned[0], written_heap.layout())?;
            this.apply_attribute_upsert(&header, upsert_plan, attr_payload)?;
            this.reader_state.invalidate();
            if is_dataset {
                this.refresh_dataset_by_address(&key, obj_addr)?;
            } else {
                this.refresh_group(&key, obj_addr)?;
            }
            Ok(())
        })
    }

    /// Rename an attribute on an existing dataset or group in place (preserving
    /// its datatype, dataspace, and raw payload including any global-heap refs).
    /// Reuses the existing slot when the new name fits, or marks the old slot
    /// `MSG_NIL` and inserts into a free `MSG_NIL` / `OCHK` slot otherwise.
    pub fn rename_attribute(&mut self, path: &str, old_name: &str, new_name: &str) -> Result<()> {
        self.ensure_writable()?;
        crate::validate_name(new_name)?;
        if old_name == new_name {
            return Ok(());
        }
        let key = normalize_path(path);
        let (is_dataset, obj_addr, header) = self.lookup_editable_header(&key)?;
        reject_dense_attributes(&header, &key)?;
        let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
        self.reader_state
            .ensure_for_header(&mut self.file, file_len, &header)?;

        let mut old_msg: Option<ParsedMessage> = None;
        for msg in &header.messages {
            if msg.type_id != MSG_ATTRIBUTE {
                continue;
            }
            let parsed = parse_attribute_payload(&msg.payload, &mut self.reader_state.reader)?;
            if parsed.name == new_name {
                return Err(Error::InvalidDefinition(format!(
                    "attribute '{new_name}' already exists on '{key}'"
                )));
            }
            if parsed.name == old_name {
                if (msg.flags & MSG_FLAG_SHARED) != 0 {
                    return Err(Error::UnsupportedFeature(format!(
                        "renaming shared attribute '{old_name}' on '{key}' is not supported"
                    )));
                }
                old_msg = Some(msg.clone());
            }
        }
        let target = old_msg.ok_or_else(|| {
            Error::InvalidDefinition(format!("attribute '{old_name}' not found on '{key}'"))
        })?;
        let new_payload = rewrite_attribute_payload_name(&target.payload, new_name)?;
        let hdr_len = if header.track_order { 6usize } else { 4usize };
        let new_total_len = hdr_len + new_payload.len();
        let _ = u16::try_from(new_payload.len())
            .map_err(|_| Error::InvalidDefinition("renamed attribute exceeds 64 KiB".into()))?;

        let plan = if target.msg_total_len >= new_total_len
            && (target.msg_total_len - new_total_len == 0
                || target.msg_total_len - new_total_len >= hdr_len)
        {
            AttributeUpsertPlan::InPlace {
                msg_offset: target.msg_offset,
                msg_total_len: target.msg_total_len,
                chunk_index: target.chunk_index,
                creation_order: target.creation_order,
                rem: target.msg_total_len - new_total_len,
                next_attr_info_ci: None,
            }
        } else {
            self.plan_attribute_upsert(&header, old_name, &new_payload, &key)?
        };

        self.with_mutation_guard(|this| {
            this.apply_attribute_upsert(&header, plan, new_payload)?;
            this.reader_state.invalidate();
            if is_dataset {
                this.refresh_dataset_by_address(&key, obj_addr)?;
            } else {
                this.refresh_group(&key, obj_addr)?;
            }
            Ok(())
        })
    }

    /// Remove an existing dataset hard link from its parent group header by
    /// overwriting the link message with `MSG_NIL` and dropping its cached entry.
    pub fn remove_dataset_link(&mut self, path: &str) -> Result<()> {
        self.ensure_writable()?;
        let key = normalize_path(path);
        if key.is_empty() {
            return Err(Error::InvalidDefinition(
                "cannot unlink root group '/'".into(),
            ));
        }
        Self::validate_path_segments(&key, path)?;
        if !self.datasets.contains_key(&key) {
            return Err(Error::InvalidDefinition(format!(
                "HDF5 dataset '{key}' not found"
            )));
        }
        let parent_key = parent_path(&key).unwrap_or("").to_string();
        let leaf = path_basename(&key).to_string();
        let (parent_addr, parent_hdr) = {
            let (addr, hdr) = self.editable_group_header(&parent_key)?;
            (addr, hdr.clone())
        };
        let link_msg = find_hard_link_message(&parent_hdr, &leaf)?;
        let nil_msg = encode_nil_header_message(link_msg.msg_total_len, parent_hdr.track_order)?;
        self.with_mutation_guard(|this| {
            this.file.seek(SeekFrom::Start(link_msg.msg_offset))?;
            this.file.write_all(&nil_msg)?;
            this.recompute_chunk_checksum(&parent_hdr.chunks[link_msg.chunk_index])?;
            this.refresh_group(&parent_key, parent_addr)?;
            this.datasets.remove(&key);
            Ok(())
        })
    }

    /// Rename a hard link (dataset, group, or committed datatype) in place,
    /// keeping the target object header address and all raw data untouched.
    /// Supports both same-group renames and moves across existing groups.
    pub fn rename_link(&mut self, old_path: &str, new_path: &str) -> Result<()> {
        self.ensure_writable()?;
        let old_key = normalize_path(old_path);
        let new_key = normalize_path(new_path);
        if old_key.is_empty() || new_key.is_empty() {
            return Err(Error::InvalidDefinition(
                "cannot rename root group '/'".into(),
            ));
        }
        Self::validate_path_segments(&old_key, old_path)?;
        Self::validate_path_segments(&new_key, new_path)?;
        if old_key == new_key {
            return Ok(());
        }
        if self.datasets.contains_key(&new_key) || self.groups.contains_key(&new_key) {
            return Err(Error::InvalidDefinition(format!(
                "HDF5 object '{new_key}' already exists"
            )));
        }
        let is_group = self.groups.contains_key(&old_key);
        let is_dataset = self.datasets.contains_key(&old_key);
        if !is_group && !is_dataset {
            return Err(Error::InvalidDefinition(format!(
                "HDF5 object '{old_key}' not found"
            )));
        }
        if is_group && new_key.starts_with(&format!("{old_key}/")) {
            return Err(Error::InvalidDefinition(format!(
                "cannot move group '{old_key}' inside itself ('{new_key}')"
            )));
        }

        let old_parent_key = parent_path(&old_key).unwrap_or("").to_string();
        let old_leaf = path_basename(&old_key).to_string();
        let new_parent_key = parent_path(&new_key).unwrap_or("").to_string();
        let new_leaf = path_basename(&new_key).to_string();
        crate::validate_name(&new_leaf)?;
        if let Some(new_parent) = self.groups.get(&new_parent_key) {
            if group_has_link(new_parent, &new_leaf)? {
                return Err(Error::InvalidDefinition(format!(
                    "HDF5 object '{new_key}' already exists"
                )));
            }
        }
        if old_parent_key != new_parent_key {
            self.validate_group_path_creatable(&new_parent_key)?;
        }

        let (old_parent_addr, old_parent_hdr) = {
            let (addr, hdr) = self.editable_group_header(&old_parent_key)?;
            (addr, hdr.clone())
        };
        let link_msg = find_hard_link_message(&old_parent_hdr, &old_leaf)?;
        let (target_addr, orig_co) = parse_hard_link_target_and_order(&link_msg.payload)?;

        self.with_mutation_guard(|this| {
            if old_parent_key == new_parent_key {
                let new_payload =
                    crate::encode_hard_link_message_with_order(&new_leaf, target_addr, orig_co)?;
                let hdr_len = if old_parent_hdr.track_order {
                    6usize
                } else {
                    4usize
                };
                let new_total_len = hdr_len + new_payload.len();
                // Fast path 1: overwrite the existing link slot (+ optional MSG_NIL).
                if link_msg.msg_total_len >= new_total_len
                    && (link_msg.msg_total_len - new_total_len == 0
                        || link_msg.msg_total_len - new_total_len >= hdr_len)
                {
                    let rem = link_msg.msg_total_len - new_total_len;
                    let mut buf = Vec::with_capacity(link_msg.msg_total_len);
                    push_raw_header_message(
                        &mut buf,
                        &RawHeaderMessage {
                            type_id: MSG_LINK,
                            flags: link_msg.flags,
                            creation_order: link_msg.creation_order,
                            payload: new_payload,
                        },
                        old_parent_hdr.track_order,
                    )?;
                    if rem >= hdr_len {
                        push_raw_header_message(
                            &mut buf,
                            &RawHeaderMessage {
                                type_id: MSG_NIL,
                                flags: 0,
                                creation_order: old_parent_hdr.track_order.then_some(0),
                                payload: vec![0u8; rem - hdr_len],
                            },
                            old_parent_hdr.track_order,
                        )?;
                    }
                    this.file.seek(SeekFrom::Start(link_msg.msg_offset))?;
                    this.file.write_all(&buf)?;
                    this.recompute_chunk_checksum(&old_parent_hdr.chunks[link_msg.chunk_index])?;
                    this.refresh_group(&old_parent_key, old_parent_addr)?;
                } else {
                    // Replace old link message inside parent group header (reusing free space).
                    this.replace_group_link_message(&old_parent_key, &old_leaf, new_payload)?;
                }
            } else {
                // Cross-group move: ensure destination exists, insert new link, NIL old link.
                if let Some(parent) = parent_path(&new_key) {
                    this.ensure_group_path(parent)?;
                }
                let dst_payload =
                    this.encode_group_link_message(&new_parent_key, &new_leaf, target_addr)?;
                this.insert_group_link_message(&new_parent_key, dst_payload)?;
                // Re-fetch old_parent after destination updates: creating an
                // intermediate group may relocate an ancestor group's OHDR and
                // free its previous header chunks.
                let (active_addr, active_hdr) = {
                    let (addr, hdr) = this.editable_group_header(&old_parent_key)?;
                    (addr, hdr.clone())
                };
                let active_link_msg = find_hard_link_message(&active_hdr, &old_leaf)?;
                let nil_msg = encode_nil_header_message(
                    active_link_msg.msg_total_len,
                    active_hdr.track_order,
                )?;
                this.file
                    .seek(SeekFrom::Start(active_link_msg.msg_offset))?;
                this.file.write_all(&nil_msg)?;
                this.recompute_chunk_checksum(&active_hdr.chunks[active_link_msg.chunk_index])?;
                this.refresh_group(&old_parent_key, active_addr)?;
            }

            // Re-key cached dataset/group entries without re-reading payload bytes.
            if is_dataset {
                if let Some(mut entry) = this.datasets.remove(&old_key) {
                    entry.info.path.clone_from(&new_key);
                    this.datasets.insert(new_key, entry);
                }
            } else {
                let prefix = format!("{old_key}/");
                let moved_groups: Vec<String> = this
                    .groups
                    .keys()
                    .filter(|k| *k == &old_key || k.starts_with(&prefix))
                    .cloned()
                    .collect();
                for gkey in moved_groups {
                    if let Some(g) = this.groups.remove(&gkey) {
                        let target = if gkey == old_key {
                            new_key.clone()
                        } else {
                            format!("{new_key}/{}", &gkey[prefix.len()..])
                        };
                        this.groups.insert(target, g);
                    }
                }
                let moved_ds: Vec<String> = this
                    .datasets
                    .keys()
                    .filter(|k| k.starts_with(&prefix))
                    .cloned()
                    .collect();
                for dkey in moved_ds {
                    if let Some(mut e) = this.datasets.remove(&dkey) {
                        let target = format!("{new_key}/{}", &dkey[prefix.len()..]);
                        e.info.path.clone_from(&target);
                        this.datasets.insert(target, e);
                    }
                }
            }
            Ok(())
        })
    }

    /// Flush EOF and buffered metadata writes to the underlying storage
    /// (`H5Fflush` / `nc_sync` equivalent).
    pub fn sync(&mut self) -> Result<()> {
        if self.read_only_reason.is_none() {
            self.update_eof(self.eof)?;
        }
        self.file.flush()?;
        if let Some(sync_fn) = self.sync_fn {
            sync_fn(&mut self.file.inner)?;
        }
        Ok(())
    }

    /// Return the HDF5 superblock base address (the userblock byte length).
    pub fn base_address(&self) -> u64 {
        self.file.base_address
    }

    /// Read raw file bytes at logical offset `offset` (relative to `base_address`) into `dst`.
    pub fn read_raw_range(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(dst)?;
        Ok(())
    }

    /// Read raw physical file bytes at physical `offset` (including any `[0..base_address)`
    /// userblock prefix) into `dst`.
    pub fn read_physical_range(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.file.inner.seek(SeekFrom::Start(offset))?;
        self.file.inner.read_exact(dst)?;
        Ok(())
    }

    /// Delete an attribute from an existing dataset or group by overwriting its
    /// header message with a same-sized `MSG_NIL` record and recomputing only
    /// the affected `OHDR`/`OCHK` checksum. Returns `true` if deleted.
    pub fn delete_attribute(&mut self, path: &str, name: &str) -> Result<bool> {
        self.ensure_writable()?;
        let key = normalize_path(path);
        let (is_dataset, obj_addr, header) = self.lookup_editable_header(&key)?;
        reject_dense_attributes(&header, &key)?;
        let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
        self.reader_state
            .ensure_for_header(&mut self.file, file_len, &header)?;

        let mut match_msg: Option<&ParsedMessage> = None;
        for msg in &header.messages {
            if msg.type_id != MSG_ATTRIBUTE {
                continue;
            }
            let parsed = parse_attribute_payload(&msg.payload, &mut self.reader_state.reader)?;
            if parsed.name == name {
                if (msg.flags & MSG_FLAG_SHARED) != 0 {
                    return Err(Error::UnsupportedFeature(format!(
                        "deleting shared attribute '{name}' in object header '{key}' is not supported"
                    )));
                }
                match_msg = Some(msg);
                break;
            }
        }
        let Some(target) = match_msg.cloned() else {
            return Ok(false);
        };
        let nil_msg = encode_nil_header_message(target.msg_total_len, header.track_order)?;

        self.with_mutation_guard(|this| {
            this.file.seek(SeekFrom::Start(target.msg_offset))?;
            this.file.write_all(&nil_msg)?;
            this.recompute_chunk_checksum(&header.chunks[target.chunk_index])?;
            this.reader_state.invalidate();
            if is_dataset {
                this.refresh_dataset_by_address(&key, obj_addr)?;
            } else {
                this.refresh_group(&key, obj_addr)?;
            }
            Ok(true)
        })
    }

    /// Append `(target_address, dim_index)` to a dimension scale's
    /// `REFERENCE_LIST` attribute in place via an `OCHK` continuation block,
    /// keeping the scale's base `OHDR` address fixed.
    pub fn append_reference_list_entry(
        &mut self,
        scale_path: &str,
        target_address: u64,
        dim_index: u32,
    ) -> Result<()> {
        self.ensure_writable()?;
        let key = normalize_path(scale_path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dimension scale '{key}' not found")))?
            .clone();
        let header = entry.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "dimension scale '{key}' uses a read-only object header"
            ))
        })?;
        reject_dense_attributes(header, &key)?;
        let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
        self.reader_state
            .ensure_for_header(&mut self.file, file_len, header)?;

        let mut entries: Vec<(u64, u32)> = Vec::new();
        let mut saw_ref_list = false;
        for msg in &header.messages {
            if msg.type_id != MSG_ATTRIBUTE {
                continue;
            }
            if (msg.flags & MSG_FLAG_SHARED) != 0 {
                return Err(Error::UnsupportedFeature(
                    "shared attribute messages are not supported by append_reference_list_entry"
                        .into(),
                ));
            }
            let attr = parse_attribute_payload(&msg.payload, &mut self.reader_state.reader)?;
            if attr.name == "REFERENCE_LIST" {
                if saw_ref_list {
                    return Err(Error::InvalidDefinition(
                        "duplicate REFERENCE_LIST attribute in dimension scale header".into(),
                    ));
                }
                validate_reference_list_layout(&attr.datatype, &attr.raw_data)?;
                for chunk in attr.raw_data.chunks_exact(16) {
                    let addr = read_u64_le(&chunk[..8])?;
                    let dim = read_u32_le(&chunk[8..12])?;
                    entries.push((addr, dim));
                }
                saw_ref_list = true;
            }
        }
        entries.push((target_address, dim_index));

        let mut raw = Vec::with_capacity(entries.len() * 16);
        for (addr, dim) in &entries {
            let start = raw.len();
            raw.extend_from_slice(&addr.to_le_bytes());
            raw.extend_from_slice(&dim.to_le_bytes());
            raw.resize(start + 16, 0);
        }
        let attr_builder = AttributeBuilder::new(
            "REFERENCE_LIST",
            crate::reference_list_datatype(),
            vec![u64::try_from(entries.len()).unwrap_or(0)],
            raw,
        );
        let mut dummy_heap = Vec::new();
        let planned = plan_attribute_list(
            std::iter::once(&attr_builder),
            &BTreeMap::new(),
            &mut dummy_heap,
        )?;
        let attr_payload = encode_attribute_message(&planned[0], HeapLayout::PLACEHOLDER)?;
        let upsert_plan =
            self.plan_attribute_upsert(header, "REFERENCE_LIST", &attr_payload, &key)?;

        self.with_mutation_guard(|this| {
            this.apply_attribute_upsert(header, upsert_plan, attr_payload)?;
            this.reader_state.invalidate();
            this.refresh_dataset_by_address(&key, entry.info.address)?;
            Ok(())
        })
    }

    fn lookup_editable_header(&self, key: &str) -> Result<(bool, u64, ParsedHeader)> {
        if let Some(ds) = self.datasets.get(key) {
            let hdr = ds.header.clone().ok_or_else(|| {
                Error::UnsupportedFeature(format!("dataset '{key}' uses a read-only object header"))
            })?;
            return Ok((true, ds.info.address, hdr));
        }
        if let Some(g) = self.groups.get(key) {
            let hdr = g.header.clone().ok_or_else(|| {
                Error::UnsupportedFeature(format!("group '{key}' uses a read-only object header"))
            })?;
            return Ok((false, g.address, hdr));
        }
        Err(Error::InvalidDefinition(format!(
            "HDF5 object '{key}' not found"
        )))
    }

    fn plan_attribute_upsert(
        &mut self,
        header: &ParsedHeader,
        attr_name: &str,
        attr_payload: &[u8],
        key: &str,
    ) -> Result<AttributeUpsertPlan> {
        let attr_info_max_ci_offset = reject_dense_attributes(header, key)?;
        let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
        self.reader_state
            .ensure_for_header(&mut self.file, file_len, header)?;
        let mut existing_msg: Option<&ParsedMessage> = None;
        let mut max_creation_order: Option<u16> = None;
        for msg in &header.messages {
            if let Some(co) = msg.creation_order {
                max_creation_order = Some(max_creation_order.map_or(co, |m| m.max(co)));
            }
            if msg.type_id != MSG_ATTRIBUTE || (msg.flags & MSG_FLAG_SHARED) != 0 {
                continue;
            }
            let attr = parse_attribute_payload(&msg.payload, &mut self.reader_state.reader)?;
            if attr.name == attr_name {
                if existing_msg.is_some() {
                    return Err(Error::InvalidDefinition(format!(
                        "duplicate '{attr_name}' attribute in object header '{key}'"
                    )));
                }
                existing_msg = Some(msg);
            }
        }

        let track_order = header.track_order;
        let hdr_len = if track_order { 6usize } else { 4usize };
        let cont_msg_len = hdr_len + 16;
        let new_total_len = hdr_len + attr_payload.len();
        let new_attr_co = if track_order {
            if let Some(prev) = existing_msg.and_then(|m| m.creation_order) {
                Some(prev)
            } else if let Some((_, max_ci)) = attr_info_max_ci_offset {
                Some(max_ci)
            } else {
                Some(max_creation_order.map_or(0, |m| m.saturating_add(1)))
            }
        } else {
            None
        };

        // Validate message payload fits in a v2 header message size field (u16).
        let _ = u16::try_from(attr_payload.len())
            .map_err(|_| Error::InvalidDefinition("attribute message exceeds 64 KiB".into()))?;

        // Fast path 1: overwrite existing message slot in place (+ optional MSG_NIL).
        if let Some(prev) = existing_msg {
            if prev.msg_total_len >= new_total_len {
                let rem = prev.msg_total_len - new_total_len;
                if rem == 0 || rem >= hdr_len {
                    return Ok(AttributeUpsertPlan::InPlace {
                        msg_offset: prev.msg_offset,
                        msg_total_len: prev.msg_total_len,
                        chunk_index: prev.chunk_index,
                        creation_order: new_attr_co,
                        rem,
                        next_attr_info_ci: None,
                    });
                }
            }
        }

        // Fast path 0 (new attribute): reuse an existing MSG_NIL hole in place so
        // repeated delete+add cycles do not grow the object header or file.
        if existing_msg.is_none() {
            let next_ci = if let Some((max_ci_off, max_ci)) = attr_info_max_ci_offset {
                let bumped = max_ci.checked_add(1).ok_or_else(|| {
                    Error::InvalidDefinition(
                        "MSG_ATTRIBUTE_INFO maximum creation index overflow".into(),
                    )
                })?;
                Some((max_ci_off, bumped))
            } else {
                None
            };
            if let Some(nil_slot) = header.messages.iter().find(|m| {
                m.type_id == MSG_NIL
                    && m.msg_total_len >= new_total_len
                    && (m.msg_total_len - new_total_len == 0
                        || m.msg_total_len - new_total_len >= hdr_len)
            }) {
                return Ok(AttributeUpsertPlan::InPlace {
                    msg_offset: nil_slot.msg_offset,
                    msg_total_len: nil_slot.msg_total_len,
                    chunk_index: nil_slot.chunk_index,
                    creation_order: new_attr_co,
                    rem: nil_slot.msg_total_len - new_total_len,
                    next_attr_info_ci: next_ci,
                });
            }
        }

        // Fast path 2: existing attribute sits alone in a leaf OCHK chunk (no
        // outgoing MSG_CONTINUATION pointers) — swap OCHK and free the old
        // block so continuation depth stays bounded without orphaning child
        // OCHK blocks.
        if let Some(prev) = existing_msg {
            let ci = prev.chunk_index;
            let chunk = &header.chunks[ci];
            let non_nil = header
                .messages
                .iter()
                .filter(|m| m.chunk_index == ci && m.type_id != MSG_NIL)
                .count();
            if chunk.is_ochk && chunk.continuation_count == 0 && non_nil == 1 {
                if let Some(parent_cont_off) = chunk.parent_cont_payload_offset {
                    return Ok(AttributeUpsertPlan::ReplaceSoloOchk {
                        chunk_address: chunk.address,
                        chunk_old_span: u64::try_from(chunk.header_body_len + 4).unwrap_or(0),
                        parent_cont_payload_offset: parent_cont_off,
                        creation_order: new_attr_co,
                    });
                }
            }
        }

        // General path: evict existing attribute (or largest message) into a new
        // OCHK block alongside the new attribute message, validated before any write.
        let mut target_chunk_idx = None;
        let mut evict_offsets: BTreeSet<u64> = BTreeSet::new();

        if let Some(prev) = existing_msg {
            let ci = prev.chunk_index;
            let mut freed = prev.msg_total_len;
            evict_offsets.insert(prev.msg_offset);
            let mut need_more =
                freed < cont_msg_len || (freed > cont_msg_len && freed - cont_msg_len < hdr_len);
            if need_more {
                for m in &header.messages {
                    if m.chunk_index == ci
                        && !evict_offsets.contains(&m.msg_offset)
                        && m.type_id != MSG_CONTINUATION
                        && m.type_id != MSG_ATTRIBUTE_INFO
                    {
                        evict_offsets.insert(m.msg_offset);
                        freed += m.msg_total_len;
                        need_more = freed < cont_msg_len
                            || (freed > cont_msg_len && freed - cont_msg_len < hdr_len);
                        if !need_more {
                            break;
                        }
                    }
                }
            }
            if !need_more {
                target_chunk_idx = Some(ci);
            } else {
                evict_offsets.clear();
            }
        }

        if target_chunk_idx.is_none() {
            let mut candidates: Vec<&ParsedMessage> = header
                .messages
                .iter()
                .filter(|m| m.type_id == MSG_ATTRIBUTE && m.msg_total_len >= cont_msg_len)
                .collect();
            candidates.sort_by_key(|m| std::cmp::Reverse(m.msg_total_len));
            for cand in candidates {
                let rem = cand.msg_total_len - cont_msg_len;
                if rem == 0 || rem >= hdr_len {
                    target_chunk_idx = Some(cand.chunk_index);
                    evict_offsets.insert(cand.msg_offset);
                    break;
                }
            }
        }
        if target_chunk_idx.is_none() {
            // Fall back to evicting any non-continuation message that makes room.
            let mut candidates: Vec<&ParsedMessage> = header
                .messages
                .iter()
                .filter(|m| {
                    m.type_id != MSG_CONTINUATION
                        && m.type_id != MSG_NIL
                        && m.type_id != MSG_ATTRIBUTE_INFO
                        && m.msg_total_len >= cont_msg_len
                })
                .collect();
            candidates.sort_by_key(|m| std::cmp::Reverse(m.msg_total_len));
            for cand in candidates {
                let rem = cand.msg_total_len - cont_msg_len;
                if rem == 0 || rem >= hdr_len {
                    target_chunk_idx = Some(cand.chunk_index);
                    evict_offsets.insert(cand.msg_offset);
                    break;
                }
            }
        }

        let Some(ci) = target_chunk_idx else {
            return Err(Error::UnsupportedFeature(format!(
                "object '{key}' header has no message large enough to host an OCHK continuation"
            )));
        };

        let chunk = &header.chunks[ci];
        let chunk_raw = read_exact_at(&mut self.file, file_len, chunk.body_start, chunk.body_len)?;
        let mut kept_prefix_raw = Vec::with_capacity(chunk.body_len);
        let mut evicted_prefix: Vec<RawHeaderMessage> = Vec::new();
        let mut updated_max_ci_offset = attr_info_max_ci_offset.map(|(off, _)| off);
        let mut pos = 0usize;
        while pos + hdr_len <= chunk_raw.len() {
            let type_id = chunk_raw[pos];
            let size = usize::from(u16::from_le_bytes([chunk_raw[pos + 1], chunk_raw[pos + 2]]));
            let flags = chunk_raw[pos + 3];
            let co =
                track_order.then(|| u16::from_le_bytes([chunk_raw[pos + 4], chunk_raw[pos + 5]]));
            let total = hdr_len + size;
            if pos + total > chunk_raw.len() {
                break;
            }
            let msg_abs = checked_add_u64(
                chunk.body_start,
                u64::try_from(pos).unwrap_or(0),
                "message offset",
            )?;
            let is_prev_attr = existing_msg.is_some_and(|rm| rm.msg_offset == msg_abs);
            if evict_offsets.contains(&msg_abs) {
                if !is_prev_attr {
                    evicted_prefix.push(RawHeaderMessage {
                        type_id,
                        flags,
                        creation_order: co,
                        payload: chunk_raw[pos + hdr_len..pos + total].to_vec(),
                    });
                }
            } else if !is_prev_attr {
                // Track shifted MSG_ATTRIBUTE_INFO creation-index offset across compaction.
                if let Some((orig_off, _)) = attr_info_max_ci_offset {
                    let payload_abs = checked_add_u64(
                        msg_abs,
                        u64::try_from(hdr_len).unwrap_or(0),
                        "message payload offset",
                    )?;
                    let msg_end = checked_add_u64(
                        msg_abs,
                        u64::try_from(total).unwrap_or(0),
                        "message end offset",
                    )?;
                    if orig_off >= payload_abs && orig_off < msg_end {
                        let delta = orig_off - payload_abs;
                        let new_payload_abs = checked_add_u64(
                            chunk.body_start,
                            u64::try_from(kept_prefix_raw.len() + hdr_len).unwrap_or(0),
                            "compacted message payload offset",
                        )?;
                        updated_max_ci_offset = Some(checked_add_u64(
                            new_payload_abs,
                            delta,
                            "compacted MSG_ATTRIBUTE_INFO max_ci offset",
                        )?);
                    }
                }
                // Drop replaced attribute in the target chunk so old and new
                // messages can never coexist when fallback evicted a sibling slot.
                kept_prefix_raw.extend_from_slice(&chunk_raw[pos..pos + total]);
            }
            pos += total;
        }
        if kept_prefix_raw.len() + cont_msg_len > chunk.body_len {
            return Err(Error::InvalidDefinition(
                "in-place OCHK continuation rewrite exceeded chunk capacity".into(),
            ));
        }

        let extra_nil_prev = if let Some(prev) = existing_msg {
            if prev.chunk_index != ci {
                if prev.msg_total_len < hdr_len {
                    return Err(Error::InvalidDefinition(
                        "attribute message shorter than header".into(),
                    ));
                }
                Some((prev.msg_offset, prev.msg_total_len, prev.chunk_index))
            } else {
                None
            }
        } else {
            None
        };

        let next_attr_info_ci = if existing_msg.is_none() {
            if let Some((_, max_ci)) = attr_info_max_ci_offset {
                let max_ci_off = updated_max_ci_offset.ok_or_else(|| {
                    Error::InvalidDefinition(
                        "lost MSG_ATTRIBUTE_INFO creation index offset during compaction".into(),
                    )
                })?;
                let next_ci = max_ci.checked_add(1).ok_or_else(|| {
                    Error::InvalidDefinition(
                        "MSG_ATTRIBUTE_INFO maximum creation index overflow".into(),
                    )
                })?;
                Some((max_ci_off, next_ci))
            } else {
                None
            }
        } else {
            None
        };

        Ok(AttributeUpsertPlan::NewOchk {
            target_chunk_index: ci,
            kept_prefix_raw,
            evicted_prefix,
            creation_order: new_attr_co,
            extra_nil_prev,
            next_attr_info_ci,
        })
    }

    fn apply_attribute_upsert(
        &mut self,
        header: &ParsedHeader,
        plan: AttributeUpsertPlan,
        attr_payload: Vec<u8>,
    ) -> Result<()> {
        let track_order = header.track_order;
        let hdr_len = if track_order { 6usize } else { 4usize };
        match plan {
            AttributeUpsertPlan::InPlace {
                msg_offset,
                msg_total_len,
                chunk_index,
                creation_order,
                rem,
                next_attr_info_ci,
            } => {
                let mut buf = Vec::with_capacity(msg_total_len);
                push_raw_header_message(
                    &mut buf,
                    &RawHeaderMessage {
                        type_id: MSG_ATTRIBUTE,
                        flags: 0,
                        creation_order,
                        payload: attr_payload,
                    },
                    track_order,
                )?;
                if rem >= hdr_len {
                    push_raw_header_message(
                        &mut buf,
                        &RawHeaderMessage {
                            type_id: MSG_NIL,
                            flags: 0,
                            creation_order: track_order.then_some(0),
                            payload: vec![0u8; rem - hdr_len],
                        },
                        track_order,
                    )?;
                }
                self.file.seek(SeekFrom::Start(msg_offset))?;
                self.file.write_all(&buf)?;
                self.recompute_chunk_checksum(&header.chunks[chunk_index])?;
                if let Some((max_ci_off, next_ci)) = next_attr_info_ci {
                    self.file.seek(SeekFrom::Start(max_ci_off))?;
                    self.file.write_all(&next_ci.to_le_bytes())?;
                    self.recompute_chunk_checksum_for_offset(header, max_ci_off)?;
                }
                Ok(())
            }
            AttributeUpsertPlan::ReplaceSoloOchk {
                chunk_address,
                chunk_old_span,
                parent_cont_payload_offset,
                creation_order,
            } => {
                let ochk = encode_ochk_block(
                    &[RawHeaderMessage {
                        type_id: MSG_ATTRIBUTE,
                        flags: 0,
                        creation_order,
                        payload: attr_payload,
                    }],
                    track_order,
                )?;
                let ochk_len = u64::try_from(ochk.len())
                    .map_err(|_| Error::InvalidDefinition("OCHK block overflow".into()))?;
                let ochk_addr = self.alloc_space(ochk_len)?;
                self.file.seek(SeekFrom::Start(ochk_addr))?;
                self.file.write_all(&ochk)?;
                let mut cont_payload = [0u8; 16];
                cont_payload[..8].copy_from_slice(&ochk_addr.to_le_bytes());
                cont_payload[8..16].copy_from_slice(&ochk_len.to_le_bytes());
                self.file
                    .seek(SeekFrom::Start(parent_cont_payload_offset))?;
                self.file.write_all(&cont_payload)?;
                self.recompute_chunk_checksum_for_offset(header, parent_cont_payload_offset)?;
                self.free_span(chunk_address, chunk_old_span);
                Ok(())
            }
            AttributeUpsertPlan::NewOchk {
                target_chunk_index,
                mut kept_prefix_raw,
                mut evicted_prefix,
                creation_order,
                extra_nil_prev,
                next_attr_info_ci,
            } => {
                let chunk = &header.chunks[target_chunk_index];
                evicted_prefix.push(RawHeaderMessage {
                    type_id: MSG_ATTRIBUTE,
                    flags: 0,
                    creation_order,
                    payload: attr_payload,
                });
                let ochk = encode_ochk_block(&evicted_prefix, track_order)?;
                let ochk_len = u64::try_from(ochk.len())
                    .map_err(|_| Error::InvalidDefinition("OCHK block overflow".into()))?;
                let ochk_addr = self.alloc_space(ochk_len)?;
                self.file.seek(SeekFrom::Start(ochk_addr))?;
                self.file.write_all(&ochk)?;

                let mut cont_payload = [0u8; 16];
                cont_payload[..8].copy_from_slice(&ochk_addr.to_le_bytes());
                cont_payload[8..16].copy_from_slice(&ochk_len.to_le_bytes());
                push_raw_header_message(
                    &mut kept_prefix_raw,
                    &RawHeaderMessage {
                        type_id: MSG_CONTINUATION,
                        flags: 0,
                        creation_order: track_order.then_some(0),
                        payload: cont_payload.to_vec(),
                    },
                    track_order,
                )?;
                let rem = chunk.body_len - kept_prefix_raw.len();
                if rem >= hdr_len {
                    push_raw_header_message(
                        &mut kept_prefix_raw,
                        &RawHeaderMessage {
                            type_id: MSG_NIL,
                            flags: 0,
                            creation_order: track_order.then_some(0),
                            payload: vec![0u8; rem - hdr_len],
                        },
                        track_order,
                    )?;
                } else {
                    kept_prefix_raw.resize(chunk.body_len, 0);
                }
                self.file.seek(SeekFrom::Start(chunk.body_start))?;
                self.file.write_all(&kept_prefix_raw)?;
                self.recompute_chunk_checksum(chunk)?;

                if let Some((prev_off, prev_len, prev_ci)) = extra_nil_prev {
                    let mut nil_msg = Vec::with_capacity(prev_len);
                    push_raw_header_message(
                        &mut nil_msg,
                        &RawHeaderMessage {
                            type_id: MSG_NIL,
                            flags: 0,
                            creation_order: track_order.then_some(0),
                            payload: vec![0u8; prev_len - hdr_len],
                        },
                        track_order,
                    )?;
                    self.file.seek(SeekFrom::Start(prev_off))?;
                    self.file.write_all(&nil_msg)?;
                    self.recompute_chunk_checksum(&header.chunks[prev_ci])?;
                }

                if let Some((max_ci_off, next_ci)) = next_attr_info_ci {
                    self.file.seek(SeekFrom::Start(max_ci_off))?;
                    self.file.write_all(&next_ci.to_le_bytes())?;
                    self.recompute_chunk_checksum_for_offset(header, max_ci_off)?;
                }
                Ok(())
            }
        }
    }

    fn refresh_dataset_by_address(&mut self, primary_key: &str, address: u64) -> Result<()> {
        let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
        let mut dummy_groups = BTreeMap::new();
        let mut dummy_datasets = BTreeMap::new();
        let mut dummy_committed = BTreeMap::new();
        let mut active_stack = BTreeSet::new();
        let mut ro_reason = None;
        walk_object(
            &mut self.file,
            file_len,
            primary_key,
            address,
            &mut active_stack,
            &mut dummy_groups,
            &mut dummy_datasets,
            &mut dummy_committed,
            &mut self.reader_state,
            &mut ro_reason,
        )?;
        if let Some(updated) = dummy_datasets.remove(primary_key) {
            let matching_keys: Vec<String> = self
                .datasets
                .iter()
                .filter(|(_, e)| e.info.address == address)
                .map(|(k, _)| k.clone())
                .collect();
            for k in matching_keys {
                let mut cloned = updated.clone();
                cloned.info.path.clone_from(&k);
                self.datasets.insert(k, cloned);
            }
        }
        Ok(())
    }

    fn refresh_group(&mut self, group_key: &str, address: u64) -> Result<()> {
        let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
        let mut visited = BTreeSet::new();
        let header = parse_object_header(&mut self.file, file_len, address, &mut visited)?;
        let links = extract_links(&header)?;
        let attributes = extract_attributes_with_sohm(
            &mut self.file,
            file_len,
            &header,
            &mut self.reader_state,
            group_key,
        )?;
        self.groups.insert(
            group_key.to_string(),
            ParsedGroup {
                address,
                links,
                attributes,
                header: Some(header),
            },
        );
        Ok(())
    }

    /// Flush all changes and return the underlying file/sink.
    pub fn finish(mut self) -> Result<F> {
        if self.read_only_reason.is_none() {
            if self.swmr_active {
                self.exit_swmr_write()?;
            } else {
                if self.options.toggle_consistency_flags
                    && self.sb.version == 3
                    && !self.mutation_failed
                {
                    self.sb.consistency_flags &= !SB_CONSISTENCY_WRITE_ACCESS;
                }
                self.update_eof(self.eof)?;
                self.flush_or_sync()?;
            }
        }
        Ok(self.file.inner)
    }

    /// Flush changes and verify superblock, object-header, and Fletcher-32 chunk
    /// checksums (plus any active [`crate::ArchivalProfile`]) before returning `F`.
    pub fn finish_verified(self) -> Result<F>
    where
        F: Send + 'static,
    {
        let archival_profile = self.options.archival_profile;
        let file = self.finish()?;
        let (file, _report) =
            crate::archival::verify_owned_read_seek(file, archival_profile.as_ref())?;
        Ok(file)
    }

    fn ensure_writable(&self) -> Result<()> {
        if let Some(reason) = &self.read_only_reason {
            return Err(Error::UnsupportedFeature(reason.clone()));
        }
        Ok(())
    }

    fn write_global_heap_objects(
        &mut self,
        heap_objects: &[GlobalHeapObjectPlan],
    ) -> Result<WrittenGlobalHeap> {
        if heap_objects.is_empty() {
            return Ok(WrittenGlobalHeap {
                address: 0,
                collection_offsets: Vec::new(),
                index_offset: 0,
            });
        }

        let mut encoded_len = 0u64;
        for object in heap_objects {
            let data_len = u64::try_from(object.data.len()).map_err(|_| {
                Error::InvalidDefinition("global heap object length overflow".into())
            })?;
            let entry_len = checked_add_u64(16, align_u64(data_len, 8), "global heap entry size")?;
            encoded_len = checked_add_u64(encoded_len, entry_len, "global heap objects size")?;
        }

        if !self.swmr_active
            && heap_objects
                .iter()
                .all(|object| object.nested_refs.is_empty())
        {
            if let Some(active) = self.active_global_heap {
                let new_count = usize::from(active.object_count).checked_add(heap_objects.len());
                let new_used = active.used_bytes.checked_add(encoded_len);
                let min_end = new_used.and_then(|u| u.checked_add(16));
                if let (Some(count), Some(used), Some(end)) = (new_count, new_used, min_end) {
                    if let Ok(new_count_u16) = u16::try_from(count) {
                        if end <= active.collection_size {
                            let buf_cap = checked_usize(
                                checked_add_u64(encoded_len, 16, "global heap append buffer")?,
                                "global heap append buffer",
                            )?;
                            let mut buf = Vec::with_capacity(buf_cap);
                            for (pos, object) in heap_objects.iter().enumerate() {
                                let idx = u16::try_from(
                                    usize::from(active.object_count)
                                        .checked_add(pos)
                                        .and_then(|v| v.checked_add(1))
                                        .ok_or_else(|| {
                                            Error::InvalidDefinition(
                                                "global heap index overflow".into(),
                                            )
                                        })?,
                                )
                                .map_err(|_| {
                                    Error::InvalidDefinition("global heap index overflow".into())
                                })?;
                                let data_len = u64::try_from(object.data.len()).map_err(|_| {
                                    Error::InvalidDefinition(
                                        "global heap object length overflow".into(),
                                    )
                                })?;
                                buf.extend_from_slice(&idx.to_le_bytes());
                                buf.extend_from_slice(&object.reference_count.to_le_bytes());
                                buf.extend_from_slice(&[0; 4]);
                                buf.extend_from_slice(&data_len.to_le_bytes());
                                buf.extend_from_slice(&object.data);
                                let padded = checked_usize(
                                    align_u64(data_len, 8),
                                    "global heap padded length",
                                )?;
                                buf.resize(buf.len() + (padded - object.data.len()), 0);
                            }
                            let free_space =
                                active.collection_size.checked_sub(used).ok_or_else(|| {
                                    Error::InvalidDefinition(
                                        "global heap free space underflow".into(),
                                    )
                                })?;
                            buf.extend_from_slice(&0u16.to_le_bytes());
                            buf.extend_from_slice(&0u16.to_le_bytes());
                            buf.extend_from_slice(&[0; 4]);
                            buf.extend_from_slice(&free_space.to_le_bytes());

                            let write_off = checked_add_u64(
                                active.address,
                                active.used_bytes,
                                "global heap append offset",
                            )?;
                            self.file.seek(SeekFrom::Start(write_off))?;
                            self.file.write_all(&buf)?;
                            self.active_global_heap =
                                if new_count_u16 < u16::MAX && end < active.collection_size {
                                    Some(ActiveGlobalHeap {
                                        used_bytes: used,
                                        object_count: new_count_u16,
                                        ..active
                                    })
                                } else {
                                    None
                                };
                            return Ok(WrittenGlobalHeap {
                                address: active.address,
                                collection_offsets: vec![0],
                                index_offset: active.object_count,
                            });
                        }
                    }
                }
            }
        }

        let mut global_heap = encode_global_heap(heap_objects)?;
        let len = u64::try_from(global_heap.bytes.len())
            .map_err(|_| Error::InvalidDefinition("global heap overflow".into()))?;
        let addr = self.alloc_space(len)?;
        global_heap.patch_nested_refs(addr);
        self.file.seek(SeekFrom::Start(addr))?;
        self.file.write_all(&global_heap.bytes)?;

        if !self.swmr_active && global_heap.collection_offsets.len() == 1 {
            if let Ok(count_u16) = u16::try_from(heap_objects.len()) {
                let used = checked_add_u64(16, encoded_len, "global heap used bytes")?;
                if count_u16 < u16::MAX && used.checked_add(16).is_some_and(|min_end| min_end < len)
                {
                    self.active_global_heap = Some(ActiveGlobalHeap {
                        address: addr,
                        collection_size: len,
                        used_bytes: used,
                        object_count: count_u16,
                    });
                }
            }
        }

        Ok(WrittenGlobalHeap {
            address: addr,
            collection_offsets: global_heap.collection_offsets,
            index_offset: 0,
        })
    }

    fn alloc_space(&mut self, size: u64) -> Result<u64> {
        let (addr, reserved) = self.free_space.alloc(size, &mut self.eof)?;
        if self.free_space.is_enabled() && reserved > 0 {
            self.session_allocs.insert(addr, reserved);
        }
        Ok(addr)
    }

    fn split_session_alloc(&mut self, base: u64, count: usize, item_size: u64) -> Result<()> {
        if count <= 1 {
            return Ok(());
        }
        if let Some(reserved) = self.session_allocs.remove(&base) {
            let count_u64 = u64::try_from(count)
                .map_err(|_| Error::InvalidDefinition("B-tree node count overflows u64".into()))?;
            let total = checked_mul_u64(count_u64, item_size, "B-tree session alloc span")?;
            let tail = reserved.saturating_sub(total);
            for i in 0..count {
                let i_u64 = u64::try_from(i).map_err(|_| {
                    Error::InvalidDefinition("B-tree node index overflows u64".into())
                })?;
                let off = checked_add_u64(
                    base,
                    checked_mul_u64(i_u64, item_size, "B-tree node offset")?,
                    "B-tree node address",
                )?;
                let len = if i + 1 == count {
                    checked_add_u64(item_size, tail, "B-tree node reserved size")?
                } else {
                    item_size
                };
                self.session_allocs.insert(off, len);
            }
        }
        Ok(())
    }

    fn free_span(&mut self, addr: u64, fallback_len: u64) {
        let len = self.session_allocs.remove(&addr).unwrap_or(fallback_len);
        if self.swmr_active {
            self.swmr_deferred_frees.push((addr, len));
        } else {
            self.free_space.free(addr, len);
        }
    }

    fn with_mutation_guard<T>(&mut self, op: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let toggle =
            !self.swmr_active && self.options.toggle_consistency_flags && self.sb.version == 3;
        if toggle {
            self.sb.consistency_flags |= SB_CONSISTENCY_WRITE_ACCESS;
            self.write_superblock()?;
            self.flush_or_sync()?;
        }
        let res = op(self);
        self.reader_state.invalidate();
        match res {
            Ok(val) => {
                if toggle && !self.mutation_failed {
                    self.sb.consistency_flags &= !SB_CONSISTENCY_WRITE_ACCESS;
                }
                if let Err(err) = self.update_eof(self.eof) {
                    self.mutation_failed = true;
                    return Err(err);
                }
                if toggle || self.swmr_active {
                    if let Err(err) = self.flush_or_sync() {
                        self.mutation_failed = true;
                        return Err(err);
                    }
                }
                Ok(val)
            }
            Err(err) => {
                self.mutation_failed = true;
                self.active_global_heap = None;
                Err(err)
            }
        }
    }

    fn flush_or_sync(&mut self) -> Result<()> {
        self.file.flush()?;
        if self.options.sync_on_mutation {
            if let Some(sync_fn) = self.sync_fn {
                sync_fn(&mut self.file.inner)?;
            }
        }
        Ok(())
    }

    fn write_contiguous_slab(
        &mut self,
        entry: &DatasetEntry,
        origin: &[u64],
        slab_shape: &[u64],
        raw_bytes: &[u8],
    ) -> Result<()> {
        let contiguous_address = match entry.layout.kind {
            LayoutKind::Compact => {
                return Err(Error::UnsupportedFeature(format!(
                    "incremental append cannot modify compact dataset '{}'",
                    entry.info.path
                )));
            }
            LayoutKind::Contiguous { address } => address,
            _ => {
                return Err(Error::UnsupportedFeature(format!(
                    "dataset '{}' is not contiguous",
                    entry.info.path
                )));
            }
        };
        if contiguous_address == UNDEFINED_ADDRESS {
            return Err(Error::InvalidDefinition(format!(
                "contiguous dataset '{}' has no allocated storage",
                entry.info.path
            )));
        }
        let rank = entry.info.shape.len();
        if rank == 0 {
            self.file.seek(SeekFrom::Start(contiguous_address))?;
            self.file.write_all(raw_bytes)?;
            return Ok(());
        }
        for d in 0..rank {
            let end = checked_add_u64(origin[d], slab_shape[d], "contiguous slab end")?;
            if end > entry.info.shape[d] {
                return Err(Error::InvalidDefinition(format!(
                    "contiguous slab range {}..{end} exceeds dimension {d} size {}",
                    origin[d], entry.info.shape[d]
                )));
            }
        }
        let dst_strides = row_major_strides(&entry.info.shape, "dataset stride")?;
        let src_strides = row_major_strides(slab_shape, "slab stride")?;
        let elem = entry.info.element_size;
        let row_bytes = checked_usize(
            checked_mul_u64(
                slab_shape[rank - 1],
                u64::try_from(elem)
                    .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?,
                "row byte length",
            )?,
            "row byte length",
        )?;
        let outer_count = checked_usize(
            slab_shape[..rank - 1]
                .iter()
                .try_fold(1u64, |acc, &d| checked_mul_u64(acc, d, "outer count"))?,
            "outer count",
        )?;
        let mut coords = vec![0u64; rank - 1];
        for row_idx in 0..outer_count {
            let mut src_elem = 0u64;
            let mut dst_elem = origin[rank - 1];
            for d in 0..rank - 1 {
                src_elem = checked_add_u64(
                    src_elem,
                    checked_mul_u64(coords[d], src_strides[d], "src stride")?,
                    "src offset",
                )?;
                dst_elem = checked_add_u64(
                    dst_elem,
                    checked_mul_u64(origin[d] + coords[d], dst_strides[d], "dst stride")?,
                    "dst offset",
                )?;
            }
            let src_byte = checked_usize(
                checked_mul_u64(src_elem, u64::try_from(elem).unwrap_or(0), "src byte")?,
                "src byte",
            )?;
            let dst_addr = checked_add_u64(
                contiguous_address,
                checked_mul_u64(dst_elem, u64::try_from(elem).unwrap_or(0), "dst byte")?,
                "dst addr",
            )?;
            self.file.seek(SeekFrom::Start(dst_addr))?;
            self.file
                .write_all(&raw_bytes[src_byte..src_byte + row_bytes])?;
            if row_idx + 1 < outer_count {
                increment_row_major_index(&mut coords, &slab_shape[..rank - 1]);
            }
        }
        Ok(())
    }

    fn editable_group_header(&self, group_key: &str) -> Result<(u64, &ParsedHeader)> {
        let group = self
            .groups
            .get(group_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("group '{group_key}' not found")))?;
        let hdr = group.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "group '{group_key}' uses a read-only object header"
            ))
        })?;
        Ok((group.address, hdr))
    }

    fn validate_path_segments(key: &str, raw_path: &str) -> Result<()> {
        for component in key.split('/') {
            if component.is_empty() {
                return Err(Error::InvalidDefinition(format!(
                    "HDF5 path '{raw_path}' contains an empty path segment"
                )));
            }
            crate::validate_name(component)?;
        }
        Ok(())
    }

    fn validate_group_path_creatable(&self, group_key: &str) -> Result<()> {
        if group_key.is_empty() {
            return Ok(());
        }
        Self::validate_path_segments(group_key, group_key)?;
        let mut current = String::new();
        for component in group_key.split('/') {
            let next = if current.is_empty() {
                component.to_string()
            } else {
                format!("{current}/{component}")
            };
            if self.datasets.contains_key(&next) {
                return Err(Error::InvalidDefinition(format!(
                    "HDF5 object '{next}' already exists as a dataset"
                )));
            }
            if !self.groups.contains_key(&next) {
                if let Some(parent) = self.groups.get(&current) {
                    if group_has_link(parent, component)? {
                        return Err(Error::InvalidDefinition(format!(
                            "HDF5 link '{next}' already exists as a non-group object"
                        )));
                    }
                }
            }
            current = next;
        }
        Ok(())
    }

    fn ensure_group_path(&mut self, path: &str) -> Result<()> {
        if path.is_empty() {
            return Ok(());
        }
        self.validate_group_path_creatable(path)?;
        let mut current = String::new();
        for component in path.split('/') {
            let next = if current.is_empty() {
                component.to_string()
            } else {
                format!("{current}/{component}")
            };
            if !self.groups.contains_key(&next) {
                let parent_track_order = self
                    .groups
                    .get(&current)
                    .and_then(|g| g.header.as_ref())
                    .is_some_and(|h| h.track_order);
                let link_info_msg =
                    crate::encode_link_info_message_with_order(parent_track_order, 0);
                let messages = vec![
                    HeaderMessage::new(MSG_LINK_INFO, link_info_msg),
                    HeaderMessage::new(0x0a, crate::encode_group_info_message()),
                ];
                let header =
                    crate::encode_object_header_v2_with_order(&messages, parent_track_order)?;
                let hdr_len = u64::try_from(header.len())
                    .map_err(|_| Error::InvalidDefinition("group header overflow".into()))?;
                let addr = self.alloc_space(hdr_len)?;
                self.file.seek(SeekFrom::Start(addr))?;
                self.file.write_all(&header)?;
                let link_payload = self.encode_group_link_message(&current, component, addr)?;
                self.append_group_message(&current, MSG_LINK, link_payload)?;
                let mut visited = BTreeSet::new();
                let mut dummy_ds = BTreeMap::new();
                let mut dummy_committed = BTreeMap::new();
                let mut ro_reason = None;
                let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
                self.reader_state.invalidate();
                walk_group(
                    &mut self.file,
                    file_len,
                    &next,
                    addr,
                    &mut visited,
                    &mut self.groups,
                    &mut dummy_ds,
                    &mut dummy_committed,
                    &mut self.reader_state,
                    &mut ro_reason,
                )?;
            }
            current = next;
        }
        Ok(())
    }

    fn next_group_creation_order(&self, group_key: &str) -> Option<u64> {
        self.groups
            .get(group_key)
            .and_then(|group| group.header.as_ref())
            .and_then(|hdr| {
                hdr.messages
                    .iter()
                    .find(|m| m.type_id == MSG_LINK_INFO)
                    .and_then(|m| {
                        if m.payload.len() >= 10 && m.payload[0] == 0 && (m.payload[1] & 0x01) != 0
                        {
                            read_u64_le(&m.payload[2..10]).ok()
                        } else {
                            None
                        }
                    })
            })
    }

    fn encode_group_link_message(
        &self,
        group_key: &str,
        link_name: &str,
        target_addr: u64,
    ) -> Result<Vec<u8>> {
        let next_co = self.next_group_creation_order(group_key);
        crate::encode_hard_link_message_with_order(link_name, target_addr, next_co)
    }

    /// Insert an explicit hard, soft, or external link into an existing HDF5 file.
    pub fn add_link(&mut self, link: &crate::LinkBuilder) -> Result<()> {
        self.ensure_writable()?;
        link.validate()?;
        let norm = normalize_path(link.link_path());
        if norm.is_empty() {
            return Err(Error::InvalidDefinition(
                "link path cannot be root '/'".into(),
            ));
        }
        let (parent_key, leaf) = norm
            .rsplit_once('/')
            .map_or(("", norm.as_str()), |(p, l)| (p, l));
        self.ensure_group_path(parent_key)?;
        if let Some(parent) = self.groups.get(parent_key) {
            if group_has_link(parent, leaf)? {
                return Err(Error::InvalidDefinition(format!(
                    "HDF5 link '{norm}' already exists"
                )));
            }
        }
        let next_co = self.next_group_creation_order(parent_key);
        let payload = match link {
            crate::LinkBuilder::Soft { target_path, .. } => {
                crate::links::encode_soft_link_message_with_order(leaf, target_path, next_co)?
            }
            crate::LinkBuilder::External {
                file_path,
                object_path,
                ..
            } => crate::links::encode_external_link_message_with_order(
                leaf,
                file_path,
                object_path,
                next_co,
            )?,
            crate::LinkBuilder::Hard { target_path, .. } => {
                let target_key = normalize_path(target_path);
                let target_addr = if let Some(ds) = self.datasets.get(&target_key) {
                    ds.info.address
                } else if let Some(grp) = self.groups.get(&target_key) {
                    if norm == target_key
                        || norm
                            .strip_prefix(&target_key)
                            .is_some_and(|rest| rest.starts_with('/'))
                    {
                        return Err(Error::InvalidDefinition(format!(
                            "hard link '{norm}' cannot create a cycle into ancestor group '{target_key}'"
                        )));
                    }
                    grp.address
                } else {
                    return Err(Error::InvalidDefinition(format!(
                        "hard link '{norm}' targets unknown HDF5 object '{target_key}'"
                    )));
                };
                crate::encode_hard_link_message_with_order(leaf, target_addr, next_co)?
            }
        };
        self.with_mutation_guard(|this| {
            this.insert_group_link_message(parent_key, payload)?;
            Ok(())
        })
    }

    fn insert_group_link_message(&mut self, group_key: &str, payload: Vec<u8>) -> Result<()> {
        let group = self
            .groups
            .get(group_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("group '{group_key}' not found")))?
            .clone();
        if let Some(header) = group.header.as_ref() {
            // Reject dense-linked groups (fractal heap address != UNDEFINED_ADDRESS).
            let link_info = header
                .messages
                .iter()
                .find(|m| m.type_id == MSG_LINK_INFO && m.payload.len() >= 10 && m.payload[0] == 0);
            if let Some(li) = link_info {
                let flags = li.payload[1];
                let fheap_off = if (flags & 0x01) != 0 { 10 } else { 2 };
                if li.payload.len() >= fheap_off + 8 {
                    let fheap_addr = read_u64_le(&li.payload[fheap_off..fheap_off + 8])?;
                    if fheap_addr != UNDEFINED_ADDRESS {
                        return Err(Error::UnsupportedFeature(format!(
                            "inserting links into dense-linked group '{group_key}' is not supported"
                        )));
                    }
                }
            }
            let hdr_len = if header.track_order { 6usize } else { 4usize };
            let total_len = hdr_len + payload.len();
            if let Some(nil_slot) = header.messages.iter().find(|m| {
                m.type_id == MSG_NIL
                    && m.msg_total_len >= total_len
                    && (m.msg_total_len - total_len == 0 || m.msg_total_len - total_len >= hdr_len)
            }) {
                let tracked_li = link_info.filter(|li| (li.payload[1] & 0x01) != 0);
                let next_co_u64 = tracked_li
                    .map(|li| read_u64_le(&li.payload[2..10]))
                    .transpose()?;
                let msg_co = if header.track_order {
                    let co = next_co_u64.unwrap_or(0);
                    Some(u16::try_from(co).map_err(|_| {
                        Error::UnsupportedFeature(
                            "group header creation order exceeds u16 message field".into(),
                        )
                    })?)
                } else {
                    None
                };
                let rem = nil_slot.msg_total_len - total_len;
                let mut buf = Vec::with_capacity(nil_slot.msg_total_len);
                push_raw_header_message(
                    &mut buf,
                    &RawHeaderMessage {
                        type_id: MSG_LINK,
                        flags: 0,
                        creation_order: msg_co,
                        payload,
                    },
                    header.track_order,
                )?;
                if rem >= hdr_len {
                    push_raw_header_message(
                        &mut buf,
                        &RawHeaderMessage {
                            type_id: MSG_NIL,
                            flags: 0,
                            creation_order: header.track_order.then_some(0),
                            payload: vec![0u8; rem - hdr_len],
                        },
                        header.track_order,
                    )?;
                }
                self.file.seek(SeekFrom::Start(nil_slot.msg_offset))?;
                self.file.write_all(&buf)?;
                self.recompute_chunk_checksum(&header.chunks[nil_slot.chunk_index])?;
                // Bump MSG_LINK_INFO creation order index if tracked.
                if let (Some(li), Some(cur)) = (tracked_li, next_co_u64) {
                    let next = cur.checked_add(1).ok_or_else(|| {
                        Error::InvalidDefinition("group creation order index overflow".into())
                    })?;
                    let off = checked_add_u64(li.payload_offset, 2, "link info max_co")?;
                    self.file.seek(SeekFrom::Start(off))?;
                    self.file.write_all(&next.to_le_bytes())?;
                    self.recompute_chunk_checksum_for_offset(header, off)?;
                }
                return self.refresh_group(group_key, group.address);
            }
        }
        self.append_group_message(group_key, MSG_LINK, payload)
    }

    fn replace_group_link_message(
        &mut self,
        group_key: &str,
        old_leaf: &str,
        new_payload: Vec<u8>,
    ) -> Result<()> {
        let group = self
            .groups
            .get(group_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("group '{group_key}' not found")))?
            .clone();
        let old_header = group.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "group '{group_key}' uses a read-only object header"
            ))
        })?;
        self.ensure_group_relocation_safe(group_key, group.address, old_header)?;
        let mut raw_messages = Vec::with_capacity(old_header.messages.len());
        let mut replaced = false;
        for m in &old_header.messages {
            if m.type_id == MSG_NIL {
                continue;
            }
            if m.type_id == MSG_LINK && (m.flags & MSG_FLAG_SHARED) == 0 {
                let parsed =
                    reader_link::parse(&mut HdfCursor::new(&m.payload), 8, 8, m.payload.len())
                        .map_err(reader_err)?;
                if parsed.name == old_leaf {
                    raw_messages.push(RawHeaderMessage {
                        type_id: MSG_LINK,
                        flags: m.flags,
                        creation_order: m.creation_order,
                        payload: new_payload.clone(),
                    });
                    replaced = true;
                    continue;
                }
            }
            raw_messages.push(RawHeaderMessage {
                type_id: m.type_id,
                flags: m.flags,
                creation_order: m.creation_order,
                payload: m.payload.clone(),
            });
        }
        if !replaced {
            return Err(Error::InvalidDefinition(format!(
                "link '{old_leaf}' not found in group '{group_key}'"
            )));
        }
        let new_header = encode_raw_object_header_v2(&raw_messages, old_header.track_order)?;
        let new_len = u64::try_from(new_header.len())
            .map_err(|_| Error::InvalidDefinition("group header overflow".into()))?;
        let new_addr = self.alloc_space(new_len)?;
        self.file.seek(SeekFrom::Start(new_addr))?;
        self.file.write_all(&new_header)?;
        if group_key.is_empty() {
            self.sb.root_address = new_addr;
        } else {
            let parent_key = parent_path(group_key).unwrap_or("").to_string();
            let leaf = path_basename(group_key).to_string();
            self.patch_group_link_target(&parent_key, &leaf, new_addr)?;
        }
        for chunk in &old_header.chunks {
            let len = u64::try_from(chunk.header_body_len + 4).unwrap_or(0);
            self.free_span(chunk.address, len);
        }
        self.reader_state.invalidate();
        self.refresh_group(group_key, new_addr)
    }

    fn append_group_message(
        &mut self,
        group_key: &str,
        type_id: u8,
        payload: Vec<u8>,
    ) -> Result<()> {
        let group = self
            .groups
            .get(group_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("group '{group_key}' not found")))?
            .clone();
        let old_header = group.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "group '{group_key}' uses a read-only object header"
            ))
        })?;
        self.ensure_group_relocation_safe(group_key, group.address, old_header)?;
        let mut new_co: Option<u16> = old_header.track_order.then_some(0);
        let mut messages: Vec<RawHeaderMessage> = old_header
            .messages
            .iter()
            .map(|m| {
                let mut msg_payload = m.payload.clone();
                if type_id == MSG_LINK
                    && m.type_id == MSG_LINK_INFO
                    && msg_payload.len() >= 10
                    && msg_payload[0] == 0
                    && (msg_payload[1] & 0x01) != 0
                {
                    let cur = read_u64_le(&msg_payload[2..10])?;
                    if old_header.track_order {
                        new_co = Some(u16::try_from(cur).map_err(|_| {
                            Error::UnsupportedFeature(
                                "group header creation order exceeds u16 message field".into(),
                            )
                        })?);
                    }
                    let next = cur.checked_add(1).ok_or_else(|| {
                        Error::InvalidDefinition("group creation order index overflow".into())
                    })?;
                    msg_payload[2..10].copy_from_slice(&next.to_le_bytes());
                }
                Ok(RawHeaderMessage {
                    type_id: m.type_id,
                    flags: m.flags,
                    creation_order: m.creation_order,
                    payload: msg_payload,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        messages.push(RawHeaderMessage {
            type_id,
            flags: 0,
            creation_order: new_co,
            payload,
        });
        let new_header = encode_raw_object_header_v2(&messages, old_header.track_order)?;
        let new_len = u64::try_from(new_header.len())
            .map_err(|_| Error::InvalidDefinition("group header overflow".into()))?;
        let new_addr = self.alloc_space(new_len)?;
        self.file.seek(SeekFrom::Start(new_addr))?;
        self.file.write_all(&new_header)?;

        if group_key.is_empty() {
            self.sb.root_address = new_addr;
        } else {
            let parent_key = parent_path(group_key).unwrap_or("").to_string();
            let leaf = path_basename(group_key).to_string();
            self.patch_group_link_target(&parent_key, &leaf, new_addr)?;
        }

        // Free superseded group OHDR/OCHK blocks after redirecting parent pointer.
        for chunk in &old_header.chunks {
            let len = u64::try_from(chunk.header_body_len + 4).unwrap_or(0);
            self.free_span(chunk.address, len);
        }

        let mut visited = BTreeSet::new();
        let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
        let parsed = parse_object_header(&mut self.file, file_len, new_addr, &mut visited)?;
        let links = extract_links(&parsed)?;
        self.reader_state.invalidate();
        let attributes = extract_attributes_with_sohm(
            &mut self.file,
            file_len,
            &parsed,
            &mut self.reader_state,
            group_key,
        )?;
        self.groups.insert(
            group_key.to_string(),
            ParsedGroup {
                address: new_addr,
                links,
                attributes,
                header: Some(parsed),
            },
        );
        Ok(())
    }

    fn ensure_group_relocation_safe(
        &self,
        group_key: &str,
        old_addr: u64,
        old_header: &ParsedHeader,
    ) -> Result<()> {
        for msg in &old_header.messages {
            if msg.type_id == crate::links::MSG_REF_COUNT && msg.payload.len() >= 5 {
                let ref_count = u32::from_le_bytes([
                    msg.payload[1],
                    msg.payload[2],
                    msg.payload[3],
                    msg.payload[4],
                ]);
                if ref_count > 1 {
                    return Err(Error::UnsupportedFeature(format!(
                        "relocating group '{group_key}' with reference count {ref_count} is not supported"
                    )));
                }
            }
        }
        let parent_link_count = self
            .groups
            .values()
            .flat_map(|g| g.links.iter())
            .filter(|l| l.target_address == old_addr)
            .count();
        let expected_links = usize::from(!group_key.is_empty());
        if parent_link_count != expected_links {
            return Err(Error::UnsupportedFeature(format!(
                "relocating group '{group_key}' with {parent_link_count} hard link(s) is not supported"
            )));
        }
        let target_bytes = old_addr.to_le_bytes();
        let attr_references_group = |attrs: &[ExistingAttribute]| {
            attrs.iter().any(|attr| {
                matches!(
                    attr.datatype,
                    Datatype::Reference {
                        ref_type: ReferenceType::Object,
                        ..
                    }
                ) && attr
                    .raw_data
                    .chunks_exact(8)
                    .any(|chunk| chunk == target_bytes)
            })
        };
        if self
            .groups
            .values()
            .any(|g| attr_references_group(&g.attributes))
            || self
                .datasets
                .values()
                .any(|d| attr_references_group(&d.info.attributes))
        {
            return Err(Error::UnsupportedFeature(format!(
                "relocating group '{group_key}' referenced by an object reference attribute is not supported"
            )));
        }
        Ok(())
    }

    fn patch_group_link_target(
        &mut self,
        parent_key: &str,
        link_name: &str,
        new_addr: u64,
    ) -> Result<()> {
        let group = self
            .groups
            .get(parent_key)
            .ok_or_else(|| {
                Error::InvalidDefinition(format!("parent group '{parent_key}' not found"))
            })?
            .clone();
        let hdr = group.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "parent group '{parent_key}' uses a read-only object header"
            ))
        })?;
        let link = group
            .links
            .iter()
            .find(|l| l.name == link_name)
            .ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "link '{link_name}' not found in group '{parent_key}'"
                ))
            })?;
        let offset = link.target_address_offset;
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(&new_addr.to_le_bytes())?;
        self.recompute_chunk_checksum_for_offset(hdr, offset)?;
        if let Some(g) = self.groups.get_mut(parent_key) {
            if let Some(entry) = g.links.iter_mut().find(|l| l.name == link_name) {
                entry.target_address = new_addr;
            }
            if let Some(ref mut gh) = g.header {
                for msg in &mut gh.messages {
                    if msg.type_id == MSG_LINK && offset >= msg.payload_offset {
                        if let Ok(pos) = usize::try_from(offset - msg.payload_offset) {
                            if pos + 8 <= msg.payload.len() {
                                msg.payload[pos..pos + 8].copy_from_slice(&new_addr.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn patch_dataset_shape_and_btree(
        &mut self,
        key: &str,
        new_shape: &[u64],
        btree_offset: u64,
        btree_addr: u64,
    ) -> Result<()> {
        let entry = self
            .datasets
            .get(key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        let hdr = entry.header.as_ref().ok_or_else(|| {
            Error::UnsupportedFeature(format!("dataset '{key}' uses a read-only object header"))
        })?;
        let shape_offset = entry.layout.dataspace_shape_offset.ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "dataset '{key}' has no patchable dataspace shape field"
            ))
        })?;
        let shape_chunk = find_header_chunk_index(hdr, shape_offset)?;
        let btree_chunk = find_header_chunk_index(hdr, btree_offset)?;
        let mut shape_bytes = Vec::with_capacity(new_shape.len() * 8);
        for &dim in new_shape {
            shape_bytes.extend_from_slice(&dim.to_le_bytes());
        }
        let btree_bytes = btree_addr.to_le_bytes();
        let patches: [(u64, &[u8]); 2] =
            [(shape_offset, &shape_bytes), (btree_offset, &btree_bytes)];
        self.write_header_chunk_atomic(&hdr.chunks[shape_chunk], &patches)?;
        if btree_chunk != shape_chunk {
            self.write_header_chunk_atomic(&hdr.chunks[btree_chunk], &patches)?;
        }
        let ds_addr = entry.info.address;
        for ds in self.datasets.values_mut() {
            if ds.info.address != ds_addr {
                continue;
            }
            if let Some(ref mut dsh) = ds.header {
                for msg in &mut dsh.messages {
                    if msg.type_id == MSG_DATASPACE && shape_offset >= msg.payload_offset {
                        if let Ok(base) = usize::try_from(shape_offset - msg.payload_offset) {
                            for (i, &dim) in new_shape.iter().enumerate() {
                                let pos = base + i * 8;
                                if pos + 8 <= msg.payload.len() {
                                    msg.payload[pos..pos + 8].copy_from_slice(&dim.to_le_bytes());
                                }
                            }
                        }
                    } else if msg.type_id == MSG_DATA_LAYOUT && btree_offset >= msg.payload_offset {
                        if let Ok(pos) = usize::try_from(btree_offset - msg.payload_offset) {
                            if pos + 8 <= msg.payload.len() {
                                msg.payload[pos..pos + 8]
                                    .copy_from_slice(&btree_addr.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn recompute_chunk_checksum_for_offset(
        &mut self,
        header: &ParsedHeader,
        offset: u64,
    ) -> Result<()> {
        let idx = find_header_chunk_index(header, offset)?;
        self.recompute_chunk_checksum(&header.chunks[idx])
    }

    fn write_header_chunk_atomic(
        &mut self,
        chunk: &ParsedHeaderChunk,
        patches: &[(u64, &[u8])],
    ) -> Result<()> {
        let total_len = chunk
            .header_body_len
            .checked_add(4)
            .ok_or_else(|| Error::InvalidDefinition("header chunk length overflow".into()))?;
        let file_len = self.file.seek(SeekFrom::End(0))?.max(self.eof);
        let mut buf = read_exact_at(&mut self.file, file_len, chunk.address, total_len)?;
        let chunk_end = checked_add_u64(
            chunk.address,
            u64::try_from(chunk.header_body_len)
                .map_err(|_| Error::InvalidDefinition("header length overflow".into()))?,
            "header chunk end",
        )?;
        for &(abs_off, bytes) in patches {
            let patch_len = u64::try_from(bytes.len())
                .map_err(|_| Error::InvalidDefinition("header patch length overflow".into()))?;
            let patch_end = checked_add_u64(abs_off, patch_len, "header patch end")?;
            if abs_off >= chunk.address && patch_end <= chunk_end {
                let start = checked_usize(abs_off - chunk.address, "header patch offset")?;
                let end = start
                    .checked_add(bytes.len())
                    .ok_or_else(|| Error::InvalidDefinition("header patch end overflow".into()))?;
                buf[start..end].copy_from_slice(bytes);
            }
        }
        let checksum = jenkins_lookup3(&buf[..chunk.header_body_len]);
        buf[chunk.header_body_len..total_len].copy_from_slice(&checksum.to_le_bytes());
        self.file.seek(SeekFrom::Start(chunk.address))?;
        self.file.write_all(&buf)?;
        Ok(())
    }

    fn recompute_chunk_checksum(&mut self, chunk: &ParsedHeaderChunk) -> Result<()> {
        self.write_header_chunk_atomic(chunk, &[])
    }

    fn write_superblock(&mut self) -> Result<()> {
        let sb_bytes = encode_superblock_with_version(
            self.sb.version,
            self.sb.consistency_flags,
            self.sb.extension_addr,
            self.sb.root_address,
            self.sb.eof_address,
        );
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&sb_bytes)?;
        Ok(())
    }

    fn update_eof(&mut self, new_eof: u64) -> Result<()> {
        let physical_len = self.file.seek(SeekFrom::End(0))?;
        let target_eof = align_u64(new_eof.max(self.eof).max(physical_len), 8);
        if physical_len < target_eof {
            self.file.seek(SeekFrom::Start(physical_len))?;
            let _ = pad_sink_to(&mut self.file, physical_len, target_eof)?;
        }
        self.eof = target_eof;
        self.sb.eof_address = self.eof;
        self.write_superblock()
    }
}

struct SlabPlan<'a> {
    key: &'a str,
    entry: &'a DatasetEntry,
    header: &'a ParsedHeader,
    chunk_shape: &'a [u64],
    chunk_bytes: usize,
    origin: &'a [u64],
    slab_shape: &'a [u64],
    slab_end: &'a [u64],
    new_shape: &'a [u64],
    first_chunk: &'a [u64],
    chunk_counts: &'a [u64],
    raw_bytes: &'a [u8],
    shape_offset: u64,
    file_len: u64,
}

struct FullJob {
    coords: Vec<u64>,
    src_elem: u64,
    dst_elem: u64,
    counts: Vec<u64>,
}

struct PartialJob {
    coords: Vec<u64>,
    existing: ChunkLocation,
    src_elem: u64,
    dst_elem: u64,
    counts: Vec<u64>,
}

fn classify_slab_chunks(
    plan: &SlabPlan<'_>,
    chunk_map: &BTreeMap<Vec<u64>, ChunkLocation>,
) -> Result<(Vec<FullJob>, Vec<PartialJob>)> {
    let rank = plan.chunk_shape.len();
    let slab_strides = row_major_strides(plan.slab_shape, "slab stride")?;
    let chunk_strides = row_major_strides(plan.chunk_shape, "chunk stride")?;
    let total_touched = checked_usize(
        plan.chunk_counts
            .iter()
            .try_fold(1u64, |acc, &c| checked_mul_u64(acc, c, "slab chunk count"))?,
        "slab chunk count",
    )?;
    let mut full_jobs = Vec::new();
    let mut partial_jobs = Vec::new();
    let mut rel = vec![0u64; rank];

    for _ in 0..total_touched {
        let mut coords = Vec::with_capacity(rank);
        let mut counts = Vec::with_capacity(rank);
        let mut src_elem = 0u64;
        let mut dst_elem = 0u64;
        let mut covers_all = true;

        for d in 0..rank {
            let c_idx = plan.first_chunk[d] + rel[d];
            coords.push(c_idx);
            let c_base = checked_mul_u64(c_idx, plan.chunk_shape[d], "chunk base")?;
            let c_end = checked_add_u64(c_base, plan.chunk_shape[d], "chunk end")?;
            let ov_start = plan.origin[d].max(c_base);
            let ov_end = plan.slab_end[d].min(c_end);
            let count = ov_end - ov_start;
            let s_off = ov_start - plan.origin[d];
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
            counts.push(count);
            let valid_dim = if plan.entry.info.is_unlimited_dim(d) {
                plan.chunk_shape[d]
            } else {
                plan.entry.info.shape[d]
                    .saturating_sub(c_base)
                    .min(plan.chunk_shape[d])
            };
            if d_off != 0 || count != valid_dim {
                covers_all = false;
            }
        }

        if let Some(&existing) = chunk_map.get(&coords) {
            if covers_all {
                full_jobs.push(FullJob {
                    coords,
                    src_elem,
                    dst_elem,
                    counts,
                });
            } else {
                partial_jobs.push(PartialJob {
                    coords,
                    existing,
                    src_elem,
                    dst_elem,
                    counts,
                });
            }
        } else {
            full_jobs.push(FullJob {
                coords,
                src_elem,
                dst_elem,
                counts,
            });
        }
        increment_row_major_index(&mut rel, plan.chunk_counts);
    }
    Ok((full_jobs, partial_jobs))
}

/// Return `(filter_mask, active_filters)` for chunk writes, skipping
/// unparameterized `FILTER_SHUFFLE` entries on variable-length datasets to
/// match `libhdf5` chunk filter-mask semantics.
fn effective_write_filters(entry: &DatasetEntry) -> (u32, Cow<'_, [FilterDescription]>) {
    if !matches!(
        entry.info.datatype,
        Datatype::VarLen { .. }
            | Datatype::String {
                size: StringSize::Variable,
                ..
            }
    ) {
        return (0, Cow::Borrowed(&entry.info.filters));
    }
    let mut mask = 0u32;
    for (idx, flt) in entry.info.filters.iter().enumerate() {
        if idx < 32 && flt.id == hdf5_core::FILTER_SHUFFLE && flt.client_data.is_empty() {
            mask |= 1u32 << idx;
        }
    }
    if mask == 0 {
        return (0, Cow::Borrowed(&entry.info.filters));
    }
    let active = entry
        .info
        .filters
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx >= 32 || ((mask >> idx) & 1) == 0)
        .map(|(_, flt)| flt.clone())
        .collect();
    (mask, Cow::Owned(active))
}

#[expect(
    clippy::too_many_arguments,
    reason = "single helper encoding one full/new chunk inside batched Rayon closures"
)]
fn encode_full_job(
    scratch: &mut crate::filters::FilterScratch,
    job: &FullJob,
    entry: &DatasetEntry,
    active_filters: &[FilterDescription],
    chunk_shape: &[u64],
    chunk_bytes: usize,
    raw_bytes: &[u8],
    slab_strides: &[u64],
    chunk_strides: &[u64],
) -> Result<Vec<u8>> {
    let is_full = job.counts.iter().zip(chunk_shape).all(|(&c, &cd)| c == cd);
    if scratch.raw_chunk.len() != chunk_bytes {
        scratch.raw_chunk.resize(chunk_bytes, 0);
    }
    if !is_full {
        fill_slice_in_place(
            &mut scratch.raw_chunk,
            entry.info.fill_value.as_deref(),
            entry.info.element_size,
        );
    }
    copy_chunk_rows(
        raw_bytes,
        &mut scratch.raw_chunk,
        entry.info.element_size,
        slab_strides,
        chunk_strides,
        &job.counts,
        0,
        job.src_elem,
        job.dst_elem,
        0,
    )?;
    let mut out = Vec::new();
    scratch.apply_raw_chunk_into(active_filters, entry.info.element_size, &mut out)?;
    Ok(out)
}

fn linearize(coords: &[u64], strides: &[u64]) -> Result<u64> {
    coords.iter().zip(strides).try_fold(0u64, |acc, (&c, &s)| {
        checked_add_u64(acc, checked_mul_u64(c, s, "linear idx")?, "linear idx")
    })
}

fn unlinearize(mut idx: u64, strides: &[u64]) -> Vec<u64> {
    let mut coords = Vec::with_capacity(strides.len());
    for &s in strides {
        let q = idx.checked_div(s).unwrap_or(0);
        idx = idx.checked_rem(s).unwrap_or(0);
        coords.push(q);
    }
    coords
}

fn reader_err(err: hdf5_reader::error::Error) -> Error {
    Error::InvalidDefinition(err.to_string())
}

fn normalize_path(path: &str) -> String {
    path.trim_matches('/').to_string()
}

fn read_u32_le(bytes: &[u8]) -> Result<u32> {
    let arr: [u8; 4] = bytes
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| Error::InvalidDefinition("truncated u32 field".into()))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8]) -> Result<u64> {
    let arr: [u8; 8] = bytes
        .get(..8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| Error::InvalidDefinition("truncated u64 field".into()))?;
    Ok(u64::from_le_bytes(arr))
}

fn read_uvar_le(bytes: &[u8]) -> Result<u64> {
    let mut padded = [0u8; 8];
    if bytes.len() > 8 {
        return Err(Error::InvalidDefinition(
            "variable-width integer exceeds u64".into(),
        ));
    }
    padded[..bytes.len()].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(padded))
}

fn read_exact_at<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    offset: u64,
    len: usize,
) -> Result<Vec<u8>> {
    let len_u64 =
        u64::try_from(len).map_err(|_| Error::InvalidDefinition("read length overflow".into()))?;
    let end = checked_add_u64(offset, len_u64, "file read end")?;
    if end > file_len {
        return Err(Error::InvalidDefinition(format!(
            "read range {offset:#x}..{end:#x} exceeds file size {file_len:#x}"
        )));
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

fn ensure_reader_storage<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    existing: Option<DynStorage>,
    max_snapshot_bytes: u64,
    reopen_storage: Option<fn(&F) -> Result<DynStorage>>,
) -> Result<DynStorage> {
    if let Some(st) = existing {
        return Ok(st);
    }
    if let Some(reopen) = reopen_storage {
        return reopen(file);
    }
    if file_len > max_snapshot_bytes {
        return Err(Error::UnsupportedFeature(format!(
            "file size {file_len} exceeds snapshot limit {max_snapshot_bytes}; use Hdf5Appender::open_file_with_options or open_with_storage"
        )));
    }
    let bytes = read_exact_at(file, file_len, 0, checked_usize(file_len, "file snapshot")?)?;
    Ok(Arc::new(BytesStorage::new(bytes)))
}

fn mask_shrunk_chunk_tail(
    decoded: &mut [u8],
    chunk_coords: &[u64],
    chunk_shape: &[u64],
    new_shape: &[u64],
    element_size: usize,
    fill_value: Option<&[u8]>,
) -> Result<()> {
    if element_size == 0 || chunk_shape.is_empty() {
        return Ok(());
    }
    let rank = chunk_shape.len();
    let total_elems = decoded.len() / element_size;
    let fill_pat = match fill_value {
        Some(fv) if fv.len() == element_size => fv.to_vec(),
        _ => vec![0u8; element_size],
    };
    let chunk_strides = row_major_strides(chunk_shape, "shrink mask stride")?;
    for flat in 0..total_elems {
        let local = unlinearize(u64::try_from(flat).unwrap_or(0), &chunk_strides);
        let out_of_bounds = (0..rank).any(|d| {
            let global = chunk_coords[d]
                .saturating_mul(chunk_shape[d])
                .saturating_add(local[d]);
            global >= new_shape[d]
        });
        if out_of_bounds {
            let start = flat * element_size;
            decoded[start..start + element_size].copy_from_slice(&fill_pat);
        }
    }
    Ok(())
}

fn checked_chunk_bytes(chunk_shape: &[u64], element_size: usize) -> Result<usize> {
    let chunk_elems = chunk_shape.iter().try_fold(1u64, |acc, &d| {
        checked_mul_u64(acc, d, "chunk element count")
    })?;
    let elem_u64 = u64::try_from(element_size)
        .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
    checked_usize(
        checked_mul_u64(chunk_elems, elem_u64, "chunk byte length")?,
        "chunk byte length",
    )
}

fn find_superblock_magic_offset<F: Read + Seek>(file: &mut F, file_len: u64) -> Result<u64> {
    let max_scan = file_len.min(DEFAULT_MAX_READER_SNAPSHOT_BYTES);
    let mut off = 0u64;
    while off == 0 || off + 8 <= max_scan {
        if off + 8 > file_len {
            break;
        }
        let magic = read_exact_at(file, file_len, off, 8)?;
        if magic.as_slice() == crate::HDF5_MAGIC {
            return Ok(off);
        }
        off = if off == 0 { 512 } else { off.saturating_mul(2) };
    }
    Err(Error::InvalidDefinition(
        "HDF5 superblock magic signature not found".into(),
    ))
}

fn read_superblock<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    allow_dirty_flags: bool,
) -> Result<ParsedSuperblock> {
    if file_len < 16 {
        return Err(Error::InvalidDefinition(
            "file is shorter than HDF5 superblock".into(),
        ));
    }
    let magic_offset = find_superblock_magic_offset(file, file_len)?;
    let remaining = file_len.saturating_sub(magic_offset);
    let probe_len = usize::try_from(remaining.min(MAX_SUPERBLOCK_PROBE_BYTES as u64)).unwrap_or(0);
    if probe_len < 16 {
        return Err(Error::InvalidDefinition(
            "file is shorter than HDF5 superblock".into(),
        ));
    }
    let buf = read_exact_at(file, file_len, magic_offset, probe_len)?;
    let parsed = Superblock::parse(&mut HdfCursor::new(&buf)).map_err(|e| match e {
        hdf5_reader::error::Error::UnsupportedSuperblockVersion(v) => {
            Error::UnsupportedFeature(format!("unsupported HDF5 superblock version v{v}"))
        }
        other => Error::InvalidDefinition(other.to_string()),
    })?;
    let consistency_flags = u8::try_from(parsed.consistency_flags & 0xff).unwrap_or(0);
    if parsed.version >= 2
        && (consistency_flags & SB_CONSISTENCY_DIRTY_MASK) != 0
        && !allow_dirty_flags
    {
        return Err(Error::InvalidDefinition(format!(
            "HDF5 superblock consistency flags {consistency_flags:#04x} indicate an active writer or unclean close"
        )));
    }
    if parsed.version >= 2 {
        if parsed.offset_size != 8 || parsed.length_size != 8 {
            return Err(Error::UnsupportedFeature(
                "incremental append requires 8-byte HDF5 offsets and lengths".into(),
            ));
        }
        if remaining < u64::try_from(SUPERBLOCK_V2_SIZE).unwrap_or(48) {
            return Err(Error::InvalidDefinition(
                "file is shorter than HDF5 superblock v2/v3".into(),
            ));
        }
    }
    Ok(ParsedSuperblock {
        version: parsed.version,
        consistency_flags,
        base_address: magic_offset,
        extension_addr: parsed.extension_address.unwrap_or(UNDEFINED_ADDRESS),
        eof_address: parsed.eof_address,
        root_address: parsed
            .root_object_header_address
            .unwrap_or(UNDEFINED_ADDRESS),
    })
}

fn superblock_has_sohm<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    extension_addr: u64,
) -> Result<bool> {
    if extension_addr == UNDEFINED_ADDRESS {
        return Ok(false);
    }
    let mut visited = BTreeSet::new();
    let hdr = parse_object_header(file, file_len, extension_addr, &mut visited)?;
    Ok(hdr
        .messages
        .iter()
        .any(|m| m.type_id == MSG_SHARED_MSG_TABLE))
}

fn index_via_reader(
    reader: &Hdf5File,
    groups: &mut BTreeMap<String, ParsedGroup>,
    datasets: &mut BTreeMap<String, DatasetEntry>,
) -> Result<()> {
    let root = reader.root_group().map_err(reader_err)?;
    let mut stack = vec![(String::new(), root)];
    let mut visited_groups = BTreeSet::new();
    while let Some((path, group)) = stack.pop() {
        let g_addr = group.address();
        if !visited_groups.insert(g_addr) {
            continue;
        }
        let g_attrs = convert_raw_attributes(group.raw_attributes().map_err(reader_err)?);
        let (child_groups, child_datasets) = group.members().map_err(reader_err)?;
        groups.insert(
            path.clone(),
            ParsedGroup {
                address: g_addr,
                links: Vec::new(),
                attributes: g_attrs,
                header: None,
            },
        );
        for ds in child_datasets {
            let ds_path = if path.is_empty() {
                ds.name().to_string()
            } else {
                format!("{path}/{}", ds.name())
            };
            let dt = ds.dtype().clone();
            let element_size = datatype_element_size(&dt)?;
            let fill_val = ds.fill_value().and_then(|f| f.value.clone());
            let fill_time = ds.fill_time();
            let attrs = convert_raw_attributes(ds.raw_attributes().map_err(reader_err)?);
            datasets.insert(
                ds_path.clone(),
                DatasetEntry {
                    info: ExistingDatasetInfo {
                        path: ds_path,
                        address: ds.address(),
                        datatype: dt,
                        element_size,
                        shape: ds.shape().to_vec(),
                        max_shape: ds.max_dims().map(|m| m.to_vec()),
                        chunk_shape: ds.chunk_shape().map(|c| c.to_vec()),
                        filters: ds.filters().to_vec(),
                        fill_value: fill_val,
                        fill_time,
                        attributes: attrs,
                    },
                    layout: ParsedDatasetLayout {
                        chunk_shape: ds.chunk_shape().map(|c| c.to_vec()),
                        kind: LayoutKind::ReadOnly,
                        dataspace_shape_offset: None,
                    },
                    header: None,
                },
            );
        }
        for child in child_groups {
            let child_path = if path.is_empty() {
                child.name().to_string()
            } else {
                format!("{path}/{}", child.name())
            };
            stack.push((child_path, child));
        }
    }
    Ok(())
}

fn convert_raw_attributes(raw: Vec<hdf5_reader::RawAttribute>) -> Vec<ExistingAttribute> {
    raw.into_iter()
        .map(|a| {
            let (msg, _) = a.into_parts();
            let shape = match msg.dataspace.dataspace_type {
                DataspaceType::Scalar | DataspaceType::Null => Vec::new(),
                DataspaceType::Simple => msg.dataspace.dims,
            };
            ExistingAttribute {
                name: msg.name,
                datatype: msg.datatype,
                shape,
                raw_data: msg.raw_data,
            }
        })
        .collect()
}

fn reject_dense_attributes(header: &ParsedHeader, key: &str) -> Result<Option<(u64, u16)>> {
    let mut attr_info_max_ci_offset = None;
    for msg in &header.messages {
        if msg.type_id == MSG_ATTRIBUTE_INFO {
            let p = &msg.payload;
            if p.len() < 18 || p[0] != 0 {
                return Err(Error::UnsupportedFeature(format!(
                    "unsupported MSG_ATTRIBUTE_INFO in object header '{key}'"
                )));
            }
            let flags = p[1];
            let fheap_off = if (flags & 0x01) != 0 { 10usize } else { 2usize };
            if fheap_off + 8 > p.len() {
                return Err(Error::InvalidDefinition(
                    "truncated MSG_ATTRIBUTE_INFO fractal heap address".into(),
                ));
            }
            let fheap = read_u64_le(&p[fheap_off..fheap_off + 8])?;
            if fheap != UNDEFINED_ADDRESS {
                return Err(Error::UnsupportedFeature(format!(
                    "dense attribute storage (MSG_ATTRIBUTE_INFO) is not supported on '{key}'"
                )));
            }
            if (flags & 0x01) != 0 {
                let max_ci = u16::from_le_bytes([p[2], p[3]]);
                attr_info_max_ci_offset = Some((
                    checked_add_u64(msg.payload_offset, 2, "max_ci offset")?,
                    max_ci,
                ));
            }
        }
    }
    Ok(attr_info_max_ci_offset)
}

fn parse_object_header<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    address: u64,
    visited: &mut BTreeSet<u64>,
) -> Result<ParsedHeader> {
    if !visited.insert(address) {
        return Err(Error::InvalidDefinition(
            "cycle detected in HDF5 object headers".into(),
        ));
    }
    let prefix = read_exact_at(file, file_len, address, 6)?;
    if &prefix[..4] != b"OHDR" || prefix[4] != 2 {
        return Err(Error::UnsupportedFeature(format!(
            "incremental append requires HDF5 v2 object headers (at {address:#x})"
        )));
    }
    let flags = prefix[5];
    let size_width = 1usize << usize::from(flags & 0x03);
    let mut cursor = 6u64;
    if (flags & 0x20) != 0 {
        cursor = checked_add_u64(cursor, 16, "OHDR timestamps")?;
    }
    if (flags & 0x10) != 0 {
        cursor = checked_add_u64(cursor, 4, "OHDR phase change")?;
    }
    let size_bytes = read_exact_at(
        file,
        file_len,
        checked_add_u64(address, cursor, "OHDR size")?,
        size_width,
    )?;
    let chunk0_size = read_uvar_le(&size_bytes)?;
    cursor = checked_add_u64(
        cursor,
        u64::try_from(size_width).unwrap_or(0),
        "OHDR chunk0",
    )?;
    let chunk0_offset = checked_add_u64(address, cursor, "OHDR chunk0 offset")?;
    let chunk0_len = checked_usize(chunk0_size, "OHDR chunk0 size")?;
    let chunk0 = read_exact_at(file, file_len, chunk0_offset, chunk0_len)?;

    let body_len = checked_usize(
        checked_add_u64(cursor, chunk0_size, "OHDR body")?,
        "OHDR body",
    )?;
    let sum_bytes = read_exact_at(
        file,
        file_len,
        checked_add_u64(
            address,
            u64::try_from(body_len).unwrap_or(0),
            "OHDR checksum",
        )?,
        4,
    )?;
    let expected_sum = read_u32_le(&sum_bytes)?;
    let full_body = read_exact_at(file, file_len, address, body_len)?;
    if jenkins_lookup3(&full_body) != expected_sum {
        return Err(Error::InvalidDefinition(format!(
            "OHDR checksum mismatch at {address:#x}"
        )));
    }

    let track_order = (flags & 0x04) != 0;
    let mut chunks = vec![ParsedHeaderChunk {
        address,
        header_body_len: body_len,
        body_start: chunk0_offset,
        body_len: chunk0_len,
        is_ochk: false,
        parent_cont_payload_offset: None,
        continuation_count: 0,
    }];
    let mut messages = Vec::new();
    let mut continuations = Vec::new();
    let prev_conts = continuations.len();
    parse_header_messages(
        &chunk0,
        chunk0_offset,
        0,
        track_order,
        &mut messages,
        &mut continuations,
    )?;
    chunks[0].continuation_count = continuations.len() - prev_conts;

    let mut chunk_visited = BTreeSet::new();
    chunk_visited.insert(address);
    let mut chunk_count = 0usize;
    while let Some((cont_addr, cont_size, parent_cont_payload_offset)) = continuations.pop() {
        chunk_count += 1;
        if chunk_count > MAX_HEADER_CHUNKS {
            return Err(Error::InvalidDefinition(
                "object header continuation count exceeded safety bound".into(),
            ));
        }
        if !chunk_visited.insert(cont_addr) {
            return Err(Error::InvalidDefinition(
                "cycle detected in object header continuations".into(),
            ));
        }
        let cont_len = checked_usize(cont_size, "OCHK length")?;
        if cont_len < 8 {
            return Err(Error::InvalidDefinition("OCHK block too short".into()));
        }
        let cont = read_exact_at(file, file_len, cont_addr, cont_len)?;
        if &cont[..4] != b"OCHK" {
            return Err(Error::InvalidDefinition("invalid OCHK signature".into()));
        }
        let chk_pos = cont_len - 4;
        if jenkins_lookup3(&cont[..chk_pos]) != read_u32_le(&cont[chk_pos..])? {
            return Err(Error::InvalidDefinition("OCHK checksum mismatch".into()));
        }
        let body_start = checked_add_u64(cont_addr, 4, "OCHK messages")?;
        let chunk_idx = chunks.len();
        chunks.push(ParsedHeaderChunk {
            address: cont_addr,
            header_body_len: chk_pos,
            body_start,
            body_len: chk_pos - 4,
            is_ochk: true,
            parent_cont_payload_offset: Some(parent_cont_payload_offset),
            continuation_count: 0,
        });
        let prev_conts = continuations.len();
        parse_header_messages(
            &cont[4..chk_pos],
            body_start,
            chunk_idx,
            track_order,
            &mut messages,
            &mut continuations,
        )?;
        chunks[chunk_idx].continuation_count = continuations.len() - prev_conts;
    }

    Ok(ParsedHeader {
        address,
        track_order,
        chunks,
        messages,
    })
}

#[derive(Debug)]
struct RawHeaderMessage {
    type_id: u8,
    flags: u8,
    creation_order: Option<u16>,
    payload: Vec<u8>,
}

fn push_raw_header_message(
    dst: &mut Vec<u8>,
    msg: &RawHeaderMessage,
    track_order: bool,
) -> Result<()> {
    let size = u16::try_from(msg.payload.len()).map_err(|_| {
        Error::UnsupportedFeature("header message payload exceeds u16 capacity".into())
    })?;
    dst.push(msg.type_id);
    dst.extend_from_slice(&size.to_le_bytes());
    dst.push(msg.flags);
    if track_order {
        dst.extend_from_slice(&msg.creation_order.unwrap_or(0).to_le_bytes());
    }
    dst.extend_from_slice(&msg.payload);
    Ok(())
}

fn encode_raw_object_header_v2(
    messages: &[RawHeaderMessage],
    track_order: bool,
) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    for msg in messages {
        push_raw_header_message(&mut body, msg, track_order)?;
    }
    let mut flags = 0u8;
    let size_width: usize = if u8::try_from(body.len()).is_ok() {
        1
    } else if u16::try_from(body.len()).is_ok() {
        flags |= 0x01;
        2
    } else if u32::try_from(body.len()).is_ok() {
        flags |= 0x02;
        4
    } else {
        flags |= 0x03;
        8
    };
    if track_order {
        flags |= 0x04;
    }
    let mut header = Vec::with_capacity(6 + size_width + body.len() + 4);
    header.extend_from_slice(b"OHDR");
    header.push(2);
    header.push(flags);
    let size_le = (body.len() as u64).to_le_bytes();
    header.extend_from_slice(&size_le[..size_width]);
    header.extend_from_slice(&body);
    let checksum = jenkins_lookup3(&header);
    header.extend_from_slice(&checksum.to_le_bytes());
    Ok(header)
}

fn encode_ochk_block(messages: &[RawHeaderMessage], track_order: bool) -> Result<Vec<u8>> {
    let mut bytes = Vec::from(&b"OCHK"[..]);
    for msg in messages {
        push_raw_header_message(&mut bytes, msg, track_order)?;
    }
    let checksum = jenkins_lookup3(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    Ok(bytes)
}

fn find_header_chunk_index(header: &ParsedHeader, offset: u64) -> Result<usize> {
    header
        .chunks
        .iter()
        .position(|c| {
            let end = c
                .address
                .saturating_add(u64::try_from(c.header_body_len).unwrap_or(u64::MAX));
            offset >= c.address && offset < end
        })
        .ok_or_else(|| {
            Error::InvalidDefinition(format!(
                "offset {offset:#x} does not fall inside any chunk of object header {:#x}",
                header.address
            ))
        })
}

fn validate_reference_list_layout(datatype: &Datatype, raw_data: &[u8]) -> Result<()> {
    let Datatype::Compound { size, fields } = datatype else {
        return Err(Error::UnsupportedFeature(
            "REFERENCE_LIST attribute must use compound datatype".into(),
        ));
    };
    if *size != 16 {
        return Err(Error::UnsupportedFeature(format!(
            "REFERENCE_LIST compound entry size {size} is not supported (expected 16)"
        )));
    }
    let has_ref_field = fields.iter().any(|f| {
        f.byte_offset == 0
            && matches!(
                f.datatype,
                Datatype::Reference {
                    ref_type: ReferenceType::Object,
                    size: 8,
                }
            )
    });
    let has_dim_field = fields.iter().any(|f| {
        f.byte_offset == 8
            && matches!(
                f.datatype,
                Datatype::FixedPoint {
                    size: 4,
                    signed: false,
                    byte_order: hdf5_core::ByteOrder::LittleEndian,
                }
            )
    });
    if !has_ref_field || !has_dim_field {
        return Err(Error::UnsupportedFeature(
            "REFERENCE_LIST compound layout does not match { object_ref(8) @ 0, u32 le @ 8 }"
                .into(),
        ));
    }
    if raw_data.len() % 16 != 0 {
        return Err(Error::InvalidDefinition(format!(
            "REFERENCE_LIST raw byte length {} is not a multiple of 16",
            raw_data.len()
        )));
    }
    Ok(())
}

/// Minimum HDF5 v1 global heap (`GCOL`) collection size enforced by `libhdf5`.
const GLOBAL_HEAP_MIN_COLLECTION_SIZE: u64 = 4096;

/// Encode raw global-heap payloads into one or more 8-byte-aligned HDF5 v1
/// `GCOL` collections, returning concatenated bytes and `(rel_coll_off, obj_idx)`.
fn encode_gcol_collections(items: &[&[u8]]) -> Result<(Vec<u8>, Vec<(u64, u16)>)> {
    if items.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let max_per_collection = usize::from(u16::MAX);
    let mut bytes = Vec::new();
    let mut locations = Vec::with_capacity(items.len());
    for chunk in items.chunks(max_per_collection) {
        let rel_coll_off = u64::try_from(bytes.len())
            .map_err(|_| Error::InvalidDefinition("global heap offset overflow".into()))?;
        let mut objects_len = 0usize;
        for &payload in chunk {
            let padded_u64 = align_u64(
                u64::try_from(payload.len())
                    .map_err(|_| Error::InvalidDefinition("global heap item overflow".into()))?,
                8,
            );
            let padded = checked_usize(padded_u64, "global heap padded length")?;
            objects_len = objects_len
                .checked_add(16)
                .and_then(|v| v.checked_add(padded))
                .ok_or_else(|| Error::InvalidDefinition("global heap body overflow".into()))?;
        }
        // libhdf5 requires collections >= 4096 bytes with the trailing free-space
        // object (index 0) declaring the remaining bytes including its 16-byte header.
        let used_u64 = checked_add_u64(
            16,
            u64::try_from(objects_len)
                .map_err(|_| Error::InvalidDefinition("global heap body overflow".into()))?,
            "global heap used size",
        )?;
        let coll_size_u64 = align_u64(
            checked_add_u64(used_u64, 16, "global heap free object end")?,
            8,
        )
        .max(GLOBAL_HEAP_MIN_COLLECTION_SIZE);
        let free_space_u64 = coll_size_u64.saturating_sub(used_u64);
        let coll_size = checked_usize(coll_size_u64, "global heap collection size")?;
        let target_end = checked_usize(
            checked_add_u64(rel_coll_off, coll_size_u64, "global heap end")?,
            "global heap end",
        )?;
        bytes.reserve(coll_size);
        bytes.extend_from_slice(b"GCOL");
        bytes.push(1);
        bytes.extend_from_slice(&[0u8; 3]);
        bytes.extend_from_slice(&coll_size_u64.to_le_bytes());
        for (pos, &payload) in chunk.iter().enumerate() {
            let obj_idx = u16::try_from(pos + 1).map_err(|_| {
                Error::InvalidDefinition("global heap object index exceeds u16::MAX".into())
            })?;
            let obj_len_u64 = u64::try_from(payload.len())
                .map_err(|_| Error::InvalidDefinition("global heap item overflow".into()))?;
            bytes.extend_from_slice(&obj_idx.to_le_bytes());
            bytes.extend_from_slice(&1u16.to_le_bytes()); // ref_count = 1
            bytes.extend_from_slice(&[0u8; 4]);
            bytes.extend_from_slice(&obj_len_u64.to_le_bytes());
            bytes.extend_from_slice(payload);
            let pad = (8 - (payload.len() % 8)) % 8;
            bytes.resize(bytes.len() + pad, 0);
            locations.push((rel_coll_off, obj_idx));
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 4]);
        bytes.extend_from_slice(&free_space_u64.to_le_bytes());
        bytes.resize(target_end, 0);
    }
    Ok((bytes, locations))
}

fn parse_header_messages(
    block: &[u8],
    base_offset: u64,
    chunk_index: usize,
    track_order: bool,
    messages: &mut Vec<ParsedMessage>,
    continuations: &mut Vec<(u64, u64, u64)>,
) -> Result<()> {
    let hdr_len = if track_order { 6usize } else { 4usize };
    let mut pos = 0usize;
    while pos + hdr_len <= block.len() {
        let type_id = block[pos];
        let size = usize::from(u16::from_le_bytes([block[pos + 1], block[pos + 2]]));
        let flags = block[pos + 3];
        let creation_order =
            track_order.then(|| u16::from_le_bytes([block[pos + 4], block[pos + 5]]));
        let payload_start = pos + hdr_len;
        let payload_end = payload_start
            .checked_add(size)
            .ok_or_else(|| Error::InvalidDefinition("header message overflow".into()))?;
        if payload_end > block.len() {
            return Err(Error::InvalidDefinition(
                "header message exceeds chunk boundary".into(),
            ));
        }
        let payload = &block[payload_start..payload_end];
        let payload_offset = checked_add_u64(
            base_offset,
            u64::try_from(payload_start).unwrap_or(0),
            "message offset",
        )?;
        if type_id == MSG_CONTINUATION {
            if payload.len() < 16 {
                return Err(Error::InvalidDefinition(
                    "truncated continuation message".into(),
                ));
            }
            continuations.push((
                read_u64_le(&payload[..8])?,
                read_u64_le(&payload[8..16])?,
                payload_offset,
            ));
        } else if type_id != MSG_NIL {
            let msg_offset = checked_add_u64(
                base_offset,
                u64::try_from(pos).unwrap_or(0),
                "message header offset",
            )?;
            messages.push(ParsedMessage {
                type_id,
                flags,
                creation_order,
                payload: payload.to_vec(),
                chunk_index,
                msg_offset,
                msg_total_len: hdr_len + size,
                payload_offset,
            });
        }
        pos = payload_end;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive graph walk carrying file handle, caches, and optional lazy hdf5-reader"
)]
fn walk_group<F: Read + Seek>(
    file: &mut BaseOffsetStream<F>,
    file_len: u64,
    path: &str,
    address: u64,
    active_stack: &mut BTreeSet<u64>,
    groups: &mut BTreeMap<String, ParsedGroup>,
    datasets: &mut BTreeMap<String, DatasetEntry>,
    committed_datatypes: &mut BTreeMap<String, CommittedDatatypeEntry>,
    reader_state: &mut ReaderState<F>,
    read_only_reason: &mut Option<String>,
) -> Result<()> {
    if !active_stack.insert(address) {
        return Err(Error::InvalidDefinition(
            "cycle detected in HDF5 object graph".into(),
        ));
    }
    let res = (|| -> Result<()> {
        let mut header_visited = BTreeSet::new();
        let header = match parse_object_header(file, file_len, address, &mut header_visited) {
            Ok(h) => h,
            Err(Error::UnsupportedFeature(msg)) => {
                reader_state.ensure_loaded(file, file_len)?;
                if let Some(r) = reader_state.reader.as_ref() {
                    index_via_reader(r, groups, datasets)?;
                    *read_only_reason = Some(msg);
                    return Ok(());
                }
                return Err(Error::UnsupportedFeature(msg));
            }
            Err(err) => return Err(err),
        };
        for msg in &header.messages {
            if msg.type_id == MSG_LINK_INFO {
                if (msg.flags & MSG_FLAG_SHARED) != 0 {
                    return Err(Error::UnsupportedFeature(
                        "shared link-info messages are not supported by incremental append".into(),
                    ));
                }
                if msg.payload.len() >= 18 {
                    let flags = msg.payload[1];
                    let off = if (flags & 0x01) != 0 { 10usize } else { 2usize };
                    if off + 8 <= msg.payload.len() {
                        let fheap = read_u64_le(&msg.payload[off..off + 8])?;
                        if fheap != UNDEFINED_ADDRESS {
                            return Err(Error::UnsupportedFeature(
                                "incremental append requires compact group link storage".into(),
                            ));
                        }
                    }
                }
            }
        }
        let links = extract_links(&header)?;
        let attributes = extract_attributes_with_sohm(file, file_len, &header, reader_state, path)?;
        groups.insert(
            path.to_string(),
            ParsedGroup {
                address,
                links: links.clone(),
                attributes,
                header: Some(header),
            },
        );
        for link in links {
            let child_path = if path.is_empty() {
                link.name
            } else {
                format!("{path}/{}", link.name)
            };
            walk_object(
                file,
                file_len,
                &child_path,
                link.target_address,
                active_stack,
                groups,
                datasets,
                committed_datatypes,
                reader_state,
                read_only_reason,
            )?;
        }
        Ok(())
    })();
    active_stack.remove(&address);
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive object walk carrying file handle, caches, and optional lazy hdf5-reader"
)]
fn walk_object<F: Read + Seek>(
    file: &mut BaseOffsetStream<F>,
    file_len: u64,
    path: &str,
    address: u64,
    active_stack: &mut BTreeSet<u64>,
    groups: &mut BTreeMap<String, ParsedGroup>,
    datasets: &mut BTreeMap<String, DatasetEntry>,
    committed_datatypes: &mut BTreeMap<String, CommittedDatatypeEntry>,
    reader_state: &mut ReaderState<F>,
    read_only_reason: &mut Option<String>,
) -> Result<()> {
    if active_stack.contains(&address) {
        return Err(Error::InvalidDefinition(
            "cycle detected in HDF5 object graph".into(),
        ));
    }
    let mut peek_visited = BTreeSet::new();
    let header = parse_object_header(file, file_len, address, &mut peek_visited)?;
    let has_dataspace = header.messages.iter().any(|m| m.type_id == MSG_DATASPACE);
    let has_datatype = header.messages.iter().any(|m| m.type_id == MSG_DATATYPE);
    if has_dataspace && has_datatype {
        let entry = build_dataset_entry(file, file_len, path, header, reader_state)?;
        datasets.insert(path.to_string(), entry);
        Ok(())
    } else if has_datatype {
        if let Some(dt_msg) = header.messages.iter().find(|m| m.type_id == MSG_DATATYPE) {
            if (dt_msg.flags & MSG_FLAG_SHARED) == 0 {
                let datatype =
                    reader_dt::parse(&mut HdfCursor::new(&dt_msg.payload), dt_msg.payload.len())
                        .map_err(reader_err)?
                        .datatype;
                committed_datatypes.insert(
                    path.to_string(),
                    CommittedDatatypeEntry { address, datatype },
                );
            }
        }
        Ok(())
    } else {
        walk_group(
            file,
            file_len,
            path,
            address,
            active_stack,
            groups,
            datasets,
            committed_datatypes,
            reader_state,
            read_only_reason,
        )
    }
}

fn encode_nil_header_message(msg_total_len: usize, track_order: bool) -> Result<Vec<u8>> {
    let hdr_len = if track_order { 6usize } else { 4usize };
    let payload_len = msg_total_len
        .checked_sub(hdr_len)
        .ok_or_else(|| Error::InvalidDefinition("header message shorter than header".into()))?;
    let mut buf = Vec::with_capacity(msg_total_len);
    push_raw_header_message(
        &mut buf,
        &RawHeaderMessage {
            type_id: MSG_NIL,
            flags: 0,
            creation_order: track_order.then_some(0),
            payload: vec![0u8; payload_len],
        },
        track_order,
    )?;
    Ok(buf)
}

fn group_has_link(group: &ParsedGroup, leaf: &str) -> Result<bool> {
    if let Some(header) = group.header.as_ref() {
        for msg in &header.messages {
            if msg.type_id != MSG_LINK {
                continue;
            }
            if (msg.flags & MSG_FLAG_SHARED) != 0 {
                return Err(Error::UnsupportedFeature(
                    "shared link messages are not supported by incremental append".into(),
                ));
            }
            let parsed =
                reader_link::parse(&mut HdfCursor::new(&msg.payload), 8, 8, msg.payload.len())
                    .map_err(reader_err)?;
            if parsed.name == leaf {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    Ok(group.links.iter().any(|l| l.name == leaf))
}

fn find_hard_link_message(header: &ParsedHeader, leaf: &str) -> Result<ParsedMessage> {
    for msg in &header.messages {
        if msg.type_id != MSG_LINK {
            continue;
        }
        if (msg.flags & MSG_FLAG_SHARED) != 0 {
            continue;
        }
        let parsed = reader_link::parse(&mut HdfCursor::new(&msg.payload), 8, 8, msg.payload.len())
            .map_err(reader_err)?;
        if parsed.name == leaf {
            if matches!(parsed.target, hdf5_core::LinkTarget::Hard { .. }) {
                return Ok(msg.clone());
            }
            return Err(Error::UnsupportedFeature(format!(
                "link '{leaf}' is not a hard link"
            )));
        }
    }
    Err(Error::InvalidDefinition(format!("link '{leaf}' not found")))
}

fn parse_hard_link_target_and_order(payload: &[u8]) -> Result<(u64, Option<u64>)> {
    let parsed = reader_link::parse(&mut HdfCursor::new(payload), 8, 8, payload.len())
        .map_err(reader_err)?;
    let target = match parsed.target {
        hdf5_core::LinkTarget::Hard { address } => address,
        _ => {
            return Err(Error::UnsupportedFeature(
                "expected hard link target".into(),
            ))
        }
    };
    Ok((target, parsed.creation_order))
}

fn rewrite_attribute_payload_name(old_payload: &[u8], new_name: &str) -> Result<Vec<u8>> {
    if old_payload.len() < 8 {
        return Err(Error::InvalidDefinition(
            "truncated attribute message".into(),
        ));
    }
    let version = old_payload[0];
    let flags = old_payload[1];
    let old_name_size = usize::from(u16::from_le_bytes([old_payload[2], old_payload[3]]));
    let dt_size = usize::from(u16::from_le_bytes([old_payload[4], old_payload[5]]));
    let ds_size = usize::from(u16::from_le_bytes([old_payload[6], old_payload[7]]));
    let new_bytes = new_name.as_bytes();
    let new_name_size = u16::try_from(new_bytes.len() + 1)
        .map_err(|_| Error::InvalidDefinition("attribute name exceeds u16 length".into()))?;

    let (tail_offset, name_enc) = match version {
        1 => {
            let name_pad = old_name_size.next_multiple_of(8);
            let off = 8usize.checked_add(name_pad).ok_or_else(|| {
                Error::InvalidDefinition("attribute v1 name offset overflow".into())
            })?;
            (off, None)
        }
        2 => {
            let off = 8usize.checked_add(old_name_size).ok_or_else(|| {
                Error::InvalidDefinition("attribute v2 name offset overflow".into())
            })?;
            (off, None)
        }
        3 => {
            let off = 9usize.checked_add(old_name_size).ok_or_else(|| {
                Error::InvalidDefinition("attribute v3 name offset overflow".into())
            })?;
            let enc = if new_name.is_ascii() { 0u8 } else { 1u8 };
            (off, Some(enc))
        }
        other => {
            return Err(Error::UnsupportedFeature(format!(
                "unsupported attribute message version {other}"
            )))
        }
    };
    if tail_offset > old_payload.len() {
        return Err(Error::InvalidDefinition(
            "attribute message truncated inside name".into(),
        ));
    }
    let mut out = Vec::with_capacity(old_payload.len() + new_bytes.len() + 8);
    out.push(version);
    out.push(flags);
    out.extend_from_slice(&new_name_size.to_le_bytes());
    out.extend_from_slice(&(dt_size as u16).to_le_bytes());
    out.extend_from_slice(&(ds_size as u16).to_le_bytes());
    if let Some(enc) = name_enc {
        out.push(enc);
    }
    out.extend_from_slice(new_bytes);
    out.push(0);
    if version == 1 {
        let pad = (8 - ((new_bytes.len() + 1) % 8)) % 8;
        out.resize(out.len() + pad, 0);
    }
    out.extend_from_slice(&old_payload[tail_offset..]);
    Ok(out)
}

fn extract_links(header: &ParsedHeader) -> Result<Vec<ParsedLink>> {
    let mut links = Vec::new();
    for msg in &header.messages {
        if msg.type_id != MSG_LINK {
            continue;
        }
        if (msg.flags & MSG_FLAG_SHARED) != 0 {
            return Err(Error::UnsupportedFeature(
                "shared link messages are not supported by incremental append".into(),
            ));
        }
        let parsed = reader_link::parse(&mut HdfCursor::new(&msg.payload), 8, 8, msg.payload.len())
            .map_err(reader_err)?;
        if let hdf5_core::LinkTarget::Hard { address } = parsed.target {
            let addr_rel =
                msg.payload.len().checked_sub(8).ok_or_else(|| {
                    Error::InvalidDefinition("truncated hard link address".into())
                })?;
            let target_address_offset = checked_add_u64(
                msg.payload_offset,
                u64::try_from(addr_rel).unwrap_or(0),
                "link target offset",
            )?;
            links.push(ParsedLink {
                name: parsed.name,
                target_address: address,
                target_address_offset,
            });
        }
    }
    Ok(links)
}

fn extract_attributes(
    header: &ParsedHeader,
    reader: &mut Option<Hdf5File>,
) -> Result<Vec<ExistingAttribute>> {
    let mut attrs = Vec::new();
    for msg in &header.messages {
        if msg.type_id != MSG_ATTRIBUTE {
            continue;
        }
        if (msg.flags & MSG_FLAG_SHARED) != 0 {
            continue;
        }
        attrs.push(parse_attribute_payload(&msg.payload, reader)?);
    }
    Ok(attrs)
}

fn extract_attributes_with_sohm<F: Read + Seek>(
    file: &mut BaseOffsetStream<F>,
    file_len: u64,
    header: &ParsedHeader,
    reader_state: &mut ReaderState<F>,
    path: &str,
) -> Result<Vec<ExistingAttribute>> {
    let has_shared = header
        .messages
        .iter()
        .any(|m| m.type_id == MSG_ATTRIBUTE && (m.flags & MSG_FLAG_SHARED) != 0);
    if has_shared {
        reader_state.ensure_loaded(file, file_len)?;
        if let Some(r) = reader_state.reader.as_ref() {
            let group_path = if path.is_empty() { "/" } else { path };
            let g = r.group(group_path).map_err(reader_err)?;
            return Ok(convert_raw_attributes(
                g.raw_attributes().map_err(reader_err)?,
            ));
        }
    }
    extract_attributes(header, &mut reader_state.reader)
}

fn parse_attribute_payload(
    payload: &[u8],
    reader: &mut Option<Hdf5File>,
) -> Result<ExistingAttribute> {
    if payload.len() < 2 {
        return Err(Error::InvalidDefinition(
            "truncated attribute message".into(),
        ));
    }
    let version = payload[0];
    let flags = payload[1];
    // Delegate standard v1/v2/v3 attributes directly to hdf5-reader.
    if version == 1 || (flags & 0x03) == 0 {
        let parsed = reader_attr::parse(&mut HdfCursor::new(payload), 8, 8, payload.len())
            .map_err(reader_err)?;
        let shape = match parsed.dataspace.dataspace_type {
            DataspaceType::Scalar | DataspaceType::Null => Vec::new(),
            DataspaceType::Simple => parsed.dataspace.dims,
        };
        return Ok(ExistingAttribute {
            name: parsed.name,
            datatype: parsed.datatype,
            shape,
            raw_data: parsed.raw_data,
        });
    }
    // Shared datatype (bit 0) and/or shared dataspace (bit 1) in attribute v2/v3.
    let hdr_len = if version == 3 { 9usize } else { 8usize };
    if payload.len() < hdr_len {
        return Err(Error::InvalidDefinition(
            "truncated shared attribute header".into(),
        ));
    }
    let name_size = usize::from(u16::from_le_bytes([payload[2], payload[3]]));
    let dt_size = usize::from(u16::from_le_bytes([payload[4], payload[5]]));
    let ds_size = usize::from(u16::from_le_bytes([payload[6], payload[7]]));
    let mut pos = hdr_len;
    if pos + name_size + dt_size + ds_size > payload.len() {
        return Err(Error::InvalidDefinition(
            "truncated shared attribute message".into(),
        ));
    }
    let name = std::str::from_utf8(&payload[pos..pos + name_size])
        .map_err(|_| Error::InvalidDefinition("invalid attribute name UTF-8".into()))?
        .trim_end_matches('\0')
        .to_string();
    pos += name_size;
    let dt_slice = &payload[pos..pos + dt_size];
    pos += dt_size;
    let ds_slice = &payload[pos..pos + ds_size];
    pos += ds_size;

    let datatype = if (flags & 0x01) != 0 {
        resolve_shared_datatype_via_reader(dt_slice, reader)?
    } else {
        reader_dt::parse(&mut HdfCursor::new(dt_slice), dt_slice.len())
            .map_err(reader_err)?
            .datatype
    };
    let shape = if (flags & 0x02) != 0 {
        resolve_shared_dataspace_via_reader(ds_slice, reader)?
    } else {
        let ds_msg = reader_ds::parse(&mut HdfCursor::new(ds_slice), 8, 8, ds_slice.len())
            .map_err(reader_err)?;
        match ds_msg.dataspace_type {
            DataspaceType::Scalar | DataspaceType::Null => Vec::new(),
            DataspaceType::Simple => ds_msg.dims,
        }
    };
    Ok(ExistingAttribute {
        name,
        datatype,
        shape,
        raw_data: payload[pos..].to_vec(),
    })
}

fn resolve_shared_hdf_message(
    payload: &[u8],
    msg_type: u8,
    reader: &Option<Hdf5File>,
) -> Result<hdf5_reader::messages::HdfMessage> {
    let r = reader.as_ref().ok_or_else(|| {
        Error::UnsupportedFeature(format!(
            "shared message type {msg_type:#x} requires reader context"
        ))
    })?;
    let shared = reader_shared::parse(
        &mut HdfCursor::new(payload),
        u16::from(msg_type),
        8,
        8,
        payload.len(),
    )
    .map_err(reader_err)?;
    match shared {
        reader_shared::SharedMessage::SharedInOhdr { address, .. } => {
            let hdr = r.get_or_parse_header(address).map_err(reader_err)?;
            hdr.messages
                .iter()
                .find(|m| message_type_matches(m, msg_type))
                .cloned()
                .ok_or_else(|| {
                    Error::InvalidDefinition(format!(
                        "shared object header at {address:#x} missing message type {msg_type:#x}"
                    ))
                })
        }
        reader_shared::SharedMessage::SharedInSohm { heap_id, .. } => r
            .resolve_sohm_message(&heap_id, u16::from(msg_type))
            .map_err(reader_err)?
            .ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "SOHM shared message type {msg_type:#x} could not be resolved"
                ))
            }),
    }
}

fn message_type_matches(msg: &hdf5_reader::messages::HdfMessage, msg_type: u8) -> bool {
    match msg_type {
        MSG_DATASPACE => matches!(msg, hdf5_reader::messages::HdfMessage::Dataspace(_)),
        MSG_DATATYPE => matches!(msg, hdf5_reader::messages::HdfMessage::Datatype(_)),
        MSG_FILL_VALUE => matches!(msg, hdf5_reader::messages::HdfMessage::FillValue(_)),
        MSG_FILTER_PIPELINE => {
            matches!(msg, hdf5_reader::messages::HdfMessage::FilterPipeline(_))
        }
        _ => false,
    }
}

fn resolve_shared_datatype_via_reader(
    dt_slice: &[u8],
    reader: &mut Option<Hdf5File>,
) -> Result<Datatype> {
    match resolve_shared_hdf_message(dt_slice, MSG_DATATYPE, reader)? {
        hdf5_reader::messages::HdfMessage::Datatype(d) => Ok(d.datatype),
        _ => Err(Error::InvalidDefinition(
            "resolved shared datatype message had unexpected type".into(),
        )),
    }
}

fn resolve_shared_dataspace_via_reader(
    ds_slice: &[u8],
    reader: &mut Option<Hdf5File>,
) -> Result<Vec<u64>> {
    match resolve_shared_hdf_message(ds_slice, MSG_DATASPACE, reader)? {
        hdf5_reader::messages::HdfMessage::Dataspace(ds) => Ok(match ds.dataspace_type {
            DataspaceType::Scalar | DataspaceType::Null => Vec::new(),
            DataspaceType::Simple => ds.dims,
        }),
        _ => Err(Error::InvalidDefinition(
            "resolved shared dataspace message had unexpected type".into(),
        )),
    }
}

fn build_dataset_entry<F: Read + Seek>(
    file: &mut BaseOffsetStream<F>,
    file_len: u64,
    path: &str,
    header: ParsedHeader,
    reader_state: &mut ReaderState<F>,
) -> Result<DatasetEntry> {
    reader_state.ensure_for_header(file, file_len, &header)?;
    let reader = &mut reader_state.reader;

    let ds_msg = header
        .messages
        .iter()
        .find(|m| m.type_id == MSG_DATASPACE)
        .ok_or_else(|| Error::InvalidDefinition("dataset missing dataspace message".into()))?;
    let (shape, max_shape, dataspace_shape_offset) = if (ds_msg.flags & MSG_FLAG_SHARED) != 0 {
        match resolve_shared_hdf_message(&ds_msg.payload, MSG_DATASPACE, reader)? {
            hdf5_reader::messages::HdfMessage::Dataspace(d) => (d.dims, d.max_dims, None),
            _ => {
                return Err(Error::InvalidDefinition(
                    "resolved shared dataspace had unexpected type".into(),
                ));
            }
        }
    } else {
        let parsed = reader_ds::parse(
            &mut HdfCursor::new(&ds_msg.payload),
            8,
            8,
            ds_msg.payload.len(),
        )
        .map_err(reader_err)?;
        let rel_off = match ds_msg.payload.first().copied() {
            Some(1) => 8u64,
            Some(2) => 4u64,
            _ => 0u64,
        };
        let off = checked_add_u64(ds_msg.payload_offset, rel_off, "dataspace shape offset")?;
        (parsed.dims, parsed.max_dims, Some(off))
    };

    let dt_msg = header
        .messages
        .iter()
        .find(|m| m.type_id == MSG_DATATYPE)
        .ok_or_else(|| Error::InvalidDefinition("dataset missing datatype message".into()))?;
    let datatype = if (dt_msg.flags & MSG_FLAG_SHARED) != 0 {
        resolve_shared_datatype_via_reader(&dt_msg.payload, reader)?
    } else {
        reader_dt::parse(&mut HdfCursor::new(&dt_msg.payload), dt_msg.payload.len())
            .map_err(reader_err)?
            .datatype
    };
    let element_size = datatype_element_size(&datatype)?;

    let (fill_value, fill_time) =
        if let Some(fv_msg) = header.messages.iter().find(|m| m.type_id == MSG_FILL_VALUE) {
            if (fv_msg.flags & MSG_FLAG_SHARED) != 0 {
                match resolve_shared_hdf_message(&fv_msg.payload, MSG_FILL_VALUE, reader)? {
                    hdf5_reader::messages::HdfMessage::FillValue(f) => (f.value, f.fill_time),
                    _ => (None, FillTime::IfSet),
                }
            } else {
                let parsed = reader_fv::parse_new(
                    &mut HdfCursor::new(&fv_msg.payload),
                    8,
                    8,
                    fv_msg.payload.len(),
                )
                .map_err(reader_err)?;
                (parsed.value, parsed.fill_time)
            }
        } else if let Some(old_fv) = header
            .messages
            .iter()
            .find(|m| m.type_id == MSG_FILL_VALUE_OLD)
        {
            let parsed = reader_fv::parse_old(
                &mut HdfCursor::new(&old_fv.payload),
                8,
                8,
                old_fv.payload.len(),
            )
            .map_err(reader_err)?;
            (parsed.value, parsed.fill_time)
        } else {
            (None, FillTime::IfSet)
        };

    let filters = if let Some(fp_msg) = header
        .messages
        .iter()
        .find(|m| m.type_id == MSG_FILTER_PIPELINE)
    {
        if (fp_msg.flags & MSG_FLAG_SHARED) != 0 {
            match resolve_shared_hdf_message(&fp_msg.payload, MSG_FILTER_PIPELINE, reader)? {
                hdf5_reader::messages::HdfMessage::FilterPipeline(fp) => fp.filters,
                _ => Vec::new(),
            }
        } else {
            reader_fp::parse(
                &mut HdfCursor::new(&fp_msg.payload),
                8,
                8,
                fp_msg.payload.len(),
            )
            .map_err(reader_err)?
            .filters
        }
    } else {
        Vec::new()
    };

    let layout_msg = header
        .messages
        .iter()
        .find(|m| m.type_id == MSG_DATA_LAYOUT)
        .ok_or_else(|| Error::InvalidDefinition("dataset missing layout message".into()))?;
    if (layout_msg.flags & MSG_FLAG_SHARED) != 0 {
        return Err(Error::UnsupportedFeature(
            "shared data-layout messages are not supported by incremental append".into(),
        ));
    }
    let layout = parse_layout_with_offsets(layout_msg, shape.len(), dataspace_shape_offset)?;

    let has_shared_attr = header
        .messages
        .iter()
        .any(|m| m.type_id == MSG_ATTRIBUTE && (m.flags & MSG_FLAG_SHARED) != 0);
    let attributes = if has_shared_attr {
        let mut attrs = Vec::new();
        for msg in &header.messages {
            if msg.type_id != MSG_ATTRIBUTE {
                continue;
            }
            if (msg.flags & MSG_FLAG_SHARED) != 0 {
                let shared = reader_shared::parse(
                    &mut HdfCursor::new(&msg.payload),
                    u16::from(MSG_ATTRIBUTE),
                    8,
                    8,
                    msg.payload.len(),
                )
                .map_err(reader_err)?;
                match (shared, reader.as_ref()) {
                    (reader_shared::SharedMessage::SharedInSohm { heap_id, .. }, Some(r)) => {
                        if let Some(raw_payload) = r
                            .resolve_sohm_payload(&heap_id, u16::from(MSG_ATTRIBUTE))
                            .map_err(reader_err)?
                        {
                            attrs.push(parse_attribute_payload(&raw_payload, reader)?);
                        }
                    }
                    _ => {
                        let r = reader.as_ref().ok_or_else(|| {
                            Error::UnsupportedFeature(
                                "shared attribute requires reader context".into(),
                            )
                        })?;
                        attrs = convert_raw_attributes(
                            r.dataset(path)
                                .map_err(reader_err)?
                                .raw_attributes()
                                .map_err(reader_err)?,
                        );
                        break;
                    }
                }
            } else {
                attrs.push(parse_attribute_payload(&msg.payload, reader)?);
            }
        }
        attrs
    } else {
        extract_attributes(&header, reader)?
    };

    Ok(DatasetEntry {
        info: ExistingDatasetInfo {
            path: path.to_string(),
            address: header.address,
            datatype,
            element_size,
            shape,
            max_shape,
            chunk_shape: layout.chunk_shape.clone(),
            filters,
            fill_value,
            fill_time,
            attributes,
        },
        layout,
        header: Some(header),
    })
}

fn parse_layout_with_offsets(
    msg: &ParsedMessage,
    dataset_rank: usize,
    dataspace_shape_offset: Option<u64>,
) -> Result<ParsedDatasetLayout> {
    let p = &msg.payload;
    let parsed = reader_layout::parse(&mut HdfCursor::new(p), 8, 8, p.len())
        .map_err(reader_err)?
        .layout;
    let version = p.first().copied().unwrap_or(0);

    match parsed {
        DataLayout::Compact { .. } => Ok(ParsedDatasetLayout {
            chunk_shape: None,
            kind: LayoutKind::Compact,
            dataspace_shape_offset,
        }),
        DataLayout::Virtual { .. } => Ok(ParsedDatasetLayout {
            chunk_shape: None,
            kind: LayoutKind::ReadOnly,
            dataspace_shape_offset,
        }),
        DataLayout::Contiguous { address, .. } => Ok(ParsedDatasetLayout {
            chunk_shape: None,
            kind: LayoutKind::Contiguous { address },
            dataspace_shape_offset,
        }),
        DataLayout::Chunked {
            address,
            dims,
            chunk_indexing,
            ..
        } => {
            let mut chunk_shape: Vec<u64> = dims.into_iter().map(u64::from).collect();
            // Layout v4/v5 includes the trailing element-size entry in `dims`.
            if version >= 4 && chunk_shape.len() == dataset_rank.saturating_add(1) {
                let _ = chunk_shape.pop();
            }
            if chunk_shape.len() != dataset_rank {
                return Err(Error::InvalidDefinition(format!(
                    "chunk layout rank {} does not match dataset rank {dataset_rank}",
                    chunk_shape.len()
                )));
            }
            if chunk_shape.contains(&0) {
                return Err(Error::InvalidDefinition(
                    "chunk layout dimension must be non-zero".into(),
                ));
            }
            let kind = match version {
                3 => LayoutKind::V3BTree {
                    btree_address: address,
                    btree_address_offset: checked_add_u64(msg.payload_offset, 3, "btree offset")?,
                },
                4 | 5 => match chunk_indexing {
                    Some(ChunkIndexing::SingleChunk {
                        filtered_size,
                        filters,
                    }) => {
                        let flags = p.get(2).copied().unwrap_or(0);
                        let chunk_size_len = 8u8;
                        let (addr_off, fs_off, fm_off) = locate_v4_single_chunk_fields(
                            p,
                            msg.payload_offset,
                            flags,
                            chunk_size_len,
                        )?;
                        LayoutKind::V4SingleChunk {
                            address,
                            address_offset: addr_off,
                            filtered_size_offset: fs_off,
                            filter_mask_offset: fm_off,
                            chunk_size_len,
                            filtered_size,
                            filter_mask: filters,
                        }
                    }
                    Some(ChunkIndexing::Implicit) => LayoutKind::V4Implicit {
                        base_address: address,
                    },
                    Some(ChunkIndexing::FixedArray { chunk_size_len, .. }) => {
                        let addr_len = 8u64;
                        let payload_len = u64::try_from(p.len()).unwrap_or(0);
                        let rel = payload_len.checked_sub(addr_len).ok_or_else(|| {
                            Error::InvalidDefinition(
                                "v4 fixed-array layout message shorter than address field".into(),
                            )
                        })?;
                        let address_offset =
                            checked_add_u64(msg.payload_offset, rel, "fixed array address offset")?;
                        LayoutKind::V4FixedArray {
                            address,
                            address_offset,
                            chunk_size_len,
                        }
                    }
                    Some(ChunkIndexing::ExtensibleArray { .. }) => LayoutKind::V4ExtensibleArray,
                    Some(ChunkIndexing::BTreeV2) => LayoutKind::V4BTreeV2,
                    None => LayoutKind::ReadOnly,
                },
                _ => LayoutKind::ReadOnly,
            };
            Ok(ParsedDatasetLayout {
                chunk_shape: Some(chunk_shape),
                kind,
                dataspace_shape_offset,
            })
        }
    }
}

fn locate_v4_single_chunk_fields(
    payload: &[u8],
    payload_offset: u64,
    flags: u8,
    chunk_size_len: u8,
) -> Result<(u64, Option<u64>, Option<u64>)> {
    // Layout v4/v5 SingleChunk tail:
    //   address(8) sits immediately after (flags, ndims, dim_size_enc, dims, index_type=1, [filtered_size, filter_mask]).
    // Because the header ends at `address` (or `address + filtered_size + filter_mask`),
    // locate from the start matching `hdf5-reader`'s dim width encoding.
    let ndims = usize::from(
        *payload
            .get(3)
            .ok_or_else(|| Error::InvalidDefinition("truncated v4 layout ndims".into()))?,
    );
    let dim_enc = usize::from(
        *payload
            .get(4)
            .ok_or_else(|| Error::InvalidDefinition("truncated v4 layout dim_size_enc".into()))?,
    );
    let filtered = (flags & 0x02) != 0;
    let tail_len = if filtered {
        usize::from(chunk_size_len) + 4 + 8
    } else {
        8
    };
    for dim_bytes in [dim_enc, dim_enc.saturating_add(1)] {
        let Some(idx_type_pos) = 5usize.checked_add(ndims.saturating_mul(dim_bytes)) else {
            continue;
        };
        if payload.get(idx_type_pos) == Some(&1u8) && idx_type_pos + 1 + tail_len == payload.len() {
            let mut pos = idx_type_pos + 1;
            let (fs_off, fm_off) = if filtered {
                let fs = checked_add_u64(
                    payload_offset,
                    u64::try_from(pos).unwrap_or(0),
                    "single chunk filtered_size offset",
                )?;
                pos += usize::from(chunk_size_len);
                let fm = checked_add_u64(
                    payload_offset,
                    u64::try_from(pos).unwrap_or(0),
                    "single chunk filter_mask offset",
                )?;
                pos += 4;
                (Some(fs), Some(fm))
            } else {
                (None, None)
            };
            let addr_off = checked_add_u64(
                payload_offset,
                u64::try_from(pos).unwrap_or(0),
                "single chunk address offset",
            )?;
            return Ok((addr_off, fs_off, fm_off));
        }
    }
    Err(Error::InvalidDefinition(
        "could not locate v4 SingleChunk address field".into(),
    ))
}

type BTreeV1IndexResult = (BTreeMap<Vec<u64>, ChunkLocation>, Vec<(u64, u64)>);

fn read_btree_v1_chunks<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    root_addr: u64,
    chunk_shape: &[u64],
) -> Result<BTreeV1IndexResult> {
    let rank = chunk_shape.len();
    let key_size = checked_usize(crate::btree_v1_chunk_key_size(rank)?, "btree key size")?;
    let node_size_u64 = crate::btree_v1_chunk_node_size(rank)?;
    let node_size = checked_usize(node_size_u64, "btree node size")?;
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_addr];
    let mut chunks = BTreeMap::new();
    let mut nodes = Vec::new();
    let mut nodes_seen = 0usize;

    while let Some(addr) = stack.pop() {
        if addr == UNDEFINED_ADDRESS {
            continue;
        }
        if !visited.insert(addr) {
            return Err(Error::InvalidDefinition(
                "cycle detected in v1 B-tree chunk index".into(),
            ));
        }
        nodes_seen += 1;
        if nodes_seen > MAX_BTREE_NODES {
            return Err(Error::InvalidDefinition(
                "v1 B-tree node count exceeded safety limit".into(),
            ));
        }
        let buf = read_exact_at(file, file_len, addr, node_size)?;
        if &buf[..4] != b"TREE" || buf[4] != 1 {
            return Err(Error::InvalidDefinition(format!(
                "invalid v1 B-tree chunk node at {addr:#x}"
            )));
        }
        nodes.push((addr, node_size_u64));
        let level = buf[5];
        let entries_used = usize::from(u16::from_le_bytes([buf[6], buf[7]]));
        if entries_used > BTREE_V1_MAX_CHILDREN {
            return Err(Error::InvalidDefinition(
                "v1 B-tree entries_used exceeds capacity".into(),
            ));
        }
        let mut pos = 24usize;
        for _ in 0..entries_used {
            let key_end = pos + key_size;
            if key_end + 8 > buf.len() {
                return Err(Error::InvalidDefinition("truncated v1 B-tree entry".into()));
            }
            let chunk_bytes = read_u32_le(&buf[pos..pos + 4])?;
            let filter_mask = read_u32_le(&buf[pos + 4..pos + 8])?;
            let mut scaled = Vec::with_capacity(rank);
            for (d, &chunk_dim) in chunk_shape.iter().enumerate().take(rank) {
                if chunk_dim == 0 {
                    return Err(Error::InvalidDefinition(
                        "chunk shape dimension must be non-zero".into(),
                    ));
                }
                let off_pos = pos + 8 + d * 8;
                let elem_off = read_u64_le(&buf[off_pos..off_pos + 8])?;
                if elem_off % chunk_dim != 0 {
                    return Err(Error::InvalidDefinition(format!(
                        "v1 B-tree chunk offset {elem_off} is not aligned to chunk dimension {chunk_dim}"
                    )));
                }
                scaled.push(elem_off / chunk_dim);
            }
            let child_addr = read_u64_le(&buf[key_end..key_end + 8])?;
            pos = key_end + 8;
            if level == 0 {
                chunks.insert(
                    scaled,
                    ChunkLocation {
                        address: child_addr,
                        size: u64::from(chunk_bytes),
                        filter_mask,
                    },
                );
            } else {
                stack.push(child_addr);
            }
        }
    }
    Ok((chunks, nodes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn mutation_invalidates_cached_reader_storage() {
        let plan = crate::Hdf5Builder::new()
            .attribute(AttributeBuilder::fixed_string("note", "v0_initial_value"))
            .dataset(
                crate::DatasetBuilder::typed_data("x", vec![4], &[1_i32, 2, 3, 4])
                    .unwrap()
                    .max_shape(vec![UNLIMITED])
                    .chunked(vec![2]),
            )
            .into_plan()
            .unwrap();
        let bytes = crate::Hdf5Writer::new(Cursor::new(Vec::new()), crate::WriteOptions::default())
            .finish(plan)
            .unwrap()
            .into_inner();
        let initial_len = bytes.len() as u64;
        let stale: DynStorage = Arc::new(BytesStorage::new(bytes.clone()));
        let mut app =
            Hdf5Appender::open_with_storage(Cursor::new(bytes), stale, AppenderOptions::default())
                .unwrap();
        assert_eq!(
            app.reader_state.storage.as_ref().map(|s| s.len()),
            Some(initial_len)
        );
        app.set_attribute(
            "/",
            &AttributeBuilder::fixed_string(
                "note",
                "v1_expanded_attribute_forcing_ochk_beyond_initial_eof",
            ),
        )
        .unwrap();
        assert!(
            app.reader_state.storage.is_none() && app.reader_state.reader.is_none(),
            "mutation must drop stale reader snapshot"
        );
        let new_eof = app.current_eof();
        assert!(new_eof > initial_len);
        let refreshed = app
            .reader_state
            .ensure_storage(&mut app.file, new_eof)
            .unwrap();
        assert!(refreshed.len() >= new_eof);
    }

    #[test]
    fn open_path_and_open_file_keep_writer_lease_without_self_conflict() {
        let plan = crate::Hdf5Builder::new()
            .attribute(AttributeBuilder::fixed_string("note", "initial"))
            .dataset(
                crate::DatasetBuilder::typed_data("x", vec![4], &[1_i32, 2, 3, 4])
                    .unwrap()
                    .max_shape(vec![UNLIMITED])
                    .chunked(vec![2]),
            )
            .into_plan()
            .unwrap();
        let bytes = crate::Hdf5Writer::new(Cursor::new(Vec::new()), crate::WriteOptions::default())
            .finish(plan)
            .unwrap()
            .into_inner();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), &bytes).unwrap();

        // open_path must succeed (no self-conflict) while blocking an external reader.
        let mut app = Hdf5Appender::open_path(tmp.path()).unwrap();
        assert!(
            Hdf5File::open(tmp.path()).is_err(),
            "external reader must still be blocked while Hdf5Appender holds writer lease"
        );
        app.set_attribute(
            "/",
            &AttributeBuilder::fixed_string("note", "updated_via_open_path_with_ochk_block"),
        )
        .unwrap();
        app.write_slab(
            "x",
            &[4],
            &[2],
            &[5_i32.to_le_bytes(), 6_i32.to_le_bytes()].concat(),
        )
        .unwrap();
        drop(app.finish().unwrap());

        // open_file must likewise avoid self-conflict on the adopted fd.
        let rw = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(tmp.path())
            .unwrap();
        let mut fapp = Hdf5Appender::open_file(rw).unwrap();
        fapp.write_slab(
            "x",
            &[6],
            &[2],
            &[7_i32.to_le_bytes(), 8_i32.to_le_bytes()].concat(),
        )
        .unwrap();
        drop(fapp.finish().unwrap());

        let reader = Hdf5File::open(tmp.path()).unwrap();
        assert_eq!(
            reader
                .dataset("/x")
                .unwrap()
                .read_array::<i32>()
                .unwrap()
                .as_slice()
                .unwrap(),
            &[1, 2, 3, 4, 5, 6, 7, 8]
        );

        // open_path_with_options must reject while an active reader holds a lease.
        assert!(
            matches!(
                Hdf5Appender::open_path_with_options(tmp.path(), AppenderOptions::default()),
                Err(crate::Error::Guard(
                    io_guard::GuardError::ConcurrentAccess { .. }
                ))
            ),
            "open_path_with_options must fail while an active reader holds an io-guard lease"
        );
        drop(reader);

        // Once the reader drops, open_path_with_options acquires the writer lease.
        let oapp =
            Hdf5Appender::open_path_with_options(tmp.path(), AppenderOptions::default()).unwrap();
        assert!(
            Hdf5File::open(tmp.path()).is_err(),
            "external reader must be blocked while open_path_with_options holds writer lease"
        );
        drop(oapp.finish().unwrap());
    }

    #[derive(Default)]
    struct IoCounters {
        bytes_read: std::sync::atomic::AtomicU64,
        bytes_written: std::sync::atomic::AtomicU64,
    }

    impl IoCounters {
        fn reset(&self) {
            self.bytes_read
                .store(0, std::sync::atomic::Ordering::Relaxed);
            self.bytes_written
                .store(0, std::sync::atomic::Ordering::Relaxed);
        }

        fn read_bytes(&self) -> u64 {
            self.bytes_read.load(std::sync::atomic::Ordering::Relaxed)
        }

        fn written_bytes(&self) -> u64 {
            self.bytes_written
                .load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    struct CountingStream<T> {
        inner: T,
        counters: Arc<IoCounters>,
    }

    impl<T: Read> Read for CountingStream<T> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.counters
                .bytes_read
                .fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(n)
        }
    }

    impl<T: Write> Write for CountingStream<T> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = self.inner.write(buf)?;
            self.counters
                .bytes_written
                .fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    impl<T: Seek> Seek for CountingStream<T> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    /// Walk every level of an on-disk HDF5 v1 chunk B-tree and assert strict
    /// structural invariants: `TREE` signature, node type 1, sorted keys,
    /// matching parent/child min & closing keys, and bidirectional
    /// `left_sibling` / `right_sibling` chains at every level.
    /// Returns `(total_leaf_entries, leaf_node_addresses_left_to_right)`.
    fn verify_btree_v1_structure(
        file_bytes: &[u8],
        root_addr: u64,
        chunk_shape: &[u64],
    ) -> (usize, Vec<u64>) {
        let rank = chunk_shape.len();
        let key_size = usize::try_from(crate::btree_v1_chunk_key_size(rank).unwrap()).unwrap();
        let node_size = usize::try_from(crate::btree_v1_chunk_node_size(rank).unwrap()).unwrap();

        struct RawNode {
            addr: u64,
            level: u8,
            left: u64,
            right: u64,
            keys: Vec<Vec<u64>>,
            children: Vec<u64>,
        }

        let parse_raw = |addr: u64| -> RawNode {
            let start = usize::try_from(addr).unwrap();
            let buf = &file_bytes[start..start + node_size];
            assert_eq!(&buf[..4], b"TREE", "invalid signature at {addr:#x}");
            assert_eq!(buf[4], 1, "invalid node type at {addr:#x}");
            let level = buf[5];
            let entries_used = usize::from(u16::from_le_bytes([buf[6], buf[7]]));
            assert!(
                entries_used >= 1 && entries_used <= BTREE_V1_MAX_CHILDREN,
                "invalid entries_used {entries_used} at {addr:#x}"
            );
            let left = u64::from_le_bytes(buf[8..16].try_into().unwrap());
            let right = u64::from_le_bytes(buf[16..24].try_into().unwrap());
            let mut keys = Vec::with_capacity(entries_used + 1);
            let mut children = Vec::with_capacity(entries_used);
            let mut pos = 24usize;
            for i in 0..=entries_used {
                let mut offs = Vec::with_capacity(rank);
                for d in 0..rank {
                    let off = u64::from_le_bytes(
                        buf[pos + 8 + d * 8..pos + 16 + d * 8].try_into().unwrap(),
                    );
                    offs.push(off);
                }
                keys.push(offs);
                pos += key_size;
                if i < entries_used {
                    let child = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
                    children.push(child);
                    pos += 8;
                }
            }
            for w in keys.windows(2) {
                assert!(
                    w[0] < w[1],
                    "keys not strictly increasing at {addr:#x}: {:?} vs {:?}",
                    w[0],
                    w[1]
                );
            }
            RawNode {
                addr,
                level,
                left,
                right,
                keys,
                children,
            }
        };

        let mut level_addrs = vec![root_addr];

        loop {
            let nodes: Vec<RawNode> = level_addrs.iter().map(|&a| parse_raw(a)).collect();
            let level = nodes[0].level;
            for (idx, node) in nodes.iter().enumerate() {
                assert_eq!(node.level, level, "mismatched level in sibling chain");
                let expected_left = if idx == 0 {
                    UNDEFINED_ADDRESS
                } else {
                    nodes[idx - 1].addr
                };
                let expected_right = if idx + 1 == nodes.len() {
                    UNDEFINED_ADDRESS
                } else {
                    nodes[idx + 1].addr
                };
                assert_eq!(
                    node.left, expected_left,
                    "left_sibling mismatch at level {level}, index {idx}"
                );
                assert_eq!(
                    node.right, expected_right,
                    "right_sibling mismatch at level {level}, index {idx}"
                );
                if idx + 1 < nodes.len() {
                    assert_eq!(
                        node.keys.last().unwrap(),
                        &nodes[idx + 1].keys[0],
                        "closing key must match right sibling first key at level {level}, index {idx}"
                    );
                }
            }

            if level == 0 {
                let total_leaves = nodes.iter().map(|n| n.children.len()).sum();
                let leaf_addrs = nodes.iter().map(|n| n.addr).collect();
                return (total_leaves, leaf_addrs);
            }

            let mut next_level = Vec::new();
            for node in &nodes {
                for (ci, &child_addr) in node.children.iter().enumerate() {
                    let child = parse_raw(child_addr);
                    assert_eq!(child.level, level - 1);
                    assert_eq!(
                        child.keys[0], node.keys[ci],
                        "parent key[{ci}] must match child[0] key"
                    );
                    assert_eq!(
                        child.keys.last().unwrap(),
                        &node.keys[ci + 1],
                        "parent key[{}] must match child closing key",
                        ci + 1
                    );
                    next_level.push(child_addr);
                }
            }
            level_addrs = next_level;
        }
    }

    #[test]
    fn v3_btree_incremental_appends_scale_logarithmically_and_preserve_untouched_leaves() {
        let initial_chunks = 1_000usize;
        let append_chunks = 200usize;
        let chunk_elems = 16usize;
        let chunk_shape = [1u64, chunk_elems as u64];
        let initial_data: Vec<i32> = (0..(initial_chunks * chunk_elems) as i32).collect();

        let plan = crate::Hdf5Builder::new()
            .dataset(
                crate::DatasetBuilder::typed_data(
                    "series",
                    vec![initial_chunks as u64, chunk_elems as u64],
                    &initial_data,
                )
                .unwrap()
                .max_shape(vec![UNLIMITED, chunk_elems as u64])
                .chunked(chunk_shape.to_vec()),
            )
            .into_plan()
            .unwrap();
        let initial_bytes =
            crate::Hdf5Writer::new(Cursor::new(Vec::new()), crate::WriteOptions::default())
                .finish(plan)
                .unwrap()
                .into_inner();

        let counters = Arc::new(IoCounters::default());
        let mut opts = AppenderOptions::default();
        opts.toggle_consistency_flags = false;
        let mut app = Hdf5Appender::open_with_options(
            CountingStream {
                inner: Cursor::new(initial_bytes.clone()),
                counters: counters.clone(),
            },
            opts,
        )
        .unwrap();

        let initial_root = match app.datasets["series"].layout.kind {
            LayoutKind::V3BTree { btree_address, .. } => btree_address,
            ref other => panic!("expected V3BTree, got {other:?}"),
        };
        let node_size = usize::try_from(crate::btree_v1_chunk_node_size(2).unwrap()).unwrap();
        let (initial_count, initial_leaves) =
            verify_btree_v1_structure(&initial_bytes, initial_root, &chunk_shape);
        assert_eq!(initial_count, initial_chunks);
        assert!(initial_leaves.len() >= 16);

        // Snapshot raw bytes of all leaves except the rightmost leaf (which will receive appends).
        let untouched_snapshots: Vec<(u64, Vec<u8>)> = initial_leaves[..initial_leaves.len() - 1]
            .iter()
            .map(|&addr| {
                let start = usize::try_from(addr).unwrap();
                (addr, initial_bytes[start..start + node_size].to_vec())
            })
            .collect();

        counters.reset();
        let mut expected_all = initial_data;
        for step in 0..append_chunks {
            let base_val = ((initial_chunks + step) * chunk_elems) as i32;
            let row: Vec<i32> = (0..chunk_elems as i32).map(|k| base_val + k).collect();
            expected_all.extend_from_slice(&row);
            let raw: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            app.write_slab(
                "/series",
                &[(initial_chunks + step) as u64, 0],
                &[1, chunk_elems as u64],
                &raw,
            )
            .unwrap();
        }

        let total_read = counters.read_bytes();
        let total_written = counters.written_bytes();
        let avg_read_per_slab = total_read / append_chunks as u64;
        let avg_written_per_slab = total_written / append_chunks as u64;
        let node_size_u64 = node_size as u64;

        // A 1,000..1,200 chunk tree has 2 levels (root + 16..20 leaves).
        // Full-tree reads/rewrites would transfer >= 17 * node_size (~49 KiB) per slab.
        // Incremental updates must read and write O(log K) (~2 nodes) per slab.
        assert!(
            avg_read_per_slab < 3 * node_size_u64,
            "expected O(log K) reads per slab (< {} bytes), got {} bytes",
            3 * node_size_u64,
            avg_read_per_slab
        );
        assert!(
            avg_written_per_slab < 3 * node_size_u64,
            "expected O(log K) writes per slab (< {} bytes), got {} bytes",
            3 * node_size_u64,
            avg_written_per_slab
        );

        let final_root = match app.datasets["series"].layout.kind {
            LayoutKind::V3BTree { btree_address, .. } => btree_address,
            ref other => panic!("expected V3BTree, got {other:?}"),
        };
        let stream = app.finish_verified().unwrap();
        let final_bytes = stream.inner.into_inner();

        // Untouched leaf nodes must remain byte-identical on disk.
        for (addr, before_slice) in &untouched_snapshots {
            let start = usize::try_from(*addr).unwrap();
            assert_eq!(
                &final_bytes[start..start + node_size],
                before_slice.as_slice(),
                "untouched leaf at {addr:#x} was modified on disk"
            );
        }

        let (final_count, _) = verify_btree_v1_structure(&final_bytes, final_root, &chunk_shape);
        assert_eq!(final_count, initial_chunks + append_chunks);

        let reader = Hdf5File::from_bytes(&final_bytes).unwrap();
        let actual = reader
            .dataset("/series")
            .unwrap()
            .read_array::<i32>()
            .unwrap();
        assert_eq!(
            actual.shape(),
            &[initial_chunks + append_chunks, chunk_elems]
        );
        assert_eq!(actual.as_slice().unwrap(), expected_all.as_slice());
    }

    #[test]
    fn v3_btree_swmr_path_cow_appends_scale_logarithmically_and_keep_sibling_links_valid() {
        let initial_chunks = 1_000usize;
        let append_chunks = 200usize;
        let chunk_elems = 8usize;
        let chunk_shape = [1u64, chunk_elems as u64];
        let initial_data: Vec<i32> = (0..(initial_chunks * chunk_elems) as i32).collect();

        let plan = crate::Hdf5Builder::new()
            .dataset(
                crate::DatasetBuilder::typed_data(
                    "series",
                    vec![initial_chunks as u64, chunk_elems as u64],
                    &initial_data,
                )
                .unwrap()
                .max_shape(vec![UNLIMITED, chunk_elems as u64])
                .chunked(chunk_shape.to_vec()),
            )
            .into_plan()
            .unwrap();
        let initial_bytes =
            crate::Hdf5Writer::new(Cursor::new(Vec::new()), crate::WriteOptions::default())
                .finish(plan)
                .unwrap()
                .into_inner();
        let initial_len = initial_bytes.len();

        let counters = Arc::new(IoCounters::default());
        let mut opts = AppenderOptions::default();
        opts.toggle_consistency_flags = false;
        let mut app = Hdf5Appender::open_with_options(
            CountingStream {
                inner: Cursor::new(initial_bytes),
                counters: counters.clone(),
            },
            opts,
        )
        .unwrap();
        app.promote_superblock_v2_to_v3().unwrap();
        app.enter_swmr_write().unwrap();

        let node_size_u64 = crate::btree_v1_chunk_node_size(2).unwrap();
        counters.reset();
        let mut expected_all = initial_data;
        for step in 0..append_chunks {
            let base_val = ((initial_chunks + step) * chunk_elems) as i32;
            let row: Vec<i32> = (0..chunk_elems as i32).map(|k| base_val + k).collect();
            expected_all.extend_from_slice(&row);
            let raw: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            app.write_slab(
                "/series",
                &[(initial_chunks + step) as u64, 0],
                &[1, chunk_elems as u64],
                &raw,
            )
            .unwrap();
        }

        let avg_read_per_slab = counters.read_bytes() / append_chunks as u64;
        let avg_written_per_slab = counters.written_bytes() / append_chunks as u64;
        assert!(
            avg_read_per_slab < 3 * node_size_u64,
            "SWMR expected O(log K) reads per slab (< {} bytes), got {} bytes",
            3 * node_size_u64,
            avg_read_per_slab
        );
        assert!(
            avg_written_per_slab < 3 * node_size_u64,
            "SWMR expected O(log K) writes per slab (< {} bytes), got {} bytes",
            3 * node_size_u64,
            avg_written_per_slab
        );

        app.exit_swmr_write().unwrap();
        let final_root = match app.datasets["series"].layout.kind {
            LayoutKind::V3BTree { btree_address, .. } => btree_address,
            ref other => panic!("expected V3BTree, got {other:?}"),
        };
        let stream = app.finish_verified().unwrap();
        let final_bytes = stream.inner.into_inner();

        // SWMR path CoW allocates ~2 nodes per append instead of ~18 nodes (full tree).
        let growth = (final_bytes.len() - initial_len) as u64;
        let full_tree_growth_lower_bound = 10 * node_size_u64 * append_chunks as u64;
        assert!(
            growth < full_tree_growth_lower_bound / 2,
            "SWMR file growth ({growth} bytes) indicates full-tree copies instead of path CoW"
        );

        let (final_count, _) = verify_btree_v1_structure(&final_bytes, final_root, &chunk_shape);
        assert_eq!(final_count, initial_chunks + append_chunks);

        let reader = Hdf5File::from_bytes(&final_bytes).unwrap();
        let actual = reader
            .dataset("/series")
            .unwrap()
            .read_array::<i32>()
            .unwrap();
        assert_eq!(
            actual.shape(),
            &[initial_chunks + append_chunks, chunk_elems]
        );
        assert_eq!(actual.as_slice().unwrap(), expected_all.as_slice());
    }

    #[test]
    fn v3_btree_incremental_overwrites_min_insert_root_split_and_shrink_resize() {
        // Start with sparse chunks [2..=70] so we can test:
        // 1) root split from level 0 -> level 1,
        // 2) inserting a new global minimum coordinate (chunk 0 < current root.keys[0]),
        // 3) full and partial overwrites of existing compressed chunks,
        // 4) shrinking/resizing a tree with non-contiguous split nodes.
        let chunk_shape = [4u64];
        let plan = crate::Hdf5Builder::new()
            .dataset(
                crate::DatasetBuilder::typed_data::<i32>("v", vec![0], &[])
                    .unwrap()
                    .max_shape(vec![UNLIMITED])
                    .chunked(chunk_shape.to_vec())
                    .filter(FilterDescription {
                        id: hdf5_core::FILTER_DEFLATE,
                        name: None,
                        client_data: vec![1],
                    }),
            )
            .into_plan()
            .unwrap();
        let bytes = crate::Hdf5Writer::new(Cursor::new(Vec::new()), crate::WriteOptions::default())
            .finish(plan)
            .unwrap()
            .into_inner();

        let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
        let mut expected = vec![0_i32; 72 * 4];

        // Write chunks 2..=71 one by one (triggers level 0 -> level 1 root split).
        for c in 2..72usize {
            let vals: Vec<i32> = (0..4).map(|k| (c * 100 + k) as i32).collect();
            expected[c * 4..(c + 1) * 4].copy_from_slice(&vals);
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            app.write_slab("/v", &[(c * 4) as u64], &[4], &raw).unwrap();
        }

        // Insert new global minimum chunk at coordinate 0 (smaller than root.keys[0] == 2).
        let min_vals = [777_i32, 778, 779, 780];
        expected[0..4].copy_from_slice(&min_vals);
        let min_raw: Vec<u8> = min_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        app.write_slab("/v", &[0], &[4], &min_raw).unwrap();

        // Partial overwrite inside an existing middle chunk (chunk 35, elements 1..3).
        let patch_vals = [-10_i32, -20];
        expected[35 * 4 + 1..35 * 4 + 3].copy_from_slice(&patch_vals);
        let patch_raw: Vec<u8> = patch_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        app.write_slab("/v", &[(35 * 4 + 1) as u64], &[2], &patch_raw)
            .unwrap();

        // Full overwrite of an existing chunk (chunk 10).
        let full_vals = [9001_i32, 9002, 9003, 9004];
        expected[10 * 4..11 * 4].copy_from_slice(&full_vals);
        let full_raw: Vec<u8> = full_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        app.write_slab("/v", &[(10 * 4) as u64], &[4], &full_raw)
            .unwrap();

        // Shrink across a chunk boundary (from 288 elements down to 142 = 35 chunks + 2 elems).
        app.resize_dataset_shape("/v", &[142]).unwrap();
        expected.truncate(142);

        // Append one more chunk after shrinking to verify post-resize incremental mutation.
        let tail_vals = [42_i32, 43, 44, 45];
        expected.extend_from_slice(&tail_vals);
        let tail_raw: Vec<u8> = tail_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        app.write_slab("/v", &[142], &[4], &tail_raw).unwrap();

        let final_root = match app.datasets["v"].layout.kind {
            LayoutKind::V3BTree { btree_address, .. } => btree_address,
            ref other => panic!("expected V3BTree, got {other:?}"),
        };
        let cursor = app.finish_verified().unwrap();
        let final_bytes = cursor.into_inner();
        verify_btree_v1_structure(&final_bytes, final_root, &chunk_shape);

        let reader = Hdf5File::from_bytes(&final_bytes).unwrap();
        let actual = reader.dataset("/v").unwrap().read_array::<i32>().unwrap();
        assert_eq!(actual.as_slice().unwrap(), expected.as_slice());
    }

    #[test]
    fn v3_btree_rejects_unsorted_on_disk_chunk_keys() {
        let chunk_shape = [4u64];
        let initial: Vec<i32> = (0..12).collect();
        let plan = crate::Hdf5Builder::new()
            .dataset(
                crate::DatasetBuilder::typed_data("v", vec![12], &initial)
                    .unwrap()
                    .max_shape(vec![UNLIMITED])
                    .chunked(chunk_shape.to_vec()),
            )
            .into_plan()
            .unwrap();
        let mut bytes =
            crate::Hdf5Writer::new(Cursor::new(Vec::new()), crate::WriteOptions::default())
                .finish(plan)
                .unwrap()
                .into_inner();

        let btree_addr = {
            let app = Hdf5Appender::open(Cursor::new(bytes.clone())).unwrap();
            match app.datasets["v"].layout.kind {
                LayoutKind::V3BTree { btree_address, .. } => btree_address,
                ref other => panic!("expected V3BTree, got {other:?}"),
            }
        };

        // Swap the first two chunk keys inside the level-0 v1 B-tree node so
        // on-disk keys are unsorted (key[0] > key[1]).
        let node_start = usize::try_from(btree_addr).unwrap();
        let key_size = usize::try_from(crate::btree_v1_chunk_key_size(1).unwrap()).unwrap();
        let entry_stride = key_size + 8;
        let k0_start = node_start + 24;
        let k1_start = k0_start + entry_stride;
        let k0_bytes = bytes[k0_start..k0_start + key_size].to_vec();
        let k1_bytes = bytes[k1_start..k1_start + key_size].to_vec();
        bytes[k0_start..k0_start + key_size].copy_from_slice(&k1_bytes);
        bytes[k1_start..k1_start + key_size].copy_from_slice(&k0_bytes);

        let file_len = u64::try_from(bytes.len()).unwrap();
        let mut mutator = BTreeV1Mutator::new(btree_addr, &chunk_shape).unwrap();
        let mut cursor = Cursor::new(bytes.clone());
        let lookup_err = mutator.lookup(&mut cursor, file_len, &[0]).unwrap_err();
        assert!(
            matches!(lookup_err, Error::InvalidDefinition(ref msg) if msg.contains("unsorted v1 B-tree chunk keys")),
            "expected InvalidDefinition for unsorted keys in lookup, got {lookup_err:?}"
        );

        let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
        let raw_patch: Vec<u8> = [99i32, 100, 101, 102]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let write_err = app.write_slab("/v", &[0], &[4], &raw_patch).unwrap_err();
        assert!(
            matches!(write_err, Error::InvalidDefinition(ref msg) if msg.contains("unsorted v1 B-tree chunk keys")),
            "expected InvalidDefinition for unsorted keys in write_slab, got {write_err:?}"
        );
    }
}
