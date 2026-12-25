//! Archival HDF5 conformance profile and pre-close structural verification.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex};

use hdf5_core::{FilterDescription, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE};
use hdf5_reader::messages::layout::DataLayout;
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::object_header::ObjectHeader;
use hdf5_reader::storage::{BytesStorage, DynStorage, FileStorage, Storage, StorageBuffer};
use hdf5_reader::{Hdf5File, ManifestLayout};

use crate::file_space::FileSpaceStrategy;
use crate::filters::reverse_write_filters;
use crate::layout_v4::ChunkIndexFormat;
use crate::streaming::StreamingDatasetDef;
use crate::{
    datatype_element_size, expected_data_len, Error, Hdf5WritePlan, PlannedLayout, Result,
    WriteOptions,
};

/// Typed archival conformance and verification policy for HDF5 emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchivalProfile {
    /// Enforce Superblock v2 and forbid implicit v2->v3 superblock promotion.
    pub lock_superblock_v2: bool,
    /// Restrict chunk indexing to HDF5 v1 B-trees (`ChunkIndexFormat::V3BTree`).
    pub require_v1_chunk_btree: bool,
    /// Forbid paged file-space allocation (`FileSpaceStrategy::Page`).
    pub forbid_paged_allocation: bool,
    /// Forbid Virtual Datasets (`PlannedLayout::Virtual`).
    pub forbid_vds: bool,
    /// Forbid SWMR and Onion incremental extensions.
    pub forbid_swmr_and_onion: bool,
    /// Restrict chunk filter pipelines to standard archival filters
    /// (`FILTER_DEFLATE`, `FILTER_SHUFFLE`, `FILTER_FLETCHER32`).
    pub restrict_to_standard_filters: bool,
    /// Require explicit link and attribute creation-order tracking.
    pub require_creation_order: bool,
    /// Enforce deterministic block and chunk ordering across single- and multi-threaded runs.
    pub deterministic_layout: bool,
    /// Verify superblock, object-header, and Fletcher-32 chunk checksums before closing.
    pub verify_on_close: bool,
}

impl Default for ArchivalProfile {
    fn default() -> Self {
        Self::strict()
    }
}

impl ArchivalProfile {
    /// Strict archival profile locking Superblock v2, v1 B-tree chunk indexing,
    /// standard filters only, creation-order tracking, deterministic layout, and
    /// verify-on-close checksum validation.
    pub const fn strict() -> Self {
        Self {
            lock_superblock_v2: true,
            require_v1_chunk_btree: true,
            forbid_paged_allocation: true,
            forbid_vds: true,
            forbid_swmr_and_onion: true,
            restrict_to_standard_filters: true,
            require_creation_order: true,
            deterministic_layout: true,
            verify_on_close: true,
        }
    }

    pub const fn with_verify_on_close(mut self, enabled: bool) -> Self {
        self.verify_on_close = enabled;
        self
    }

    pub const fn with_creation_order_required(mut self, required: bool) -> Self {
        self.require_creation_order = required;
        self
    }

    /// Return `true` when `filter_id` is in the conservative archival filter set
    /// (`deflate`, `shuffle`, `fletcher32`).
    pub const fn is_standard_archival_filter(filter_id: u16) -> bool {
        matches!(
            filter_id,
            FILTER_DEFLATE | FILTER_SHUFFLE | FILTER_FLETCHER32
        )
    }

    /// Validate writer options against this archival profile.
    pub fn validate_write_options(&self, options: &WriteOptions) -> Result<()> {
        if (self.lock_superblock_v2 || self.forbid_paged_allocation)
            && !matches!(options.file_space, FileSpaceStrategy::Default)
        {
            return Err(Error::UnsupportedFeature(
                "archival profile forbids paged file-space allocation and superblock v3 extensions"
                    .into(),
            ));
        }
        if self.require_v1_chunk_btree && options.chunk_index_format != ChunkIndexFormat::V3BTree {
            return Err(Error::UnsupportedFeature(format!(
                "archival profile requires v1 B-tree chunk indexing (V3BTree), got {:?}",
                options.chunk_index_format
            )));
        }
        if self.require_creation_order && !options.track_creation_order {
            return Err(Error::InvalidDefinition(
                "archival profile requires explicit creation-order tracking".into(),
            ));
        }
        Ok(())
    }

    /// Validate dataset-level layout, chunk index format, and filter pipeline constraints.
    pub fn validate_dataset_constraints(
        &self,
        dataset_name: &str,
        layout: &PlannedLayout,
        filters: &[FilterDescription],
        chunk_index_format: Option<ChunkIndexFormat>,
    ) -> Result<()> {
        if self.forbid_vds && matches!(layout, PlannedLayout::Virtual(_)) {
            return Err(Error::UnsupportedFeature(format!(
                "archival profile forbids virtual dataset '{dataset_name}'"
            )));
        }
        if self.require_v1_chunk_btree
            && chunk_index_format.is_some_and(|fmt| fmt != ChunkIndexFormat::V3BTree)
        {
            return Err(Error::UnsupportedFeature(format!(
                "archival profile forbids non-v1-B-tree chunk index {:?} on dataset '{dataset_name}'",
                chunk_index_format.unwrap_or(ChunkIndexFormat::V3BTree)
            )));
        }
        if self.restrict_to_standard_filters {
            for filter in filters {
                if !Self::is_standard_archival_filter(filter.id) {
                    return Err(Error::UnsupportedFeature(format!(
                        "archival profile forbids filter {} on dataset '{dataset_name}' (only deflate, shuffle, and fletcher32 are permitted)",
                        crate::format_filter_id(filter.id)
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validate an entire [`Hdf5WritePlan`] and [`WriteOptions`] against this profile.
    pub fn validate_plan(&self, plan: &Hdf5WritePlan, options: &WriteOptions) -> Result<()> {
        self.validate_write_options(options)?;
        for ds in plan.datasets() {
            self.validate_dataset_constraints(
                ds.name(),
                ds.layout(),
                ds.filters(),
                ds.chunk_index_format_override(),
            )?;
        }
        Ok(())
    }

    /// Validate streaming dataset definitions and [`WriteOptions`] against this profile.
    pub fn validate_streaming(
        &self,
        datasets: &[StreamingDatasetDef],
        options: &WriteOptions,
    ) -> Result<()> {
        self.validate_write_options(options)?;
        for ds in datasets {
            self.validate_dataset_constraints(ds.name(), &ds.layout, &ds.filters, None)?;
        }
        Ok(())
    }
}

/// Summary of structural and checksum checks performed by [`verify_hdf5_storage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerificationReport {
    pub superblock_version: u8,
    pub object_headers_verified: usize,
    pub fletcher32_chunks_verified: usize,
}

struct OwnedReadSeekStorage<W> {
    inner: Mutex<Option<W>>,
    len: u64,
}

impl<W: Read + Seek + Send> OwnedReadSeekStorage<W> {
    fn new(mut sink: W) -> Result<Self> {
        let len = sink.seek(SeekFrom::End(0))?;
        Ok(Self {
            inner: Mutex::new(Some(sink)),
            len,
        })
    }

    fn take(&self) -> Result<W> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| Error::InvalidDefinition("verification sink lock poisoned".into()))?;
        guard
            .take()
            .ok_or_else(|| Error::InvalidDefinition("verification sink already taken".into()))
    }
}

impl<W: Read + Seek + Send> Storage for OwnedReadSeekStorage<W> {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        let len_u64 = u64::try_from(len).map_err(|_| {
            hdf5_reader::error::Error::InvalidData("read range length overflow".into())
        })?;
        let end = offset.checked_add(len_u64).ok_or_else(|| {
            hdf5_reader::error::Error::InvalidData("read range offset overflow".into())
        })?;
        if end > self.len {
            return Err(hdf5_reader::error::Error::UnexpectedEof {
                offset,
                needed: len_u64,
                available: self.len.saturating_sub(offset),
            });
        }
        let mut guard = self.inner.lock().map_err(|_| {
            hdf5_reader::error::Error::InvalidData("verification sink lock poisoned".into())
        })?;
        let sink = guard.as_mut().ok_or_else(|| {
            hdf5_reader::error::Error::InvalidData("verification sink unavailable".into())
        })?;
        sink.seek(SeekFrom::Start(offset))
            .map_err(hdf5_reader::error::Error::Io)?;
        let mut buf = vec![0u8; len];
        sink.read_exact(&mut buf)
            .map_err(hdf5_reader::error::Error::Io)?;
        Ok(StorageBuffer::from_vec(buf))
    }
}

pub fn verify_owned_read_seek<W: Read + Seek + Send + 'static>(
    sink: W,
    profile: Option<&ArchivalProfile>,
) -> Result<(W, VerificationReport)> {
    let storage = Arc::new(OwnedReadSeekStorage::new(sink)?);
    let dyn_storage: DynStorage = storage.clone();
    let report = verify_hdf5_storage(dyn_storage, profile)?;
    let recovered = storage.take()?;
    Ok((recovered, report))
}

/// Verify an in-memory HDF5 byte slice for superblock, object-header, and
/// Fletcher-32 chunk checksums (and optional [`ArchivalProfile`] conformance).
pub fn verify_hdf5_bytes(
    bytes: &[u8],
    profile: Option<&ArchivalProfile>,
) -> Result<VerificationReport> {
    let storage: DynStorage = Arc::new(BytesStorage::new(bytes.to_vec()));
    verify_hdf5_storage(storage, profile)
}

/// Verify an HDF5 file on disk for superblock, object-header, and Fletcher-32
/// chunk checksums (and optional [`ArchivalProfile`] conformance).
pub fn verify_hdf5_path(
    path: impl AsRef<Path>,
    profile: Option<&ArchivalProfile>,
) -> Result<VerificationReport> {
    let storage: DynStorage = Arc::new(
        FileStorage::open(path.as_ref())
            .map_err(|e| Error::InvalidDefinition(format!("verification open failed: {e}")))?,
    );
    verify_hdf5_storage(storage, profile)
}

/// Verify an already-open [`File`] for superblock, object-header, and
/// Fletcher-32 chunk checksums without buffering the entire file in memory.
pub fn verify_hdf5_file(
    file: &File,
    profile: Option<&ArchivalProfile>,
) -> Result<VerificationReport> {
    let cloned = file.try_clone()?;
    let storage: DynStorage =
        Arc::new(FileStorage::from_file(cloned).map_err(|e| {
            Error::InvalidDefinition(format!("verification file adopt failed: {e}"))
        })?);
    verify_hdf5_storage(storage, profile)
}

/// Verify HDF5 superblock checksum, every reachable group and dataset object
/// header checksum, chunk index format, and every Fletcher-32 chunk checksum.
pub fn verify_hdf5_storage(
    storage: DynStorage,
    profile: Option<&ArchivalProfile>,
) -> Result<VerificationReport> {
    let file = Hdf5File::from_storage(storage.clone())
        .map_err(|e| Error::InvalidDefinition(format!("HDF5 verification failed: {e}")))?;
    let sb = file.superblock();

    if let Some(p) = profile {
        if p.lock_superblock_v2 {
            if sb.version != 2 {
                return Err(Error::UnsupportedFeature(format!(
                    "archival verification requires Superblock v2, found v{}",
                    sb.version
                )));
            }
            if sb.extension_address.is_some() {
                return Err(Error::UnsupportedFeature(
                    "archival verification forbids superblock extension messages".into(),
                ));
            }
            if sb.consistency_flags != 0 {
                return Err(Error::UnsupportedFeature(format!(
                    "archival verification requires zero superblock consistency flags, found {:#x}",
                    sb.consistency_flags
                )));
            }
        }
        if p.forbid_paged_allocation && file.file_space_info().is_some() {
            return Err(Error::UnsupportedFeature(
                "archival verification forbids file-space info extensions".into(),
            ));
        }
    }

    let root = file
        .root_group()
        .map_err(|e| Error::InvalidDefinition(format!("root group verification failed: {e}")))?;
    let mut object_headers_verified = 1usize; // root OHDR verified by Hdf5File::from_storage
    let mut fletcher32_chunks_verified = 0usize;

    let mut queue = VecDeque::new();
    queue.push_back(root);

    while let Some(group) = queue.pop_front() {
        let subgroups = group.groups().map_err(|e| {
            Error::InvalidDefinition(format!("group header verification failed: {e}"))
        })?;
        object_headers_verified += subgroups.len();
        for sub in subgroups {
            queue.push_back(sub);
        }

        let datasets = group.datasets().map_err(|e| {
            Error::InvalidDefinition(format!("dataset header verification failed: {e}"))
        })?;
        object_headers_verified += datasets.len();

        for ds in datasets {
            let ohdr = ObjectHeader::parse_at_storage(
                ds.storage(),
                ds.address(),
                sb.offset_size,
                sb.length_size,
            )
            .map_err(|e| {
                Error::InvalidDefinition(format!(
                    "dataset '{}' object header checksum verification failed: {e}",
                    ds.name()
                ))
            })?;

            if let Some(p) = profile {
                if p.forbid_vds && ds.layout_kind() == ManifestLayout::Virtual {
                    return Err(Error::UnsupportedFeature(format!(
                        "archival verification forbids virtual dataset '{}'",
                        ds.name()
                    )));
                }
                if p.require_v1_chunk_btree {
                    for msg in &ohdr.messages {
                        if let HdfMessage::DataLayout(dl_msg) = msg {
                            if let DataLayout::Chunked {
                                chunk_indexing: Some(idx),
                                ..
                            } = &dl_msg.layout
                            {
                                return Err(Error::UnsupportedFeature(format!(
                                    "archival verification forbids non-v1-B-tree chunk index {idx:?} on dataset '{}'",
                                    ds.name()
                                )));
                            }
                        }
                    }
                }
                if p.restrict_to_standard_filters {
                    for flt in ds.filters() {
                        if !ArchivalProfile::is_standard_archival_filter(flt.id) {
                            return Err(Error::UnsupportedFeature(format!(
                                "archival verification forbids non-standard filter {} on dataset '{}'",
                                crate::format_filter_id(flt.id),
                                ds.name()
                            )));
                        }
                    }
                }
            }

            let filters = ds.filters();
            if let Some(f32_idx) = filters.iter().position(|f| f.id == FILTER_FLETCHER32) {
                let manifest = ds.chunk_manifest().map_err(|e| {
                    Error::InvalidDefinition(format!(
                        "dataset '{}' chunk manifest verification failed: {e}",
                        ds.name()
                    ))
                })?;
                let writer_filters: Vec<FilterDescription> = filters
                    .iter()
                    .map(|f| FilterDescription {
                        id: f.id,
                        name: f.name.clone(),
                        client_data: f.client_data.clone(),
                    })
                    .collect();
                let fletcher_is_last = f32_idx + 1 == filters.len();
                let elem_size = if fletcher_is_last {
                    1
                } else {
                    datatype_element_size(ds.dtype())?
                };
                let chunk_uncompressed_bytes = if fletcher_is_last {
                    0
                } else {
                    expected_data_len(&manifest.chunk_shape, elem_size)?
                };

                for chunk in &manifest.chunks {
                    if f32_idx < 32 && ((chunk.filter_mask >> f32_idx) & 1) != 0 {
                        continue;
                    }
                    let raw_len = usize::try_from(chunk.length).map_err(|_| {
                        Error::InvalidDefinition("chunk byte length exceeds usize".into())
                    })?;
                    let raw = ds
                        .storage()
                        .read_range(chunk.offset, raw_len)
                        .map_err(|e| {
                            Error::InvalidDefinition(format!(
                                "dataset '{}' chunk read failed during verification: {e}",
                                ds.name()
                            ))
                        })?;
                    if fletcher_is_last {
                        let _ = hdf5_reader::filters::fletcher32::verify_and_strip_slice(
                            raw.as_ref(),
                        )
                        .map_err(|e| {
                            Error::InvalidDefinition(format!(
                                "dataset '{}' chunk {:?} Fletcher-32 checksum verification failed: {e}",
                                ds.name(),
                                chunk.chunk_coords
                            ))
                        })?;
                    } else {
                        let _ = reverse_write_filters(
                            raw.as_ref(),
                            &writer_filters,
                            chunk.filter_mask,
                            elem_size,
                            chunk_uncompressed_bytes,
                        )?;
                    }
                    fletcher32_chunks_verified += 1;
                }
            }
        }
    }

    Ok(VerificationReport {
        superblock_version: sb.version,
        object_headers_verified,
        fletcher32_chunks_verified,
    })
}
