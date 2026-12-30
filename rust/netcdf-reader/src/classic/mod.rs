//! Classic (CDF-1/2/5) NetCDF file format support.
//!
//! This module handles the original NetCDF binary format (CDF-1 classic, CDF-2
//! 64-bit offset, and CDF-5 64-bit data). All multi-byte values are big-endian.

pub mod data;
pub mod header;
pub(crate) mod storage;
pub mod types;
pub mod variable;

use std::fs::File;
use std::path::Path;
#[cfg(not(target_os = "windows"))]
use std::sync::Arc;

use io_guard::{FileLockingMode, FileOpenPolicy, FilesystemKind, MmapGuards, StorageMedium};
use memmap2::Mmap;

use crate::error::{Error, Result};
use crate::types::NcGroup;
use crate::NcFormat;

use storage::ClassicStorage;

/// An opened classic-format NetCDF file (CDF-1, CDF-2, or CDF-5).
pub struct ClassicFile {
    pub(crate) format: NcFormat,
    pub(crate) root_group: NcGroup,
    pub(crate) storage: ClassicStorage,
    pub(crate) numrecs: u64,
    pub(crate) record_stride: u64,
    pub(crate) max_read_bytes: usize,
    pub(crate) attr_raw_bytes: std::collections::HashMap<(String, String), Vec<u8>>,
}

impl ClassicFile {
    /// Open a classic NetCDF file from disk.
    ///
    /// On Windows this uses positional reads with `FILE_SHARE_*` flags so
    /// concurrent atomic overwrites never hit sharing/access violations from an
    /// active memory mapping.
    pub fn open(path: &Path, format: NcFormat) -> Result<Self> {
        let file = io_guard::open_readonly_shared(path)?;
        #[cfg(target_os = "windows")]
        {
            Self::from_file_with_policy(file, Some(path), format, FileOpenPolicy::default())
        }
        #[cfg(not(target_os = "windows"))]
        {
            let file = Arc::new(file);
            let guards = io_guard::guard_mmap_file(
                Arc::clone(&file),
                Some(path),
                FileOpenPolicy::default(),
            )?;
            // SAFETY: read-only mapping; caller must not modify the file concurrently.
            let mmap = unsafe { Mmap::map(file.as_ref())? };
            Self::from_mmap_with_guards(mmap, guards, format)
        }
    }

    /// Open a classic NetCDF file from an existing memory map with access/lock guards.
    pub fn from_mmap_with_guards(mmap: Mmap, guards: MmapGuards, format: NcFormat) -> Result<Self> {
        let is_streaming = header::has_streaming_numrecs(&mmap, format);
        let header = header::parse_header(&mmap, format)?;
        Self::from_parsed(
            header,
            is_streaming,
            ClassicStorage::from_mmap_with_guards(mmap, guards),
            format,
        )
    }

    /// Open a classic NetCDF file from in-memory bytes.
    pub fn from_bytes(bytes: &[u8], format: NcFormat) -> Result<Self> {
        let is_streaming = header::has_streaming_numrecs(bytes, format);
        let header = header::parse_header(bytes, format)?;
        let storage = ClassicStorage::from_bytes(bytes.to_vec());
        Self::from_parsed(header, is_streaming, storage, format)
    }

    /// Open a classic NetCDF file from an owned byte vector without copying it.
    pub fn from_vec(bytes: Vec<u8>, format: NcFormat) -> Result<Self> {
        let is_streaming = header::has_streaming_numrecs(&bytes, format);
        let header = header::parse_header(&bytes, format)?;
        Self::from_parsed(
            header,
            is_streaming,
            ClassicStorage::from_bytes(bytes),
            format,
        )
    }

    /// Open a classic NetCDF file from an existing memory map (avoids double mmap).
    pub fn from_mmap(mmap: Mmap, format: NcFormat) -> Result<Self> {
        let is_streaming = header::has_streaming_numrecs(&mmap, format);
        let header = header::parse_header(&mmap, format)?;
        Self::from_parsed(
            header,
            is_streaming,
            ClassicStorage::from_mmap(mmap),
            format,
        )
    }

    /// Open a classic NetCDF file from an already-opened file handle using positional reads.
    pub fn from_file(file: File, _len: u64, format: NcFormat) -> Result<Self> {
        Self::from_file_with_policy(file, None, format, FileOpenPolicy::default())
    }

    /// Open a classic NetCDF file from an already-opened file handle with explicit I/O policies.
    pub fn from_file_with_policy(
        file: File,
        path: Option<&Path>,
        format: NcFormat,
        policy: FileOpenPolicy,
    ) -> Result<Self> {
        let storage = ClassicStorage::from_file_with_policy(file, path, policy)?;
        let (header, is_streaming) = parse_header_from_storage(&storage, format)?;
        Self::from_parsed(header, is_streaming, storage, format)
    }

    /// Open a classic NetCDF file from a random-access storage backend.
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub fn from_storage(
        storage: hdf5_reader::storage::DynStorage,
        format: NcFormat,
    ) -> Result<Self> {
        let storage = ClassicStorage::from_range(storage);
        let (header, is_streaming) = parse_header_from_storage(&storage, format)?;
        Self::from_parsed(header, is_streaming, storage, format)
    }

    fn from_parsed(
        header: header::ClassicHeader,
        is_streaming: bool,
        storage: ClassicStorage,
        format: NcFormat,
    ) -> Result<Self> {
        let attr_raw_bytes = header.attr_raw_bytes.clone();
        let (root_group, numrecs, record_stride) =
            finalize_header(header, storage.len(), is_streaming)?;
        Ok(ClassicFile {
            format,
            root_group,
            storage,
            numrecs,
            record_stride,
            max_read_bytes: usize::MAX,
            attr_raw_bytes,
        })
    }

    /// Configure the per-read allocation cap enforced before classic buffers are allocated.
    pub(crate) fn with_max_read_bytes(mut self, max_read_bytes: usize) -> Self {
        self.max_read_bytes = max_read_bytes;
        self
    }

    /// The file format (Classic, Offset64, or Cdf5).
    pub fn format(&self) -> NcFormat {
        self.format
    }

    /// The root group containing all dimensions, variables, and global attributes.
    pub fn root_group(&self) -> &NcGroup {
        &self.root_group
    }

    /// Number of records in the unlimited dimension.
    pub fn numrecs(&self) -> u64 {
        self.numrecs
    }

    /// Classified filesystem backing this classic file, if opened from disk.
    pub fn filesystem_kind(&self) -> FilesystemKind {
        self.storage.filesystem_kind()
    }

    /// Classified physical or archival storage medium backing this classic file.
    pub fn storage_medium(&self) -> StorageMedium {
        self.storage.storage_medium()
    }

    /// Cached OS hint indicating whether the backing block device is rotational.
    pub fn is_rotational_device(&self) -> Option<bool> {
        self.storage.is_rotational_device()
    }

    /// Resolved storage backend label (`"file"`, `"mmap"`, `"block_cache"`, `"bytes"`, ...).
    pub fn storage_kind(&self) -> &'static str {
        self.storage.storage_kind()
    }

    /// Active advisory file-locking mode for this classic file handle.
    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.storage.file_locking_mode()
    }

    pub(crate) fn attr_meta_for(
        &self,
        owner: &str,
        attr_name: &str,
    ) -> Option<crate::types::NcAttrMeta> {
        let attr = if owner.is_empty() {
            self.root_group
                .attributes
                .iter()
                .find(|a| a.name == attr_name)?
        } else {
            let var = self.root_group.variables.iter().find(|v| v.name == owner)?;
            var.attributes.iter().find(|a| a.name == attr_name)?
        };
        if !matches!(attr.value, crate::types::NcAttrValue::Chars(_)) {
            return None;
        }
        let raw_bytes = self
            .attr_raw_bytes
            .get(&(owner.to_string(), attr_name.to_string()))
            .cloned();
        Some(crate::types::NcAttrMeta {
            raw_type: Some(crate::types::NcType::Char),
            is_scalar: Some(true),
            charset: None,
            padding: None,
            raw_bytes,
        })
    }

    pub(crate) fn global_attribute_meta(
        &self,
        attr_name: &str,
    ) -> Option<crate::types::NcAttrMeta> {
        self.attr_meta_for("", attr_name)
    }

    pub(crate) fn variable_attribute_meta(
        &self,
        var_name: &str,
        attr_name: &str,
    ) -> Option<crate::types::NcAttrMeta> {
        self.attr_meta_for(var_name, attr_name)
    }
}

fn finalize_header(
    mut header: header::ClassicHeader,
    storage_len: u64,
    is_streaming: bool,
) -> Result<(NcGroup, u64, u64)> {
    reject_unsupported_classic_features(&header)?;

    let record_stride = if is_streaming {
        let (numrecs, stride) = infer_streaming_numrecs(&header, storage_len)?;
        header.numrecs = numrecs;
        header::apply_unlimited_dimension_size(
            &mut header.dimensions,
            &mut header.variables,
            header.numrecs,
        );
        stride
    } else {
        validate_record_extent(&header, storage_len)?
    };

    let numrecs = header.numrecs;
    let root_group = NcGroup {
        name: "/".to_string(),
        dimensions: header.dimensions,
        variables: header.variables,
        attributes: header.global_attributes,
        groups: Vec::new(), // Classic format has no sub-groups.
    };

    Ok((root_group, numrecs, record_stride))
}

/// Reject headers whose declared record count cannot fit in the file, so a
/// tiny crafted header cannot drive huge record-buffer allocations later.
/// Returns the computed record stride for caching on `ClassicFile`.
fn validate_record_extent(header: &header::ClassicHeader, storage_len: u64) -> Result<u64> {
    let Some(record_data_start) = header
        .variables
        .iter()
        .filter(|var| var.is_record_var)
        .map(|var| var.data_offset)
        .min()
    else {
        return Ok(0);
    };

    let record_stride = data::compute_record_stride(&header.variables)?;
    let record_bytes = header
        .numrecs
        .checked_mul(record_stride)
        .and_then(|bytes| bytes.checked_add(record_data_start))
        .ok_or_else(|| {
            Error::InvalidData("classic record data extent overflows u64".to_string())
        })?;
    if record_bytes > storage_len {
        return Err(Error::InvalidData(format!(
            "classic header declares {} records ({record_bytes} bytes) but the file has only \
             {storage_len} bytes",
            header.numrecs
        )));
    }
    Ok(record_stride)
}

fn infer_streaming_numrecs(header: &header::ClassicHeader, storage_len: u64) -> Result<(u64, u64)> {
    let Some(record_data_start) = header
        .variables
        .iter()
        .filter(|var| var.is_record_var)
        .map(|var| var.data_offset)
        .min()
    else {
        return Ok((0, 0));
    };

    let record_stride = data::compute_record_stride(&header.variables)?;
    if record_stride == 0 || storage_len <= record_data_start {
        return Ok((0, record_stride));
    }

    Ok((
        (storage_len - record_data_start) / record_stride,
        record_stride,
    ))
}

fn reject_unsupported_classic_features(header: &header::ClassicHeader) -> Result<()> {
    let has_subfiling_marker = header
        .global_attributes
        .iter()
        .any(|attr| is_subfiling_attribute_name(&attr.name))
        || header.variables.iter().any(|var| {
            var.attributes
                .iter()
                .any(|attr| is_subfiling_attribute_name(&attr.name))
        });

    if has_subfiling_marker {
        return Err(crate::Error::UnsupportedFeature(
            "PnetCDF subfiling datasets require a virtual multi-file storage adapter".to_string(),
        ));
    }

    Ok(())
}

fn is_subfiling_attribute_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("_pnetcdf_subfiling") || lower.starts_with("subfiling")
}

fn parse_header_from_storage(
    storage: &ClassicStorage,
    format: NcFormat,
) -> Result<(header::ClassicHeader, bool)> {
    let mut len = storage.initial_header_len();

    loop {
        let prefix = storage.read_header_prefix(len)?;
        match header::parse_header(prefix.as_ref(), format) {
            Ok(header) => {
                let is_streaming = header::has_streaming_numrecs(prefix.as_ref(), format);
                return Ok((header, is_streaming));
            }
            Err(crate::Error::UnexpectedEof { .. }) if (prefix.len() as u64) < storage.len() => {
                let current = prefix.len().max(1);
                len = current.saturating_mul(2);
            }
            Err(err) => return Err(err),
        }
    }
}
