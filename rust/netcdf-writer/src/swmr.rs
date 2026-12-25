//! NetCDF-4 SWMR writer lifecycle and Onion VFD revision writer wrappers.

use std::fs::{File, OpenOptions};
use std::path::Path;

use hdf5_writer::{AppenderOptions, Hdf5Appender, OnionWriter, OnionWriterOptions};

use crate::{
    hdf5_error_to_unsupported, Nc4Appender, NcFileBuilder, NcWriteFormat, NcWriteOptions,
    NcWriteType, Result,
};

/// NetCDF-4 Single-Writer/Multiple-Reader (SWMR) writer wrapping
/// [`Nc4Appender<File>`] with HDF5 superblock v3 consistency flag lifecycle
/// and write-before-publish ordering.
pub struct Nc4SwmrWriter {
    appender: Nc4Appender<File>,
}

impl Nc4SwmrWriter {
    /// Open an existing NetCDF-4 (HDF5 superblock v3) file for SWMR writing.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, AppenderOptions::default())
    }

    /// Open an existing NetCDF-4 (HDF5 superblock v3) file with custom [`AppenderOptions`].
    pub fn open_with_options(path: impl AsRef<Path>, options: AppenderOptions) -> Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let appender = Nc4Appender::open_file_swmr(file, options)?;
        Ok(Self { appender })
    }

    /// Create a brand-new NetCDF-4 file backed by HDF5 superblock v3 ready for
    /// [`Self::enter_swmr_write`].
    pub fn create(path: impl AsRef<Path>, builder: &NcFileBuilder) -> Result<Self> {
        if builder.archival_profile().is_some() {
            return Err(crate::Error::UnsupportedFeature(
                "archival profile forbids SWMR write mode and superblock v3 promotion".into(),
            ));
        }
        let mut created = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path.as_ref())?;
        let _ = builder.write(
            &mut created,
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )?;
        created.sync_all()?;
        let mut appender = Nc4Appender::open_file_swmr(created, AppenderOptions::default())?;
        appender.promote_superblock_v2_to_v3()?;
        Ok(Self { appender })
    }

    /// Transition the underlying HDF5 v3 superblock into SWMR write mode (`0x01 | 0x04`).
    pub fn enter_swmr_write(&mut self) -> Result<()> {
        self.appender.enter_swmr_write()
    }

    /// Returns `true` when SWMR write mode is active.
    pub fn is_swmr_active(&self) -> bool {
        self.appender.is_swmr_active()
    }

    /// Current superblock `consistency_flags` byte.
    pub fn consistency_flags(&self) -> u8 {
        self.appender.consistency_flags()
    }

    /// Current variable shape tracked by the writer.
    pub fn variable_shape(&self, name: &str) -> Result<Vec<u64>> {
        self.appender.variable_shape(name)
    }

    /// Borrow the underlying [`Nc4Appender<File>`].
    pub fn appender(&self) -> &Nc4Appender<File> {
        &self.appender
    }

    /// Mutably borrow the underlying [`Nc4Appender<File>`].
    pub fn appender_mut(&mut self) -> &mut Nc4Appender<File> {
        &mut self.appender
    }

    /// Append `count` slices along an unlimited dimension (`append_along_dim` semantics).
    pub fn append_along_dim(
        &mut self,
        dim_name: &str,
        count: u64,
        slices: &[crate::AppendVarSlice<'_>],
    ) -> Result<()> {
        self.appender.append_along_dim(dim_name, count, slices)
    }

    /// Append raw typed elements to a single variable along unlimited dimension `dim_name`.
    pub fn append_variable<T: NcWriteType>(
        &mut self,
        dim_name: &str,
        var_name: &str,
        count: u64,
        values: &[T],
    ) -> Result<()> {
        self.appender
            .append_variable(dim_name, var_name, count, values)
    }

    /// Write a typed N-D region into a variable using SWMR write-before-publish ordering.
    pub fn write_region<T: NcWriteType>(
        &mut self,
        var_name: &str,
        origin: &[u64],
        shape: &[u64],
        values: &[T],
    ) -> Result<()> {
        self.appender.write_region(var_name, origin, shape, values)
    }

    /// Write raw little-endian bytes into a variable region.
    pub fn write_region_bytes(
        &mut self,
        var_name: &str,
        dtype: netcdf_core::NcType,
        origin: &[u64],
        shape: &[u64],
        raw_bytes: &[u8],
    ) -> Result<()> {
        self.appender
            .write_region_bytes(var_name, dtype, origin, shape, raw_bytes)
    }

    /// Flush data/metadata and update superblock EOF while keeping SWMR flags asserted.
    pub fn flush(&mut self) -> Result<()> {
        self.appender.swmr_flush()
    }

    /// Exit SWMR write mode cleanly, clearing `consistency_flags` and syncing to disk.
    pub fn close(mut self) -> Result<File> {
        self.appender.exit_swmr_write()?;
        self.appender.finish()
    }
}

/// NetCDF-4 Onion VFD revision writer preserving the canonical base file
/// strictly read-only and byte-for-byte immutable.
pub struct Nc4OnionWriter {
    inner: OnionWriter,
}

impl Nc4OnionWriter {
    /// Create a companion `<origin_path>.onion` revision history for `origin_path`.
    pub fn create(origin_path: impl AsRef<Path>, options: OnionWriterOptions) -> Result<Self> {
        let inner = OnionWriter::create(origin_path, options).map_err(hdf5_error_to_unsupported)?;
        Ok(Self { inner })
    }

    /// Create a revision history file at an explicit `onion_path`.
    pub fn create_with_paths(
        origin_path: impl AsRef<Path>,
        onion_path: impl AsRef<Path>,
        options: OnionWriterOptions,
    ) -> Result<Self> {
        let inner = OnionWriter::create_with_paths(origin_path, onion_path, options)
            .map_err(hdf5_error_to_unsupported)?;
        Ok(Self { inner })
    }

    /// Open an existing `<origin_path>.onion` history for appending revisions.
    pub fn open(origin_path: impl AsRef<Path>) -> Result<Self> {
        let inner = OnionWriter::open(origin_path).map_err(hdf5_error_to_unsupported)?;
        Ok(Self { inner })
    }

    /// Open an existing `.onion` history at an explicit `onion_path`.
    pub fn open_with_paths(
        origin_path: impl AsRef<Path>,
        onion_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let inner = OnionWriter::open_with_paths(origin_path, onion_path)
            .map_err(hdf5_error_to_unsupported)?;
        Ok(Self { inner })
    }

    /// Number of committed revisions stored in the `.onion` history (`0` = origin only).
    pub fn current_revision(&self) -> u64 {
        self.inner.current_revision()
    }

    /// Byte length of the immutable canonical base file.
    pub fn origin_eof(&self) -> u64 {
        self.inner.origin_eof()
    }

    /// Current logical EOF including uncommitted writes.
    pub fn logical_eof(&self) -> u64 {
        self.inner.logical_eof()
    }

    /// Page size in bytes used by the companion `.onion` history.
    pub fn page_size(&self) -> u32 {
        self.inner.page_size()
    }

    /// Discard uncommitted changes and revert to the latest committed revision.
    pub fn discard(&mut self) {
        self.inner.discard();
    }

    /// Execute an [`Nc4Appender`] mutation closure over the uncommitted revision overlay.
    pub fn with_appender<R>(
        &mut self,
        f: impl FnOnce(&mut Nc4Appender<&mut OnionWriter>) -> Result<R>,
    ) -> Result<R> {
        let mut inner_err: Option<crate::Error> = None;
        let res = self.inner.with_overlay_rollback(|onion| {
            let h5 = Hdf5Appender::open(&mut *onion)?;
            let mut nc = match Nc4Appender::from_hdf5_appender(h5) {
                Ok(nc) => nc,
                Err(err) => {
                    inner_err = Some(err);
                    return Err(hdf5_writer::Error::InvalidDefinition(
                        "netcdf-4 appender open failed".into(),
                    ));
                }
            };
            let val = match f(&mut nc) {
                Ok(v) => v,
                Err(err) => {
                    inner_err = Some(err);
                    return Err(hdf5_writer::Error::InvalidDefinition(
                        "netcdf-4 appender closure failed".into(),
                    ));
                }
            };
            if let Err(err) = nc.finish() {
                inner_err = Some(err);
                return Err(hdf5_writer::Error::InvalidDefinition(
                    "netcdf-4 appender finish failed".into(),
                ));
            }
            Ok(val)
        });
        match (res, inner_err) {
            (Ok(val), _) => Ok(val),
            (Err(_), Some(err)) => Err(err),
            (Err(err), None) => Err(hdf5_error_to_unsupported(err)),
        }
    }

    /// Commit uncommitted changes as a new append-only revision (`1, 2, ...`).
    pub fn commit(&mut self, comment: &str) -> Result<u64> {
        self.inner
            .commit(comment)
            .map_err(hdf5_error_to_unsupported)
    }

    /// Commit uncommitted changes with an explicit timestamp string (up to 16 UTF-8 bytes).
    pub fn commit_with_timestamp(&mut self, timestamp: &str, comment: &str) -> Result<u64> {
        self.inner
            .commit_with_timestamp(timestamp, comment)
            .map_err(hdf5_error_to_unsupported)
    }

    /// Unlock and sync the `.onion` header, returning the history [`File`].
    pub fn finish(self) -> Result<File> {
        self.inner.finish().map_err(hdf5_error_to_unsupported)
    }
}
