//! HDF5 superblock v3 Single-Writer/Multiple-Reader (SWMR) writer lifecycle.

use std::fs::{File, OpenOptions};
use std::path::Path;

use crate::{
    AppenderOptions, Error, Hdf5Appender, Hdf5WritePlan, Hdf5Writer, Result, WriteOptions,
};

/// High-level SWMR writer wrapping [`Hdf5Appender<File>`].
///
/// Enforces HDF5 superblock v3 consistency flag lifecycle (`0x01 | 0x04` with
/// updated `jenkins_lookup3` checksum), strict write-before-publish ordering
/// (chunk data + sync -> metadata index nodes + sync -> atomic object-header
/// update + sync -> superblock EOF + sync), and deferred reclamation of
/// superseded blocks until [`Self::close`].
///
/// Dropping without calling [`Self::close`] intentionally leaves
/// `consistency_flags` asserted so readers/recovery tooling can detect an
/// unclean writer exit.
pub struct Hdf5SwmrWriter {
    appender: Hdf5Appender<File>,
}

impl Hdf5SwmrWriter {
    /// Open an existing HDF5 superblock v3 file for SWMR writing without
    /// acquiring an in-process exclusive `io-guard` lease, allowing concurrent
    /// `hdf5_reader::Hdf5File::open_swmr` readers.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, AppenderOptions::default())
    }

    /// Open an existing HDF5 superblock v3 file with custom [`AppenderOptions`].
    ///
    /// `sync_on_mutation` is always enabled in SWMR mode.
    pub fn open_with_options(path: impl AsRef<Path>, options: AppenderOptions) -> Result<Self> {
        if options
            .archival_profile
            .is_some_and(|p| p.forbid_swmr_and_onion || p.lock_superblock_v2)
        {
            return Err(Error::UnsupportedFeature(
                "archival profile forbids SWMR write mode".into(),
            ));
        }
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let appender = Hdf5Appender::open_file_swmr(file, options)?;
        if appender.superblock_version() != 3 {
            return Err(Error::UnsupportedFeature(format!(
                "SWMR write mode requires HDF5 superblock v3 (found v{})",
                appender.superblock_version()
            )));
        }
        Ok(Self { appender })
    }

    /// Create a brand-new HDF5 superblock v3 file from `plan`, sync it to disk,
    /// and return a writer ready for [`Self::enter_swmr_write`].
    pub fn create_from_plan(
        path: impl AsRef<Path>,
        plan: Hdf5WritePlan,
        options: WriteOptions,
    ) -> Result<Self> {
        if options
            .archival_profile
            .is_some_and(|p| p.forbid_swmr_and_onion || p.lock_superblock_v2)
        {
            return Err(Error::UnsupportedFeature(
                "archival profile forbids SWMR write mode".into(),
            ));
        }
        let created = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path.as_ref())?;
        let file = Hdf5Writer::new(created, options).finish(plan)?;
        file.sync_all()?;
        let mut appender = Hdf5Appender::open_file_swmr(file, AppenderOptions::default())?;
        appender.promote_superblock_v2_to_v3()?;
        Ok(Self { appender })
    }

    /// Transition the superblock into SWMR write mode (`consistency_flags = 0x05`)
    /// and enable strict copy-on-write write-before-publish ordering.
    pub fn enter_swmr_write(&mut self) -> Result<()> {
        self.appender.enter_swmr_write()
    }

    /// Returns `true` while SWMR write mode is active.
    pub fn is_swmr_active(&self) -> bool {
        self.appender.is_swmr_active()
    }

    /// Current superblock `consistency_flags` byte.
    pub fn consistency_flags(&self) -> u8 {
        self.appender.consistency_flags()
    }

    /// Current committed/allocated file EOF tracked by the writer.
    pub fn current_eof(&self) -> u64 {
        self.appender.current_eof()
    }

    /// Access the underlying [`Hdf5Appender<File>`] directly for dataset
    /// inspection or metadata operations.
    pub fn appender(&self) -> &Hdf5Appender<File> {
        &self.appender
    }

    /// Mutably access the underlying [`Hdf5Appender<File>`].
    pub fn appender_mut(&mut self) -> &mut Hdf5Appender<File> {
        &mut self.appender
    }

    /// Write/append an N-D hyperslab using SWMR write-before-publish ordering.
    pub fn write_slab(
        &mut self,
        path: &str,
        origin: &[u64],
        slab_shape: &[u64],
        raw_bytes: &[u8],
    ) -> Result<()> {
        self.appender
            .write_slab(path, origin, slab_shape, raw_bytes)
    }

    /// Extend a dataset's logical dataspace shape along unlimited dimensions.
    pub fn extend_dataset_shape(&mut self, path: &str, new_shape: &[u64]) -> Result<()> {
        self.appender.extend_dataset_shape(path, new_shape)
    }

    /// Flush buffered data/metadata and update superblock EOF while keeping
    /// SWMR write flags asserted.
    pub fn flush(&mut self) -> Result<()> {
        self.appender.swmr_flush()
    }

    /// Cleanly exit SWMR write mode, clear `consistency_flags` (`0x01 | 0x04`)
    /// with an updated `jenkins_lookup3` checksum, sync, and return the [`File`].
    pub fn close(mut self) -> Result<File> {
        self.appender.exit_swmr_write()?;
        self.appender.finish()
    }
}
