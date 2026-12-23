//! Classic (CDF-1/2/5) and NetCDF-4 striped-filesystem layout alignment hints.
//!
//! Mirrors PnetCDF hints (`nc_header_align_size`, `nc_var_align_size`,
//! `nc_record_align_size`), `nc__enddef(h_minfree, v_align, v_minfree, r_align)`,
//! and NetCDF-4 `nc_set_alignment(threshold, alignment)` / `H5Pset_alignment`.
//!
//! With [`LayoutHints::default()`], zero extra padding is emitted so outputs
//! remain byte-identical to unaligned writes.

#[cfg(feature = "netcdf4")]
pub use hdf5_writer::alignment::{
    alignment_from_env, parse_alignment_spec, probe_filesystem_stripe_size, AlignmentHint,
};
#[cfg(feature = "netcdf4")]
pub use hdf5_writer::file_space::{
    FileSpaceStrategy, DEFAULT_CLOUD_OPTIMIZED_PAGE_SIZE, MAX_FILE_SPACE_PAGE_SIZE,
    MIN_FILE_SPACE_PAGE_SIZE,
};

/// File-layout alignment hints covering Classic and NetCDF-4 backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayoutHints {
    /// Minimum padded end offset alignment for the Classic header (`nc_header_align_size`).
    pub header_align: u64,
    /// Extra free space reserved after the Classic header (`h_minfree`).
    pub header_min_free: u64,
    /// Alignment boundary for each Classic fixed variable's `begin` offset
    /// (`nc_var_align_size`; skipped when `<= 4`).
    pub var_align: u64,
    /// Extra free space reserved after the Classic fixed variable section and
    /// before the record section (`v_minfree` in `nc__enddef`).
    pub var_min_free: u64,
    /// Alignment boundary for the Classic record section start (`nc_record_align_size`).
    pub record_align: u64,
    /// Automatically promote `Classic` (CDF-1) along `Classic -> Offset64 -> Cdf5`
    /// when offset, variable size, or 64-bit schema limits are exceeded.
    pub auto_promote_classic: bool,
    /// Optional NetCDF-4 / HDF5 `(threshold, alignment)` pair (`nc_set_alignment`).
    #[cfg(feature = "netcdf4")]
    pub hdf5_alignment: Option<AlignmentHint>,
    /// Optional HDF5 metadata block alignment (`H5Pset_meta_block_size`).
    #[cfg(feature = "netcdf4")]
    pub meta_block_size: Option<u64>,
    /// HDF5 file-space aggregation strategy (`Default` or `Page { page_size }`).
    #[cfg(feature = "netcdf4")]
    pub file_space: FileSpaceStrategy,
}

impl LayoutHints {
    /// Equivalent to PnetCDF's `nc_header_align_size`.
    pub fn nc_header_align_size(mut self, bytes: u64) -> Self {
        self.header_align = bytes;
        self
    }

    /// Equivalent to PnetCDF's `nc_var_align_size`.
    pub fn nc_var_align_size(mut self, bytes: u64) -> Self {
        self.var_align = bytes;
        self
    }

    /// Equivalent to PnetCDF's `nc_record_align_size`.
    pub fn nc_record_align_size(mut self, bytes: u64) -> Self {
        self.record_align = bytes;
        self
    }

    /// Equivalent to `nc__enddef`'s `h_minfree` parameter.
    pub fn header_min_free(mut self, bytes: u64) -> Self {
        self.header_min_free = bytes;
        self
    }

    /// Equivalent to `nc__enddef`'s `v_minfree` parameter.
    pub fn var_min_free(mut self, bytes: u64) -> Self {
        self.var_min_free = bytes;
        self
    }

    /// Promote CDF-1 to CDF-2 when alignment padding exceeds 32-bit offsets.
    pub fn auto_promote_classic(mut self, enabled: bool) -> Self {
        self.auto_promote_classic = enabled;
        self
    }

    /// Equivalent to `nc_set_alignment(threshold, alignment)` / `H5Pset_alignment`.
    #[cfg(feature = "netcdf4")]
    pub fn nc_set_alignment(mut self, threshold: u64, alignment: u64) -> crate::Result<Self> {
        let hint =
            AlignmentHint::new(threshold, alignment).map_err(crate::hdf5_error_to_unsupported)?;
        self.hdf5_alignment = Some(hint);
        Ok(self)
    }

    /// Equivalent to `H5Pset_meta_block_size`.
    #[cfg(feature = "netcdf4")]
    pub fn meta_block_size(mut self, bytes: u64) -> Self {
        self.meta_block_size = (bytes > 1).then_some(bytes);
        self
    }

    /// Enable or disable cloud-optimized paged file-space layout (1 MiB pages).
    #[cfg(feature = "netcdf4")]
    pub fn cloud_optimized(mut self, enabled: bool) -> Self {
        self.file_space = if enabled {
            FileSpaceStrategy::cloud_optimized()
        } else {
            FileSpaceStrategy::Default
        };
        self
    }

    /// Configure an explicit HDF5 paged file-space page size (power of two).
    #[cfg(feature = "netcdf4")]
    pub fn file_space_page_size(mut self, page_size: u64) -> crate::Result<Self> {
        self.file_space =
            FileSpaceStrategy::page(page_size).map_err(crate::hdf5_error_to_unsupported)?;
        Ok(self)
    }

    /// True when no Classic padding hints are active.
    pub fn classic_is_default(&self) -> bool {
        self.header_align <= 1
            && self.header_min_free == 0
            && self.var_align <= 4
            && self.var_min_free == 0
            && self.record_align <= 4
    }

    /// Compute the padded Classic data-section start address after `header_len`.
    pub(crate) fn classic_data_start(&self, header_len: u64) -> crate::Result<u64> {
        let with_free = crate::checked_add(header_len, self.header_min_free, "header min free")?;
        align_up_checked(with_free, self.header_align, "header alignment")
    }

    /// Round a Classic fixed variable `begin` offset up to `var_align` when `> 4`.
    pub(crate) fn align_classic_var_begin(&self, offset: u64) -> crate::Result<u64> {
        if self.var_align <= 4 {
            return Ok(offset);
        }
        align_up_checked(offset, self.var_align, "variable alignment")
    }

    /// Round the Classic record section start up to `record_align` when `> 4`.
    pub(crate) fn align_classic_record_start(&self, offset: u64) -> crate::Result<u64> {
        if self.record_align <= 4 {
            return Ok(offset);
        }
        align_up_checked(offset, self.record_align, "record alignment")
    }
}

/// Summary of alignment padding bytes inserted into a Classic file layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayoutPaddingReport {
    pub header_padding_bytes: u64,
    pub var_padding_bytes: u64,
    pub record_padding_bytes: u64,
    pub total_padding_bytes: u64,
}

fn align_up_checked(value: u64, align: u64, context: &str) -> crate::Result<u64> {
    if align <= 1 {
        return Ok(value);
    }
    let rem = value % align;
    if rem == 0 {
        return Ok(value);
    }
    crate::checked_add(value, align - rem, context)
}
