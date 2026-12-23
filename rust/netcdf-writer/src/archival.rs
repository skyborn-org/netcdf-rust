//! NetCDF archival writer profile (`archival_nc4_classic`) and strict validation.

use netcdf_core::NcFormat;
#[cfg(feature = "netcdf4")]
use netcdf_core::{NcAttrValue, NcType};

#[cfg(feature = "netcdf4")]
use hdf5_writer::{
    ArchivalProfile as H5ArchivalProfile, ChunkIndexFormat, FileSpaceStrategy, FILTER_DEFLATE,
    FILTER_FLETCHER32, FILTER_SHUFFLE,
};

#[cfg(feature = "netcdf4")]
use crate::{validate_nc4_classic_attr_value, validate_nc4_classic_model, NC_PROPERTIES_ATTR_NAME};
use crate::{Error, NcFileBuilder, NcWriteFormat, Result};

/// Named archival writer preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcArchivalPreset {
    /// Conservative institutional archival preset locking `NETCDF4_CLASSIC`,
    /// HDF5 Superblock v2, v1 B-tree chunk indexing, standard
    /// `deflate` + `shuffle` + `fletcher32` filters only, strict NetCDF-4
    /// metadata with creation-order tracking, deterministic layout, and
    /// `verify_on_close` checksum validation.
    ArchivalNc4Classic,
}

impl NcArchivalPreset {
    /// Canonical string identifier for this preset.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ArchivalNc4Classic => "archival_nc4_classic",
        }
    }

    /// Parse a preset name (currently `"archival_nc4_classic"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "archival_nc4_classic" => Ok(Self::ArchivalNc4Classic),
            other => Err(Error::InvalidDefinition(format!(
                "unsupported archival profile '{other}'; expected 'archival_nc4_classic'"
            ))),
        }
    }
}

/// Typed archival configuration for NetCDF file emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcArchivalProfile {
    pub preset: NcArchivalPreset,
    pub verify_on_close: bool,
    #[cfg(feature = "netcdf4")]
    pub hdf5: H5ArchivalProfile,
}

impl Default for NcArchivalProfile {
    fn default() -> Self {
        Self::archival_nc4_classic()
    }
}

impl NcArchivalProfile {
    /// Construct the strict `"archival_nc4_classic"` profile.
    pub const fn archival_nc4_classic() -> Self {
        Self {
            preset: NcArchivalPreset::ArchivalNc4Classic,
            verify_on_close: true,
            #[cfg(feature = "netcdf4")]
            hdf5: H5ArchivalProfile::strict(),
        }
    }

    /// Parse a profile preset by name.
    pub fn from_name(name: &str) -> Result<Self> {
        match NcArchivalPreset::parse(name)? {
            NcArchivalPreset::ArchivalNc4Classic => Ok(Self::archival_nc4_classic()),
        }
    }

    pub const fn preset_name(&self) -> &'static str {
        self.preset.as_str()
    }

    pub const fn with_verify_on_close(mut self, enabled: bool) -> Self {
        self.verify_on_close = enabled;
        #[cfg(feature = "netcdf4")]
        {
            self.hdf5 = self.hdf5.with_verify_on_close(enabled);
        }
        self
    }

    /// Validate requested write format against this archival profile.
    pub fn validate_write_format(&self, format: NcWriteFormat) -> Result<()> {
        match self.preset {
            NcArchivalPreset::ArchivalNc4Classic => {
                if format != NcWriteFormat::Nc4Classic {
                    return Err(Error::UnsupportedFeature(format!(
                        "archival profile '{}' locks NETCDF4_CLASSIC format, got {format:?}",
                        self.preset_name()
                    )));
                }
                Ok(())
            }
        }
    }

    /// Validate an [`NcFileBuilder`] schema and target format against this profile.
    pub fn validate_builder(&self, builder: &NcFileBuilder, format: NcFormat) -> Result<()> {
        if format != NcFormat::Nc4Classic {
            return Err(Error::UnsupportedFeature(format!(
                "archival profile '{}' requires NcFormat::Nc4Classic, got {format:?}",
                self.preset_name()
            )));
        }
        #[cfg(not(feature = "netcdf4"))]
        {
            let _ = builder;
            Err(Error::UnsupportedFeature(
                "archival_nc4_classic requires the netcdf4 feature".into(),
            ))
        }
        #[cfg(feature = "netcdf4")]
        {
            validate_nc4_classic_model_strict(builder)?;

            if let Some(nc_props) = builder
                .attributes
                .iter()
                .find(|a| a.name == NC_PROPERTIES_ATTR_NAME)
            {
                match &nc_props.value {
                    NcAttrValue::Chars(s) if s.starts_with("version=") && !s.is_empty() => {}
                    _ => {
                        return Err(Error::InvalidDefinition(
                            "archival profile requires a valid _NCProperties attribute starting with 'version='"
                                .into(),
                        ));
                    }
                }
            }

            if !matches!(builder.layout_hints.file_space, FileSpaceStrategy::Default) {
                return Err(Error::UnsupportedFeature(
                    "archival profile forbids paged file-space allocation and superblock v3 extensions"
                        .into(),
                ));
            }
            if builder.chunk_index_format != ChunkIndexFormat::V3BTree {
                return Err(Error::UnsupportedFeature(format!(
                    "archival profile requires v1 B-tree chunk indexing (V3BTree), got {:?}",
                    builder.chunk_index_format
                )));
            }
            for variable in &builder.variables {
                if variable.virtual_layout.is_some() {
                    return Err(Error::UnsupportedFeature(format!(
                        "archival profile forbids virtual dataset '{}'",
                        variable.name
                    )));
                }
                if variable
                    .storage
                    .chunk_index_format
                    .is_some_and(|fmt| fmt != ChunkIndexFormat::V3BTree)
                {
                    return Err(Error::UnsupportedFeature(format!(
                        "archival profile forbids non-v1-B-tree chunk index on variable '{}'",
                        variable.name
                    )));
                }
                for filter in &variable.storage.extra_filters {
                    if !matches!(
                        filter.id,
                        FILTER_DEFLATE | FILTER_SHUFFLE | FILTER_FLETCHER32
                    ) {
                        return Err(Error::UnsupportedFeature(format!(
                            "archival profile forbids filter {} on variable '{}' (only deflate, shuffle, and fletcher32 are permitted)",
                            hdf5_writer::format_filter_id(filter.id),
                            variable.name
                        )));
                    }
                }
            }

            Ok(())
        }
    }
}

/// Validate strict NetCDF-3 / `NETCDF4_CLASSIC` variable type compatibility
/// (rejecting CDF-5 unsigned/64-bit types and NetCDF-4 enhanced/user-defined types).
#[cfg(feature = "netcdf4")]
pub(crate) fn validate_nc4_classic_strict_type(dtype: &NcType) -> Result<()> {
    match dtype {
        NcType::Byte
        | NcType::Char
        | NcType::Short
        | NcType::Int
        | NcType::Float
        | NcType::Double => Ok(()),
        other => Err(Error::RequiresNetcdf4 {
            reason: format!(
                "datatype {other:?} is incompatible with strict NETCDF4_CLASSIC archival data model"
            ),
        }),
    }
}

#[cfg(feature = "netcdf4")]
fn validate_nc4_classic_model_strict(builder: &NcFileBuilder) -> Result<()> {
    validate_nc4_classic_model(builder)?;
    for variable in &builder.variables {
        validate_nc4_classic_strict_type(&variable.dtype)?;
        for attr in &variable.attributes {
            validate_nc4_classic_attr_value(&attr.value)?;
        }
    }
    for attr in &builder.attributes {
        validate_nc4_classic_attr_value(&attr.value)?;
    }
    Ok(())
}
