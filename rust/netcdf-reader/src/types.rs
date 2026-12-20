//! NetCDF data model re-exported from `netcdf-core`.

pub use netcdf_core::{
    NcAttrMeta, NcAttrValue, NcAttribute, NcCompoundField, NcDimension, NcEnumMember, NcFormat,
    NcGroup, NcIntegerValue, NcMetadataMode, NcSliceInfo, NcSliceInfoElem, NcStorageMode,
    NcStringCharset, NcStringPadding, NcType, NcVariable, PhonyDimsMode,
};

/// Metadata descriptor for one filter in a variable's HDF5 filter pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcFilterMeta {
    pub id: u16,
    pub name: Option<&'static str>,
    pub client_data: Vec<u32>,
}

/// Complete metadata-only storage description captured during the initial file scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcVariableStorageMeta {
    pub layout: &'static str,
    pub chunks: Option<Vec<u64>>,
    pub filters: Vec<NcFilterMeta>,
    pub byte_order: Option<NcByteOrder>,
    pub no_fill: bool,
}

/// On-disk byte order for numeric storage metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcByteOrder {
    Little,
    Big,
}

/// Physical storage layout of a NetCDF variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcStorageLayout {
    Contiguous,
    Chunked,
    Compact,
    External,
}

/// Metadata-only storage and filter summary for a NetCDF variable (`ncdump -s`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcVariableStorageInfo {
    pub layout: NcStorageLayout,
    pub chunk_shape: Option<Vec<u64>>,
    pub deflate_level: Option<u32>,
    pub shuffle: bool,
    pub fletcher32: bool,
    pub endianness: Option<NcByteOrder>,
    pub no_fill: bool,
}

pub(crate) fn checked_usize_from_u64(value: u64, context: &str) -> crate::Result<usize> {
    netcdf_core::checked_usize_from_u64(value, context).map_err(Into::into)
}

pub(crate) fn checked_mul_u64(lhs: u64, rhs: u64, context: &str) -> crate::Result<u64> {
    netcdf_core::checked_mul_u64(lhs, rhs, context).map_err(Into::into)
}

pub(crate) fn checked_shape_elements(shape: &[u64], context: &str) -> crate::Result<u64> {
    netcdf_core::checked_shape_elements(shape, context).map_err(Into::into)
}
