//! Reconstruct NetCDF-4 dimensions from HDF5 metadata.
//!
//! NetCDF-4 stores dimension information as:
//! - Scale datasets (one per dimension) with `CLASS=DIMENSION_SCALE` attribute
//! - `DIMENSION_LIST` attribute on each variable dataset referencing the scales
//! - `REFERENCE_LIST` attribute on scale datasets (back-references)
//! - `_Netcdf4Dimid` attribute to assign stable dimension IDs
//! - `NAME` attribute on scale datasets gives the dimension name
//!
//! Unlimited dimensions are represented by chunked datasets whose maximum
//! dimension in the dataspace is `H5S_UNLIMITED`.

use std::collections::HashMap;

use hdf5_reader::group::Group;

use super::{attributes, leaf_name};
use crate::error::{Error, Result};
use crate::types::NcDimension;

pub(crate) fn is_dimension_without_variable_name(name: &str) -> bool {
    name.starts_with("This is a netCDF dimension but not a netCDF variable")
}

/// True when `ds` carries `CLASS = "DIMENSION_SCALE"`, decoded losslessly
/// through `crate::text`.
pub(crate) fn is_dimension_scale(ds: &hdf5_reader::Dataset) -> bool {
    is_dimension_scale_checked(ds, false).unwrap_or(false)
}

pub(crate) fn is_dimension_scale_checked(ds: &hdf5_reader::Dataset, strict: bool) -> Result<bool> {
    match ds.attribute_message("CLASS") {
        Ok(attr) => match attributes::read_dataset_attr_msg_string_lossless(ds, attr) {
            Ok(value) => Ok(value == "DIMENSION_SCALE"),
            Err(err) if err.is_resource_limit() => Err(err),
            Err(err) if strict => Err(Error::InvalidData(format!(
                "dataset '{}' has unreadable CLASS attribute: {err}",
                ds.name()
            ))),
            Err(_) => Ok(false),
        },
        Err(err) if err.is_resource_limit() => Err(err.into()),
        Err(_) => Ok(false),
    }
}

/// Scan-time helper returning `(is_scale, had_class_parse_err)` in one pass
/// so strict-mode tree building only re-validates datasets whose `CLASS`
/// attribute failed to decode.
pub(crate) fn is_dimension_scale_scan(ds: &hdf5_reader::Dataset) -> Result<(bool, bool)> {
    match ds.attribute_message("CLASS") {
        Ok(attr) => match attributes::read_dataset_attr_msg_string_lossless(ds, attr) {
            Ok(value) => Ok((value == "DIMENSION_SCALE", false)),
            Err(err) if err.is_resource_limit() => Err(err),
            Err(_) => Ok((false, true)),
        },
        Err(err) if err.is_resource_limit() => Err(err.into()),
        Err(_) => Ok((false, false)),
    }
}

/// Resolve which axis of a dimension-scale dataset corresponds to `dimid`.
///
/// One-dimensional scales always describe axis 0. Multi-dimensional scales
/// match `_Netcdf4Dimid` against `_Netcdf4Coordinates` when both are present,
/// falling back to axis 0 otherwise.
fn resolve_scale_axis(
    ds: &hdf5_reader::Dataset,
    dimid: Option<i64>,
    strict: bool,
) -> Result<usize> {
    if ds.ndim() <= 1 {
        return Ok(0);
    }
    let Some(id) = dimid else {
        return Ok(0);
    };
    let attr = match ds.attribute_message("_Netcdf4Coordinates") {
        Ok(attr) => attr,
        Err(err) if err.is_resource_limit() => return Err(err.into()),
        Err(_) => return Ok(0),
    };
    let coords = match attributes::read_attr_msg_1d::<i32>(attr) {
        Ok(coords) => coords,
        Err(err) if err.is_resource_limit() => return Err(err.into()),
        Err(err) if strict => {
            return Err(Error::InvalidData(format!(
                "dimension scale '{}' has unreadable _Netcdf4Coordinates attribute: {err}",
                ds.name()
            )));
        }
        Err(_) => return Ok(0),
    };
    if let Some(axis) = coords
        .iter()
        .position(|&coord_id| i64::from(coord_id) == id)
    {
        if axis < ds.shape().len() {
            return Ok(axis);
        }
    }
    if strict {
        return Err(Error::InvalidData(format!(
            "dimension scale '{}' _Netcdf4Dimid {id} does not match _Netcdf4Coordinates {:?}",
            ds.name(),
            coords
        )));
    }
    Ok(0)
}

/// Extract dimensions from an HDF5 group.
///
/// Returns a tuple of:
/// - The list of dimensions (sorted by `_Netcdf4Dimid` if available)
/// - A map from dataset object-header address to the corresponding dimension
///
/// The address map is used by `extract_variables` to resolve `DIMENSION_LIST`
/// references back to the correct dimension by address rather than by size.
pub fn extract_dimensions(
    group: &Group,
    metadata_mode: crate::NcMetadataMode,
) -> Result<(Vec<NcDimension>, HashMap<u64, NcDimension>)> {
    let datasets = group.datasets()?;
    extract_dimensions_from_datasets(&datasets, metadata_mode)
}

pub fn extract_dimensions_from_datasets(
    datasets: &[hdf5_reader::Dataset],
    metadata_mode: crate::NcMetadataMode,
) -> Result<(Vec<NcDimension>, HashMap<u64, NcDimension>)> {
    let index = index_dimensions(datasets, metadata_mode)?;
    Ok((index.dimensions, index.by_address))
}

/// The dimensions declared by a group's datasets, and how metadata can refer to them.
pub(crate) struct DimensionIndex {
    /// Sorted by `_Netcdf4Dimid` if available.
    pub(crate) dimensions: Vec<NcDimension>,
    /// By the object-header address of the dimension scale, for `DIMENSION_LIST`.
    pub(crate) by_address: HashMap<u64, NcDimension>,
    /// By `_Netcdf4Dimid`, for `_Netcdf4Coordinates`.
    pub(crate) by_id: HashMap<i64, NcDimension>,
}

pub(crate) fn index_dimensions(
    datasets: &[hdf5_reader::Dataset],
    metadata_mode: crate::NcMetadataMode,
) -> Result<DimensionIndex> {
    index_dimensions_with_extents(datasets, metadata_mode, &HashMap::new())
}

pub(crate) fn index_dimensions_from_scanned(
    scanned: &[super::groups::ScannedDataset],
    metadata_mode: crate::NcMetadataMode,
    extents: &HashMap<u64, u64>,
) -> Result<DimensionIndex> {
    let strict = metadata_mode == crate::NcMetadataMode::Strict;
    let mut dims: Vec<(Option<i64>, NcDimension, u64)> = Vec::new();

    for sd in scanned {
        if !sd.is_scale {
            if strict && sd.class_attr_err {
                let _ = is_dimension_scale_checked(&sd.dataset, true)?;
            }
            continue;
        }
        if let Some((dimid, mut dim, address)) =
            extract_dimension_entry_known_scale(&sd.dataset, metadata_mode)?
        {
            if dim.is_unlimited {
                dim.size = dim.size.max(extents.get(&address).copied().unwrap_or(0));
            }
            dims.push((dimid, dim, address));
        }
    }

    // Sort by _Netcdf4Dimid if available, otherwise preserve order
    dims.sort_by_key(|(id, _, _)| id.unwrap_or(i64::MAX));

    let by_address = dims.iter().map(|(_, d, addr)| (*addr, d.clone())).collect();
    let by_id = dims
        .iter()
        .filter_map(|(id, d, _)| id.map(|id| (id, d.clone())))
        .collect();
    let dimensions = dims.into_iter().map(|(_, d, _)| d).collect();

    Ok(DimensionIndex {
        dimensions,
        by_address,
        by_id,
    })
}

pub(crate) fn index_dimensions_with_extents(
    datasets: &[hdf5_reader::Dataset],
    metadata_mode: crate::NcMetadataMode,
    extents: &HashMap<u64, u64>,
) -> Result<DimensionIndex> {
    let mut dims: Vec<(Option<i64>, NcDimension, u64)> = Vec::new();

    for ds in datasets {
        if let Some((dimid, mut dim, address)) = extract_dimension_entry(ds, metadata_mode)? {
            if dim.is_unlimited {
                dim.size = dim.size.max(extents.get(&address).copied().unwrap_or(0));
            }
            dims.push((dimid, dim, address));
        }
    }

    // Sort by _Netcdf4Dimid if available, otherwise preserve order
    dims.sort_by_key(|(id, _, _)| id.unwrap_or(i64::MAX));

    let by_address = dims.iter().map(|(_, d, addr)| (*addr, d.clone())).collect();
    let by_id = dims
        .iter()
        .filter_map(|(id, d, _)| id.map(|id| (id, d.clone())))
        .collect();
    let dimensions = dims.into_iter().map(|(_, d, _)| d).collect();

    Ok(DimensionIndex {
        dimensions,
        by_address,
        by_id,
    })
}

fn extract_dimension_entry(
    ds: &hdf5_reader::Dataset,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Option<(Option<i64>, NcDimension, u64)>> {
    let strict = metadata_mode == crate::NcMetadataMode::Strict;

    if !is_dimension_scale_checked(ds, strict)? {
        return Ok(None);
    }

    extract_dimension_entry_known_scale(ds, metadata_mode)
}

fn extract_dimension_entry_known_scale(
    ds: &hdf5_reader::Dataset,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Option<(Option<i64>, NcDimension, u64)>> {
    let strict = metadata_mode == crate::NcMetadataMode::Strict;

    let name = match ds.attribute_message("NAME") {
        Ok(attr) => match attributes::read_dataset_attr_msg_string_lossless(ds, attr) {
            Ok(value) => {
                if is_dimension_without_variable_name(&value) {
                    leaf_name(ds.name()).to_string()
                } else {
                    value
                }
            }
            Err(err) if err.is_resource_limit() => return Err(err),
            Err(err) if strict => {
                return Err(Error::InvalidData(format!(
                    "dimension scale '{}' has unreadable NAME attribute: {err}",
                    ds.name()
                )))
            }
            Err(_) => leaf_name(ds.name()).to_string(),
        },
        Err(err) if err.is_resource_limit() => return Err(err.into()),
        Err(_) => leaf_name(ds.name()).to_string(),
    };

    let dimid = match ds.attribute_message("_Netcdf4Dimid") {
        Ok(attr) => match attributes::read_attr_msg_scalar::<i32>(attr) {
            Ok(id) => Some(id as i64),
            Err(err) if err.is_resource_limit() => return Err(err.into()),
            Err(err) if strict => {
                return Err(Error::InvalidData(format!(
                    "dimension scale '{}' has unreadable _Netcdf4Dimid attribute: {err}",
                    ds.name()
                )))
            }
            Err(_) => None,
        },
        Err(err) if err.is_resource_limit() => return Err(err.into()),
        Err(_) => None,
    };

    let axis = resolve_scale_axis(ds, dimid, strict)?;
    let shape = ds.shape();
    let size = shape.get(axis).copied().unwrap_or(0);
    let is_unlimited = ds
        .max_dims()
        .and_then(|md| md.get(axis))
        .is_some_and(|&extent| extent == u64::MAX);

    Ok(Some((
        dimid,
        NcDimension {
            name,
            size,
            is_unlimited,
        },
        ds.address(),
    )))
}
