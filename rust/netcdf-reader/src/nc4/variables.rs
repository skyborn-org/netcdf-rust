//! Map HDF5 datasets to NetCDF-4 variables.
//!
//! Each user-visible HDF5 dataset becomes an NcVariable. Dimension-only scale
//! datasets are internal metadata, but coordinate variables are also dimension
//! scales and must remain visible. Non-scale variable dimensions are determined
//! from the `DIMENSION_LIST` attribute, which contains object references to the
//! corresponding dimension-scale datasets.

use std::collections::{BTreeMap, HashMap, HashSet};

use hdf5_reader::group::Group;

use crate::error::{Error, Result};
use crate::types::{
    NcByteOrder, NcDimension, NcFilterMeta, NcVariable, NcVariableStorageMeta, PhonyDimsMode,
};

use super::types::hdf5_to_nc_type;
use super::{attributes, dimensions, leaf_name};

/// Prefix applied by `libnetcdf` to HDF5 datasets that share a name with a
/// dimension without being a 1-D coordinate variable.
pub(crate) const NON_COORD_PREPEND: &str = "_nc4_non_coord_";

/// Extract variables from an HDF5 group.
///
/// Dimension-only scale datasets are internal metadata. Coordinate variables are
/// also dimension scales, so they are preserved as NcVariables.
///
/// `dim_addr_map` maps dimension-scale dataset addresses to their `NcDimension`,
/// used to resolve `DIMENSION_LIST` object references.
///
/// `dim_id_map` maps `_Netcdf4Dimid` values to their `NcDimension`, used to resolve
/// the `_Netcdf4Coordinates` of multi-dimensional coordinate variables.
pub fn extract_variables(
    group: &Group,
    dimensions: &[NcDimension],
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Vec<NcVariable>> {
    let datasets = group.datasets()?;
    extract_variables_from_datasets(
        &datasets,
        group,
        dimensions,
        dim_addr_map,
        dim_id_map,
        metadata_mode,
    )
}

pub fn extract_variables_from_datasets(
    datasets: &[hdf5_reader::Dataset],
    group: &Group,
    dimensions: &[NcDimension],
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Vec<NcVariable>> {
    extract_variables_from_datasets_with_options(
        datasets,
        group,
        dimensions,
        dim_addr_map,
        dim_id_map,
        metadata_mode,
        true,
    )
}

pub(crate) fn extract_dataset_storage_meta(ds: &hdf5_reader::Dataset) -> NcVariableStorageMeta {
    use hdf5_reader::messages::fill_value::FillTime;
    use hdf5_reader::{ByteOrder, ManifestLayout};

    let layout = match ds.layout_kind() {
        ManifestLayout::Contiguous => "contiguous",
        ManifestLayout::Chunked => "chunked",
        ManifestLayout::Compact => "compact",
        ManifestLayout::External => "external",
        ManifestLayout::Virtual => "virtual",
    };
    let chunks = ds
        .chunks()
        .map(|dims| dims.into_iter().map(u64::from).collect());
    let filters = ds
        .filters()
        .iter()
        .map(|f| NcFilterMeta {
            id: f.id,
            name: hdf5_reader::filters::registered_filter_name(f.id),
            client_data: f.client_data.clone(),
        })
        .collect();
    let byte_order = ds.byte_order().map(|bo| match bo {
        ByteOrder::LittleEndian => NcByteOrder::Little,
        ByteOrder::BigEndian => NcByteOrder::Big,
    });
    let no_fill = ds.fill_time() == FillTime::Never;
    NcVariableStorageMeta {
        layout,
        chunks,
        filters,
        byte_order,
        no_fill,
    }
}

fn next_available_phony_name(next_id: &mut usize, existing_names: &HashSet<String>) -> String {
    loop {
        let candidate = format!("phony_dim_{}", *next_id);
        *next_id += 1;
        if !existing_names.contains(&candidate) {
            return candidate;
        }
    }
}

/// Build the per-group phony dimension lookup for `PhonyDimsMode::Sort`,
/// allocating `phony_dim_0`, `phony_dim_1`, ... in ascending size order with
/// multiplicity matching the largest number of axes of each size in any single
/// unattached dataset, skipping names already used by real dimensions.
fn build_sorted_phony_dims(
    datasets: &[hdf5_reader::Dataset],
    group: &Group,
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    existing_names: &HashSet<String>,
    strict: bool,
) -> Result<(Vec<NcDimension>, HashMap<u64, Vec<NcDimension>>)> {
    let mut max_counts: BTreeMap<u64, usize> = BTreeMap::new();
    for ds in datasets {
        let is_scale = dimensions::is_dimension_scale_checked(ds, strict)?;
        if is_scale {
            if ds.ndim() <= 1 || is_dimension_only_scale(ds, strict)? {
                continue;
            }
            match resolve_multidimensional_coordinate_dimensions(ds, dim_id_map) {
                Ok(_) => continue,
                Err(err) if err.is_resource_limit() => return Err(err),
                Err(_) => {}
            }
        } else {
            match resolve_variable_dimensions_from_dimlist(ds, group, dim_addr_map) {
                Ok(_) => continue,
                Err(err) if err.is_resource_limit() => return Err(err),
                Err(_) => {}
            }
        }
        if hdf5_to_nc_type(ds.dtype()).is_err() {
            continue;
        }
        let mut counts: HashMap<u64, usize> = HashMap::new();
        for &size in ds.shape() {
            *counts.entry(size).or_insert(0) += 1;
        }
        for (size, count) in counts {
            let slot = max_counts.entry(size).or_insert(0);
            *slot = (*slot).max(count);
        }
    }
    let mut next_id = 0usize;
    let mut created: Vec<NcDimension> = Vec::new();
    let mut by_size: HashMap<u64, Vec<NcDimension>> = HashMap::new();
    for (size, count) in max_counts {
        let entry = by_size.entry(size).or_default();
        for _ in 0..count {
            let dim = NcDimension {
                name: next_available_phony_name(&mut next_id, existing_names),
                size,
                is_unlimited: false,
            };
            created.push(dim.clone());
            entry.push(dim);
        }
    }
    Ok((created, by_size))
}

fn assign_phony_dims_access(
    ds: &hdf5_reader::Dataset,
    existing_phony: &mut Vec<NcDimension>,
    existing_names: &HashSet<String>,
    next_id: &mut usize,
) -> Vec<NcDimension> {
    let shape = ds.shape();
    let mut var_dims = Vec::with_capacity(shape.len());
    let mut used = vec![false; existing_phony.len()];
    for &dim_size in shape {
        if let Some(pos) = existing_phony
            .iter()
            .enumerate()
            .position(|(idx, d)| !used[idx] && d.size == dim_size)
        {
            used[pos] = true;
            var_dims.push(existing_phony[pos].clone());
        } else {
            let dim = NcDimension {
                name: next_available_phony_name(next_id, existing_names),
                size: dim_size,
                is_unlimited: false,
            };
            existing_phony.push(dim.clone());
            used.push(true);
            var_dims.push(dim);
        }
    }
    mark_unlimited_from_dataspace(ds, &mut var_dims, existing_phony);
    var_dims
}

fn assign_phony_dims_sort(
    ds: &hdf5_reader::Dataset,
    by_size: &HashMap<u64, Vec<NcDimension>>,
    created_phony: &mut [NcDimension],
) -> Result<Vec<NcDimension>> {
    let shape = ds.shape();
    let mut var_dims = Vec::with_capacity(shape.len());
    let mut next_per_size: HashMap<u64, usize> = HashMap::new();
    for &dim_size in shape {
        let idx = next_per_size.entry(dim_size).or_insert(0);
        let dim = by_size
            .get(&dim_size)
            .and_then(|pool| pool.get(*idx))
            .ok_or_else(|| {
                Error::InvalidData(format!(
                    "missing sorted phony dimension for dataset '{}' axis size {dim_size}",
                    ds.name()
                ))
            })?;
        var_dims.push(dim.clone());
        *idx += 1;
    }
    mark_unlimited_from_dataspace(ds, &mut var_dims, created_phony);
    Ok(var_dims)
}

fn mark_unlimited_from_dataspace(
    ds: &hdf5_reader::Dataset,
    var_dims: &mut [NcDimension],
    created_phony: &mut [NcDimension],
) {
    if let Some(max_dims) = ds.max_dims() {
        for (i, md) in max_dims.iter().enumerate() {
            if *md == u64::MAX && i < var_dims.len() {
                var_dims[i].is_unlimited = true;
                if let Some(entry) = created_phony
                    .iter_mut()
                    .find(|d| d.name == var_dims[i].name)
                {
                    entry.is_unlimited = true;
                }
            }
        }
    }
}

pub(crate) struct ExtractedGroupVariables {
    pub(crate) variables: Vec<NcVariable>,
    pub(crate) storage_meta: Vec<(String, NcVariableStorageMeta)>,
    pub(crate) phony_dimensions: Vec<NcDimension>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass scanned variable extraction reuses cached scale flags and dim addresses"
)]
pub(crate) fn extract_scanned_variables_and_storage(
    scanned: &[super::groups::ScannedDataset],
    group: &Group,
    dimensions: &[NcDimension],
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
    phony_dims: Option<PhonyDimsMode>,
    include_var_attrs: bool,
) -> Result<ExtractedGroupVariables> {
    let strict = metadata_mode == crate::NcMetadataMode::Strict;
    let existing_names: HashSet<String> = dimensions.iter().map(|d| d.name.clone()).collect();
    let (mut created_phony, sorted_pool) = match phony_dims {
        Some(PhonyDimsMode::Sort) => {
            let datasets: Vec<hdf5_reader::Dataset> =
                scanned.iter().map(|sd| sd.dataset.clone()).collect();
            build_sorted_phony_dims(
                &datasets,
                group,
                dim_addr_map,
                dim_id_map,
                &existing_names,
                strict,
            )?
        }
        _ => (Vec::new(), HashMap::new()),
    };
    let mut next_phony_id = 0usize;
    let mut variables = Vec::with_capacity(scanned.len());
    let mut storage_meta = Vec::with_capacity(scanned.len());

    for sd in scanned {
        let is_dim_scale = if !sd.is_scale && strict && sd.class_attr_err {
            dimensions::is_dimension_scale_checked(&sd.dataset, true)?
        } else {
            sd.is_scale
        };
        let is_dim_only = if is_dim_scale {
            if strict && sd.name_attr_err {
                is_dimension_only_scale_known_scale(&sd.dataset, true)?
            } else {
                sd.is_dim_only_scale
            }
        } else {
            false
        };
        if let Some(variable) = extract_variable_with_cached_flags(
            &sd.dataset,
            group,
            dimensions,
            dim_addr_map,
            dim_id_map,
            metadata_mode,
            strip_non_coord_prefix,
            phony_dims,
            &sorted_pool,
            &existing_names,
            &mut created_phony,
            &mut next_phony_id,
            is_dim_scale,
            is_dim_only,
            sd.dim_addrs.as_deref(),
            include_var_attrs,
        )? {
            storage_meta.push((
                variable.name.clone(),
                extract_dataset_storage_meta(&sd.dataset),
            ));
            variables.push(variable);
        }
    }

    Ok(ExtractedGroupVariables {
        variables,
        storage_meta,
        phony_dimensions: created_phony,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass variable extraction carries inherited scopes, phony_dims policy, and storage metadata"
)]
pub(crate) fn extract_variables_and_storage(
    datasets: &[hdf5_reader::Dataset],
    group: &Group,
    dimensions: &[NcDimension],
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
    phony_dims: Option<PhonyDimsMode>,
) -> Result<ExtractedGroupVariables> {
    let strict = metadata_mode == crate::NcMetadataMode::Strict;
    let existing_names: HashSet<String> = dimensions.iter().map(|d| d.name.clone()).collect();
    let (mut created_phony, sorted_pool) = match phony_dims {
        Some(PhonyDimsMode::Sort) => build_sorted_phony_dims(
            datasets,
            group,
            dim_addr_map,
            dim_id_map,
            &existing_names,
            strict,
        )?,
        _ => (Vec::new(), HashMap::new()),
    };
    let mut next_phony_id = 0usize;
    let mut variables = Vec::with_capacity(datasets.len());
    let mut storage_meta = Vec::with_capacity(datasets.len());

    for ds in datasets {
        if let Some(variable) = extract_variable_with_options(
            ds,
            group,
            dimensions,
            dim_addr_map,
            dim_id_map,
            metadata_mode,
            strip_non_coord_prefix,
            phony_dims,
            &sorted_pool,
            &existing_names,
            &mut created_phony,
            &mut next_phony_id,
        )? {
            storage_meta.push((variable.name.clone(), extract_dataset_storage_meta(ds)));
            variables.push(variable);
        }
    }

    Ok(ExtractedGroupVariables {
        variables,
        storage_meta,
        phony_dimensions: created_phony,
    })
}

pub(crate) fn extract_variables_from_datasets_with_options(
    datasets: &[hdf5_reader::Dataset],
    group: &Group,
    dimensions: &[NcDimension],
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
) -> Result<Vec<NcVariable>> {
    Ok(extract_variables_and_storage(
        datasets,
        group,
        dimensions,
        dim_addr_map,
        dim_id_map,
        metadata_mode,
        strip_non_coord_prefix,
        None,
    )?
    .variables)
}

pub fn extract_variable(
    ds: &hdf5_reader::Dataset,
    group: &Group,
    dimensions: &[NcDimension],
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Option<NcVariable>> {
    let mut created_phony = Vec::new();
    let mut next_phony_id = 0usize;
    let existing_names = HashSet::new();
    extract_variable_with_options(
        ds,
        group,
        dimensions,
        dim_addr_map,
        dim_id_map,
        metadata_mode,
        true,
        None,
        &HashMap::new(),
        &existing_names,
        &mut created_phony,
        &mut next_phony_id,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper carries dimension scopes, phony_dims pools, and naming flags"
)]
fn extract_variable_with_options(
    ds: &hdf5_reader::Dataset,
    group: &Group,
    dimensions: &[NcDimension],
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
    phony_dims: Option<PhonyDimsMode>,
    sorted_phony_pool: &HashMap<u64, Vec<NcDimension>>,
    existing_names: &HashSet<String>,
    created_phony: &mut Vec<NcDimension>,
    next_phony_id: &mut usize,
) -> Result<Option<NcVariable>> {
    let strict = metadata_mode == crate::NcMetadataMode::Strict;
    let is_dim_scale = dimensions::is_dimension_scale_checked(ds, strict)?;
    let is_dim_only = if is_dim_scale {
        is_dimension_only_scale_known_scale(ds, strict)?
    } else {
        false
    };
    extract_variable_with_cached_flags(
        ds,
        group,
        dimensions,
        dim_addr_map,
        dim_id_map,
        metadata_mode,
        strip_non_coord_prefix,
        phony_dims,
        sorted_phony_pool,
        existing_names,
        created_phony,
        next_phony_id,
        is_dim_scale,
        is_dim_only,
        None,
        true,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper carries dimension scopes, cached scan flags, phony_dims pools, and lazy attribute flag"
)]
fn extract_variable_with_cached_flags(
    ds: &hdf5_reader::Dataset,
    group: &Group,
    dimensions: &[NcDimension],
    dim_addr_map: &HashMap<u64, NcDimension>,
    dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
    phony_dims: Option<PhonyDimsMode>,
    sorted_phony_pool: &HashMap<u64, Vec<NcDimension>>,
    existing_names: &HashSet<String>,
    created_phony: &mut Vec<NcDimension>,
    next_phony_id: &mut usize,
    is_dim_scale: bool,
    is_dim_only: bool,
    cached_dim_addrs: Option<&[u64]>,
    include_var_attrs: bool,
) -> Result<Option<NcVariable>> {
    let strict = metadata_mode == crate::NcMetadataMode::Strict;

    if is_dim_scale && is_dim_only {
        return Ok(None);
    }

    let nc_type = match hdf5_to_nc_type(ds.dtype()) {
        Ok(t) => t,
        Err(err) if strict => {
            return Err(Error::InvalidData(format!(
                "dataset '{}' uses unsupported NetCDF-4 type: {err}",
                ds.name()
            )))
        }
        Err(_) => return Ok(None),
    };

    let var_dims = if is_dim_scale && ds.ndim() > 1 {
        match resolve_multidimensional_coordinate_dimensions(ds, dim_id_map) {
            Ok(dims) => dims,
            Err(err) if err.is_resource_limit() => return Err(err),
            Err(_) if !strict || phony_dims.is_some() => match phony_dims {
                Some(PhonyDimsMode::Access) => {
                    assign_phony_dims_access(ds, created_phony, existing_names, next_phony_id)
                }
                Some(PhonyDimsMode::Sort) => {
                    assign_phony_dims_sort(ds, sorted_phony_pool, created_phony)?
                }
                None => resolve_variable_dimensions_by_size(ds, dimensions),
            },
            Err(err) => return Err(err),
        }
    } else if is_dim_scale {
        resolve_coordinate_variable_dimensions(ds, dim_addr_map, metadata_mode)?
    } else {
        let is_external = !std::ptr::eq(
            (ds.storage() as *const dyn hdf5_reader::Storage).cast::<()>(),
            (group.storage() as *const dyn hdf5_reader::Storage).cast::<()>(),
        );
        let resolved = match cached_dim_addrs {
            Some(addrs) => map_dim_addrs_to_dimensions(ds, addrs, dim_addr_map, is_external),
            None => resolve_variable_dimensions_from_dimlist(ds, group, dim_addr_map),
        };
        match resolved {
            Ok(dims) => dims,
            Err(err) if err.is_resource_limit() => return Err(err),
            Err(_) if phony_dims == Some(PhonyDimsMode::Access) => {
                assign_phony_dims_access(ds, created_phony, existing_names, next_phony_id)
            }
            Err(_) if phony_dims == Some(PhonyDimsMode::Sort) => {
                assign_phony_dims_sort(ds, sorted_phony_pool, created_phony)?
            }
            Err(_) if metadata_mode == crate::NcMetadataMode::Lossy => {
                resolve_variable_dimensions_by_size(ds, dimensions)
            }
            Err(err) => return Err(err),
        }
    };
    let is_unlimited = var_dims.iter().any(|d| d.is_unlimited);
    let shape = ds.shape();
    let elem_size = u64::try_from(nc_type.size()?)
        .map_err(|_| Error::InvalidData("NetCDF-4 type size exceeds u64 capacity".to_string()))?;
    let (data_size, record_size) = compute_storage_sizes(shape, elem_size, is_unlimited)?;
    let var_attrs = if include_var_attrs {
        attributes::extract_variable_attributes(ds, metadata_mode)?
    } else {
        Vec::new()
    };

    let chunk_shape = ds
        .chunks()
        .map(|dims| dims.into_iter().map(u64::from).collect());

    Ok(Some(NcVariable {
        name: variable_logical_name(ds.name(), is_dim_scale, strip_non_coord_prefix),
        dimensions: var_dims,
        dtype: nc_type,
        attributes: var_attrs,
        data_offset: ds.address(),
        _data_size: data_size,
        is_record_var: is_unlimited,
        record_size,
        chunk_shape,
    }))
}

fn variable_logical_name(
    hdf5_name: &str,
    is_dim_scale: bool,
    strip_non_coord_prefix: bool,
) -> String {
    let leaf = leaf_name(hdf5_name);
    if strip_non_coord_prefix && !is_dim_scale {
        if let Some(stripped) = leaf.strip_prefix(NON_COORD_PREPEND) {
            if !stripped.is_empty() {
                return stripped.to_string();
            }
        }
    }
    leaf.to_string()
}

pub(crate) fn is_dimension_only_scale(ds: &hdf5_reader::Dataset, strict: bool) -> Result<bool> {
    if !dimensions::is_dimension_scale_checked(ds, strict)? {
        return Ok(false);
    }
    is_dimension_only_scale_known_scale(ds, strict)
}

pub(crate) fn is_dimension_only_scale_known_scale(
    ds: &hdf5_reader::Dataset,
    strict: bool,
) -> Result<bool> {
    match ds.attribute_message("NAME") {
        Ok(attr) => match attributes::read_dataset_attr_msg_string_lossless(ds, attr) {
            Ok(value) => Ok(dimensions::is_dimension_without_variable_name(&value)),
            Err(err) if err.is_resource_limit() => Err(err),
            Err(err) if strict => Err(Error::InvalidData(format!(
                "dimension scale '{}' has unreadable NAME attribute: {err}",
                ds.name()
            ))),
            Err(_) => Ok(false),
        },
        Err(err) if err.is_resource_limit() => Err(err.into()),
        Err(_) => Ok(false),
    }
}

pub(crate) fn is_dimension_only_scale_scan(ds: &hdf5_reader::Dataset) -> Result<(bool, bool)> {
    match ds.attribute_message("NAME") {
        Ok(attr) => match attributes::read_dataset_attr_msg_string_lossless(ds, attr) {
            Ok(value) => Ok((
                dimensions::is_dimension_without_variable_name(&value),
                false,
            )),
            Err(err) if err.is_resource_limit() => Err(err),
            Err(_) => Ok((false, true)),
        },
        Err(err) if err.is_resource_limit() => Err(err.into()),
        Err(_) => Ok((false, false)),
    }
}

/// Resolve a coordinate variable with several dimensions, such as `time(time, strlen)`.
///
/// netCDF-C makes any variable named after its first dimension that dimension's scale, and a
/// dimension scale can't carry `DIMENSION_LIST`, so it lists the ids of its dimensions in
/// `_Netcdf4Coordinates` instead.
fn preserve_resource_limit(err: hdf5_reader::error::Error, fallback: String) -> Error {
    if err.is_resource_limit() {
        Error::Hdf5(err)
    } else {
        Error::InvalidData(fallback)
    }
}

fn resolve_multidimensional_coordinate_dimensions(
    ds: &hdf5_reader::Dataset,
    dim_id_map: &HashMap<i64, NcDimension>,
) -> Result<Vec<NcDimension>> {
    let ids = ds
        .attribute_message("_Netcdf4Coordinates")
        .and_then(attributes::read_attr_msg_1d::<i32>)
        .map_err(|err| {
            let msg = format!(
                "coordinate variable '{}' has no usable _Netcdf4Coordinates: {err}",
                ds.name()
            );
            preserve_resource_limit(err, msg)
        })?;
    if ids.len() != ds.ndim() {
        return Err(Error::InvalidData(format!(
            "coordinate variable '{}' has {} dimensions but _Netcdf4Coordinates lists {}",
            ds.name(),
            ds.ndim(),
            ids.len()
        )));
    }

    let max_dims = ds.max_dims();
    ids.iter()
        .zip(ds.shape())
        .enumerate()
        .map(|(axis, (&id, &size))| {
            let dim = dim_id_map.get(&i64::from(id)).ok_or_else(|| {
                Error::InvalidData(format!(
                    "coordinate variable '{}' references unknown dimension id {id}",
                    ds.name()
                ))
            })?;
            // The unlimited flag comes from the dataset's own maximum extent; the
            // dimension's file-wide size applies only when both views agree, so
            // `size` and `is_unlimited` can never describe different shapes.
            let is_unlimited = max_dims.and_then(|max_dims| max_dims.get(axis)) == Some(&u64::MAX);
            Ok(NcDimension {
                name: dim.name.clone(),
                size: if is_unlimited && dim.is_unlimited {
                    dim.size
                } else {
                    size
                },
                is_unlimited,
            })
        })
        .collect()
}

fn resolve_coordinate_variable_dimensions(
    ds: &hdf5_reader::Dataset,
    dim_addr_map: &HashMap<u64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
) -> Result<Vec<NcDimension>> {
    if let Some(dim) = dim_addr_map.get(&ds.address()) {
        Ok(vec![dim.clone()])
    } else if metadata_mode == crate::NcMetadataMode::Lossy {
        Ok(vec![NcDimension {
            name: leaf_name(ds.name()).to_string(),
            size: ds.shape().first().copied().unwrap_or(0),
            is_unlimited: ds
                .max_dims()
                .is_some_and(|md| !md.is_empty() && md[0] == u64::MAX),
        }])
    } else {
        Err(Error::InvalidData(format!(
            "coordinate variable '{}' is not registered as a dimension scale",
            ds.name()
        )))
    }
}

/// Resolve variable dimensions via the `DIMENSION_LIST` attribute.
fn resolve_variable_dimensions_from_dimlist(
    ds: &hdf5_reader::Dataset,
    group: &Group,
    dim_addr_map: &HashMap<u64, NcDimension>,
) -> Result<Vec<NcDimension>> {
    let dim_addrs = resolve_dimension_scale_addresses(ds, group)?;
    let is_external = !std::ptr::eq(
        (ds.storage() as *const dyn hdf5_reader::Storage).cast::<()>(),
        (group.storage() as *const dyn hdf5_reader::Storage).cast::<()>(),
    );
    map_dim_addrs_to_dimensions(ds, &dim_addrs, dim_addr_map, is_external)
}

fn map_dim_addrs_to_dimensions(
    ds: &hdf5_reader::Dataset,
    dim_addrs: &[u64],
    dim_addr_map: &HashMap<u64, NcDimension>,
    is_external: bool,
) -> Result<Vec<NcDimension>> {
    let mut var_dims = Vec::with_capacity(dim_addrs.len());
    let ds_shape = ds.shape();
    for (idx, &dim_addr) in dim_addrs.iter().enumerate() {
        if let Some(dim) = dim_addr_map.get(&dim_addr) {
            var_dims.push(dim.clone());
        } else if is_external {
            let size = ds_shape.get(idx).copied().unwrap_or(0);
            var_dims.push(NcDimension {
                name: format!("__ext_dim_{idx}"),
                size,
                is_unlimited: false,
            });
        } else {
            return Err(Error::InvalidData(format!(
                "dataset '{}' references unknown dimension scale address {dim_addr:#x}",
                ds.name()
            )));
        }
    }

    // The shared dimension supplies the logical extent, including unwritten
    // records of shorter variables. Its HDF5 dataset retains the physical extent.
    if let Some(max_dims) = ds.max_dims() {
        for (i, md) in max_dims.iter().enumerate() {
            if *md == u64::MAX && i < var_dims.len() {
                var_dims[i].is_unlimited = true;
            }
        }
    }

    Ok(var_dims)
}

pub(crate) fn resolve_dimension_scale_addresses(
    ds: &hdf5_reader::Dataset,
    group: &Group,
) -> Result<Vec<u64>> {
    // A rank-0 variable has no dimensions to reference.
    let ndim = ds.ndim();
    if ndim == 0 {
        return Ok(Vec::new());
    }

    let attr = ds.attribute_message("DIMENSION_LIST").map_err(|err| {
        preserve_resource_limit(
            err,
            format!(
                "dataset '{}' is missing required DIMENSION_LIST metadata",
                ds.name()
            ),
        )
    })?;
    let raw_data = &attr.raw_data;
    let offset_size = group.offset_size();

    if raw_data.is_empty() {
        return Err(Error::InvalidData(format!(
            "dataset '{}' has empty DIMENSION_LIST metadata",
            ds.name()
        )));
    }

    let entry_size = 4 + usize::from(offset_size) + 4;
    if raw_data.len() < ndim * entry_size {
        return Err(Error::InvalidData(format!(
            "dataset '{}' has truncated DIMENSION_LIST metadata",
            ds.name()
        )));
    }

    let mut dim_addrs = Vec::with_capacity(ndim);

    for entry in raw_data.chunks_exact(entry_size).take(ndim) {
        let heap_data = ds
            .resolve_vlen_reference_metadata_bytes(entry, usize::from(offset_size))
            .map_err(|err| {
                let msg = format!(
                    "dataset '{}' has unreadable DIMENSION_LIST heap object: {err}",
                    ds.name()
                );
                preserve_resource_limit(err, msg)
            })?;

        let refs = hdf5_reader::reference::read_object_references(&heap_data, offset_size)
            .map_err(|err| {
                let msg = format!(
                    "dataset '{}' has invalid DIMENSION_LIST references: {err}",
                    ds.name()
                );
                preserve_resource_limit(err, msg)
            })?;

        if refs.is_empty() {
            return Err(Error::InvalidData(format!(
                "dataset '{}' has empty DIMENSION_LIST references",
                ds.name()
            )));
        }

        dim_addrs.push(refs[0]);
    }

    Ok(dim_addrs)
}

fn compute_storage_sizes(shape: &[u64], elem_size: u64, is_unlimited: bool) -> Result<(u64, u64)> {
    let total_elements =
        crate::types::checked_shape_elements(shape, "NetCDF-4 variable element count")?;
    let data_size = crate::types::checked_mul_u64(
        total_elements,
        elem_size,
        "NetCDF-4 variable size in bytes",
    )?;

    let record_elements = if is_unlimited && shape.len() > 1 {
        crate::types::checked_shape_elements(&shape[1..], "NetCDF-4 record element count")?
    } else {
        1
    };
    let record_size =
        crate::types::checked_mul_u64(record_elements, elem_size, "NetCDF-4 record size in bytes")?;

    Ok((data_size, record_size))
}

/// Resolve dimensions for a variable by matching its shape against the
/// group's dimensions. Falls back to anonymous dimensions from the shape.
fn resolve_variable_dimensions_by_size(
    ds: &hdf5_reader::Dataset,
    dimensions: &[NcDimension],
) -> Vec<NcDimension> {
    let shape = ds.shape();

    // Try to match dimensions by size (simple heuristic when DIMENSION_LIST
    // isn't available or parseable). This matches dims in order.
    let mut var_dims = Vec::with_capacity(shape.len());
    let mut used = vec![false; dimensions.len()];

    for &dim_size in shape {
        let mut matched = false;
        for (i, dim) in dimensions.iter().enumerate() {
            if !used[i] && dim.size == dim_size {
                var_dims.push(dim.clone());
                used[i] = true;
                matched = true;
                break;
            }
        }
        if !matched {
            // An anonymous dimension named by its size (netCDF-C's phony dimensions); a second
            // axis of the same size in this variable gets its own name, so a 3 x 3 dataset has
            // two distinct axes.
            let base = format!("dim_{}", dim_size);
            let mut name = base.clone();
            let mut k = 2;
            while var_dims.iter().any(|d: &NcDimension| d.name == name) {
                name = format!("{base}_{k}");
                k += 1;
            }
            var_dims.push(NcDimension {
                name,
                size: dim_size,
                is_unlimited: false,
            });
        }
    }

    // Check if any matched dimension is unlimited and update dataspace info
    if let Some(max_dims) = ds.max_dims() {
        for (i, md) in max_dims.iter().enumerate() {
            if *md == u64::MAX && i < var_dims.len() {
                var_dims[i].is_unlimited = true;
            }
        }
    }

    var_dims
}

#[cfg(test)]
mod tests {
    use super::compute_storage_sizes;

    #[test]
    fn compute_storage_sizes_detects_overflow() {
        let err = compute_storage_sizes(&[u64::MAX, 2], 8, false).unwrap_err();
        assert!(matches!(err, crate::Error::InvalidData(_)));
    }

    #[test]
    fn compute_storage_sizes_record_dims() {
        let (data_size, record_size) = compute_storage_sizes(&[10, 3, 4], 4, true).unwrap();
        assert_eq!(data_size, 480);
        assert_eq!(record_size, 48);
    }

    #[test]
    fn non_coord_prefix_strips_only_for_non_scale_nc4_datasets() {
        assert_eq!(
            super::variable_logical_name("/_nc4_non_coord_time", false, true),
            "time"
        );
        assert_eq!(
            super::variable_logical_name("/sub/_nc4_non_coord_nv", false, true),
            "nv"
        );
        assert_eq!(
            super::variable_logical_name("/sub/_nc4_non_coord_nv", true, true),
            "_nc4_non_coord_nv"
        );
        assert_eq!(
            super::variable_logical_name("/_nc4_non_coord_raw", false, false),
            "_nc4_non_coord_raw"
        );
        assert_eq!(
            super::variable_logical_name("/_nc4_non_coord_", false, true),
            "_nc4_non_coord_"
        );
    }

    #[test]
    fn phony_dim_names_skip_existing_real_dimensions() {
        let mut existing = std::collections::HashSet::new();
        existing.insert("phony_dim_0".to_string());
        existing.insert("phony_dim_2".to_string());
        let mut next_id = 0usize;
        assert_eq!(
            super::next_available_phony_name(&mut next_id, &existing),
            "phony_dim_1"
        );
        assert_eq!(
            super::next_available_phony_name(&mut next_id, &existing),
            "phony_dim_3"
        );
    }
}
