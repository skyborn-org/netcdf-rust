//! Map HDF5 groups to NetCDF-4 groups.
//!
//! Each HDF5 group becomes an `NcGroup`. The root group is special: it may
//! contain `_NCProperties` and other internal attributes that should be filtered.
//! Sub-groups are traversed recursively.

use std::collections::{HashMap, HashSet};

use hdf5_reader::Hdf5File;

use crate::error::{Error, Result};
use crate::types::{NcDimension, NcGroup, NcVariableStorageMeta, PhonyDimsMode};

use super::attributes;
use super::dimensions;
use super::variables;
use super::{leaf_name, normalize_group_path};

fn visible_dimensions(
    local_dimensions: &[NcDimension],
    inherited_dimensions: &[NcDimension],
) -> Vec<NcDimension> {
    let mut visible_dimensions = local_dimensions.to_vec();
    visible_dimensions.extend(
        inherited_dimensions
            .iter()
            .filter(|dim| {
                !local_dimensions
                    .iter()
                    .any(|local_dim| local_dim.name == dim.name)
            })
            .cloned(),
    );
    visible_dimensions
}

fn visible_dim_addr_map(
    local_dim_addr_map: HashMap<u64, NcDimension>,
    inherited_dim_addr_map: &HashMap<u64, NcDimension>,
) -> HashMap<u64, NcDimension> {
    let mut visible_dim_addr_map = inherited_dim_addr_map.clone();
    visible_dim_addr_map.extend(local_dim_addr_map);
    visible_dim_addr_map
}

pub(crate) const MAX_GROUP_DEPTH: usize = 64;

pub(crate) type DimensionExtents = HashMap<usize, HashMap<u64, u64>>;

pub(crate) fn storage_id(group: &hdf5_reader::group::Group) -> usize {
    std::ptr::from_ref(group.storage()) as *const () as usize
}

pub(crate) struct ScannedDataset {
    pub(crate) dataset: hdf5_reader::Dataset,
    pub(crate) is_scale: bool,
    pub(crate) class_attr_err: bool,
    pub(crate) is_dim_only_scale: bool,
    pub(crate) name_attr_err: bool,
    pub(crate) dim_addrs: Option<Vec<u64>>,
}

pub(crate) struct ScannedGroup {
    pub(crate) name: String,
    pub(crate) hdf5_group: hdf5_reader::group::Group,
    pub(crate) datasets: Vec<ScannedDataset>,
    pub(crate) children: Vec<ScannedGroup>,
}

pub(crate) struct FileMetadataScan {
    pub(crate) extents: DimensionExtents,
    pub(crate) has_dimension_scale: bool,
    pub(crate) non_coord_paths: HashMap<String, String>,
    pub(crate) dim_only_scale_paths: HashSet<String>,
    pub(crate) committed_types_by_group: HashMap<String, Vec<(String, crate::types::NcType)>>,
    pub(crate) root: ScannedGroup,
}

/// Traverse the HDF5 group tree once, collecting unlimited-dimension extents,
/// dimension-scale presence, `_nc4_non_coord_` dataset mappings, committed
/// datatypes, and member snapshots so building the full `NcGroup` tree performs
/// zero extra walks.
pub(crate) fn scan_file_metadata(hdf5: &Hdf5File) -> Result<FileMetadataScan> {
    let root_group = hdf5.root_group()?;
    let mut extents = HashMap::new();
    let mut has_dimension_scale = false;
    let mut non_coord_paths = HashMap::new();
    let mut dim_only_scale_paths = HashSet::new();
    let mut committed_types_by_group = HashMap::new();
    let mut extents_visited = HashSet::new();
    let root = scan_group(
        root_group,
        "/".to_string(),
        "",
        &HashMap::new(),
        &mut extents,
        &mut extents_visited,
        &mut has_dimension_scale,
        &mut non_coord_paths,
        &mut dim_only_scale_paths,
        &mut committed_types_by_group,
        0,
    )?;
    Ok(FileMetadataScan {
        extents,
        has_dimension_scale,
        non_coord_paths,
        dim_only_scale_paths,
        committed_types_by_group,
        root,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass scan collects extents, scale flags, committed types, and path caches together"
)]
fn scan_group(
    group: hdf5_reader::group::Group,
    name: String,
    group_prefix: &str,
    inherited_ids: &HashMap<i64, u64>,
    extents: &mut DimensionExtents,
    extents_visited: &mut HashSet<(usize, u64)>,
    has_dimension_scale: &mut bool,
    non_coord_paths: &mut HashMap<String, String>,
    dim_only_scale_paths: &mut HashSet<String>,
    committed_types_by_group: &mut HashMap<String, Vec<(String, crate::types::NcType)>>,
    depth: usize,
) -> Result<ScannedGroup> {
    if depth > MAX_GROUP_DEPTH {
        return Err(Error::InvalidData("NetCDF group nesting exceeds 64".into()));
    }
    let (hdf5_children, datasets, committed_h5) = group.members_and_committed_datatypes()?;
    if !committed_h5.is_empty() {
        let mut converted = Vec::with_capacity(committed_h5.len());
        for (tname, h5_dt) in committed_h5 {
            if let Ok(nc_dt) = super::types::hdf5_to_nc_type(&h5_dt) {
                converted.push((tname, nc_dt));
            }
        }
        if !converted.is_empty() {
            committed_types_by_group.insert(group_prefix.to_string(), converted);
        }
    }
    let sid = storage_id(&group);
    let record_extents = extents_visited.insert((sid, group.address()));
    let mut ids = if record_extents {
        inherited_ids.clone()
    } else {
        HashMap::new()
    };

    let mut scanned_datasets = Vec::with_capacity(datasets.len());
    for dataset in datasets {
        let (is_scale, class_attr_err) = dimensions::is_dimension_scale_scan(&dataset)?;
        let mut is_dim_only_scale = false;
        let mut name_attr_err = false;
        if is_scale {
            *has_dimension_scale = true;
            if record_extents {
                if let Ok(id) = dataset
                    .attribute_message("_Netcdf4Dimid")
                    .and_then(attributes::read_attr_msg_scalar::<i32>)
                {
                    ids.insert(i64::from(id), dataset.address());
                }
            }
            let (dim_only, name_err) = variables::is_dimension_only_scale_scan(&dataset)?;
            is_dim_only_scale = dim_only;
            name_attr_err = name_err;
        }
        let raw_leaf = leaf_name(dataset.name());
        let physical = if group_prefix.is_empty() {
            raw_leaf.to_string()
        } else {
            format!("{group_prefix}/{raw_leaf}")
        };
        if !is_scale {
            if let Some(stripped) = raw_leaf.strip_prefix(variables::NON_COORD_PREPEND) {
                if !stripped.is_empty() {
                    let logical = if group_prefix.is_empty() {
                        stripped.to_string()
                    } else {
                        format!("{group_prefix}/{stripped}")
                    };
                    non_coord_paths.insert(logical, physical);
                }
            }
        } else if is_dim_only_scale {
            dim_only_scale_paths.insert(physical);
        }
        scanned_datasets.push(ScannedDataset {
            dataset,
            is_scale,
            class_attr_err,
            is_dim_only_scale,
            name_attr_err,
            dim_addrs: None,
        });
    }

    if record_extents {
        for sd in &mut scanned_datasets {
            let Some(max_dims) = sd.dataset.max_dims() else {
                continue;
            };
            if !max_dims.contains(&u64::MAX) {
                continue;
            }
            let addresses = if sd.is_scale {
                if sd.dataset.ndim() == 1 {
                    vec![sd.dataset.address()]
                } else {
                    let coordinates = match sd
                        .dataset
                        .attribute_message("_Netcdf4Coordinates")
                        .and_then(attributes::read_attr_msg_1d::<i32>)
                    {
                        Ok(coords) => coords,
                        Err(err) if err.is_resource_limit() => return Err(err.into()),
                        Err(_) => continue,
                    };
                    let Some(addresses) = coordinates
                        .iter()
                        .map(|id| ids.get(&i64::from(*id)).copied())
                        .collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    addresses
                }
            } else {
                match variables::resolve_dimension_scale_addresses(&sd.dataset, &group) {
                    Ok(addresses) => {
                        sd.dim_addrs = Some(addresses.clone());
                        addresses
                    }
                    Err(err) if err.is_resource_limit() => return Err(err),
                    Err(_) => continue,
                }
            };
            for ((address, &extent), &max_dim) in
                addresses.iter().zip(sd.dataset.shape()).zip(max_dims)
            {
                if max_dim == u64::MAX {
                    let current = extents.entry(sid).or_default().entry(*address).or_default();
                    *current = (*current).max(extent);
                }
            }
        }
    }

    let mut children = Vec::with_capacity(hdf5_children.len());
    for child in hdf5_children {
        let child_name = leaf_name(child.name()).to_string();
        let child_prefix = if group_prefix.is_empty() {
            child_name.clone()
        } else {
            format!("{group_prefix}/{child_name}")
        };
        let child_inherited = if record_extents && storage_id(&child) == sid {
            &ids
        } else {
            &HashMap::new()
        };
        children.push(scan_group(
            child,
            child_name,
            &child_prefix,
            child_inherited,
            extents,
            extents_visited,
            has_dimension_scale,
            non_coord_paths,
            dim_only_scale_paths,
            committed_types_by_group,
            depth + 1,
        )?);
    }

    Ok(ScannedGroup {
        name,
        hdf5_group: group,
        datasets: scanned_datasets,
        children,
    })
}

pub(crate) fn build_root_group_from_scan_with_options(
    scan: &ScannedGroup,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
    extents: &DimensionExtents,
    phony_dims: Option<PhonyDimsMode>,
    include_var_attrs: bool,
) -> Result<(NcGroup, HashMap<String, NcVariableStorageMeta>)> {
    let mut storage_by_path = HashMap::new();
    let root = build_scanned_group_recursive(
        scan,
        "",
        &[],
        &HashMap::new(),
        &HashMap::new(),
        metadata_mode,
        strip_non_coord_prefix,
        extents,
        phony_dims,
        include_var_attrs,
        &mut storage_by_path,
    )?;
    Ok((root, storage_by_path))
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass tree builder carries inherited scopes, phony_dims policy, lazy attribute toggle, and storage metadata accumulator"
)]
fn build_scanned_group_recursive(
    scanned: &ScannedGroup,
    group_prefix: &str,
    inherited_dimensions: &[NcDimension],
    inherited_dim_addr_map: &HashMap<u64, NcDimension>,
    inherited_dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
    extents: &DimensionExtents,
    phony_dims: Option<PhonyDimsMode>,
    include_var_attrs: bool,
    storage_by_path: &mut HashMap<String, NcVariableStorageMeta>,
) -> Result<NcGroup> {
    let index = dimensions::index_dimensions_from_scanned(
        &scanned.datasets,
        metadata_mode,
        extents
            .get(&storage_id(&scanned.hdf5_group))
            .unwrap_or(&HashMap::new()),
    )?;
    let visible_dimensions = visible_dimensions(&index.dimensions, inherited_dimensions);
    let visible_dim_addr_map = visible_dim_addr_map(index.by_address, inherited_dim_addr_map);
    let mut visible_dim_id_map = inherited_dim_id_map.clone();
    visible_dim_id_map.extend(index.by_id);

    let extracted = variables::extract_scanned_variables_and_storage(
        &scanned.datasets,
        &scanned.hdf5_group,
        &visible_dimensions,
        &visible_dim_addr_map,
        &visible_dim_id_map,
        metadata_mode,
        strip_non_coord_prefix,
        phony_dims,
        include_var_attrs,
    )?;
    for (vname, meta) in extracted.storage_meta {
        let key = if group_prefix.is_empty() {
            vname
        } else {
            format!("{group_prefix}/{vname}")
        };
        storage_by_path.insert(key, meta);
    }
    let mut local_dimensions = index.dimensions;
    local_dimensions.extend(extracted.phony_dimensions);
    let nc_attributes = attributes::extract_group_attributes(&scanned.hdf5_group, metadata_mode)?;

    let mut child_groups = Vec::with_capacity(scanned.children.len());
    for child in &scanned.children {
        let child_prefix = if group_prefix.is_empty() {
            child.name.clone()
        } else {
            format!("{group_prefix}/{}", child.name)
        };
        child_groups.push(build_scanned_group_recursive(
            child,
            &child_prefix,
            &visible_dimensions,
            &visible_dim_addr_map,
            &visible_dim_id_map,
            metadata_mode,
            strip_non_coord_prefix,
            extents,
            phony_dims,
            include_var_attrs,
            storage_by_path,
        )?);
    }

    Ok(NcGroup {
        name: scanned.name.clone(),
        dimensions: local_dimensions,
        variables: extracted.variables,
        attributes: nc_attributes,
        groups: child_groups,
    })
}

/// Extents are indexed by scale address, so a child dimension that shadows an
/// ancestor's name remains independent. Descendant variables can extend an
/// ancestor dimension before any group's metadata is exposed.
pub(crate) fn collect_dimension_extents(hdf5: &Hdf5File) -> Result<DimensionExtents> {
    Ok(scan_file_metadata(hdf5)?.extents)
}

/// Build the root NcGroup from an HDF5 file.
pub fn build_root_group(hdf5: &Hdf5File, metadata_mode: crate::NcMetadataMode) -> Result<NcGroup> {
    build_group_at_path(hdf5, "/", metadata_mode, true)
}

/// Build only the root group's local metadata.
pub fn build_root_group_metadata(
    hdf5: &Hdf5File,
    metadata_mode: crate::NcMetadataMode,
) -> Result<NcGroup> {
    build_group_at_path(hdf5, "/", metadata_mode, false)
}

/// Build metadata for a group path.
pub fn build_group_at_path(
    hdf5: &Hdf5File,
    path: &str,
    metadata_mode: crate::NcMetadataMode,
    recursive: bool,
) -> Result<NcGroup> {
    let extents = collect_dimension_extents(hdf5)?;
    let strip_non_coord_prefix = !super::is_plain_hdf5(hdf5);
    build_group_at_path_with_extents(
        hdf5,
        path,
        metadata_mode,
        recursive,
        strip_non_coord_prefix,
        &extents,
    )
}

pub(crate) fn build_group_at_path_with_extents(
    hdf5: &Hdf5File,
    path: &str,
    metadata_mode: crate::NcMetadataMode,
    recursive: bool,
    strip_non_coord_prefix: bool,
    extents: &DimensionExtents,
) -> Result<NcGroup> {
    let normalized = normalize_group_path(path);
    let root = hdf5.root_group()?;
    let mut group = root;
    let mut inherited_dimensions = Vec::new();
    let mut inherited_dim_addr_map = HashMap::new();
    let mut inherited_dim_id_map = HashMap::new();

    for component in normalized.split('/').filter(|part| !part.is_empty()) {
        let datasets = group.datasets()?;
        let index = dimensions::index_dimensions_with_extents(
            &datasets,
            metadata_mode,
            extents.get(&storage_id(&group)).unwrap_or(&HashMap::new()),
        )?;
        inherited_dimensions = visible_dimensions(&index.dimensions, &inherited_dimensions);
        inherited_dim_addr_map = visible_dim_addr_map(index.by_address, &inherited_dim_addr_map);
        inherited_dim_id_map.extend(index.by_id);
        group = group
            .group(component)
            .map_err(|_| Error::GroupNotFound(path.to_string()))?;
    }

    let group_name = if normalized.is_empty() {
        "/".to_string()
    } else {
        leaf_name(group.name()).to_string()
    };

    if recursive {
        build_group_recursive(
            &group,
            &group_name,
            &inherited_dimensions,
            &inherited_dim_addr_map,
            &inherited_dim_id_map,
            metadata_mode,
            strip_non_coord_prefix,
            extents,
        )
    } else {
        build_group_metadata(
            &group,
            &group_name,
            &inherited_dimensions,
            &inherited_dim_addr_map,
            &inherited_dim_id_map,
            metadata_mode,
            strip_non_coord_prefix,
            extents,
        )
    }
}

/// Recursively build an NcGroup from an HDF5 Group.
#[expect(
    clippy::too_many_arguments,
    reason = "internal recursion carries inherited dimension scopes and open-mode flags"
)]
fn build_group_recursive(
    hdf5_group: &hdf5_reader::group::Group,
    name: &str,
    inherited_dimensions: &[NcDimension],
    inherited_dim_addr_map: &HashMap<u64, NcDimension>,
    inherited_dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
    extents: &DimensionExtents,
) -> Result<NcGroup> {
    let (hdf5_children, datasets) = hdf5_group.members()?;

    // Extract dimensions declared locally in this group, then combine them
    // with dimensions inherited from ancestor groups for lookups and variable
    // reconstruction.
    let index = dimensions::index_dimensions_with_extents(
        &datasets,
        metadata_mode,
        extents
            .get(&storage_id(hdf5_group))
            .unwrap_or(&HashMap::new()),
    )?;
    let visible_dimensions = visible_dimensions(&index.dimensions, inherited_dimensions);
    let visible_dim_addr_map = visible_dim_addr_map(index.by_address, inherited_dim_addr_map);
    let mut visible_dim_id_map = inherited_dim_id_map.clone();
    visible_dim_id_map.extend(index.by_id);

    // Extract variables (non-dimension-scale datasets).
    let variables = variables::extract_variables_from_datasets_with_options(
        &datasets,
        hdf5_group,
        &visible_dimensions,
        &visible_dim_addr_map,
        &visible_dim_id_map,
        metadata_mode,
        strip_non_coord_prefix,
    )?;

    // Extract group-level attributes, filtering internal NetCDF-4 attributes.
    let nc_attributes = attributes::extract_group_attributes(hdf5_group, metadata_mode)?;

    // Recurse into child groups.
    let mut child_groups = Vec::new();
    for child in &hdf5_children {
        let child_name = leaf_name(child.name()).to_string();
        let nc_child = build_group_recursive(
            child,
            &child_name,
            &visible_dimensions,
            &visible_dim_addr_map,
            &visible_dim_id_map,
            metadata_mode,
            strip_non_coord_prefix,
            extents,
        )?;
        child_groups.push(nc_child);
    }

    Ok(NcGroup {
        name: name.to_string(),
        dimensions: index.dimensions,
        variables,
        attributes: nc_attributes,
        groups: child_groups,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper carries inherited dimension scopes and open-mode flags"
)]
fn build_group_metadata(
    hdf5_group: &hdf5_reader::group::Group,
    name: &str,
    inherited_dimensions: &[NcDimension],
    inherited_dim_addr_map: &HashMap<u64, NcDimension>,
    inherited_dim_id_map: &HashMap<i64, NcDimension>,
    metadata_mode: crate::NcMetadataMode,
    strip_non_coord_prefix: bool,
    extents: &DimensionExtents,
) -> Result<NcGroup> {
    let datasets = hdf5_group.datasets()?;
    let index = dimensions::index_dimensions_with_extents(
        &datasets,
        metadata_mode,
        extents
            .get(&storage_id(hdf5_group))
            .unwrap_or(&HashMap::new()),
    )?;
    let visible_dimensions = visible_dimensions(&index.dimensions, inherited_dimensions);
    let visible_dim_addr_map = visible_dim_addr_map(index.by_address, inherited_dim_addr_map);
    let mut visible_dim_id_map = inherited_dim_id_map.clone();
    visible_dim_id_map.extend(index.by_id);
    let variables = variables::extract_variables_from_datasets_with_options(
        &datasets,
        hdf5_group,
        &visible_dimensions,
        &visible_dim_addr_map,
        &visible_dim_id_map,
        metadata_mode,
        strip_non_coord_prefix,
    )?;
    let attributes = attributes::extract_group_attributes(hdf5_group, metadata_mode)?;

    Ok(NcGroup {
        name: name.to_string(),
        dimensions: index.dimensions,
        variables,
        attributes,
        groups: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_dimensions_include_inherited_without_duplicates() {
        let local = vec![NcDimension {
            name: "y".to_string(),
            size: 4,
            is_unlimited: false,
        }];
        let inherited = vec![
            NcDimension {
                name: "x".to_string(),
                size: 3,
                is_unlimited: false,
            },
            NcDimension {
                name: "y".to_string(),
                size: 99,
                is_unlimited: true,
            },
        ];

        let merged = visible_dimensions(&local, &inherited);
        let names: Vec<&str> = merged.iter().map(|dim| dim.name.as_str()).collect();
        assert_eq!(names, vec!["y", "x"]);
        assert_eq!(merged[0].size, 4);
        assert!(!merged[0].is_unlimited);
    }

    #[test]
    fn visible_dim_addr_map_prefers_local_dimensions() {
        let mut inherited = HashMap::new();
        inherited.insert(
            10,
            NcDimension {
                name: "x".to_string(),
                size: 3,
                is_unlimited: false,
            },
        );
        inherited.insert(
            20,
            NcDimension {
                name: "shared".to_string(),
                size: 1,
                is_unlimited: false,
            },
        );

        let mut local = HashMap::new();
        local.insert(
            20,
            NcDimension {
                name: "shared".to_string(),
                size: 2,
                is_unlimited: true,
            },
        );

        let merged = visible_dim_addr_map(local, &inherited);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged.get(&10).unwrap().name, "x");
        assert_eq!(merged.get(&20).unwrap().size, 2);
        assert!(merged.get(&20).unwrap().is_unlimited);
    }
}
