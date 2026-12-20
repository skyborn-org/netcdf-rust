//! Thread-safe `ncid` handle table and pre-indexed group/dimension metadata.
//!
//! Locking discipline:
//! - File opening and metadata tree indexing happen outside the global lock.
//! - The global `RwLock` is held only to insert, remove, or clone an `Arc<OpenFile>`.
//! - Every inquiry and variable read executes lock-free against the cloned `Arc`.

use std::collections::HashMap;
use std::ffi::c_int;
use std::path::Path;
use std::sync::{Arc, LazyLock, RwLock};

use netcdf_core::{NcAttribute, NcDimension, NcGroup, NcVariable};
use netcdf_reader::NcFile;

use crate::constants::{map_reader_error, NC_EBADGRPID, NC_EBADID, NC_ENOMEM};

/// Maximum number of distinct file IDs and group indices packed into one `c_int`.
const MAX_FILE_ID: u16 = 0x7FFF;
const MAX_GROUPS_PER_FILE: usize = 0x1_0000;

/// Pre-indexed metadata for one dimension in an open file.
pub struct DimEntry {
    pub name: String,
    pub size: u64,
    pub is_unlimited: bool,
}

/// Pre-indexed metadata for one group inside an open file.
pub struct GroupEntry {
    /// Path relative to root (`""` for root, `"sub/child"` for nested groups).
    pub path: String,
    pub parent: Option<u16>,
    pub children: Vec<(String, u16)>,
    /// File-wide `dimid` values for dimensions defined directly in this group.
    pub local_dim_ids: Vec<usize>,
    /// Lookup from dimension name to file-wide `dimid` for dimensions defined in this group.
    pub local_dim_by_name: HashMap<String, usize>,
    /// Lookup from variable name to `varid` (index in `group.variables`).
    pub var_by_name: HashMap<String, usize>,
    /// Lookup from attribute name to `attnum` (index in `group.attributes`).
    pub att_by_name: HashMap<String, usize>,
}

/// Thread-safe handle for one opened NetCDF file and its pre-indexed schema.
pub struct OpenFile {
    pub file: NcFile,
    pub dims: Vec<DimEntry>,
    pub groups: Vec<GroupEntry>,
}

impl OpenFile {
    /// Open a NetCDF file and index its group, dimension, variable, and attribute IDs.
    pub fn open(path: &Path) -> Result<Self, c_int> {
        let file = NcFile::open(path).map_err(|e| map_reader_error(&e))?;
        let root = file.root_group().map_err(|e| map_reader_error(&e))?;
        let mut dims = Vec::new();
        let mut groups = Vec::new();
        index_group_tree(root, "", None, &mut dims, &mut groups)?;
        Ok(Self { file, dims, groups })
    }

    /// Navigate to the `NcGroup` backing `group_id`.
    pub fn group_ref(&self, group_id: u16) -> Result<&NcGroup, c_int> {
        let entry = self.groups.get(usize::from(group_id)).ok_or(NC_EBADGRPID)?;
        self.file
            .group(&entry.path)
            .map_err(|e| map_reader_error(&e))
    }

    /// Return the pre-indexed `GroupEntry` for `group_id`.
    pub fn group_entry(&self, group_id: u16) -> Result<&GroupEntry, c_int> {
        self.groups.get(usize::from(group_id)).ok_or(NC_EBADGRPID)
    }

    /// Resolve a dimension name starting in `group_id` and walking ancestor groups.
    pub fn resolve_dim_id(&self, group_id: u16, name: &str) -> Option<usize> {
        let mut current = Some(group_id);
        while let Some(gid) = current {
            let entry = self.groups.get(usize::from(gid))?;
            if let Some(&dim_id) = entry.local_dim_by_name.get(name) {
                return Some(dim_id);
            }
            current = entry.parent;
        }
        None
    }

    /// Return the file-wide `dimid` of the first unlimited dimension visible from `group_id`.
    pub fn first_unlimited_dim_id(&self, group_id: u16) -> Option<usize> {
        let mut current = Some(group_id);
        while let Some(gid) = current {
            let entry = self.groups.get(usize::from(gid))?;
            for &dim_id in &entry.local_dim_ids {
                if self.dims.get(dim_id).is_some_and(|d| d.is_unlimited) {
                    return Some(dim_id);
                }
            }
            current = entry.parent;
        }
        None
    }

    /// Build the full variable path relative to the root group.
    pub fn variable_path(&self, group_id: u16, var_name: &str) -> Result<String, c_int> {
        let entry = self.group_entry(group_id)?;
        if entry.path.is_empty() {
            Ok(var_name.to_owned())
        } else {
            Ok(format!("{}/{var_name}", entry.path))
        }
    }

    /// Return the `(var_meta, full_path)` pair for `(group_id, varid)`.
    pub fn variable_meta(
        &self,
        group_id: u16,
        varid: c_int,
    ) -> Result<(&NcVariable, String), c_int> {
        let var_idx = usize::try_from(varid).map_err(|_| crate::constants::NC_ENOTVAR)?;
        let group = self.group_ref(group_id)?;
        let var = group
            .variables
            .get(var_idx)
            .ok_or(crate::constants::NC_ENOTVAR)?;
        let path = self.variable_path(group_id, &var.name)?;
        Ok((var, path))
    }

    /// Return the attributes slice for `varid` (`NC_GLOBAL` for group attributes).
    pub fn attrs_for(&self, group_id: u16, varid: c_int) -> Result<&[NcAttribute], c_int> {
        let group = self.group_ref(group_id)?;
        if varid == crate::constants::NC_GLOBAL {
            return Ok(&group.attributes);
        }
        let var_idx = usize::try_from(varid).map_err(|_| crate::constants::NC_ENOTVAR)?;
        let var = group
            .variables
            .get(var_idx)
            .ok_or(crate::constants::NC_ENOTVAR)?;
        Ok(&var.attributes)
    }

    /// Find an attribute by name on `varid` (`NC_GLOBAL` for group attributes).
    pub fn find_attr_by_name<'a>(
        &'a self,
        group_id: u16,
        varid: c_int,
        name: &str,
    ) -> Result<(usize, &'a NcAttribute), c_int> {
        if varid == crate::constants::NC_GLOBAL {
            let entry = self.group_entry(group_id)?;
            let idx = *entry
                .att_by_name
                .get(name)
                .ok_or(crate::constants::NC_ENOTATT)?;
            let group = self.group_ref(group_id)?;
            let attr = group
                .attributes
                .get(idx)
                .ok_or(crate::constants::NC_ENOTATT)?;
            return Ok((idx, attr));
        }
        let attrs = self.attrs_for(group_id, varid)?;
        attrs
            .iter()
            .enumerate()
            .find(|(_, a)| a.name == name)
            .ok_or(crate::constants::NC_ENOTATT)
    }

    /// Resolve a variable's dimension slice into file-wide `dimid` values.
    pub fn variable_dim_ids(&self, group_id: u16, var: &NcVariable) -> Result<Vec<usize>, c_int> {
        var.dimensions
            .iter()
            .map(|dim: &NcDimension| {
                self.resolve_dim_id(group_id, &dim.name)
                    .ok_or(crate::constants::NC_EBADDIM)
            })
            .collect()
    }
}

fn index_group_tree(
    group: &NcGroup,
    path: &str,
    parent: Option<u16>,
    dims: &mut Vec<DimEntry>,
    groups: &mut Vec<GroupEntry>,
) -> Result<u16, c_int> {
    if groups.len() >= MAX_GROUPS_PER_FILE {
        return Err(NC_ENOMEM);
    }
    let gid = u16::try_from(groups.len()).map_err(|_| NC_ENOMEM)?;
    let mut local_dim_ids = Vec::with_capacity(group.dimensions.len());
    let mut local_dim_by_name = HashMap::with_capacity(group.dimensions.len());
    for dim in &group.dimensions {
        let dim_id = dims.len();
        dims.push(DimEntry {
            name: dim.name.clone(),
            size: dim.size,
            is_unlimited: dim.is_unlimited,
        });
        local_dim_ids.push(dim_id);
        local_dim_by_name.insert(dim.name.clone(), dim_id);
    }
    let var_by_name = group
        .variables
        .iter()
        .enumerate()
        .map(|(idx, v)| (v.name.clone(), idx))
        .collect();
    let att_by_name = group
        .attributes
        .iter()
        .enumerate()
        .map(|(idx, a)| (a.name.clone(), idx))
        .collect();
    groups.push(GroupEntry {
        path: path.to_owned(),
        parent,
        children: Vec::with_capacity(group.groups.len()),
        local_dim_ids,
        local_dim_by_name,
        var_by_name,
        att_by_name,
    });

    let mut children = Vec::with_capacity(group.groups.len());
    for child in &group.groups {
        let child_path = if path.is_empty() {
            child.name.clone()
        } else {
            format!("{path}/{}", child.name)
        };
        let child_gid = index_group_tree(child, &child_path, Some(gid), dims, groups)?;
        children.push((child.name.clone(), child_gid));
    }
    if let Some(entry) = groups.get_mut(usize::from(gid)) {
        entry.children = children;
    }
    Ok(gid)
}

/// Encode `(file_id, group_id)` into a positive NetCDF `ncid`.
pub fn encode_ncid(file_id: u16, group_id: u16) -> c_int {
    (c_int::from(file_id) << 16) | c_int::from(group_id)
}

/// Decode a positive `ncid` into `(file_id, group_id)`.
pub fn decode_ncid(ncid: c_int) -> Result<(u16, u16), c_int> {
    if ncid <= 0 {
        return Err(NC_EBADID);
    }
    let raw = ncid as u32;
    let file_id = (raw >> 16) as u16;
    let group_id = (raw & 0xFFFF) as u16;
    if file_id == 0 || file_id > MAX_FILE_ID {
        return Err(NC_EBADID);
    }
    Ok((file_id, group_id))
}

struct HandleTable {
    next_file_id: u16,
    files: HashMap<u16, Arc<OpenFile>>,
}

impl HandleTable {
    fn new() -> Self {
        Self {
            next_file_id: 1,
            files: HashMap::new(),
        }
    }

    fn insert(&mut self, file: Arc<OpenFile>) -> Result<c_int, c_int> {
        if self.files.len() >= usize::from(MAX_FILE_ID) {
            return Err(NC_ENOMEM);
        }
        let mut candidate = self.next_file_id;
        loop {
            if !self.files.contains_key(&candidate) {
                self.files.insert(candidate, file);
                self.next_file_id = if candidate == MAX_FILE_ID {
                    1
                } else {
                    candidate + 1
                };
                return Ok(encode_ncid(candidate, 0));
            }
            candidate = if candidate == MAX_FILE_ID {
                1
            } else {
                candidate + 1
            };
        }
    }
}

static HANDLES: LazyLock<RwLock<HandleTable>> = LazyLock::new(|| RwLock::new(HandleTable::new()));

/// Insert an already-opened file into the global table and return its root `ncid`.
pub fn insert_file(open_file: OpenFile) -> Result<c_int, c_int> {
    let mut table = HANDLES.write().unwrap_or_else(|e| e.into_inner());
    table.insert(Arc::new(open_file))
}

/// Clone the `Arc<OpenFile>` and `group_id` for `ncid`, dropping the lock before I/O.
pub fn lookup_handle(ncid: c_int) -> Result<(Arc<OpenFile>, u16), c_int> {
    let (file_id, group_id) = decode_ncid(ncid)?;
    let file = {
        let table = HANDLES.read().unwrap_or_else(|e| e.into_inner());
        table.files.get(&file_id).cloned().ok_or(NC_EBADID)?
    };
    if usize::from(group_id) >= file.groups.len() {
        return Err(NC_EBADGRPID);
    }
    Ok((file, group_id))
}

/// Remove the file identified by a root `ncid`, invalidating all its group IDs.
pub fn remove_file(ncid: c_int) -> Result<(), c_int> {
    let (file_id, group_id) = decode_ncid(ncid)?;
    if group_id != 0 {
        return Err(NC_EBADID);
    }
    let removed = {
        let mut table = HANDLES.write().unwrap_or_else(|e| e.into_inner());
        table.files.remove(&file_id)
    };
    if removed.is_some() {
        Ok(())
    } else {
        Err(NC_EBADID)
    }
}
