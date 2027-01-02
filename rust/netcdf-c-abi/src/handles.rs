//! Thread-safe `ncid` handle table and pre-indexed group/dimension metadata.
//!
//! Locking discipline:
//! - File opening, creation, and metadata tree indexing happen outside the global lock.
//! - The global `RwLock` is held only to insert, remove, or clone an `OpenHandle` (`Arc`).
//! - Read handles execute lock-free against the cloned `Arc<OpenFile>`.
//! - Write handles release the global lock before locking their per-file `Mutex<WriteSession>`.

use std::collections::HashMap;
use std::ffi::c_int;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

#[cfg(feature = "netcdf4")]
use netcdf_core::NcFormat;
use netcdf_core::{NcAttrValue, NcAttribute, NcDimension, NcGroup, NcType, NcVariable};
use netcdf_reader::NcFile;
#[cfg(feature = "netcdf4")]
use netcdf_writer::{
    replace_file_with_retry, AppendVariableSpec, AtomicReplacePolicy, ClassicFileEditor,
    ClassicVarEntry, DimensionId, H5FilterDescription, Nc4Appender, NcEndianness, NcFileBuilder,
    NcFillMode, NcFillTime, NcWriteFormat, NcWriteOptions, QuantizeConfig, QuantizeMode,
    VariableId, H5_FILTER_ZSTD,
};
#[cfg(not(feature = "netcdf4"))]
use netcdf_writer::{
    replace_file_with_retry, AtomicReplacePolicy, ClassicFileEditor, ClassicVarEntry, DimensionId,
    NcFileBuilder, NcWriteFormat, NcWriteOptions, VariableId,
};

use crate::constants::{
    map_reader_error, map_writer_error, nc_type_code, NC_EBADGRPID, NC_EBADID, NC_EBADTYPE,
    NC_ECANTREAD, NC_ECANTWRITE, NC_EINDEFINE, NC_ENOMEM, NC_ENOTATT, NC_ENOTVAR, NC_EPERM,
    NC_FIRSTUSERTYPEID, NC_GLOBAL,
};
#[cfg(feature = "netcdf4")]
use crate::constants::{NC_QUANTIZE_BITGROOM, NC_QUANTIZE_BITROUND, NC_QUANTIZE_GRANULARBR};

/// Maximum number of distinct file IDs and group indices packed into one `c_int`.
const MAX_FILE_ID: u16 = 0x7FFF;
pub(crate) const MAX_GROUPS_PER_FILE: usize = 0x1_0000;

/// Pre-indexed metadata for one dimension in an open file.
#[derive(Clone)]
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

/// Registered NetCDF-4 user-defined type metadata scoped to an open or write file handle.
#[derive(Clone, Debug)]
pub struct UserTypeEntry {
    pub typeid: c_int,
    pub group_id: u16,
    pub name: String,
    pub dtype: NcType,
    pub in_use: bool,
    #[cfg(feature = "netcdf4")]
    pub committed_to_builder: bool,
}

/// Resolve an `NcType` to an `<netcdf.h>` `nc_type` (atomic code or registered UDT ID).
pub(crate) fn resolve_type_id_from_entries(
    user_types: &[UserTypeEntry],
    parent_of: impl Fn(u16) -> Option<u16>,
    group_id: u16,
    dtype: &NcType,
) -> c_int {
    if dtype.is_primitive() {
        return nc_type_code(dtype);
    }
    let mut current = Some(group_id);
    while let Some(gid) = current {
        if let Some(entry) = user_types
            .iter()
            .find(|ut| ut.group_id == gid && &ut.dtype == dtype)
        {
            return entry.typeid;
        }
        current = parent_of(gid);
    }
    if let Some(entry) = user_types.iter().find(|ut| &ut.dtype == dtype) {
        return entry.typeid;
    }
    nc_type_code(dtype)
}

/// Register a user-defined type (and any nested non-primitive field/base types) if not already tracked.
fn register_udt_recursive(
    user_types: &mut Vec<UserTypeEntry>,
    user_type_by_id: &mut HashMap<c_int, usize>,
    next_typeid: &mut c_int,
    group_id: u16,
    preferred_name: Option<String>,
    dtype: &NcType,
) -> Result<(), c_int> {
    if dtype.is_primitive() {
        return Ok(());
    }
    match dtype {
        NcType::Array { base, .. } => {
            return register_udt_recursive(
                user_types,
                user_type_by_id,
                next_typeid,
                group_id,
                None,
                base,
            );
        }
        NcType::Compound { fields, .. } => {
            for field in fields {
                register_udt_recursive(
                    user_types,
                    user_type_by_id,
                    next_typeid,
                    group_id,
                    None,
                    &field.dtype,
                )?;
            }
        }
        NcType::VLen { base } => {
            register_udt_recursive(
                user_types,
                user_type_by_id,
                next_typeid,
                group_id,
                None,
                base,
            )?;
        }
        _ => {}
    }
    if preferred_name.is_none()
        && user_types
            .iter()
            .any(|ut| ut.group_id == group_id && &ut.dtype == dtype)
    {
        return Ok(());
    }
    if let Some(ref name) = preferred_name {
        if user_types
            .iter()
            .any(|ut| ut.group_id == group_id && ut.name == *name)
        {
            return Ok(());
        }
    }
    let typeid = *next_typeid;
    *next_typeid = next_typeid.checked_add(1).ok_or(NC_ENOMEM)?;
    let name = preferred_name.unwrap_or_else(|| format!("_udt_{typeid}"));
    let idx = user_types.len();
    user_types.push(UserTypeEntry {
        typeid,
        group_id,
        name,
        dtype: dtype.clone(),
        in_use: true,
        #[cfg(feature = "netcdf4")]
        committed_to_builder: true,
    });
    user_type_by_id.insert(typeid, idx);
    Ok(())
}

/// Thread-safe handle for one opened NetCDF file and its pre-indexed schema.
pub struct OpenFile {
    pub file: NcFile,
    pub dims: Vec<DimEntry>,
    pub groups: Vec<GroupEntry>,
    pub user_types: Vec<UserTypeEntry>,
    pub user_type_by_id: HashMap<c_int, usize>,
}

impl OpenFile {
    /// Open a NetCDF file and index its group, dimension, variable, and attribute IDs.
    pub fn open(path: &Path) -> Result<Self, c_int> {
        let file = NcFile::open(path).map_err(|e| map_reader_error(&e))?;
        Self::from_nc_file(file)
    }

    #[cfg(feature = "netcdf4")]
    pub fn from_storage(storage: netcdf_reader::DynStorage) -> Result<Self, c_int> {
        let file = NcFile::from_storage(storage).map_err(|e| map_reader_error(&e))?;
        Self::from_nc_file(file)
    }

    fn from_nc_file(file: NcFile) -> Result<Self, c_int> {
        let root = file.root_group().map_err(|e| map_reader_error(&e))?;
        let mut dims = Vec::new();
        let mut groups = Vec::new();
        index_group_tree(root, "", None, &mut dims, &mut groups)?;
        let mut user_types = Vec::new();
        let mut user_type_by_id = HashMap::new();
        let mut next_typeid = NC_FIRSTUSERTYPEID;

        for (gid_idx, ge) in groups.iter().enumerate() {
            let gid = u16::try_from(gid_idx).map_err(|_| NC_ENOMEM)?;
            let committed = file
                .group_committed_types(&ge.path)
                .map_err(|e| map_reader_error(&e))?;
            for (tname, td) in committed {
                register_udt_recursive(
                    &mut user_types,
                    &mut user_type_by_id,
                    &mut next_typeid,
                    gid,
                    Some(tname),
                    &td,
                )?;
            }
        }
        for (gid_idx, ge) in groups.iter().enumerate() {
            let gid = u16::try_from(gid_idx).map_err(|_| NC_ENOMEM)?;
            let grp = file.group(&ge.path).map_err(|e| map_reader_error(&e))?;
            for attr in &grp.attributes {
                if let NcAttrValue::UserDefined { dtype, .. } = &attr.value {
                    register_udt_recursive(
                        &mut user_types,
                        &mut user_type_by_id,
                        &mut next_typeid,
                        gid,
                        None,
                        dtype,
                    )?;
                }
            }
            for var in &grp.variables {
                if !var.dtype.is_primitive() {
                    register_udt_recursive(
                        &mut user_types,
                        &mut user_type_by_id,
                        &mut next_typeid,
                        gid,
                        None,
                        &var.dtype,
                    )?;
                }
                for attr in &var.attributes {
                    if let NcAttrValue::UserDefined { dtype, .. } = &attr.value {
                        register_udt_recursive(
                            &mut user_types,
                            &mut user_type_by_id,
                            &mut next_typeid,
                            gid,
                            None,
                            dtype,
                        )?;
                    }
                }
            }
        }
        Ok(Self {
            file,
            dims,
            groups,
            user_types,
            user_type_by_id,
        })
    }

    /// Resolve a `dtype` to its `<netcdf.h>` `nc_type` code (atomic or UDT ID).
    pub fn resolve_nc_type_id(&self, group_id: u16, dtype: &NcType) -> c_int {
        resolve_type_id_from_entries(
            &self.user_types,
            |gid| self.groups.get(usize::from(gid)).and_then(|g| g.parent),
            group_id,
            dtype,
        )
    }

    /// Look up a user-defined type by its `nc_type` ID.
    pub fn find_user_type(&self, xtype: c_int) -> Result<&UserTypeEntry, c_int> {
        let &idx = self.user_type_by_id.get(&xtype).ok_or(NC_EBADTYPE)?;
        self.user_types.get(idx).ok_or(NC_EBADTYPE)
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

/// Attribute tracked on a write session before/after syncing into `NcFileBuilder`.
pub struct WriteAttr {
    pub attr: NcAttribute,
    pub synced: bool,
}

/// Dimension metadata tracked by a live write session.
pub struct WriteDim {
    pub name: String,
    pub builder_id: DimensionId,
    pub size: u64,
    pub is_unlimited: bool,
}

/// Variable metadata tracked by a live write session.
pub struct WriteVar {
    pub name: String,
    pub builder_id: VariableId,
    pub dtype: NcType,
    pub user_typeid: Option<c_int>,
    pub dim_ids: Vec<usize>,
    pub attrs: Vec<WriteAttr>,
    pub att_by_name: HashMap<String, usize>,
    pub no_fill: bool,
    pub fill_value: Option<NcAttrValue>,
    pub chunking: Option<Vec<u64>>,
    pub shuffle: bool,
    pub deflate_level: Option<u8>,
    pub fletcher32: bool,
    pub zstd_level: Option<c_int>,
    pub zstd_synced: bool,
    pub quantize: Option<(c_int, c_int)>,
    pub quantize_synced: bool,
    pub endianness: Option<c_int>,
    pub has_written_data: bool,
}

impl WriteVar {
    /// Return whether any NetCDF-4 filter requiring chunked storage is active.
    pub fn has_filters(&self) -> bool {
        self.shuffle || self.deflate_level.is_some() || self.fletcher32 || self.zstd_level.is_some()
    }
}

/// Group metadata tracked by a live write session.
pub struct WriteGroup {
    pub path: String,
    pub parent: Option<u16>,
    pub children: Vec<(String, u16)>,
    pub local_dim_ids: Vec<usize>,
    pub local_dim_by_name: HashMap<String, usize>,
    pub var_ids: Vec<usize>,
    pub var_by_name: HashMap<String, usize>,
    pub attrs: Vec<WriteAttr>,
    pub att_by_name: HashMap<String, usize>,
}

/// RAII cleanup guard ensuring temporary output files are removed on error or panic.
struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn create_sibling_temp_file(target: &Path) -> Result<(File, PathBuf), c_int> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("netcdf");
    let pid = std::process::id();
    for _ in 0..32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}.nc_cabi_{pid}_{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, candidate)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                return Err(NC_EPERM);
            }
            Err(_) => return Err(NC_ECANTWRITE),
        }
    }
    Err(NC_ECANTWRITE)
}

/// Thread-safe handle state for a newly created NetCDF file.
pub struct WriteSession {
    pub path: PathBuf,
    pub format: NcWriteFormat,
    pub in_define_mode: bool,
    pub dirty: bool,
    pub has_flushed: bool,
    pub builder: NcFileBuilder,
    pub dims: Vec<WriteDim>,
    pub vars: Vec<WriteVar>,
    pub groups: Vec<WriteGroup>,
    pub user_types: Vec<UserTypeEntry>,
    pub user_type_by_id: HashMap<c_int, usize>,
    pub next_user_typeid: c_int,
}

impl WriteSession {
    /// Create a fresh write session starting in define mode at root group `0`.
    pub fn new(path: PathBuf, format: NcWriteFormat) -> Self {
        let root = WriteGroup {
            path: String::new(),
            parent: None,
            children: Vec::new(),
            local_dim_ids: Vec::new(),
            local_dim_by_name: HashMap::new(),
            var_ids: Vec::new(),
            var_by_name: HashMap::new(),
            attrs: Vec::new(),
            att_by_name: HashMap::new(),
        };
        Self {
            path,
            format,
            in_define_mode: true,
            dirty: true,
            has_flushed: false,
            builder: NcFileBuilder::new(),
            dims: Vec::new(),
            vars: Vec::new(),
            groups: vec![root],
            user_types: Vec::new(),
            user_type_by_id: HashMap::new(),
            next_user_typeid: NC_FIRSTUSERTYPEID,
        }
    }

    /// Resolve a `dtype` to its `<netcdf.h>` `nc_type` code (atomic or UDT ID).
    pub fn resolve_nc_type_id(&self, group_id: u16, dtype: &NcType) -> c_int {
        resolve_type_id_from_entries(
            &self.user_types,
            |gid| self.groups.get(usize::from(gid)).and_then(|g| g.parent),
            group_id,
            dtype,
        )
    }

    /// Look up a user-defined type by `nc_type` ID.
    pub fn find_user_type(&self, xtype: c_int) -> Result<&UserTypeEntry, c_int> {
        let &idx = self.user_type_by_id.get(&xtype).ok_or(NC_EBADTYPE)?;
        self.user_types.get(idx).ok_or(NC_EBADTYPE)
    }

    /// Look up a mutable user-defined type by `nc_type` ID.
    pub fn find_user_type_mut(&mut self, xtype: c_int) -> Result<&mut UserTypeEntry, c_int> {
        let &idx = self.user_type_by_id.get(&xtype).ok_or(NC_EBADTYPE)?;
        self.user_types.get_mut(idx).ok_or(NC_EBADTYPE)
    }

    /// Return whether the target format supports NetCDF-4 group/filter/string features.
    pub fn is_netcdf4(&self) -> bool {
        matches!(self.format, NcWriteFormat::Nc4)
    }

    /// Return whether the target format supports NetCDF-4 storage options (chunking/deflate).
    pub fn supports_nc4_storage(&self) -> bool {
        matches!(self.format, NcWriteFormat::Nc4 | NcWriteFormat::Nc4Classic)
    }

    /// Return whether the target format supports CDF-5 / NC4 extended integer types.
    pub fn supports_extended_ints(&self) -> bool {
        matches!(self.format, NcWriteFormat::Cdf5 | NcWriteFormat::Nc4)
    }

    /// Return a reference to `group_id` after bounds checking.
    pub fn group(&self, group_id: u16) -> Result<&WriteGroup, c_int> {
        self.groups.get(usize::from(group_id)).ok_or(NC_EBADGRPID)
    }

    /// Return a mutable reference to `group_id` after bounds checking.
    pub fn group_mut(&mut self, group_id: u16) -> Result<&mut WriteGroup, c_int> {
        self.groups
            .get_mut(usize::from(group_id))
            .ok_or(NC_EBADGRPID)
    }

    /// Resolve a child path relative to `group_id`.
    pub fn child_path(&self, group_id: u16, leaf: &str) -> Result<String, c_int> {
        let group = self.group(group_id)?;
        if group.path.is_empty() {
            Ok(leaf.to_owned())
        } else {
            Ok(format!("{}/{leaf}", group.path))
        }
    }

    /// Resolve a dimension name starting in `group_id` and walking ancestor groups.
    pub fn resolve_dim_id(&self, group_id: u16, name: &str) -> Option<usize> {
        let mut current = Some(group_id);
        while let Some(gid) = current {
            let group = self.groups.get(usize::from(gid))?;
            if let Some(&dim_id) = group.local_dim_by_name.get(name) {
                return Some(dim_id);
            }
            current = group.parent;
        }
        None
    }

    /// Check whether `dim_id` is defined in `group_id` or one of its ancestors.
    pub fn is_dim_visible(&self, group_id: u16, dim_id: usize) -> bool {
        let mut current = Some(group_id);
        while let Some(gid) = current {
            let Some(group) = self.groups.get(usize::from(gid)) else {
                return false;
            };
            if group.local_dim_ids.contains(&dim_id) {
                return true;
            }
            current = group.parent;
        }
        false
    }

    /// Return the file-wide `dimid` of the first unlimited dimension visible from `group_id`.
    pub fn first_unlimited_dim_id(&self, group_id: u16) -> Option<usize> {
        let mut current = Some(group_id);
        while let Some(gid) = current {
            let group = self.groups.get(usize::from(gid))?;
            for &dim_id in &group.local_dim_ids {
                if self.dims.get(dim_id).is_some_and(|d| d.is_unlimited) {
                    return Some(dim_id);
                }
            }
            current = group.parent;
        }
        None
    }

    /// Resolve a group-local `varid` into its global slot inside `self.vars`.
    pub fn var_slot(&self, group_id: u16, varid: c_int) -> Result<usize, c_int> {
        let idx = usize::try_from(varid).map_err(|_| NC_ENOTVAR)?;
        let group = self.group(group_id)?;
        group.var_ids.get(idx).copied().ok_or(NC_ENOTVAR)
    }

    /// Return the current `(shape, is_unlimited)` vectors for a variable slot.
    pub fn var_shape_and_unlim(&self, slot: usize) -> (Vec<u64>, Vec<bool>) {
        let var = &self.vars[slot];
        let mut shape = Vec::with_capacity(var.dim_ids.len());
        let mut unlim = Vec::with_capacity(var.dim_ids.len());
        for &dim_id in &var.dim_ids {
            let dim = &self.dims[dim_id];
            shape.push(dim.size);
            unlim.push(dim.is_unlimited);
        }
        (shape, unlim)
    }

    /// Return attributes and lookup table for `(group_id, varid)`.
    pub fn attrs_for(&self, group_id: u16, varid: c_int) -> Result<&[WriteAttr], c_int> {
        if varid == NC_GLOBAL {
            return Ok(&self.group(group_id)?.attrs);
        }
        let slot = self.var_slot(group_id, varid)?;
        Ok(&self.vars[slot].attrs)
    }

    /// Find an attribute by name on `(group_id, varid)`.
    pub fn find_attr_by_name(
        &self,
        group_id: u16,
        varid: c_int,
        name: &str,
    ) -> Result<(usize, &NcAttribute), c_int> {
        let (attrs, map) = if varid == NC_GLOBAL {
            let group = self.group(group_id)?;
            (&group.attrs, &group.att_by_name)
        } else {
            let slot = self.var_slot(group_id, varid)?;
            let var = &self.vars[slot];
            (&var.attrs, &var.att_by_name)
        };
        let &idx = map.get(name).ok_or(NC_ENOTATT)?;
        let attr = attrs.get(idx).ok_or(NC_ENOTATT)?;
        Ok((idx, &attr.attr))
    }

    /// Upsert a non-`_FillValue` attribute (or deferred `NC_CHAR` `_FillValue`).
    ///
    /// Attributes already synced into `NcFileBuilder` by an earlier `nc_sync`
    /// cannot be mutated in-place, so conflicting updates return `NC_EPERM`.
    pub fn upsert_attr(
        &mut self,
        group_id: u16,
        varid: c_int,
        name: String,
        value: NcAttrValue,
        synced: bool,
    ) -> Result<(), c_int> {
        let (attrs, map) = if varid == NC_GLOBAL {
            let group = self.group_mut(group_id)?;
            (&mut group.attrs, &mut group.att_by_name)
        } else {
            let slot = self.var_slot(group_id, varid)?;
            let var = &mut self.vars[slot];
            (&mut var.attrs, &mut var.att_by_name)
        };
        if let Some(&idx) = map.get(&name) {
            if attrs[idx].synced && name == "_FillValue" && varid != NC_GLOBAL {
                if attrs[idx].attr.value == value {
                    return Ok(());
                }
                return Err(NC_EPERM);
            }
            attrs[idx].attr.value = value;
            attrs[idx].synced = synced;
        } else {
            let idx = attrs.len();
            map.insert(name.clone(), idx);
            attrs.push(WriteAttr {
                attr: NcAttribute { name, value },
                synced,
            });
        }
        self.dirty = true;
        Ok(())
    }

    /// Update tracked `_FillValue` attribute metadata after calling `builder.set_variable_fill_value*`.
    pub fn record_synced_fill_attr(&mut self, slot: usize, value: NcAttrValue) {
        let var = &mut self.vars[slot];
        var.fill_value = Some(value.clone());
        let name = "_FillValue";
        if let Some(&idx) = var.att_by_name.get(name) {
            var.attrs[idx].attr.value = value;
            var.attrs[idx].synced = true;
        } else {
            let idx = var.attrs.len();
            var.att_by_name.insert(name.to_owned(), idx);
            var.attrs.push(WriteAttr {
                attr: NcAttribute {
                    name: name.to_owned(),
                    value,
                },
                synced: true,
            });
        }
        self.dirty = true;
    }

    /// Record grown unlimited dimension lengths after a variable write.
    pub fn grow_unlimited_dims(&mut self, slot: usize, new_extents: &[u64]) {
        for (&dim_id, &extent) in self.vars[slot].dim_ids.iter().zip(new_extents.iter()) {
            let dim = &mut self.dims[dim_id];
            if dim.is_unlimited && extent > dim.size {
                dim.size = extent;
            }
        }
        self.vars[slot].has_written_data = true;
        self.dirty = true;
    }

    /// Commit pending attributes, user types, filters, and quantize config into
    /// `NcFileBuilder` and atomically flush to disk.
    pub fn flush(&mut self) -> Result<(), c_int> {
        if !self.dirty && self.has_flushed {
            return Ok(());
        }
        #[cfg(feature = "netcdf4")]
        for idx in 0..self.user_types.len() {
            if !self.user_types[idx].committed_to_builder {
                let gid = self.user_types[idx].group_id;
                let full_path = self.child_path(gid, &self.user_types[idx].name)?;
                let dtype = self.user_types[idx].dtype.clone();
                self.builder
                    .commit_datatype_path(full_path, dtype)
                    .map_err(|e| map_writer_error(&e))?;
                self.user_types[idx].committed_to_builder = true;
            }
        }
        for gid in 0..self.groups.len() {
            let path = self.groups[gid].path.clone();
            let pending: Vec<(usize, NcAttribute)> = self.groups[gid]
                .attrs
                .iter()
                .enumerate()
                .filter(|(_, a)| !a.synced)
                .map(|(idx, a)| (idx, a.attr.clone()))
                .collect();
            for (idx, attr) in pending {
                let res = if gid == 0 {
                    self.builder.set_attribute(attr.name, attr.value)
                } else {
                    self.builder
                        .set_group_attribute(path.as_str(), attr.name, attr.value)
                };
                res.map_err(|e| map_writer_error(&e))?;
                self.groups[gid].attrs[idx].synced = true;
            }
        }
        for vid in 0..self.vars.len() {
            let builder_id = self.vars[vid].builder_id;
            #[cfg(feature = "netcdf4")]
            if let Some(level) = self.vars[vid].zstd_level {
                if !self.vars[vid].zstd_synced {
                    self.builder
                        .add_variable_filter(
                            builder_id,
                            H5FilterDescription {
                                id: H5_FILTER_ZSTD,
                                name: Some("zstd".to_owned()),
                                client_data: vec![level as u32],
                            },
                        )
                        .map_err(|e| map_writer_error(&e))?;
                    self.vars[vid].zstd_synced = true;
                }
            }
            #[cfg(feature = "netcdf4")]
            if let Some((mode_code, nsd)) = self.vars[vid].quantize {
                if !self.vars[vid].quantize_synced {
                    let mode = match mode_code {
                        NC_QUANTIZE_BITGROOM => QuantizeMode::BitGroom,
                        NC_QUANTIZE_GRANULARBR => QuantizeMode::GranularBitRound,
                        NC_QUANTIZE_BITROUND => QuantizeMode::BitRound,
                        _ => return Err(crate::constants::NC_EINVAL),
                    };
                    let prec = u8::try_from(nsd).map_err(|_| crate::constants::NC_EINVAL)?;
                    self.builder
                        .set_variable_quantize(builder_id, QuantizeConfig::new(mode, prec))
                        .map_err(|e| map_writer_error(&e))?;
                    self.vars[vid].quantize_synced = true;
                }
            }
            let pending: Vec<(usize, NcAttribute)> = self.vars[vid]
                .attrs
                .iter()
                .enumerate()
                .filter(|(_, a)| !a.synced)
                .map(|(idx, a)| (idx, a.attr.clone()))
                .collect();
            for (idx, attr) in pending {
                self.builder
                    .set_variable_attribute(builder_id, attr.name, attr.value)
                    .map_err(|e| map_writer_error(&e))?;
                self.vars[vid].attrs[idx].synced = true;
            }
        }

        let (tmp_file, tmp_path) = create_sibling_temp_file(&self.path)?;
        let mut guard = TempFileGuard::new(tmp_path.clone());
        let mut writer = BufWriter::new(tmp_file);
        self.builder
            .write_seek(
                &mut writer,
                NcWriteOptions {
                    format: self.format,
                },
            )
            .map_err(|e| map_writer_error(&e))?;
        writer.flush().map_err(|_| NC_ECANTWRITE)?;
        let file = writer.into_inner().map_err(|_| NC_ECANTWRITE)?;
        file.sync_all().map_err(|_| NC_ECANTWRITE)?;
        drop(file);
        replace_file_with_retry(&tmp_path, &self.path, AtomicReplacePolicy::default())
            .map_err(|_| NC_ECANTWRITE)?;
        guard.disarm();
        self.dirty = false;
        self.has_flushed = true;
        Ok(())
    }
}

/// Live Classic (`CDF-1`/`CDF-2`/`CDF-5`) in-place read-write session opened with `NC_WRITE`.
pub struct ClassicEditSession {
    pub editor: Option<ClassicFileEditor<File>>,
}

impl ClassicEditSession {
    pub fn new(editor: ClassicFileEditor<File>) -> Self {
        Self {
            editor: Some(editor),
        }
    }

    pub fn editor(&self) -> Result<&ClassicFileEditor<File>, c_int> {
        self.editor.as_ref().ok_or(NC_EBADID)
    }

    pub fn editor_mut(&mut self) -> Result<&mut ClassicFileEditor<File>, c_int> {
        self.editor.as_mut().ok_or(NC_EBADID)
    }

    pub fn find_var(&self, varid: c_int) -> Result<&ClassicVarEntry, c_int> {
        if varid == NC_GLOBAL {
            return Err(crate::constants::NC_EGLOBAL);
        }
        let idx = usize::try_from(varid).map_err(|_| NC_ENOTVAR)?;
        self.editor()?.variables().get(idx).ok_or(NC_ENOTVAR)
    }

    pub fn attrs_for(&self, varid: c_int) -> Result<Vec<&NcAttribute>, c_int> {
        let ed = self.editor()?;
        if varid == NC_GLOBAL {
            return Ok(ed.global_attributes());
        }
        let idx = usize::try_from(varid).map_err(|_| NC_ENOTVAR)?;
        let var = ed.variables().get(idx).ok_or(NC_ENOTVAR)?;
        Ok(var.attributes.iter().collect())
    }

    pub fn find_attr_by_name(
        &self,
        varid: c_int,
        name: &str,
    ) -> Result<(usize, &NcAttribute), c_int> {
        let attrs = self.attrs_for(varid)?;
        attrs
            .into_iter()
            .enumerate()
            .find(|(_, a)| a.name == name)
            .ok_or(NC_ENOTATT)
    }

    pub fn var_shape_and_unlim(&self, varid: c_int) -> Result<(Vec<u64>, Vec<bool>), c_int> {
        let ed = self.editor()?;
        let var = self.find_var(varid)?;
        let dims = ed.dimensions();
        let mut shape = Vec::with_capacity(var.dim_ids.len());
        let mut unlim = Vec::with_capacity(var.dim_ids.len());
        for &dim_id in &var.dim_ids {
            let (_, size, is_unlim) = dims.get(dim_id).copied().ok_or(NC_EBADID)?;
            shape.push(size);
            unlim.push(is_unlim);
        }
        Ok((shape, unlim))
    }
}

/// Variable staged in define mode on an `NC_WRITE` NetCDF-4 session and materialized on `nc_enddef`.
#[cfg(feature = "netcdf4")]
pub struct PendingNc4Var {
    pub name: String,
    pub full_path: String,
    pub group_id: u16,
    pub dtype: NcType,
    pub user_typeid: Option<c_int>,
    pub dim_names: Vec<String>,
    pub dim_ids: Vec<usize>,
    pub attrs: Vec<NcAttribute>,
    pub chunk_shape: Option<Vec<u64>>,
    pub shuffle: bool,
    pub deflate_level: Option<u8>,
    pub fletcher32: bool,
    pub zstd_level: Option<c_int>,
    pub endianness: NcEndianness,
    pub no_fill: bool,
    pub fill_value: Option<NcAttrValue>,
    pub fill_value_le: Option<Vec<u8>>,
}

/// Incremental group metadata tracked inside an `Nc4EditSession`.
#[cfg(feature = "netcdf4")]
pub struct Nc4EditGroup {
    pub path: String,
    pub parent: Option<u16>,
    pub children: Vec<(String, u16)>,
    pub local_dim_ids: Vec<usize>,
    pub local_dim_by_name: HashMap<String, usize>,
    pub var_ids: Vec<usize>,
    pub var_by_name: HashMap<String, usize>,
    pub attrs: Vec<NcAttribute>,
    pub att_by_name: HashMap<String, usize>,
}

/// Incremental variable metadata tracked inside an `Nc4EditSession`.
#[cfg(feature = "netcdf4")]
pub struct Nc4EditVar {
    pub name: String,
    pub full_path: String,
    pub dtype: NcType,
    pub dim_ids: Vec<usize>,
    pub attrs: Vec<NcAttribute>,
    pub att_by_name: HashMap<String, usize>,
}

/// Live NetCDF-4/HDF5 in-place read-write session opened with `NC_WRITE`.
#[cfg(feature = "netcdf4")]
pub struct Nc4EditSession {
    pub appender: Option<Nc4Appender<File>>,
    pub snapshot: Arc<OpenFile>,
    pub format: NcFormat,
    pub dims: Vec<DimEntry>,
    pub groups: Vec<Nc4EditGroup>,
    pub vars: Vec<Nc4EditVar>,
    pub user_types: Vec<UserTypeEntry>,
    pub user_type_by_id: HashMap<c_int, usize>,
    pub in_define_mode: bool,
    pub dirty_snapshot: bool,
    pub pending_vars: Vec<PendingNc4Var>,
}

#[cfg(feature = "netcdf4")]
impl Nc4EditSession {
    pub fn new(appender: Nc4Appender<File>, snapshot: OpenFile) -> Result<Self, c_int> {
        let format = snapshot.file.format();
        let dims = snapshot.dims.clone();
        let user_types = snapshot.user_types.clone();
        let user_type_by_id = snapshot.user_type_by_id.clone();
        let mut groups = Vec::with_capacity(snapshot.groups.len());
        let mut vars = Vec::new();
        for (gid_idx, ge) in snapshot.groups.iter().enumerate() {
            let gid = u16::try_from(gid_idx).map_err(|_| NC_ENOMEM)?;
            let nc_grp = snapshot.group_ref(gid)?;
            let mut var_ids = Vec::with_capacity(nc_grp.variables.len());
            for var in &nc_grp.variables {
                let slot = vars.len();
                let full_path = snapshot.variable_path(gid, &var.name)?;
                let dim_ids = snapshot.variable_dim_ids(gid, var)?;
                let att_by_name = var
                    .attributes
                    .iter()
                    .enumerate()
                    .map(|(i, a)| (a.name.clone(), i))
                    .collect();
                vars.push(Nc4EditVar {
                    name: var.name.clone(),
                    full_path,
                    dtype: var.dtype.clone(),
                    dim_ids,
                    attrs: var.attributes.clone(),
                    att_by_name,
                });
                var_ids.push(slot);
            }
            groups.push(Nc4EditGroup {
                path: ge.path.clone(),
                parent: ge.parent,
                children: ge.children.clone(),
                local_dim_ids: ge.local_dim_ids.clone(),
                local_dim_by_name: ge.local_dim_by_name.clone(),
                var_ids,
                var_by_name: ge.var_by_name.clone(),
                attrs: nc_grp.attributes.clone(),
                att_by_name: ge.att_by_name.clone(),
            });
        }
        Ok(Self {
            appender: Some(appender),
            snapshot: Arc::new(snapshot),
            format,
            dims,
            groups,
            vars,
            user_types,
            user_type_by_id,
            in_define_mode: false,
            dirty_snapshot: false,
            pending_vars: Vec::new(),
        })
    }

    pub fn resolve_nc_type_id(&self, group_id: u16, dtype: &NcType) -> c_int {
        resolve_type_id_from_entries(
            &self.user_types,
            |gid| self.groups.get(usize::from(gid)).and_then(|g| g.parent),
            group_id,
            dtype,
        )
    }

    pub fn find_user_type(&self, xtype: c_int) -> Result<&UserTypeEntry, c_int> {
        let &idx = self.user_type_by_id.get(&xtype).ok_or(NC_EBADTYPE)?;
        self.user_types.get(idx).ok_or(NC_EBADTYPE)
    }

    pub fn appender_mut(&mut self) -> Result<&mut Nc4Appender<File>, c_int> {
        self.appender.as_mut().ok_or(NC_EBADID)
    }

    /// Lazily reopen a range-backed read snapshot when a read/inquiry needs updated on-disk data.
    pub fn refresh_snapshot(&mut self) -> Result<(), c_int> {
        if !self.dirty_snapshot {
            return Ok(());
        }
        let storage = self
            .appender_mut()?
            .open_reader_storage()
            .map_err(|e| map_writer_error(&e))?;
        self.snapshot = Arc::new(OpenFile::from_storage(storage)?);
        self.dirty_snapshot = false;
        Ok(())
    }

    pub fn group_entry(&self, group_id: u16) -> Result<&Nc4EditGroup, c_int> {
        self.groups.get(usize::from(group_id)).ok_or(NC_EBADGRPID)
    }

    pub fn group_entry_mut(&mut self, group_id: u16) -> Result<&mut Nc4EditGroup, c_int> {
        self.groups
            .get_mut(usize::from(group_id))
            .ok_or(NC_EBADGRPID)
    }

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

    pub fn add_group(
        &mut self,
        parent_gid: u16,
        name: String,
        full_path: String,
    ) -> Result<u16, c_int> {
        if self.groups.len() >= MAX_GROUPS_PER_FILE {
            return Err(NC_ENOMEM);
        }
        let child_gid = u16::try_from(self.groups.len()).map_err(|_| NC_ENOMEM)?;
        self.groups.push(Nc4EditGroup {
            path: full_path,
            parent: Some(parent_gid),
            children: Vec::new(),
            local_dim_ids: Vec::new(),
            local_dim_by_name: HashMap::new(),
            var_ids: Vec::new(),
            var_by_name: HashMap::new(),
            attrs: Vec::new(),
            att_by_name: HashMap::new(),
        });
        self.group_entry_mut(parent_gid)?
            .children
            .push((name, child_gid));
        self.dirty_snapshot = true;
        Ok(child_gid)
    }

    pub fn add_dim(
        &mut self,
        group_id: u16,
        name: String,
        size: u64,
        is_unlimited: bool,
    ) -> Result<usize, c_int> {
        let dim_id = self.dims.len();
        self.dims.push(DimEntry {
            name: name.clone(),
            size,
            is_unlimited,
        });
        let grp = self.group_entry_mut(group_id)?;
        grp.local_dim_ids.push(dim_id);
        grp.local_dim_by_name.insert(name, dim_id);
        self.dirty_snapshot = true;
        Ok(dim_id)
    }

    pub fn snapshot_gid_for_group_id(&self, group_id: u16) -> Result<u16, c_int> {
        let path = &self.group_entry(group_id)?.path;
        let idx = self
            .snapshot
            .groups
            .iter()
            .position(|ge| &ge.path == path)
            .ok_or(NC_EBADGRPID)?;
        u16::try_from(idx).map_err(|_| NC_ENOMEM)
    }

    pub fn var_slot(&self, group_id: u16, varid: c_int) -> Result<usize, c_int> {
        let uid = usize::try_from(varid).map_err(|_| NC_ENOTVAR)?;
        self.group_entry(group_id)?
            .var_ids
            .get(uid)
            .copied()
            .ok_or(NC_ENOTVAR)
    }

    pub fn var_meta_and_shape(
        &self,
        group_id: u16,
        varid: c_int,
    ) -> Result<(NcType, String, Vec<u64>, Vec<bool>), c_int> {
        let slot = self.var_slot(group_id, varid)?;
        let var = &self.vars[slot];
        let mut shape = Vec::with_capacity(var.dim_ids.len());
        let mut unlim = Vec::with_capacity(var.dim_ids.len());
        for &dim_id in &var.dim_ids {
            let dim = self.dims.get(dim_id).ok_or(NC_EBADID)?;
            shape.push(dim.size);
            unlim.push(dim.is_unlimited);
        }
        Ok((var.dtype.clone(), var.full_path.clone(), shape, unlim))
    }

    pub fn grow_unlimited_dims(
        &mut self,
        group_id: u16,
        varid: c_int,
        extents: &[u64],
    ) -> Result<(), c_int> {
        let slot = self.var_slot(group_id, varid)?;
        for (i, &dim_id) in self.vars[slot].dim_ids.iter().enumerate() {
            if let Some(dim) = self.dims.get_mut(dim_id) {
                if dim.is_unlimited {
                    let extent = extents.get(i).copied().unwrap_or(0);
                    if extent > dim.size {
                        dim.size = extent;
                    }
                }
            }
        }
        self.dirty_snapshot = true;
        Ok(())
    }

    pub fn attrs_for(&self, group_id: u16, varid: c_int) -> Result<&[NcAttribute], c_int> {
        if varid == NC_GLOBAL {
            return Ok(&self.group_entry(group_id)?.attrs);
        }
        if let Some(pidx) = self.pending_var_index(group_id, varid)? {
            return Ok(&self.pending_vars[pidx].attrs);
        }
        let slot = self.var_slot(group_id, varid)?;
        Ok(&self.vars[slot].attrs)
    }

    pub fn find_attr_by_name(
        &self,
        group_id: u16,
        varid: c_int,
        name: &str,
    ) -> Result<(usize, &NcAttribute), c_int> {
        if varid == NC_GLOBAL {
            let grp = self.group_entry(group_id)?;
            let idx = *grp.att_by_name.get(name).ok_or(NC_ENOTATT)?;
            let attr = grp.attrs.get(idx).ok_or(NC_ENOTATT)?;
            return Ok((idx, attr));
        }
        if let Some(pidx) = self.pending_var_index(group_id, varid)? {
            return self.pending_vars[pidx]
                .attrs
                .iter()
                .enumerate()
                .find(|(_, a)| a.name == name)
                .ok_or(NC_ENOTATT);
        }
        let slot = self.var_slot(group_id, varid)?;
        let var = &self.vars[slot];
        let idx = *var.att_by_name.get(name).ok_or(NC_ENOTATT)?;
        let attr = var.attrs.get(idx).ok_or(NC_ENOTATT)?;
        Ok((idx, attr))
    }

    pub fn upsert_attr(
        &mut self,
        group_id: u16,
        varid: c_int,
        attr: NcAttribute,
    ) -> Result<(), c_int> {
        if varid == NC_GLOBAL {
            let grp = self.group_entry_mut(group_id)?;
            if let Some(&idx) = grp.att_by_name.get(&attr.name) {
                grp.attrs[idx] = attr;
            } else {
                let idx = grp.attrs.len();
                grp.att_by_name.insert(attr.name.clone(), idx);
                grp.attrs.push(attr);
            }
        } else {
            let slot = self.var_slot(group_id, varid)?;
            let var = &mut self.vars[slot];
            if let Some(&idx) = var.att_by_name.get(&attr.name) {
                var.attrs[idx] = attr;
            } else {
                let idx = var.attrs.len();
                var.att_by_name.insert(attr.name.clone(), idx);
                var.attrs.push(attr);
            }
        }
        self.dirty_snapshot = true;
        Ok(())
    }

    pub fn flush_pending_vars(&mut self) -> Result<(), c_int> {
        let pending = std::mem::take(&mut self.pending_vars);
        if pending.is_empty() {
            return Ok(());
        }
        for var in pending {
            let spec = AppendVariableSpec {
                name: var.full_path.clone(),
                dim_names: var.dim_names,
                dtype: var.dtype.clone(),
                chunk_shape: var.chunk_shape,
                shuffle: var.shuffle,
                deflate_level: var.deflate_level,
                fletcher32: var.fletcher32,
                fill_mode: if var.no_fill {
                    NcFillMode::NoFill
                } else {
                    NcFillMode::Fill
                },
                fill_time: var.no_fill.then_some(NcFillTime::Never),
                fill_value_le: var.fill_value_le,
                committed_datatype: None,
                attributes: var.attrs.clone(),
            };
            let mut extra_filters = Vec::new();
            if let Some(level) = var.zstd_level {
                extra_filters.push(H5FilterDescription {
                    id: H5_FILTER_ZSTD,
                    name: Some("zstd".to_owned()),
                    client_data: vec![level as u32],
                });
            }
            self.appender_mut()?
                .add_variable_raw_le_with_options(&spec, None, &extra_filters, var.endianness)
                .map_err(|e| map_writer_error(&e))?;
            let slot = self.vars.len();
            let att_by_name = var
                .attrs
                .iter()
                .enumerate()
                .map(|(i, a)| (a.name.clone(), i))
                .collect();
            let grp = self.group_entry_mut(var.group_id)?;
            let local_vid = grp.var_ids.len();
            grp.var_ids.push(slot);
            grp.var_by_name.insert(var.name.clone(), local_vid);
            self.vars.push(Nc4EditVar {
                name: var.name,
                full_path: var.full_path,
                dtype: var.dtype,
                dim_ids: var.dim_ids,
                attrs: var.attrs,
                att_by_name,
            });
        }
        self.dirty_snapshot = true;
        Ok(())
    }

    pub fn pending_var_index(&self, group_id: u16, varid: c_int) -> Result<Option<usize>, c_int> {
        if varid < 0 {
            return Err(NC_ENOTVAR);
        }
        let base_len = self.group_entry(group_id)?.var_ids.len();
        let uid = varid as usize;
        if uid < base_len {
            return Ok(None);
        }
        let rel = uid - base_len;
        let matching = self
            .pending_vars
            .iter()
            .enumerate()
            .filter(|(_, pv)| pv.group_id == group_id)
            .nth(rel)
            .map(|(idx, _)| idx)
            .ok_or(NC_ENOTVAR)?;
        Ok(Some(matching))
    }

    pub fn pending_vars_in_group(&self, group_id: u16) -> usize {
        self.pending_vars
            .iter()
            .filter(|pv| pv.group_id == group_id)
            .count()
    }
}

/// Polymorphic open NetCDF handle stored in the global handle table.
#[derive(Clone)]
pub enum OpenHandle {
    Read(Arc<OpenFile>),
    Write(Arc<Mutex<WriteSession>>),
    EditClassic(Arc<Mutex<ClassicEditSession>>),
    #[cfg(feature = "netcdf4")]
    EditNc4(Arc<Mutex<Nc4EditSession>>),
}

/// Resolved read-capable handle used by `nc_get_*` functions.
pub enum ReadTarget {
    OpenFile(Arc<OpenFile>),
    ClassicEdit(Arc<Mutex<ClassicEditSession>>),
}

/// Resolved writable handle used by `nc_def_*` / `nc_put_*` functions.
pub enum WritableHandle {
    Write(Arc<Mutex<WriteSession>>),
    EditClassic(Arc<Mutex<ClassicEditSession>>),
    #[cfg(feature = "netcdf4")]
    EditNc4(Arc<Mutex<Nc4EditSession>>),
}

struct HandleTable {
    next_file_id: u16,
    files: HashMap<u16, OpenHandle>,
}

impl HandleTable {
    fn new() -> Self {
        Self {
            next_file_id: 1,
            files: HashMap::new(),
        }
    }

    fn insert(&mut self, handle: OpenHandle) -> Result<c_int, c_int> {
        if self.files.len() >= usize::from(MAX_FILE_ID) {
            return Err(NC_ENOMEM);
        }
        let mut candidate = self.next_file_id;
        loop {
            if let std::collections::hash_map::Entry::Vacant(entry) = self.files.entry(candidate) {
                entry.insert(handle);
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

/// Insert an already-opened read-only file into the global table and return its root `ncid`.
pub fn insert_file(open_file: OpenFile) -> Result<c_int, c_int> {
    let mut table = HANDLES.write().unwrap_or_else(|e| e.into_inner());
    table.insert(OpenHandle::Read(Arc::new(open_file)))
}

/// Insert a newly created write session into the global table and return its root `ncid`.
pub fn insert_write_session(session: WriteSession) -> Result<c_int, c_int> {
    let mut table = HANDLES.write().unwrap_or_else(|e| e.into_inner());
    table.insert(OpenHandle::Write(Arc::new(Mutex::new(session))))
}

/// Insert an in-place Classic read-write session into the global table.
pub fn insert_edit_classic_session(session: ClassicEditSession) -> Result<c_int, c_int> {
    let mut table = HANDLES.write().unwrap_or_else(|e| e.into_inner());
    table.insert(OpenHandle::EditClassic(Arc::new(Mutex::new(session))))
}

/// Insert an in-place NetCDF-4 read-write session into the global table.
#[cfg(feature = "netcdf4")]
pub fn insert_edit_nc4_session(session: Nc4EditSession) -> Result<c_int, c_int> {
    let mut table = HANDLES.write().unwrap_or_else(|e| e.into_inner());
    table.insert(OpenHandle::EditNc4(Arc::new(Mutex::new(session))))
}

/// Clone the `OpenHandle` and `group_id` for `ncid`, dropping the global lock before I/O.
pub fn lookup_handle(ncid: c_int) -> Result<(OpenHandle, u16), c_int> {
    let (file_id, group_id) = decode_ncid(ncid)?;
    let handle = {
        let table = HANDLES.read().unwrap_or_else(|e| e.into_inner());
        table.files.get(&file_id).cloned().ok_or(NC_EBADID)?
    };
    match &handle {
        OpenHandle::Read(file) => {
            if usize::from(group_id) >= file.groups.len() {
                return Err(NC_EBADGRPID);
            }
        }
        OpenHandle::Write(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            if usize::from(group_id) >= guard.groups.len() {
                return Err(NC_EBADGRPID);
            }
        }
        OpenHandle::EditClassic(_) => {
            if group_id != 0 {
                return Err(NC_EBADGRPID);
            }
        }
        #[cfg(feature = "netcdf4")]
        OpenHandle::EditNc4(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            if usize::from(group_id) >= guard.groups.len() {
                return Err(NC_EBADGRPID);
            }
        }
    }
    Ok((handle, group_id))
}

/// Look up a read-capable handle; returns `NC_EINDEFINE` or `NC_ECANTREAD` for write handles.
pub fn lookup_read_target(ncid: c_int) -> Result<(ReadTarget, u16), c_int> {
    let (handle, group_id) = lookup_handle(ncid)?;
    match handle {
        OpenHandle::Read(file) => Ok((ReadTarget::OpenFile(file), group_id)),
        OpenHandle::EditClassic(session) => {
            {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.editor()?.in_define_mode() {
                    return Err(NC_EINDEFINE);
                }
            }
            Ok((ReadTarget::ClassicEdit(session), group_id))
        }
        #[cfg(feature = "netcdf4")]
        OpenHandle::EditNc4(session) => {
            let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
            if guard.in_define_mode {
                return Err(NC_EINDEFINE);
            }
            guard.refresh_snapshot()?;
            let snap_gid = guard.snapshot_gid_for_group_id(group_id)?;
            Ok((ReadTarget::OpenFile(Arc::clone(&guard.snapshot)), snap_gid))
        }
        OpenHandle::Write(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            if guard.in_define_mode {
                Err(NC_EINDEFINE)
            } else {
                Err(NC_ECANTREAD)
            }
        }
    }
}

/// Look up any writable handle, returning `(WritableHandle, file_id, group_id)` or `NC_EPERM` for read-only handles.
pub fn lookup_writable_handle(ncid: c_int) -> Result<(WritableHandle, u16, u16), c_int> {
    let (file_id, _) = decode_ncid(ncid)?;
    let (handle, group_id) = lookup_handle(ncid)?;
    match handle {
        OpenHandle::Read(_) => Err(NC_EPERM),
        OpenHandle::Write(session) => Ok((WritableHandle::Write(session), file_id, group_id)),
        OpenHandle::EditClassic(session) => {
            Ok((WritableHandle::EditClassic(session), file_id, group_id))
        }
        #[cfg(feature = "netcdf4")]
        OpenHandle::EditNc4(session) => Ok((WritableHandle::EditNc4(session), file_id, group_id)),
    }
}

/// Remove the file identified by a root `ncid`, invalidating all its group IDs.
pub fn remove_file(ncid: c_int) -> Result<OpenHandle, c_int> {
    let (file_id, group_id) = decode_ncid(ncid)?;
    if group_id != 0 {
        return Err(NC_EBADID);
    }
    let removed = {
        let mut table = HANDLES.write().unwrap_or_else(|e| e.into_inner());
        table.files.remove(&file_id)
    };
    removed.ok_or(NC_EBADID)
}
