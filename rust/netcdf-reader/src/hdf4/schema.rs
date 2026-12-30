//! HDF4-SD schema builder matching `Unidata/netcdf-c` `libhdf4` conventions.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use hdf5_reader::storage::Storage;
use hdf5_reader::SecurityLimits;

use crate::error::{Error, Result};
use crate::text::{decode_bytes_lossless, trim_trailing_nuls};
use crate::types::{
    NcAttrValue, NcAttribute, NcByteOrder, NcDimension, NcGroup, NcType, NcVariable,
};

use super::dd::DdIndex;
use super::storage::{parse_dd_layout, read_tag_ref_bytes, Hdf4VarLayout};
use super::tags::{
    decode_attr_vdata, decode_bytes_as_attr_value, decode_dimval_size, parse_cal, parse_dftag_nt,
    parse_sdd, parse_tag_ref_list, parse_vdata_header, parse_vgroup, VgroupInfo, DFTAG_CAL,
    DFTAG_FV, DFTAG_NDG, DFTAG_NT, DFTAG_SD, DFTAG_SDC, DFTAG_SDD, DFTAG_SDF, DFTAG_SDG, DFTAG_SDL,
    DFTAG_SDS, DFTAG_SDU, DFTAG_VG, DFTAG_VH, DFTAG_VS,
};

#[derive(Debug)]
pub(crate) struct Hdf4VarMeta {
    pub(crate) byte_order: NcByteOrder,
    pub(crate) layout: Hdf4VarLayout,
}

pub(crate) struct Hdf4Schema {
    pub(crate) root_group: NcGroup,
    pub(crate) vars_by_path: HashMap<String, Arc<Hdf4VarMeta>>,
}

struct CachedVarVgroup {
    var: NcVariable,
    meta: Arc<Hdf4VarMeta>,
    dim_refs: Vec<u16>,
}

fn is_internal_vgroup_class(cls: &str) -> bool {
    matches!(
        cls,
        "CDF0.0"
            | "Dim0.0"
            | "UDim0.0"
            | "Var0.0"
            | "DimVal0.0"
            | "DimVal0.1"
            | "SDSC0.0"
            | "Attr0.0"
            | "RIG0.0"
            | "RI0.0"
    ) || cls.starts_with("_HDF_CHK_TBL_")
}

fn is_internal_vdata_class(cls: &str) -> bool {
    matches!(
        cls,
        "DimVal0.0" | "DimVal0.1" | "SDSC0.0" | "SDSVar" | "CoordVar" | "RIG0.0" | "RI0.0"
    ) || cls.starts_with("_HDF_CHK_TBL_")
}

fn read_vgroup(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    vg_ref: u16,
    limits: &SecurityLimits,
) -> Result<VgroupInfo> {
    let bytes = read_tag_ref_bytes(storage, dd_index, DFTAG_VG, vg_ref, limits, 4 * 1024 * 1024)?;
    parse_vgroup(&bytes)
}

fn read_attr_vdata(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    vh_ref: u16,
    limits: &SecurityLimits,
) -> Result<Option<NcAttribute>> {
    let vh_bytes = read_tag_ref_bytes(storage, dd_index, DFTAG_VH, vh_ref, limits, 1024 * 1024)?;
    let vh = parse_vdata_header(&vh_bytes)?;
    if vh.class != "Attr0.0" {
        if is_internal_vdata_class(&vh.class) {
            return Ok(None);
        }
        return Ok(None);
    }
    let vs_bytes = if vh.nentries == 0 || vh.vsize == 0 {
        Vec::new()
    } else if dd_index
        .get(DFTAG_VS, vh_ref)
        .is_some_and(|d| !d.is_unwritten())
    {
        read_tag_ref_bytes(
            storage,
            dd_index,
            DFTAG_VS,
            vh_ref,
            limits,
            64 * 1024 * 1024,
        )?
    } else {
        Vec::new()
    };
    Ok(Some(decode_attr_vdata(&vh, &vs_bytes)?))
}

fn read_dim_vgroup(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    vg_ref: u16,
    vg: &VgroupInfo,
    limits: &SecurityLimits,
) -> Result<NcDimension> {
    let is_unlimited = vg.class == "UDim0.0";
    let mut size = 0u64;
    for &(tag, ref_id) in &vg.members {
        if tag == DFTAG_VH {
            let vh_bytes =
                read_tag_ref_bytes(storage, dd_index, DFTAG_VH, ref_id, limits, 1024 * 1024)?;
            let vh = parse_vdata_header(&vh_bytes)?;
            if vh.class == "DimVal0.0" || vh.class == "DimVal0.1" {
                if let Some(vs_dd) = dd_index.get(DFTAG_VS, ref_id) {
                    if !vs_dd.is_unwritten() {
                        let vs_bytes = read_tag_ref_bytes(
                            storage,
                            dd_index,
                            DFTAG_VS,
                            ref_id,
                            limits,
                            1024 * 1024,
                        )?;
                        size = decode_dimval_size(&vh, &vs_bytes)?;
                        break;
                    }
                }
            }
        }
    }
    let _ = vg_ref;
    Ok(NcDimension {
        name: vg.name.clone(),
        size,
        is_unlimited,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared HDF4 DFTAG_FV / DFTAG_CAL attribute decoder across Var0.0 and NDG schemas"
)]
fn append_fv_and_cal_attrs(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    limits: &SecurityLimits,
    dtype: &NcType,
    byte_order: NcByteOrder,
    fv_ref: Option<u16>,
    cal_ref: Option<u16>,
    attributes: &mut Vec<NcAttribute>,
) {
    if let Some(r) = fv_ref {
        if !attributes.iter().any(|a| a.name == "_FillValue") {
            if let Ok(fv_bytes) = read_tag_ref_bytes(storage, dd_index, DFTAG_FV, r, limits, 64) {
                if let Ok(val) = decode_bytes_as_attr_value(&fv_bytes, dtype, byte_order) {
                    attributes.push(NcAttribute {
                        name: "_FillValue".to_string(),
                        value: val,
                    });
                }
            }
        }
    }

    if let Some(r) = cal_ref {
        if let Ok(cal_bytes) = read_tag_ref_bytes(storage, dd_index, DFTAG_CAL, r, limits, 128) {
            if let Ok(cal) = parse_cal(&cal_bytes) {
                if !attributes.iter().any(|a| a.name == "scale_factor") {
                    attributes.push(NcAttribute {
                        name: "scale_factor".to_string(),
                        value: NcAttrValue::Doubles(vec![cal.scale_factor]),
                    });
                }
                if !attributes.iter().any(|a| a.name == "add_offset") {
                    attributes.push(NcAttribute {
                        name: "add_offset".to_string(),
                        value: NcAttrValue::Doubles(vec![cal.add_offset]),
                    });
                }
            }
        }
    }
}

type ParsedVarVgroup = (NcVariable, Hdf4VarMeta, Vec<(u16, NcDimension)>);

fn parse_var_vgroup(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    vg: &VgroupInfo,
    dim_map: &HashMap<u16, NcDimension>,
    vg_cache: &HashMap<u16, VgroupInfo>,
    limits: &SecurityLimits,
    synth_dim_counter: &mut usize,
) -> Result<ParsedVarVgroup> {
    let mut sdd_ref = None;
    let mut nt_ref = None;
    let mut sd_ref = None;
    let mut ndg_ref = None;
    let mut cal_ref = None;
    let mut fv_ref = None;
    let mut dim_vg_refs = Vec::new();
    let mut attributes = Vec::new();

    for &(tag, ref_id) in &vg.members {
        match tag {
            DFTAG_VG => {
                if let Some(child_vg) = vg_cache.get(&ref_id) {
                    if child_vg.class == "Dim0.0" || child_vg.class == "UDim0.0" {
                        dim_vg_refs.push(ref_id);
                    }
                }
            }
            DFTAG_SDD => sdd_ref = Some(ref_id),
            DFTAG_NT => nt_ref = Some(ref_id),
            DFTAG_SD => sd_ref = Some(ref_id),
            DFTAG_NDG => ndg_ref = Some(ref_id),
            DFTAG_CAL => cal_ref = Some(ref_id),
            DFTAG_FV => fv_ref = Some(ref_id),
            DFTAG_VH if attributes.len() < limits.max_attrs_per_object => {
                if let Some(attr) = read_attr_vdata(storage, dd_index, ref_id, limits)? {
                    attributes.push(attr);
                }
            }
            _ => {}
        }
    }

    let sdd = match sdd_ref {
        Some(r) => {
            let bytes = read_tag_ref_bytes(storage, dd_index, DFTAG_SDD, r, limits, 1024 * 1024)?;
            Some(parse_sdd(&bytes)?)
        }
        None => None,
    };

    if let Some(r) = ndg_ref {
        if let Ok(ndg_bytes) =
            read_tag_ref_bytes(storage, dd_index, DFTAG_NDG, r, limits, 1024 * 1024)
        {
            if let Ok(pairs) = parse_tag_ref_list(&ndg_bytes) {
                for (t, rf) in pairs {
                    match t {
                        DFTAG_SD if sd_ref.is_none() => sd_ref = Some(rf),
                        DFTAG_NT if nt_ref.is_none() => nt_ref = Some(rf),
                        DFTAG_CAL if cal_ref.is_none() => cal_ref = Some(rf),
                        DFTAG_FV if fv_ref.is_none() => fv_ref = Some(rf),
                        _ => {}
                    }
                }
            }
        }
    }

    let eff_nt_ref = nt_ref.or_else(|| sdd.as_ref().map(|s| s.data_nt_ref.1));
    let (dtype, byte_order) = match eff_nt_ref {
        Some(r) => {
            let nt_bytes = read_tag_ref_bytes(storage, dd_index, DFTAG_NT, r, limits, 64)?;
            parse_dftag_nt(&nt_bytes)?
        }
        None => (NcType::Float, NcByteOrder::Big),
    };

    append_fv_and_cal_attrs(
        storage,
        dd_index,
        limits,
        &dtype,
        byte_order,
        fv_ref,
        cal_ref,
        &mut attributes,
    );

    let mut dimensions = Vec::new();
    let mut updated_dims = Vec::new();
    let sdd_dims = sdd.as_ref().map(|s| s.dims.as_slice()).unwrap_or(&[]);

    if !dim_vg_refs.is_empty() {
        for (ax, &dref) in dim_vg_refs.iter().enumerate() {
            let mut dim = dim_map.get(&dref).cloned().unwrap_or_else(|| {
                let id = *synth_dim_counter;
                *synth_dim_counter += 1;
                NcDimension {
                    name: format!("fakeDim{id}"),
                    size: sdd_dims.get(ax).copied().map_or(0, u64::from),
                    is_unlimited: false,
                }
            });
            if let Some(&sdd_sz) = sdd_dims.get(ax) {
                let sdd_u64 = u64::from(sdd_sz);
                if dim.is_unlimited || dim.size == 0 {
                    dim.size = dim.size.max(sdd_u64);
                }
            }
            updated_dims.push((dref, dim.clone()));
            dimensions.push(dim);
        }
    } else {
        for &sdd_sz in sdd_dims {
            let id = *synth_dim_counter;
            *synth_dim_counter += 1;
            dimensions.push(NcDimension {
                name: format!("fakeDim{id}"),
                size: u64::from(sdd_sz),
                is_unlimited: false,
            });
        }
    }

    let sd_dd = sd_ref.and_then(|r| dd_index.get(DFTAG_SD, r));
    let layout = parse_dd_layout(storage, dd_index, sd_dd, limits)?;
    let chunk_shape = layout.chunk_shape();
    let data_offset = sd_dd
        .filter(|d| !d.is_unwritten())
        .map_or(0, |d| u64::from(d.offset));
    let data_size = sd_dd
        .filter(|d| !d.is_unwritten())
        .map_or(0, |d| u64::from(d.length));
    let is_record_var = dimensions.first().is_some_and(|d| d.is_unlimited);

    let var = NcVariable {
        name: vg.name.clone(),
        dimensions,
        dtype,
        attributes,
        data_offset,
        _data_size: data_size,
        is_record_var,
        record_size: 0,
        chunk_shape,
    };

    Ok((var, Hdf4VarMeta { byte_order, layout }, updated_dims))
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared Var0.0 Vgroup parser and attachment helper"
)]
fn attach_var_vgroup(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    var_vg_ref: u16,
    group_path: &str,
    vg_cache: &HashMap<u16, VgroupInfo>,
    dim_map: &mut HashMap<u16, NcDimension>,
    parsed_vars: &mut HashMap<u16, CachedVarVgroup>,
    local_dim_refs: &mut Vec<u16>,
    seen_var_names: &mut HashSet<String>,
    vars_by_path: &mut HashMap<String, Arc<Hdf4VarMeta>>,
    variables: &mut Vec<NcVariable>,
    limits: &SecurityLimits,
    synth_dim_counter: &mut usize,
) -> Result<()> {
    let entry = match parsed_vars.entry(var_vg_ref) {
        Entry::Occupied(o) => o.into_mut(),
        Entry::Vacant(v) => {
            let Some(var_vg) = vg_cache.get(&var_vg_ref) else {
                return Ok(());
            };
            let mut dim_refs = Vec::new();
            for &(mtag, mref) in &var_vg.members {
                if mtag == DFTAG_VG {
                    if let Some(mvg) = vg_cache.get(&mref) {
                        if mvg.class == "Dim0.0" || mvg.class == "UDim0.0" {
                            dim_refs.push(mref);
                        }
                    }
                }
            }
            let (var, meta, updated) = parse_var_vgroup(
                storage,
                dd_index,
                var_vg,
                dim_map,
                vg_cache,
                limits,
                synth_dim_counter,
            )?;
            for (dref, dim) in updated {
                dim_map.insert(dref, dim);
            }
            v.insert(CachedVarVgroup {
                var,
                meta: Arc::new(meta),
                dim_refs,
            })
        }
    };
    local_dim_refs.extend_from_slice(&entry.dim_refs);
    if seen_var_names.insert(entry.var.name.clone()) {
        let var_path = if group_path.is_empty() {
            entry.var.name.clone()
        } else {
            format!("{group_path}/{}", entry.var.name)
        };
        vars_by_path
            .entry(var_path)
            .or_insert_with(|| Arc::clone(&entry.meta));
        variables.push(entry.var.clone());
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive HDF4 Vgroup hierarchy traversal with cycle and depth limits"
)]
fn build_vgroup_tree(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    vg_ref: u16,
    group_name: String,
    group_path: &str,
    vg_cache: &HashMap<u16, VgroupInfo>,
    ndg_to_var_vg: &HashMap<u16, u16>,
    dim_map: &mut HashMap<u16, NcDimension>,
    parsed_vars: &mut HashMap<u16, CachedVarVgroup>,
    vars_by_path: &mut HashMap<String, Arc<Hdf4VarMeta>>,
    visited_vgroups: &mut HashSet<u16>,
    depth: usize,
    limits: &SecurityLimits,
    synth_dim_counter: &mut usize,
) -> Result<NcGroup> {
    if depth > limits.max_group_depth {
        return Err(Error::InvalidData(format!(
            "HDF4 Vgroup nesting depth exceeds limit ({})",
            limits.max_group_depth
        )));
    }
    if !visited_vgroups.insert(vg_ref) {
        return Err(Error::InvalidData(format!(
            "cycle detected in HDF4 Vgroup hierarchy at ref={vg_ref}"
        )));
    }
    let vg = vg_cache
        .get(&vg_ref)
        .ok_or_else(|| Error::InvalidData(format!("missing HDF4 Vgroup ref={vg_ref}")))?;

    let mut local_dim_refs: Vec<u16> = Vec::new();
    let mut attributes = Vec::new();
    let mut variables = Vec::new();
    let mut child_groups = Vec::new();
    let mut seen_var_names: HashSet<String> = HashSet::new();
    let mut seen_child_group_names: HashSet<String> = HashSet::new();

    // Pre-register any Dim0.0 / UDim0.0 declared in this group.
    for &(tag, ref_id) in &vg.members {
        if tag == DFTAG_VG {
            if let Some(child_vg) = vg_cache.get(&ref_id) {
                if (child_vg.class == "Dim0.0" || child_vg.class == "UDim0.0")
                    && !dim_map.contains_key(&ref_id)
                {
                    let dim = read_dim_vgroup(storage, dd_index, ref_id, child_vg, limits)?;
                    dim_map.insert(ref_id, dim);
                    local_dim_refs.push(ref_id);
                } else if child_vg.class == "Dim0.0" || child_vg.class == "UDim0.0" {
                    local_dim_refs.push(ref_id);
                }
            }
        }
    }

    let is_cdf_root = vg.class == "CDF0.0";

    for &(tag, ref_id) in &vg.members {
        match tag {
            DFTAG_VH if attributes.len() < limits.max_attrs_per_object => {
                if let Some(attr) = read_attr_vdata(storage, dd_index, ref_id, limits)? {
                    attributes.push(attr);
                }
            }
            DFTAG_NDG | DFTAG_SDG if !is_cdf_root => {
                if let Some(&var_vg_ref) = ndg_to_var_vg.get(&ref_id) {
                    attach_var_vgroup(
                        storage,
                        dd_index,
                        var_vg_ref,
                        group_path,
                        vg_cache,
                        dim_map,
                        parsed_vars,
                        &mut local_dim_refs,
                        &mut seen_var_names,
                        vars_by_path,
                        &mut variables,
                        limits,
                        synth_dim_counter,
                    )?;
                }
            }
            DFTAG_VG => {
                let Some(child_vg) = vg_cache.get(&ref_id) else {
                    continue;
                };
                if child_vg.class == "Var0.0" {
                    attach_var_vgroup(
                        storage,
                        dd_index,
                        ref_id,
                        group_path,
                        vg_cache,
                        dim_map,
                        parsed_vars,
                        &mut local_dim_refs,
                        &mut seen_var_names,
                        vars_by_path,
                        &mut variables,
                        limits,
                        synth_dim_counter,
                    )?;
                } else if !is_internal_vgroup_class(&child_vg.class)
                    && !visited_vgroups.contains(&ref_id)
                {
                    if seen_child_group_names.contains(&child_vg.name) {
                        continue;
                    }
                    let child_path = if group_path.is_empty() {
                        child_vg.name.clone()
                    } else {
                        format!("{group_path}/{}", child_vg.name)
                    };
                    let sub = build_vgroup_tree(
                        storage,
                        dd_index,
                        ref_id,
                        child_vg.name.clone(),
                        &child_path,
                        vg_cache,
                        ndg_to_var_vg,
                        dim_map,
                        parsed_vars,
                        vars_by_path,
                        visited_vgroups,
                        depth + 1,
                        limits,
                        synth_dim_counter,
                    )?;
                    seen_child_group_names.insert(sub.name.clone());
                    child_groups.push(sub);
                }
            }
            _ => {}
        }
    }

    let mut seen_dim_names: HashSet<String> = HashSet::new();
    let mut dimensions = Vec::new();
    for dref in local_dim_refs {
        if let Some(dim) = dim_map.get(&dref) {
            if seen_dim_names.insert(dim.name.clone()) {
                dimensions.push(dim.clone());
            }
        }
    }
    for var in &variables {
        for dim in &var.dimensions {
            if seen_dim_names.insert(dim.name.clone()) {
                dimensions.push(dim.clone());
            }
        }
    }

    Ok(NcGroup {
        name: group_name,
        dimensions,
        variables,
        attributes,
        groups: child_groups,
    })
}

fn split_nul_strings(bytes: &[u8]) -> Vec<String> {
    bytes
        .split(|&b| b == 0)
        .map(|s| decode_bytes_lossless(trim_trailing_nuls(s), None))
        .collect()
}

fn build_standalone_ndg_schema(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    limits: &SecurityLimits,
) -> Result<Option<Hdf4Schema>> {
    let mut ndg_dds: Vec<_> = dd_index.all_with_tag(DFTAG_NDG).copied().collect();
    if ndg_dds.is_empty() {
        ndg_dds = dd_index.all_with_tag(DFTAG_SDG).copied().collect();
    }
    if ndg_dds.is_empty() {
        return Ok(None);
    }

    let mut dimensions = Vec::new();
    let mut variables = Vec::new();
    let mut vars_by_path = HashMap::new();
    let mut synth_dim_counter = 0usize;
    let mut seen_sd_refs: HashSet<u16> = HashSet::new();
    let mut seen_var_names: HashSet<String> = HashSet::new();

    for (idx, ndg_dd) in ndg_dds.iter().enumerate() {
        if ndg_dd.is_unwritten() {
            continue;
        }
        let pairs = parse_tag_ref_list(&dd_index.read_dd_payload(storage, ndg_dd, 1024 * 1024)?)?;
        let mut sdd_ref = None;
        let mut nt_ref = None;
        let mut sd_ref = None;
        let mut sdl_ref = None;
        let mut sdu_ref = None;
        let mut sdf_ref = None;
        let mut sdc_ref = None;
        let mut sds_ref = None;
        let mut cal_ref = None;
        let mut fv_ref = None;

        for (t, r) in pairs {
            match t {
                DFTAG_SDD => sdd_ref = Some(r),
                DFTAG_NT => nt_ref = Some(r),
                DFTAG_SD => sd_ref = Some(r),
                DFTAG_SDL => sdl_ref = Some(r),
                DFTAG_SDU => sdu_ref = Some(r),
                DFTAG_SDF => sdf_ref = Some(r),
                DFTAG_SDC => sdc_ref = Some(r),
                DFTAG_SDS => sds_ref = Some(r),
                DFTAG_CAL => cal_ref = Some(r),
                DFTAG_FV => fv_ref = Some(r),
                _ => {}
            }
        }
        if let Some(sr) = sd_ref {
            if !seen_sd_refs.insert(sr) {
                continue;
            }
        }
        let Some(sr) = sdd_ref else {
            continue;
        };
        let sdd = parse_sdd(&read_tag_ref_bytes(
            storage,
            dd_index,
            DFTAG_SDD,
            sr,
            limits,
            1024 * 1024,
        )?)?;
        let eff_nt_ref = nt_ref.unwrap_or(sdd.data_nt_ref.1);
        let (dtype, byte_order) = parse_dftag_nt(&read_tag_ref_bytes(
            storage, dd_index, DFTAG_NT, eff_nt_ref, limits, 64,
        )?)?;

        let labels = sdl_ref
            .and_then(|r| {
                read_tag_ref_bytes(storage, dd_index, DFTAG_SDL, r, limits, 1024 * 1024).ok()
            })
            .map(|b| split_nul_strings(&b))
            .unwrap_or_default();
        let units = sdu_ref
            .and_then(|r| {
                read_tag_ref_bytes(storage, dd_index, DFTAG_SDU, r, limits, 1024 * 1024).ok()
            })
            .map(|b| split_nul_strings(&b))
            .unwrap_or_default();
        let formats = sdf_ref
            .and_then(|r| {
                read_tag_ref_bytes(storage, dd_index, DFTAG_SDF, r, limits, 1024 * 1024).ok()
            })
            .map(|b| split_nul_strings(&b))
            .unwrap_or_default();

        let var_name = labels
            .first()
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("sds_{idx}"));
        if !seen_var_names.insert(var_name.clone()) {
            continue;
        }

        let mut attributes = Vec::new();
        if let Some(u) = units.first().filter(|s| !s.is_empty()) {
            attributes.push(NcAttribute {
                name: "units".to_string(),
                value: NcAttrValue::Chars(u.clone()),
            });
        }
        if let Some(f) = formats.first().filter(|s| !s.is_empty()) {
            attributes.push(NcAttribute {
                name: "format".to_string(),
                value: NcAttrValue::Chars(f.clone()),
            });
        }
        if let Some(r) = sdc_ref {
            if let Ok(b) = read_tag_ref_bytes(storage, dd_index, DFTAG_SDC, r, limits, 4096) {
                let cs = decode_bytes_lossless(trim_trailing_nuls(&b), None);
                if !cs.is_empty() {
                    attributes.push(NcAttribute {
                        name: "coordsys".to_string(),
                        value: NcAttrValue::Chars(cs),
                    });
                }
            }
        }
        append_fv_and_cal_attrs(
            storage,
            dd_index,
            limits,
            &dtype,
            byte_order,
            fv_ref,
            cal_ref,
            &mut attributes,
        );

        let mut var_dims = Vec::with_capacity(sdd.dims.len());
        for (ax, &dsz) in sdd.dims.iter().enumerate() {
            let dim_name = labels
                .get(ax + 1)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| {
                    let id = synth_dim_counter;
                    synth_dim_counter += 1;
                    format!("fakeDim{id}")
                });
            let dim = NcDimension {
                name: dim_name,
                size: u64::from(dsz),
                is_unlimited: false,
            };
            if !dimensions.iter().any(|d: &NcDimension| d.name == dim.name) {
                dimensions.push(dim.clone());
            }
            var_dims.push(dim);
        }

        // Ignore DFTAG_SDS scale bytes for variable payload, though dims are named cleanly.
        let _ = sds_ref;

        let sd_dd = sd_ref.and_then(|r| dd_index.get(DFTAG_SD, r));
        let layout = parse_dd_layout(storage, dd_index, sd_dd, limits)?;
        let chunk_shape = layout.chunk_shape();
        let data_offset = sd_dd
            .filter(|d| !d.is_unwritten())
            .map_or(0, |d| u64::from(d.offset));
        let data_size = sd_dd
            .filter(|d| !d.is_unwritten())
            .map_or(0, |d| u64::from(d.length));

        vars_by_path
            .entry(var_name.clone())
            .or_insert_with(|| Arc::new(Hdf4VarMeta { byte_order, layout }));
        variables.push(NcVariable {
            name: var_name,
            dimensions: var_dims,
            dtype,
            attributes,
            data_offset,
            _data_size: data_size,
            is_record_var: false,
            record_size: 0,
            chunk_shape,
        });
    }

    if variables.is_empty() {
        return Ok(None);
    }

    Ok(Some(Hdf4Schema {
        root_group: NcGroup {
            name: "/".to_string(),
            dimensions,
            variables,
            attributes: Vec::new(),
            groups: Vec::new(),
        },
        vars_by_path,
    }))
}

/// Build the full NetCDF schema for an HDF4-SD file.
pub(crate) fn build_hdf4_schema(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    limits: &SecurityLimits,
) -> Result<Hdf4Schema> {
    let mut vg_cache: HashMap<u16, VgroupInfo> = HashMap::new();
    let mut cdf_roots: Vec<u16> = Vec::new();
    let mut var_vgs: Vec<u16> = Vec::new();
    let mut dim_vgs: Vec<u16> = Vec::new();
    let mut child_vg_refs: HashSet<u16> = HashSet::new();
    let mut ndg_to_var_vg: HashMap<u16, u16> = HashMap::new();

    for dd in dd_index.all_with_tag(DFTAG_VG) {
        if dd.is_unwritten() {
            continue;
        }
        let info = read_vgroup(storage, dd_index, dd.ref_id, limits)?;
        match info.class.as_str() {
            "CDF0.0" => cdf_roots.push(dd.ref_id),
            "Var0.0" => {
                var_vgs.push(dd.ref_id);
                for &(tag, ref_id) in &info.members {
                    if tag == DFTAG_NDG || tag == DFTAG_SDG {
                        ndg_to_var_vg.entry(ref_id).or_insert(dd.ref_id);
                    }
                }
            }
            "Dim0.0" | "UDim0.0" => dim_vgs.push(dd.ref_id),
            _ => {}
        }
        for &(tag, ref_id) in &info.members {
            if tag == DFTAG_VG {
                child_vg_refs.insert(ref_id);
            }
        }
        vg_cache.insert(dd.ref_id, info);
    }

    let mut user_root_vgs: Vec<u16> = vg_cache
        .iter()
        .filter(|(r, vg)| !is_internal_vgroup_class(&vg.class) && !child_vg_refs.contains(r))
        .map(|(&r, _)| r)
        .collect();
    user_root_vgs.sort_unstable();

    if let Some(&root_ref) = cdf_roots.first() {
        let mut dim_map = HashMap::new();
        for &dref in &dim_vgs {
            if let Some(dvg) = vg_cache.get(&dref) {
                dim_map.insert(dref, read_dim_vgroup(storage, dd_index, dref, dvg, limits)?);
            }
        }
        let mut vars_by_path = HashMap::new();
        let mut visited_vgroups = HashSet::new();
        let mut parsed_vars = HashMap::new();
        let mut synth_dim_counter = 0usize;

        let mut root_group = build_vgroup_tree(
            storage,
            dd_index,
            root_ref,
            "/".to_string(),
            "",
            &vg_cache,
            &ndg_to_var_vg,
            &mut dim_map,
            &mut parsed_vars,
            &mut vars_by_path,
            &mut visited_vgroups,
            0,
            limits,
            &mut synth_dim_counter,
        )?;
        let mut seen_root_group_names: HashSet<String> =
            root_group.groups.iter().map(|g| g.name.clone()).collect();

        for uref in user_root_vgs {
            if visited_vgroups.contains(&uref) {
                continue;
            }
            let Some(uvg) = vg_cache.get(&uref) else {
                continue;
            };
            if seen_root_group_names.contains(&uvg.name) {
                continue;
            }
            let sub = build_vgroup_tree(
                storage,
                dd_index,
                uref,
                uvg.name.clone(),
                &uvg.name,
                &vg_cache,
                &ndg_to_var_vg,
                &mut dim_map,
                &mut parsed_vars,
                &mut vars_by_path,
                &mut visited_vgroups,
                1,
                limits,
                &mut synth_dim_counter,
            )?;
            if !sub.variables.is_empty() || !sub.groups.is_empty() {
                seen_root_group_names.insert(sub.name.clone());
                root_group.groups.push(sub);
            }
        }
        if vars_by_path.is_empty() {
            return Err(Error::UnsupportedFeature(
                "HDF4 file (magic 0x0e031301) contains no Scientific Data Sets (SDS)".to_string(),
            ));
        }
        return Ok(Hdf4Schema {
            root_group,
            vars_by_path,
        });
    }

    // Fallback: standalone Var0.0 Vgroups without CDF0.0 container.
    if !var_vgs.is_empty() {
        let mut dim_map = HashMap::new();
        for &dref in &dim_vgs {
            if let Some(dvg) = vg_cache.get(&dref) {
                dim_map.insert(dref, read_dim_vgroup(storage, dd_index, dref, dvg, limits)?);
            }
        }
        let mut dimensions = Vec::new();
        let mut seen_dims = HashSet::new();
        for &dref in &dim_vgs {
            if let Some(dim) = dim_map.get(&dref) {
                if seen_dims.insert(dim.name.clone()) {
                    dimensions.push(dim.clone());
                }
            }
        }
        let mut variables = Vec::new();
        let mut vars_by_path = HashMap::new();
        let mut seen_var_names: HashSet<String> = HashSet::new();
        let mut synth_dim_counter = 0usize;
        for vref in var_vgs {
            if let Some(vvg) = vg_cache.get(&vref) {
                let (var, meta, _) = parse_var_vgroup(
                    storage,
                    dd_index,
                    vvg,
                    &dim_map,
                    &vg_cache,
                    limits,
                    &mut synth_dim_counter,
                )?;
                if seen_var_names.insert(var.name.clone()) {
                    vars_by_path
                        .entry(var.name.clone())
                        .or_insert_with(|| Arc::new(meta));
                    variables.push(var);
                }
            }
        }
        if !vars_by_path.is_empty() {
            return Ok(Hdf4Schema {
                root_group: NcGroup {
                    name: "/".to_string(),
                    dimensions,
                    variables,
                    attributes: Vec::new(),
                    groups: Vec::new(),
                },
                vars_by_path,
            });
        }
    }

    // Fallback: standalone DFTAG_NDG / DFTAG_SDG datasets.
    if let Some(schema) = build_standalone_ndg_schema(storage, dd_index, limits)? {
        return Ok(schema);
    }

    Err(Error::UnsupportedFeature(
        "HDF4 file (magic 0x0e031301) contains no Scientific Data Sets (SDS)".to_string(),
    ))
}
