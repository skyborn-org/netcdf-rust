//! Zero-copy multi-file NetCDF-4 Virtual Dataset (VDS) aggregation.
//!
//! Reads only source file headers (never data arrays), validates dtype and
//! non-concatenated dimension consistency, preserves dimension scales and CF
//! attributes from the first source, and emits an HDF5 VDS file readable by
//! `h5py`, `netCDF4`, `ncdump`, and `netcdf-reader`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use netcdf_core::{NcAttrValue, NcAttribute, NcType};
use netcdf_reader::{NcFile, NcOpenOptions};
use netcdf_writer::{
    DimensionId, FileSpaceStrategy, MissingSourcePolicy, NcFileBuilder, NcWriteFormat,
    NcWriteOptions, VirtualLayoutSpec, VirtualSourceSpec, VirtualVariableOptions,
};

use crate::common::{atomic_write_file, copy_user_attrs, h5_path, set_fill_value_from_le};
use crate::{OpsError, Result};

/// Source variable reference passed to [`create_virtual_variable_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualSourceInput {
    pub path: String,
    pub var_name: String,
    pub shape: Vec<u64>,
}

/// Options controlling virtual NetCDF-4 aggregation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualAggOptions {
    pub dim: String,
    pub relative_paths: bool,
    pub fill_value: Option<Vec<u8>>,
    pub file_space: FileSpaceStrategy,
    pub missing_source_policy: MissingSourcePolicy,
}

impl Default for VirtualAggOptions {
    fn default() -> Self {
        Self {
            dim: "time".to_string(),
            relative_paths: true,
            fill_value: None,
            file_space: FileSpaceStrategy::Default,
            missing_source_policy: MissingSourcePolicy::FillValue,
        }
    }
}

/// Summary returned after creating a virtual NetCDF-4 aggregation file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualAggReport {
    pub output_path: PathBuf,
    pub variables: Vec<String>,
    pub sources: usize,
    pub concat_dim: String,
    pub concat_extent: u64,
    pub file_size_bytes: u64,
}

struct SourceVarMeta {
    name: String,
    dim_names: Vec<String>,
    dtype: NcType,
    shape: Vec<u64>,
    attrs: Vec<NcAttribute>,
}

struct SourceFileMeta {
    dims: Vec<(String, u64)>,
    global_attrs: Vec<NcAttribute>,
    vars: BTreeMap<String, SourceVarMeta>,
}

fn inspect_source_metadata_only(path: &Path) -> Result<SourceFileMeta> {
    let nc = NcFile::open_with_options(path, NcOpenOptions::default())?;
    let dims: Vec<(String, u64)> = nc
        .dimensions()?
        .iter()
        .map(|d| (d.name.clone(), d.size))
        .collect();
    let global_attrs = copy_user_attrs(nc.global_attributes()?);
    let mut vars = BTreeMap::new();
    for v in nc.variables()? {
        let shape: Vec<u64> = v.dimensions.iter().map(|d| d.size).collect();
        let dim_names: Vec<String> = v.dimensions.iter().map(|d| d.name.clone()).collect();
        vars.insert(
            v.name.clone(),
            SourceVarMeta {
                name: v.name.clone(),
                dim_names,
                dtype: v.dtype.clone(),
                shape,
                attrs: copy_user_attrs(&v.attributes),
            },
        );
    }
    drop(nc);
    Ok(SourceFileMeta {
        dims,
        global_attrs,
        vars,
    })
}

fn format_source_path(
    source_path: &Path,
    output_dir: &Path,
    relative_paths: bool,
) -> Result<String> {
    if !relative_paths {
        return Ok(source_path.to_string_lossy().into_owned());
    }
    let abs_out = if output_dir.is_absolute() {
        output_dir.to_path_buf()
    } else {
        std::env::current_dir()?.join(output_dir)
    };
    let abs_src = if source_path.is_absolute() {
        source_path.to_path_buf()
    } else {
        std::env::current_dir()?.join(source_path)
    };
    let out_norm = normalize_path(&abs_out);
    let src_norm = normalize_path(&abs_src);
    let out_comps: Vec<Component<'_>> = out_norm.components().collect();
    let src_comps: Vec<Component<'_>> = src_norm.components().collect();
    let mut common = 0usize;
    while common < out_comps.len()
        && common < src_comps.len()
        && out_comps[common] == src_comps[common]
    {
        common += 1;
    }
    if common == 0 {
        return Ok(abs_src.to_string_lossy().into_owned());
    }
    let mut rel = PathBuf::new();
    for _ in common..out_comps.len() {
        rel.push("..");
    }
    for comp in &src_comps[common..] {
        rel.push(comp.as_os_str());
    }
    let s = rel.to_string_lossy().replace('\\', "/");
    if s.is_empty() {
        return Err(OpsError::InvalidOption(
            "source path resolves to empty relative path".into(),
        ));
    }
    Ok(s)
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn write_builder_to_path(builder: &NcFileBuilder, output: &Path) -> Result<u64> {
    atomic_write_file(output, |writer| {
        builder.write_seek(
            writer,
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )?;
        Ok(())
    })?;
    Ok(std::fs::metadata(output)?.len())
}

fn apply_fill_value_attr(
    builder: &mut NcFileBuilder,
    var_id: netcdf_writer::VariableId,
    dtype: &NcType,
    attrs: &[NcAttribute],
    override_fill_le: Option<&[u8]>,
) -> Result<()> {
    if let Some(fv_bytes) = override_fill_le {
        set_fill_value_from_le!(builder, var_id, dtype, fv_bytes);
        return Ok(());
    }
    for attr in attrs {
        if attr.name == "_FillValue" {
            match &attr.value {
                NcAttrValue::Floats(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::Doubles(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::Ints(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::Shorts(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::Bytes(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::UBytes(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::UShorts(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::UInts(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::Int64s(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                NcAttrValue::UInt64s(v) if !v.is_empty() => {
                    builder.set_variable_fill_value(var_id, v[0])?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Create a NetCDF-4 file containing a single virtual variable concatenated
/// across `sources` along `options.dim`, reading only source metadata headers.
pub fn create_virtual_variable_file(
    output: impl AsRef<Path>,
    name: &str,
    sources: &[VirtualSourceInput],
    options: &VirtualAggOptions,
) -> Result<VirtualAggReport> {
    if sources.is_empty() {
        return Err(OpsError::InvalidOption(
            "create_virtual_variable requires at least one source".into(),
        ));
    }
    let output_path = output.as_ref();
    let out_dir = output_path.parent().unwrap_or_else(|| Path::new("."));
    let dim_name = options.dim.trim_matches('/');

    // Inspect metadata headers of existing sources only (never data arrays).
    let mut first_meta: Option<SourceFileMeta> = None;
    let mut first_var: Option<SourceVarMeta> = None;
    let mut dtype_ref: Option<NcType> = None;
    for src in sources {
        let p = Path::new(&src.path);
        if !p.exists() {
            continue;
        }
        let meta = inspect_source_metadata_only(p)?;
        let Some(vmeta) = meta.vars.get(&src.var_name) else {
            return Err(OpsError::SchemaMismatch(format!(
                "source '{}' does not contain variable '{}'",
                src.path, src.var_name
            )));
        };
        if vmeta.shape != src.shape {
            return Err(OpsError::SchemaMismatch(format!(
                "source '{}:{}' declared shape {:?} does not match header shape {:?}",
                src.path, src.var_name, src.shape, vmeta.shape
            )));
        }
        if let Some(expected_dt) = &dtype_ref {
            if &vmeta.dtype != expected_dt {
                return Err(OpsError::SchemaMismatch(format!(
                    "source '{}:{}' dtype {:?} does not match first source dtype {expected_dt:?}",
                    src.path, src.var_name, vmeta.dtype
                )));
            }
        } else {
            dtype_ref = Some(vmeta.dtype.clone());
            first_var = Some(SourceVarMeta {
                name: vmeta.name.clone(),
                dim_names: vmeta.dim_names.clone(),
                dtype: vmeta.dtype.clone(),
                shape: vmeta.shape.clone(),
                attrs: vmeta.attrs.clone(),
            });
            first_meta = Some(meta);
        }
    }

    let first_var = first_var.ok_or_else(|| {
        OpsError::InvalidOption(
            "at least one source file must exist to infer dtype and dimension scales".into(),
        )
    })?;
    let first_meta = first_meta.ok_or_else(|| {
        OpsError::InvalidOption("missing metadata from first available source".into())
    })?;
    let axis = first_var
        .dim_names
        .iter()
        .position(|d| d.trim_matches('/') == dim_name)
        .ok_or_else(|| {
            OpsError::SchemaMismatch(format!(
                "variable '{}' does not span concat dimension '{dim_name}'",
                first_var.name
            ))
        })?;
    let total_concat: u64 = sources.iter().try_fold(0u64, |acc, s| {
        let ext = s.shape.get(axis).copied().ok_or_else(|| {
            OpsError::SchemaMismatch(format!("source '{}' missing axis {axis}", s.path))
        })?;
        acc.checked_add(ext)
            .ok_or_else(|| OpsError::InvalidOption("virtual concat extent overflow".into()))
    })?;

    let mut builder = NcFileBuilder::new();
    builder.set_layout_hints(netcdf_writer::LayoutHints {
        file_space: options.file_space,
        ..Default::default()
    });
    for attr in &first_meta.global_attrs {
        builder.add_attribute(attr.name.clone(), attr.value.clone())?;
    }

    let mut dim_ids = Vec::with_capacity(first_var.dim_names.len());
    for (idx, dname) in first_var.dim_names.iter().enumerate() {
        let size = if idx == axis {
            total_concat
        } else {
            first_var.shape[idx]
        };
        dim_ids.push(builder.add_dimension(dname.clone(), size)?);
    }

    let vds_sources: Vec<VirtualSourceSpec> = sources
        .iter()
        .map(|s| {
            let path_str = format_source_path(Path::new(&s.path), out_dir, options.relative_paths)?;
            Ok(VirtualSourceSpec::new(
                path_str,
                h5_path(&s.var_name),
                s.shape.clone(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    let vopts = VirtualVariableOptions {
        allow_absolute_paths: !options.relative_paths,
        missing_source_policy: options.missing_source_policy,
    };
    let vid = builder.create_virtual_variable(
        name,
        first_var.dtype.clone(),
        &dim_ids,
        &vds_sources,
        dim_name,
        vopts,
    )?;
    for attr in &first_var.attrs {
        if attr.name != "_FillValue" {
            builder.add_variable_attribute(vid, attr.name.clone(), attr.value.clone())?;
        }
    }
    apply_fill_value_attr(
        &mut builder,
        vid,
        &first_var.dtype,
        &first_var.attrs,
        options.fill_value.as_deref(),
    )?;

    let file_size_bytes = write_builder_to_path(&builder, output_path)?;
    Ok(VirtualAggReport {
        output_path: output_path.to_path_buf(),
        variables: vec![name.to_string()],
        sources: sources.len(),
        concat_dim: dim_name.to_string(),
        concat_extent: total_concat,
        file_size_bytes,
    })
}

/// Zero-copy virtual aggregation across multiple NetCDF-4 files along
/// `options.dim`, preserving dimension scales and CF attributes from the first
/// source without reading any source data bytes.
pub fn aggregate_netcdf_virtual(
    paths: &[impl AsRef<Path>],
    output: impl AsRef<Path>,
    options: &VirtualAggOptions,
) -> Result<VirtualAggReport> {
    if paths.is_empty() {
        return Err(OpsError::InvalidOption(
            "aggregate_netcdf_virtual requires at least one input path".into(),
        ));
    }
    let output_path = output.as_ref();
    let out_dir = output_path.parent().unwrap_or_else(|| Path::new("."));
    let dim_name = options.dim.trim_matches('/');

    let first_path = paths[0].as_ref();
    let first_meta = inspect_source_metadata_only(first_path)?;
    let first_dim_map: BTreeMap<String, u64> = first_meta.dims.iter().cloned().collect();
    if !first_dim_map.contains_key(dim_name) {
        return Err(OpsError::SchemaMismatch(format!(
            "first source '{}' does not contain dimension '{dim_name}'",
            first_path.display()
        )));
    }

    // Track per-variable source slabs strictly from header metadata; close each file immediately.
    let mut per_var_sources: BTreeMap<String, Vec<VirtualSourceSpec>> = BTreeMap::new();
    let mut concat_vars = BTreeSet::new();
    for (vname, vmeta) in &first_meta.vars {
        if vmeta
            .dim_names
            .iter()
            .any(|d| d.trim_matches('/') == dim_name)
        {
            concat_vars.insert(vname.clone());
            per_var_sources.insert(vname.clone(), Vec::with_capacity(paths.len()));
        }
    }

    let mut total_concat = 0u64;
    let formatted_first = format_source_path(first_path, out_dir, options.relative_paths)?;
    for (file_idx, p_ref) in paths.iter().enumerate() {
        let p = p_ref.as_ref();
        let meta = if file_idx == 0 {
            None
        } else {
            Some(inspect_source_metadata_only(p)?)
        };
        let cur = meta.as_ref().unwrap_or(&first_meta);
        let cur_concat_size = cur
            .dims
            .iter()
            .find(|(d, _)| d.trim_matches('/') == dim_name)
            .map(|(_, s)| *s)
            .ok_or_else(|| {
                OpsError::SchemaMismatch(format!(
                    "source '{}' missing concat dimension '{dim_name}'",
                    p.display()
                ))
            })?;
        total_concat = total_concat
            .checked_add(cur_concat_size)
            .ok_or_else(|| OpsError::InvalidOption("virtual concat extent overflow".into()))?;
        let src_path_str = if file_idx == 0 {
            formatted_first.clone()
        } else {
            format_source_path(p, out_dir, options.relative_paths)?
        };
        for vname in &concat_vars {
            let ref_var = &first_meta.vars[vname];
            let cur_var = cur.vars.get(vname).ok_or_else(|| {
                OpsError::SchemaMismatch(format!(
                    "source '{}' missing variable '{vname}'",
                    p.display()
                ))
            })?;
            if cur_var.dtype != ref_var.dtype || cur_var.dim_names != ref_var.dim_names {
                return Err(OpsError::SchemaMismatch(format!(
                    "source '{}':{vname} dtype or dims mismatch first source",
                    p.display()
                )));
            }
            for (d_idx, dname) in ref_var.dim_names.iter().enumerate() {
                if dname.trim_matches('/') != dim_name
                    && cur_var.shape[d_idx] != ref_var.shape[d_idx]
                {
                    return Err(OpsError::SchemaMismatch(format!(
                        "source '{}':{vname} non-aggregated dim '{dname}' size {} != {}",
                        p.display(),
                        cur_var.shape[d_idx],
                        ref_var.shape[d_idx]
                    )));
                }
            }
            if let Some(list) = per_var_sources.get_mut(vname) {
                list.push(VirtualSourceSpec::new(
                    src_path_str.clone(),
                    h5_path(vname),
                    cur_var.shape.clone(),
                ));
            }
        }
    }

    let mut builder = NcFileBuilder::new();
    builder.set_layout_hints(netcdf_writer::LayoutHints {
        file_space: options.file_space,
        ..Default::default()
    });
    for attr in &first_meta.global_attrs {
        builder.add_attribute(attr.name.clone(), attr.value.clone())?;
    }

    let mut dim_ids: BTreeMap<String, DimensionId> = BTreeMap::new();
    for (dname, dsize) in &first_meta.dims {
        let size = if dname.trim_matches('/') == dim_name {
            total_concat
        } else {
            *dsize
        };
        dim_ids.insert(dname.clone(), builder.add_dimension(dname.clone(), size)?);
    }

    let vopts = VirtualVariableOptions {
        allow_absolute_paths: !options.relative_paths,
        missing_source_policy: options.missing_source_policy,
    };
    let mut written_vars = Vec::with_capacity(first_meta.vars.len());
    for (vname, vmeta) in &first_meta.vars {
        let vdims: Vec<DimensionId> = vmeta.dim_names.iter().map(|d| dim_ids[d]).collect();
        let vid = if concat_vars.contains(vname) {
            let sources = &per_var_sources[vname];
            builder.create_virtual_variable(
                vname,
                vmeta.dtype.clone(),
                &vdims,
                sources,
                dim_name,
                vopts,
            )?
        } else {
            let spec = VirtualLayoutSpec::all(
                formatted_first.clone(),
                h5_path(vname),
                !options.relative_paths,
            )?;
            builder.add_virtual_variable_with_spec(vname, vmeta.dtype.clone(), &vdims, spec)?
        };
        for attr in &vmeta.attrs {
            if attr.name != "_FillValue" {
                builder.add_variable_attribute(vid, attr.name.clone(), attr.value.clone())?;
            }
        }
        apply_fill_value_attr(
            &mut builder,
            vid,
            &vmeta.dtype,
            &vmeta.attrs,
            if concat_vars.contains(vname) {
                options.fill_value.as_deref()
            } else {
                None
            },
        )?;
        written_vars.push(vname.clone());
    }

    let file_size_bytes = write_builder_to_path(&builder, output_path)?;
    Ok(VirtualAggReport {
        output_path: output_path.to_path_buf(),
        variables: written_vars,
        sources: paths.len(),
        concat_dim: dim_name.to_string(),
        concat_extent: total_concat,
        file_size_bytes,
    })
}
