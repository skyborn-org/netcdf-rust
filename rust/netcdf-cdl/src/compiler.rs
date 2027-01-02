//! Semantic analyzer and compiler turning a parsed [`CdlFile`] into a NetCDF file
//! via `netcdf-writer`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Write};
use std::path::Path;

use netcdf_core::{
    checked_shape_elements, NcArrayValue, NcAttrMeta, NcAttrValue, NcCompoundField,
    NcCompoundValueField, NcEnumMember, NcEnumValue, NcFormat, NcIntegerValue, NcSliceInfo,
    NcSliceInfoElem, NcType, NcValue, NC_FILL_BYTE, NC_FILL_CHAR, NC_FILL_DOUBLE, NC_FILL_FLOAT,
    NC_FILL_INT, NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64,
    NC_FILL_USHORT,
};
use netcdf_writer::{DimensionId, NcFileBuilder, NcWriteFormat, NcWriteOptions, VariableId};

use crate::ast::{
    CdlAttrDef, CdlAttrValue, CdlDataStmt, CdlDataValue, CdlFile, CdlGroup, CdlScalar, CdlTypeDef,
    CdlTypeRef, IntSuffix, Span,
};
use crate::format_value::{for_each_slab, STREAM_BATCH_ELEMENTS};
use crate::parser::parse_cdl;
use crate::{parse_format_kind, CdlError, Result};

const VIRTUAL_VAR_ATTRS: &[&str] = &[
    "_Storage",
    "_ChunkSizes",
    "_DeflateLevel",
    "_Shuffle",
    "_Fletcher32",
    "_Endianness",
    "_NoFill",
];

/// Compile CDL text into NetCDF bytes, returning `(written_format, bytes)`.
pub fn compile_cdl_to_bytes(
    cdl: &str,
    format_override: Option<NcWriteFormat>,
) -> Result<(NcFormat, Vec<u8>)> {
    let ast = parse_cdl(cdl)?;
    let (builder, format) = build_nc_file(&ast, format_override)?;
    let out = builder.to_vec(NcWriteOptions { format })?;
    Ok(out)
}

/// Compile CDL text and write the resulting NetCDF file to `out`.
pub fn compile_cdl_to_writer<W: Write>(
    cdl: &str,
    format_override: Option<NcWriteFormat>,
    out: &mut W,
) -> Result<NcFormat> {
    let ast = parse_cdl(cdl)?;
    let (builder, format) = build_nc_file(&ast, format_override)?;
    let written = builder.write(out, NcWriteOptions { format })?;
    Ok(written)
}

/// Compile CDL text directly to `output_path`.
pub fn compile_cdl_to_file(
    cdl: &str,
    output_path: impl AsRef<Path>,
    format_override: Option<NcWriteFormat>,
) -> Result<NcFormat> {
    compile_cdl_to_file_with_mode(cdl, output_path.as_ref(), format_override, false)
}

/// Compile CDL text directly to `output_path` using exclusive creation
/// (`create_new(true)`), failing with [`std::io::ErrorKind::AlreadyExists`]
/// if `output_path` already exists.
pub fn compile_cdl_to_file_exclusive(
    cdl: &str,
    output_path: impl AsRef<Path>,
    format_override: Option<NcWriteFormat>,
) -> Result<NcFormat> {
    compile_cdl_to_file_with_mode(cdl, output_path.as_ref(), format_override, true)
}

fn compile_cdl_to_file_with_mode(
    cdl: &str,
    output_path: &Path,
    format_override: Option<NcWriteFormat>,
    exclusive: bool,
) -> Result<NcFormat> {
    let ast = parse_cdl(cdl)?;
    let (builder, format) = build_nc_file(&ast, format_override)?;
    struct ExclusiveCleanup<'a> {
        path: &'a Path,
        active: bool,
        committed: bool,
    }
    impl Drop for ExclusiveCleanup<'_> {
        fn drop(&mut self) {
            if self.active && !self.committed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }
    let mut cleanup = ExclusiveCleanup {
        path: output_path,
        active: false,
        committed: false,
    };
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true);
    if exclusive {
        opts.create_new(true);
    } else {
        opts.create(true).truncate(true);
    }
    let file = opts.open(output_path)?;
    cleanup.active = exclusive;
    let mut writer = BufWriter::new(file);
    let written = builder.write(&mut writer, NcWriteOptions { format })?;
    writer.flush()?;
    let inner = writer
        .into_inner()
        .map_err(|e| CdlError::Io(e.into_error()))?;
    inner.sync_all()?;
    cleanup.committed = true;
    Ok(written)
}

/// Compile a parsed [`CdlFile`] AST into NetCDF bytes.
pub fn compile_cdl(
    ast: &CdlFile,
    format_override: Option<NcWriteFormat>,
) -> Result<(NcFormat, Vec<u8>)> {
    let (builder, format) = build_nc_file(ast, format_override)?;
    let out = builder.to_vec(NcWriteOptions { format })?;
    Ok(out)
}

fn sem_err(span: Span, message: impl Into<String>) -> CdlError {
    CdlError::Semantic {
        line: span.line,
        column: span.column,
        message: message.into(),
    }
}

struct GroupScope {
    types: BTreeMap<String, NcType>,
    dims: BTreeMap<String, (DimensionId, Option<u64>, bool)>,
    vars: BTreeMap<String, CompiledVar>,
}

struct CompiledVar {
    id: VariableId,
    dtype: NcType,
    dim_ids: Vec<DimensionId>,
    fill_attr: Option<NcAttrValue>,
    no_fill: bool,
    has_data: bool,
    written_unlim: Option<(usize, u64)>,
    span: Span,
}

struct DeferredUnlimitedVar {
    id: VariableId,
    dtype: NcType,
    dims: Vec<(DimensionId, Option<u64>, bool)>,
    fill_attr: Option<NcAttrValue>,
    no_fill: bool,
    has_data: bool,
    written_unlim: Option<(usize, u64)>,
    span: Span,
}

fn build_nc_file(
    ast: &CdlFile,
    format_override: Option<NcWriteFormat>,
) -> Result<(NcFileBuilder, NcWriteFormat)> {
    let mut builder = NcFileBuilder::new();
    let mut requires_nc4 = !ast.root.groups.is_empty() || !ast.root.types.is_empty();
    let mut root_format_attr: Option<NcWriteFormat> = None;

    let mut scopes: Vec<GroupScope> = Vec::new();
    let mut pending_storage = Vec::new();
    let mut pending_endianness = Vec::new();
    let mut unlim_extents: BTreeMap<DimensionId, u64> = BTreeMap::new();
    let mut deferred_unlim_vars: Vec<DeferredUnlimitedVar> = Vec::new();
    compile_group(
        &ast.root,
        "",
        &mut scopes,
        &mut builder,
        &mut requires_nc4,
        &mut root_format_attr,
        &mut pending_storage,
        &mut pending_endianness,
        &mut unlim_extents,
        &mut deferred_unlim_vars,
    )?;

    let default_format = if requires_nc4 {
        NcWriteFormat::Nc4
    } else {
        NcWriteFormat::AutoClassic
    };
    let format = format_override
        .or(root_format_attr)
        .unwrap_or(default_format);
    let is_nc4_output = matches!(format, NcWriteFormat::Nc4 | NcWriteFormat::Nc4Classic);
    for (span, var_path, mode) in pending_storage {
        if mode == "chunked" && !is_nc4_output {
            return Err(sem_err(
                span,
                format!(
                    "_Storage = \"chunked\" on variable '{var_path}' is not supported for format {format:?}"
                ),
            ));
        }
    }
    let written_endian = if is_nc4_output { "little" } else { "big" };
    for (span, var_path, mode) in pending_endianness {
        if mode != "native" && mode != written_endian {
            return Err(sem_err(
                span,
                format!(
                    "_Endianness = \"{mode}\" on variable '{var_path}' is not supported for format {format:?} (writer emits {written_endian}-endian)"
                ),
            ));
        }
    }
    finalize_unlimited_variables(
        &mut builder,
        &unlim_extents,
        &deferred_unlim_vars,
        is_nc4_output,
    )?;
    Ok((builder, format))
}

#[expect(clippy::too_many_arguments, reason = "recursive CDL group compiler")]
fn compile_group(
    group: &CdlGroup,
    group_path: &str,
    scopes: &mut Vec<GroupScope>,
    builder: &mut NcFileBuilder,
    requires_nc4: &mut bool,
    root_format_attr: &mut Option<NcWriteFormat>,
    pending_storage: &mut Vec<(Span, String, String)>,
    pending_endianness: &mut Vec<(Span, String, String)>,
    unlim_extents: &mut BTreeMap<DimensionId, u64>,
    deferred_unlim_vars: &mut Vec<DeferredUnlimitedVar>,
) -> Result<()> {
    if !group.groups.is_empty() || !group.types.is_empty() || !group_path.is_empty() {
        *requires_nc4 = true;
    }

    let mut scope = GroupScope {
        types: BTreeMap::new(),
        dims: BTreeMap::new(),
        vars: BTreeMap::new(),
    };

    // 1. User-defined types in declaration order.
    for typedef in &group.types {
        let (name, nc_type, span) = resolve_type_def(typedef, scopes, &scope.types)?;
        if scope.types.contains_key(&name) {
            return Err(sem_err(span, format!("duplicate type '{name}'")));
        }
        scope.types.insert(name, nc_type);
        *requires_nc4 = true;
    }

    // 2. Dimensions.
    let mut seen_dims = BTreeSet::new();
    for dim in &group.dimensions {
        if !seen_dims.insert(dim.name.clone()) {
            return Err(sem_err(
                dim.span,
                format!("duplicate dimension '{}'", dim.name),
            ));
        }
        let full_path = qualify(group_path, &dim.name);
        let id = if dim.is_unlimited {
            if group_path.is_empty() {
                builder.add_unlimited_dimension(&dim.name)?
            } else {
                builder.add_unlimited_dimension_path(&full_path)?
            }
        } else {
            let size = dim.size.ok_or_else(|| {
                sem_err(dim.span, format!("dimension '{}' missing size", dim.name))
            })?;
            if size == 0 {
                return Err(sem_err(
                    dim.span,
                    format!("fixed dimension '{}' must have non-zero length", dim.name),
                ));
            }
            if group_path.is_empty() {
                builder.add_dimension(&dim.name, size)?
            } else {
                builder.add_dimension_path(&full_path, size)?
            }
        };
        scope
            .dims
            .insert(dim.name.clone(), (id, dim.size, dim.is_unlimited));
    }

    // 3. Variables and variable attributes.
    let mut seen_vars = BTreeSet::new();
    for var in &group.variables {
        if !seen_vars.insert(var.name.clone()) {
            return Err(sem_err(
                var.span,
                format!("duplicate variable '{}'", var.name),
            ));
        }
        let dtype = resolve_type_ref(&var.ty, scopes, &scope.types, var.span)?;
        if matches!(dtype, NcType::String) || !dtype.is_primitive() {
            *requires_nc4 = true;
        }
        let mut dim_ids = Vec::with_capacity(var.dimensions.len());
        for dname in &var.dimensions {
            let (id, _, _) = lookup_dim(dname, scopes, &scope.dims).ok_or_else(|| {
                sem_err(
                    var.span,
                    format!("undeclared dimension '{dname}' in variable '{}'", var.name),
                )
            })?;
            dim_ids.push(id);
        }

        let full_path = qualify(group_path, &var.name);
        let id = add_typed_variable(builder, &full_path, group_path.is_empty(), &dim_ids, &dtype)?;

        let mut fill_attr: Option<NcAttrValue> = None;
        let mut no_fill = false;
        let mut deflate_level: Option<u8> = None;
        let mut shuffle = false;
        let mut fletcher32 = false;
        let mut has_explicit_chunks = false;
        let mut requested_storage: Option<(String, Span)> = None;
        let mut requested_endianness: Option<(String, Span)> = None;
        let mut seen_attrs = BTreeSet::new();
        for attr in &var.attributes {
            if !seen_attrs.insert(attr.name.clone()) {
                return Err(sem_err(
                    attr.span,
                    format!(
                        "duplicate attribute '{}' on variable '{}'",
                        attr.name, var.name
                    ),
                ));
            }
            if VIRTUAL_VAR_ATTRS.contains(&attr.name.as_str()) {
                *requires_nc4 |= attr.name != "_Endianness";
                apply_virtual_var_attr(
                    builder,
                    id,
                    attr,
                    &mut deflate_level,
                    &mut shuffle,
                    &mut fletcher32,
                    &mut has_explicit_chunks,
                    &mut no_fill,
                    &mut requested_storage,
                    &mut requested_endianness,
                )?;
                continue;
            }
            let (val, raw_opt) = if attr.name == "_FillValue" {
                let (fv, raw) =
                    compile_attr_value_for_type_with_raw(attr, &dtype, scopes, &scope.types)?;
                fill_attr = Some(fv.clone());
                (fv, raw)
            } else {
                compile_attr_value_with_raw(attr, scopes, &scope.types)?
            };
            if matches!(
                val,
                NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. }
            ) {
                *requires_nc4 = true;
            }
            if attr.name == "_FillValue" {
                if let (NcType::String, NcAttrValue::Strings(vs)) = (&dtype, &val) {
                    if vs.len() == 1 {
                        builder.set_variable_fill_value_string(id, &vs[0])?;
                        continue;
                    }
                }
            }
            if let Some(raw_bytes) = raw_opt {
                let meta = NcAttrMeta {
                    raw_type: Some(NcType::Char),
                    raw_bytes: Some(raw_bytes),
                    ..Default::default()
                };
                builder.add_variable_attribute_with_meta(id, &attr.name, val, meta)?;
            } else {
                builder.add_variable_attribute(id, &attr.name, val)?;
            }
        }
        if let Some(level) = deflate_level {
            builder.set_variable_deflate(id, Some(level), shuffle)?;
        } else if shuffle {
            builder.set_variable_shuffle(id, true)?;
        }
        if let Some((mode, span)) = requested_storage {
            let dim_meta: Vec<(Option<u64>, bool)> = dim_ids
                .iter()
                .map(|did| lookup_dim_by_id(*did, scopes, &scope.dims).unwrap_or((None, false)))
                .collect();
            let has_unlim = dim_meta.iter().any(|(_, u)| *u);
            let has_filters = deflate_level.is_some() || shuffle || fletcher32;
            match mode.as_str() {
                "compact" => {
                    return Err(sem_err(
                        span,
                        "_Storage = \"compact\" is not supported by netcdf-writer",
                    ));
                }
                "contiguous" => {
                    if has_explicit_chunks || has_filters || has_unlim {
                        return Err(sem_err(
                            span,
                            format!(
                                "_Storage = \"contiguous\" on variable '{}' conflicts with chunking, filters, or unlimited dimensions",
                                var.name
                            ),
                        ));
                    }
                }
                "chunked" => {
                    if !has_explicit_chunks && !has_filters && !has_unlim {
                        if dim_ids.is_empty() {
                            return Err(sem_err(
                                span,
                                format!(
                                    "_Storage = \"chunked\" is not supported for scalar variable '{}'",
                                    var.name
                                ),
                            ));
                        }
                        let chunk_shape: Vec<u64> = dim_meta
                            .iter()
                            .map(|(s, _)| s.unwrap_or(1).max(1))
                            .collect();
                        builder.set_variable_chunking(id, chunk_shape)?;
                    }
                    pending_storage.push((span, full_path.clone(), mode));
                }
                _ => {}
            }
        }
        if let Some((mode, span)) = requested_endianness {
            pending_endianness.push((span, full_path.clone(), mode));
        }

        scope.vars.insert(
            var.name.clone(),
            CompiledVar {
                id,
                dtype,
                dim_ids,
                fill_attr,
                no_fill,
                has_data: false,
                written_unlim: None,
                span: var.span,
            },
        );
    }

    // 4. Global / group attributes.
    let mut seen_group_attrs = BTreeSet::new();
    for attr in &group.attributes {
        if !seen_group_attrs.insert(attr.name.clone()) {
            return Err(sem_err(
                attr.span,
                format!("duplicate group attribute '{}'", attr.name),
            ));
        }
        if group_path.is_empty() && attr.name == "_Format" {
            let fmt_str = extract_single_string_attr(attr)?;
            *root_format_attr = Some(
                parse_format_kind(&fmt_str)
                    .map_err(|e| sem_err(attr.span, format!("invalid _Format value: {e}")))?,
            );
            continue;
        }
        let (val, raw_opt) = compile_attr_value_with_raw(attr, scopes, &scope.types)?;
        if matches!(
            val,
            NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. }
        ) {
            *requires_nc4 = true;
        }
        if let Some(raw_bytes) = raw_opt {
            let meta = NcAttrMeta {
                raw_type: Some(NcType::Char),
                raw_bytes: Some(raw_bytes),
                ..Default::default()
            };
            if group_path.is_empty() {
                builder.add_attribute_with_meta(&attr.name, val, meta)?;
            } else {
                builder.add_group_attribute_with_meta(group_path, &attr.name, val, meta)?;
            }
        } else if group_path.is_empty() {
            builder.add_attribute(&attr.name, val)?;
        } else {
            builder.add_group_attribute(group_path, &attr.name, val)?;
        }
    }

    // 5. Data section.
    for stmt in &group.data {
        let Some(cvar) = scope.vars.get_mut(&stmt.var_name) else {
            return Err(sem_err(
                stmt.span,
                format!("undeclared variable '{}' in data section", stmt.var_name),
            ));
        };
        let dim_info: Vec<(Option<u64>, bool)> = cvar
            .dim_ids
            .iter()
            .map(|id| lookup_dim_by_id(*id, scopes, &scope.dims).unwrap_or((None, false)))
            .collect();
        if !stmt.values.is_empty() {
            let written_elems = compile_data_stmt(
                builder,
                cvar.id,
                &cvar.dtype,
                &dim_info,
                cvar.fill_attr.as_ref(),
                stmt,
            )?;
            cvar.has_data = true;
            let unlim_axes: Vec<usize> = dim_info
                .iter()
                .enumerate()
                .filter_map(|(ax, (_, unlim))| (*unlim).then_some(ax))
                .collect();
            if unlim_axes.len() == 1 {
                let u_ax = unlim_axes[0];
                let fixed_prod = dim_info
                    .iter()
                    .enumerate()
                    .filter(|&(ax, _)| ax != u_ax)
                    .try_fold(1u64, |acc, (_, (sz, _))| acc.checked_mul(sz.unwrap_or(0)))
                    .unwrap_or(0);
                if fixed_prod > 0 && written_elems % fixed_prod == 0 {
                    let extent = written_elems / fixed_prod;
                    let u_dim_id = cvar.dim_ids[u_ax];
                    let slot = unlim_extents.entry(u_dim_id).or_insert(0);
                    *slot = (*slot).max(extent);
                    cvar.written_unlim = Some((u_ax, extent));
                }
            }
        }
    }

    // Prefill fixed-size non-no_fill variables omitted from `data:`, and defer
    // unlimited variables until all groups' unlimited dimension extents are known.
    for cvar in scope.vars.values() {
        let dim_info: Vec<(Option<u64>, bool)> = cvar
            .dim_ids
            .iter()
            .map(|id| lookup_dim_by_id(*id, scopes, &scope.dims).unwrap_or((None, false)))
            .collect();
        if dim_info.iter().any(|(_, unlim)| *unlim) {
            let dims = cvar
                .dim_ids
                .iter()
                .zip(&dim_info)
                .map(|(&id, &(sz, unlim))| (id, sz, unlim))
                .collect();
            deferred_unlim_vars.push(DeferredUnlimitedVar {
                id: cvar.id,
                dtype: cvar.dtype.clone(),
                dims,
                fill_attr: cvar.fill_attr.clone(),
                no_fill: cvar.no_fill,
                has_data: cvar.has_data,
                written_unlim: cvar.written_unlim,
                span: cvar.span,
            });
            continue;
        }
        if cvar.has_data || cvar.no_fill {
            continue;
        }
        let shape: Vec<u64> = dim_info.iter().map(|(s, _)| s.unwrap_or(0)).collect();
        let count = checked_shape_elements(&shape, "variable element count")?;
        if count == 0 {
            continue;
        }
        write_fill_region(
            builder,
            cvar.id,
            &cvar.dtype,
            None,
            &shape,
            cvar.fill_attr.as_ref(),
            false,
            group.span,
        )?;
    }

    // 6. Nested groups.
    scopes.push(scope);
    let mut seen_groups = BTreeSet::new();
    for child in &group.groups {
        if !seen_groups.insert(child.name.clone()) {
            return Err(sem_err(
                child.span,
                format!("duplicate group '{}'", child.name),
            ));
        }
        let child_path = qualify(group_path, &child.name);
        compile_group(
            child,
            &child_path,
            scopes,
            builder,
            requires_nc4,
            root_format_attr,
            pending_storage,
            pending_endianness,
            unlim_extents,
            deferred_unlim_vars,
        )?;
    }
    scopes.pop();
    Ok(())
}

fn qualify(group_path: &str, name: &str) -> String {
    if group_path.is_empty() {
        name.to_string()
    } else {
        format!("{group_path}/{name}")
    }
}

fn lookup_dim(
    name: &str,
    ancestors: &[GroupScope],
    current: &BTreeMap<String, (DimensionId, Option<u64>, bool)>,
) -> Option<(DimensionId, Option<u64>, bool)> {
    if let Some(hit) = current.get(name) {
        return Some(*hit);
    }
    for scope in ancestors.iter().rev() {
        if let Some(hit) = scope.dims.get(name) {
            return Some(*hit);
        }
    }
    None
}

fn lookup_dim_by_id(
    target: DimensionId,
    ancestors: &[GroupScope],
    current: &BTreeMap<String, (DimensionId, Option<u64>, bool)>,
) -> Option<(Option<u64>, bool)> {
    for (id, size, unlim) in current.values() {
        if *id == target {
            return Some((*size, *unlim));
        }
    }
    for scope in ancestors.iter().rev() {
        for (id, size, unlim) in scope.dims.values() {
            if *id == target {
                return Some((*size, *unlim));
            }
        }
    }
    None
}

fn resolve_type_ref(
    ty: &CdlTypeRef,
    ancestors: &[GroupScope],
    current: &BTreeMap<String, NcType>,
    span: Span,
) -> Result<NcType> {
    match ty {
        CdlTypeRef::Byte => Ok(NcType::Byte),
        CdlTypeRef::Char => Ok(NcType::Char),
        CdlTypeRef::Short => Ok(NcType::Short),
        CdlTypeRef::Int => Ok(NcType::Int),
        CdlTypeRef::Float => Ok(NcType::Float),
        CdlTypeRef::Double => Ok(NcType::Double),
        CdlTypeRef::UByte => Ok(NcType::UByte),
        CdlTypeRef::UShort => Ok(NcType::UShort),
        CdlTypeRef::UInt => Ok(NcType::UInt),
        CdlTypeRef::Int64 => Ok(NcType::Int64),
        CdlTypeRef::UInt64 => Ok(NcType::UInt64),
        CdlTypeRef::String => Ok(NcType::String),
        CdlTypeRef::Named(name) => {
            if let Some(found) = current.get(name) {
                return Ok(found.clone());
            }
            for scope in ancestors.iter().rev() {
                if let Some(found) = scope.types.get(name) {
                    return Ok(found.clone());
                }
            }
            Err(sem_err(span, format!("undeclared type '{name}'")))
        }
    }
}

fn resolve_type_def(
    typedef: &CdlTypeDef,
    ancestors: &[GroupScope],
    current: &BTreeMap<String, NcType>,
) -> Result<(String, NcType, Span)> {
    match typedef {
        CdlTypeDef::Enum {
            name,
            base,
            members,
            span,
        } => {
            let base_ty = resolve_type_ref(base, ancestors, current, *span)?;
            if !matches!(
                base_ty,
                NcType::Byte
                    | NcType::UByte
                    | NcType::Short
                    | NcType::UShort
                    | NcType::Int
                    | NcType::UInt
                    | NcType::Int64
                    | NcType::UInt64
            ) {
                return Err(sem_err(
                    *span,
                    format!("enum '{name}' base type must be integer, got {base_ty:?}"),
                ));
            }
            let mut seen = BTreeSet::new();
            let mut out = Vec::with_capacity(members.len());
            for m in members {
                if !seen.insert(m.name.clone()) {
                    return Err(sem_err(
                        m.span,
                        format!("duplicate enum member '{}' in '{name}'", m.name),
                    ));
                }
                let val = narrow_i128_to_enum_value(&base_ty, m.value, m.span)?;
                out.push(NcEnumMember {
                    name: m.name.clone(),
                    value: val,
                });
            }
            Ok((
                name.clone(),
                NcType::Enum {
                    base: Box::new(base_ty),
                    members: out,
                },
                *span,
            ))
        }
        CdlTypeDef::Compound { name, fields, span } => {
            let mut seen = BTreeSet::new();
            let mut out = Vec::with_capacity(fields.len());
            let mut offset = 0u64;
            for f in fields {
                if !seen.insert(f.name.clone()) {
                    return Err(sem_err(
                        f.span,
                        format!("duplicate field '{}' in compound '{name}'", f.name),
                    ));
                }
                let base_ty = resolve_type_ref(&f.ty, ancestors, current, f.span)?;
                let field_ty = if f.array_dims.is_empty() {
                    base_ty
                } else {
                    NcType::Array {
                        base: Box::new(base_ty),
                        dims: f.array_dims.clone(),
                    }
                };
                let size = u64::try_from(field_ty.size()?)
                    .map_err(|_| sem_err(f.span, "compound field size exceeds u64"))?;
                out.push(NcCompoundField {
                    name: f.name.clone(),
                    offset,
                    dtype: field_ty,
                });
                offset = offset.checked_add(size).ok_or_else(|| {
                    sem_err(*span, format!("compound '{name}' size overflows u64"))
                })?;
            }
            let total_size = u32::try_from(offset)
                .map_err(|_| sem_err(*span, format!("compound '{name}' size exceeds u32")))?;
            Ok((
                name.clone(),
                NcType::Compound {
                    size: total_size,
                    fields: out,
                },
                *span,
            ))
        }
        CdlTypeDef::VLen { name, base, span } => {
            let base_ty = resolve_type_ref(base, ancestors, current, *span)?;
            Ok((
                name.clone(),
                NcType::VLen {
                    base: Box::new(base_ty),
                },
                *span,
            ))
        }
        CdlTypeDef::Opaque { name, size, span } => {
            if *size == 0 {
                return Err(sem_err(
                    *span,
                    format!("opaque type '{name}' size must be > 0"),
                ));
            }
            Ok((
                name.clone(),
                NcType::Opaque {
                    size: *size,
                    tag: name.clone(),
                },
                *span,
            ))
        }
    }
}

fn add_typed_variable(
    builder: &mut NcFileBuilder,
    full_path: &str,
    is_root: bool,
    dim_ids: &[DimensionId],
    dtype: &NcType,
) -> Result<VariableId> {
    macro_rules! add_prim {
        ($ty:ty) => {
            if is_root {
                builder.add_variable::<$ty>(full_path, dim_ids)
            } else {
                builder.add_variable_path::<$ty>(full_path, dim_ids)
            }
        };
    }
    let id = match dtype {
        NcType::Byte => add_prim!(i8)?,
        NcType::UByte => add_prim!(u8)?,
        NcType::Short => add_prim!(i16)?,
        NcType::UShort => add_prim!(u16)?,
        NcType::Int => add_prim!(i32)?,
        NcType::UInt => add_prim!(u32)?,
        NcType::Int64 => add_prim!(i64)?,
        NcType::UInt64 => add_prim!(u64)?,
        NcType::Float => add_prim!(f32)?,
        NcType::Double => add_prim!(f64)?,
        NcType::Char => {
            if is_root {
                builder.add_char_variable(full_path, dim_ids)?
            } else {
                builder.add_char_variable_path(full_path, dim_ids)?
            }
        }
        NcType::String => {
            if is_root {
                builder.add_string_variable(full_path, dim_ids)?
            } else {
                builder.add_string_variable_path(full_path, dim_ids)?
            }
        }
        other => {
            if is_root {
                builder.add_user_defined_variable(full_path, dim_ids, other.clone())?
            } else {
                builder.add_user_defined_variable_path(full_path, dim_ids, other.clone())?
            }
        }
    };
    Ok(id)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal CDL virtual variable attribute handler"
)]
fn apply_virtual_var_attr(
    builder: &mut NcFileBuilder,
    var_id: VariableId,
    attr: &CdlAttrDef,
    deflate_level: &mut Option<u8>,
    shuffle: &mut bool,
    fletcher32: &mut bool,
    has_explicit_chunks: &mut bool,
    no_fill: &mut bool,
    requested_storage: &mut Option<(String, Span)>,
    requested_endianness: &mut Option<(String, Span)>,
) -> Result<()> {
    match attr.name.as_str() {
        "_Storage" => {
            let mode = extract_single_string_attr(attr)?;
            if !matches!(mode.as_str(), "contiguous" | "chunked" | "compact") {
                return Err(sem_err(
                    attr.span,
                    format!("invalid _Storage value '{mode}'"),
                ));
            }
            *requested_storage = Some((mode, attr.span));
        }
        "_ChunkSizes" => {
            let mut chunks = Vec::with_capacity(attr.values.len());
            for v in &attr.values {
                let CdlAttrValue::Scalar(s) = v else {
                    return Err(sem_err(attr.span, "_ChunkSizes expects integers"));
                };
                let n = scalar_to_u64(s)?;
                if n == 0 {
                    return Err(sem_err(s.span(), "_ChunkSizes entries must be > 0"));
                }
                chunks.push(n);
            }
            builder.set_variable_chunking(var_id, chunks)?;
            *has_explicit_chunks = true;
        }
        "_DeflateLevel" => {
            let Some(CdlAttrValue::Scalar(s)) = attr.values.first() else {
                return Err(sem_err(attr.span, "_DeflateLevel expects an integer"));
            };
            let lvl = scalar_to_u64(s)?;
            if lvl > 9 {
                return Err(sem_err(s.span(), "_DeflateLevel must be in 0..=9"));
            }
            *deflate_level = Some(u8::try_from(lvl).unwrap_or(0));
        }
        "_Shuffle" => {
            *shuffle = extract_bool_attr(attr)?;
        }
        "_Fletcher32" => {
            let enabled = extract_bool_attr(attr)?;
            *fletcher32 = enabled;
            builder.set_variable_fletcher32(var_id, enabled)?;
        }
        "_NoFill" => {
            let enabled = extract_bool_attr(attr)?;
            *no_fill = enabled;
            builder.set_variable_no_fill(var_id, enabled)?;
        }
        "_Endianness" => {
            let mode = extract_single_string_attr(attr)?;
            if !matches!(mode.as_str(), "little" | "big" | "native") {
                return Err(sem_err(
                    attr.span,
                    format!("invalid _Endianness value '{mode}'"),
                ));
            }
            *requested_endianness = Some((mode, attr.span));
        }
        _ => {}
    }
    Ok(())
}

fn extract_single_string_attr(attr: &CdlAttrDef) -> Result<String> {
    match attr.values.as_slice() {
        [CdlAttrValue::Scalar(CdlScalar::Str(s, _))] => Ok(s.clone()),
        [CdlAttrValue::Scalar(CdlScalar::Ident(s, _))] => Ok(s.clone()),
        _ => Err(sem_err(
            attr.span,
            format!("attribute '{}' expects a single string value", attr.name),
        )),
    }
}

fn extract_bool_attr(attr: &CdlAttrDef) -> Result<bool> {
    match attr.values.as_slice() {
        [CdlAttrValue::Scalar(CdlScalar::Str(s, sp))]
        | [CdlAttrValue::Scalar(CdlScalar::Ident(s, sp))] => {
            match s.to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => Ok(true),
                "false" | "0" | "no" => Ok(false),
                _ => Err(sem_err(
                    *sp,
                    format!("attribute '{}' expects 'true' or 'false'", attr.name),
                )),
            }
        }
        [CdlAttrValue::Scalar(CdlScalar::Int { value, .. })] => Ok(*value != 0),
        _ => Err(sem_err(
            attr.span,
            format!("attribute '{}' expects a boolean value", attr.name),
        )),
    }
}

fn compile_attr_value_with_raw(
    attr: &CdlAttrDef,
    ancestors: &[GroupScope],
    current_types: &BTreeMap<String, NcType>,
) -> Result<(NcAttrValue, Option<Vec<u8>>)> {
    if let Some(explicit) = &attr.explicit_type {
        let dtype = resolve_type_ref(explicit, ancestors, current_types, attr.span)?;
        return compile_attr_value_for_type_with_raw(attr, &dtype, ancestors, current_types);
    }
    if attr.values.is_empty() {
        return Ok((NcAttrValue::Chars(String::new()), None));
    }
    let Some(first) = attr.values.first() else {
        return Ok((NcAttrValue::Chars(String::new()), None));
    };
    match first {
        CdlAttrValue::Compound(_) => Err(sem_err(
            attr.span,
            format!(
                "compound attribute '{}' requires an explicit type prefix",
                attr.name
            ),
        )),
        CdlAttrValue::Scalar(CdlScalar::Str(_, _) | CdlScalar::RawStr(_, _)) => {
            if attr.values.len() == 1 {
                if let CdlAttrValue::Scalar(CdlScalar::Str(s, _)) = first {
                    return Ok((NcAttrValue::Chars(s.clone()), None));
                }
                if let CdlAttrValue::Scalar(CdlScalar::RawStr(bytes, _)) = first {
                    return Ok(raw_bytes_to_chars_attr(bytes.clone()));
                }
            }
            let mut items = Vec::with_capacity(attr.values.len());
            for v in &attr.values {
                match v {
                    CdlAttrValue::Scalar(CdlScalar::Str(s, _)) => items.push(s.clone()),
                    CdlAttrValue::Scalar(CdlScalar::RawStr(_, sp)) => {
                        return Err(sem_err(
                            *sp,
                            format!("NC_STRING attribute '{}' must be valid UTF-8", attr.name),
                        ));
                    }
                    _ => {
                        return Err(sem_err(
                            attr.span,
                            format!("mixed attribute value types in '{}'", attr.name),
                        ));
                    }
                }
            }
            Ok((NcAttrValue::Strings(items), None))
        }
        CdlAttrValue::Scalar(CdlScalar::Float { is_f32, .. }) => {
            let ty = if *is_f32 {
                NcType::Float
            } else {
                NcType::Double
            };
            compile_attr_value_for_type_with_raw(attr, &ty, ancestors, current_types)
        }
        CdlAttrValue::Scalar(CdlScalar::Int { suffix, .. }) => {
            let ty = match suffix {
                IntSuffix::Byte => NcType::Byte,
                IntSuffix::UByte => NcType::UByte,
                IntSuffix::Short => NcType::Short,
                IntSuffix::UShort => NcType::UShort,
                IntSuffix::None | IntSuffix::Int => NcType::Int,
                IntSuffix::UInt => NcType::UInt,
                IntSuffix::Int64 => NcType::Int64,
                IntSuffix::UInt64 => NcType::UInt64,
            };
            compile_attr_value_for_type_with_raw(attr, &ty, ancestors, current_types)
        }
        CdlAttrValue::Scalar(CdlScalar::Char(_, _)) => {
            let mut bytes = Vec::with_capacity(attr.values.len());
            for v in &attr.values {
                match v {
                    CdlAttrValue::Scalar(CdlScalar::Char(b, _)) => bytes.push(*b),
                    _ => {
                        return Err(sem_err(
                            attr.span,
                            format!("mixed char literals in attribute '{}'", attr.name),
                        ));
                    }
                }
            }
            Ok(raw_bytes_to_chars_attr(bytes))
        }
        CdlAttrValue::Scalar(CdlScalar::OpaqueHex(_, _)) => Err(sem_err(
            attr.span,
            format!("opaque attribute '{}' requires an explicit type", attr.name),
        )),
        CdlAttrValue::Scalar(CdlScalar::Fill(sp)) => Err(sem_err(
            *sp,
            format!(
                "fill placeholder '_' is not valid in attribute '{}'",
                attr.name
            ),
        )),
        CdlAttrValue::Scalar(CdlScalar::Ident(id, sp)) => Err(sem_err(
            *sp,
            format!("unexpected identifier '{id}' in attribute '{}'", attr.name),
        )),
    }
}

fn raw_bytes_to_chars_attr(raw: Vec<u8>) -> (NcAttrValue, Option<Vec<u8>>) {
    match String::from_utf8(raw) {
        Ok(valid) => (NcAttrValue::Chars(valid), None),
        Err(err) => {
            let bytes = err.into_bytes();
            let text: String = bytes.iter().map(|&b| char::from(b)).collect();
            (NcAttrValue::Chars(text), Some(bytes))
        }
    }
}

fn compile_attr_value_for_type_with_raw(
    attr: &CdlAttrDef,
    dtype: &NcType,
    _ancestors: &[GroupScope],
    _current_types: &BTreeMap<String, NcType>,
) -> Result<(NcAttrValue, Option<Vec<u8>>)> {
    let scalars = |expected: &str| -> Result<Vec<&CdlScalar>> {
        let mut out = Vec::with_capacity(attr.values.len());
        for v in &attr.values {
            match v {
                CdlAttrValue::Scalar(s) => out.push(s),
                CdlAttrValue::Compound(_) => {
                    return Err(sem_err(
                        attr.span,
                        format!("attribute '{}' expected {expected}", attr.name),
                    ));
                }
            }
        }
        Ok(out)
    };
    let val = match dtype {
        NcType::Byte => NcAttrValue::Bytes(
            scalars("byte")?
                .into_iter()
                .map(|s| scalar_to_i8(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::UByte => NcAttrValue::UBytes(
            scalars("ubyte")?
                .into_iter()
                .map(|s| scalar_to_u8(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::Short => NcAttrValue::Shorts(
            scalars("short")?
                .into_iter()
                .map(|s| scalar_to_i16(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::UShort => NcAttrValue::UShorts(
            scalars("ushort")?
                .into_iter()
                .map(|s| scalar_to_u16(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::Int => NcAttrValue::Ints(
            scalars("int")?
                .into_iter()
                .map(|s| scalar_to_i32(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::UInt => NcAttrValue::UInts(
            scalars("uint")?
                .into_iter()
                .map(|s| scalar_to_u32(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::Int64 => NcAttrValue::Int64s(
            scalars("int64")?
                .into_iter()
                .map(|s| scalar_to_i64(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::UInt64 => NcAttrValue::UInt64s(
            scalars("uint64")?
                .into_iter()
                .map(|s| scalar_to_u64_fill(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::Float => NcAttrValue::Floats(
            scalars("float")?
                .into_iter()
                .map(|s| scalar_to_f32(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::Double => NcAttrValue::Doubles(
            scalars("double")?
                .into_iter()
                .map(|s| scalar_to_f64(s, None))
                .collect::<Result<_>>()?,
        ),
        NcType::Char => {
            let mut raw = Vec::new();
            for s in scalars("char")? {
                match s {
                    CdlScalar::Str(st, _) => raw.extend_from_slice(st.as_bytes()),
                    CdlScalar::RawStr(bytes, _) => raw.extend_from_slice(bytes),
                    CdlScalar::Char(b, _) => raw.push(*b),
                    other => {
                        return Err(sem_err(
                            other.span(),
                            format!("expected string or char in attribute '{}'", attr.name),
                        ));
                    }
                }
            }
            return Ok(raw_bytes_to_chars_attr(raw));
        }
        NcType::String => {
            let mut out = Vec::new();
            for s in scalars("string")? {
                match s {
                    CdlScalar::Str(st, _) => out.push(st.clone()),
                    CdlScalar::RawStr(_, sp) => {
                        return Err(sem_err(
                            *sp,
                            format!("NC_STRING attribute '{}' must be valid UTF-8", attr.name),
                        ));
                    }
                    other => {
                        return Err(sem_err(
                            other.span(),
                            format!("expected string literal in attribute '{}'", attr.name),
                        ));
                    }
                }
            }
            NcAttrValue::Strings(out)
        }
        NcType::Enum { .. }
        | NcType::Opaque { .. }
        | NcType::Compound { .. }
        | NcType::Array { .. }
        | NcType::VLen { .. } => {
            let mut values = Vec::with_capacity(attr.values.len());
            for item in &attr.values {
                let dv = attr_value_to_data_value(item, attr.span);
                values.push(compile_udt_attr_value(&dv, dtype, &attr.name, attr.span)?);
            }
            NcAttrValue::UserDefined {
                dtype: dtype.clone(),
                values,
            }
        }
    };
    Ok((val, None))
}

fn attr_value_to_data_value(val: &CdlAttrValue, fallback_span: Span) -> CdlDataValue {
    match val {
        CdlAttrValue::Scalar(s) => CdlDataValue::Scalar(s.clone()),
        CdlAttrValue::Compound(items) => CdlDataValue::Braced(items.clone(), fallback_span),
    }
}

fn collect_array_attr_items<'a>(
    val: &'a CdlDataValue,
    dims: &[u64],
    expected: usize,
    out: &mut Vec<&'a CdlDataValue>,
) {
    match val {
        CdlDataValue::Braced(items, _) => {
            if items.len() == expected {
                out.extend(items.iter());
            } else if dims.len() >= 2 && items.len() as u64 == dims[0] {
                let sub_expected = usize::try_from(
                    checked_shape_elements(&dims[1..], "array attribute sub-shape").unwrap_or(0),
                )
                .unwrap_or(0);
                for item in items {
                    collect_array_attr_items(item, &dims[1..], sub_expected, out);
                }
            }
        }
        scalar if expected == 1 => out.push(scalar),
        _ => {}
    }
}

fn compile_udt_attr_value(
    val: &CdlDataValue,
    dtype: &NcType,
    attr_name: &str,
    fallback_span: Span,
) -> Result<NcValue> {
    match dtype {
        NcType::Compound { fields, .. } => {
            let CdlDataValue::Braced(items, sp) = val else {
                return Err(sem_err(
                    fallback_span,
                    format!("compound attribute '{attr_name}' value must be enclosed in '{{...}}'"),
                ));
            };
            if items.len() != fields.len() {
                return Err(sem_err(
                    *sp,
                    format!(
                        "compound attribute '{attr_name}' expects {} fields, got {}",
                        fields.len(),
                        items.len()
                    ),
                ));
            }
            let mut out = Vec::with_capacity(fields.len());
            for (field, item) in fields.iter().zip(items.iter()) {
                out.push(NcCompoundValueField {
                    name: field.name.clone(),
                    value: compile_udt_attr_value(item, &field.dtype, attr_name, *sp)?,
                });
            }
            Ok(NcValue::Compound(out))
        }
        NcType::Array { base, dims } => {
            let total_elems = checked_shape_elements(dims, "array attribute element count")?;
            let expected = usize::try_from(total_elems).map_err(|_| {
                sem_err(fallback_span, "array attribute element count exceeds usize")
            })?;
            let mut flat: Vec<&CdlDataValue> = Vec::with_capacity(expected);
            collect_array_attr_items(val, dims, expected, &mut flat);
            if flat.len() != expected {
                return Err(sem_err(
                    fallback_span,
                    format!(
                        "array attribute '{attr_name}' expects {expected} elements, got {}",
                        flat.len()
                    ),
                ));
            }
            let mut values = Vec::with_capacity(expected);
            for item in flat {
                values.push(compile_udt_attr_value(
                    item,
                    base,
                    attr_name,
                    fallback_span,
                )?);
            }
            Ok(NcValue::Array(NcArrayValue {
                dims: dims.clone(),
                values,
            }))
        }
        NcType::VLen { base } => {
            let CdlDataValue::Braced(items, sp) = val else {
                return Err(sem_err(
                    fallback_span,
                    format!("vlen attribute '{attr_name}' value must be enclosed in '{{...}}'"),
                ));
            };
            let mut values = Vec::with_capacity(items.len());
            for item in items {
                values.push(compile_udt_attr_value(item, base, attr_name, *sp)?);
            }
            Ok(NcValue::VLen(values))
        }
        NcType::Opaque { size, .. } => {
            let expected = usize::try_from(*size)
                .map_err(|_| sem_err(fallback_span, "opaque attribute size exceeds usize"))?;
            match val {
                CdlDataValue::Scalar(CdlScalar::OpaqueHex(bytes, sp)) => {
                    if bytes.len() != expected {
                        return Err(sem_err(
                            *sp,
                            format!(
                                "opaque literal length {} does not match size {expected} in attribute '{attr_name}'",
                                bytes.len()
                            ),
                        ));
                    }
                    Ok(NcValue::Opaque(bytes.clone()))
                }
                _ => Err(sem_err(
                    fallback_span,
                    format!("expected opaque hex literal in attribute '{attr_name}'"),
                )),
            }
        }
        NcType::Enum { base, members } => {
            let CdlDataValue::Scalar(s) = val else {
                return Err(sem_err(
                    fallback_span,
                    format!("expected scalar enum value in attribute '{attr_name}'"),
                ));
            };
            let value = encode_enum_scalar(s, base, members, None)?;
            let member = members
                .iter()
                .find(|m| m.value == value)
                .map(|m| m.name.clone());
            Ok(NcValue::Enum(NcEnumValue { value, member }))
        }
        prim => {
            let CdlDataValue::Scalar(s) = val else {
                return Err(sem_err(
                    fallback_span,
                    format!("expected scalar value in attribute '{attr_name}'"),
                ));
            };
            match prim {
                NcType::Byte => Ok(NcValue::Byte(scalar_to_i8(s, None)?)),
                NcType::UByte => Ok(NcValue::UByte(scalar_to_u8(s, None)?)),
                NcType::Char => match s {
                    CdlScalar::Char(b, _) => Ok(NcValue::Char(*b)),
                    other => Ok(NcValue::Char(scalar_to_u8(other, None)?)),
                },
                NcType::Short => Ok(NcValue::Short(scalar_to_i16(s, None)?)),
                NcType::UShort => Ok(NcValue::UShort(scalar_to_u16(s, None)?)),
                NcType::Int => Ok(NcValue::Int(scalar_to_i32(s, None)?)),
                NcType::UInt => Ok(NcValue::UInt(scalar_to_u32(s, None)?)),
                NcType::Int64 => Ok(NcValue::Int64(scalar_to_i64(s, None)?)),
                NcType::UInt64 => Ok(NcValue::UInt64(scalar_to_u64_fill(s, None)?)),
                NcType::Float => Ok(NcValue::Float(scalar_to_f32(s, None)?)),
                NcType::Double => Ok(NcValue::Double(scalar_to_f64(s, None)?)),
                NcType::String => match s {
                    CdlScalar::Str(st, _) => Ok(NcValue::String(st.clone())),
                    other => Err(sem_err(
                        other.span(),
                        format!("expected string literal in attribute '{attr_name}'"),
                    )),
                },
                other => Err(sem_err(
                    fallback_span,
                    format!("unsupported attribute element type {other:?}"),
                )),
            }
        }
    }
}

fn finalize_unlimited_variables(
    builder: &mut NcFileBuilder,
    unlim_extents: &BTreeMap<DimensionId, u64>,
    vars: &[DeferredUnlimitedVar],
    is_nc4_output: bool,
) -> Result<()> {
    for var in vars {
        let final_shape: Vec<u64> = var
            .dims
            .iter()
            .map(|&(dim_id, fixed_sz, is_unlim)| {
                if is_unlim {
                    unlim_extents.get(&dim_id).copied().unwrap_or(0)
                } else {
                    fixed_sz.unwrap_or(0)
                }
            })
            .collect();
        let count = checked_shape_elements(&final_shape, "unlimited variable element count")?;
        if count == 0 {
            continue;
        }
        if var.no_fill
            && is_nc4_output
            && !var.has_data
            && !matches!(var.dtype, NcType::String | NcType::VLen { .. })
        {
            continue;
        }
        if !var.has_data {
            let origin = var.no_fill.then(|| vec![0u64; final_shape.len()]);
            write_fill_region(
                builder,
                var.id,
                &var.dtype,
                origin.as_deref(),
                &final_shape,
                var.fill_attr.as_ref(),
                var.no_fill,
                var.span,
            )?;
        } else if let Some((u_ax, written_len)) = var.written_unlim {
            if written_len < final_shape[u_ax] {
                let mut origin = vec![0u64; final_shape.len()];
                origin[u_ax] = written_len;
                let mut tail_shape = final_shape.clone();
                tail_shape[u_ax] = final_shape[u_ax] - written_len;
                write_fill_region(
                    builder,
                    var.id,
                    &var.dtype,
                    Some(&origin),
                    &tail_shape,
                    var.fill_attr.as_ref(),
                    var.no_fill,
                    var.span,
                )?;
            }
        }
    }
    Ok(())
}

fn compile_data_stmt(
    builder: &mut NcFileBuilder,
    var_id: VariableId,
    dtype: &NcType,
    dim_info: &[(Option<u64>, bool)],
    fill_attr: Option<&NcAttrValue>,
    stmt: &CdlDataStmt,
) -> Result<u64> {
    if stmt.values.is_empty() {
        return Ok(0);
    }
    let mut flattened_scalars: Option<Vec<&CdlScalar>> = None;
    macro_rules! expect_scalars {
        ($conv:expr) => {{
            let scalars = match &flattened_scalars {
                Some(s) => s,
                None => {
                    let s = collect_data_scalars(dim_info, stmt, "scalar variable")?;
                    flattened_scalars.insert(s)
                }
            };
            let mut out = Vec::with_capacity(scalars.len());
            for &s in scalars {
                out.push($conv(s)?);
            }
            out
        }};
    }

    let written_elems = match dtype {
        NcType::Byte => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_BYTE));
            let vals: Vec<i8> = expect_scalars!(|s| scalar_to_i8(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::UByte => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_UBYTE));
            let vals: Vec<u8> = expect_scalars!(|s| scalar_to_u8(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::Short => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_SHORT));
            let vals: Vec<i16> = expect_scalars!(|s| scalar_to_i16(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::UShort => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_USHORT));
            let vals: Vec<u16> = expect_scalars!(|s| scalar_to_u16(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::Int => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_INT));
            let vals: Vec<i32> = expect_scalars!(|s| scalar_to_i32(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::UInt => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_UINT));
            let vals: Vec<u32> = expect_scalars!(|s| scalar_to_u32(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::Int64 => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_INT64));
            let vals: Vec<i64> = expect_scalars!(|s| scalar_to_i64(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::UInt64 => {
            let fill = fill_u128(fill_attr, u128::from(NC_FILL_UINT64));
            let vals: Vec<u64> = expect_scalars!(|s| scalar_to_u64_fill(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::Float => {
            let fill = match fill_attr {
                Some(NcAttrValue::Floats(v)) => v.first().copied().unwrap_or(NC_FILL_FLOAT),
                _ => NC_FILL_FLOAT,
            };
            let vals: Vec<f32> = expect_scalars!(|s| scalar_to_f32(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::Double => {
            let fill = match fill_attr {
                Some(NcAttrValue::Doubles(v)) => v.first().copied().unwrap_or(NC_FILL_DOUBLE),
                _ => NC_FILL_DOUBLE,
            };
            let vals: Vec<f64> = expect_scalars!(|s| scalar_to_f64(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::Char => {
            let scalars = collect_data_scalars(dim_info, stmt, "char variable")?;
            let all_strings = scalars.iter().all(|v| v.as_str_bytes().is_some());
            let has_raw_bytes = scalars.iter().any(|v| matches!(v, CdlScalar::RawStr(_, _)));
            let all_str_or_fill = scalars
                .iter()
                .all(|v| v.as_str_bytes().is_some() || matches!(v, CdlScalar::Fill(_)));
            let has_str = scalars.iter().any(|v| v.as_str_bytes().is_some());
            let fill_byte = fill_char_byte(fill_attr);
            if all_strings && !has_raw_bytes && dim_info.last().and_then(|(s, _)| *s).is_some() {
                let mut strings = Vec::with_capacity(scalars.len());
                for v in scalars {
                    if let CdlScalar::Str(s, _) = v {
                        strings.push(s.as_str());
                    }
                }
                builder.write_char_variable_strings(var_id, &strings)?;
                let width = dim_info.last().and_then(|(s, _)| *s).unwrap_or(1);
                (strings.len() as u64).saturating_mul(width)
            } else if all_str_or_fill && has_str && !dim_info.is_empty() {
                let bytes = if let Some((Some(width_u64), false)) = dim_info.last().copied() {
                    let leading = &dim_info[..dim_info.len() - 1];
                    let unlim_count = leading.iter().filter(|(_, unlim)| *unlim).count();
                    let has_unlim_leading = unlim_count == 1;
                    let fixed_rows = if unlim_count > 0 {
                        None
                    } else {
                        leading.iter().try_fold(1usize, |acc, (sz, _)| {
                            sz.and_then(|n| usize::try_from(n).ok())
                                .and_then(|n| acc.checked_mul(n))
                        })
                    };
                    if has_unlim_leading || fixed_rows == Some(scalars.len()) {
                        let width = usize::try_from(width_u64)
                            .map_err(|_| sem_err(stmt.span, "char string width exceeds usize"))?;
                        encode_padded_char_rows(&scalars, width, fill_byte, stmt.span)?
                    } else {
                        encode_char_scalar_bytes(&scalars, fill_byte)?
                    }
                } else {
                    encode_char_scalar_bytes(&scalars, fill_byte)?
                };
                builder.write_char_variable(var_id, &bytes)?;
                bytes.len() as u64
            } else {
                let bytes = encode_char_scalar_bytes(&scalars, fill_byte)?;
                builder.write_char_variable(var_id, &bytes)?;
                bytes.len() as u64
            }
        }
        NcType::String => {
            let scalars = collect_data_scalars(dim_info, stmt, "string variable")?;
            let fill_val = fill_string(fill_attr);
            let mut strings = Vec::with_capacity(scalars.len());
            for v in scalars {
                match v {
                    CdlScalar::Str(s, _) => strings.push(s.clone()),
                    CdlScalar::RawStr(_, sp) => {
                        return Err(sem_err(
                            *sp,
                            "NC_STRING variable values must be valid UTF-8",
                        ));
                    }
                    CdlScalar::Fill(_) => strings.push(fill_val.to_string()),
                    _ => {
                        return Err(sem_err(
                            stmt.span,
                            "string variable expects string literals or '_'",
                        ));
                    }
                }
            }
            builder.write_string_variable(var_id, &strings)?;
            strings.len() as u64
        }
        NcType::Enum { base, members } => {
            let scalars = collect_data_scalars(dim_info, stmt, "enum variable")?;
            let mut vals = Vec::with_capacity(scalars.len());
            for s in scalars {
                vals.push(encode_enum_scalar(s, base, members, fill_attr)?);
            }
            builder.write_enum_variable(var_id, &vals)?;
            vals.len() as u64
        }
        NcType::Opaque { size, .. } => {
            let expected = usize::try_from(*size)
                .map_err(|_| sem_err(stmt.span, "opaque element size exceeds usize"))?;
            let scalars = collect_data_scalars(dim_info, stmt, "opaque variable")?;
            let fill_blob = fill_opaque_bytes(fill_attr, expected);
            let mut blobs = Vec::with_capacity(scalars.len());
            for v in scalars {
                match v {
                    CdlScalar::OpaqueHex(bytes, sp) => {
                        if bytes.len() != expected {
                            return Err(sem_err(
                                *sp,
                                format!(
                                    "opaque literal length {} does not match declared size {expected}",
                                    bytes.len()
                                ),
                            ));
                        }
                        blobs.push(bytes.clone());
                    }
                    CdlScalar::Fill(_) => blobs.push(fill_blob.clone()),
                    _ => {
                        return Err(sem_err(
                            stmt.span,
                            "opaque variable expects hex literals (0x...)",
                        ));
                    }
                }
            }
            builder.write_opaque_variable(var_id, &blobs)?;
            blobs.len() as u64
        }
        NcType::Compound { .. } | NcType::Array { .. } => {
            let elems =
                collect_udt_values(&stmt.values, dim_info.len(), dtype, "user-defined variable")?;
            let count = elems.len() as u64;
            let mut buf = Vec::new();
            for v in elems {
                encode_fixed_udt_le(v, dtype, &mut buf, stmt.span)?;
            }
            builder.write_user_defined_variable_bytes(var_id, &buf)?;
            count
        }
        NcType::VLen { base } => {
            let elems = collect_udt_values(&stmt.values, dim_info.len(), dtype, "vlen variable")?;
            let mut seqs = Vec::with_capacity(elems.len());
            for v in elems {
                let CdlDataValue::Braced(items, sp) = v else {
                    return Err(sem_err(
                        stmt.span,
                        "vlen variable expects braced sequences '{...}'",
                    ));
                };
                let mut seq_bytes = Vec::new();
                for item in items {
                    encode_fixed_udt_le(item, base, &mut seq_bytes, *sp)?;
                }
                seqs.push(seq_bytes);
            }
            builder.write_vlen_variable_bytes(var_id, &seqs)?;
            seqs.len() as u64
        }
    };
    Ok(written_elems)
}

fn encode_padded_char_rows(
    scalars: &[&CdlScalar],
    width: usize,
    fill_byte: u8,
    span: Span,
) -> Result<Vec<u8>> {
    let total = scalars
        .len()
        .checked_mul(width)
        .ok_or_else(|| sem_err(span, "char variable byte count overflows usize"))?;
    let mut out = Vec::with_capacity(total);
    for v in scalars {
        if let Some(b) = v.as_str_bytes() {
            let sp = v.span();
            if b.contains(&0) {
                return Err(sem_err(sp, "char string values cannot contain NUL bytes"));
            }
            if b.len() > width {
                return Err(sem_err(
                    sp,
                    format!(
                        "char string value is {} bytes, exceeding fixed width {width}",
                        b.len()
                    ),
                ));
            }
            out.extend_from_slice(b);
            out.resize(out.len() + (width - b.len()), 0);
        } else {
            match v {
                CdlScalar::Fill(_) => {
                    out.resize(out.len() + width, fill_byte);
                }
                other => return Err(sem_err(other.span(), "expected string literal or '_'")),
            }
        }
    }
    Ok(out)
}

fn encode_char_scalar_bytes(scalars: &[&CdlScalar], fill_byte: u8) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for v in scalars {
        if let Some(b) = v.as_str_bytes() {
            bytes.extend_from_slice(b);
        } else {
            match v {
                CdlScalar::Char(b, _) => bytes.push(*b),
                CdlScalar::Fill(_) => bytes.push(fill_byte),
                s => bytes.push(scalar_to_i8(s, None)? as u8),
            }
        }
    }
    Ok(bytes)
}

fn encode_enum_scalar(
    scalar: &CdlScalar,
    base: &NcType,
    members: &[NcEnumMember],
    fill_attr: Option<&NcAttrValue>,
) -> Result<NcIntegerValue> {
    match scalar {
        CdlScalar::Ident(name, sp) => members
            .iter()
            .find(|m| m.name == *name)
            .map(|m| m.value)
            .ok_or_else(|| sem_err(*sp, format!("unknown enum member '{name}'"))),
        CdlScalar::Int { value, span, .. } => narrow_i128_to_enum_value(base, *value, *span),
        CdlScalar::Fill(_) => fill_enum_value(fill_attr, base, members)
            .ok_or_else(|| sem_err(scalar.span(), "enum has no members for fill value")),
        _ => Err(sem_err(
            scalar.span(),
            "enum value must be member identifier or integer",
        )),
    }
}

fn encode_fixed_udt_le(
    val: &CdlDataValue,
    dtype: &NcType,
    out: &mut Vec<u8>,
    fallback_span: Span,
) -> Result<()> {
    match dtype {
        NcType::Compound { size, fields } => {
            let CdlDataValue::Braced(items, sp) = val else {
                return Err(sem_err(
                    fallback_span,
                    "compound value must be enclosed in '{...}'",
                ));
            };
            if items.len() != fields.len() {
                return Err(sem_err(
                    *sp,
                    format!(
                        "compound expects {} fields, got {}",
                        fields.len(),
                        items.len()
                    ),
                ));
            }
            let total =
                usize::try_from(*size).map_err(|_| sem_err(*sp, "compound size exceeds usize"))?;
            let start = out.len();
            out.resize(start + total, 0);
            for (field, item) in fields.iter().zip(items.iter()) {
                let mut fbuf = Vec::new();
                encode_fixed_udt_le(item, &field.dtype, &mut fbuf, *sp)?;
                let off = usize::try_from(field.offset)
                    .map_err(|_| sem_err(*sp, "compound field offset exceeds usize"))?;
                let end = start + off + fbuf.len();
                if end > start + total {
                    return Err(sem_err(*sp, "compound field overflows struct size"));
                }
                out[start + off..end].copy_from_slice(&fbuf);
            }
            Ok(())
        }
        NcType::Array { base, dims } => {
            let total_elems = checked_shape_elements(dims, "array field element count")?;
            let expected = usize::try_from(total_elems)
                .map_err(|_| sem_err(fallback_span, "array field element count exceeds usize"))?;
            let mut flat: Vec<&CdlDataValue> = Vec::with_capacity(expected);
            flatten_data_values(val, &mut flat);
            if flat.len() != expected {
                return Err(sem_err(
                    fallback_span,
                    format!(
                        "array field expects {expected} elements, got {}",
                        flat.len()
                    ),
                ));
            }
            for item in flat {
                encode_fixed_udt_le(item, base, out, fallback_span)?;
            }
            Ok(())
        }
        NcType::Opaque { size, .. } => {
            let expected = usize::try_from(*size)
                .map_err(|_| sem_err(fallback_span, "opaque size exceeds usize"))?;
            match val {
                CdlDataValue::Scalar(CdlScalar::OpaqueHex(bytes, sp)) => {
                    if bytes.len() != expected {
                        return Err(sem_err(
                            *sp,
                            format!(
                                "opaque literal length {} does not match size {expected}",
                                bytes.len()
                            ),
                        ));
                    }
                    out.extend_from_slice(bytes);
                    Ok(())
                }
                _ => Err(sem_err(fallback_span, "expected opaque hex literal")),
            }
        }
        NcType::Enum { base, members } => {
            let CdlDataValue::Scalar(s) = val else {
                return Err(sem_err(fallback_span, "expected scalar enum value"));
            };
            let ev = encode_enum_scalar(s, base, members, None)?;
            write_enum_le(ev, out);
            Ok(())
        }
        prim => {
            let CdlDataValue::Scalar(s) = val else {
                return Err(sem_err(fallback_span, "expected scalar value"));
            };
            match prim {
                NcType::Byte => out.push(scalar_to_i8(s, Some(i128::from(NC_FILL_BYTE)))? as u8),
                NcType::UByte => out.push(scalar_to_u8(s, Some(i128::from(NC_FILL_UBYTE)))?),
                NcType::Char => match s {
                    CdlScalar::Char(b, _) => out.push(*b),
                    CdlScalar::Fill(_) => out.push(NC_FILL_CHAR),
                    other => out.push(scalar_to_u8(other, None)?),
                },
                NcType::Short => out.extend_from_slice(
                    &scalar_to_i16(s, Some(i128::from(NC_FILL_SHORT)))?.to_le_bytes(),
                ),
                NcType::UShort => out.extend_from_slice(
                    &scalar_to_u16(s, Some(i128::from(NC_FILL_USHORT)))?.to_le_bytes(),
                ),
                NcType::Int => out.extend_from_slice(
                    &scalar_to_i32(s, Some(i128::from(NC_FILL_INT)))?.to_le_bytes(),
                ),
                NcType::UInt => out.extend_from_slice(
                    &scalar_to_u32(s, Some(i128::from(NC_FILL_UINT)))?.to_le_bytes(),
                ),
                NcType::Int64 => out.extend_from_slice(
                    &scalar_to_i64(s, Some(i128::from(NC_FILL_INT64)))?.to_le_bytes(),
                ),
                NcType::UInt64 => out.extend_from_slice(
                    &scalar_to_u64_fill(s, Some(u128::from(NC_FILL_UINT64)))?.to_le_bytes(),
                ),
                NcType::Float => {
                    out.extend_from_slice(&scalar_to_f32(s, Some(NC_FILL_FLOAT))?.to_le_bytes())
                }
                NcType::Double => {
                    out.extend_from_slice(&scalar_to_f64(s, Some(NC_FILL_DOUBLE))?.to_le_bytes())
                }
                other => {
                    return Err(sem_err(
                        fallback_span,
                        format!("unsupported nested type {other:?}"),
                    ));
                }
            }
            Ok(())
        }
    }
}

fn max_brace_depth(val: &CdlDataValue) -> (usize, Span) {
    match val {
        CdlDataValue::Scalar(s) => (0, s.span()),
        CdlDataValue::Braced(items, sp) => {
            let child_max = items
                .iter()
                .map(|i| max_brace_depth(i).0)
                .max()
                .unwrap_or(0);
            (child_max + 1, *sp)
        }
    }
}

fn collect_data_scalars<'a>(
    dim_info: &[(Option<u64>, bool)],
    stmt: &'a CdlDataStmt,
    label: &str,
) -> Result<Vec<&'a CdlScalar>> {
    let rank = dim_info.len();
    let mut flat = Vec::with_capacity(stmt.values.len());
    for item in &stmt.values {
        let (depth, sp) = max_brace_depth(item);
        if depth > 0 && rank == 0 {
            return Err(sem_err(
                sp,
                format!("unexpected braced literal for scalar {label}"),
            ));
        }
        if depth > rank {
            return Err(sem_err(
                sp,
                format!("braced literal nesting depth {depth} exceeds variable rank {rank}"),
            ));
        }
        flatten_data_values(item, &mut flat);
    }
    let mut out = Vec::with_capacity(flat.len());
    for item in flat {
        let CdlDataValue::Scalar(s) = item else {
            return Err(sem_err(
                stmt.span,
                format!("unexpected nested braced literal for {label}"),
            ));
        };
        out.push(s);
    }
    Ok(out)
}

fn udt_max_brace_depth(dtype: &NcType) -> usize {
    match dtype {
        NcType::Compound { fields, .. } => {
            1 + fields
                .iter()
                .map(|f| udt_max_brace_depth(&f.dtype))
                .max()
                .unwrap_or(0)
        }
        NcType::Array { base, dims } => dims.len() + udt_max_brace_depth(base),
        NcType::VLen { base } => 1 + udt_max_brace_depth(base),
        _ => 0,
    }
}

fn matches_array_items(val: &CdlDataValue, base: &NcType, dims: &[u64]) -> bool {
    let Ok(total_elems) = checked_shape_elements(dims, "array match element count") else {
        return false;
    };
    let Ok(expected) = usize::try_from(total_elems) else {
        return false;
    };
    match val {
        CdlDataValue::Braced(items, _) => {
            if items.len() == expected && items.iter().all(|item| matches_udt_element(item, base)) {
                return true;
            }
            dims.len() >= 2
                && items.len() as u64 == dims[0]
                && items
                    .iter()
                    .all(|item| matches_array_items(item, base, &dims[1..]))
        }
        scalar => expected == 1 && matches_udt_element(scalar, base),
    }
}

fn matches_udt_element(val: &CdlDataValue, dtype: &NcType) -> bool {
    match dtype {
        NcType::Compound { fields, .. } => matches!(
            val,
            CdlDataValue::Braced(items, _)
                if items.len() == fields.len()
                    && items
                        .iter()
                        .zip(fields.iter())
                        .all(|(item, field)| matches_udt_element(item, &field.dtype))
        ),
        NcType::Array { base, dims } => matches_array_items(val, base, dims),
        NcType::VLen { base } => matches!(
            val,
            CdlDataValue::Braced(items, _)
                if items.iter().all(|item| matches_udt_element(item, base))
        ),
        _ => matches!(val, CdlDataValue::Scalar(_)),
    }
}

fn collect_udt_values<'a>(
    values: &'a [CdlDataValue],
    rank: usize,
    dtype: &NcType,
    label: &str,
) -> Result<Vec<&'a CdlDataValue>> {
    let max_depth = rank + udt_max_brace_depth(dtype);
    let mut out = Vec::with_capacity(values.len());
    for item in values {
        let (depth, sp) = max_brace_depth(item);
        if depth > max_depth {
            return Err(sem_err(
                sp,
                format!(
                    "braced literal nesting depth {depth} exceeds maximum {max_depth} for {label}"
                ),
            ));
        }
        collect_udt_value_inner(item, rank, dtype, &mut out);
    }
    Ok(out)
}

fn collect_udt_value_inner<'a>(
    val: &'a CdlDataValue,
    rem_rank: usize,
    dtype: &NcType,
    out: &mut Vec<&'a CdlDataValue>,
) {
    if rem_rank > 0 && !matches_udt_element(val, dtype) {
        if let CdlDataValue::Braced(items, _) = val {
            for item in items {
                collect_udt_value_inner(item, rem_rank - 1, dtype, out);
            }
            return;
        }
    }
    out.push(val);
}

fn flatten_data_values<'a>(val: &'a CdlDataValue, out: &mut Vec<&'a CdlDataValue>) {
    match val {
        CdlDataValue::Braced(items, _) => {
            for item in items {
                flatten_data_values(item, out);
            }
        }
        scalar => out.push(scalar),
    }
}

fn write_enum_le(val: NcIntegerValue, out: &mut Vec<u8>) {
    match val {
        NcIntegerValue::I8(v) => out.push(v as u8),
        NcIntegerValue::U8(v) => out.push(v),
        NcIntegerValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        NcIntegerValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        NcIntegerValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        NcIntegerValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        NcIntegerValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        NcIntegerValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
    }
}

fn shift_selection_origin(mut sel: NcSliceInfo, origin: Option<&[u64]>) -> NcSliceInfo {
    if let Some(orig) = origin {
        for (slot, &off) in sel.selections.iter_mut().zip(orig) {
            if let NcSliceInfoElem::Slice { start, end, .. } = slot {
                *start += off;
                *end += off;
            }
        }
    }
    sel
}

#[expect(clippy::too_many_arguments, reason = "internal CDL fill-region writer")]
fn write_fill_region(
    builder: &mut NcFileBuilder,
    var_id: VariableId,
    dtype: &NcType,
    origin: Option<&[u64]>,
    shape: &[u64],
    fill_attr: Option<&NcAttrValue>,
    zero_fill: bool,
    span: Span,
) -> Result<()> {
    let count = checked_shape_elements(shape, "fill region element count")?;
    if count == 0 {
        return Ok(());
    }
    let use_slice = origin.is_some() || count > STREAM_BATCH_ELEMENTS;

    macro_rules! fill_prim {
        ($ty:ty, $variant:ident, $default:expr, $zero:expr) => {{
            let v: $ty = if zero_fill {
                $zero
            } else {
                match fill_attr {
                    Some(NcAttrValue::$variant(f)) => f.first().copied().unwrap_or($default),
                    _ => $default,
                }
            };
            if !use_slice {
                let n = usize::try_from(count)
                    .map_err(|_| sem_err(span, "variable element count exceeds usize"))?;
                builder.write_variable(var_id, &vec![v; n])?;
            } else {
                let mut buf = Vec::new();
                for_each_slab(
                    shape,
                    STREAM_BATCH_ELEMENTS,
                    true,
                    &mut |sel, slab_shape| {
                        let slab_elems = usize::try_from(checked_shape_elements(
                            &slab_shape,
                            "prefill slab element count",
                        )?)
                        .map_err(|_| sem_err(span, "prefill slab exceeds usize"))?;
                        if buf.len() != slab_elems {
                            buf.resize(slab_elems, v);
                        }
                        let shifted = shift_selection_origin(sel, origin);
                        builder.write_variable_slice(var_id, &shifted, &buf)?;
                        Ok(())
                    },
                )?;
            }
        }};
    }

    match dtype {
        NcType::Byte => fill_prim!(i8, Bytes, NC_FILL_BYTE, 0),
        NcType::UByte => fill_prim!(u8, UBytes, NC_FILL_UBYTE, 0),
        NcType::Short => fill_prim!(i16, Shorts, NC_FILL_SHORT, 0),
        NcType::UShort => fill_prim!(u16, UShorts, NC_FILL_USHORT, 0),
        NcType::Int => fill_prim!(i32, Ints, NC_FILL_INT, 0),
        NcType::UInt => fill_prim!(u32, UInts, NC_FILL_UINT, 0),
        NcType::Int64 => fill_prim!(i64, Int64s, NC_FILL_INT64, 0),
        NcType::UInt64 => fill_prim!(u64, UInt64s, NC_FILL_UINT64, 0),
        NcType::Float => fill_prim!(f32, Floats, NC_FILL_FLOAT, 0.0),
        NcType::Double => fill_prim!(f64, Doubles, NC_FILL_DOUBLE, 0.0),
        NcType::Char => {
            let fill_byte = if zero_fill {
                0
            } else {
                fill_char_byte(fill_attr)
            };
            let mut buf = Vec::new();
            for_each_slab(
                shape,
                STREAM_BATCH_ELEMENTS,
                true,
                &mut |sel, slab_shape| {
                    let slab_elems = usize::try_from(checked_shape_elements(
                        &slab_shape,
                        "prefill char slab count",
                    )?)
                    .map_err(|_| sem_err(span, "prefill slab exceeds usize"))?;
                    if buf.len() != slab_elems {
                        buf.resize(slab_elems, fill_byte);
                    }
                    if !use_slice {
                        builder.write_char_variable(var_id, &buf)?;
                    } else {
                        let shifted = shift_selection_origin(sel, origin);
                        builder.write_char_variable_slice(var_id, &shifted, &buf)?;
                    }
                    Ok(())
                },
            )?;
        }
        NcType::String => {
            let fill_val = if zero_fill {
                ""
            } else {
                fill_string(fill_attr)
            };
            let mut buf: Vec<&str> = Vec::new();
            for_each_slab(
                shape,
                STREAM_BATCH_ELEMENTS,
                true,
                &mut |sel, slab_shape| {
                    let slab_elems = usize::try_from(checked_shape_elements(
                        &slab_shape,
                        "prefill string slab count",
                    )?)
                    .map_err(|_| sem_err(span, "prefill slab exceeds usize"))?;
                    if buf.len() != slab_elems {
                        buf.resize(slab_elems, fill_val);
                    }
                    if !use_slice {
                        builder.write_string_variable(var_id, &buf)?;
                    } else {
                        let shifted = shift_selection_origin(sel, origin);
                        builder.write_string_variable_slice(var_id, &shifted, &buf)?;
                    }
                    Ok(())
                },
            )?;
        }
        NcType::Enum { base, members } => {
            let fill_val = fill_enum_value(if zero_fill { None } else { fill_attr }, base, members)
                .ok_or_else(|| sem_err(span, "enum variable has no members for default fill"))?;
            let mut buf = Vec::new();
            for_each_slab(
                shape,
                STREAM_BATCH_ELEMENTS,
                true,
                &mut |sel, slab_shape| {
                    let slab_elems = usize::try_from(checked_shape_elements(
                        &slab_shape,
                        "prefill enum slab count",
                    )?)
                    .map_err(|_| sem_err(span, "prefill slab exceeds usize"))?;
                    if buf.len() != slab_elems {
                        buf.resize(slab_elems, fill_val);
                    }
                    if !use_slice {
                        builder.write_enum_variable(var_id, &buf)?;
                    } else {
                        let shifted = shift_selection_origin(sel, origin);
                        builder.write_enum_variable_slice(var_id, &shifted, &buf)?;
                    }
                    Ok(())
                },
            )?;
        }
        NcType::Opaque { size, .. } => {
            let elem_len = usize::try_from(*size)
                .map_err(|_| sem_err(span, "opaque element size exceeds usize"))?;
            let fill_blob = if zero_fill {
                vec![0u8; elem_len]
            } else {
                fill_opaque_bytes(fill_attr, elem_len)
            };
            let mut buf: Vec<&[u8]> = Vec::new();
            for_each_slab(
                shape,
                STREAM_BATCH_ELEMENTS,
                true,
                &mut |sel, slab_shape| {
                    let slab_elems = usize::try_from(checked_shape_elements(
                        &slab_shape,
                        "prefill opaque slab count",
                    )?)
                    .map_err(|_| sem_err(span, "prefill slab exceeds usize"))?;
                    if buf.len() != slab_elems {
                        buf.resize(slab_elems, fill_blob.as_slice());
                    }
                    if !use_slice {
                        builder.write_opaque_variable(var_id, &buf)?;
                    } else {
                        let shifted = shift_selection_origin(sel, origin);
                        builder.write_opaque_variable_slice(var_id, &shifted, &buf)?;
                    }
                    Ok(())
                },
            )?;
        }
        NcType::Compound { .. } | NcType::Array { .. } => {
            let elem_size = dtype.size()?;
            let mut buf = Vec::new();
            for_each_slab(
                shape,
                STREAM_BATCH_ELEMENTS,
                true,
                &mut |sel, slab_shape| {
                    let slab_elems = usize::try_from(checked_shape_elements(
                        &slab_shape,
                        "prefill udt slab count",
                    )?)
                    .map_err(|_| sem_err(span, "prefill slab exceeds usize"))?;
                    let byte_len = slab_elems.checked_mul(elem_size).ok_or_else(|| {
                        sem_err(span, "prefill udt slab byte size overflows usize")
                    })?;
                    if buf.len() != byte_len {
                        buf.resize(byte_len, 0u8);
                    }
                    if !use_slice {
                        builder.write_user_defined_variable_bytes(var_id, &buf)?;
                    } else {
                        let shifted = shift_selection_origin(sel, origin);
                        builder.write_user_defined_variable_slice_bytes(var_id, &shifted, &buf)?;
                    }
                    Ok(())
                },
            )?;
        }
        NcType::VLen { .. } => {
            let mut buf: Vec<&[u8]> = Vec::new();
            for_each_slab(
                shape,
                STREAM_BATCH_ELEMENTS,
                true,
                &mut |sel, slab_shape| {
                    let slab_elems = usize::try_from(checked_shape_elements(
                        &slab_shape,
                        "prefill vlen slab count",
                    )?)
                    .map_err(|_| sem_err(span, "prefill slab exceeds usize"))?;
                    if buf.len() != slab_elems {
                        buf.resize(slab_elems, &[]);
                    }
                    if !use_slice {
                        builder.write_vlen_variable_bytes(var_id, &buf)?;
                    } else {
                        let shifted = shift_selection_origin(sel, origin);
                        builder.write_vlen_variable_slice_bytes(var_id, &shifted, &buf)?;
                    }
                    Ok(())
                },
            )?;
        }
    }
    Ok(())
}

fn fill_char_byte(fill_attr: Option<&NcAttrValue>) -> u8 {
    match fill_attr {
        Some(NcAttrValue::Chars(s)) => s.as_bytes().first().copied().unwrap_or(NC_FILL_CHAR),
        Some(NcAttrValue::Bytes(v)) => v.first().map(|&x| x as u8).unwrap_or(NC_FILL_CHAR),
        Some(NcAttrValue::UBytes(v)) => v.first().copied().unwrap_or(NC_FILL_CHAR),
        _ => NC_FILL_CHAR,
    }
}

fn fill_string(fill_attr: Option<&NcAttrValue>) -> &str {
    match fill_attr {
        Some(NcAttrValue::Strings(v)) => v.first().map(String::as_str).unwrap_or(""),
        _ => "",
    }
}

fn fill_enum_value(
    fill_attr: Option<&NcAttrValue>,
    base: &NcType,
    members: &[NcEnumMember],
) -> Option<NcIntegerValue> {
    if let Some(NcAttrValue::UserDefined { values, .. }) = fill_attr {
        if let Some(NcValue::Enum(ev)) = values.first() {
            return Some(ev.value);
        }
    }
    let raw_int = fill_attr.and_then(|attr| match attr {
        NcAttrValue::Bytes(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::UBytes(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::Shorts(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::UShorts(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::Ints(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::UInts(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::Int64s(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::UInt64s(v) => v.first().map(|&x| i128::from(x)),
        _ => None,
    });
    raw_int
        .and_then(|val| narrow_i128_to_enum_value(base, val, Span::new(0, 0)).ok())
        .or_else(|| members.first().map(|m| m.value))
}

fn fill_opaque_bytes(fill_attr: Option<&NcAttrValue>, expected: usize) -> Vec<u8> {
    if let Some(NcAttrValue::UserDefined { values, .. }) = fill_attr {
        if let Some(NcValue::Opaque(b)) = values.first() {
            if b.len() == expected {
                return b.clone();
            }
        }
    }
    vec![0u8; expected]
}

fn fill_i128(fill_attr: Option<&NcAttrValue>, default: i128) -> i128 {
    fill_attr
        .and_then(|v| match v {
            NcAttrValue::Bytes(a) => a.first().map(|&x| i128::from(x)),
            NcAttrValue::UBytes(a) => a.first().map(|&x| i128::from(x)),
            NcAttrValue::Shorts(a) => a.first().map(|&x| i128::from(x)),
            NcAttrValue::UShorts(a) => a.first().map(|&x| i128::from(x)),
            NcAttrValue::Ints(a) => a.first().map(|&x| i128::from(x)),
            NcAttrValue::UInts(a) => a.first().map(|&x| i128::from(x)),
            NcAttrValue::Int64s(a) => a.first().map(|&x| i128::from(x)),
            _ => None,
        })
        .unwrap_or(default)
}

fn fill_u128(fill_attr: Option<&NcAttrValue>, default: u128) -> u128 {
    fill_attr
        .and_then(|v| match v {
            NcAttrValue::UInt64s(a) => a.first().map(|&x| u128::from(x)),
            _ => None,
        })
        .unwrap_or(default)
}

fn scalar_to_i128(scalar: &CdlScalar, fill: Option<i128>, ty_label: &str) -> Result<i128> {
    match scalar {
        CdlScalar::Fill(sp) => fill.ok_or_else(|| sem_err(*sp, "fill value '_' not allowed here")),
        CdlScalar::Int { value, .. } => Ok(*value),
        CdlScalar::Char(b, _) => Ok(i128::from(*b)),
        other => Err(sem_err(
            other.span(),
            format!("expected {ty_label} integer literal"),
        )),
    }
}

fn narrow_i128_to_enum_value(base: &NcType, val: i128, span: Span) -> Result<NcIntegerValue> {
    match base {
        NcType::Byte => i8::try_from(val)
            .map(NcIntegerValue::I8)
            .map_err(|_| sem_err(span, format!("enum value {val} overflows byte"))),
        NcType::UByte => u8::try_from(val)
            .map(NcIntegerValue::U8)
            .map_err(|_| sem_err(span, format!("enum value {val} overflows ubyte"))),
        NcType::Short => i16::try_from(val)
            .map(NcIntegerValue::I16)
            .map_err(|_| sem_err(span, format!("enum value {val} overflows short"))),
        NcType::UShort => u16::try_from(val)
            .map(NcIntegerValue::U16)
            .map_err(|_| sem_err(span, format!("enum value {val} overflows ushort"))),
        NcType::Int => i32::try_from(val)
            .map(NcIntegerValue::I32)
            .map_err(|_| sem_err(span, format!("enum value {val} overflows int"))),
        NcType::UInt => u32::try_from(val)
            .map(NcIntegerValue::U32)
            .map_err(|_| sem_err(span, format!("enum value {val} overflows uint"))),
        NcType::Int64 => i64::try_from(val)
            .map(NcIntegerValue::I64)
            .map_err(|_| sem_err(span, format!("enum value {val} overflows int64"))),
        NcType::UInt64 => u64::try_from(val)
            .map(NcIntegerValue::U64)
            .map_err(|_| sem_err(span, format!("enum value {val} overflows uint64"))),
        _ => Err(sem_err(span, "enum base type must be integer")),
    }
}

fn scalar_to_i8(s: &CdlScalar, fill: Option<i128>) -> Result<i8> {
    let v = scalar_to_i128(s, fill, "byte")?;
    i8::try_from(v).map_err(|_| sem_err(s.span(), format!("value {v} overflows byte")))
}

fn scalar_to_u8(s: &CdlScalar, fill: Option<i128>) -> Result<u8> {
    let v = scalar_to_i128(s, fill, "ubyte")?;
    u8::try_from(v).map_err(|_| sem_err(s.span(), format!("value {v} overflows ubyte")))
}

fn scalar_to_i16(s: &CdlScalar, fill: Option<i128>) -> Result<i16> {
    let v = scalar_to_i128(s, fill, "short")?;
    i16::try_from(v).map_err(|_| sem_err(s.span(), format!("value {v} overflows short")))
}

fn scalar_to_u16(s: &CdlScalar, fill: Option<i128>) -> Result<u16> {
    let v = scalar_to_i128(s, fill, "ushort")?;
    u16::try_from(v).map_err(|_| sem_err(s.span(), format!("value {v} overflows ushort")))
}

fn scalar_to_i32(s: &CdlScalar, fill: Option<i128>) -> Result<i32> {
    let v = scalar_to_i128(s, fill, "int")?;
    i32::try_from(v).map_err(|_| sem_err(s.span(), format!("value {v} overflows int")))
}

fn scalar_to_u32(s: &CdlScalar, fill: Option<i128>) -> Result<u32> {
    let v = scalar_to_i128(s, fill, "uint")?;
    u32::try_from(v).map_err(|_| sem_err(s.span(), format!("value {v} overflows uint")))
}

fn scalar_to_i64(s: &CdlScalar, fill: Option<i128>) -> Result<i64> {
    let v = scalar_to_i128(s, fill, "int64")?;
    i64::try_from(v).map_err(|_| sem_err(s.span(), format!("value {v} overflows int64")))
}

fn scalar_to_u64(s: &CdlScalar) -> Result<u64> {
    scalar_to_u64_fill(s, None)
}

fn scalar_to_u64_fill(s: &CdlScalar, fill: Option<u128>) -> Result<u64> {
    let u = match s {
        CdlScalar::Fill(sp) => {
            fill.ok_or_else(|| sem_err(*sp, "fill value '_' not allowed here"))?
        }
        CdlScalar::Int {
            unsigned_value: Some(u),
            ..
        } => *u,
        CdlScalar::Int { value, span, .. } => u128::try_from(*value)
            .map_err(|_| sem_err(*span, format!("value {value} overflows uint64")))?,
        other => return Err(sem_err(other.span(), "expected uint64 integer literal")),
    };
    u64::try_from(u).map_err(|_| sem_err(s.span(), format!("value {u} overflows uint64")))
}

fn parse_cdl_f32(raw: &str, span: Span) -> Result<f32> {
    let (neg, unsigned) = if let Some(rest) = raw.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = raw.strip_prefix('+') {
        (false, rest)
    } else {
        (false, raw)
    };
    if let Some((special, _)) = crate::parser::parse_special_float(unsigned) {
        let v = special as f32;
        return Ok(if neg { -v } else { v });
    }
    let core = unsigned
        .strip_suffix(['f', 'F', 'd', 'D'])
        .unwrap_or(unsigned);
    let v = core
        .parse::<f32>()
        .map_err(|e| sem_err(span, format!("invalid float literal '{raw}': {e}")))?;
    Ok(if neg { -v } else { v })
}

fn scalar_to_f32(s: &CdlScalar, fill: Option<f32>) -> Result<f32> {
    match s {
        CdlScalar::Fill(sp) => fill.ok_or_else(|| sem_err(*sp, "fill value '_' not allowed here")),
        CdlScalar::Float {
            raw, value, is_f32, ..
        } => {
            if *is_f32 {
                // Already parsed directly as `f32` in the lexer and widened losslessly to `f64`.
                Ok(*value as f32)
            } else {
                parse_cdl_f32(raw, s.span())
            }
        }
        CdlScalar::Int { value, .. } => Ok(*value as f32),
        other => Err(sem_err(other.span(), "expected float literal")),
    }
}

fn scalar_to_f64(s: &CdlScalar, fill: Option<f64>) -> Result<f64> {
    match s {
        CdlScalar::Fill(sp) => fill.ok_or_else(|| sem_err(*sp, "fill value '_' not allowed here")),
        CdlScalar::Float { value, .. } => Ok(*value),
        CdlScalar::Int { value, .. } => Ok(*value as f64),
        other => Err(sem_err(other.span(), "expected double literal")),
    }
}
