//! Semantic analyzer and compiler turning a parsed [`CdlFile`] into a NetCDF file
//! via `netcdf-writer`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use netcdf_core::{
    checked_shape_elements, NcAttrValue, NcCompoundField, NcEnumMember, NcFormat, NcIntegerValue,
    NcType, NC_FILL_BYTE, NC_FILL_CHAR, NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64,
    NC_FILL_SHORT, NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};
use netcdf_writer::{DimensionId, NcFileBuilder, NcWriteFormat, NcWriteOptions, VariableId};

use crate::ast::{
    CdlAttrDef, CdlAttrValue, CdlDataStmt, CdlDataValue, CdlFile, CdlGroup, CdlScalar, CdlTypeDef,
    CdlTypeRef, IntSuffix, Span,
};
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
    let mut writer = BufWriter::new(File::create(output_path)?);
    let written = compile_cdl_to_writer(cdl, format_override, &mut writer)?;
    writer.flush()?;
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
    full_path: String,
    fill_attr: Option<NcAttrValue>,
    no_fill: bool,
    has_data: bool,
}

fn build_nc_file(
    ast: &CdlFile,
    format_override: Option<NcWriteFormat>,
) -> Result<(NcFileBuilder, NcWriteFormat)> {
    let mut builder = NcFileBuilder::new();
    let mut requires_nc4 = !ast.root.groups.is_empty() || !ast.root.types.is_empty();
    let mut root_format_attr: Option<NcWriteFormat> = None;

    let mut scopes: Vec<GroupScope> = Vec::new();
    compile_group(
        &ast.root,
        "",
        &mut scopes,
        &mut builder,
        &mut requires_nc4,
        &mut root_format_attr,
    )?;

    let format = format_override.or(root_format_attr).unwrap_or_else(|| {
        if requires_nc4 {
            NcWriteFormat::Nc4
        } else {
            NcWriteFormat::AutoClassic
        }
    });
    Ok((builder, format))
}

fn compile_group(
    group: &CdlGroup,
    group_path: &str,
    scopes: &mut Vec<GroupScope>,
    builder: &mut NcFileBuilder,
    requires_nc4: &mut bool,
    root_format_attr: &mut Option<NcWriteFormat>,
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
                    &mut no_fill,
                )?;
                continue;
            }
            let val = if attr.name == "_FillValue" {
                let fv = compile_attr_value_for_type(attr, &dtype, scopes, &scope.types)?;
                fill_attr = Some(fv.clone());
                fv
            } else {
                compile_attr_value(attr, scopes, &scope.types)?
            };
            if matches!(
                val,
                NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. }
            ) {
                *requires_nc4 = true;
            }
            builder.add_variable_attribute(id, &attr.name, val)?;
        }
        if let Some(level) = deflate_level {
            builder.set_variable_deflate(id, Some(level), shuffle)?;
        } else if shuffle {
            builder.set_variable_shuffle(id, true)?;
        }

        scope.vars.insert(
            var.name.clone(),
            CompiledVar {
                id,
                dtype,
                dim_ids,
                full_path,
                fill_attr,
                no_fill,
                has_data: false,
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
        let val = compile_attr_value(attr, scopes, &scope.types)?;
        if matches!(
            val,
            NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. }
        ) {
            *requires_nc4 = true;
        }
        if group_path.is_empty() {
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
        compile_data_stmt(
            builder,
            cvar.id,
            &cvar.dtype,
            &dim_info,
            cvar.fill_attr.as_ref(),
            stmt,
        )?;
        cvar.has_data = true;
    }

    // Prefill fixed-size non-no_fill variables omitted from `data:` so writers stay valid.
    for cvar in scope.vars.values() {
        if cvar.has_data || cvar.no_fill {
            continue;
        }
        let dim_info: Vec<(Option<u64>, bool)> = cvar
            .dim_ids
            .iter()
            .map(|id| lookup_dim_by_id(*id, scopes, &scope.dims).unwrap_or((None, false)))
            .collect();
        if dim_info.iter().any(|(_, unlim)| *unlim) {
            continue;
        }
        let shape: Vec<u64> = dim_info.iter().map(|(s, _)| s.unwrap_or(0)).collect();
        let count = checked_shape_elements(&shape, "variable element count")?;
        if count == 0 {
            continue;
        }
        let n = usize::try_from(count).map_err(|_| {
            sem_err(
                group.span,
                format!("variable '{}' element count exceeds usize", cvar.full_path),
            )
        })?;
        write_default_fill(builder, cvar.id, &cvar.dtype, cvar.fill_attr.as_ref(), n)?;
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

fn apply_virtual_var_attr(
    builder: &mut NcFileBuilder,
    var_id: VariableId,
    attr: &CdlAttrDef,
    deflate_level: &mut Option<u8>,
    shuffle: &mut bool,
    no_fill: &mut bool,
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
            builder.set_variable_fletcher32(var_id, extract_bool_attr(attr)?)?;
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

fn compile_attr_value(
    attr: &CdlAttrDef,
    ancestors: &[GroupScope],
    current_types: &BTreeMap<String, NcType>,
) -> Result<NcAttrValue> {
    if let Some(explicit) = &attr.explicit_type {
        let dtype = resolve_type_ref(explicit, ancestors, current_types, attr.span)?;
        return compile_attr_value_for_type(attr, &dtype, ancestors, current_types);
    }
    if attr.values.is_empty() {
        return Ok(NcAttrValue::Chars(String::new()));
    }
    let Some(first) = attr.values.first() else {
        return Ok(NcAttrValue::Chars(String::new()));
    };
    match first {
        CdlAttrValue::Compound(_) => Err(sem_err(
            attr.span,
            format!(
                "compound attribute '{}' requires an explicit type prefix",
                attr.name
            ),
        )),
        CdlAttrValue::Scalar(CdlScalar::Str(_, _)) => {
            if attr.values.len() == 1 {
                if let CdlAttrValue::Scalar(CdlScalar::Str(s, _)) = first {
                    return Ok(NcAttrValue::Chars(s.clone()));
                }
            }
            let mut items = Vec::with_capacity(attr.values.len());
            for v in &attr.values {
                match v {
                    CdlAttrValue::Scalar(CdlScalar::Str(s, _)) => items.push(s.clone()),
                    _ => {
                        return Err(sem_err(
                            attr.span,
                            format!("mixed attribute value types in '{}'", attr.name),
                        ));
                    }
                }
            }
            Ok(NcAttrValue::Strings(items))
        }
        CdlAttrValue::Scalar(CdlScalar::Float { is_f32, .. }) => {
            let ty = if *is_f32 {
                NcType::Float
            } else {
                NcType::Double
            };
            compile_attr_value_for_type(attr, &ty, ancestors, current_types)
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
            compile_attr_value_for_type(attr, &ty, ancestors, current_types)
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
            Ok(NcAttrValue::Chars(
                String::from_utf8_lossy(&bytes).into_owned(),
            ))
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

fn compile_attr_value_for_type(
    attr: &CdlAttrDef,
    dtype: &NcType,
    _ancestors: &[GroupScope],
    _current_types: &BTreeMap<String, NcType>,
) -> Result<NcAttrValue> {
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
    match dtype {
        NcType::Byte => Ok(NcAttrValue::Bytes(
            scalars("byte")?
                .into_iter()
                .map(|s| scalar_to_i8(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::UByte => Ok(NcAttrValue::UBytes(
            scalars("ubyte")?
                .into_iter()
                .map(|s| scalar_to_u8(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::Short => Ok(NcAttrValue::Shorts(
            scalars("short")?
                .into_iter()
                .map(|s| scalar_to_i16(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::UShort => Ok(NcAttrValue::UShorts(
            scalars("ushort")?
                .into_iter()
                .map(|s| scalar_to_u16(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::Int => Ok(NcAttrValue::Ints(
            scalars("int")?
                .into_iter()
                .map(|s| scalar_to_i32(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::UInt => Ok(NcAttrValue::UInts(
            scalars("uint")?
                .into_iter()
                .map(|s| scalar_to_u32(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::Int64 => Ok(NcAttrValue::Int64s(
            scalars("int64")?
                .into_iter()
                .map(|s| scalar_to_i64(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::UInt64 => Ok(NcAttrValue::UInt64s(
            scalars("uint64")?
                .into_iter()
                .map(|s| scalar_to_u64_fill(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::Float => Ok(NcAttrValue::Floats(
            scalars("float")?
                .into_iter()
                .map(|s| scalar_to_f32(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::Double => Ok(NcAttrValue::Doubles(
            scalars("double")?
                .into_iter()
                .map(|s| scalar_to_f64(s, None))
                .collect::<Result<_>>()?,
        )),
        NcType::Char => {
            let mut out = String::new();
            for s in scalars("char")? {
                match s {
                    CdlScalar::Str(st, _) => out.push_str(st),
                    CdlScalar::Char(b, _) => out.push(*b as char),
                    other => {
                        return Err(sem_err(
                            other.span(),
                            format!("expected string or char in attribute '{}'", attr.name),
                        ));
                    }
                }
            }
            Ok(NcAttrValue::Chars(out))
        }
        NcType::String => {
            let mut out = Vec::new();
            for s in scalars("string")? {
                match s {
                    CdlScalar::Str(st, _) => out.push(st.clone()),
                    other => {
                        return Err(sem_err(
                            other.span(),
                            format!("expected string literal in attribute '{}'", attr.name),
                        ));
                    }
                }
            }
            Ok(NcAttrValue::Strings(out))
        }
        other => Err(sem_err(
            attr.span,
            format!("attribute type {other:?} is not yet supported by compiler"),
        )),
    }
}

fn compile_data_stmt(
    builder: &mut NcFileBuilder,
    var_id: VariableId,
    dtype: &NcType,
    dim_info: &[(Option<u64>, bool)],
    fill_attr: Option<&NcAttrValue>,
    stmt: &CdlDataStmt,
) -> Result<()> {
    if stmt.values.is_empty() {
        return Ok(());
    }
    macro_rules! expect_scalars {
        ($conv:expr) => {{
            let mut out = Vec::with_capacity(stmt.values.len());
            for item in &stmt.values {
                let CdlDataValue::Scalar(s) = item else {
                    return Err(sem_err(
                        stmt.span,
                        "unexpected braced literal for scalar variable",
                    ));
                };
                out.push($conv(s)?);
            }
            out
        }};
    }

    match dtype {
        NcType::Byte => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_BYTE));
            let vals: Vec<i8> = expect_scalars!(|s| scalar_to_i8(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::UByte => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_UBYTE));
            let vals: Vec<u8> = expect_scalars!(|s| scalar_to_u8(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::Short => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_SHORT));
            let vals: Vec<i16> = expect_scalars!(|s| scalar_to_i16(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::UShort => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_USHORT));
            let vals: Vec<u16> = expect_scalars!(|s| scalar_to_u16(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::Int => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_INT));
            let vals: Vec<i32> = expect_scalars!(|s| scalar_to_i32(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::UInt => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_UINT));
            let vals: Vec<u32> = expect_scalars!(|s| scalar_to_u32(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::Int64 => {
            let fill = fill_i128(fill_attr, i128::from(NC_FILL_INT64));
            let vals: Vec<i64> = expect_scalars!(|s| scalar_to_i64(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::UInt64 => {
            let fill = fill_u128(fill_attr, u128::from(NC_FILL_UINT64));
            let vals: Vec<u64> = expect_scalars!(|s| scalar_to_u64_fill(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::Float => {
            let fill = match fill_attr {
                Some(NcAttrValue::Floats(v)) => v.first().copied().unwrap_or(NC_FILL_FLOAT),
                _ => NC_FILL_FLOAT,
            };
            let vals: Vec<f32> = expect_scalars!(|s| scalar_to_f32(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::Double => {
            let fill = match fill_attr {
                Some(NcAttrValue::Doubles(v)) => v.first().copied().unwrap_or(NC_FILL_DOUBLE),
                _ => NC_FILL_DOUBLE,
            };
            let vals: Vec<f64> = expect_scalars!(|s| scalar_to_f64(s, Some(fill)));
            builder.write_variable(var_id, &vals)?;
        }
        NcType::Char => {
            let all_strings = stmt
                .values
                .iter()
                .all(|v| matches!(v, CdlDataValue::Scalar(CdlScalar::Str(_, _))));
            if all_strings && !dim_info.is_empty() {
                let mut strings = Vec::with_capacity(stmt.values.len());
                for v in &stmt.values {
                    if let CdlDataValue::Scalar(CdlScalar::Str(s, _)) = v {
                        strings.push(s.as_str());
                    }
                }
                builder.write_char_variable_strings(var_id, &strings)?;
            } else {
                let mut bytes = Vec::new();
                for v in &stmt.values {
                    match v {
                        CdlDataValue::Scalar(CdlScalar::Str(s, _)) => {
                            bytes.extend_from_slice(s.as_bytes());
                        }
                        CdlDataValue::Scalar(CdlScalar::Char(b, _)) => bytes.push(*b),
                        CdlDataValue::Scalar(CdlScalar::Fill(_)) => bytes.push(NC_FILL_CHAR),
                        CdlDataValue::Scalar(s) => bytes.push(scalar_to_i8(s, None)? as u8),
                        CdlDataValue::Braced(_, sp) => {
                            return Err(sem_err(
                                *sp,
                                "unexpected braced literal for char variable",
                            ));
                        }
                    }
                }
                builder.write_char_variable(var_id, &bytes)?;
            }
        }
        NcType::String => {
            let mut strings = Vec::with_capacity(stmt.values.len());
            for v in &stmt.values {
                match v {
                    CdlDataValue::Scalar(CdlScalar::Str(s, _)) => strings.push(s.clone()),
                    CdlDataValue::Scalar(CdlScalar::Fill(_)) => strings.push(String::new()),
                    _ => {
                        return Err(sem_err(
                            stmt.span,
                            "string variable expects string literals or '_'",
                        ));
                    }
                }
            }
            builder.write_string_variable(var_id, &strings)?;
        }
        NcType::Enum { base, members } => {
            let mut vals = Vec::with_capacity(stmt.values.len());
            for v in &stmt.values {
                let CdlDataValue::Scalar(s) = v else {
                    return Err(sem_err(stmt.span, "enum variable expects scalar values"));
                };
                vals.push(encode_enum_scalar(s, base, members)?);
            }
            builder.write_enum_variable(var_id, &vals)?;
        }
        NcType::Opaque { size, .. } => {
            let expected = usize::try_from(*size)
                .map_err(|_| sem_err(stmt.span, "opaque element size exceeds usize"))?;
            let mut blobs = Vec::with_capacity(stmt.values.len());
            for v in &stmt.values {
                match v {
                    CdlDataValue::Scalar(CdlScalar::OpaqueHex(bytes, sp)) => {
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
                    CdlDataValue::Scalar(CdlScalar::Fill(_)) => {
                        blobs.push(vec![0u8; expected]);
                    }
                    _ => {
                        return Err(sem_err(
                            stmt.span,
                            "opaque variable expects hex literals (0x...)",
                        ));
                    }
                }
            }
            builder.write_opaque_variable(var_id, &blobs)?;
        }
        NcType::Compound { .. } | NcType::Array { .. } => {
            let mut buf = Vec::new();
            for v in &stmt.values {
                encode_fixed_udt_le(v, dtype, &mut buf, stmt.span)?;
            }
            builder.write_user_defined_variable_bytes(var_id, &buf)?;
        }
        NcType::VLen { base } => {
            let mut seqs = Vec::with_capacity(stmt.values.len());
            for v in &stmt.values {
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
        }
    }
    Ok(())
}

fn encode_enum_scalar(
    scalar: &CdlScalar,
    base: &NcType,
    members: &[NcEnumMember],
) -> Result<NcIntegerValue> {
    match scalar {
        CdlScalar::Ident(name, sp) => members
            .iter()
            .find(|m| m.name == *name)
            .map(|m| m.value)
            .ok_or_else(|| sem_err(*sp, format!("unknown enum member '{name}'"))),
        CdlScalar::Int { value, span, .. } => narrow_i128_to_enum_value(base, *value, *span),
        CdlScalar::Fill(_) => members
            .first()
            .map(|m| m.value)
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
            let ev = encode_enum_scalar(s, base, members)?;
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

fn write_default_fill(
    builder: &mut NcFileBuilder,
    var_id: VariableId,
    dtype: &NcType,
    fill_attr: Option<&NcAttrValue>,
    count: usize,
) -> Result<()> {
    match dtype {
        NcType::Byte => {
            let v = match fill_attr {
                Some(NcAttrValue::Bytes(f)) => f.first().copied().unwrap_or(NC_FILL_BYTE),
                _ => NC_FILL_BYTE,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::UByte => {
            let v = match fill_attr {
                Some(NcAttrValue::UBytes(f)) => f.first().copied().unwrap_or(NC_FILL_UBYTE),
                _ => NC_FILL_UBYTE,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::Short => {
            let v = match fill_attr {
                Some(NcAttrValue::Shorts(f)) => f.first().copied().unwrap_or(NC_FILL_SHORT),
                _ => NC_FILL_SHORT,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::UShort => {
            let v = match fill_attr {
                Some(NcAttrValue::UShorts(f)) => f.first().copied().unwrap_or(NC_FILL_USHORT),
                _ => NC_FILL_USHORT,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::Int => {
            let v = match fill_attr {
                Some(NcAttrValue::Ints(f)) => f.first().copied().unwrap_or(NC_FILL_INT),
                _ => NC_FILL_INT,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::UInt => {
            let v = match fill_attr {
                Some(NcAttrValue::UInts(f)) => f.first().copied().unwrap_or(NC_FILL_UINT),
                _ => NC_FILL_UINT,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::Int64 => {
            let v = match fill_attr {
                Some(NcAttrValue::Int64s(f)) => f.first().copied().unwrap_or(NC_FILL_INT64),
                _ => NC_FILL_INT64,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::UInt64 => {
            let v = match fill_attr {
                Some(NcAttrValue::UInt64s(f)) => f.first().copied().unwrap_or(NC_FILL_UINT64),
                _ => NC_FILL_UINT64,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::Float => {
            let v = match fill_attr {
                Some(NcAttrValue::Floats(f)) => f.first().copied().unwrap_or(NC_FILL_FLOAT),
                _ => NC_FILL_FLOAT,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::Double => {
            let v = match fill_attr {
                Some(NcAttrValue::Doubles(f)) => f.first().copied().unwrap_or(NC_FILL_DOUBLE),
                _ => NC_FILL_DOUBLE,
            };
            builder.write_variable(var_id, &vec![v; count])?;
        }
        NcType::Char => {
            builder.write_char_variable(var_id, &vec![NC_FILL_CHAR; count])?;
        }
        NcType::String => {
            builder.write_string_variable(var_id, &vec![String::new(); count])?;
        }
        _ => {}
    }
    Ok(())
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

fn scalar_to_f32(s: &CdlScalar, fill: Option<f32>) -> Result<f32> {
    match s {
        CdlScalar::Fill(sp) => fill.ok_or_else(|| sem_err(*sp, "fill value '_' not allowed here")),
        CdlScalar::Float { value, .. } => Ok(*value as f32),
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
