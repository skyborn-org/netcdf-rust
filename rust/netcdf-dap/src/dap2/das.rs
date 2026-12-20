//! Parser and attribute attachment logic for DAP2 Dataset Attribute Structure (`.das`) documents.

use crate::dap2::lexer::{tokenize, Token, TokenCursor};
use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::model::{DapAttr, DapAttrValue, DapDatasetMeta, DapPrimitive, DapVar, DapVarKind};

/// Parse a DAP2 `.das` document into top-level attribute containers with `Alias` entries resolved.
pub fn parse_das(input: &str, limits: &DapLimits) -> Result<Vec<DapAttr>> {
    limits.check_response_bytes(u64::try_from(input.len()).unwrap_or(u64::MAX))?;
    let tokens = tokenize(input, true)?;
    let mut cursor = TokenCursor::new(tokens, true);

    let keyword = cursor.expect_ident("Attributes")?;
    if !keyword.eq_ignore_ascii_case("attributes") {
        return Err(Error::InvalidDas(format!(
            "expected 'Attributes' root keyword, got '{keyword}'"
        )));
    }
    cursor.expect_token(&Token::LBrace, "'{'")?;

    let mut aliases = Vec::new();
    let mut path_stack = Vec::new();
    let mut root_attrs = parse_attr_block(&mut cursor, limits, 0, &mut path_stack, &mut aliases)?;
    cursor.expect_token(&Token::RBrace, "'}'")?;
    if let Some(extra) = cursor.peek() {
        return Err(Error::InvalidDas(format!(
            "unexpected trailing token after DAS root block: {extra:?}"
        )));
    }

    resolve_aliases(&mut root_attrs, aliases, limits)?;
    Ok(root_attrs)
}

fn parse_attr_block(
    cursor: &mut TokenCursor,
    limits: &DapLimits,
    depth: usize,
    path_stack: &mut Vec<String>,
    aliases: &mut Vec<(Vec<String>, String, String)>,
) -> Result<Vec<DapAttr>> {
    limits.check_nesting_depth(depth)?;
    let mut attrs = Vec::new();

    while let Some(tok) = cursor.peek() {
        if *tok == Token::RBrace {
            break;
        }
        let first = cursor.expect_name("attribute or container name")?;
        if matches!(cursor.peek(), Some(Token::LBrace)) {
            cursor.next();
            path_stack.push(first.clone());
            let children = parse_attr_block(cursor, limits, depth + 1, path_stack, aliases)?;
            path_stack.pop();
            cursor.expect_token(&Token::RBrace, "'}'")?;
            attrs.push(DapAttr {
                name: first,
                value: DapAttrValue::Container(children),
            });
            continue;
        }

        if first.eq_ignore_ascii_case("alias") {
            let alias_name = cursor.expect_name("alias name")?;
            let target = cursor.expect_name("alias target")?;
            cursor.expect_token(&Token::Semi, "';'")?;
            aliases.push((path_stack.clone(), alias_name, target));
            continue;
        }

        let primitive = DapPrimitive::parse_dap2(&first).ok_or_else(|| {
            Error::InvalidDas(format!("unsupported DAP2 attribute type '{first}'"))
        })?;
        let attr_name = cursor.expect_name("attribute name")?;
        let raw_values = parse_value_list(cursor)?;
        let value = coerce_attr_values(primitive, &raw_values)?;
        attrs.push(DapAttr {
            name: attr_name,
            value,
        });
    }

    Ok(attrs)
}

fn parse_value_list(cursor: &mut TokenCursor) -> Result<Vec<String>> {
    let mut values = Vec::new();
    loop {
        match cursor.next() {
            Some(Token::Str(s)) | Some(Token::Ident(s)) => values.push(s),
            Some(Token::Semi) => break,
            Some(other) => {
                return Err(Error::InvalidDas(format!(
                    "expected attribute value, got {other:?}"
                )));
            }
            None => {
                return Err(Error::InvalidDas(
                    "unexpected EOF in attribute value list".to_string(),
                ));
            }
        }
        match cursor.peek() {
            Some(Token::Comma) => {
                cursor.next();
            }
            Some(Token::Semi) => {
                cursor.next();
                break;
            }
            Some(other) => {
                return Err(Error::InvalidDas(format!(
                    "expected ',' or ';' in attribute list, got {other:?}"
                )));
            }
            None => {
                return Err(Error::InvalidDas(
                    "unexpected EOF expecting ';' after attribute values".to_string(),
                ));
            }
        }
    }
    Ok(values)
}

fn strip_hex_prefix(s: &str) -> Option<&str> {
    s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))
}

fn parse_i64_flexible(s: &str) -> Result<i64> {
    let trimmed = s.trim();
    match strip_hex_prefix(trimmed) {
        Some(hex) => i64::from_str_radix(hex, 16)
            .map_err(|_| Error::InvalidDas(format!("invalid hex integer '{s}'"))),
        None => trimmed
            .parse::<i64>()
            .map_err(|_| Error::InvalidDas(format!("invalid integer '{s}'"))),
    }
}

fn parse_u64_flexible(s: &str) -> Result<u64> {
    let trimmed = s.trim();
    match strip_hex_prefix(trimmed) {
        Some(hex) => u64::from_str_radix(hex, 16)
            .map_err(|_| Error::InvalidDas(format!("invalid hex unsigned integer '{s}'"))),
        None => trimmed
            .parse::<u64>()
            .map_err(|_| Error::InvalidDas(format!("invalid unsigned integer '{s}'"))),
    }
}

fn parse_int_list<W, T: TryFrom<W>>(
    raw: &[String],
    type_name: &str,
    parse_wide: fn(&str) -> Result<W>,
) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        let wide = parse_wide(item)?;
        out.push(
            T::try_from(wide).map_err(|_| {
                Error::InvalidDas(format!("{type_name} value out of range: '{item}'"))
            })?,
        );
    }
    Ok(out)
}

fn parse_f64_flexible(s: &str) -> Result<f64> {
    crate::dap_common::parse_dap_float(s)
        .ok_or_else(|| Error::InvalidDas(format!("invalid floating-point value '{s}'")))
}

fn coerce_attr_values(primitive: DapPrimitive, raw: &[String]) -> Result<DapAttrValue> {
    match primitive {
        DapPrimitive::Byte => {
            if raw.iter().any(|s| s.trim_start().starts_with('-')) {
                Ok(DapAttrValue::Int8(parse_int_list::<i64, i8>(
                    raw,
                    "Byte",
                    parse_i64_flexible,
                )?))
            } else {
                Ok(DapAttrValue::UInt8(parse_int_list::<u64, u8>(
                    raw,
                    "Byte",
                    parse_u64_flexible,
                )?))
            }
        }
        DapPrimitive::Int16 => Ok(DapAttrValue::Int16(parse_int_list::<i64, i16>(
            raw,
            "Int16",
            parse_i64_flexible,
        )?)),
        DapPrimitive::UInt16 => Ok(DapAttrValue::UInt16(parse_int_list::<u64, u16>(
            raw,
            "UInt16",
            parse_u64_flexible,
        )?)),
        DapPrimitive::Int32 => Ok(DapAttrValue::Int32(parse_int_list::<i64, i32>(
            raw,
            "Int32",
            parse_i64_flexible,
        )?)),
        DapPrimitive::UInt32 => Ok(DapAttrValue::UInt32(parse_int_list::<u64, u32>(
            raw,
            "UInt32",
            parse_u64_flexible,
        )?)),
        DapPrimitive::Float32 => {
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                let val = crate::dap_common::parse_dap_f32(item)
                    .ok_or_else(|| Error::InvalidDas(format!("invalid Float32 value '{item}'")))?;
                out.push(val);
            }
            Ok(DapAttrValue::Float32(out))
        }
        DapPrimitive::Float64 => {
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                out.push(parse_f64_flexible(item)?);
            }
            Ok(DapAttrValue::Float64(out))
        }
        DapPrimitive::String | DapPrimitive::Url => Ok(DapAttrValue::Strings(raw.to_vec())),
        other => Err(Error::InvalidDas(format!(
            "type {other:?} is not valid in DAP2 DAS"
        ))),
    }
}

fn attr_value_bytes(val: &DapAttrValue) -> u64 {
    match val {
        DapAttrValue::Int8(v) => v.len() as u64,
        DapAttrValue::UInt8(v) | DapAttrValue::Char(v) => v.len() as u64,
        DapAttrValue::Int16(v) => (v.len() as u64).saturating_mul(2),
        DapAttrValue::UInt16(v) => (v.len() as u64).saturating_mul(2),
        DapAttrValue::Int32(v) => (v.len() as u64).saturating_mul(4),
        DapAttrValue::UInt32(v) => (v.len() as u64).saturating_mul(4),
        DapAttrValue::Int64(v) => (v.len() as u64).saturating_mul(8),
        DapAttrValue::UInt64(v) => (v.len() as u64).saturating_mul(8),
        DapAttrValue::Float32(v) => (v.len() as u64).saturating_mul(4),
        DapAttrValue::Float64(v) => (v.len() as u64).saturating_mul(8),
        DapAttrValue::Strings(v) => v
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.len() as u64)),
        DapAttrValue::OtherXml(s) => s.len() as u64,
        DapAttrValue::Container(children) => attrs_bytes(children),
    }
}

fn attrs_bytes(attrs: &[DapAttr]) -> u64 {
    attrs.iter().fold(0u64, |acc, a| {
        acc.saturating_add(a.name.len() as u64)
            .saturating_add(attr_value_bytes(&a.value))
    })
}

fn attr_value_nesting_depth(val: &DapAttrValue) -> usize {
    match val {
        DapAttrValue::Container(children) => children
            .iter()
            .map(|c| 1usize.saturating_add(attr_value_nesting_depth(&c.value)))
            .max()
            .unwrap_or(1),
        _ => 0,
    }
}

fn resolve_aliases(
    root_attrs: &mut Vec<DapAttr>,
    mut pending: Vec<(Vec<String>, String, String)>,
    limits: &DapLimits,
) -> Result<()> {
    let mut total_bytes = attrs_bytes(root_attrs);
    limits.check_response_bytes(total_bytes)?;
    while !pending.is_empty() {
        let mut next = Vec::new();
        let mut resolved_batch: Vec<(Vec<String>, DapAttr)> = Vec::new();
        for (path, alias_name, target) in pending {
            let target_val = lookup_attr_path_segments(root_attrs, target.trim_start_matches('.'))
                .or_else(|| {
                    let mut scoped = path.clone();
                    scoped.push(target.clone());
                    lookup_attr_slice(root_attrs, &scoped)
                });
            if let Some(val) = target_val {
                let added = (alias_name.len() as u64).saturating_add(attr_value_bytes(val));
                total_bytes = total_bytes.saturating_add(added);
                limits.check_response_bytes(total_bytes)?;
                let depth = path.len().saturating_add(attr_value_nesting_depth(val));
                limits.check_nesting_depth(depth)?;
                resolved_batch.push((
                    path,
                    DapAttr {
                        name: alias_name,
                        value: val.clone(),
                    },
                ));
            } else {
                next.push((path, alias_name, target));
            }
        }
        if resolved_batch.is_empty() {
            let unresolved = next
                .first()
                .map(|(_, name, target)| format!("{name} -> {target}"))
                .unwrap_or_default();
            return Err(Error::InvalidDas(format!(
                "unresolved or cyclic DAS Alias: {unresolved}"
            )));
        }
        for (path, attr) in resolved_batch {
            if path.is_empty() {
                root_attrs.push(attr);
            } else {
                let container = lookup_container_mut_slice(root_attrs, &path).ok_or_else(|| {
                    Error::InvalidDas(format!("missing container for alias '{}'", attr.name))
                })?;
                container.push(attr);
            }
        }
        pending = next;
    }
    Ok(())
}

/// Match dotted alias target against container trees whose own names may contain `.`.
fn lookup_attr_path_segments<'a>(attrs: &'a [DapAttr], target: &str) -> Option<&'a DapAttrValue> {
    for attr in attrs {
        if attr.name == target {
            return Some(&attr.value);
        }
        if let Some(rest) = target
            .strip_prefix(&attr.name)
            .and_then(|s| s.strip_prefix('.'))
        {
            if let DapAttrValue::Container(children) = &attr.value {
                if let Some(hit) = lookup_attr_path_segments(children, rest) {
                    return Some(hit);
                }
            }
        }
    }
    None
}

fn lookup_attr_slice<'a>(attrs: &'a [DapAttr], path: &[String]) -> Option<&'a DapAttrValue> {
    let (first, rest) = path.split_first()?;
    let current = attrs.iter().find(|a| a.name == *first)?;
    if rest.is_empty() {
        return Some(&current.value);
    }
    match &current.value {
        DapAttrValue::Container(children) => lookup_attr_slice(children, rest),
        _ => None,
    }
}

fn lookup_container_mut_slice<'a>(
    attrs: &'a mut [DapAttr],
    path: &[String],
) -> Option<&'a mut Vec<DapAttr>> {
    let (first, rest) = path.split_first()?;
    let current = attrs.iter_mut().find(|a| a.name == *first)?;
    match &mut current.value {
        DapAttrValue::Container(children) => {
            if rest.is_empty() {
                Some(children)
            } else {
                lookup_container_mut_slice(children, rest)
            }
        }
        _ => None,
    }
}

/// Merge parsed DAP2 DAS attribute containers onto a parsed DDS [`DapDatasetMeta`].
pub fn attach_das(meta: &mut DapDatasetMeta, das_containers: Vec<DapAttr>) {
    for entry in das_containers {
        match entry.value {
            DapAttrValue::Container(children) => {
                let is_global = matches!(
                    entry.name.as_str(),
                    "NC_GLOBAL" | "GLOBAL" | "HDF_GLOBAL" | "DODS_GLOBAL"
                );
                if is_global {
                    meta.root.attributes.extend(children);
                } else if let Some(var) = meta
                    .root
                    .variables
                    .iter_mut()
                    .find(|v| v.name == entry.name)
                {
                    attach_var_attrs(var, children);
                } else if let Some(var) = find_grid_map_mut(&mut meta.root.variables, &entry.name) {
                    attach_var_attrs(var, children);
                } else {
                    meta.extra_containers.push(DapAttr {
                        name: entry.name,
                        value: DapAttrValue::Container(children),
                    });
                }
            }
            other => {
                meta.root.attributes.push(DapAttr {
                    name: entry.name,
                    value: other,
                });
            }
        }
    }
}

fn find_grid_map_mut<'a>(vars: &'a mut [DapVar], name: &str) -> Option<&'a mut DapVar> {
    for var in vars {
        if let DapVarKind::Grid { array, maps } = &mut var.kind {
            if array.name == name {
                return Some(array);
            }
            if let Some(m) = maps.iter_mut().find(|m| m.name == name) {
                return Some(m);
            }
        }
    }
    None
}

fn attach_var_attrs(var: &mut DapVar, attrs: Vec<DapAttr>) {
    for attr in attrs {
        match attr.value {
            DapAttrValue::Container(children) => match &mut var.kind {
                DapVarKind::Structure { fields } | DapVarKind::Sequence { fields } => {
                    if let Some(field) = fields.iter_mut().find(|f| f.name == attr.name) {
                        attach_var_attrs(field, children);
                    } else {
                        var.attributes.push(DapAttr {
                            name: attr.name,
                            value: DapAttrValue::Container(children),
                        });
                    }
                }
                DapVarKind::Grid { array, maps } => {
                    if array.name == attr.name {
                        attach_var_attrs(array, children);
                    } else if let Some(m) = maps.iter_mut().find(|m| m.name == attr.name) {
                        attach_var_attrs(m, children);
                    } else {
                        var.attributes.push(DapAttr {
                            name: attr.name,
                            value: DapAttrValue::Container(children),
                        });
                    }
                }
                _ => {
                    var.attributes.push(DapAttr {
                        name: attr.name,
                        value: DapAttrValue::Container(children),
                    });
                }
            },
            other => var.attributes.push(DapAttr {
                name: attr.name,
                value: other,
            }),
        }
    }
}

/// Extract a typed [`Error::RemoteError`] from a DAP2 ASCII error response body, if recognized.
pub fn parse_dap2_error(body: &str) -> Option<Error> {
    let tokens = tokenize(body, true).ok()?;
    let mut cursor = TokenCursor::new(tokens, true);
    let root = cursor.expect_ident("Error").ok()?;
    if !root.eq_ignore_ascii_case("error") {
        return None;
    }
    cursor.expect_token(&Token::LBrace, "'{'").ok()?;
    let mut code = None;
    let mut message = None;
    while let Some(tok) = cursor.peek() {
        if *tok == Token::RBrace {
            break;
        }
        let field = cursor.expect_ident("error field").ok()?;
        cursor.expect_token(&Token::Equal, "'='").ok()?;
        let val = cursor.expect_name("error value").ok()?;
        let _ = cursor.expect_token(&Token::Semi, "';'");
        if field.eq_ignore_ascii_case("code") {
            code = val.parse::<u32>().ok();
        } else if field.eq_ignore_ascii_case("message") {
            message = Some(val);
        }
    }
    message.map(|msg| Error::RemoteError { code, message: msg })
}
