//! Parser and attribute attachment logic for DAP2 Dataset Attribute Structure (`.das`) documents.

use crate::dap2::lexer::{tokenize, Token, TokenCursor};
use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::model::{DapAttr, DapAttrValue, DapDatasetMeta, DapPrimitive, DapVar, DapVarKind};

/// Parse a DAP2 `.das` document into top-level attribute containers with `Alias` entries resolved.
pub fn parse_das(input: &str, limits: &DapLimits) -> Result<Vec<DapAttr>> {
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
    let mut root_attrs = parse_attr_block(&mut cursor, limits, 0, "", &mut aliases)?;
    cursor.expect_token(&Token::RBrace, "'}'")?;

    resolve_aliases(&mut root_attrs, &aliases);
    Ok(root_attrs)
}

fn parse_attr_block(
    cursor: &mut TokenCursor,
    limits: &DapLimits,
    depth: usize,
    prefix: &str,
    aliases: &mut Vec<(String, String, String)>,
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
            let child_prefix = if prefix.is_empty() {
                first.clone()
            } else {
                format!("{prefix}.{first}")
            };
            let children = parse_attr_block(cursor, limits, depth + 1, &child_prefix, aliases)?;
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
            aliases.push((prefix.to_string(), alias_name, target));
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

fn parse_i64_flexible(s: &str) -> Result<i64> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        i64::from_str_radix(hex, 16)
            .map_err(|_| Error::InvalidDas(format!("invalid hex integer '{s}'")))
    } else {
        trimmed
            .parse::<i64>()
            .map_err(|_| Error::InvalidDas(format!("invalid integer '{s}'")))
    }
}

fn parse_u64_flexible(s: &str) -> Result<u64> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16)
            .map_err(|_| Error::InvalidDas(format!("invalid hex unsigned integer '{s}'")))
    } else {
        trimmed
            .parse::<u64>()
            .map_err(|_| Error::InvalidDas(format!("invalid unsigned integer '{s}'")))
    }
}

fn parse_f64_flexible(s: &str) -> Result<f64> {
    crate::dap_common::parse_dap_float(s)
        .ok_or_else(|| Error::InvalidDas(format!("invalid floating-point value '{s}'")))
}

fn coerce_attr_values(primitive: DapPrimitive, raw: &[String]) -> Result<DapAttrValue> {
    match primitive {
        DapPrimitive::Byte => {
            if raw.iter().any(|s| s.trim_start().starts_with('-')) {
                let mut out = Vec::with_capacity(raw.len());
                for item in raw {
                    let v = parse_i64_flexible(item)?;
                    out.push(i8::try_from(v).map_err(|_| {
                        Error::InvalidDas(format!("Byte value out of i8 range: '{item}'"))
                    })?);
                }
                Ok(DapAttrValue::Int8(out))
            } else {
                let mut out = Vec::with_capacity(raw.len());
                for item in raw {
                    let v = parse_u64_flexible(item)?;
                    out.push(u8::try_from(v).map_err(|_| {
                        Error::InvalidDas(format!("Byte value out of u8 range: '{item}'"))
                    })?);
                }
                Ok(DapAttrValue::UInt8(out))
            }
        }
        DapPrimitive::Int16 => {
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                let v = parse_i64_flexible(item)?;
                out.push(i16::try_from(v).map_err(|_| {
                    Error::InvalidDas(format!("Int16 value out of range: '{item}'"))
                })?);
            }
            Ok(DapAttrValue::Int16(out))
        }
        DapPrimitive::UInt16 => {
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                let v = parse_u64_flexible(item)?;
                out.push(u16::try_from(v).map_err(|_| {
                    Error::InvalidDas(format!("UInt16 value out of range: '{item}'"))
                })?);
            }
            Ok(DapAttrValue::UInt16(out))
        }
        DapPrimitive::Int32 => {
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                let v = parse_i64_flexible(item)?;
                out.push(i32::try_from(v).map_err(|_| {
                    Error::InvalidDas(format!("Int32 value out of range: '{item}'"))
                })?);
            }
            Ok(DapAttrValue::Int32(out))
        }
        DapPrimitive::UInt32 => {
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                let v = parse_u64_flexible(item)?;
                out.push(u32::try_from(v).map_err(|_| {
                    Error::InvalidDas(format!("UInt32 value out of range: '{item}'"))
                })?);
            }
            Ok(DapAttrValue::UInt32(out))
        }
        DapPrimitive::Float32 => {
            let mut out = Vec::with_capacity(raw.len());
            for item in raw {
                out.push(parse_f64_flexible(item)? as f32);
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

fn resolve_aliases(root_attrs: &mut [DapAttr], aliases: &[(String, String, String)]) {
    let snapshot = root_attrs.to_vec();
    for (prefix, alias_name, target) in aliases {
        let Some(target_val) = lookup_attr_path(&snapshot, target) else {
            continue;
        };
        let target_attr = DapAttr {
            name: alias_name.clone(),
            value: target_val.clone(),
        };
        if prefix.is_empty() {
            // Root-level alias (rare); skip modifying slice length if container absent.
            continue;
        }
        if let Some(container) = lookup_container_mut(root_attrs, prefix) {
            container.push(target_attr);
        }
    }
}

fn lookup_attr_path<'a>(attrs: &'a [DapAttr], path: &str) -> Option<&'a DapAttrValue> {
    let trimmed = path.trim_start_matches('.');
    let mut parts = trimmed.split('.');
    let first = parts.next()?;
    let mut current = attrs.iter().find(|a| a.name == first)?;
    for part in parts {
        match &current.value {
            DapAttrValue::Container(children) => {
                current = children.iter().find(|a| a.name == part)?;
            }
            _ => return None,
        }
    }
    Some(&current.value)
}

fn lookup_container_mut<'a>(attrs: &'a mut [DapAttr], path: &str) -> Option<&'a mut Vec<DapAttr>> {
    let mut parts = path.split('.');
    let first = parts.next()?;
    let mut current = attrs.iter_mut().find(|a| a.name == first)?;
    for part in parts {
        match &mut current.value {
            DapAttrValue::Container(children) => {
                current = children.iter_mut().find(|a| a.name == part)?;
            }
            _ => return None,
        }
    }
    match &mut current.value {
        DapAttrValue::Container(children) => Some(children),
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
    if !body.contains("Error") || !body.contains("message") {
        return None;
    }
    let mut code = None;
    let mut message = None;
    for line in body.lines() {
        let trimmed = line.trim().trim_end_matches(';');
        if let Some(rest) = trimmed.strip_prefix("code") {
            if let Some(val) = rest.trim().strip_prefix('=') {
                code = val.trim().parse::<u32>().ok();
            }
        } else if let Some(rest) = trimmed.strip_prefix("message") {
            if let Some(val) = rest.trim().strip_prefix('=') {
                message = Some(val.trim().trim_matches('"').to_string());
            }
        }
    }
    message.map(|msg| Error::RemoteError { code, message: msg })
}
