//! Parser for DAP4 Dataset Metadata Response (`.dmr`) XML and `<Error>` documents.

use crate::dap4::xml::{parse_xml, XmlElement};
use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::model::{
    DapAttr, DapAttrValue, DapDatasetMeta, DapDim, DapEnumDef, DapEnumMember, DapGroup,
    DapPrimitive, DapVar, DapVarKind,
};
use crate::url::DapVersion;
use netcdf_core::NcIntegerValue;

/// Parse a DAP4 `.dmr` XML document into [`DapDatasetMeta`], resolving shared dimensions
/// and enumeration references across nested groups.
pub fn parse_dmr(xml: &str, limits: &DapLimits) -> Result<DapDatasetMeta> {
    let root_elem = parse_xml(xml, limits)?;
    if root_elem.local_name() != "Dataset" {
        return Err(Error::InvalidDmr(format!(
            "expected <Dataset> root element, got <{}>",
            root_elem.name
        )));
    }
    let name = root_elem.attr("name").unwrap_or("dataset").to_string();
    let dap_version = root_elem.attr("dapVersion").map(str::to_string);
    let dmr_version = root_elem.attr("dmrVersion").map(str::to_string);

    let mut root = parse_group(&root_elem, "/", limits, 0)?;
    let snapshot = root.clone();
    resolve_group_refs(&mut root, &snapshot, "")?;

    Ok(DapDatasetMeta {
        name,
        version: DapVersion::Dap4,
        dap_version,
        dmr_version,
        root,
        extra_containers: Vec::new(),
    })
}

fn parse_group(
    elem: &XmlElement,
    name: &str,
    limits: &DapLimits,
    depth: usize,
) -> Result<DapGroup> {
    limits.check_nesting_depth(depth)?;
    let mut group = DapGroup::empty(name);

    for child in &elem.children {
        match child.local_name() {
            "Dimension" => group.dimensions.push(parse_dim_def(child)?),
            "Enumeration" => group.enums.push(parse_enum_def(child)?),
            "Attribute" => group.attributes.push(parse_attr(child, limits, depth + 1)?),
            "Group" => {
                let gname = child.attr("name").ok_or_else(|| {
                    Error::InvalidDmr("<Group> missing name attribute".to_string())
                })?;
                group
                    .groups
                    .push(parse_group(child, gname, limits, depth + 1)?);
            }
            "Map" => {}
            tag => {
                if let Some(var) = try_parse_var(child, tag, limits, depth + 1)? {
                    group.variables.push(var);
                }
            }
        }
    }

    Ok(group)
}

fn parse_dim_def(elem: &XmlElement) -> Result<DapDim> {
    let name = elem
        .attr("name")
        .ok_or_else(|| Error::InvalidDmr("<Dimension> missing name attribute".to_string()))?;
    let size_str = elem
        .attr("size")
        .ok_or_else(|| Error::InvalidDmr(format!("<Dimension name='{name}'> missing size")))?;
    let size = size_str.trim().parse::<u64>().map_err(|_| {
        Error::InvalidDmr(format!(
            "invalid size '{size_str}' on <Dimension name='{name}'>"
        ))
    })?;
    Ok(DapDim {
        name: Some(name.to_string()),
        size,
    })
}

fn parse_enum_def(elem: &XmlElement) -> Result<DapEnumDef> {
    let name = elem
        .attr("name")
        .ok_or_else(|| Error::InvalidDmr("<Enumeration> missing name attribute".to_string()))?;
    let base_str = elem.attr("basetype").unwrap_or("Int32");
    let base_type = DapPrimitive::parse_dap4(base_str).ok_or_else(|| {
        Error::InvalidDmr(format!(
            "unsupported Enumeration basetype '{base_str}' on '{name}'"
        ))
    })?;
    let mut members = Vec::new();
    for child in elem.children_named("EnumConst") {
        let mname = child
            .attr("name")
            .ok_or_else(|| Error::InvalidDmr("<EnumConst> missing name attribute".to_string()))?;
        let val_str = child.attr("value").ok_or_else(|| {
            Error::InvalidDmr(format!("<EnumConst name='{mname}'> missing value"))
        })?;
        let value = parse_enum_value(base_type, val_str)?;
        members.push(DapEnumMember {
            name: mname.to_string(),
            value,
        });
    }
    Ok(DapEnumDef {
        name: name.to_string(),
        base_type,
        members,
    })
}

fn parse_enum_value(base: DapPrimitive, raw: &str) -> Result<NcIntegerValue> {
    let s = raw.trim();
    let bad = || Error::InvalidDmr(format!("invalid enum value '{s}' for {base:?}"));
    match base {
        DapPrimitive::Int8 => Ok(NcIntegerValue::I8(s.parse::<i8>().map_err(|_| bad())?)),
        DapPrimitive::UInt8 | DapPrimitive::Byte => {
            Ok(NcIntegerValue::U8(s.parse::<u8>().map_err(|_| bad())?))
        }
        DapPrimitive::Int16 => Ok(NcIntegerValue::I16(s.parse::<i16>().map_err(|_| bad())?)),
        DapPrimitive::UInt16 => Ok(NcIntegerValue::U16(s.parse::<u16>().map_err(|_| bad())?)),
        DapPrimitive::Int32 => Ok(NcIntegerValue::I32(s.parse::<i32>().map_err(|_| bad())?)),
        DapPrimitive::UInt32 => Ok(NcIntegerValue::U32(s.parse::<u32>().map_err(|_| bad())?)),
        DapPrimitive::Int64 => Ok(NcIntegerValue::I64(s.parse::<i64>().map_err(|_| bad())?)),
        DapPrimitive::UInt64 => Ok(NcIntegerValue::U64(s.parse::<u64>().map_err(|_| bad())?)),
        _ => Err(Error::InvalidDmr(format!(
            "enumeration base type {base:?} must be an integer"
        ))),
    }
}

fn try_parse_var(
    elem: &XmlElement,
    tag: &str,
    limits: &DapLimits,
    depth: usize,
) -> Result<Option<DapVar>> {
    limits.check_nesting_depth(depth)?;
    let kind = match tag {
        "Opaque" => DapVarKind::Opaque,
        "Enum" => {
            let enum_ref = elem.attr("enum").ok_or_else(|| {
                Error::InvalidDmr("<Enum> variable missing enum attribute".to_string())
            })?;
            DapVarKind::Enum {
                enum_ref: enum_ref.to_string(),
                base_type: DapPrimitive::Int32,
                members: Vec::new(),
            }
        }
        "Structure" | "Sequence" => {
            let mut fields = Vec::new();
            for child in &elem.children {
                if !matches!(child.local_name(), "Dim" | "Attribute" | "Map") {
                    if let Some(field) =
                        try_parse_var(child, child.local_name(), limits, depth + 1)?
                    {
                        fields.push(field);
                    }
                }
            }
            if tag == "Sequence" {
                DapVarKind::Sequence { fields }
            } else {
                DapVarKind::Structure { fields }
            }
        }
        _ => {
            let Some(prim) = DapPrimitive::parse_dap4(tag) else {
                return Ok(None);
            };
            DapVarKind::Primitive(prim)
        }
    };

    let name = elem
        .attr("name")
        .ok_or_else(|| Error::InvalidDmr(format!("<{tag}> variable missing name attribute")))?;
    let mut dims = Vec::new();
    let mut maps = Vec::new();
    let mut attributes = Vec::new();

    for child in &elem.children {
        match child.local_name() {
            "Dim" => {
                if let Some(dname) = child.attr("name") {
                    // Resolved against group scope in `resolve_group_refs`.
                    dims.push(DapDim {
                        name: Some(dname.to_string()),
                        size: u64::MAX,
                    });
                } else if let Some(size_str) = child.attr("size") {
                    let size = size_str.trim().parse::<u64>().map_err(|_| {
                        Error::InvalidDmr(format!(
                            "invalid anonymous <Dim size='{size_str}'> on '{name}'"
                        ))
                    })?;
                    dims.push(DapDim { name: None, size });
                } else {
                    return Err(Error::InvalidDmr(format!(
                        "<Dim> on variable '{name}' requires either name or size"
                    )));
                }
            }
            "Map" => {
                if let Some(mname) = child.attr("name") {
                    maps.push(mname.to_string());
                }
            }
            "Attribute" => attributes.push(parse_attr(child, limits, depth + 1)?),
            _ => {}
        }
    }

    Ok(Some(DapVar {
        name: name.to_string(),
        kind,
        dims,
        maps,
        attributes,
    }))
}

fn parse_attr(elem: &XmlElement, limits: &DapLimits, depth: usize) -> Result<DapAttr> {
    limits.check_nesting_depth(depth)?;
    let name = elem
        .attr("name")
        .ok_or_else(|| Error::InvalidDmr("<Attribute> missing name attribute".to_string()))?;
    let attr_type = elem.attr("type").unwrap_or("String");

    if attr_type.eq_ignore_ascii_case("Container") {
        let mut children = Vec::new();
        for child in elem.children_named("Attribute") {
            children.push(parse_attr(child, limits, depth + 1)?);
        }
        return Ok(DapAttr {
            name: name.to_string(),
            value: DapAttrValue::Container(children),
        });
    }

    if attr_type.eq_ignore_ascii_case("OtherXML") {
        let content = if elem.children.is_empty() {
            elem.text.trim().to_string()
        } else {
            elem.raw_inner.trim().to_string()
        };
        return Ok(DapAttr {
            name: name.to_string(),
            value: DapAttrValue::OtherXml(content),
        });
    }

    let mut raw_values = Vec::new();
    for val_elem in elem.children_named("Value") {
        if let Some(v) = val_elem.attr("value") {
            raw_values.push(v.to_string());
        } else {
            raw_values.push(val_elem.text.clone());
        }
    }
    if raw_values.is_empty() {
        if let Some(v) = elem.attr("value") {
            raw_values.push(v.to_string());
        }
    }

    let value = match attr_type {
        "Enum" => DapAttrValue::Strings(raw_values),
        other => {
            let prim = DapPrimitive::parse_dap4(other).unwrap_or(DapPrimitive::String);
            coerce_dmr_attr(prim, &raw_values)?
        }
    };

    Ok(DapAttr {
        name: name.to_string(),
        value,
    })
}

fn parse_signed_list<T: std::str::FromStr>(raw: &[String], type_name: &str) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(raw.len());
    for s in raw {
        let val = s
            .trim()
            .parse::<T>()
            .map_err(|_| Error::InvalidDmr(format!("invalid {type_name} attribute value '{s}'")))?;
        out.push(val);
    }
    Ok(out)
}

fn parse_float_attr(s: &str, type_name: &str) -> Result<f64> {
    crate::dap_common::parse_dap_float(s)
        .ok_or_else(|| Error::InvalidDmr(format!("invalid {type_name} attribute value '{s}'")))
}

fn coerce_dmr_attr(prim: DapPrimitive, raw: &[String]) -> Result<DapAttrValue> {
    match prim {
        DapPrimitive::Int8 => Ok(DapAttrValue::Int8(parse_signed_list(raw, "Int8")?)),
        DapPrimitive::UInt8 | DapPrimitive::Byte => {
            Ok(DapAttrValue::UInt8(parse_signed_list(raw, "UInt8")?))
        }
        DapPrimitive::Char => {
            let mut out = Vec::new();
            for s in raw {
                out.extend_from_slice(s.as_bytes());
            }
            Ok(DapAttrValue::Char(out))
        }
        DapPrimitive::Int16 => Ok(DapAttrValue::Int16(parse_signed_list(raw, "Int16")?)),
        DapPrimitive::UInt16 => Ok(DapAttrValue::UInt16(parse_signed_list(raw, "UInt16")?)),
        DapPrimitive::Int32 => Ok(DapAttrValue::Int32(parse_signed_list(raw, "Int32")?)),
        DapPrimitive::UInt32 => Ok(DapAttrValue::UInt32(parse_signed_list(raw, "UInt32")?)),
        DapPrimitive::Int64 => Ok(DapAttrValue::Int64(parse_signed_list(raw, "Int64")?)),
        DapPrimitive::UInt64 => Ok(DapAttrValue::UInt64(parse_signed_list(raw, "UInt64")?)),
        DapPrimitive::Float32 => {
            let mut out = Vec::with_capacity(raw.len());
            for s in raw {
                let val = crate::dap_common::parse_dap_f32(s).ok_or_else(|| {
                    Error::InvalidDmr(format!("invalid Float32 attribute value '{s}'"))
                })?;
                out.push(val);
            }
            Ok(DapAttrValue::Float32(out))
        }
        DapPrimitive::Float64 => {
            let mut out = Vec::with_capacity(raw.len());
            for s in raw {
                out.push(parse_float_attr(s, "Float64")?);
            }
            Ok(DapAttrValue::Float64(out))
        }
        DapPrimitive::String | DapPrimitive::Url => Ok(DapAttrValue::Strings(raw.to_vec())),
    }
}

fn resolve_group_refs(group: &mut DapGroup, root: &DapGroup, scope: &str) -> Result<()> {
    for var in &mut group.variables {
        resolve_var_refs(var, root, scope)?;
    }
    for child in &mut group.groups {
        let child_scope = if scope.is_empty() {
            child.name.clone()
        } else {
            format!("{scope}/{}", child.name)
        };
        resolve_group_refs(child, root, &child_scope)?;
    }
    Ok(())
}

fn resolve_var_refs(var: &mut DapVar, root: &DapGroup, scope: &str) -> Result<()> {
    for dim in &mut var.dims {
        if dim.size == u64::MAX {
            if let Some(dim_name) = &dim.name {
                dim.size = root.resolve_dimension(scope, dim_name).ok_or_else(|| {
                    Error::InvalidDmr(format!(
                        "unresolved shared dimension '{dim_name}' referenced by variable '{}'",
                        var.name
                    ))
                })?;
            }
        }
    }
    match &mut var.kind {
        DapVarKind::Enum {
            enum_ref,
            base_type,
            members,
        } => {
            let def = root.resolve_enum(scope, enum_ref).ok_or_else(|| {
                Error::InvalidDmr(format!(
                    "unresolved Enumeration '{enum_ref}' referenced by variable '{}'",
                    var.name
                ))
            })?;
            *base_type = def.base_type;
            *members = def.members.clone();
        }
        DapVarKind::Structure { fields } | DapVarKind::Sequence { fields } => {
            for field in fields {
                resolve_var_refs(field, root, scope)?;
            }
        }
        DapVarKind::Grid { array, maps } => {
            resolve_var_refs(array, root, scope)?;
            for m in maps {
                resolve_var_refs(m, root, scope)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Extract a typed [`Error::RemoteError`] from a DAP4 XML `<Error>` response body or plain message.
pub fn parse_dap4_error(body: &str, limits: &DapLimits) -> Error {
    let trimmed = body.trim();
    if trimmed.starts_with('<') {
        if let Ok(elem) = parse_xml(trimmed, limits) {
            if elem.local_name() == "Error" {
                let code = elem
                    .attr("httpcode")
                    .and_then(|s| s.trim().parse::<u32>().ok());
                let msg = elem
                    .children_named("Message")
                    .next()
                    .map(|m| m.text.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| elem.text.trim().to_string());
                return Error::RemoteError { code, message: msg };
            }
        }
    }
    Error::RemoteError {
        code: None,
        message: trimmed.to_string(),
    }
}
