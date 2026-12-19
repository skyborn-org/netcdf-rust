//! CF bounds variables.
//!
//! Many coordinate variables have associated bounds variables that define
//! the extent of each cell. The `bounds` attribute on a coordinate variable
//! names the bounds variable, which has an extra trailing dimension of size 2
//! (or `nv` for climatological bounds).

use crate::error::{Error, Result};
use crate::types::{NcGroup, NcVariable};

/// A pair of lower and upper cell bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellBounds {
    pub lower: f64,
    pub upper: f64,
}

/// A parsed CF `cell_methods` entry (CF Conventions §7.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfCellMethod {
    /// Coordinate/dimension names or `area` targeted by this entry.
    pub names: Vec<String>,
    /// Statistical method name (e.g., `"mean"`, `"sum"`, `"maximum"`, `"point"`).
    pub method: String,
    /// Optional `where <type>` qualifier.
    pub where_type: Option<String>,
    /// Optional `over <type>` qualifier.
    pub over_type: Option<String>,
    /// Optional parenthesized comment (interval, spacing, free text).
    pub comment: Option<String>,
}

fn find_named_attr_var<'a>(
    var: &NcVariable,
    group: &'a NcGroup,
    attr_name: &str,
) -> Option<&'a NcVariable> {
    let target = var.attribute(attr_name)?.value.as_string()?;
    let target = target.trim();
    group.variables.iter().find(|v| v.name == target)
}

/// Find the bounds variable for a coordinate variable.
///
/// Looks for a `bounds` attribute on the variable and resolves it
/// within the given group.
pub fn find_bounds_variable<'a>(var: &NcVariable, group: &'a NcGroup) -> Option<&'a NcVariable> {
    find_named_attr_var(var, group, "bounds")
}

/// Find the bounds variable for a coordinate variable addressed by `var_path`,
/// searching its own group first and then each ancestor group up to `root`.
pub fn find_bounds_variable_in_tree<'a>(
    root: &'a NcGroup,
    var: &NcVariable,
    var_path: &str,
) -> Option<&'a NcVariable> {
    super::ancestor_groups(root, var_path)
        .into_iter()
        .find_map(|group| find_bounds_variable(var, group))
}

/// Find the climatology bounds variable referenced by the CF `climatology` attribute.
pub fn find_climatology_variable<'a>(
    var: &NcVariable,
    group: &'a NcGroup,
) -> Option<&'a NcVariable> {
    find_named_attr_var(var, group, "climatology")
}

/// Find the climatology variable for `var_path`, searching ancestor groups up to `root`.
pub fn find_climatology_variable_in_tree<'a>(
    root: &'a NcGroup,
    var: &NcVariable,
    var_path: &str,
) -> Option<&'a NcVariable> {
    super::ancestor_groups(root, var_path)
        .into_iter()
        .find_map(|group| find_climatology_variable(var, group))
}

/// Parse CF `cell_methods` attribute syntax:
/// `name: [name: ...] method [where type [over type]] [(comment)]`.
pub fn parse_cell_methods(raw: &str) -> Result<Vec<CfCellMethod>> {
    let tokens = tokenize_cell_methods(raw)?;
    let mut entries = Vec::new();
    let mut idx = 0usize;

    while idx < tokens.len() {
        let mut names = Vec::new();
        while let Some(tok) = tokens.get(idx) {
            if let Some(name) = tok.strip_suffix(':') {
                if name.is_empty() {
                    return Err(Error::InvalidData(format!(
                        "empty coordinate name in cell_methods '{raw}'"
                    )));
                }
                names.push(name.to_string());
                idx += 1;
            } else if tokens.get(idx + 1).is_some_and(|next| next == ":") {
                names.push(tok.clone());
                idx += 2;
            } else {
                break;
            }
        }
        if names.is_empty() {
            return Err(Error::InvalidData(format!(
                "missing '<name>:' prefix in cell_methods '{raw}'"
            )));
        }
        let Some(method) = tokens.get(idx).cloned() else {
            return Err(Error::InvalidData(format!(
                "missing method name in cell_methods '{raw}'"
            )));
        };
        if method.starts_with('(') {
            return Err(Error::InvalidData(format!(
                "missing method name before comment in cell_methods '{raw}'"
            )));
        }
        idx += 1;

        let mut where_type = None;
        let mut over_type = None;
        let mut comment = None;

        if tokens.get(idx).is_some_and(|t| t == "where") {
            idx += 1;
            where_type = Some(tokens.get(idx).cloned().ok_or_else(|| {
                Error::InvalidData(format!(
                    "missing type after 'where' in cell_methods '{raw}'"
                ))
            })?);
            idx += 1;
            if tokens.get(idx).is_some_and(|t| t == "over") {
                idx += 1;
                over_type = Some(tokens.get(idx).cloned().ok_or_else(|| {
                    Error::InvalidData(format!("missing type after 'over' in cell_methods '{raw}'"))
                })?);
                idx += 1;
            }
        }

        if let Some(tok) = tokens.get(idx) {
            if let Some(inner) = tok.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
                comment = Some(inner.trim().to_string());
                idx += 1;
            }
        }

        entries.push(CfCellMethod {
            names,
            method,
            where_type,
            over_type,
            comment,
        });
    }

    Ok(entries)
}

fn tokenize_cell_methods(raw: &str) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut chars = raw.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        if ch == '(' {
            chars.next();
            let mut buf = String::from("(");
            let mut depth = 1usize;
            for inner in chars.by_ref() {
                buf.push(inner);
                if inner == '(' {
                    depth += 1;
                } else if inner == ')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
            if depth != 0 {
                return Err(Error::InvalidData(format!(
                    "unclosed '(' in cell_methods '{raw}'"
                )));
            }
            tokens.push(buf);
            continue;
        }
        let mut word = String::new();
        while let Some(&next) = chars.peek() {
            if next.is_whitespace() || next == '(' {
                break;
            }
            word.push(next);
            chars.next();
            if next == ':' {
                break;
            }
        }
        if !word.is_empty() {
            tokens.push(word);
        }
    }
    Ok(tokens)
}

/// Parse CF `formula_terms` attribute syntax: `"term1: var1 term2: var2 ..."`.
pub fn parse_formula_terms(raw: &str) -> Result<Vec<(String, String)>> {
    let mut pairs = Vec::new();
    let tokens = super::split_key_value_pairs(raw, "formula_terms")?;
    for (term, var_name) in tokens {
        pairs.push((term, var_name));
    }
    Ok(pairs)
}

/// Resolve CF `formula_terms` variable references for a parametric vertical coordinate.
pub fn resolve_formula_terms<'a>(
    var: &NcVariable,
    group: &'a NcGroup,
) -> Result<Vec<(String, &'a NcVariable)>> {
    let Some(raw) = var
        .attribute("formula_terms")
        .and_then(|a| a.value.as_string())
    else {
        return Ok(Vec::new());
    };
    let parsed = parse_formula_terms(&raw)?;
    Ok(parsed
        .into_iter()
        .filter_map(|(term, name)| {
            group
                .variables
                .iter()
                .find(|candidate| candidate.name == name)
                .map(|found| (term, found))
        })
        .collect())
}

/// Resolve CF `formula_terms` for `var_path`, walking ancestor groups up to `root`.
pub fn resolve_formula_terms_in_tree<'a>(
    root: &'a NcGroup,
    var: &NcVariable,
    var_path: &str,
) -> Result<Vec<(String, &'a NcVariable)>> {
    let Some(raw) = var
        .attribute("formula_terms")
        .and_then(|a| a.value.as_string())
    else {
        return Ok(Vec::new());
    };
    let parsed = parse_formula_terms(&raw)?;
    let groups = super::ancestor_groups(root, var_path);
    Ok(parsed
        .into_iter()
        .filter_map(|(term, name)| {
            groups.iter().find_map(|group| {
                group
                    .variables
                    .iter()
                    .find(|candidate| candidate.name == name)
                    .map(|found| (term.clone(), found))
            })
        })
        .collect())
}

/// Resolve variables referenced by the CF `ancillary_variables` attribute.
pub fn find_ancillary_variables<'a>(var: &NcVariable, group: &'a NcGroup) -> Vec<&'a NcVariable> {
    let Some(raw) = var
        .attribute("ancillary_variables")
        .and_then(|a| a.value.as_string())
    else {
        return Vec::new();
    };
    super::split_whitespace_names(&raw)
        .into_iter()
        .filter_map(|name| group.variables.iter().find(|v| v.name == name))
        .collect()
}

/// Resolve `ancillary_variables` for `var_path`, walking ancestor groups up to `root`.
pub fn find_ancillary_variables_in_tree<'a>(
    root: &'a NcGroup,
    var: &NcVariable,
    var_path: &str,
) -> Vec<&'a NcVariable> {
    let Some(raw) = var
        .attribute("ancillary_variables")
        .and_then(|a| a.value.as_string())
    else {
        return Vec::new();
    };
    let groups = super::ancestor_groups(root, var_path);
    super::split_whitespace_names(&raw)
        .into_iter()
        .filter_map(|name| {
            groups
                .iter()
                .find_map(|group| group.variables.iter().find(|v| v.name == name))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NcAttrValue, NcAttribute, NcDimension, NcType};

    #[test]
    fn finds_bounds_variable_from_bounds_attribute() {
        let bounds_var = NcVariable {
            name: "lat_bnds".into(),
            dimensions: vec![
                NcDimension {
                    name: "lat".into(),
                    size: 3,
                    is_unlimited: false,
                },
                NcDimension {
                    name: "nv".into(),
                    size: 2,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Double,
            attributes: vec![],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };

        let coord_var = NcVariable {
            name: "lat".into(),
            dimensions: vec![NcDimension {
                name: "lat".into(),
                size: 3,
                is_unlimited: false,
            }],
            dtype: NcType::Double,
            attributes: vec![NcAttribute {
                name: "bounds".into(),
                value: NcAttrValue::Chars("lat_bnds".into()),
            }],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };

        let group = NcGroup {
            name: "/".into(),
            dimensions: vec![],
            variables: vec![coord_var.clone(), bounds_var],
            attributes: vec![],
            groups: vec![],
        };

        let found = find_bounds_variable(&coord_var, &group).unwrap();
        assert_eq!(found.name, "lat_bnds");
    }

    #[test]
    fn returns_none_without_bounds_attribute() {
        let var = NcVariable {
            name: "lat".into(),
            dimensions: vec![],
            dtype: NcType::Double,
            attributes: vec![],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };

        let group = NcGroup {
            name: "/".into(),
            dimensions: vec![],
            variables: vec![var.clone()],
            attributes: vec![],
            groups: vec![],
        };

        assert!(find_bounds_variable(&var, &group).is_none());
    }

    #[test]
    fn finds_bounds_variable_in_ancestor_group() {
        let bounds_var = NcVariable {
            name: "lat_bnds".into(),
            dimensions: vec![],
            dtype: NcType::Double,
            attributes: vec![],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let coord_var = NcVariable {
            name: "lat".into(),
            dimensions: vec![],
            dtype: NcType::Double,
            attributes: vec![NcAttribute {
                name: "bounds".into(),
                value: NcAttrValue::Chars("lat_bnds".into()),
            }],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let sub = NcGroup {
            name: "sub".into(),
            dimensions: vec![],
            variables: vec![coord_var.clone()],
            attributes: vec![],
            groups: vec![],
        };
        let root = NcGroup {
            name: "/".into(),
            dimensions: vec![],
            variables: vec![bounds_var],
            attributes: vec![],
            groups: vec![sub],
        };

        assert!(find_bounds_variable(&coord_var, &root.groups[0]).is_none());
        let found = find_bounds_variable_in_tree(&root, &coord_var, "sub/lat").unwrap();
        assert_eq!(found.name, "lat_bnds");
    }
}
