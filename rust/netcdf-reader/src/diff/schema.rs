//! Recursive group, dimension, variable metadata, and attribute diff logic.

use std::collections::BTreeMap;

use crate::diff::numeric::{compare_f32_pair, compare_f64_pair, is_numeric_type, VarFillMask};
use crate::diff::{format_label, DiffKind, DiffOptions, SchemaDiffRecord};
use crate::error::Result;
use crate::types::{NcAttrValue, NcAttribute, NcGroup, NcType, NcVariable};
use crate::NcFile;

/// Variable pair present in both files with matching path.
#[derive(Debug, Clone)]
pub(crate) struct MatchedVariable {
    pub(crate) path: String,
    pub(crate) left: NcVariable,
    pub(crate) right: NcVariable,
    pub(crate) data_comparable: bool,
}

fn match_char_class(pat: &[char], ch: char) -> Option<usize> {
    if pat.first() != Some(&'[') {
        return None;
    }
    let mut i = 1usize;
    let negated = pat.get(i).is_some_and(|&c| c == '!' || c == '^');
    if negated {
        i += 1;
    }
    let mut matched = false;
    while i < pat.len() {
        if pat[i] == ']' && i > usize::from(negated) + 1 {
            return if matched != negated {
                Some(i + 1)
            } else {
                None
            };
        }
        if pat.get(i + 1) == Some(&'-') && i + 2 < pat.len() && pat[i + 2] != ']' {
            if (pat[i]..=pat[i + 2]).contains(&ch) {
                matched = true;
            }
            i += 3;
        } else {
            if pat[i] == ch {
                matched = true;
            }
            i += 1;
        }
    }
    None
}

/// Iterative UTF-8 glob matcher supporting `*`, `?`, and `[...]` character classes.
pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '[' {
            if let Some(consumed) = match_char_class(&p[pi..], t[ti]) {
                pi += consumed;
                ti += 1;
            } else if let Some(sp) = star_pi {
                pi = sp + 1;
                star_ti += 1;
                ti = star_ti;
            } else {
                return false;
            }
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn any_glob_matches(patterns: &[String], full_path: &str, short_name: &str) -> bool {
    patterns
        .iter()
        .any(|pat| glob_match(pat, full_path) || glob_match(pat, short_name))
}

fn should_compare_var(full_path: &str, short_name: &str, opts: &DiffOptions) -> bool {
    if !opts.include_vars.is_empty() && !any_glob_matches(&opts.include_vars, full_path, short_name)
    {
        return false;
    }
    if any_glob_matches(&opts.exclude_vars, full_path, short_name) {
        return false;
    }
    true
}

fn should_ignore_attr(name: &str, opts: &DiffOptions) -> bool {
    opts.ignore_attrs.iter().any(|pat| glob_match(pat, name))
}

fn join_group_path(parent: &str, child: &str) -> String {
    if parent.is_empty() || parent == "/" {
        format!("/{child}")
    } else {
        format!("{parent}/{child}")
    }
}

fn join_var_path(group_path: &str, var_name: &str) -> String {
    if group_path.is_empty() || group_path == "/" {
        var_name.to_string()
    } else {
        format!("{}/{}", group_path.trim_start_matches('/'), var_name)
    }
}

fn collect_groups<'a>(
    group: &'a NcGroup,
    path: &str,
    recurse: bool,
    out: &mut BTreeMap<String, &'a NcGroup>,
) {
    out.insert(path.to_string(), group);
    if recurse {
        for sub in &group.groups {
            let sub_path = join_group_path(path, &sub.name);
            collect_groups(sub, &sub_path, true, out);
        }
    }
}

fn push_diff(
    diffs: &mut Vec<SchemaDiffRecord>,
    kind: DiffKind,
    path: String,
    detail: String,
    left: Option<String>,
    right: Option<String>,
) {
    diffs.push(SchemaDiffRecord {
        kind,
        path,
        detail,
        left,
        right,
    });
}

fn attr_values_equal(left: &NcAttrValue, right: &NcAttrValue, opts: &DiffOptions) -> bool {
    let empty_mask = VarFillMask::from_variable(
        &NcVariable {
            name: String::new(),
            dimensions: Vec::new(),
            dtype: NcType::Byte,
            attributes: Vec::new(),
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        },
        false,
    );
    match (left, right) {
        (NcAttrValue::Floats(a), NcAttrValue::Floats(b)) => {
            a.len() == b.len()
                && a.iter().zip(b.iter()).all(|(&x, &y)| {
                    compare_f32_pair(x, y, &empty_mask, &empty_mask, opts)
                        .mismatch
                        .is_none()
                })
        }
        (NcAttrValue::Doubles(a), NcAttrValue::Doubles(b)) => {
            a.len() == b.len()
                && a.iter().zip(b.iter()).all(|(&x, &y)| {
                    compare_f64_pair(x, y, &empty_mask, &empty_mask, opts)
                        .mismatch
                        .is_none()
                })
        }
        #[cfg(feature = "netcdf4")]
        (
            NcAttrValue::UserDefined {
                dtype: ld,
                values: lv,
            },
            NcAttrValue::UserDefined {
                dtype: rd,
                values: rv,
            },
        ) => {
            ld == rd
                && lv.len() == rv.len()
                && lv
                    .iter()
                    .zip(rv.iter())
                    .all(|(a, b)| crate::diff::numeric::nc_values_equal(a, b, opts))
        }
        _ => left == right,
    }
}

fn diff_attributes(
    owner_path: &str,
    left_attrs: &[NcAttribute],
    right_attrs: &[NcAttribute],
    opts: &DiffOptions,
    diffs: &mut Vec<SchemaDiffRecord>,
) {
    let lmap: BTreeMap<&str, &NcAttribute> = left_attrs
        .iter()
        .filter(|a| !should_ignore_attr(&a.name, opts))
        .map(|a| (a.name.as_str(), a))
        .collect();
    let rmap: BTreeMap<&str, &NcAttribute> = right_attrs
        .iter()
        .filter(|a| !should_ignore_attr(&a.name, opts))
        .map(|a| (a.name.as_str(), a))
        .collect();

    for (name, la) in &lmap {
        let attr_path = format!("{owner_path}@{name}");
        match rmap.get(name) {
            None => push_diff(
                diffs,
                DiffKind::AttrMissingRight,
                attr_path,
                format!("attribute '{name}' missing in right file"),
                Some(format!("{:?}", la.value)),
                None,
            ),
            Some(ra) => {
                if !attr_values_equal(&la.value, &ra.value, opts) {
                    push_diff(
                        diffs,
                        DiffKind::AttrValueMismatch,
                        attr_path,
                        format!("attribute '{name}' differs"),
                        Some(format!("{:?}", la.value)),
                        Some(format!("{:?}", ra.value)),
                    );
                }
            }
        }
    }
    for (name, ra) in &rmap {
        if !lmap.contains_key(name) {
            push_diff(
                diffs,
                DiffKind::AttrMissingLeft,
                format!("{owner_path}@{name}"),
                format!("attribute '{name}' missing in left file"),
                None,
                Some(format!("{:?}", ra.value)),
            );
        }
    }
}

fn can_compare_data(left: &NcVariable, right: &NcVariable, opts: &DiffOptions) -> bool {
    if left.shape() != right.shape() {
        return false;
    }
    if left.dtype == right.dtype {
        return true;
    }
    opts.force_dtype_compare && is_numeric_type(&left.dtype) && is_numeric_type(&right.dtype)
}

fn diff_variable_pair(
    var_path: &str,
    left: &NcVariable,
    right: &NcVariable,
    opts: &DiffOptions,
    diffs: &mut Vec<SchemaDiffRecord>,
) -> bool {
    let mut comparable = can_compare_data(left, right, opts);
    if !opts.compare_metadata {
        if !comparable {
            push_diff(
                diffs,
                DiffKind::UnsupportedComparison,
                var_path.to_string(),
                format!(
                    "variables have incompatible shape/dtype ({:?} {:?} vs {:?} {:?})",
                    left.shape(),
                    left.dtype,
                    right.shape(),
                    right.dtype
                ),
                Some(format!("{:?} {:?}", left.dtype, left.shape())),
                Some(format!("{:?} {:?}", right.dtype, right.shape())),
            );
        }
        return comparable;
    }

    if left.ndim() != right.ndim() {
        push_diff(
            diffs,
            DiffKind::VariableRankMismatch,
            var_path.to_string(),
            format!("rank mismatch: {} vs {}", left.ndim(), right.ndim()),
            Some(left.ndim().to_string()),
            Some(right.ndim().to_string()),
        );
        comparable = false;
    } else {
        let lshape = left.shape();
        let rshape = right.shape();
        if lshape != rshape {
            push_diff(
                diffs,
                DiffKind::VariableShapeMismatch,
                var_path.to_string(),
                format!("shape mismatch: {lshape:?} vs {rshape:?}"),
                Some(format!("{lshape:?}")),
                Some(format!("{rshape:?}")),
            );
            comparable = false;
        }
        let ldims: Vec<&str> = left.dimensions.iter().map(|d| d.name.as_str()).collect();
        let rdims: Vec<&str> = right.dimensions.iter().map(|d| d.name.as_str()).collect();
        if ldims != rdims {
            push_diff(
                diffs,
                DiffKind::VariableDimsMismatch,
                var_path.to_string(),
                format!("dimension names mismatch: {ldims:?} vs {rdims:?}"),
                Some(format!("{ldims:?}")),
                Some(format!("{rdims:?}")),
            );
        }
    }

    if left.dtype != right.dtype {
        push_diff(
            diffs,
            DiffKind::VariableDtypeMismatch,
            var_path.to_string(),
            format!("dtype mismatch: {:?} vs {:?}", left.dtype, right.dtype),
            Some(format!("{:?}", left.dtype)),
            Some(format!("{:?}", right.dtype)),
        );
        if !comparable {
            push_diff(
                diffs,
                DiffKind::UnsupportedComparison,
                var_path.to_string(),
                format!(
                    "cannot compare data for dtypes {:?} vs {:?}",
                    left.dtype, right.dtype
                ),
                Some(format!("{:?}", left.dtype)),
                Some(format!("{:?}", right.dtype)),
            );
        }
    }

    if opts.compare_chunking && left.chunk_shape != right.chunk_shape {
        push_diff(
            diffs,
            DiffKind::VariableChunkShapeMismatch,
            var_path.to_string(),
            format!(
                "chunk shape mismatch: {:?} vs {:?}",
                left.chunk_shape, right.chunk_shape
            ),
            Some(format!("{:?}", left.chunk_shape)),
            Some(format!("{:?}", right.chunk_shape)),
        );
    }

    if opts.compare_attrs {
        diff_attributes(var_path, &left.attributes, &right.attributes, opts, diffs);
    }

    comparable
}

fn diff_dimensions(
    group_path: &str,
    left: &NcGroup,
    right: &NcGroup,
    diffs: &mut Vec<SchemaDiffRecord>,
) {
    let lmap: BTreeMap<&str, _> = left
        .dimensions
        .iter()
        .map(|d| (d.name.as_str(), d))
        .collect();
    let rmap: BTreeMap<&str, _> = right
        .dimensions
        .iter()
        .map(|d| (d.name.as_str(), d))
        .collect();

    for (name, ld) in &lmap {
        let dim_path = format!("{group_path}#dim:{name}");
        match rmap.get(name) {
            None => push_diff(
                diffs,
                DiffKind::DimensionMissingRight,
                dim_path,
                format!("dimension '{name}' missing in right file"),
                Some(ld.size.to_string()),
                None,
            ),
            Some(rd) => {
                if ld.size != rd.size {
                    push_diff(
                        diffs,
                        DiffKind::DimensionSizeMismatch,
                        dim_path.clone(),
                        format!(
                            "dimension '{name}' size mismatch: {} vs {}",
                            ld.size, rd.size
                        ),
                        Some(ld.size.to_string()),
                        Some(rd.size.to_string()),
                    );
                }
                if ld.is_unlimited != rd.is_unlimited {
                    push_diff(
                        diffs,
                        DiffKind::DimensionUnlimitedMismatch,
                        dim_path,
                        format!(
                            "dimension '{name}' unlimited flag mismatch: {} vs {}",
                            ld.is_unlimited, rd.is_unlimited
                        ),
                        Some(ld.is_unlimited.to_string()),
                        Some(rd.is_unlimited.to_string()),
                    );
                }
            }
        }
    }
    for (name, rd) in &rmap {
        if !lmap.contains_key(name) {
            push_diff(
                diffs,
                DiffKind::DimensionMissingLeft,
                format!("{group_path}#dim:{name}"),
                format!("dimension '{name}' missing in left file"),
                None,
                Some(rd.size.to_string()),
            );
        }
    }
}

/// Compare format, groups, dimensions, attributes, and variable metadata,
/// returning schema diff records plus the matched variables ready for data diff.
pub(crate) fn diff_schema(
    left: &NcFile,
    right: &NcFile,
    opts: &DiffOptions,
) -> Result<(Vec<SchemaDiffRecord>, Vec<MatchedVariable>)> {
    let mut diffs = Vec::new();
    let mut matched = Vec::new();

    if opts.compare_metadata && opts.compare_format && left.format() != right.format() {
        let lf = format_label(left.format()).to_string();
        let rf = format_label(right.format()).to_string();
        push_diff(
            &mut diffs,
            DiffKind::FormatMismatch,
            "/".to_string(),
            format!("format mismatch: {lf} vs {rf}"),
            Some(lf),
            Some(rf),
        );
    }

    let left_root = left.root_group()?;
    let right_root = right.root_group()?;
    let mut lg = BTreeMap::new();
    let mut rg = BTreeMap::new();
    collect_groups(left_root, "/", opts.compare_groups, &mut lg);
    collect_groups(right_root, "/", opts.compare_groups, &mut rg);

    for (gpath, lgroup) in &lg {
        let Some(rgroup) = rg.get(gpath) else {
            if opts.compare_metadata {
                push_diff(
                    &mut diffs,
                    DiffKind::GroupMissingRight,
                    gpath.clone(),
                    format!("group '{gpath}' missing in right file"),
                    Some(gpath.clone()),
                    None,
                );
            }
            continue;
        };

        if opts.compare_metadata {
            diff_dimensions(gpath, lgroup, rgroup, &mut diffs);
            if opts.compare_attrs && opts.compare_global_attrs {
                diff_attributes(
                    gpath,
                    &lgroup.attributes,
                    &rgroup.attributes,
                    opts,
                    &mut diffs,
                );
            }
        }

        let lvars: BTreeMap<&str, &NcVariable> = lgroup
            .variables
            .iter()
            .map(|v| (v.name.as_str(), v))
            .collect();
        let rvars: BTreeMap<&str, &NcVariable> = rgroup
            .variables
            .iter()
            .map(|v| (v.name.as_str(), v))
            .collect();

        for (vname, lvar) in &lvars {
            let vpath = join_var_path(gpath, vname);
            if !should_compare_var(&vpath, vname, opts) {
                continue;
            }
            match rvars.get(vname) {
                None => {
                    if opts.compare_metadata {
                        push_diff(
                            &mut diffs,
                            DiffKind::VariableMissingRight,
                            vpath,
                            format!("variable '{vname}' missing in right file"),
                            Some(format!("{:?} {:?}", lvar.dtype, lvar.shape())),
                            None,
                        );
                    }
                }
                Some(rvar) => {
                    let data_comparable = diff_variable_pair(&vpath, lvar, rvar, opts, &mut diffs);
                    matched.push(MatchedVariable {
                        path: vpath,
                        left: (*lvar).clone(),
                        right: (*rvar).clone(),
                        data_comparable,
                    });
                }
            }
        }

        if opts.compare_metadata {
            for (vname, rvar) in &rvars {
                let vpath = join_var_path(gpath, vname);
                if !should_compare_var(&vpath, vname, opts) {
                    continue;
                }
                if !lvars.contains_key(vname) {
                    push_diff(
                        &mut diffs,
                        DiffKind::VariableMissingLeft,
                        vpath,
                        format!("variable '{vname}' missing in left file"),
                        None,
                        Some(format!("{:?} {:?}", rvar.dtype, rvar.shape())),
                    );
                }
            }
        }
    }

    if opts.compare_metadata {
        for gpath in rg.keys() {
            if !lg.contains_key(gpath) {
                push_diff(
                    &mut diffs,
                    DiffKind::GroupMissingLeft,
                    gpath.clone(),
                    format!("group '{gpath}' missing in left file"),
                    None,
                    Some(gpath.clone()),
                );
            }
        }
    }

    Ok((diffs, matched))
}
