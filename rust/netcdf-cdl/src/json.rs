//! Strict RFC 8259 JSON emitter (`ncdump --json`).

use std::io::Write;

use netcdf_core::{NcFormat, NcGroup, NcType, NcVariable};
use netcdf_reader::NcFile;

use crate::format_value::{
    attr_type_label, emit_batch_tokens, for_each_variable_batch, format_attr_value_json,
    format_int_value, format_json_string, include_group, include_variable, include_variable_data,
    join_path, special_var_attrs, subtree_matches_group_filter, try_decode_cf_time_strings,
    TypeRegistry,
};
use crate::{format_kind_name, DumpOptions, Result};

pub(crate) fn dump_json_stream(
    file: &NcFile,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    let root = file.root_group()?;
    let name = options
        .dataset_name
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("data");
    writeln!(out, "{{")?;
    writeln!(out, "  \"name\": {},", format_json_string(name))?;
    writeln!(
        out,
        "  \"format\": {},",
        format_json_string(format_kind_name(file.format()))
    )?;
    write_group_fields_json(file, root, "", 1, options, out)?;
    writeln!(out, "}}")?;
    Ok(())
}

fn write_group_fields_json(
    file: &NcFile,
    group: &NcGroup,
    group_path: &str,
    depth: usize,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    let indent = "  ".repeat(depth);
    let inner = "  ".repeat(depth + 1);
    let is_root = group_path.is_empty();
    let emit_this_group =
        is_root || options.groups.is_none() || include_group(group_path, &group.name, options);

    let mut registry = TypeRegistry::default();
    if emit_this_group {
        registry.collect_from_group(group);
    }

    // dimensions
    writeln!(out, "{indent}\"dimensions\": [")?;
    if emit_this_group {
        for (idx, dim) in group.dimensions.iter().enumerate() {
            let comma = if idx + 1 < group.dimensions.len() {
                ","
            } else {
                ""
            };
            writeln!(
                out,
                "{inner}{{\"name\": {}, \"size\": {}, \"unlimited\": {}}}{comma}",
                format_json_string(&dim.name),
                dim.size,
                dim.is_unlimited
            )?;
        }
    }
    writeln!(out, "{indent}],")?;

    // types
    writeln!(out, "{indent}\"types\": {{")?;
    if emit_this_group {
        for (idx, (type_name, dtype)) in registry.declarations.iter().enumerate() {
            let comma = if idx + 1 < registry.declarations.len() {
                ","
            } else {
                ""
            };
            let desc = describe_type_json(dtype, &registry);
            writeln!(
                out,
                "{inner}{}: {desc}{comma}",
                format_json_string(type_name)
            )?;
        }
    }
    writeln!(out, "{indent}}},")?;

    // attributes
    writeln!(out, "{indent}\"attributes\": {{")?;
    if emit_this_group {
        for (idx, attr) in group.attributes.iter().enumerate() {
            let comma = if idx + 1 < group.attributes.len() {
                ","
            } else {
                ""
            };
            writeln!(
                out,
                "{inner}{}: {{\"type\": {}, \"value\": {}}}{comma}",
                format_json_string(&attr.name),
                format_json_string(attr_type_label(&attr.value)),
                format_attr_value_json(&attr.value, options.precision)
            )?;
        }
    }
    writeln!(out, "{indent}}},")?;

    // variables
    let vars: Vec<&NcVariable> = if emit_this_group {
        group
            .variables
            .iter()
            .filter(|v| include_variable(&join_path(group_path, &v.name), &v.name, options))
            .collect()
    } else {
        Vec::new()
    };
    let is_nc4 = matches!(file.format(), NcFormat::Nc4 | NcFormat::Nc4Classic);
    writeln!(out, "{indent}\"variables\": [")?;
    for (v_idx, var) in vars.iter().enumerate() {
        let var_path = join_path(group_path, &var.name);
        let var_comma = if v_idx + 1 < vars.len() { "," } else { "" };
        let dim_names: Vec<String> = var
            .dimensions
            .iter()
            .map(|d| format_json_string(&d.name))
            .collect();
        let shape_vals: Vec<String> = var.shape().into_iter().map(|s| s.to_string()).collect();
        writeln!(out, "{inner}{{")?;
        let vi = "  ".repeat(depth + 2);
        writeln!(out, "{vi}\"name\": {},", format_json_string(&var.name))?;
        writeln!(
            out,
            "{vi}\"type\": {},",
            format_json_string(&registry.type_name(&var.dtype))
        )?;
        writeln!(out, "{vi}\"dimensions\": [{}],", dim_names.join(", "))?;
        writeln!(out, "{vi}\"shape\": [{}],", shape_vals.join(", "))?;

        let show_storage = options.special_attrs;
        let show_data = include_variable_data(var, &var_path, options);
        let attr_comma = if show_storage || show_data { "," } else { "" };
        writeln!(out, "{vi}\"attributes\": {{")?;
        for (a_idx, attr) in var.attributes.iter().enumerate() {
            let ac = if a_idx + 1 < var.attributes.len() {
                ","
            } else {
                ""
            };
            writeln!(
                out,
                "{vi}  {}: {{\"type\": {}, \"value\": {}}}{ac}",
                format_json_string(&attr.name),
                format_json_string(attr_type_label(&attr.value)),
                format_attr_value_json(&attr.value, options.precision)
            )?;
        }
        writeln!(out, "{vi}}}{attr_comma}")?;

        if show_storage {
            let storage_comma = if show_data { "," } else { "" };
            let pairs = file
                .variable_storage_info(&var_path)
                .map(|info| special_var_attrs(&info, is_nc4))
                .unwrap_or_default();
            writeln!(out, "{vi}\"storage\": {{")?;
            for (s_idx, (k, v)) in pairs.iter().enumerate() {
                let sc = if s_idx + 1 < pairs.len() { "," } else { "" };
                writeln!(
                    out,
                    "{vi}  {}: {}{sc}",
                    format_json_string(k),
                    format_attr_value_json(v, options.precision)
                )?;
            }
            writeln!(out, "{vi}}}{storage_comma}")?;
        }

        if show_data {
            write!(out, "{vi}\"data\": ")?;
            write_variable_data_json(file, var, &var_path, options, out)?;
            writeln!(out)?;
        }

        writeln!(out, "{inner}}}{var_comma}")?;
    }
    writeln!(out, "{indent}],")?;

    // groups
    let children: Vec<(&NcGroup, String)> = group
        .groups
        .iter()
        .filter_map(|child| {
            let child_path = join_path(group_path, &child.name);
            if options.groups.is_some()
                && !subtree_matches_group_filter(child, &child_path, options)
            {
                None
            } else {
                Some((child, child_path))
            }
        })
        .collect();
    writeln!(out, "{indent}\"groups\": [")?;
    for (g_idx, (child, child_path)) in children.iter().enumerate() {
        let gc = if g_idx + 1 < children.len() { "," } else { "" };
        writeln!(out, "{inner}{{")?;
        writeln!(
            out,
            "{}  \"name\": {},",
            inner,
            format_json_string(&child.name)
        )?;
        write_group_fields_json(file, child, child_path, depth + 2, options, out)?;
        writeln!(out, "{inner}}}{gc}")?;
    }
    writeln!(out, "{indent}]")?;
    Ok(())
}

fn describe_type_json(dtype: &NcType, registry: &TypeRegistry) -> String {
    match dtype {
        NcType::Enum { base, members } => {
            let entries: Vec<String> = members
                .iter()
                .map(|m| {
                    format!(
                        "{}: {}",
                        format_json_string(&m.name),
                        format_int_value(m.value)
                    )
                })
                .collect();
            format!(
                "{{\"kind\": \"enum\", \"base\": {}, \"members\": {{{}}}}}",
                format_json_string(&registry.type_name(base)),
                entries.join(", ")
            )
        }
        NcType::Compound { size, fields } => {
            let entries: Vec<String> = fields
                .iter()
                .map(|f| {
                    format!(
                        "{{\"name\": {}, \"type\": {}, \"offset\": {}}}",
                        format_json_string(&f.name),
                        format_json_string(&registry.type_name(&f.dtype)),
                        f.offset
                    )
                })
                .collect();
            format!(
                "{{\"kind\": \"compound\", \"size\": {size}, \"fields\": [{}]}}",
                entries.join(", ")
            )
        }
        NcType::VLen { base } => format!(
            "{{\"kind\": \"vlen\", \"base\": {}}}",
            format_json_string(&registry.type_name(base))
        ),
        NcType::Opaque { size, tag } => format!(
            "{{\"kind\": \"opaque\", \"size\": {size}, \"tag\": {}}}",
            format_json_string(tag)
        ),
        other => format!(
            "{{\"kind\": {}}}",
            format_json_string(&registry.type_name(other))
        ),
    }
}

fn write_variable_data_json(
    file: &NcFile,
    var: &NcVariable,
    var_path: &str,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    if var.shape().contains(&0) {
        write!(out, "[]")?;
        return Ok(());
    }
    if options.iso_times {
        if let Some(times) = try_decode_cf_time_strings(file, var, var_path)? {
            write!(out, "[")?;
            for (idx, entry) in times.iter().enumerate() {
                if idx > 0 {
                    write!(out, ", ")?;
                }
                match entry {
                    Some(s) => write!(out, "{}", format_json_string(s))?,
                    None => write!(out, "null")?,
                }
            }
            write!(out, "]")?;
            return Ok(());
        }
    }

    write!(out, "[")?;
    let mut first = true;
    for_each_variable_batch(file, var, var_path, &mut |batch| {
        emit_batch_tokens(batch, options.precision, true, &mut |token| {
            if !first {
                write!(out, ", ")?;
            }
            first = false;
            write!(out, "{token}")?;
            Ok(())
        })
    })?;
    write!(out, "]")?;
    Ok(())
}
