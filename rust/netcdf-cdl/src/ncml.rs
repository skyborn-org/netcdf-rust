//! NcML 2.2 XML emitter (`ncdump -x`).

use std::io::Write;

use netcdf_core::{NcAttrValue, NcFormat, NcGroup, NcType, NcVariable};
use netcdf_reader::NcFile;

use crate::format_value::{
    char_row_to_string, choose_ncml_separator, emit_batch_tokens, escape_xml,
    for_each_variable_batch, format_f64_plain, format_int_value, include_group, include_variable,
    include_variable_data, join_path, special_var_attrs, split_char_rows,
    subtree_matches_group_filter, try_decode_cf_time_strings, NcmlSeparatorChooser, TypeRegistry,
    VariableBatch,
};
use crate::{format_kind_name, DumpOptions, Result};

pub(crate) fn dump_ncml_stream(
    file: &NcFile,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    writeln!(out, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")?;
    let location = options
        .location
        .as_deref()
        .or(options.dataset_name.as_deref())
        .unwrap_or("data.nc");
    writeln!(
        out,
        "<netcdf xmlns=\"http://www.unidata.ucar.edu/namespaces/netcdf/ncml-2.2\" location=\"{}\">",
        escape_xml(location)
    )?;
    let root = file.root_group()?;
    write_group_ncml(file, root, "", 1, options, out)?;
    writeln!(out, "</netcdf>")?;
    Ok(())
}

fn write_group_ncml(
    file: &NcFile,
    group: &NcGroup,
    group_path: &str,
    depth: usize,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    let indent = "  ".repeat(depth);
    let is_root = group_path.is_empty();
    let emit_this_group =
        is_root || options.groups.is_none() || include_group(group_path, &group.name, options);

    if emit_this_group {
        let mut type_registry = TypeRegistry::default();
        type_registry.collect_from_group(group);

        for (type_name, dtype) in &type_registry.declarations {
            if let NcType::Enum { base, members } = dtype {
                writeln!(
                    out,
                    "{indent}<enumTypedef name=\"{}\" type=\"{}\">",
                    escape_xml(type_name),
                    ncml_enum_type_label(base)
                )?;
                for member in members {
                    writeln!(
                        out,
                        "{indent}  <enum key=\"{}\">{}</enum>",
                        format_int_value(member.value),
                        escape_xml(&member.name)
                    )?;
                }
                writeln!(out, "{indent}</enumTypedef>")?;
            }
        }

        for dim in &group.dimensions {
            write!(
                out,
                "{indent}<dimension name=\"{}\" length=\"{}\"",
                escape_xml(&dim.name),
                dim.size
            )?;
            if dim.is_unlimited {
                write!(out, " isUnlimited=\"true\"")?;
            }
            writeln!(out, "/>")?;
        }

        for attr in &group.attributes {
            write_attr_ncml(&attr.name, &attr.value, &indent, options, out)?;
        }
        if is_root && options.special_attrs {
            let fmt_attr = NcAttrValue::Chars(format_kind_name(file.format()).to_string());
            write_attr_ncml("_Format", &fmt_attr, &indent, options, out)?;
        }

        let is_nc4 = matches!(file.format(), NcFormat::Nc4 | NcFormat::Nc4Classic);
        for var in &group.variables {
            let var_path = join_path(group_path, &var.name);
            if !include_variable(&var_path, &var.name, options) {
                continue;
            }
            let shape_attr: Vec<&str> = var.dimensions.iter().map(|d| d.name.as_str()).collect();
            let type_attr = ncml_type_label(&var.dtype);
            let show_data = include_variable_data(var, &var_path, options);
            let special = if options.special_attrs {
                file.variable_storage_info(&var_path)
                    .map(|info| special_var_attrs(&info, is_nc4))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let is_empty = var.attributes.is_empty() && special.is_empty() && !show_data;
            write!(
                out,
                "{indent}<variable name=\"{}\" shape=\"{}\" type=\"{}\"",
                escape_xml(&var.name),
                escape_xml(&shape_attr.join(" ")),
                escape_xml(&type_attr)
            )?;
            if let NcType::Enum { .. } = var.dtype {
                write!(
                    out,
                    " typedef=\"{}\"",
                    escape_xml(&type_registry.type_name(&var.dtype))
                )?;
            }
            if is_empty {
                writeln!(out, "/>")?;
                continue;
            }
            writeln!(out, ">")?;
            let child_indent = format!("{indent}  ");
            for attr in &var.attributes {
                write_attr_ncml(&attr.name, &attr.value, &child_indent, options, out)?;
            }
            for (attr_name, attr_val) in &special {
                write_attr_ncml(attr_name, attr_val, &child_indent, options, out)?;
            }
            if show_data {
                write_variable_values_ncml(file, var, &var_path, &child_indent, options, out)?;
            }
            writeln!(out, "{indent}</variable>")?;
        }
    }

    for child in &group.groups {
        let child_path = join_path(group_path, &child.name);
        if options.groups.is_some() && !subtree_matches_group_filter(child, &child_path, options) {
            continue;
        }
        writeln!(out, "{indent}<group name=\"{}\">", escape_xml(&child.name))?;
        write_group_ncml(file, child, &child_path, depth + 1, options, out)?;
        writeln!(out, "{indent}</group>")?;
    }
    Ok(())
}

fn ncml_enum_type_label(base: &NcType) -> &'static str {
    match base {
        NcType::Byte | NcType::UByte => "enum1",
        NcType::Short | NcType::UShort => "enum2",
        _ => "enum4",
    }
}

fn ncml_type_label(dtype: &NcType) -> String {
    match dtype {
        NcType::Byte => "byte".to_string(),
        NcType::Char => "char".to_string(),
        NcType::Short => "short".to_string(),
        NcType::Int => "int".to_string(),
        NcType::Float => "float".to_string(),
        NcType::Double => "double".to_string(),
        NcType::UByte => "ubyte".to_string(),
        NcType::UShort => "ushort".to_string(),
        NcType::UInt => "uint".to_string(),
        NcType::Int64 => "long".to_string(),
        NcType::UInt64 => "ulong".to_string(),
        NcType::String => "String".to_string(),
        NcType::Enum { base, .. } => ncml_enum_type_label(base).to_string(),
        NcType::Opaque { .. } => "opaque".to_string(),
        NcType::Compound { .. } => "Structure".to_string(),
        NcType::Array { base, .. } => ncml_type_label(base),
        NcType::VLen { base } => ncml_type_label(base),
    }
}

fn write_attr_ncml(
    name: &str,
    value: &NcAttrValue,
    indent: &str,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    let f32_p = options.precision.map(|(f, _)| f);
    let f64_p = options.precision.map(|(_, d)| d);
    let (ty, text, separator) = match value {
        NcAttrValue::Bytes(v) => ("byte", join_disp(v), None),
        NcAttrValue::Chars(s) => ("String", s.clone(), None),
        NcAttrValue::Shorts(v) => ("short", join_disp(v), None),
        NcAttrValue::Ints(v) => ("int", join_disp(v), None),
        NcAttrValue::Floats(v) => (
            "float",
            v.iter()
                .map(|&x| format_f64_plain(f64::from(x), f32_p))
                .collect::<Vec<_>>()
                .join(" "),
            None,
        ),
        NcAttrValue::Doubles(v) => (
            "double",
            v.iter()
                .map(|&x| format_f64_plain(x, f64_p))
                .collect::<Vec<_>>()
                .join(" "),
            None,
        ),
        NcAttrValue::UBytes(v) => ("ubyte", join_disp(v), None),
        NcAttrValue::UShorts(v) => ("ushort", join_disp(v), None),
        NcAttrValue::UInts(v) => ("uint", join_disp(v), None),
        NcAttrValue::Int64s(v) => ("long", join_disp(v), None),
        NcAttrValue::UInt64s(v) => ("ulong", join_disp(v), None),
        NcAttrValue::Strings(v) => {
            if v.is_empty() {
                ("String", String::new(), None)
            } else if v.len() == 1 {
                ("String", v[0].clone(), None)
            } else {
                let sep = choose_ncml_separator(v.iter().map(String::as_str))?;
                ("String", v.join(&sep), Some(sep))
            }
        }
        NcAttrValue::UserDefined { values, .. } => (
            "String",
            values
                .iter()
                .map(|v| format!("{v:?}"))
                .collect::<Vec<_>>()
                .join(" "),
            None,
        ),
    };
    write!(
        out,
        "{indent}<attribute name=\"{}\" type=\"{ty}\" value=\"{}\"",
        escape_xml(name),
        escape_xml(&text)
    )?;
    if let Some(sep) = separator {
        write!(out, " separator=\"{}\"", escape_xml(&sep))?;
    }
    writeln!(out, "/>")?;
    Ok(())
}

fn join_disp<T: std::fmt::Display>(items: &[T]) -> String {
    items
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

fn write_variable_values_ncml(
    file: &NcFile,
    var: &NcVariable,
    var_path: &str,
    indent: &str,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    if var.shape().contains(&0) {
        return Ok(());
    }
    if options.iso_times {
        if let Some(times) = try_decode_cf_time_strings(file, var, var_path)? {
            let items: Vec<&str> = times.iter().map(|t| t.as_deref().unwrap_or("_")).collect();
            let sep = choose_ncml_separator(items.iter().copied())?;
            writeln!(
                out,
                "{indent}<values separator=\"{}\">{}</values>",
                escape_xml(&sep),
                escape_xml(&items.join(&sep))
            )?;
            return Ok(());
        }
    }

    let is_str = matches!(var.dtype, NcType::String | NcType::Char);
    let sep = if is_str {
        let mut chooser = NcmlSeparatorChooser::new();
        for_each_variable_batch(file, var, var_path, &mut |batch| {
            match batch {
                VariableBatch::CharBytes(bytes, shape) => {
                    for row in split_char_rows(bytes, shape) {
                        chooser.observe(&char_row_to_string(row));
                    }
                }
                VariableBatch::Strings(strings) => {
                    for s in strings {
                        chooser.observe(s);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        chooser.finish()?
    } else {
        " ".to_string()
    };
    if is_str {
        write!(out, "{indent}<values separator=\"{}\">", escape_xml(&sep))?;
    } else {
        write!(out, "{indent}<values>")?;
    }
    let mut first = true;

    for_each_variable_batch(file, var, var_path, &mut |batch| {
        emit_batch_tokens(batch, options.precision, false, &mut |token| {
            if !first {
                write!(out, "{sep}")?;
            }
            first = false;
            write!(out, "{token}")?;
            Ok(())
        })
    })?;
    writeln!(out, "</values>")?;
    Ok(())
}
