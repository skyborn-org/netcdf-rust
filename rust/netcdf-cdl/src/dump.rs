//! Streaming CDL formatter implementing `ncdump`-compatible flags.

use std::io::Write;

use netcdf_core::{NcAttrMeta, NcAttrValue, NcDimension, NcFormat, NcGroup, NcType, NcVariable};
use netcdf_reader::NcFile;

#[cfg(feature = "netcdf4")]
use crate::format_value::format_nc_value_cdl;
use crate::format_value::{
    default_fill_i128, enum_attr_from_meta, for_each_variable_batch, format_attr_value_cdl,
    format_cdl_attr_type_prefix, format_cdl_char_bytes, format_cdl_ident, format_cdl_string,
    format_f32_cdl, format_f64_cdl, format_index_comment, format_int_value, include_group,
    include_variable, include_variable_data, join_path, special_var_attrs, split_char_rows,
    subtree_matches_group_filter, try_decode_cf_time_strings, value_is_fill_f32, value_is_fill_f64,
    value_is_fill_i128, TypeRegistry, VariableBatch,
};
use crate::{format_kind_name, Result};

/// Output representation selected for [`crate::dump_nc_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DumpFormat {
    #[default]
    Cdl,
    Ncml,
    Json,
    FormatKind,
}

/// Optional coordinate index comment style (`-b` / `-f`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexStyle {
    #[default]
    None,
    C,
    Fortran,
}

/// Options controlling CDL, NcML, and JSON dumping (`ncdump`-compatible).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DumpOptions {
    pub format: DumpFormat,
    /// `-h`: emit header metadata only (no `data:` section).
    pub header_only: bool,
    /// `-c`: emit coordinate variable values in addition to header.
    pub coord_data_only: bool,
    /// `-s`: emit virtual special attributes (`_Format`, `_Storage`, `_ChunkSizes`, ...).
    pub special_attrs: bool,
    /// `-t` / `-tc`: format CF time variables as human-readable ISO-8601 strings.
    pub iso_times: bool,
    /// `-v var1,var2`: restrict output to the named variables (leaf or group path).
    pub variables: Option<Vec<String>>,
    /// `-g grp1,grp2`: restrict output to the named groups (leaf or path).
    pub groups: Option<Vec<String>>,
    /// `-p f[,d]`: significant digits for float and double output.
    pub precision: Option<(usize, usize)>,
    /// `-l <width>`: target line wrap length for data rows.
    pub line_length: usize,
    /// `-b c|fortran`: brief index annotations on data wrapping.
    pub brief_annotation: IndexStyle,
    /// `-f c|fortran`: full index annotations per value.
    pub full_annotation: IndexStyle,
    /// Dataset name printed after `netcdf `.
    pub dataset_name: Option<String>,
    /// Optional `location` attribute for NcML output.
    pub location: Option<String>,
}

impl Default for DumpOptions {
    fn default() -> Self {
        Self {
            format: DumpFormat::Cdl,
            header_only: false,
            coord_data_only: false,
            special_attrs: false,
            iso_times: false,
            variables: None,
            groups: None,
            precision: None,
            line_length: 80,
            brief_annotation: IndexStyle::None,
            full_annotation: IndexStyle::None,
            dataset_name: None,
            location: None,
        }
    }
}

pub(crate) fn dump_cdl_stream(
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
    writeln!(out, "netcdf {} {{", format_cdl_ident(name))?;
    dump_group_cdl(file, root, "", 0, options, out)?;
    writeln!(out, "}}")?;
    Ok(())
}

fn dump_group_cdl(
    file: &NcFile,
    group: &NcGroup,
    group_path: &str,
    depth: usize,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    let indent = "  ".repeat(depth);
    let inner_indent = "  ".repeat(depth + 1);
    let is_root = group_path.is_empty();
    let emit_this_group =
        is_root || options.groups.is_none() || include_group(group_path, &group.name, options);

    let mut type_registry = TypeRegistry::default();
    if emit_this_group {
        type_registry.collect_from_group(group);
        for attr in &group.attributes {
            let meta = lookup_group_attr_meta(file, group_path, &attr.name);
            register_attr_enum_meta_type(&mut type_registry, attr, meta.as_ref());
        }
        for var in &group.variables {
            let var_path = join_path(group_path, &var.name);
            for attr in &var.attributes {
                let meta = file
                    .variable_attribute_meta(&var_path, &attr.name)
                    .ok()
                    .flatten();
                register_attr_enum_meta_type(&mut type_registry, attr, meta.as_ref());
            }
        }
        write_types_section(&type_registry, &indent, &inner_indent, out)?;
        write_dimensions_section(&group.dimensions, &indent, &inner_indent, out)?;

        let vars: Vec<&NcVariable> = group
            .variables
            .iter()
            .filter(|v| include_variable(&join_path(group_path, &v.name), &v.name, options))
            .collect();
        if !vars.is_empty() {
            writeln!(out, "{indent}variables:")?;
            let is_nc4 = matches!(file.format(), NcFormat::Nc4 | NcFormat::Nc4Classic);
            for var in &vars {
                let var_path = join_path(group_path, &var.name);
                let dims = if var.dimensions.is_empty() {
                    String::new()
                } else {
                    let names: Vec<String> = var
                        .dimensions
                        .iter()
                        .map(|d| format_cdl_ident(&d.name))
                        .collect();
                    format!("({})", names.join(", "))
                };
                writeln!(
                    out,
                    "{inner_indent}{} {}{dims} ;",
                    type_registry.type_name(&var.dtype),
                    format_cdl_ident(&var.name)
                )?;
                for attr in &var.attributes {
                    let meta = file
                        .variable_attribute_meta(&var_path, &attr.name)
                        .ok()
                        .flatten();
                    let (prefix, formatted) = format_attr_cdl_entry(
                        attr,
                        meta.as_ref(),
                        &type_registry,
                        options.precision,
                    );
                    writeln!(
                        out,
                        "{inner_indent}\t{prefix}{}:{} = {formatted} ;",
                        format_cdl_ident(&var.name),
                        format_cdl_ident(&attr.name),
                    )?;
                }
                if options.special_attrs {
                    if let Ok(info) = file.variable_storage_info(&var_path) {
                        for (attr_name, attr_val) in special_var_attrs(&info, is_nc4) {
                            writeln!(
                                out,
                                "{inner_indent}\t{}:{} = {} ;",
                                format_cdl_ident(&var.name),
                                attr_name,
                                format_attr_value_cdl(&attr_val, options.precision)
                            )?;
                        }
                    }
                }
            }
        }

        let has_special_format = is_root && options.special_attrs;
        if !group.attributes.is_empty() || has_special_format {
            writeln!(out)?;
            if is_root {
                writeln!(out, "{indent}// global attributes:")?;
            } else {
                writeln!(out, "{indent}// group attributes:")?;
            }
            for attr in &group.attributes {
                let meta = lookup_group_attr_meta(file, group_path, &attr.name);
                let (prefix, formatted) =
                    format_attr_cdl_entry(attr, meta.as_ref(), &type_registry, options.precision);
                writeln!(
                    out,
                    "{inner_indent}\t{prefix}:{} = {formatted} ;",
                    format_cdl_ident(&attr.name),
                )?;
            }
            if has_special_format {
                let fmt_attr = NcAttrValue::Chars(format_kind_name(file.format()).to_string());
                writeln!(
                    out,
                    "{inner_indent}\t:_Format = {} ;",
                    format_attr_value_cdl(&fmt_attr, options.precision)
                )?;
            }
        }

        let suppress_root_data =
            is_root && options.groups.is_some() && !include_group(group_path, &group.name, options);
        let data_vars: Vec<&NcVariable> = if suppress_root_data {
            Vec::new()
        } else {
            vars.into_iter()
                .filter(|v| include_variable_data(v, &join_path(group_path, &v.name), options))
                .collect()
        };
        if !data_vars.is_empty() {
            writeln!(out, "{indent}data:")?;
            for var in data_vars {
                let var_path = join_path(group_path, &var.name);
                write_variable_data_cdl(file, var, &var_path, &inner_indent, options, out)?;
            }
        }
    }

    for child in &group.groups {
        let child_path = join_path(group_path, &child.name);
        if options.groups.is_some() && !subtree_matches_group_filter(child, &child_path, options) {
            continue;
        }
        writeln!(out)?;
        writeln!(out, "{indent}group: {} {{", format_cdl_ident(&child.name))?;
        dump_group_cdl(file, child, &child_path, depth + 1, options, out)?;
        writeln!(out, "{indent}}} // group {}", format_cdl_ident(&child.name))?;
    }
    Ok(())
}

fn lookup_group_attr_meta(file: &NcFile, group_path: &str, name: &str) -> Option<NcAttrMeta> {
    if group_path.is_empty() {
        file.global_attribute_meta(name).ok().flatten()
    } else {
        file.group_attribute_meta(group_path, name).ok().flatten()
    }
}

fn register_attr_enum_meta_type(
    registry: &mut TypeRegistry,
    attr: &netcdf_core::NcAttribute,
    meta: Option<&NcAttrMeta>,
) {
    if !matches!(attr.value, NcAttrValue::UserDefined { .. }) {
        if let Some(rt @ NcType::Enum { .. }) = meta.and_then(|m| m.raw_type.as_ref()) {
            registry.register_type(rt, &attr.name);
        }
    }
}

fn format_attr_cdl_entry(
    attr: &netcdf_core::NcAttribute,
    meta: Option<&NcAttrMeta>,
    registry: &TypeRegistry,
    precision: Option<(usize, usize)>,
) -> (String, String) {
    if matches!(attr.value, NcAttrValue::Chars(_)) {
        if let Some(raw) = meta.and_then(|m| m.raw_bytes.as_deref()) {
            return (String::new(), format_cdl_char_bytes(raw));
        }
    }
    let enum_override = enum_attr_from_meta(&attr.value, meta.and_then(|m| m.raw_type.as_ref()));
    let value_ref = enum_override.as_ref().unwrap_or(&attr.value);
    (
        format_cdl_attr_type_prefix(value_ref, registry),
        format_attr_value_cdl(value_ref, precision),
    )
}

fn write_types_section(
    registry: &TypeRegistry,
    indent: &str,
    inner_indent: &str,
    out: &mut dyn Write,
) -> Result<()> {
    if registry.declarations.is_empty() {
        return Ok(());
    }
    writeln!(out, "{indent}types:")?;
    for (name, dtype) in &registry.declarations {
        let qname = format_cdl_ident(name);
        match dtype {
            NcType::Enum { base, members } => {
                let pairs: Vec<String> = members
                    .iter()
                    .map(|m| {
                        format!(
                            "{} = {}",
                            format_cdl_ident(&m.name),
                            format_int_value(m.value)
                        )
                    })
                    .collect();
                writeln!(
                    out,
                    "{inner_indent}{} enum {qname} {{{}}} ;",
                    registry.type_name(base),
                    pairs.join(", ")
                )?;
            }
            NcType::Compound { fields, .. } => {
                writeln!(out, "{inner_indent}compound {qname} {{")?;
                for field in fields {
                    let (base_name, suffix) = match &field.dtype {
                        NcType::Array { base, dims } => {
                            let dim_str = dims
                                .iter()
                                .map(u64::to_string)
                                .collect::<Vec<_>>()
                                .join(", ");
                            (registry.type_name(base), format!("({dim_str})"))
                        }
                        other => (registry.type_name(other), String::new()),
                    };
                    writeln!(
                        out,
                        "{inner_indent}  {base_name} {}{suffix} ;",
                        format_cdl_ident(&field.name)
                    )?;
                }
                writeln!(out, "{inner_indent}}} ; // {qname}")?;
            }
            NcType::VLen { base } => {
                writeln!(
                    out,
                    "{inner_indent}{}(*) {qname} ;",
                    registry.type_name(base)
                )?;
            }
            NcType::Opaque { size, .. } => {
                writeln!(out, "{inner_indent}opaque({size}) {qname} ;")?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn write_dimensions_section(
    dims: &[NcDimension],
    indent: &str,
    inner_indent: &str,
    out: &mut dyn Write,
) -> Result<()> {
    if dims.is_empty() {
        return Ok(());
    }
    writeln!(out, "{indent}dimensions:")?;
    for dim in dims {
        if dim.is_unlimited {
            writeln!(
                out,
                "{inner_indent}{} = UNLIMITED ; // ({} currently)",
                format_cdl_ident(&dim.name),
                dim.size
            )?;
        } else {
            writeln!(
                out,
                "{inner_indent}{} = {} ;",
                format_cdl_ident(&dim.name),
                dim.size
            )?;
        }
    }
    Ok(())
}

fn write_variable_data_cdl(
    file: &NcFile,
    var: &NcVariable,
    var_path: &str,
    indent: &str,
    options: &DumpOptions,
    out: &mut dyn Write,
) -> Result<()> {
    let qname = format_cdl_ident(&var.name);
    let shape = var.shape();
    if shape.contains(&0) {
        writeln!(out, "{indent}{qname} = ;")?;
        return Ok(());
    }

    let index_stride = if matches!(var.dtype, NcType::Char) && !var.dimensions.is_empty() {
        usize::try_from(var.dimensions.last().map_or(1, |d| d.size))
            .unwrap_or(1)
            .max(1)
    } else {
        1
    };

    if options.iso_times {
        if let Some(time_strs) = try_decode_cf_time_strings(file, var, var_path)? {
            let mut emitter = RowEmitter::new(
                out,
                indent,
                &var.name,
                &var.dimensions,
                index_stride,
                options,
            )?;
            for entry in &time_strs {
                match entry {
                    Some(s) => emitter.push(&format_cdl_string(s))?,
                    None => emitter.push("_")?,
                }
            }
            emitter.finish()?;
            return Ok(());
        }
    }

    let mut emitter = RowEmitter::new(
        out,
        indent,
        &var.name,
        &var.dimensions,
        index_stride,
        options,
    )?;
    let default_fill = default_fill_i128(&var.dtype);
    let f32_p = options.precision.map(|(f, _)| f);
    let f64_p = options.precision.map(|(_, d)| d);
    let use_fill_placeholder =
        |val: i128| default_fill.is_some_and(|df| value_is_fill_i128(val, var, df));

    for_each_variable_batch(file, var, var_path, &mut |batch| match batch {
        VariableBatch::Bytes(slice) => {
            for &v in slice {
                if use_fill_placeholder(i128::from(v)) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format!("{v}b"))?;
                }
            }
            Ok(())
        }
        VariableBatch::UBytes(slice) => {
            for &v in slice {
                if use_fill_placeholder(i128::from(v)) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format!("{v}UB"))?;
                }
            }
            Ok(())
        }
        VariableBatch::Shorts(slice) => {
            for &v in slice {
                if use_fill_placeholder(i128::from(v)) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format!("{v}s"))?;
                }
            }
            Ok(())
        }
        VariableBatch::UShorts(slice) => {
            for &v in slice {
                if use_fill_placeholder(i128::from(v)) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format!("{v}US"))?;
                }
            }
            Ok(())
        }
        VariableBatch::Ints(slice) => {
            for &v in slice {
                if use_fill_placeholder(i128::from(v)) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&v.to_string())?;
                }
            }
            Ok(())
        }
        VariableBatch::UInts(slice) => {
            for &v in slice {
                if use_fill_placeholder(i128::from(v)) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format!("{v}U"))?;
                }
            }
            Ok(())
        }
        VariableBatch::Int64s(slice) => {
            for &v in slice {
                if use_fill_placeholder(i128::from(v)) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format!("{v}LL"))?;
                }
            }
            Ok(())
        }
        VariableBatch::UInt64s(slice) => {
            for &v in slice {
                if use_fill_placeholder(i128::from(v)) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format!("{v}ULL"))?;
                }
            }
            Ok(())
        }
        VariableBatch::Floats(slice) => {
            for &v in slice {
                if value_is_fill_f32(v, var) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format_f32_cdl(v, f32_p))?;
                }
            }
            Ok(())
        }
        VariableBatch::Doubles(slice) => {
            for &v in slice {
                if value_is_fill_f64(v, var) {
                    emitter.push("_")?;
                } else {
                    emitter.push(&format_f64_cdl(v, f64_p, false))?;
                }
            }
            Ok(())
        }
        VariableBatch::CharBytes(bytes, shape) => {
            for row in split_char_rows(bytes, shape) {
                emitter.push(&format_cdl_char_bytes(row))?;
            }
            Ok(())
        }
        VariableBatch::Strings(strings) => {
            for s in strings {
                emitter.push(&format_cdl_string(s))?;
            }
            Ok(())
        }
        #[cfg(feature = "netcdf4")]
        VariableBatch::UserDefined(values) => {
            for val in values {
                emitter.push(&format_nc_value_cdl(val, &var.dtype, options.precision))?;
            }
            Ok(())
        }
    })?;

    emitter.finish()?;
    Ok(())
}

/// Line-wrapping value emitter with optional `-b` / `-f` index comments.
struct RowEmitter<'a> {
    out: &'a mut dyn Write,
    var_name: &'a str,
    dims: &'a [NcDimension],
    index_stride: usize,
    line_length: usize,
    brief: IndexStyle,
    full: IndexStyle,
    cont_indent: String,
    col: usize,
    count: usize,
    line_first_index: usize,
    pending_sep: bool,
}

impl<'a> RowEmitter<'a> {
    fn new(
        out: &'a mut dyn Write,
        indent: &str,
        var_name: &'a str,
        dims: &'a [NcDimension],
        index_stride: usize,
        options: &DumpOptions,
    ) -> Result<Self> {
        let prefix = format!("{indent}{} = ", format_cdl_ident(var_name));
        write!(out, "{prefix}")?;
        let col = prefix.len();
        Ok(Self {
            out,
            var_name,
            dims,
            index_stride,
            line_length: options.line_length.max(20),
            brief: options.brief_annotation,
            full: options.full_annotation,
            cont_indent: format!("{indent}  "),
            col,
            count: 0,
            line_first_index: 0,
            pending_sep: false,
        })
    }

    fn push(&mut self, token: &str) -> Result<()> {
        let full_style = if self.full != IndexStyle::None {
            Some(self.full == IndexStyle::Fortran)
        } else {
            None
        };
        if let Some(fortran) = full_style {
            if self.count > 0 {
                writeln!(
                    self.out,
                    ", // {}",
                    format_index_comment(
                        self.var_name,
                        (self.count - 1) * self.index_stride,
                        self.dims,
                        fortran
                    )
                )?;
                write!(self.out, "{}", self.cont_indent)?;
            }
            write!(self.out, "{token}")?;
            self.col = self.cont_indent.len() + token.len();
            self.count += 1;
            self.pending_sep = true;
            return Ok(());
        }

        let added = token.len() + if self.pending_sep { 2 } else { 0 };
        if self.count > 0 && self.col + added > self.line_length {
            if self.brief != IndexStyle::None {
                let fortran = self.brief == IndexStyle::Fortran;
                writeln!(
                    self.out,
                    ", // {}",
                    format_index_comment(
                        self.var_name,
                        self.line_first_index * self.index_stride,
                        self.dims,
                        fortran
                    )
                )?;
            } else {
                writeln!(self.out, ",")?;
            }
            write!(self.out, "{}{token}", self.cont_indent)?;
            self.col = self.cont_indent.len() + token.len();
            self.line_first_index = self.count;
        } else {
            if self.pending_sep {
                write!(self.out, ", ")?;
                self.col += 2;
            }
            write!(self.out, "{token}")?;
            self.col += token.len();
        }
        self.count += 1;
        self.pending_sep = true;
        Ok(())
    }

    fn finish(self) -> Result<()> {
        if self.full != IndexStyle::None && self.count > 0 {
            let fortran = self.full == IndexStyle::Fortran;
            writeln!(
                self.out,
                " ; // {}",
                format_index_comment(
                    self.var_name,
                    (self.count - 1) * self.index_stride,
                    self.dims,
                    fortran
                )
            )?;
        } else if self.brief != IndexStyle::None && self.count > 0 {
            let fortran = self.brief == IndexStyle::Fortran;
            writeln!(
                self.out,
                " ; // {}",
                format_index_comment(
                    self.var_name,
                    self.line_first_index * self.index_stride,
                    self.dims,
                    fortran
                )
            )?;
        } else {
            writeln!(self.out, " ;")?;
        }
        Ok(())
    }
}
