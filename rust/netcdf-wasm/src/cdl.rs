//! CDL (`ncdump`-compatible) formatter for `netcdf-wasm`.
//!
//! Delegates [`NcFile`] CDL formatting directly to `netcdf-cdl` (built without
//! `netcdf-writer`, the CDL parser/compiler, NcML, or JSON emitters) and reuses
//! its shared literal helpers for [`WasmSummary`] header-only output.

use std::fmt::Write as _;

use netcdf_cdl::{
    format_cdl_ident, format_cdl_string, format_f64_cdl, format_kind_name, CdlError, DumpFormat,
    DumpOptions,
};
use netcdf_core::NcFormat;
use netcdf_reader::NcFile;
use serde::{Deserialize, Serialize};

use crate::error::{Result, WasmError};
use crate::inspect::{WasmAttrValue, WasmDimension, WasmGroup, WasmSummary, WasmVariable};

/// Options controlling CDL export from [`crate::RemoteNetcdfReader::to_cdl`],
/// [`crate::RemoteNetcdfSession::step_to_cdl`], and JS `toCdl()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WasmCdlOptions {
    /// Emit header metadata only without a `data:` section (default `true`).
    pub header_only: bool,
    /// Emit virtual special attributes (`_Format`, `_Storage`, `_ChunkSizes`, ...).
    pub special_attrs: bool,
    /// Restrict CDL output to the named variables (leaf name or group path).
    pub variables: Option<Vec<String>>,
    /// Significant-digit precision `(float_digits, double_digits)`.
    pub precision: Option<(usize, usize)>,
    /// Dataset name printed after `netcdf ` (defaults to `"data"`).
    pub dataset_name: Option<String>,
}

impl Default for WasmCdlOptions {
    fn default() -> Self {
        Self {
            header_only: true,
            special_attrs: false,
            variables: None,
            precision: None,
            dataset_name: None,
        }
    }
}

/// Format header-only CDL directly from an already-fetched [`WasmSummary`].
pub fn format_cdl_summary(summary: &WasmSummary, options: &WasmCdlOptions) -> Result<String> {
    let mut out = String::new();
    let name = dataset_label(options.dataset_name.as_deref());
    let _ = writeln!(out, "netcdf {} {{", format_cdl_ident(name));
    write_summary_group_cdl(summary, &summary.root, "", 0, options, &mut out);
    let _ = writeln!(out, "}}");
    Ok(out)
}

/// Format CDL from an open [`NcFile`], optionally including `special_attrs` and `data:`.
pub(crate) fn format_cdl_file(file: &NcFile, options: &WasmCdlOptions) -> Result<String> {
    let dump_options = DumpOptions {
        format: DumpFormat::Cdl,
        header_only: options.header_only,
        special_attrs: options.special_attrs,
        variables: options.variables.clone(),
        precision: options.precision,
        dataset_name: options.dataset_name.clone(),
        ..DumpOptions::default()
    };
    netcdf_cdl::dump_to_string(file, &dump_options).map_err(map_cdl_error)
}

fn map_cdl_error(err: CdlError) -> WasmError {
    match err {
        CdlError::Reader(reader_err) => WasmError::from_netcdf(reader_err),
        CdlError::Core(core_err) => WasmError::from_netcdf(core_err.into()),
        CdlError::Io(io_err) => WasmError::from_netcdf(io_err.into()),
        other => WasmError::InvalidConfig(other.to_string()),
    }
}

fn dataset_label(raw: Option<&str>) -> &str {
    raw.filter(|s| !s.is_empty()).unwrap_or("data")
}

fn join_path(parent: &str, child: &str) -> String {
    let p = parent.trim_matches('/');
    let c = child.trim_matches('/');
    if p.is_empty() {
        c.to_string()
    } else if c.is_empty() {
        p.to_string()
    } else {
        format!("{p}/{c}")
    }
}

fn include_variable(var_path: &str, var_name: &str, options: &WasmCdlOptions) -> bool {
    let Some(list) = &options.variables else {
        return true;
    };
    list.iter().any(|sel| {
        let trimmed = sel.trim_matches('/');
        trimmed == var_path || trimmed == var_name
    })
}

fn write_summary_group_cdl(
    summary: &WasmSummary,
    group: &WasmGroup,
    group_path: &str,
    depth: usize,
    options: &WasmCdlOptions,
    out: &mut String,
) {
    let indent = "  ".repeat(depth);
    let inner = "  ".repeat(depth + 1);
    let is_root = group_path.is_empty();

    write_summary_dimensions(&group.dimensions, &indent, &inner, out);

    let vars: Vec<&WasmVariable> = group
        .variables
        .iter()
        .filter(|v| include_variable(&v.path, &v.name, options))
        .collect();
    if !vars.is_empty() {
        let _ = writeln!(out, "{indent}variables:");
        for var in &vars {
            let dims = format_dim_list(&var.dimensions);
            let _ = writeln!(
                out,
                "{inner}{} {}{dims} ;",
                summary_type_name(&var.dtype),
                format_cdl_ident(&var.name)
            );
            for attr in &var.attributes {
                let formatted = format_wasm_attr_value(&attr.value, options.precision);
                let _ = writeln!(
                    out,
                    "{inner}\t{}:{} = {formatted} ;",
                    format_cdl_ident(&var.name),
                    format_cdl_ident(&attr.name)
                );
            }
        }
    }

    let has_special_format = is_root && options.special_attrs;
    if !group.attributes.is_empty() || has_special_format {
        let _ = writeln!(out);
        write_attr_section_header(is_root, &indent, out);
        for attr in &group.attributes {
            let formatted = format_wasm_attr_value(&attr.value, options.precision);
            let _ = writeln!(
                out,
                "{inner}\t:{} = {formatted} ;",
                format_cdl_ident(&attr.name)
            );
        }
        if has_special_format {
            let _ = writeln!(
                out,
                "{inner}\t:_Format = {} ;",
                format_cdl_string(cdl_format_name(&summary.format))
            );
        }
    }

    for child in &group.groups {
        let child_path = join_path(group_path, &child.name);
        let _ = writeln!(out);
        let _ = writeln!(out, "{indent}group: {} {{", format_cdl_ident(&child.name));
        write_summary_group_cdl(summary, child, &child_path, depth + 1, options, out);
        let _ = writeln!(out, "{indent}}} // group {}", format_cdl_ident(&child.name));
    }
}

fn write_attr_section_header(is_root: bool, indent: &str, out: &mut String) {
    if is_root {
        let _ = writeln!(out, "{indent}// global attributes:");
    } else {
        let _ = writeln!(out, "{indent}// group attributes:");
    }
}

fn format_dim_list(dimensions: &[String]) -> String {
    if dimensions.is_empty() {
        String::new()
    } else {
        let names: Vec<String> = dimensions.iter().map(|d| format_cdl_ident(d)).collect();
        format!("({})", names.join(", "))
    }
}

fn write_summary_dimensions(dims: &[WasmDimension], indent: &str, inner: &str, out: &mut String) {
    if dims.is_empty() {
        return;
    }
    let _ = writeln!(out, "{indent}dimensions:");
    for dim in dims {
        if dim.is_unlimited {
            let _ = writeln!(
                out,
                "{inner}{} = UNLIMITED ; // ({} currently)",
                format_cdl_ident(&dim.name),
                dim.size
            );
        } else {
            let _ = writeln!(
                out,
                "{inner}{} = {} ;",
                format_cdl_ident(&dim.name),
                dim.size
            );
        }
    }
}

fn cdl_format_name(label: &str) -> &str {
    match label {
        "classic" => format_kind_name(NcFormat::Classic),
        "cdf2" => format_kind_name(NcFormat::Offset64),
        "cdf5" => format_kind_name(NcFormat::Cdf5),
        "netcdf4" => format_kind_name(NcFormat::Nc4),
        "netcdf4_classic" => format_kind_name(NcFormat::Nc4Classic),
        "hdf4" => format_kind_name(NcFormat::Hdf4),
        other => other,
    }
}

fn summary_type_name(dtype: &str) -> &str {
    match dtype {
        "i8" => "byte",
        "u8" => "ubyte",
        "char" => "char",
        "i16" => "short",
        "u16" => "ushort",
        "i32" => "int",
        "u32" => "uint",
        "i64" => "int64",
        "u64" => "uint64",
        "f32" => "float",
        "f64" => "double",
        "string" => "string",
        other => other,
    }
}

fn join_mapped<T>(items: &[T], mut f: impl FnMut(&T) -> String) -> String {
    items.iter().map(&mut f).collect::<Vec<_>>().join(", ")
}

fn format_wasm_attr_value(val: &WasmAttrValue, precision: Option<(usize, usize)>) -> String {
    let f64_p = precision.map(|(_, d)| d);
    match val {
        WasmAttrValue::Text(s) => format_cdl_string(s),
        WasmAttrValue::StringArray(v) => join_mapped(v, |s| format_cdl_string(s)),
        WasmAttrValue::IntArray(v) => join_mapped(v, |x| x.to_string()),
        WasmAttrValue::UintArray(v) => join_mapped(v, |x| format!("{x}U")),
        WasmAttrValue::FloatArray(v) => join_mapped(v, |x| match x {
            Some(f) => format_f64_cdl(*f, f64_p, false),
            None => "NaN".to_string(),
        }),
        WasmAttrValue::UserDefined { dtype, count } => {
            format_cdl_string(&format!("<{dtype}[{count}]>"))
        }
    }
}
