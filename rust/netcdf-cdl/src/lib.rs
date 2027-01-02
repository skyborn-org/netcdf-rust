//! Pure-Rust CDL dumper (`ncdump`), NcML 2.2 / JSON serializer, and CDL compiler (`ncgen`).
//!
//! All file I/O, compression filters, and binary codecs are delegated directly to
//! `netcdf-reader` and `netcdf-writer` with zero C library dependencies.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub use netcdf_core::{NcFormat, NcGroup, NcType, NcVariable};
pub use netcdf_reader::NcFile;
#[cfg(feature = "compiler")]
pub use netcdf_writer::NcWriteFormat;

#[cfg(feature = "parser")]
pub mod ast;
#[cfg(feature = "compiler")]
mod compiler;
mod dump;
mod format_value;
#[cfg(feature = "json")]
mod json;
#[cfg(feature = "parser")]
mod lexer;
#[cfg(feature = "ncml")]
mod ncml;
#[cfg(feature = "parser")]
mod parser;

#[cfg(feature = "parser")]
pub use ast::{
    CdlAttrDef, CdlAttrValue, CdlCompoundField, CdlDataStmt, CdlDataValue, CdlDimDef,
    CdlEnumMember, CdlFile, CdlGroup, CdlScalar, CdlTypeDef, CdlTypeRef, CdlVarDef, Span,
};
#[cfg(feature = "compiler")]
pub use compiler::{
    compile_cdl, compile_cdl_to_bytes, compile_cdl_to_file, compile_cdl_to_file_exclusive,
    compile_cdl_to_writer,
};
pub use dump::{DumpFormat, DumpOptions, IndexStyle};
pub use format_value::{format_cdl_ident, format_cdl_string, format_f64_cdl};
#[cfg(feature = "parser")]
pub use parser::parse_cdl;

/// Errors produced while dumping or compiling CDL, NcML, or JSON.
#[derive(Debug, thiserror::Error)]
pub enum CdlError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("NetCDF core error: {0}")]
    Core(#[from] netcdf_core::Error),

    #[error("NetCDF reader error: {0}")]
    Reader(#[from] netcdf_reader::Error),

    #[cfg(feature = "compiler")]
    #[error("NetCDF writer error: {0}")]
    Writer(#[from] netcdf_writer::Error),

    #[error("syntax error at line {line}, column {column}: {message}")]
    Syntax {
        line: usize,
        column: usize,
        message: String,
    },

    #[error("semantic error at line {line}, column {column}: {message}")]
    Semantic {
        line: usize,
        column: usize,
        message: String,
    },

    #[error("invalid option: {0}")]
    InvalidOption(String),
}

pub type Result<T> = std::result::Result<T, CdlError>;

/// Return the canonical `ncdump -k` format name for an [`NcFormat`].
pub fn format_kind_name(format: NcFormat) -> &'static str {
    match format {
        NcFormat::Classic => "classic",
        NcFormat::Offset64 => "64-bit offset",
        NcFormat::Cdf5 => "cdf5",
        NcFormat::Nc4 => "netCDF-4",
        NcFormat::Nc4Classic => "netCDF-4 classic model",
        NcFormat::Hdf4 => "HDF4",
    }
}

/// Parse an `ncgen -k` format selector string.
#[cfg(feature = "compiler")]
pub fn parse_format_kind(raw: &str) -> Result<NcWriteFormat> {
    let normalized = raw.trim().to_ascii_lowercase().replace(['_', '-'], " ");
    match normalized.as_str() {
        "classic" | "nc3" | "cdf1" | "cdf 1" | "1" => Ok(NcWriteFormat::Classic),
        "64 bit offset" | "64bit offset" | "offset64" | "nc6" | "cdf2" | "cdf 2" | "2" => {
            Ok(NcWriteFormat::Offset64)
        }
        "cdf5" | "cdf 5" | "64 bit data" | "64bit data" | "nc5" | "5" => Ok(NcWriteFormat::Cdf5),
        "netcdf 4" | "netcdf4" | "nc4" | "4" => Ok(NcWriteFormat::Nc4),
        "netcdf 4 classic model" | "netcdf4 classic model" | "nc4 classic" | "nc7" | "3" => {
            Ok(NcWriteFormat::Nc4Classic)
        }
        "auto" => Ok(NcWriteFormat::AutoClassic),
        other => Err(CdlError::InvalidOption(format!(
            "unsupported NetCDF format kind '{other}'"
        ))),
    }
}

/// Dump an opened [`NcFile`] into `out` as CDL, NcML 2.2 XML, JSON, or format kind.
pub fn dump_nc_file<W: Write>(file: &NcFile, options: &DumpOptions, out: &mut W) -> Result<()> {
    dump_nc_file_dyn(file, options, out)
}

fn dump_nc_file_dyn(file: &NcFile, options: &DumpOptions, out: &mut dyn Write) -> Result<()> {
    match options.format {
        DumpFormat::FormatKind => {
            writeln!(out, "{}", format_kind_name(file.format()))?;
            Ok(())
        }
        DumpFormat::Cdl => dump::dump_cdl_stream(file, options, out),
        #[cfg(feature = "ncml")]
        DumpFormat::Ncml => ncml::dump_ncml_stream(file, options, out),
        #[cfg(not(feature = "ncml"))]
        DumpFormat::Ncml => Err(CdlError::InvalidOption(
            "NcML output requires the `ncml` feature".to_string(),
        )),
        #[cfg(feature = "json")]
        DumpFormat::Json => json::dump_json_stream(file, options, out),
        #[cfg(not(feature = "json"))]
        DumpFormat::Json => Err(CdlError::InvalidOption(
            "JSON output requires the `json` feature".to_string(),
        )),
    }
}

/// Open `path` with explicit [`netcdf_reader::NcOpenOptions`] and stream its CDL/NcML/JSON representation to `out`.
pub fn dump_file_with_options<W: Write>(
    path: impl AsRef<Path>,
    options: &DumpOptions,
    open_opts: netcdf_reader::NcOpenOptions,
    out: &mut W,
) -> Result<()> {
    dump_file_with_options_dyn(path.as_ref(), options, open_opts, out)
}

fn dump_file_with_options_dyn(
    path_ref: &Path,
    options: &DumpOptions,
    open_opts: netcdf_reader::NcOpenOptions,
    out: &mut dyn Write,
) -> Result<()> {
    let file = NcFile::open_with_options(path_ref, open_opts)?;
    let mut effective = options.clone();
    if effective.dataset_name.is_none() {
        effective.dataset_name = path_ref
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_string)
            .or_else(|| Some("data".to_string()));
    }
    if effective.location.is_none() {
        effective.location = path_ref
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_string);
    }
    let mut buffered = BufWriter::new(out);
    dump_nc_file_dyn(&file, &effective, &mut buffered)?;
    buffered.flush()?;
    Ok(())
}

/// Open `path` and stream its CDL/NcML/JSON representation to `out`.
pub fn dump_file<W: Write>(
    path: impl AsRef<Path>,
    options: &DumpOptions,
    out: &mut W,
) -> Result<()> {
    dump_file_with_options(path, options, netcdf_reader::NcOpenOptions::default(), out)
}

/// Open `path` with explicit [`netcdf_reader::NcOpenOptions`] and return the formatted CDL/NcML/JSON output as a `String`.
pub fn dump_file_to_string_with_options(
    path: impl AsRef<Path>,
    options: &DumpOptions,
    open_opts: netcdf_reader::NcOpenOptions,
) -> Result<String> {
    let mut buf = Vec::new();
    dump_file_with_options(path, options, open_opts, &mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| CdlError::InvalidOption(format!("invalid UTF-8 output: {e}")))
}

/// Open `path` and return the formatted CDL/NcML/JSON output as a `String`.
pub fn dump_file_to_string(path: impl AsRef<Path>, options: &DumpOptions) -> Result<String> {
    dump_file_to_string_with_options(path, options, netcdf_reader::NcOpenOptions::default())
}

/// Dump an opened [`NcFile`] into a `String`.
pub fn dump_to_string(file: &NcFile, options: &DumpOptions) -> Result<String> {
    let mut buf = Vec::new();
    dump_nc_file(file, options, &mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| CdlError::InvalidOption(format!("invalid UTF-8 output: {e}")))
}

/// Open `input` with explicit [`netcdf_reader::NcOpenOptions`] and stream output to `output_path`.
pub fn dump_file_to_path_with_options(
    input: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    options: &DumpOptions,
    open_opts: netcdf_reader::NcOpenOptions,
) -> Result<()> {
    let mut file = BufWriter::new(File::create(output_path)?);
    dump_file_with_options(input, options, open_opts, &mut file)?;
    file.flush()?;
    Ok(())
}

/// Convenience helper: open `input` and stream output to `output_path`.
pub fn dump_file_to_path(
    input: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    options: &DumpOptions,
) -> Result<()> {
    dump_file_to_path_with_options(
        input,
        output_path,
        options,
        netcdf_reader::NcOpenOptions::default(),
    )
}
