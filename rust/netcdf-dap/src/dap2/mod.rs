//! DAP2 (OPeNDAP Classic) metadata parsers, constraint expression builder, and XDR decoder.

pub mod das;
pub mod dds;
mod lexer;
pub mod xdr;

pub use das::{attach_das, parse_dap2_error, parse_das};
pub use dds::parse_dds;
pub use xdr::{decode_dods, split_dods_response};

use crate::dap_common::build_constraint_expression;
use crate::error::Result;
use crate::model::DapDatasetMeta;
use netcdf_core::NcSliceInfo;

/// Build a DAP2 constraint expression joining one or more variable projections with `,`.
///
/// For example, `build_dap2_ce(&meta, &[("temp", Some(&slice))])` yields
/// `"temp[2:2:4][0:1:3]"`.
pub fn build_dap2_ce(
    meta: &DapDatasetMeta,
    requests: &[(&str, Option<&NcSliceInfo>)],
) -> Result<(String, Vec<Vec<u64>>)> {
    build_constraint_expression(meta, requests, ",", |_path, var_name| var_name.to_string())
}
