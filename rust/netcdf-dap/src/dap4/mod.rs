//! DAP4 metadata parser (`.dmr`), constraint expression builder, and chunked wire decoder.

pub mod dmr;
pub mod wire;
pub mod xml;

pub use dmr::{parse_dap4_error, parse_dmr};
pub use wire::{
    decode_dap4_chunks, decode_dap4_data, decode_dap4_response, ChecksumMode, Dap4ChunkStream,
    CHUNK_END, CHUNK_ERR, CHUNK_LITTLE_ENDIAN,
};

use crate::dap_common::build_constraint_expression;
use crate::error::Result;
use crate::model::DapDatasetMeta;
use netcdf_core::NcSliceInfo;

/// Build a DAP4 constraint expression (`dap4.ce` value) joining clauses with `;`.
///
/// For example, `build_dap4_ce(&meta, &[("/g1/temp", Some(&slice))])` yields
/// `"/g1/temp[2:2:4][0:1:3]"`.
pub fn build_dap4_ce(
    meta: &DapDatasetMeta,
    requests: &[(&str, Option<&NcSliceInfo>)],
) -> Result<(String, Vec<Vec<u64>>)> {
    build_constraint_expression(meta, requests, ";", |path, _var_name| {
        format!("/{}", path.trim_matches('/'))
    })
}
