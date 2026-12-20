//! Compression encoding parser and filter capability helpers for NetCDF-4 writes.

use std::collections::BTreeMap;
use std::path::Path;

use crate::common::{atomic_write_file, check_chunk_nonzero, is_nc4_write_format};
use crate::{OpsError, Result};
use hdf5_core::blosc::{BloscCname, BloscShuffle};
use hdf5_core::{
    format_filter_id, registered_filter_name, FilterCapability, FilterDescription,
    FILTER_BITSHUFFLE, FILTER_BLOSC, FILTER_BLOSC2, FILTER_BZIP2, FILTER_DEFLATE, FILTER_LZ4,
    FILTER_SZ, FILTER_SZ3, FILTER_SZIP, FILTER_ZFP, FILTER_ZSTD,
};
use netcdf_core::{NcAttribute, NcType};
use netcdf_writer::{DimensionId, NcFileBuilder, NcWriteFormat, NcWriteOptions, VariableId};

/// Return all built-in filter capabilities exposed by the writer.
pub fn supported_filters() -> Vec<FilterCapability> {
    netcdf_writer::supported_filters()
}

/// Look up the HDF Group registered name for a filter ID.
pub fn filter_name(id: u16) -> Option<&'static str> {
    registered_filter_name(id)
}

/// Parse a `netCDF4-python`-compatible compression specification into HDF5
/// [`FilterDescription`] entries, failing early with a typed error for
/// unwritable or unknown filters.
pub fn parse_compression_spec(
    compression: &str,
    complevel: Option<u32>,
    blosc_shuffle: Option<i64>,
    blocksize: Option<u32>,
    elem_size: usize,
) -> Result<Vec<FilterDescription>> {
    let key = compression.trim().to_ascii_lowercase();
    let level = complevel.unwrap_or(5);
    let shuffle = BloscShuffle::from_v2_int(blosc_shuffle.unwrap_or(1))
        .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
    let shuffle_code = match shuffle {
        BloscShuffle::NoShuffle => 0u32,
        BloscShuffle::Shuffle => 1u32,
        BloscShuffle::BitShuffle => 2u32,
        BloscShuffle::Auto => u32::from(elem_size > 1),
    };

    let make_blosc = |id: u16, cname: BloscCname| -> FilterDescription {
        FilterDescription {
            id,
            name: registered_filter_name(id).map(str::to_string),
            client_data: vec![
                2,
                1,
                elem_size as u32,
                0,
                level.min(9),
                shuffle_code,
                cname.to_hdf5_compcode(),
            ],
        }
    };

    let filters = match key.as_str() {
        "none" | "" => Vec::new(),
        "zlib" | "deflate" => {
            if level > 9 {
                return Err(OpsError::InvalidOption(
                    "deflate complevel must be in 0..=9".into(),
                ));
            }
            vec![FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![level],
            }]
        }
        "zstd" => vec![FilterDescription {
            id: FILTER_ZSTD,
            name: Some("zstd".into()),
            client_data: vec![level.max(1)],
        }],
        "bzip2" => {
            let bz_level = level.clamp(1, 9);
            vec![FilterDescription {
                id: FILTER_BZIP2,
                name: Some("bzip2".into()),
                client_data: vec![bz_level],
            }]
        }
        "lz4" => {
            if !supported_filters()
                .iter()
                .any(|c| c.id == FILTER_LZ4 && c.can_write)
            {
                return Err(OpsError::Unsupported(format!(
                    "{} requires the `lz4` Cargo feature",
                    format_filter_id(FILTER_LZ4)
                )));
            }
            vec![FilterDescription {
                id: FILTER_LZ4,
                name: Some("lz4".into()),
                client_data: blocksize.map(|b| vec![b]).unwrap_or_default(),
            }]
        }
        "bitshuffle" => vec![FilterDescription {
            id: FILTER_BITSHUFFLE,
            name: Some("bitshuffle".into()),
            client_data: vec![0, 0, elem_size as u32, blocksize.unwrap_or(0), 0],
        }],
        "bitshuffle_lz4" => vec![FilterDescription {
            id: FILTER_BITSHUFFLE,
            name: Some("bitshuffle".into()),
            client_data: vec![0, 0, elem_size as u32, blocksize.unwrap_or(0), 2],
        }],
        "bitshuffle_zstd" => vec![FilterDescription {
            id: FILTER_BITSHUFFLE,
            name: Some("bitshuffle".into()),
            client_data: vec![0, 0, elem_size as u32, blocksize.unwrap_or(0), 3],
        }],
        "blosc_lz" | "blosc_blosclz" => vec![make_blosc(FILTER_BLOSC, BloscCname::BloscLz)],
        "blosc_lz4" => vec![make_blosc(FILTER_BLOSC, BloscCname::Lz4)],
        "blosc_lz4hc" => vec![make_blosc(FILTER_BLOSC, BloscCname::Lz4Hc)],
        "blosc_zlib" => vec![make_blosc(FILTER_BLOSC, BloscCname::Zlib)],
        "blosc_zstd" => vec![make_blosc(FILTER_BLOSC, BloscCname::Zstd)],
        "blosc2_lz" | "blosc2_blosclz" => vec![make_blosc(FILTER_BLOSC2, BloscCname::BloscLz)],
        "blosc2_lz4" => vec![make_blosc(FILTER_BLOSC2, BloscCname::Lz4)],
        "blosc2_lz4hc" => vec![make_blosc(FILTER_BLOSC2, BloscCname::Lz4Hc)],
        "blosc2_zlib" => vec![make_blosc(FILTER_BLOSC2, BloscCname::Zlib)],
        "blosc2_zstd" => vec![make_blosc(FILTER_BLOSC2, BloscCname::Zstd)],
        "szip" => {
            let bits_per_pixel = (elem_size.saturating_mul(8)) as u32;
            let pixels_per_block = blocksize.unwrap_or(16);
            if !(2..=32).contains(&pixels_per_block) || pixels_per_block % 2 != 0 {
                return Err(OpsError::InvalidOption(format!(
                    "SZIP pixels_per_block must be an even integer in 2..=32, got {pixels_per_block}"
                )));
            }
            let pixels_per_scanline = pixels_per_block.saturating_mul(8);
            let options = 32u32 | 8u32; // nearest-neighbor + LSB
            vec![FilterDescription {
                id: FILTER_SZIP,
                name: None,
                client_data: vec![
                    options,
                    pixels_per_block,
                    bits_per_pixel,
                    pixels_per_scanline,
                ],
            }]
        }
        "zfp" => {
            return Err(OpsError::Unsupported(format!(
                "{} is not supported for writing",
                format_filter_id(FILTER_ZFP)
            )));
        }
        "sz" => {
            return Err(OpsError::Unsupported(format!(
                "{} is not supported for writing",
                format_filter_id(FILTER_SZ)
            )));
        }
        "sz3" => {
            return Err(OpsError::Unsupported(format!(
                "{} is not supported for writing",
                format_filter_id(FILTER_SZ3)
            )));
        }
        other => {
            return Err(OpsError::Unsupported(format!(
                "unsupported compression filter '{other}'"
            )));
        }
    };
    Ok(filters)
}

/// Specification for writing a single variable with optional compression encoding.
#[derive(Debug, Clone)]
pub struct VariableWriteSpec {
    pub name: String,
    pub dims: Vec<String>,
    pub dtype: NcType,
    /// Raw little-endian element bytes in row-major order.
    pub data_le: Vec<u8>,
    pub chunks: Option<Vec<u64>>,
    pub compression: Option<String>,
    pub complevel: Option<u32>,
    pub shuffle: Option<bool>,
    pub blosc_shuffle: Option<i64>,
    pub blocksize: Option<u32>,
    pub fletcher32: Option<bool>,
    pub attrs: Vec<NcAttribute>,
}

fn add_builder_variable(
    builder: &mut NcFileBuilder,
    spec: &VariableWriteSpec,
    dim_ids: &[DimensionId],
) -> Result<VariableId> {
    let id = match &spec.dtype {
        NcType::Byte => builder.add_variable::<i8>(&spec.name, dim_ids)?,
        NcType::UByte => builder.add_variable::<u8>(&spec.name, dim_ids)?,
        NcType::Char => builder.add_char_variable(&spec.name, dim_ids)?,
        NcType::Short => builder.add_variable::<i16>(&spec.name, dim_ids)?,
        NcType::UShort => builder.add_variable::<u16>(&spec.name, dim_ids)?,
        NcType::Int => builder.add_variable::<i32>(&spec.name, dim_ids)?,
        NcType::UInt => builder.add_variable::<u32>(&spec.name, dim_ids)?,
        NcType::Int64 => builder.add_variable::<i64>(&spec.name, dim_ids)?,
        NcType::UInt64 => builder.add_variable::<u64>(&spec.name, dim_ids)?,
        NcType::Float => builder.add_variable::<f32>(&spec.name, dim_ids)?,
        NcType::Double => builder.add_variable::<f64>(&spec.name, dim_ids)?,
        other @ (NcType::Compound { .. }
        | NcType::Enum { .. }
        | NcType::Opaque { .. }
        | NcType::Array { .. }) => {
            builder.add_user_defined_variable(&spec.name, dim_ids, other.clone())?
        }
        other => {
            return Err(OpsError::Unsupported(format!(
                "variable '{}' with type {other:?} cannot be written from raw bytes",
                spec.name
            )));
        }
    };
    Ok(id)
}

fn write_builder_var_bytes_le(
    builder: &mut NcFileBuilder,
    var_id: VariableId,
    dtype: &NcType,
    data_le: &[u8],
) -> Result<()> {
    macro_rules! write_typed_le {
        ($ty:ty) => {{
            let sz = std::mem::size_of::<$ty>();
            if data_le.len() % sz != 0 {
                return Err(OpsError::InvalidOption(format!(
                    "data buffer length {} is not divisible by element size {sz}",
                    data_le.len()
                )));
            }
            let vals: Vec<$ty> = data_le
                .chunks_exact(sz)
                .map(|chunk| {
                    let arr: [u8; std::mem::size_of::<$ty>()] = chunk
                        .try_into()
                        .unwrap_or([0u8; std::mem::size_of::<$ty>()]);
                    <$ty>::from_le_bytes(arr)
                })
                .collect();
            builder.write_variable_native(var_id, &vals)?;
        }};
    }
    match dtype {
        NcType::Byte => write_typed_le!(i8),
        NcType::UByte => write_typed_le!(u8),
        NcType::Char => builder.write_char_variable(var_id, data_le)?,
        NcType::Short => write_typed_le!(i16),
        NcType::UShort => write_typed_le!(u16),
        NcType::Int => write_typed_le!(i32),
        NcType::UInt => write_typed_le!(u32),
        NcType::Int64 => write_typed_le!(i64),
        NcType::UInt64 => write_typed_le!(u64),
        NcType::Float => write_typed_le!(f32),
        NcType::Double => write_typed_le!(f64),
        NcType::Compound { .. }
        | NcType::Enum { .. }
        | NcType::Opaque { .. }
        | NcType::Array { .. } => {
            builder.write_user_defined_variable_bytes(var_id, data_le)?;
        }
        other => {
            return Err(OpsError::Unsupported(format!(
                "raw byte write for type {other:?} is unsupported"
            )));
        }
    }
    Ok(())
}

/// Write a NetCDF file atomically with per-variable chunking and compression filters.
pub fn write_netcdf_with_encoding(
    path: &Path,
    dims: &[(String, u64, bool)],
    vars: &[VariableWriteSpec],
    global_attrs: &[NcAttribute],
    format: NcWriteFormat,
) -> Result<()> {
    write_netcdf_with_encoding_mode(path, dims, vars, global_attrs, format, true)
}

/// Write a NetCDF file with per-variable chunking and compression filters,
/// choosing atomic temp-file replacement (`atomic = true`) or in-place write
/// (`atomic = false`).
pub fn write_netcdf_with_encoding_mode(
    path: &Path,
    dims: &[(String, u64, bool)],
    vars: &[VariableWriteSpec],
    global_attrs: &[NcAttribute],
    format: NcWriteFormat,
    atomic: bool,
) -> Result<()> {
    let mut builder = NcFileBuilder::new();
    let mut dim_map: BTreeMap<String, DimensionId> = BTreeMap::new();
    for (name, size, is_unlimited) in dims {
        let id = if *is_unlimited {
            builder.add_unlimited_dimension(name)?
        } else {
            builder.add_dimension(name, *size)?
        };
        dim_map.insert(name.clone(), id);
    }
    for attr in global_attrs {
        builder.add_attribute(&attr.name, attr.value.clone())?;
    }
    let is_nc4 = is_nc4_write_format(format);
    for spec in vars {
        let dim_ids: Vec<DimensionId> = spec
            .dims
            .iter()
            .map(|d| {
                dim_map.get(d).copied().ok_or_else(|| {
                    OpsError::InvalidOption(format!(
                        "variable '{}' references undefined dimension '{d}'",
                        spec.name
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let elem_size = spec.dtype.size()?;
        let var_id = add_builder_variable(&mut builder, spec, &dim_ids)?;
        for attr in &spec.attrs {
            builder.add_variable_attribute(var_id, &attr.name, attr.value.clone())?;
        }
        if let Some(chunks) = &spec.chunks {
            if !is_nc4 {
                return Err(OpsError::IncompatibleFormat {
                    target: format,
                    reason: format!("chunking requires NETCDF4, got {format:?}"),
                });
            }
            check_chunk_nonzero(chunks, &spec.name)?;
            builder.set_variable_chunking(var_id, chunks.clone())?;
        }
        let has_compression = spec
            .compression
            .as_deref()
            .is_some_and(|c| !c.trim().is_empty() && !c.trim().eq_ignore_ascii_case("none"));
        let has_filter =
            has_compression || spec.shuffle == Some(true) || spec.fletcher32 == Some(true);
        if has_filter && !is_nc4 {
            return Err(OpsError::IncompatibleFormat {
                target: format,
                reason: format!("compression filters require NETCDF4, got {format:?}"),
            });
        }
        if is_nc4 {
            if spec.shuffle == Some(true) {
                builder.set_variable_shuffle(var_id, true)?;
            }
            if let Some(comp) = spec.compression.as_deref() {
                let filters = parse_compression_spec(
                    comp,
                    spec.complevel,
                    spec.blosc_shuffle,
                    spec.blocksize,
                    elem_size.max(1),
                )?;
                for mut f in filters {
                    if f.id == FILTER_DEFLATE {
                        let lvl = f.client_data.first().copied().unwrap_or(4) as u8;
                        builder.set_variable_deflate(
                            var_id,
                            Some(lvl),
                            spec.shuffle.unwrap_or(false),
                        )?;
                    } else {
                        if f.id == FILTER_SZIP && f.client_data.len() == 4 {
                            if let Some(last_chunk) = spec.chunks.as_deref().and_then(|c| c.last())
                            {
                                let ppb = f.client_data[1].max(2);
                                let scanline = u32::try_from(*last_chunk)
                                    .unwrap_or(ppb.saturating_mul(4096))
                                    .clamp(ppb, ppb.saturating_mul(4096));
                                f.client_data[3] = scanline;
                            }
                        }
                        builder.add_variable_filter(var_id, f)?;
                    }
                }
            }
            if spec.fletcher32 == Some(true) {
                builder.set_variable_fletcher32(var_id, true)?;
            }
        }
        write_builder_var_bytes_le(&mut builder, var_id, &spec.dtype, &spec.data_le)?;
    }
    let opts = NcWriteOptions { format };
    if atomic {
        atomic_write_file(path, |writer| {
            builder.write_seek(writer, opts)?;
            Ok(())
        })
    } else {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        builder.write_seek(&mut writer, opts)?;
        std::io::Write::flush(&mut writer)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blosc_auto_shuffle_maps_cleanly_by_elem_size() {
        let f_u8 = parse_compression_spec("blosc_zstd", Some(5), Some(-1), None, 1).unwrap();
        assert_eq!(f_u8[0].client_data[5], 0);

        let f_zero = parse_compression_spec("blosc2_zstd", Some(5), Some(-1), None, 0).unwrap();
        assert_eq!(f_zero[0].client_data[5], 0);

        let f_f32 = parse_compression_spec("blosc2_zstd", Some(5), Some(-1), None, 4).unwrap();
        assert_eq!(f_f32[0].client_data[5], 1);
    }
}
