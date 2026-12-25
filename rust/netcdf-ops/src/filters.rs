//! Compression encoding parser and filter capability helpers for NetCDF-4 writes.

use std::collections::BTreeMap;
use std::path::Path;

use crate::common::{
    atomic_write_file, build_canonical_filters, check_chunk_nonzero, is_nc4_write_format,
};
use crate::{OpsError, Result};
use hdf5_core::blosc::{BloscCname, BloscShuffle};
use hdf5_core::{
    format_filter_id, registered_filter_name, FilterCapability, FilterDescription, FloatElemKind,
    FILTER_BITSHUFFLE, FILTER_BLOSC, FILTER_BLOSC2, FILTER_BZIP2, FILTER_DEFLATE, FILTER_FCIDECOMP,
    FILTER_LZ4, FILTER_LZF, FILTER_NBIT, FILTER_SCALEOFFSET, FILTER_SZ, FILTER_SZ3, FILTER_SZIP,
    FILTER_ZFP, FILTER_ZSTD,
};
use netcdf_core::{NcAttribute, NcType};
use netcdf_writer::{DimensionId, NcFileBuilder, NcWriteFormat, NcWriteOptions, VariableId};

const SO_SCALE_FLOAT_DSCALE: u32 = 0;
const SO_SCALE_INT: u32 = 2;
const SO_CLASS_INTEGER: u32 = 0;
const SO_CLASS_FLOAT: u32 = 1;
const SO_SIGN_UNSIGNED: u32 = 0;
const SO_SIGN_SIGNED: u32 = 1;
const SO_ORDER_LE: u32 = 0;
const SO_TOTAL_PARAMS: usize = 20;
const SO_FILL_PARAM_START: usize = 8;
const NBIT_CLASS_ATOMIC: u32 = 1;
const NBIT_ORDER_LE: u32 = 0;

/// Return `true` when `compression` selects an active codec other than `"none"`/`""`.
pub(crate) fn is_active_compression(compression: Option<&str>) -> bool {
    compression.is_some_and(|c| {
        let trimmed = c.trim();
        !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("none")
    })
}

/// Return `true` when `compression` names a codec other than built-in `deflate`/`zlib`/`none`.
pub(crate) fn is_custom_compression(compression: Option<&str>) -> bool {
    compression.is_some_and(|c| {
        let k = c.trim().to_ascii_lowercase();
        !matches!(k.as_str(), "" | "none" | "zlib" | "deflate")
    })
}

/// Per-variable filter configuration accepted by [`resolve_var_filters`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VarFilterOptions<'a> {
    pub compression: Option<&'a str>,
    pub complevel: Option<u32>,
    pub shuffle: bool,
    pub blosc_shuffle: Option<i64>,
    pub blocksize: Option<u32>,
    pub fletcher32: bool,
}

fn pack_scaleoffset_fill(fill_le: &[u8], cd: &mut [u32]) {
    let mut native = fill_le.to_vec();
    if cfg!(target_endian = "big") && native.len() > 1 {
        native.reverse();
    }
    cd[7] = 1;
    if cfg!(target_endian = "little") {
        for (idx, chunk) in native.chunks(4).enumerate() {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            if let Some(slot) = cd.get_mut(SO_FILL_PARAM_START + idx) {
                *slot = u32::from_ne_bytes(word);
            }
        }
    } else {
        for (idx, chunk) in native.rchunks(4).enumerate() {
            let mut word = [0u8; 4];
            let start = 4 - chunk.len();
            word[start..].copy_from_slice(chunk);
            if let Some(slot) = cd.get_mut(SO_FILL_PARAM_START + idx) {
                *slot = u32::from_ne_bytes(word);
            }
        }
    }
}

fn build_scaleoffset_filter(
    dtype: &NcType,
    chunk_elems: u32,
    complevel: Option<u32>,
    fill_value_le: Option<&[u8]>,
) -> Result<FilterDescription> {
    let (scale_type, class, sign, default_factor, elem_size) = match dtype {
        NcType::Byte => (SO_SCALE_INT, SO_CLASS_INTEGER, SO_SIGN_SIGNED, 0u32, 1usize),
        NcType::UByte => (SO_SCALE_INT, SO_CLASS_INTEGER, SO_SIGN_UNSIGNED, 0, 1),
        NcType::Short => (SO_SCALE_INT, SO_CLASS_INTEGER, SO_SIGN_SIGNED, 0, 2),
        NcType::UShort => (SO_SCALE_INT, SO_CLASS_INTEGER, SO_SIGN_UNSIGNED, 0, 2),
        NcType::Int => (SO_SCALE_INT, SO_CLASS_INTEGER, SO_SIGN_SIGNED, 0, 4),
        NcType::UInt => (SO_SCALE_INT, SO_CLASS_INTEGER, SO_SIGN_UNSIGNED, 0, 4),
        NcType::Int64 => (SO_SCALE_INT, SO_CLASS_INTEGER, SO_SIGN_SIGNED, 0, 8),
        NcType::UInt64 => (SO_SCALE_INT, SO_CLASS_INTEGER, SO_SIGN_UNSIGNED, 0, 8),
        NcType::Float => (SO_SCALE_FLOAT_DSCALE, SO_CLASS_FLOAT, SO_SIGN_SIGNED, 2, 4),
        NcType::Double => (SO_SCALE_FLOAT_DSCALE, SO_CLASS_FLOAT, SO_SIGN_SIGNED, 2, 8),
        other => {
            return Err(OpsError::Unsupported(format!(
                "scaleoffset filter does not support dtype {other:?}"
            )));
        }
    };
    let factor_u32 = complevel.unwrap_or(default_factor);
    let factor_i32 = i32::try_from(factor_u32).map_err(|_| {
        OpsError::InvalidOption(format!("scaleoffset factor {factor_u32} exceeds i32::MAX"))
    })?;
    let mut cd = vec![0u32; SO_TOTAL_PARAMS];
    cd[0] = scale_type;
    cd[1] = u32::from_ne_bytes(factor_i32.to_ne_bytes());
    cd[2] = chunk_elems;
    cd[3] = class;
    cd[4] = elem_size as u32;
    cd[5] = sign;
    cd[6] = SO_ORDER_LE;
    if let Some(fv) = fill_value_le {
        if fv.len() != elem_size {
            return Err(OpsError::InvalidOption(format!(
                "scaleoffset fill value length {} does not match element size {elem_size}",
                fv.len()
            )));
        }
        pack_scaleoffset_fill(fv, &mut cd);
    }
    Ok(FilterDescription {
        id: FILTER_SCALEOFFSET,
        name: None,
        client_data: cd,
    })
}

fn build_nbit_filter(
    dtype: &NcType,
    chunk_elems: u32,
    complevel: Option<u32>,
) -> Result<FilterDescription> {
    let elem_size = dtype.size()?;
    if !matches!(elem_size, 1 | 2 | 4 | 8)
        || !matches!(
            dtype,
            NcType::Byte
                | NcType::UByte
                | NcType::Short
                | NcType::UShort
                | NcType::Int
                | NcType::UInt
                | NcType::Int64
                | NcType::UInt64
                | NcType::Float
                | NcType::Double
        )
    {
        return Err(OpsError::Unsupported(format!(
            "nbit filter does not support dtype {dtype:?}"
        )));
    }
    let full_bits = (elem_size * 8) as u32;
    let precision = complevel.unwrap_or(full_bits);
    if precision == 0 || precision > full_bits {
        return Err(OpsError::InvalidOption(format!(
            "nbit precision must be in 1..={full_bits} for {dtype:?}, got {precision}"
        )));
    }
    Ok(FilterDescription {
        id: FILTER_NBIT,
        name: None,
        client_data: vec![
            8,
            0,
            chunk_elems,
            NBIT_CLASS_ATOMIC,
            elem_size as u32,
            NBIT_ORDER_LE,
            precision,
            0,
        ],
    })
}

fn chunk_elem_count_u32(chunk_shape: Option<&[u64]>, codec: &str) -> Result<u32> {
    let cs = chunk_shape.ok_or_else(|| {
        OpsError::InvalidOption(format!("{codec} filter requires chunked storage"))
    })?;
    let elems = netcdf_core::checked_shape_elements(cs, "chunk element count")?;
    u32::try_from(elems).map_err(|_| {
        OpsError::InvalidOption(format!(
            "{codec} chunk element count {elems} exceeds u32::MAX"
        ))
    })
}

fn float_kind_and_chunk_dims(
    dtype: &NcType,
    chunk_shape: Option<&[u64]>,
    codec: &str,
) -> Result<(FloatElemKind, Vec<u32>)> {
    let kind = match dtype {
        NcType::Float => FloatElemKind::F32,
        NcType::Double => FloatElemKind::F64,
        other => {
            return Err(OpsError::Unsupported(format!(
                "{codec} filter only supports Float (f32) and Double (f64) dtypes, got {other:?}"
            )));
        }
    };
    let cs = chunk_shape.ok_or_else(|| {
        OpsError::InvalidOption(format!("{codec} filter requires chunked storage"))
    })?;
    if cs.is_empty() || cs.len() > 4 {
        return Err(OpsError::InvalidOption(format!(
            "{codec} filter requires chunk rank in 1..=4, got {}",
            cs.len()
        )));
    }
    let mut dims = Vec::with_capacity(cs.len());
    for (idx, &d) in cs.iter().enumerate() {
        if d == 0 {
            return Err(OpsError::InvalidOption(format!(
                "{codec} chunk dimension {idx} must be >= 1"
            )));
        }
        let d_u32 = u32::try_from(d).map_err(|_| {
            OpsError::InvalidOption(format!("{codec} chunk dimension {d} exceeds u32::MAX"))
        })?;
        dims.push(d_u32);
    }
    Ok((kind, dims))
}

/// Resolve per-variable HDF5 filters across all built-in codecs (`deflate`,
/// `zstd`, `blosc`, `blosc2`, `lz4`, `bzip2`, `bitshuffle`, `szip`,
/// `scaleoffset`, `nbit`, `zfp`, `sz3`) in canonical `shuffle -> codec -> fletcher32` order.
pub fn resolve_var_filters(
    dtype: &NcType,
    chunk_shape: Option<&[u64]>,
    fill_value_le: Option<&[u8]>,
    opts: VarFilterOptions<'_>,
) -> Result<Vec<FilterDescription>> {
    let elem_size = dtype.size()?.max(1);
    let mut codec_filters = Vec::new();
    if let Some(comp) = opts.compression {
        let key = comp.trim().to_ascii_lowercase();
        match key.as_str() {
            "scaleoffset" => {
                let elems = chunk_elem_count_u32(chunk_shape, "scaleoffset")?;
                codec_filters.push(build_scaleoffset_filter(
                    dtype,
                    elems,
                    opts.complevel,
                    fill_value_le,
                )?);
            }
            "nbit" => {
                let elems = chunk_elem_count_u32(chunk_shape, "nbit")?;
                codec_filters.push(build_nbit_filter(dtype, elems, opts.complevel)?);
            }
            _ if key == "zfp" || key.starts_with("zfp:") => {
                let (kind, dims) = float_kind_and_chunk_dims(dtype, chunk_shape, "zfp")?;
                let cfg = hdf5_core::zfp::ZfpConfig::from_spec(comp, opts.complevel)
                    .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
                let client_data = cfg
                    .to_cd_values(kind, &dims)
                    .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
                codec_filters.push(FilterDescription {
                    id: FILTER_ZFP,
                    name: Some("zfp".into()),
                    client_data,
                });
            }
            _ if key == "sz3" || key.starts_with("sz3:") => {
                if opts.complevel.is_some() {
                    return Err(OpsError::InvalidOption(
                        "sz3 filter does not accept 'complevel'; use abs/rel error bounds".into(),
                    ));
                }
                let (kind, dims) = float_kind_and_chunk_dims(dtype, chunk_shape, "sz3")?;
                let cfg = hdf5_core::sz3::Sz3Config::from_spec(comp)
                    .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
                let client_data = cfg
                    .to_cd_values(kind, &dims)
                    .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
                codec_filters.push(FilterDescription {
                    id: FILTER_SZ3,
                    name: Some("sz3".into()),
                    client_data,
                });
            }
            _ => {
                let mut parsed = parse_compression_spec(
                    comp,
                    opts.complevel,
                    opts.blosc_shuffle,
                    opts.blocksize,
                    elem_size,
                )?;
                for f in &mut parsed {
                    if f.id == FILTER_SZIP && f.client_data.len() == 4 {
                        if let Some(last_chunk) = chunk_shape.and_then(|c| c.last()) {
                            let ppb = f.client_data[1].max(2);
                            let scanline = u32::try_from(*last_chunk)
                                .unwrap_or(ppb.saturating_mul(4096))
                                .clamp(ppb, ppb.saturating_mul(4096));
                            f.client_data[3] = scanline;
                        }
                    } else if f.id == FILTER_LZF {
                        let chunk_bytes = chunk_shape
                            .and_then(|cs| {
                                netcdf_core::checked_shape_elements(cs, "lzf chunk").ok()
                            })
                            .and_then(|elems| elems.checked_mul(elem_size as u64))
                            .unwrap_or(0);
                        f.client_data =
                            hdf5_core::lzf::normalize_cd_values(&f.client_data, chunk_bytes)
                                .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
                    }
                }
                codec_filters.extend(parsed);
            }
        }
    }
    let deflate_level = codec_filters
        .iter()
        .find(|f| f.id == FILTER_DEFLATE)
        .and_then(|f| f.client_data.first().copied())
        .map(|l| l as u8);
    let base: Vec<FilterDescription> = codec_filters
        .into_iter()
        .filter(|f| f.id != FILTER_DEFLATE)
        .collect();
    build_canonical_filters(
        &base,
        deflate_level,
        opts.shuffle.then_some(true),
        opts.fletcher32.then_some(true),
        elem_size,
    )
}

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
        "lzf" => vec![FilterDescription {
            id: FILTER_LZF,
            name: Some("lzf".into()),
            client_data: vec![
                hdf5_core::lzf::H5PY_FILTER_LZF_VERSION,
                hdf5_core::lzf::LZF_VERSION,
                0,
            ],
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
        "blosc" | "blosc_lz" | "blosc_blosclz" => {
            vec![make_blosc(FILTER_BLOSC, BloscCname::BloscLz)]
        }
        "blosc_lz4" => vec![make_blosc(FILTER_BLOSC, BloscCname::Lz4)],
        "blosc_lz4hc" => vec![make_blosc(FILTER_BLOSC, BloscCname::Lz4Hc)],
        "blosc_zlib" => vec![make_blosc(FILTER_BLOSC, BloscCname::Zlib)],
        "blosc_zstd" => vec![make_blosc(FILTER_BLOSC, BloscCname::Zstd)],
        "blosc2" | "blosc2_lz" | "blosc2_blosclz" => {
            vec![make_blosc(FILTER_BLOSC2, BloscCname::BloscLz)]
        }
        "blosc2_lz4" => vec![make_blosc(FILTER_BLOSC2, BloscCname::Lz4)],
        "blosc2_lz4hc" => vec![make_blosc(FILTER_BLOSC2, BloscCname::Lz4Hc)],
        "blosc2_zlib" => vec![make_blosc(FILTER_BLOSC2, BloscCname::Zlib)],
        "blosc2_zstd" => vec![make_blosc(FILTER_BLOSC2, BloscCname::Zstd)],
        "scaleoffset" | "nbit" => {
            return Err(OpsError::InvalidOption(format!(
                "{key} filter requires datatype and chunk shape; use resolve_var_filters"
            )));
        }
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
            return Err(OpsError::InvalidOption(format!(
                "{} requires datatype and chunk shape; use resolve_var_filters",
                format_filter_id(FILTER_ZFP)
            )));
        }
        "sz" | "fcidecomp" => {
            let fid = if key == "sz" {
                FILTER_SZ
            } else {
                FILTER_FCIDECOMP
            };
            return Err(OpsError::Unsupported(format!(
                "{} is not supported for writing",
                format_filter_id(fid)
            )));
        }
        "sz3" => {
            return Err(OpsError::InvalidOption(format!(
                "{} requires datatype and chunk shape; use resolve_var_filters",
                format_filter_id(FILTER_SZ3)
            )));
        }
        other if other.starts_with("zfp:") || other.starts_with("sz3:") => {
            return Err(OpsError::InvalidOption(format!(
                "{other} filter requires datatype and chunk shape; use resolve_var_filters"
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
    let has_udt = vars.iter().any(|spec| {
        matches!(
            spec.dtype,
            NcType::Compound { .. }
                | NcType::Enum { .. }
                | NcType::Opaque { .. }
                | NcType::Array { .. }
        )
    });
    if !has_udt {
        return write_encoding_via_unified_pipeline(path, dims, vars, global_attrs, format, atomic);
    }
    write_encoding_with_udt_builder(path, dims, vars, global_attrs, format, atomic)
}

fn write_encoding_via_unified_pipeline(
    path: &Path,
    dims: &[(String, u64, bool)],
    vars: &[VariableWriteSpec],
    global_attrs: &[NcAttribute],
    format: NcWriteFormat,
    atomic: bool,
) -> Result<()> {
    use crate::write_api::{
        write_dataset_refs_ext, VarEncodingOptions, WriteDatasetMode, WriteDatasetOptions,
        WriteVarRef,
    };

    let dim_sizes: BTreeMap<&str, u64> = dims.iter().map(|(n, s, _)| (n.as_str(), *s)).collect();
    let plain_dims: Vec<(String, u64)> = dims.iter().map(|(n, s, _)| (n.clone(), *s)).collect();
    let unlimited_dims = dims
        .iter()
        .filter(|(_, _, is_u)| *is_u)
        .map(|(n, _, _)| n.clone())
        .collect();
    let mut shapes = Vec::with_capacity(vars.len());
    let mut fill_values = Vec::with_capacity(vars.len());
    let mut var_encodings = BTreeMap::new();
    for spec in vars {
        let shape: Vec<u64> = spec
            .dims
            .iter()
            .map(|d| {
                dim_sizes.get(d.as_str()).copied().ok_or_else(|| {
                    OpsError::InvalidOption(format!(
                        "variable '{}' references undefined dimension '{d}'",
                        spec.name
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let elem_size = spec.dtype.size()?;
        let fill_value_le =
            crate::common::extract_fill_bytes_le(&spec.attrs, &spec.dtype, elem_size);
        shapes.push(shape);
        fill_values.push(fill_value_le);
        let comp_norm = spec
            .compression
            .as_deref()
            .map(|c| c.trim().to_ascii_lowercase());
        let complevel = match (spec.complevel, comp_norm.as_deref()) {
            (Some(lvl), _) => Some(lvl),
            (None, Some("zlib" | "deflate")) => Some(4),
            _ => None,
        };
        var_encodings.insert(
            spec.name.clone(),
            VarEncodingOptions {
                compression: spec.compression.clone(),
                complevel,
                blosc_shuffle: spec.blosc_shuffle,
                blocksize: spec.blocksize,
                quantize: None,
            },
        );
    }
    let write_refs: Vec<WriteVarRef<'_>> = vars
        .iter()
        .enumerate()
        .map(|(idx, spec)| WriteVarRef {
            name: &spec.name,
            dim_names: &spec.dims,
            dtype: &spec.dtype,
            shape: &shapes[idx],
            data_le: &spec.data_le,
            chunk_shape: spec.chunks.as_deref(),
            deflate_level: None,
            shuffle: spec.shuffle.unwrap_or(false),
            fletcher32: spec.fletcher32.unwrap_or(false),
            fill_value_le: fill_values[idx].as_deref(),
            attributes: &spec.attrs,
            packing: None,
        })
        .collect();
    let opts = WriteDatasetOptions {
        mode: WriteDatasetMode::Overwrite,
        format,
        unlimited_dims,
        append_dim: None,
        region: None,
        file_space: netcdf_writer::FileSpaceStrategy::Default,
        max_mem_bytes: None,
        global_attrs: global_attrs.to_vec(),
        atomic,
        var_encodings,
    };
    let _ = write_dataset_refs_ext(path, &plain_dims, &write_refs, &BTreeMap::new(), &opts)?;
    Ok(())
}

fn write_encoding_with_udt_builder(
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
        let has_compression = is_active_compression(spec.compression.as_deref());
        let has_filter =
            has_compression || spec.shuffle == Some(true) || spec.fletcher32 == Some(true);
        if has_filter && !is_nc4 {
            return Err(OpsError::IncompatibleFormat {
                target: format,
                reason: format!("compression filters require NETCDF4, got {format:?}"),
            });
        }
        if is_nc4 {
            let filters = resolve_var_filters(
                &spec.dtype,
                spec.chunks.as_deref(),
                None,
                VarFilterOptions {
                    compression: spec.compression.as_deref(),
                    complevel: spec.complevel,
                    shuffle: spec.shuffle.unwrap_or(false),
                    blosc_shuffle: spec.blosc_shuffle,
                    blocksize: spec.blocksize,
                    fletcher32: spec.fletcher32.unwrap_or(false),
                },
            )?;
            for f in filters {
                match f.id {
                    hdf5_core::FILTER_SHUFFLE => builder.set_variable_shuffle(var_id, true)?,
                    hdf5_core::FILTER_FLETCHER32 => {
                        builder.set_variable_fletcher32(var_id, true)?
                    }
                    FILTER_DEFLATE => {
                        let lvl = f.client_data.first().copied().unwrap_or(4) as u8;
                        builder.set_variable_deflate(
                            var_id,
                            Some(lvl),
                            spec.shuffle.unwrap_or(false),
                        )?;
                    }
                    _ => builder.add_variable_filter(var_id, f)?,
                }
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
