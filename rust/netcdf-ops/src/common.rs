//! Shared geometry, type-mapping, fill-value, and atomic-write helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hdf5_core::codec::FloatElemKind;
use hdf5_core::{
    ByteOrder, Datatype, FilterDescription, FILTER_BITSHUFFLE, FILTER_BLOSC, FILTER_BLOSC2,
    FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_LZF, FILTER_NBIT, FILTER_SCALEOFFSET, FILTER_SHUFFLE,
    FILTER_SZ3, FILTER_SZIP, FILTER_ZFP,
};
use hdf5_writer::AttributeBuilder as H5AttrBuilder;
use netcdf_core::{
    NcAttrValue, NcAttribute, NcFormat, NcGroup, NcType, NC_FILL_BYTE, NC_FILL_CHAR,
    NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE,
    NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};
use netcdf_writer::{
    chunking::{choose_chunk_shape, ChunkingConfig},
    NcWriteFormat, NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter, VariableId,
};

use crate::{OpsError, Result};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Compute a default NetCDF-4 chunk shape using `netcdf-writer`'s
/// `nc4_find_default_chunksizes2` balanced divisor policy.
pub(crate) fn choose_default_nc4_chunk_shape(
    shape: &[u64],
    is_unlimited: &[bool],
    elem_size: usize,
) -> Result<Vec<u64>> {
    let dim_names = vec![""; shape.len()];
    choose_chunk_shape(
        shape,
        is_unlimited,
        &dim_names,
        elem_size,
        &ChunkingConfig::default(),
    )
    .map_err(|e| OpsError::InvalidOption(e.to_string()))
}

/// Generate a collision-free sibling temporary file path inside `dir`.
pub fn unique_temp_path(dir: &Path, prefix: &str, suffix: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    dir.join(format!(".{prefix}_{pid}_{seq}{suffix}"))
}

/// Write `target` via a same-directory temporary file and atomic rename.
///
/// The temporary file is removed on any failure or early return so partial
/// outputs never replace an existing destination.
pub(crate) fn atomic_write_file<T, F>(target: &Path, f: F) -> Result<T>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<T>,
{
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let stem = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let tmp_path = unique_temp_path(parent, stem, ".tmp");

    struct CleanupGuard<'a> {
        path: &'a Path,
        committed: bool,
    }
    impl Drop for CleanupGuard<'_> {
        fn drop(&mut self) {
            if !self.committed {
                let _ = fs::remove_file(self.path);
            }
        }
    }

    let mut guard = CleanupGuard {
        path: &tmp_path,
        committed: false,
    };

    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp_path)?;
    let mut writer = BufWriter::new(file);
    let result = f(&mut writer)?;
    writer.flush()?;
    let inner = writer
        .into_inner()
        .map_err(|e| OpsError::Io(e.into_error()))?;
    inner.sync_all()?;
    drop(inner);

    netcdf_writer::replace_file_with_retry(
        &tmp_path,
        target,
        netcdf_writer::AtomicReplacePolicy::default(),
    )?;
    guard.committed = true;
    Ok(result)
}

/// Map a reader [`NcFormat`] to the matching writer [`NcWriteFormat`].
pub(crate) const fn nc_format_to_write(fmt: NcFormat) -> NcWriteFormat {
    match fmt {
        NcFormat::Classic => NcWriteFormat::Classic,
        NcFormat::Offset64 => NcWriteFormat::Offset64,
        NcFormat::Cdf5 => NcWriteFormat::Cdf5,
        NcFormat::Nc4 => NcWriteFormat::Nc4,
        NcFormat::Nc4Classic => NcWriteFormat::Nc4Classic,
        NcFormat::Hdf4 => NcWriteFormat::Nc4,
    }
}

/// Return the NCO/`nccopy`-canonical format label string (distinct from
/// `netcdf_reader::diff`'s shorthand `"CLASSIC"`/`"64BIT_OFFSET"` labels).
pub(crate) const fn format_label(fmt: NcFormat) -> &'static str {
    match fmt {
        NcFormat::Classic => "NETCDF3_CLASSIC",
        NcFormat::Offset64 => "NETCDF3_64BIT_OFFSET",
        NcFormat::Cdf5 => "NETCDF3_64BIT_DATA",
        NcFormat::Nc4 => "NETCDF4",
        NcFormat::Nc4Classic => "NETCDF4_CLASSIC",
        NcFormat::Hdf4 => "HDF4",
    }
}

/// Return `true` when `fmt` is an HDF5-backed NetCDF-4 container.
pub(crate) const fn is_nc4_write_format(fmt: NcWriteFormat) -> bool {
    matches!(fmt, NcWriteFormat::Nc4 | NcWriteFormat::Nc4Classic)
}

/// Return `true` when `fmt` is a Classic CDF-1/2/5 format.
pub(crate) const fn is_classic_format(fmt: NcFormat) -> bool {
    matches!(fmt, NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5)
}

/// Parse a user-supplied format/kind string (`nccopy -k` aliases included).
pub fn parse_write_format(raw: &str) -> Result<NcWriteFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "classic" | "cdf1" | "cdf-1" | "netcdf3" | "netcdf3_classic" | "1" => {
            Ok(NcWriteFormat::Classic)
        }
        "offset64"
        | "64-bit offset"
        | "64-bit-offset"
        | "cdf2"
        | "cdf-2"
        | "netcdf3_64bit_offset"
        | "2" => Ok(NcWriteFormat::Offset64),
        "cdf5" | "cdf-5" | "64-bit data" | "64-bit-data" | "netcdf3_64bit_data" | "5" => {
            Ok(NcWriteFormat::Cdf5)
        }
        "nc4" | "netcdf4" | "netcdf-4" | "hdf5" | "3" => Ok(NcWriteFormat::Nc4),
        "nc4_classic"
        | "nc4classic"
        | "netcdf4_classic"
        | "netcdf-4 classic model"
        | "netcdf-4-classic"
        | "4" => Ok(NcWriteFormat::Nc4Classic),
        "auto" | "auto_classic" => Ok(NcWriteFormat::AutoClassic),
        other => Err(OpsError::InvalidOption(format!(
            "unknown NetCDF format kind '{other}'"
        ))),
    }
}

/// Check whether `dtype` is representable in the target classic/classic-model format.
pub(crate) fn validate_dtype_for_format(dtype: &NcType, target: NcWriteFormat) -> Result<()> {
    let ok = match target {
        NcWriteFormat::Nc4 => true,
        NcWriteFormat::Cdf5 | NcWriteFormat::AutoClassic => matches!(
            dtype,
            NcType::Byte
                | NcType::UByte
                | NcType::Char
                | NcType::Short
                | NcType::UShort
                | NcType::Int
                | NcType::UInt
                | NcType::Int64
                | NcType::UInt64
                | NcType::Float
                | NcType::Double
        ),
        NcWriteFormat::Classic | NcWriteFormat::Offset64 | NcWriteFormat::Nc4Classic => matches!(
            dtype,
            NcType::Byte
                | NcType::Char
                | NcType::Short
                | NcType::Int
                | NcType::Float
                | NcType::Double
        ),
    };
    if ok {
        Ok(())
    } else {
        Err(OpsError::IncompatibleFormat {
            target,
            reason: format!("datatype {dtype:?} cannot be represented in {target:?}"),
        })
    }
}

/// Validate a full attribute value against the target format.
pub(crate) fn validate_attr_for_format(
    name: &str,
    value: &NcAttrValue,
    target: NcWriteFormat,
) -> Result<()> {
    let ok = match target {
        NcWriteFormat::Nc4 => true,
        NcWriteFormat::Cdf5 | NcWriteFormat::AutoClassic => !matches!(
            value,
            NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. }
        ),
        NcWriteFormat::Classic | NcWriteFormat::Offset64 | NcWriteFormat::Nc4Classic => matches!(
            value,
            NcAttrValue::Chars(_)
                | NcAttrValue::Bytes(_)
                | NcAttrValue::Shorts(_)
                | NcAttrValue::Ints(_)
                | NcAttrValue::Floats(_)
                | NcAttrValue::Doubles(_)
        ),
    };
    if ok {
        Ok(())
    } else {
        Err(OpsError::IncompatibleFormat {
            target,
            reason: format!("attribute '{name}' value cannot be represented in {target:?}"),
        })
    }
}

/// Return `true` when `name` looks like an HDF5 hidden NetCDF-4 dimension scale.
pub(crate) fn is_hidden_dim_scale_attr(class_attr: Option<&str>, name_attr: Option<&str>) -> bool {
    class_attr == Some("DIMENSION_SCALE")
        && name_attr.is_some_and(netcdf_reader::nc4::is_dimension_without_variable_name)
}

/// Resolve a logical NetCDF variable path (`"lat"` or `"g/lat"`) to its
/// backing HDF5 dataset, transparently mapping `_nc4_non_coord_` datasets and
/// rejecting hidden dimension-only scales.
pub(crate) fn resolve_h5_dataset(
    h5: &hdf5_reader::Hdf5File,
    rel_path: &str,
) -> Result<hdf5_reader::Dataset> {
    Ok(netcdf_reader::nc4::resolve_hdf5_dataset_in(h5, rel_path)?.1)
}

/// Variable schema descriptor used to resolve [`NcWriteFormat::AutoClassic`]
/// against `netcdf-writer`'s exact classic layout rules without buffering data.
pub(crate) struct ClassicFormatVar<'a> {
    pub(crate) path: &'a str,
    pub(crate) dtype: &'a NcType,
    pub(crate) dim_names: &'a [String],
    pub(crate) attributes: &'a [NcAttribute],
}

#[derive(Default)]
struct NullSeekWriter {
    pos: u64,
    len: u64,
}

impl Write for NullSeekWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let len = u64::try_from(buf.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "write length overflow")
        })?;
        self.pos = self.pos.saturating_add(len);
        self.len = self.len.max(self.pos);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for NullSeekWriter {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let next = match pos {
            SeekFrom::Start(p) => i128::from(p),
            SeekFrom::Current(d) => i128::from(self.pos) + i128::from(d),
            SeekFrom::End(d) => i128::from(self.len) + i128::from(d),
        };
        if next < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek before start",
            ));
        }
        self.pos = u64::try_from(next).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek offset overflow")
        })?;
        Ok(self.pos)
    }
}

/// Resolve a [`NcWriteFormat`] to the exact concrete [`NcFormat`] emitted by
/// `netcdf-writer`.
pub(crate) fn resolve_target_nc_format(
    target: NcWriteFormat,
    dims: &[(String, u64, bool)],
    root_attrs: &[NcAttribute],
    vars: &[ClassicFormatVar<'_>],
) -> Result<NcFormat> {
    match target {
        NcWriteFormat::Classic => Ok(NcFormat::Classic),
        NcWriteFormat::Offset64 => Ok(NcFormat::Offset64),
        NcWriteFormat::Cdf5 => Ok(NcFormat::Cdf5),
        NcWriteFormat::Nc4 => Ok(NcFormat::Nc4),
        NcWriteFormat::Nc4Classic => Ok(NcFormat::Nc4Classic),
        NcWriteFormat::AutoClassic => {
            let mut schema = StreamingNcSchema::new();
            let _ = schema.set_fill_off();
            let mut dim_ids = BTreeMap::new();
            for (name, size, is_unlim) in dims {
                let id = if *is_unlim {
                    schema.add_unlimited_dimension(name)?
                } else {
                    schema.add_dimension(name, *size)?
                };
                dim_ids.insert(name.as_str(), id);
            }
            for attr in root_attrs {
                let _ = schema.add_attribute(&attr.name, attr.value.clone());
            }
            for v in vars {
                let vdims: Vec<_> = v
                    .dim_names
                    .iter()
                    .map(|d| {
                        dim_ids.get(d.as_str()).copied().ok_or_else(|| {
                            OpsError::SchemaMismatch(format!(
                                "dimension '{d}' referenced by '{}' missing from output schema",
                                v.path
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let vid = schema_add_variable(&mut schema, v.path, v.dtype, &vdims)?;
                apply_classic_fill_attr(&mut schema, vid, v.attributes, v.dtype)?;
                for attr in v.attributes {
                    if attr.name != "_FillValue" {
                        let _ = schema.add_variable_attribute(vid, &attr.name, attr.value.clone());
                    }
                }
            }
            let has_large_unlim_dim = dims
                .iter()
                .any(|(_, size, is_unlim)| *is_unlim && *size > u64::from(u32::MAX));
            let probe_format = if has_large_unlim_dim {
                NcWriteFormat::Cdf5
            } else {
                target
            };
            let writer = StreamingNetcdfWriter::create(
                NullSeekWriter::default(),
                schema,
                NcWriteOptions {
                    format: probe_format,
                },
            )?;
            Ok(writer.format())
        }
    }
}

/// Convert a NetCDF datatype to its little-endian HDF5 representation (reusing `netcdf-writer`).
pub(crate) fn nc_type_to_h5(dtype: &NcType) -> Result<Datatype> {
    Ok(netcdf_writer::nc_type_to_hdf5(dtype)?)
}

/// Convert a NetCDF attribute value to an HDF5 [`H5AttrBuilder`] (reusing `netcdf-writer`).
pub(crate) fn nc_attr_to_h5(attr: &NcAttribute) -> Result<H5AttrBuilder> {
    Ok(netcdf_writer::nc_attr_to_hdf5(attr)?)
}

/// Return `true` only when every numeric leaf of `dt` is encoded little-endian
/// (or endian-agnostic), making little-endian raw chunk passthrough lossless.
pub(crate) fn is_little_endian_datatype(dt: &Datatype) -> bool {
    match dt {
        Datatype::FixedPoint { size: 1, .. } => true,
        Datatype::FixedPoint { byte_order, .. }
        | Datatype::FloatingPoint { byte_order, .. }
        | Datatype::BFloat16 { byte_order }
        | Datatype::Complex { byte_order, .. } => *byte_order == ByteOrder::LittleEndian,
        Datatype::String { .. } | Datatype::Opaque { .. } | Datatype::Reference { .. } => true,
        Datatype::Array { base, .. } | Datatype::Enum { base, .. } => {
            is_little_endian_datatype(base)
        }
        Datatype::VarLen { base, .. } => is_little_endian_datatype(base),
        Datatype::Compound { fields, .. } => fields
            .iter()
            .all(|f| is_little_endian_datatype(&f.datatype)),
        _ => false,
    }
}

/// Validate that every extent in `chunk_shape` is strictly positive.
pub(crate) fn check_chunk_nonzero(chunk_shape: &[u64], context: &str) -> Result<()> {
    if chunk_shape.contains(&0) {
        return Err(OpsError::InvalidOption(format!(
            "zero chunk extent is invalid for {context}: {chunk_shape:?}"
        )));
    }
    Ok(())
}

/// Build an HDF5 filter pipeline in canonical `shuffle -> deflate -> <other> -> fletcher32`
/// order, validating `deflate_level <= 9` and preserving non-standard codecs (e.g. Zstd/Bzip2).
pub(crate) fn build_canonical_filters(
    base: &[FilterDescription],
    deflate_level: Option<u8>,
    shuffle: Option<bool>,
    fletcher32: Option<bool>,
    elem_size: usize,
) -> Result<Vec<FilterDescription>> {
    if let Some(level) = deflate_level {
        if level > 9 {
            return Err(OpsError::InvalidOption(format!(
                "deflate level {level} exceeds valid range 0..=9"
            )));
        }
    }
    if deflate_level.is_none() && shuffle.is_none() && fletcher32.is_none() {
        return Ok(base.to_vec());
    }
    let had_shuffle = base.iter().any(|f| f.id == FILTER_SHUFFLE);
    let had_fletcher = base.iter().any(|f| f.id == FILTER_FLETCHER32);
    let had_deflate = base
        .iter()
        .find(|f| f.id == FILTER_DEFLATE)
        .and_then(|f| f.client_data.first().copied());
    let others: Vec<FilterDescription> = base
        .iter()
        .filter(|f| !matches!(f.id, FILTER_SHUFFLE | FILTER_DEFLATE | FILTER_FLETCHER32))
        .cloned()
        .collect();

    let use_shuffle = shuffle.unwrap_or(had_shuffle);
    let use_fletcher = fletcher32.unwrap_or(had_fletcher);
    let deflate = match deflate_level {
        Some(0) => None,
        Some(lvl) => Some(u32::from(lvl)),
        None => had_deflate,
    };

    let mut out = Vec::with_capacity(others.len().saturating_add(3));
    if use_shuffle {
        out.push(FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![u32::try_from(elem_size.max(1)).unwrap_or(1)],
        });
    }
    if let Some(level) = deflate {
        out.push(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![level],
        });
    }
    out.extend(others);
    if use_fletcher {
        out.push(FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        });
    }
    Ok(out)
}

pub(crate) fn filters_embed_chunk_dims(filters: &[FilterDescription]) -> bool {
    filters
        .iter()
        .any(|f| matches!(f.id, FILTER_ZFP | FILTER_SZ3))
}

fn chunk_dims_u32(cs: &[u64], codec: &str) -> Result<Vec<u32>> {
    let mut dims = Vec::with_capacity(cs.len());
    for &d in cs {
        let d_u32 = u32::try_from(d).map_err(|_| {
            OpsError::InvalidOption(format!("{codec} chunk dimension {d} exceeds u32::MAX"))
        })?;
        dims.push(d_u32);
    }
    Ok(dims)
}

/// Clamp a chunk shape to fixed (non-unlimited) dimension extents.
///
/// When any fixed dimension has size `0`, returns `None` for unfiltered
/// datasets so they fall back to contiguous 0-byte layout, or preserves `cs`
/// for filtered datasets so `StreamingDatasetDef::validate` rejects invalid
/// filtered 0-length fixed dimensions.
pub(crate) fn clamp_chunk_shape_to_fixed(
    cs: &[u64],
    shape: &[u64],
    is_unlimited: &[bool],
    has_filters: bool,
) -> Option<Vec<u64>> {
    if cs.len() != shape.len() || cs.len() != is_unlimited.len() {
        return Some(cs.to_vec());
    }
    if shape
        .iter()
        .zip(is_unlimited)
        .any(|(&s, &unlim)| !unlim && s == 0)
    {
        return if has_filters { Some(cs.to_vec()) } else { None };
    }
    Some(
        cs.iter()
            .zip(shape)
            .zip(is_unlimited)
            .map(|((&c, &s), &unlim)| if unlim { c } else { c.clamp(1, s) })
            .collect(),
    )
}

fn refresh_chunk_bound_filter(
    f: &FilterDescription,
    cs: &[u64],
    chunk_elems: u64,
    chunk_bytes: u64,
) -> Result<FilterDescription> {
    let mut refreshed = f.clone();
    match f.id {
        FILTER_LZF => {
            if refreshed.client_data.len() >= 3 {
                refreshed.client_data[2] = 0;
            }
            refreshed.client_data =
                hdf5_core::lzf::normalize_cd_values(&refreshed.client_data, chunk_bytes)
                    .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
        }
        FILTER_ZFP => {
            let (cfg, kind, _old_dims) = hdf5_core::zfp::ZfpConfig::from_cd_values(&f.client_data)
                .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
            let dims_u32 = chunk_dims_u32(cs, "ZFP")?;
            refreshed.client_data = cfg
                .to_cd_values(kind, &dims_u32)
                .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
        }
        FILTER_SZ3 => {
            let (cfg, kind, _old_dims) = hdf5_core::sz3::Sz3Config::from_cd_values(&f.client_data)
                .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
            let dims_u32 = chunk_dims_u32(cs, "SZ3")?;
            refreshed.client_data = cfg
                .to_cd_values(kind, &dims_u32)
                .map_err(|e| OpsError::InvalidOption(e.to_string()))?;
        }
        FILTER_NBIT | FILTER_SCALEOFFSET => {
            if refreshed.client_data.len() >= 3 {
                let count = u32::try_from(chunk_elems).map_err(|_| {
                    OpsError::InvalidOption(format!(
                        "packed filter chunk element count {chunk_elems} exceeds u32::MAX"
                    ))
                })?;
                refreshed.client_data[2] = count;
            }
        }
        FILTER_SZIP => {
            if refreshed.client_data.len() == 4 {
                if let Some(&last_chunk) = cs.last() {
                    let ppb = refreshed.client_data[1].max(1);
                    let scanline = u32::try_from(last_chunk)
                        .unwrap_or(ppb.saturating_mul(4096))
                        .clamp(ppb, ppb.saturating_mul(4096));
                    refreshed.client_data[3] = scanline;
                }
            }
        }
        _ => {}
    }
    Ok(refreshed)
}

/// Recompute chunk-geometry-dependent filter `client_data` for `chunk_shape`.
pub(crate) fn refresh_filters_for_chunk_shape(
    filters: &[FilterDescription],
    chunk_shape: Option<&[u64]>,
    elem_size: usize,
) -> Result<Vec<FilterDescription>> {
    let Some(cs) = chunk_shape else {
        return Ok(filters.to_vec());
    };
    if cs.is_empty() {
        return Ok(filters.to_vec());
    }
    let chunk_elems = netcdf_core::checked_shape_elements(cs, "chunk element count")?;
    let chunk_bytes = chunk_elems
        .checked_mul(u64::try_from(elem_size.max(1)).unwrap_or(1))
        .unwrap_or(0);

    let mut out = Vec::with_capacity(filters.len());
    for f in filters {
        out.push(refresh_chunk_bound_filter(f, cs, chunk_elems, chunk_bytes)?);
    }
    Ok(out)
}

/// Adapt an HDF5 filter pipeline for a target NetCDF datatype (such as widened
/// `NcType::Double`) and target `chunk_shape`, refreshing dtype-/chunk-bound
/// codec parameters or stripping codecs that cannot safely convert across dtypes.
pub(crate) fn adapt_filters_for_dtype_and_chunk(
    filters: &[FilterDescription],
    src_dtype: &NcType,
    dst_dtype: &NcType,
    chunk_shape: Option<&[u64]>,
) -> Result<Vec<FilterDescription>> {
    let Some(cs) = chunk_shape else {
        return Ok(Vec::new());
    };
    if cs.is_empty() {
        return Ok(Vec::new());
    }
    let dst_elem_size = dst_dtype.size().unwrap_or(1);
    let dst_elem_u32 = u32::try_from(dst_elem_size.max(1)).unwrap_or(1);
    let widened = src_dtype != dst_dtype;
    let chunk_elems = netcdf_core::checked_shape_elements(cs, "chunk element count")?;
    let chunk_bytes = chunk_elems
        .checked_mul(u64::try_from(dst_elem_size.max(1)).unwrap_or(1))
        .unwrap_or(0);
    let target_float_kind = match dst_dtype {
        NcType::Float => Some(FloatElemKind::F32),
        NcType::Double => Some(FloatElemKind::F64),
        _ => None,
    };

    let mut out = Vec::with_capacity(filters.len());
    for f in filters {
        match f.id {
            FILTER_SHUFFLE => {
                let mut refreshed = f.clone();
                refreshed.client_data = vec![dst_elem_u32];
                out.push(refreshed);
            }
            FILTER_ZFP => {
                let Some(kind) = target_float_kind else {
                    continue;
                };
                if let (Ok((cfg, _, _)), Ok(dims_u32)) = (
                    hdf5_core::zfp::ZfpConfig::from_cd_values(&f.client_data),
                    chunk_dims_u32(cs, "ZFP"),
                ) {
                    if let Ok(cd) = cfg.to_cd_values(kind, &dims_u32) {
                        let mut refreshed = f.clone();
                        refreshed.client_data = cd;
                        out.push(refreshed);
                    }
                }
            }
            FILTER_SZ3 => {
                let Some(kind) = target_float_kind else {
                    continue;
                };
                if let (Ok((cfg, _, _)), Ok(dims_u32)) = (
                    hdf5_core::sz3::Sz3Config::from_cd_values(&f.client_data),
                    chunk_dims_u32(cs, "SZ3"),
                ) {
                    if let Ok(cd) = cfg.to_cd_values(kind, &dims_u32) {
                        let mut refreshed = f.clone();
                        refreshed.client_data = cd;
                        out.push(refreshed);
                    }
                }
            }
            FILTER_BLOSC | FILTER_BLOSC2 => {
                let mut refreshed = f.clone();
                if widened {
                    if refreshed.client_data.len() < 7 {
                        refreshed.client_data.resize(7, 0);
                    }
                    refreshed.client_data[2] = dst_elem_u32;
                    refreshed.client_data[3] = u32::try_from(chunk_bytes).unwrap_or(0);
                }
                out.push(refreshed);
            }
            FILTER_BITSHUFFLE => {
                let mut refreshed = f.clone();
                if widened {
                    if refreshed.client_data.len() < 5 {
                        refreshed.client_data.resize(5, 0);
                    }
                    refreshed.client_data[2] = dst_elem_u32;
                    refreshed.client_data[3] = 0;
                }
                out.push(refreshed);
            }
            FILTER_NBIT | FILTER_SCALEOFFSET | FILTER_SZIP => {
                if !widened {
                    out.push(refresh_chunk_bound_filter(f, cs, chunk_elems, chunk_bytes)?);
                }
            }
            _ => {
                out.push(refresh_chunk_bound_filter(f, cs, chunk_elems, chunk_bytes)?);
            }
        }
    }
    Ok(out)
}

/// Return the native little-endian default fill bytes for `dtype`.
pub(crate) fn default_fill_bytes_le(dtype: &NcType) -> Option<Vec<u8>> {
    match dtype {
        NcType::Byte => Some(NC_FILL_BYTE.to_le_bytes().to_vec()),
        NcType::UByte => Some(NC_FILL_UBYTE.to_le_bytes().to_vec()),
        NcType::Char => Some(NC_FILL_CHAR.to_le_bytes().to_vec()),
        NcType::Short => Some(NC_FILL_SHORT.to_le_bytes().to_vec()),
        NcType::UShort => Some(NC_FILL_USHORT.to_le_bytes().to_vec()),
        NcType::Int => Some(NC_FILL_INT.to_le_bytes().to_vec()),
        NcType::UInt => Some(NC_FILL_UINT.to_le_bytes().to_vec()),
        NcType::Int64 => Some(NC_FILL_INT64.to_le_bytes().to_vec()),
        NcType::UInt64 => Some(NC_FILL_UINT64.to_le_bytes().to_vec()),
        NcType::Float => Some(NC_FILL_FLOAT.to_le_bytes().to_vec()),
        NcType::Double => Some(NC_FILL_DOUBLE.to_le_bytes().to_vec()),
        _ => None,
    }
}

macro_rules! match_numeric_fill {
    ($val:expr, $dtype:expr, $name:ident => $body:expr) => {
        match ($val, $dtype) {
            (NcAttrValue::Bytes($name), NcType::Byte) if !$name.is_empty() => Some($body),
            (NcAttrValue::UBytes($name), NcType::UByte) if !$name.is_empty() => Some($body),
            (NcAttrValue::Shorts($name), NcType::Short) if !$name.is_empty() => Some($body),
            (NcAttrValue::UShorts($name), NcType::UShort) if !$name.is_empty() => Some($body),
            (NcAttrValue::Ints($name), NcType::Int) if !$name.is_empty() => Some($body),
            (NcAttrValue::UInts($name), NcType::UInt) if !$name.is_empty() => Some($body),
            (NcAttrValue::Int64s($name), NcType::Int64) if !$name.is_empty() => Some($body),
            (NcAttrValue::UInt64s($name), NcType::UInt64) if !$name.is_empty() => Some($body),
            (NcAttrValue::Floats($name), NcType::Float) if !$name.is_empty() => Some($body),
            (NcAttrValue::Doubles($name), NcType::Double) if !$name.is_empty() => Some($body),
            _ => None,
        }
    };
}
pub(crate) use match_numeric_fill;

/// Extract an explicit `_FillValue` as little-endian bytes if present and sized to `elem_size`.
pub(crate) fn extract_fill_bytes_le(
    attrs: &[NcAttribute],
    dtype: &NcType,
    elem_size: usize,
) -> Option<Vec<u8>> {
    let attr = attrs.iter().find(|a| a.name == "_FillValue")?;
    let bytes = if let (NcAttrValue::Chars(s), NcType::Char) = (&attr.value, dtype) {
        s.as_bytes().first().map(|x| vec![*x])
    } else {
        match_numeric_fill!(&attr.value, dtype, v => v[0].to_le_bytes().to_vec())
    }?;
    (bytes.len() == elem_size).then_some(bytes)
}

/// Fill bytes suitable for recovery (explicit `_FillValue`, else `NaN` for float/double, else NC_FILL_*).
pub(crate) fn recovery_fill_bytes_le(
    attrs: &[NcAttribute],
    dtype: &NcType,
    elem_size: usize,
) -> Vec<u8> {
    if let Some(explicit) = extract_fill_bytes_le(attrs, dtype, elem_size) {
        return explicit;
    }
    match dtype {
        NcType::Float => f32::NAN.to_le_bytes().to_vec(),
        NcType::Double => f64::NAN.to_le_bytes().to_vec(),
        _ => default_fill_bytes_le(dtype).unwrap_or_else(|| vec![0u8; elem_size]),
    }
}

/// Compute a classic-format variable fill value using the declared `_FillValue` if valid.
pub(crate) fn apply_classic_fill_attr(
    schema: &mut StreamingNcSchema,
    var_id: VariableId,
    attrs: &[NcAttribute],
    dtype: &NcType,
) -> Result<()> {
    let Some(attr) = attrs.iter().find(|a| a.name == "_FillValue") else {
        return Ok(());
    };
    if let Some(res) =
        match_numeric_fill!(&attr.value, dtype, v => schema.set_variable_fill_value(var_id, v[0]))
    {
        res?;
    }
    Ok(())
}

/// Add a variable with a runtime [`NcType`] to a [`StreamingNcSchema`].
pub(crate) fn schema_add_variable(
    schema: &mut StreamingNcSchema,
    name: &str,
    dtype: &NcType,
    dims: &[netcdf_writer::DimensionId],
) -> Result<VariableId> {
    let id = match dtype {
        NcType::Byte => schema.add_variable::<i8>(name, dims)?,
        NcType::UByte => schema.add_variable::<u8>(name, dims)?,
        NcType::Char => schema.add_char_variable(name, dims)?,
        NcType::Short => schema.add_variable::<i16>(name, dims)?,
        NcType::UShort => schema.add_variable::<u16>(name, dims)?,
        NcType::Int => schema.add_variable::<i32>(name, dims)?,
        NcType::UInt => schema.add_variable::<u32>(name, dims)?,
        NcType::Int64 => schema.add_variable::<i64>(name, dims)?,
        NcType::UInt64 => schema.add_variable::<u64>(name, dims)?,
        NcType::Float => schema.add_variable::<f32>(name, dims)?,
        NcType::Double => schema.add_variable::<f64>(name, dims)?,
        other => {
            return Err(OpsError::Unsupported(format!(
                "classic schema variable '{name}' with type {other:?} is unsupported"
            )));
        }
    };
    Ok(id)
}

/// Set a runtime-typed fill value from native little-endian bytes on any
/// builder exposing `set_variable_fill_value<T: NcFillValueType>`.
macro_rules! set_fill_value_from_le {
    ($target:expr, $vid:expr, $dtype:expr, $bytes:expr) => {
        match $dtype {
            NcType::Byte if $bytes.len() == 1 => {
                $target.set_variable_fill_value($vid, $bytes[0] as i8)?;
            }
            NcType::UByte | NcType::Char if $bytes.len() == 1 => {
                $target.set_variable_fill_value($vid, $bytes[0])?;
            }
            NcType::Short if $bytes.len() == 2 => {
                $target
                    .set_variable_fill_value($vid, i16::from_le_bytes([$bytes[0], $bytes[1]]))?;
            }
            NcType::UShort if $bytes.len() == 2 => {
                $target
                    .set_variable_fill_value($vid, u16::from_le_bytes([$bytes[0], $bytes[1]]))?;
            }
            NcType::Int if $bytes.len() == 4 => {
                $target.set_variable_fill_value(
                    $vid,
                    i32::from_le_bytes([$bytes[0], $bytes[1], $bytes[2], $bytes[3]]),
                )?;
            }
            NcType::UInt if $bytes.len() == 4 => {
                $target.set_variable_fill_value(
                    $vid,
                    u32::from_le_bytes([$bytes[0], $bytes[1], $bytes[2], $bytes[3]]),
                )?;
            }
            NcType::Float if $bytes.len() == 4 => {
                $target.set_variable_fill_value(
                    $vid,
                    f32::from_le_bytes([$bytes[0], $bytes[1], $bytes[2], $bytes[3]]),
                )?;
            }
            NcType::Double if $bytes.len() == 8 => {
                $target.set_variable_fill_value(
                    $vid,
                    f64::from_le_bytes([
                        $bytes[0], $bytes[1], $bytes[2], $bytes[3], $bytes[4], $bytes[5],
                        $bytes[6], $bytes[7],
                    ]),
                )?;
            }
            NcType::Int64 if $bytes.len() == 8 => {
                $target.set_variable_fill_value(
                    $vid,
                    i64::from_le_bytes([
                        $bytes[0], $bytes[1], $bytes[2], $bytes[3], $bytes[4], $bytes[5],
                        $bytes[6], $bytes[7],
                    ]),
                )?;
            }
            NcType::UInt64 if $bytes.len() == 8 => {
                $target.set_variable_fill_value(
                    $vid,
                    u64::from_le_bytes([
                        $bytes[0], $bytes[1], $bytes[2], $bytes[3], $bytes[4], $bytes[5],
                        $bytes[6], $bytes[7],
                    ]),
                )?;
            }
            _ => {
                return Err(OpsError::InvalidOption(format!(
                    "fill value byte length {} incompatible with dtype {:?}",
                    $bytes.len(),
                    $dtype
                )));
            }
        }
    };
}
pub(crate) use set_fill_value_from_le;

/// Write a single scalar (0-D) element from native little-endian bytes.
pub(crate) fn classic_write_scalar_bytes<W: Write + std::io::Seek>(
    writer: &mut StreamingNetcdfWriter<W>,
    var_id: VariableId,
    dtype: &NcType,
    le_bytes: &[u8],
) -> Result<()> {
    match dtype {
        NcType::Byte if le_bytes.len() == 1 => {
            writer.write_variable(var_id, &[le_bytes[0] as i8])?
        }
        NcType::UByte | NcType::Char if le_bytes.len() == 1 => {
            writer.write_variable(var_id, le_bytes)?
        }
        NcType::Short if le_bytes.len() == 2 => {
            writer.write_variable(var_id, &[i16::from_le_bytes([le_bytes[0], le_bytes[1]])])?
        }
        NcType::UShort if le_bytes.len() == 2 => {
            writer.write_variable(var_id, &[u16::from_le_bytes([le_bytes[0], le_bytes[1]])])?
        }
        NcType::Int if le_bytes.len() == 4 => writer.write_variable(
            var_id,
            &[i32::from_le_bytes([
                le_bytes[0],
                le_bytes[1],
                le_bytes[2],
                le_bytes[3],
            ])],
        )?,
        NcType::UInt if le_bytes.len() == 4 => writer.write_variable(
            var_id,
            &[u32::from_le_bytes([
                le_bytes[0],
                le_bytes[1],
                le_bytes[2],
                le_bytes[3],
            ])],
        )?,
        NcType::Float if le_bytes.len() == 4 => writer.write_variable(
            var_id,
            &[f32::from_le_bytes([
                le_bytes[0],
                le_bytes[1],
                le_bytes[2],
                le_bytes[3],
            ])],
        )?,
        NcType::Double if le_bytes.len() == 8 => writer.write_variable(
            var_id,
            &[f64::from_le_bytes([
                le_bytes[0],
                le_bytes[1],
                le_bytes[2],
                le_bytes[3],
                le_bytes[4],
                le_bytes[5],
                le_bytes[6],
                le_bytes[7],
            ])],
        )?,
        NcType::Int64 if le_bytes.len() == 8 => writer.write_variable(
            var_id,
            &[i64::from_le_bytes([
                le_bytes[0],
                le_bytes[1],
                le_bytes[2],
                le_bytes[3],
                le_bytes[4],
                le_bytes[5],
                le_bytes[6],
                le_bytes[7],
            ])],
        )?,
        NcType::UInt64 if le_bytes.len() == 8 => writer.write_variable(
            var_id,
            &[u64::from_le_bytes([
                le_bytes[0],
                le_bytes[1],
                le_bytes[2],
                le_bytes[3],
                le_bytes[4],
                le_bytes[5],
                le_bytes[6],
                le_bytes[7],
            ])],
        )?,
        _ => {
            return Err(OpsError::InvalidOption(format!(
                "scalar byte length {} incompatible with dtype {dtype:?}",
                le_bytes.len()
            )));
        }
    }
    Ok(())
}

/// Write a native little-endian slab of runtime [`NcType`] into a [`StreamingNetcdfWriter`].
pub(crate) fn classic_write_slab_bytes<W: Write + std::io::Seek>(
    writer: &mut StreamingNetcdfWriter<W>,
    var_id: VariableId,
    dtype: &NcType,
    origin: &[u64],
    shape: &[u64],
    le_bytes: &[u8],
) -> Result<()> {
    writer
        .write_slab_bytes(var_id, origin, shape, dtype, le_bytes)
        .map_err(OpsError::from)
}

/// Convert native little-endian bytes of a typed `ArrayD` read into a flat `Vec<u8>`.
pub(crate) fn read_var_slab_bytes_le(
    file: &netcdf_reader::NcFile,
    path: &str,
    dtype: &NcType,
    sel: &netcdf_core::NcSliceInfo,
) -> Result<Vec<u8>> {
    macro_rules! read_typed {
        ($ty:ty) => {{
            let arr = file.read_variable_slice::<$ty>(path, sel)?;
            let mut out = Vec::with_capacity(arr.len().saturating_mul(std::mem::size_of::<$ty>()));
            for &v in arr.iter() {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }};
    }
    match dtype {
        NcType::Byte => read_typed!(i8),
        NcType::UByte => read_typed!(u8),
        NcType::Char => {
            let arr = file.read_char_slice(path, sel)?;
            Ok(arr.into_raw_vec_and_offset().0)
        }
        NcType::Short => read_typed!(i16),
        NcType::UShort => read_typed!(u16),
        NcType::Int => read_typed!(i32),
        NcType::UInt => read_typed!(u32),
        NcType::Int64 => read_typed!(i64),
        NcType::UInt64 => read_typed!(u64),
        NcType::Float => read_typed!(f32),
        NcType::Double => read_typed!(f64),
        other => Err(OpsError::Unsupported(format!(
            "typed slice read for variable '{path}' with type {other:?} is unsupported"
        ))),
    }
}

/// Read an entire variable as native little-endian bytes.
pub(crate) fn read_var_all_bytes_le(
    file: &netcdf_reader::NcFile,
    path: &str,
    dtype: &NcType,
) -> Result<Vec<u8>> {
    let var = file.variable(path)?;
    let ndim = var.ndim();
    if ndim == 0 {
        let sel = netcdf_core::NcSliceInfo {
            selections: Vec::new(),
        };
        return read_var_slab_bytes_le(file, path, dtype, &sel);
    }
    let sel = netcdf_core::NcSliceInfo::all(ndim);
    read_var_slab_bytes_le(file, path, dtype, &sel)
}

/// Build an [`NcSliceInfo`] covering `[origin[d], origin[d] + count[d])` along every axis.
pub(crate) fn slice_for_box(origin: &[u64], count: &[u64]) -> Result<netcdf_core::NcSliceInfo> {
    let mut selections = Vec::with_capacity(origin.len());
    for (&o, &c) in origin.iter().zip(count) {
        let end = o
            .checked_add(c)
            .ok_or_else(|| OpsError::InvalidOption("slice end overflows u64".into()))?;
        selections.push(netcdf_core::NcSliceInfoElem::Slice {
            start: o,
            end,
            step: 1,
        });
    }
    Ok(netcdf_core::NcSliceInfo { selections })
}

/// Checked product of dimension extents as `u64` (reusing `netcdf-core`).
pub(crate) fn checked_product_u64(dims: &[u64]) -> Result<u64> {
    Ok(netcdf_core::checked_shape_elements(dims, "element count")?)
}

/// Checked byte length for `dims` with `elem_size` bytes per element (reusing `netcdf-core`).
pub(crate) fn checked_bytes_usize(dims: &[u64], elem_size: usize) -> Result<usize> {
    let elems = netcdf_core::checked_shape_elements(dims, "element count")?;
    let elem_u64 = u64::try_from(elem_size)
        .map_err(|_| OpsError::InvalidOption("element size exceeds u64".into()))?;
    let bytes = netcdf_core::checked_mul_u64(elems, elem_u64, "byte length")?;
    Ok(netcdf_core::checked_usize_from_u64(bytes, "byte length")?)
}

/// Row-major element strides for `shape` (reusing `netcdf-core`).
pub(crate) fn row_major_strides(shape: &[u64]) -> Result<Vec<u64>> {
    Ok(netcdf_core::row_major_strides(shape)?)
}

/// Validate that `order` is a permutation of `0..rank`.
pub(crate) fn validate_permutation(order: &[usize], rank: usize) -> Result<()> {
    if order.len() != rank {
        return Err(OpsError::InvalidOption(format!(
            "transpose order length {} does not match variable rank {rank}",
            order.len()
        )));
    }
    let mut seen = vec![false; rank];
    for &axis in order {
        if axis >= rank {
            return Err(OpsError::InvalidOption(format!(
                "transpose axis {axis} out of bounds for rank {rank}"
            )));
        }
        if seen[axis] {
            return Err(OpsError::InvalidOption(format!(
                "duplicate axis {axis} in transpose permutation"
            )));
        }
        seen[axis] = true;
    }
    Ok(())
}

/// Resolve `dim_name` starting from `norm_gp` and walking ancestor groups up to root.
pub(crate) fn resolve_dim_path_in_ancestors(
    norm_gp: &str,
    dim_name: &str,
    dim_names: &BTreeSet<String>,
) -> Option<String> {
    let mut cur = norm_gp.trim_matches('/');
    loop {
        let candidate = join_path(cur, dim_name);
        if dim_names.contains(&candidate) {
            return Some(candidate);
        }
        if cur.is_empty() {
            return None;
        }
        cur = match cur.rsplit_once('/') {
            Some((parent, _)) => parent,
            None => "",
        };
    }
}

/// Increment a row-major coordinate vector within `extents`, returning `false` at the end.
pub(crate) fn increment_coords(coords: &mut [u64], extents: &[u64]) -> bool {
    for d in (0..coords.len()).rev() {
        if let (Some(c), Some(&e)) = (coords.get_mut(d), extents.get(d)) {
            if c.saturating_add(1) < e {
                *c = c.saturating_add(1);
                for tail in coords.iter_mut().skip(d.saturating_add(1)) {
                    *tail = 0;
                }
                return true;
            }
        }
    }
    false
}

/// Permute `src` bytes from row-major `src_shape` into transposed order `order`.
pub(crate) fn transpose_bytes(
    src: &[u8],
    src_shape: &[u64],
    order: &[usize],
    elem_size: usize,
) -> Result<Vec<u8>> {
    let rank = src_shape.len();
    validate_permutation(order, rank)?;
    let total_bytes = checked_bytes_usize(src_shape, elem_size)?;
    if src.len() != total_bytes {
        return Err(OpsError::InvalidOption(format!(
            "transpose input length mismatch: expected {total_bytes}, got {}",
            src.len()
        )));
    }
    if rank <= 1 || order.iter().enumerate().all(|(i, &axis)| i == axis) {
        return Ok(src.to_vec());
    }
    let dst_shape: Vec<u64> = order.iter().map(|&axis| src_shape[axis]).collect();
    let dst_strides = row_major_strides(&dst_shape)?;
    let mut dst = vec![0u8; total_bytes];
    if total_bytes == 0 || elem_size == 0 {
        return Ok(dst);
    }

    // Map each source axis to its stride in destination coordinates.
    let mut src_axis_dst_stride = vec![0u64; rank];
    for (dst_axis, &src_axis) in order.iter().enumerate() {
        src_axis_dst_stride[src_axis] = dst_strides[dst_axis];
    }

    let total_elems = usize::try_from(checked_product_u64(src_shape)?)
        .map_err(|_| OpsError::InvalidOption("element count exceeds usize".into()))?;
    let mut src_coords = vec![0u64; rank];
    for src_idx in 0..total_elems {
        let mut dst_idx = 0u64;
        for d in 0..rank {
            let term = src_coords[d]
                .checked_mul(src_axis_dst_stride[d])
                .ok_or_else(|| OpsError::InvalidOption("transpose index overflows u64".into()))?;
            dst_idx = dst_idx
                .checked_add(term)
                .ok_or_else(|| OpsError::InvalidOption("transpose index overflows u64".into()))?;
        }
        let s_off = src_idx
            .checked_mul(elem_size)
            .ok_or_else(|| OpsError::InvalidOption("transpose source offset overflow".into()))?;
        let d_off = usize::try_from(dst_idx)
            .map_err(|_| OpsError::InvalidOption("destination index exceeds usize".into()))?
            .checked_mul(elem_size)
            .ok_or_else(|| OpsError::InvalidOption("transpose dest offset overflow".into()))?;
        let s_end = s_off
            .checked_add(elem_size)
            .ok_or_else(|| OpsError::InvalidOption("transpose source end overflow".into()))?;
        let d_end = d_off
            .checked_add(elem_size)
            .ok_or_else(|| OpsError::InvalidOption("transpose dest end overflow".into()))?;
        let src_slice = src.get(s_off..s_end).ok_or_else(|| {
            OpsError::InvalidOption("transpose source slice out of bounds".into())
        })?;
        let dst_slice = dst
            .get_mut(d_off..d_end)
            .ok_or_else(|| OpsError::InvalidOption("transpose dest slice out of bounds".into()))?;
        dst_slice.copy_from_slice(src_slice);
        let _ = increment_coords(&mut src_coords, src_shape);
    }
    Ok(dst)
}

/// Collect `(full_path, group)` pairs recursively from `root`.
pub(crate) fn collect_groups<'a>(
    root: &'a NcGroup,
    prefix: &str,
    out: &mut Vec<(String, &'a NcGroup)>,
) {
    let key = if prefix.is_empty() { "/" } else { prefix };
    out.push((key.to_string(), root));
    for child in &root.groups {
        let child_path = if prefix.is_empty() || prefix == "/" {
            format!("/{}", child.name.trim_matches('/'))
        } else {
            format!(
                "{}/{}",
                prefix.trim_end_matches('/'),
                child.name.trim_matches('/')
            )
        };
        collect_groups(child, &child_path, out);
    }
}

/// Normalize a variable/group path to omit leading/trailing slashes (empty for root).
pub(crate) fn normalize_rel_path(raw: &str) -> String {
    raw.trim_matches('/').to_string()
}

/// Join a group path and leaf name cleanly without duplicate slashes.
pub(crate) fn join_path(group_path: &str, leaf: &str) -> String {
    let gp = group_path.trim_matches('/');
    let lf = leaf.trim_matches('/');
    if gp.is_empty() {
        lf.to_string()
    } else {
        format!("{gp}/{lf}")
    }
}

/// Split a relative path into `(parent_group, leaf_name)`.
pub(crate) fn split_parent_leaf(path: &str) -> (&str, &str) {
    let trimmed = path.trim_matches('/');
    match trimmed.rsplit_once('/') {
        Some((parent, leaf)) => (parent, leaf),
        None => ("", trimmed),
    }
}

/// Return the basename of `path` as a UTF-8 string slice (empty if unavailable).
pub(crate) fn path_basename(path: &Path) -> &str {
    path.file_name().and_then(|s| s.to_str()).unwrap_or("")
}

/// Append a provenance entry to a `history` attribute list without mutating when disabled.
pub(crate) fn append_history_attr(attrs: &mut Vec<NcAttribute>, entry: &str) {
    if let Some(existing) = attrs.iter_mut().find(|a| a.name == "history") {
        let prev = existing.value.as_string().unwrap_or_default();
        let next = if prev.is_empty() {
            entry.to_string()
        } else {
            format!("{entry}\n{prev}")
        };
        existing.value = NcAttrValue::Chars(next);
    } else {
        attrs.push(NcAttribute {
            name: "history".to_string(),
            value: NcAttrValue::Chars(entry.to_string()),
        });
    }
}

/// Append `history_entry` (or `default_entry()`) to `attrs` when `append_history` is enabled.
pub(crate) fn maybe_append_history_attr<F>(
    attrs: &mut Vec<NcAttribute>,
    append_history: bool,
    history_entry: Option<&str>,
    default_entry: F,
) where
    F: FnOnce() -> String,
{
    if !append_history {
        return;
    }
    let entry = match history_entry {
        Some(custom) if !custom.is_empty() => custom.to_string(),
        _ => default_entry(),
    };
    append_history_attr(attrs, &entry);
}

/// Copy a variable's attributes while stripping HDF5-internal scale attributes managed by the sink.
pub(crate) fn copy_user_attrs(attrs: &[NcAttribute]) -> Vec<NcAttribute> {
    attrs
        .iter()
        .filter(|a| {
            !matches!(
                a.name.as_str(),
                "CLASS"
                    | "NAME"
                    | "DIMENSION_LIST"
                    | "REFERENCE_LIST"
                    | "_Netcdf4Dimid"
                    | "_Netcdf4Coordinates"
                    | "_NCProperties"
                    | "_nc3_strict"
            )
        })
        .cloned()
        .collect()
}

/// Check whether a variable is a coordinate variable matching its first/sole dimension name.
pub(crate) fn is_coord_var(var: &netcdf_core::NcVariable) -> bool {
    var.is_coordinate_variable()
}

/// Iterate over contiguous last-axis rows of `box_shape`, passing `(src_byte_off, dst_byte_off, row_bytes)`.
pub(crate) fn for_each_box_row<F>(
    src_shape: &[u64],
    src_origin: &[u64],
    dst_shape: &[u64],
    dst_origin: &[u64],
    box_shape: &[u64],
    elem_size: usize,
    mut f: F,
) -> Result<()>
where
    F: FnMut(u64, u64, usize) -> Result<()>,
{
    let rank = box_shape.len();
    if rank == 0 || box_shape.contains(&0) {
        return Ok(());
    }
    let elem_u64 = u64::try_from(elem_size)
        .map_err(|_| OpsError::InvalidOption("element size exceeds u64".into()))?;
    let last_len = usize::try_from(box_shape[rank - 1])
        .map_err(|_| OpsError::InvalidOption("row length exceeds usize".into()))?;
    let row_bytes = last_len
        .checked_mul(elem_size)
        .ok_or_else(|| OpsError::InvalidOption("row byte length overflows usize".into()))?;
    let src_strides = row_major_strides(src_shape)?;
    let dst_strides = row_major_strides(dst_shape)?;
    let outer_dims = &box_shape[..rank - 1];
    let outer_count = usize::try_from(checked_product_u64(outer_dims)?)
        .map_err(|_| OpsError::InvalidOption("outer count exceeds usize".into()))?;
    let mut coords = vec![0u64; rank - 1];
    for _ in 0..outer_count {
        let mut s_elem = src_origin[rank - 1].saturating_mul(src_strides[rank - 1]);
        let mut d_elem = dst_origin[rank - 1].saturating_mul(dst_strides[rank - 1]);
        for d in 0..(rank - 1) {
            s_elem = s_elem.saturating_add(
                src_origin[d]
                    .saturating_add(coords[d])
                    .saturating_mul(src_strides[d]),
            );
            d_elem = d_elem.saturating_add(
                dst_origin[d]
                    .saturating_add(coords[d])
                    .saturating_mul(dst_strides[d]),
            );
        }
        let s_off = s_elem
            .checked_mul(elem_u64)
            .ok_or_else(|| OpsError::InvalidOption("source byte offset overflows u64".into()))?;
        let d_off = d_elem
            .checked_mul(elem_u64)
            .ok_or_else(|| OpsError::InvalidOption("dest byte offset overflows u64".into()))?;
        f(s_off, d_off, row_bytes)?;
        let _ = increment_coords(&mut coords, outer_dims);
    }
    Ok(())
}

/// Fill a byte buffer with repetitions of `pattern`.
pub(crate) fn make_filled_buffer(byte_len: usize, pattern: &[u8]) -> Vec<u8> {
    if byte_len == 0 {
        return Vec::new();
    }
    if pattern.is_empty() {
        return vec![0u8; byte_len];
    }
    let mut buf = vec![0u8; byte_len];
    for chunk in buf.chunks_exact_mut(pattern.len()) {
        chunk.copy_from_slice(pattern);
    }
    let rem = byte_len % pattern.len();
    if rem > 0 {
        let start = byte_len - rem;
        buf[start..].copy_from_slice(&pattern[..rem]);
    }
    buf
}

/// Default upper bound on total raw chunk bytes read per manifest batch (16 MiB).
pub(crate) const DEFAULT_RAW_CHUNK_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Compute the effective byte budget for a manifest-backed raw chunk batch.
pub(crate) fn raw_chunk_batch_budget(max_mem_bytes: Option<u128>, max_read_bytes: usize) -> usize {
    let mut cap = DEFAULT_RAW_CHUNK_BATCH_BYTES.min(max_read_bytes);
    if let Some(mem) = max_mem_bytes {
        let mem_usize = usize::try_from(mem).unwrap_or(usize::MAX);
        cap = cap.min(mem_usize);
    }
    cap
}

/// Partition `chunks` into contiguous slices whose cumulative on-disk `length`
/// fits within the minimum of `max_mem_bytes`, `max_read_bytes`, and
/// [`DEFAULT_RAW_CHUNK_BATCH_BYTES`].
///
/// Always advances by at least one chunk so single chunks exceeding the budget
/// are still forwarded to `hdf5_reader` for `max_chunk_bytes` / `max_read_bytes`
/// enforcement.
pub(crate) fn for_each_manifest_chunk_batch<F>(
    chunks: &[hdf5_reader::ManifestChunk],
    max_mem_bytes: Option<u128>,
    max_read_bytes: usize,
    mut f: F,
) -> Result<()>
where
    F: FnMut(&[hdf5_reader::ManifestChunk]) -> Result<()>,
{
    let budget = raw_chunk_batch_budget(max_mem_bytes, max_read_bytes);
    let mut start = 0usize;
    while start < chunks.len() {
        let mut end = start;
        let mut acc = 0usize;
        while end < chunks.len() {
            let chunk_len = usize::try_from(chunks[end].length).unwrap_or(usize::MAX);
            let next_acc = acc.saturating_add(chunk_len);
            if end > start && next_acc > budget {
                break;
            }
            acc = next_acc;
            end += 1;
            if acc >= budget {
                break;
            }
        }
        f(&chunks[start..end])?;
        start = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_chunk_partitioning_respects_memory_and_read_limits() {
        let chunks: Vec<hdf5_reader::ManifestChunk> = [400u64, 500, 600, 2000, 300]
            .into_iter()
            .enumerate()
            .map(|(i, length)| hdf5_reader::ManifestChunk {
                chunk_coords: vec![i as u64],
                offsets: vec![(i as u64) * 10],
                offset: (i as u64) * 4096,
                length,
                filter_mask: 0,
            })
            .collect();

        let mut groups: Vec<Vec<u64>> = Vec::new();
        for_each_manifest_chunk_batch(&chunks, Some(1000), 4096, |slice| {
            groups.push(slice.iter().map(|c| c.length).collect());
            Ok(())
        })
        .unwrap();
        assert_eq!(
            groups,
            vec![vec![400, 500], vec![600], vec![2000], vec![300]]
        );

        let mut read_capped: Vec<Vec<u64>> = Vec::new();
        for_each_manifest_chunk_batch(&chunks, None, 950, |slice| {
            read_capped.push(slice.iter().map(|c| c.length).collect());
            Ok(())
        })
        .unwrap();
        assert_eq!(
            read_capped,
            vec![vec![400, 500], vec![600], vec![2000], vec![300]]
        );
    }

    #[test]
    fn resolve_target_nc_format_promotes_unlimited_dim_exceeding_u32_to_cdf5() {
        let big_unlim_dims = vec![
            ("time".to_string(), u64::from(u32::MAX) + 1, true),
            ("x".to_string(), 2, false),
        ];
        let small_unlim_dims = vec![("time".to_string(), 4, true), ("x".to_string(), 2, false)];
        let dim_names = vec!["time".to_string(), "x".to_string()];
        let vars = vec![ClassicFormatVar {
            path: "v",
            dtype: &NcType::Float,
            dim_names: &dim_names,
            attributes: &[],
        }];

        assert_eq!(
            resolve_target_nc_format(NcWriteFormat::AutoClassic, &big_unlim_dims, &[], &vars)
                .unwrap(),
            NcFormat::Cdf5
        );
        assert_eq!(
            resolve_target_nc_format(NcWriteFormat::AutoClassic, &small_unlim_dims, &[], &vars)
                .unwrap(),
            NcFormat::Classic
        );
    }
}
