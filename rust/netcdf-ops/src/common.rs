//! Shared geometry, type-mapping, fill-value, and atomic-write helpers.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hdf5_core::{
    ByteOrder, CompoundField, Datatype, EnumMember, StringEncoding, StringPadding, StringSize,
    VarLenKind,
};
use hdf5_writer::AttributeBuilder as H5AttrBuilder;
use netcdf_core::{
    NcAttrValue, NcAttribute, NcFormat, NcGroup, NcType, NC_FILL_BYTE, NC_FILL_CHAR,
    NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE,
    NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};
use netcdf_writer::{NcWriteFormat, StreamingNcSchema, StreamingNetcdfWriter, VariableId};

use crate::{OpsError, Result};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Generate a collision-free sibling temporary file path inside `dir`.
pub(crate) fn unique_temp_path(dir: &Path, prefix: &str, suffix: &str) -> PathBuf {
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

    let file = File::create(&tmp_path)?;
    let mut writer = BufWriter::new(file);
    let result = f(&mut writer)?;
    writer.flush()?;
    let inner = writer
        .into_inner()
        .map_err(|e| OpsError::Io(e.into_error()))?;
    inner.sync_all()?;
    drop(inner);

    fs::rename(&tmp_path, target)?;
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
    }
}

/// Return the canonical format label string.
pub(crate) const fn format_label(fmt: NcFormat) -> &'static str {
    match fmt {
        NcFormat::Classic => "NETCDF3_CLASSIC",
        NcFormat::Offset64 => "NETCDF3_64BIT_OFFSET",
        NcFormat::Cdf5 => "NETCDF3_64BIT_DATA",
        NcFormat::Nc4 => "NETCDF4",
        NcFormat::Nc4Classic => "NETCDF4_CLASSIC",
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
        NcWriteFormat::Cdf5 => matches!(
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
        NcWriteFormat::Classic
        | NcWriteFormat::Offset64
        | NcWriteFormat::AutoClassic
        | NcWriteFormat::Nc4Classic => matches!(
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
        NcWriteFormat::Cdf5 => !matches!(
            value,
            NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. }
        ),
        NcWriteFormat::Classic
        | NcWriteFormat::Offset64
        | NcWriteFormat::AutoClassic
        | NcWriteFormat::Nc4Classic => matches!(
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
        && name_attr
            .is_some_and(|n| n.starts_with("This is a netCDF dimension but not a netCDF variable."))
}

/// Convert a NetCDF datatype to its little-endian HDF5 representation.
pub(crate) fn nc_type_to_h5(dtype: &NcType) -> Result<Datatype> {
    let le = ByteOrder::LittleEndian;
    Ok(match dtype {
        NcType::Byte => Datatype::FixedPoint {
            size: 1,
            signed: true,
            byte_order: le,
        },
        NcType::UByte => Datatype::FixedPoint {
            size: 1,
            signed: false,
            byte_order: le,
        },
        NcType::Char => Datatype::String {
            size: StringSize::Fixed(1),
            encoding: StringEncoding::Ascii,
            padding: StringPadding::NullPad,
        },
        NcType::Short => Datatype::FixedPoint {
            size: 2,
            signed: true,
            byte_order: le,
        },
        NcType::UShort => Datatype::FixedPoint {
            size: 2,
            signed: false,
            byte_order: le,
        },
        NcType::Int => Datatype::FixedPoint {
            size: 4,
            signed: true,
            byte_order: le,
        },
        NcType::UInt => Datatype::FixedPoint {
            size: 4,
            signed: false,
            byte_order: le,
        },
        NcType::Int64 => Datatype::FixedPoint {
            size: 8,
            signed: true,
            byte_order: le,
        },
        NcType::UInt64 => Datatype::FixedPoint {
            size: 8,
            signed: false,
            byte_order: le,
        },
        NcType::Float => Datatype::FloatingPoint {
            size: 4,
            byte_order: le,
        },
        NcType::Double => Datatype::FloatingPoint {
            size: 8,
            byte_order: le,
        },
        NcType::String => Datatype::VarLen {
            base: Box::new(Datatype::FixedPoint {
                size: 1,
                signed: false,
                byte_order: le,
            }),
            kind: VarLenKind::String,
            encoding: StringEncoding::Utf8,
            padding: StringPadding::NullTerminate,
        },
        NcType::Opaque { size, .. } => Datatype::Opaque {
            size: *size,
            tag: String::new(),
        },
        NcType::Enum { base, members, .. } => Datatype::Enum {
            base: Box::new(nc_type_to_h5(base)?),
            members: members
                .iter()
                .map(|m| {
                    let bytes = match m.value {
                        netcdf_core::NcIntegerValue::I8(v) => vec![v as u8],
                        netcdf_core::NcIntegerValue::U8(v) => vec![v],
                        netcdf_core::NcIntegerValue::I16(v) => v.to_le_bytes().to_vec(),
                        netcdf_core::NcIntegerValue::U16(v) => v.to_le_bytes().to_vec(),
                        netcdf_core::NcIntegerValue::I32(v) => v.to_le_bytes().to_vec(),
                        netcdf_core::NcIntegerValue::U32(v) => v.to_le_bytes().to_vec(),
                        netcdf_core::NcIntegerValue::I64(v) => v.to_le_bytes().to_vec(),
                        netcdf_core::NcIntegerValue::U64(v) => v.to_le_bytes().to_vec(),
                    };
                    EnumMember {
                        name: m.name.clone(),
                        value: bytes,
                    }
                })
                .collect(),
        },
        NcType::Compound { size, fields, .. } => Datatype::Compound {
            size: *size,
            fields: fields
                .iter()
                .map(|f| {
                    let byte_offset = u32::try_from(f.offset).map_err(|_| {
                        OpsError::Unsupported(format!(
                            "compound field '{}' offset exceeds u32",
                            f.name
                        ))
                    })?;
                    Ok(CompoundField {
                        name: f.name.clone(),
                        byte_offset,
                        datatype: nc_type_to_h5(&f.dtype)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        },
        NcType::Array { base, dims } => Datatype::Array {
            base: Box::new(nc_type_to_h5(base)?),
            dims: dims.clone(),
        },
        NcType::VLen { base, .. } => Datatype::VarLen {
            base: Box::new(nc_type_to_h5(base)?),
            kind: VarLenKind::Sequence,
            encoding: StringEncoding::Ascii,
            padding: StringPadding::NullPad,
        },
    })
}

/// Convert a NetCDF attribute value to an HDF5 [`H5AttrBuilder`].
pub(crate) fn nc_attr_to_h5(attr: &NcAttribute) -> Result<H5AttrBuilder> {
    let name = attr.name.as_str();
    let built = match &attr.value {
        NcAttrValue::Chars(s) => H5AttrBuilder::fixed_string(name, s),
        NcAttrValue::Bytes(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::UBytes(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::Shorts(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::UShorts(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::Ints(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::UInts(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::Int64s(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::UInt64s(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::Floats(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::Doubles(v) => H5AttrBuilder::vector(name, v)?,
        NcAttrValue::Strings(v) => H5AttrBuilder::vlen_strings(name, v)?,
        NcAttrValue::UserDefined { dtype, values } => {
            return Err(OpsError::Unsupported(format!(
                "user-defined attribute '{name}' ({dtype:?}, {} item(s)) cannot be copied directly",
                values.len()
            )));
        }
    };
    Ok(built)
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

/// Extract an explicit `_FillValue` as little-endian bytes if present and sized to `elem_size`.
pub(crate) fn extract_fill_bytes_le(
    attrs: &[NcAttribute],
    dtype: &NcType,
    elem_size: usize,
) -> Option<Vec<u8>> {
    let attr = attrs.iter().find(|a| a.name == "_FillValue")?;
    let bytes = match (&attr.value, dtype) {
        (NcAttrValue::Bytes(v), NcType::Byte) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::UBytes(v), NcType::UByte) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::Chars(s), NcType::Char) => s.as_bytes().first().map(|x| vec![*x]),
        (NcAttrValue::Shorts(v), NcType::Short) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::UShorts(v), NcType::UShort) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::Ints(v), NcType::Int) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::UInts(v), NcType::UInt) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::Int64s(v), NcType::Int64) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::UInt64s(v), NcType::UInt64) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::Floats(v), NcType::Float) => v.first().map(|x| x.to_le_bytes().to_vec()),
        (NcAttrValue::Doubles(v), NcType::Double) => v.first().map(|x| x.to_le_bytes().to_vec()),
        _ => None,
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
    match (&attr.value, dtype) {
        (NcAttrValue::Bytes(v), NcType::Byte) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::UBytes(v), NcType::UByte) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::Shorts(v), NcType::Short) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::UShorts(v), NcType::UShort) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::Ints(v), NcType::Int) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::UInts(v), NcType::UInt) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::Int64s(v), NcType::Int64) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::UInt64s(v), NcType::UInt64) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::Floats(v), NcType::Float) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        (NcAttrValue::Doubles(v), NcType::Double) if !v.is_empty() => {
            schema.set_variable_fill_value(var_id, v[0])?;
        }
        _ => {}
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

/// Write a native little-endian slab of runtime [`NcType`] into a [`StreamingNetcdfWriter`].
pub(crate) fn classic_write_slab_bytes<W: Write + std::io::Seek>(
    writer: &mut StreamingNetcdfWriter<W>,
    var_id: VariableId,
    dtype: &NcType,
    origin: &[u64],
    shape: &[u64],
    le_bytes: &[u8],
) -> Result<()> {
    macro_rules! dispatch {
        ($ty:ty, $from:ident) => {{
            let size = std::mem::size_of::<$ty>();
            if le_bytes.len() % size != 0 {
                return Err(OpsError::InvalidOption(format!(
                    "byte buffer length {} is not divisible by element size {size}",
                    le_bytes.len()
                )));
            }
            let vals: Vec<$ty> = le_bytes
                .chunks_exact(size)
                .map(|b| {
                    let arr: [u8; std::mem::size_of::<$ty>()] =
                        b.try_into().unwrap_or([0; std::mem::size_of::<$ty>()]);
                    <$ty>::$from(arr)
                })
                .collect();
            writer.write_slab(var_id, origin, shape, &vals)?;
        }};
    }
    match dtype {
        NcType::Byte => dispatch!(i8, from_le_bytes),
        NcType::UByte | NcType::Char => dispatch!(u8, from_le_bytes),
        NcType::Short => dispatch!(i16, from_le_bytes),
        NcType::UShort => dispatch!(u16, from_le_bytes),
        NcType::Int => dispatch!(i32, from_le_bytes),
        NcType::UInt => dispatch!(u32, from_le_bytes),
        NcType::Int64 => dispatch!(i64, from_le_bytes),
        NcType::UInt64 => dispatch!(u64, from_le_bytes),
        NcType::Float => dispatch!(f32, from_le_bytes),
        NcType::Double => dispatch!(f64, from_le_bytes),
        other => {
            return Err(OpsError::Unsupported(format!(
                "classic slab write with type {other:?} is unsupported"
            )));
        }
    }
    Ok(())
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

/// Row-major element strides for `shape`.
pub(crate) fn row_major_strides(shape: &[u64]) -> Result<Vec<u64>> {
    let mut strides = vec![1u64; shape.len()];
    let mut acc = 1u64;
    for d in (0..shape.len()).rev() {
        strides[d] = acc;
        acc = acc
            .checked_mul(shape[d])
            .ok_or_else(|| OpsError::InvalidOption("stride overflows u64".into()))?;
    }
    Ok(strides)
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
    if order.len() != rank {
        return Err(OpsError::InvalidOption(
            "transpose permutation rank does not match array rank".into(),
        ));
    }
    if rank <= 1 || order.iter().enumerate().all(|(i, &axis)| i == axis) {
        return Ok(src.to_vec());
    }
    let total_bytes = checked_bytes_usize(src_shape, elem_size)?;
    if src.len() != total_bytes {
        return Err(OpsError::InvalidOption(format!(
            "transpose input length mismatch: expected {total_bytes}, got {}",
            src.len()
        )));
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
            dst_idx = dst_idx.saturating_add(src_coords[d].saturating_mul(src_axis_dst_stride[d]));
        }
        let s_off = src_idx.saturating_mul(elem_size);
        let d_off = usize::try_from(dst_idx)
            .map_err(|_| OpsError::InvalidOption("destination index exceeds usize".into()))?
            .saturating_mul(elem_size);
        if let (Some(dst_slice), Some(src_slice)) = (
            dst.get_mut(d_off..d_off.saturating_add(elem_size)),
            src.get(s_off..s_off.saturating_add(elem_size)),
        ) {
            dst_slice.copy_from_slice(src_slice);
        }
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

/// Return the HDF5 dataset name (without leading slash, empty becomes `""`).
pub(crate) fn h5_path(path: &str) -> String {
    let p = path.trim_matches('/');
    format!("/{p}")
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

/// Extract a sub-box `[src_origin, src_origin + box_shape)` from `src` (`src_shape`).
pub(crate) fn extract_box(
    src: &[u8],
    src_shape: &[u64],
    src_origin: &[u64],
    box_shape: &[u64],
    elem_size: usize,
) -> Result<Vec<u8>> {
    let out_bytes = checked_bytes_usize(box_shape, elem_size)?;
    let mut out = vec![0u8; out_bytes];
    if out_bytes == 0 {
        return Ok(out);
    }
    let rank = src_shape.len();
    let last_len = usize::try_from(box_shape[rank - 1])
        .map_err(|_| OpsError::InvalidOption("row length exceeds usize".into()))?;
    let row_bytes = last_len.saturating_mul(elem_size);
    let src_strides = row_major_strides(src_shape)?;
    let dst_strides = row_major_strides(box_shape)?;
    let outer_dims = &box_shape[..rank - 1];
    let outer_count = usize::try_from(checked_product_u64(outer_dims)?)
        .map_err(|_| OpsError::InvalidOption("outer count exceeds usize".into()))?;
    let mut coords = vec![0u64; rank - 1];
    for _ in 0..outer_count {
        let mut s_elem = src_origin[rank - 1].saturating_mul(src_strides[rank - 1]);
        let mut d_elem = 0u64;
        for d in 0..(rank - 1) {
            s_elem = s_elem.saturating_add(
                src_origin[d]
                    .saturating_add(coords[d])
                    .saturating_mul(src_strides[d]),
            );
            d_elem = d_elem.saturating_add(coords[d].saturating_mul(dst_strides[d]));
        }
        let s_off = usize::try_from(s_elem)
            .map_err(|_| OpsError::InvalidOption("src offset exceeds usize".into()))?
            .saturating_mul(elem_size);
        let d_off = usize::try_from(d_elem)
            .map_err(|_| OpsError::InvalidOption("dst offset exceeds usize".into()))?
            .saturating_mul(elem_size);
        if let (Some(ds), Some(ss)) = (
            out.get_mut(d_off..d_off.saturating_add(row_bytes)),
            src.get(s_off..s_off.saturating_add(row_bytes)),
        ) {
            ds.copy_from_slice(ss);
        }
        let _ = increment_coords(&mut coords, outer_dims);
    }
    Ok(out)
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
