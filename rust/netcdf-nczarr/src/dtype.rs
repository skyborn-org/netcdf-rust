//! Zarr v2/v3, NCZarr, and `netcdf-core` data type and fill-value conversions.

use crate::error::{Error, Result};
use netcdf_core::{
    NcAttrValue, NcType, NC_FILL_BYTE, NC_FILL_CHAR, NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT,
    NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};
use serde_json::{json, Value};

/// Byte order of a Zarr numeric data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Endian {
    #[default]
    Little,
    Big,
    NotApplicable,
}

impl Endian {
    pub fn as_v3_str(self) -> &'static str {
        match self {
            Self::Little | Self::NotApplicable => "little",
            Self::Big => "big",
        }
    }

    pub fn from_v3_str(s: &str) -> Result<Self> {
        match s {
            "little" => Ok(Self::Little),
            "big" => Ok(Self::Big),
            other => Err(Error::InvalidMetadata(format!(
                "unsupported endianness '{other}'"
            ))),
        }
    }
}

/// Scalar/element data type shared by Zarr v2, Zarr v3, and NCZarr metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZarrDType {
    Bool,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float32,
    Float64,
    FixedBytes(usize),
    FixedString(usize),
    VLenString,
}

impl ZarrDType {
    /// Element size in bytes (for `VLenString`, returns pointer placeholder width 0).
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Bool | Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 => 4,
            Self::Int64 | Self::UInt64 | Self::Float64 => 8,
            Self::FixedBytes(n) => *n,
            Self::FixedString(n) => n.saturating_mul(4),
            Self::VLenString => 0,
        }
    }

    /// Parse a NumPy / Zarr v2 dtype descriptor such as `"<f4"`, `">i2"`, `"|u1"`, `"|S8"`.
    pub fn parse_v2(spec: &str) -> Result<(Self, Endian)> {
        let mut chars = spec.chars();
        let (endian, rest) = match chars.next() {
            Some('<') => (Endian::Little, &spec[1..]),
            Some('>') => (Endian::Big, &spec[1..]),
            Some('|') | Some('=') => (Endian::NotApplicable, &spec[1..]),
            _ => return Err(Error::UnsupportedType(format!("invalid v2 dtype '{spec}'"))),
        };
        let dtype = match rest {
            "b1" => Self::Bool,
            "i1" => Self::Int8,
            "u1" => Self::UInt8,
            "i2" => Self::Int16,
            "u2" => Self::UInt16,
            "i4" => Self::Int32,
            "u4" => Self::UInt32,
            "i8" => Self::Int64,
            "u8" => Self::UInt64,
            "f4" => Self::Float32,
            "f8" => Self::Float64,
            "O" => Self::VLenString,
            s if s.starts_with('S') => {
                let n: usize = s[1..].parse().map_err(|_| {
                    Error::UnsupportedType(format!("invalid fixed byte dtype '{spec}'"))
                })?;
                Self::FixedBytes(n)
            }
            s if s.starts_with('U') => {
                let n: usize = s[1..].parse().map_err(|_| {
                    Error::UnsupportedType(format!("invalid fixed string dtype '{spec}'"))
                })?;
                n.checked_mul(4).ok_or_else(|| {
                    Error::UnsupportedType(format!(
                        "fixed string dtype '{spec}' byte size overflows usize"
                    ))
                })?;
                Self::FixedString(n)
            }
            _ => {
                return Err(Error::UnsupportedType(format!(
                    "unsupported Zarr v2 dtype '{spec}'"
                )));
            }
        };
        Ok((dtype, endian))
    }

    /// Format as a NumPy / Zarr v2 dtype descriptor.
    pub fn to_v2_str(&self, endian: Endian) -> String {
        let prefix = match self {
            Self::Bool
            | Self::Int8
            | Self::UInt8
            | Self::FixedBytes(_)
            | Self::FixedString(_)
            | Self::VLenString => '|',
            _ => match endian {
                Endian::Big => '>',
                Endian::Little | Endian::NotApplicable => '<',
            },
        };
        match self {
            Self::Bool => format!("{prefix}b1"),
            Self::Int8 => format!("{prefix}i1"),
            Self::UInt8 => format!("{prefix}u1"),
            Self::Int16 => format!("{prefix}i2"),
            Self::UInt16 => format!("{prefix}u2"),
            Self::Int32 => format!("{prefix}i4"),
            Self::UInt32 => format!("{prefix}u4"),
            Self::Int64 => format!("{prefix}i8"),
            Self::UInt64 => format!("{prefix}u8"),
            Self::Float32 => format!("{prefix}f4"),
            Self::Float64 => format!("{prefix}f8"),
            Self::FixedBytes(n) => format!("{prefix}S{n}"),
            Self::FixedString(n) => format!("{prefix}U{n}"),
            Self::VLenString => "|O".to_string(),
        }
    }

    /// Parse a Zarr v3 `data_type` string.
    pub fn parse_v3(spec: &str) -> Result<Self> {
        match spec {
            "bool" => Ok(Self::Bool),
            "int8" => Ok(Self::Int8),
            "uint8" => Ok(Self::UInt8),
            "int16" => Ok(Self::Int16),
            "uint16" => Ok(Self::UInt16),
            "int32" => Ok(Self::Int32),
            "uint32" => Ok(Self::UInt32),
            "int64" => Ok(Self::Int64),
            "uint64" => Ok(Self::UInt64),
            "float32" => Ok(Self::Float32),
            "float64" => Ok(Self::Float64),
            "string" => Ok(Self::VLenString),
            other => Err(Error::UnsupportedType(format!(
                "unsupported Zarr v3 data_type '{other}'"
            ))),
        }
    }

    /// Format as a Zarr v3 `data_type` string.
    pub fn to_v3_str(&self) -> Result<&'static str> {
        match self {
            Self::Bool => Ok("bool"),
            Self::Int8 => Ok("int8"),
            Self::UInt8 => Ok("uint8"),
            Self::Int16 => Ok("int16"),
            Self::UInt16 => Ok("uint16"),
            Self::Int32 => Ok("int32"),
            Self::UInt32 => Ok("uint32"),
            Self::Int64 => Ok("int64"),
            Self::UInt64 => Ok("uint64"),
            Self::Float32 => Ok("float32"),
            Self::Float64 => Ok("float64"),
            Self::VLenString => Ok("string"),
            Self::FixedBytes(_) | Self::FixedString(_) => Err(Error::UnsupportedType(
                "fixed-length string/byte arrays require raw byte codec mapping in Zarr v3"
                    .to_string(),
            )),
        }
    }

    /// Convert to [`netcdf_core::NcType`].
    pub fn to_nc_type(&self) -> NcType {
        match self {
            Self::Bool | Self::UInt8 => NcType::UByte,
            Self::Int8 => NcType::Byte,
            Self::Int16 => NcType::Short,
            Self::UInt16 => NcType::UShort,
            Self::Int32 => NcType::Int,
            Self::UInt32 => NcType::UInt,
            Self::Int64 => NcType::Int64,
            Self::UInt64 => NcType::UInt64,
            Self::Float32 => NcType::Float,
            Self::Float64 => NcType::Double,
            Self::FixedBytes(1) => NcType::Char,
            Self::FixedBytes(_) | Self::FixedString(_) | Self::VLenString => NcType::String,
        }
    }

    /// Convert from [`netcdf_core::NcType`].
    pub fn from_nc_type(nc_type: &NcType) -> Result<Self> {
        match nc_type {
            NcType::Byte => Ok(Self::Int8),
            NcType::Char => Ok(Self::FixedBytes(1)),
            NcType::UByte => Ok(Self::UInt8),
            NcType::Short => Ok(Self::Int16),
            NcType::UShort => Ok(Self::UInt16),
            NcType::Int => Ok(Self::Int32),
            NcType::UInt => Ok(Self::UInt32),
            NcType::Int64 => Ok(Self::Int64),
            NcType::UInt64 => Ok(Self::UInt64),
            NcType::Float => Ok(Self::Float32),
            NcType::Double => Ok(Self::Float64),
            NcType::String => Ok(Self::VLenString),
            other => Err(Error::UnsupportedType(format!(
                "unsupported NetCDF type for NCZarr/Zarr: {other:?}"
            ))),
        }
    }

    /// Default NetCDF fill value encoded in little-endian bytes.
    pub fn default_nc_fill_bytes(&self) -> Vec<u8> {
        match self {
            Self::Bool => vec![0u8],
            Self::Int8 => NC_FILL_BYTE.to_le_bytes().to_vec(),
            Self::UInt8 => NC_FILL_UBYTE.to_le_bytes().to_vec(),
            Self::Int16 => NC_FILL_SHORT.to_le_bytes().to_vec(),
            Self::UInt16 => NC_FILL_USHORT.to_le_bytes().to_vec(),
            Self::Int32 => NC_FILL_INT.to_le_bytes().to_vec(),
            Self::UInt32 => NC_FILL_UINT.to_le_bytes().to_vec(),
            Self::Int64 => NC_FILL_INT64.to_le_bytes().to_vec(),
            Self::UInt64 => NC_FILL_UINT64.to_le_bytes().to_vec(),
            Self::Float32 => NC_FILL_FLOAT.to_le_bytes().to_vec(),
            Self::Float64 => NC_FILL_DOUBLE.to_le_bytes().to_vec(),
            Self::FixedBytes(1) => vec![NC_FILL_CHAR],
            Self::FixedBytes(n) => vec![0u8; *n],
            Self::FixedString(n) => vec![0u8; n.saturating_mul(4)],
            Self::VLenString => Vec::new(),
        }
    }

    /// Decode a JSON `fill_value` (Zarr v2 or v3) into native-endian element bytes.
    pub fn decode_fill_value(&self, val: &Value) -> Result<Vec<u8>> {
        if val.is_null() {
            return Ok(vec![0u8; self.byte_size()]);
        }
        match self {
            Self::Bool => {
                let b = val.as_bool().ok_or_else(|| {
                    Error::InvalidMetadata(format!("invalid bool fill_value: {val}"))
                })?;
                Ok(vec![u8::from(b)])
            }
            Self::Int8 => Ok(require_i_fill::<i8>(val, "int8")?.to_le_bytes().to_vec()),
            Self::UInt8 => Ok(require_u_fill::<u8>(val, "uint8")?.to_le_bytes().to_vec()),
            Self::Int16 => Ok(require_i_fill::<i16>(val, "int16")?.to_le_bytes().to_vec()),
            Self::UInt16 => Ok(require_u_fill::<u16>(val, "uint16")?.to_le_bytes().to_vec()),
            Self::Int32 => Ok(require_i_fill::<i32>(val, "int32")?.to_le_bytes().to_vec()),
            Self::UInt32 => Ok(require_u_fill::<u32>(val, "uint32")?.to_le_bytes().to_vec()),
            Self::Int64 => Ok(require_i_fill::<i64>(val, "int64")?.to_le_bytes().to_vec()),
            Self::UInt64 => Ok(require_u_fill::<u64>(val, "uint64")?.to_le_bytes().to_vec()),
            Self::Float32 => {
                let f = json_to_f32(val)?;
                Ok(f.to_le_bytes().to_vec())
            }
            Self::Float64 => {
                let f = json_to_f64(val)?;
                Ok(f.to_le_bytes().to_vec())
            }
            Self::FixedBytes(n) => {
                let s = val.as_str().ok_or_else(|| {
                    Error::InvalidMetadata(format!("invalid fixed-bytes fill_value: {val}"))
                })?;
                let mut out = vec![0u8; *n];
                let bytes = s.as_bytes();
                let copy = bytes.len().min(*n);
                out[..copy].copy_from_slice(&bytes[..copy]);
                Ok(out)
            }
            Self::FixedString(n) => {
                let s = val.as_str().ok_or_else(|| {
                    Error::InvalidMetadata(format!("invalid fixed-string fill_value: {val}"))
                })?;
                let byte_len = n.checked_mul(4).ok_or_else(|| {
                    Error::InvalidMetadata("fixed-string fill_value byte size overflow".into())
                })?;
                let mut out = vec![0u8; byte_len];
                for (i, ch) in s.chars().take(*n).enumerate() {
                    let off = i * 4;
                    out[off..off + 4].copy_from_slice(&(ch as u32).to_le_bytes());
                }
                Ok(out)
            }
            Self::VLenString => {
                if !val.is_string() {
                    return Err(Error::InvalidMetadata(format!(
                        "invalid string fill_value: {val}"
                    )));
                }
                Ok(Vec::new())
            }
        }
    }

    /// Encode a native-endian fill value buffer into JSON.
    pub fn encode_fill_value(&self, raw: &[u8]) -> Value {
        if raw.len() != self.byte_size() && !matches!(self, Self::VLenString) {
            return Value::Null;
        }
        match self {
            Self::Bool => Value::Bool(raw.first().copied().unwrap_or(0) != 0),
            Self::Int8 => json!(i8::from_le_bytes([raw[0]])),
            Self::UInt8 => json!(raw[0]),
            Self::Int16 => json!(i16::from_le_bytes([raw[0], raw[1]])),
            Self::UInt16 => json!(u16::from_le_bytes([raw[0], raw[1]])),
            Self::Int32 => json!(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
            Self::UInt32 => json!(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
            Self::Int64 => json!(i64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]
            ])),
            Self::UInt64 => json!(u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]
            ])),
            Self::Float32 => {
                let v = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                encode_f64_json(f64::from(v))
            }
            Self::Float64 => {
                let v = f64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]);
                encode_f64_json(v)
            }
            Self::FixedBytes(_) => Value::String(
                String::from_utf8_lossy(raw)
                    .trim_end_matches('\0')
                    .to_string(),
            ),
            Self::FixedString(_) => {
                let decoded: String = raw
                    .chunks_exact(4)
                    .map(|c| {
                        let code = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER)
                    })
                    .collect();
                Value::String(decoded.trim_end_matches('\0').to_string())
            }
            Self::VLenString => Value::String(String::new()),
        }
    }
}

fn require_i_fill<T: TryFrom<i64>>(val: &Value, label: &str) -> Result<T> {
    let v = json_to_i64(val)
        .ok_or_else(|| Error::InvalidMetadata(format!("invalid {label} fill_value: {val}")))?;
    T::try_from(v)
        .map_err(|_| Error::InvalidMetadata(format!("{label} fill_value {v} out of range")))
}

fn require_u_fill<T: TryFrom<u64>>(val: &Value, label: &str) -> Result<T> {
    let v = json_to_u64(val)
        .ok_or_else(|| Error::InvalidMetadata(format!("invalid {label} fill_value: {val}")))?;
    T::try_from(v)
        .map_err(|_| Error::InvalidMetadata(format!("{label} fill_value {v} out of range")))
}

fn json_to_i64(val: &Value) -> Option<i64> {
    val.as_i64()
        .or_else(|| val.as_u64().and_then(|u| i64::try_from(u).ok()))
}

fn json_to_u64(val: &Value) -> Option<u64> {
    val.as_u64()
        .or_else(|| val.as_i64().and_then(|i| u64::try_from(i).ok()))
}

fn parse_special_float_str(s: &str) -> Option<f64> {
    match s {
        "NaN" | "nan" => Some(f64::NAN),
        "Infinity" | "+Infinity" | "inf" => Some(f64::INFINITY),
        "-Infinity" | "-inf" => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

fn json_to_f32(val: &Value) -> Result<f32> {
    if let Some(u) = val.as_u64() {
        return Ok(u as f32);
    }
    if let Some(i) = val.as_i64() {
        return Ok(i as f32);
    }
    if let Some(f) = val.as_f64() {
        return Ok(f as f32);
    }
    if let Some(s) = val.as_str() {
        if let Some(special) = parse_special_float_str(s) {
            return Ok(special as f32);
        }
        return s
            .parse::<f32>()
            .map_err(|_| Error::InvalidMetadata(format!("invalid float fill_value '{s}'")));
    }
    Err(Error::InvalidMetadata(format!(
        "invalid float fill_value: {val}"
    )))
}

fn json_to_f64(val: &Value) -> Result<f64> {
    if let Some(f) = val.as_f64() {
        return Ok(f);
    }
    if let Some(s) = val.as_str() {
        if let Some(special) = parse_special_float_str(s) {
            return Ok(special);
        }
        return s
            .parse::<f64>()
            .map_err(|_| Error::InvalidMetadata(format!("invalid float fill_value '{s}'")));
    }
    Err(Error::InvalidMetadata(format!(
        "invalid float fill_value: {val}"
    )))
}

fn encode_f64_json(v: f64) -> Value {
    if v.is_nan() {
        Value::String("NaN".to_string())
    } else if v.is_infinite() {
        Value::String(if v.is_sign_positive() {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        })
    } else {
        json!(v)
    }
}

fn is_numeric_type_hint(type_hint: Option<&str>) -> bool {
    matches!(
        type_hint,
        Some(
            "<i1"
                | ">i1"
                | "|i1"
                | "<u1"
                | ">u1"
                | "|u1"
                | "<i2"
                | ">i2"
                | "<u2"
                | ">u2"
                | "<i4"
                | ">i4"
                | "<u4"
                | ">u4"
                | "<i8"
                | ">i8"
                | "<u8"
                | ">u8"
                | "<f4"
                | ">f4"
                | "<f8"
                | ">f8"
        )
    )
}

/// Convert a JSON attribute value (with optional NCZarr `_nczarr_attr.types` hint) into [`NcAttrValue`].
pub fn json_to_nc_attr(val: &Value, type_hint: Option<&str>) -> NcAttrValue {
    let is_float_hint = matches!(type_hint, Some("<f4" | ">f4" | "<f8" | ">f8"));
    if let Some(s) = val.as_str() {
        if is_float_hint && parse_special_float_str(s).is_some() {
            return numeric_slice_to_nc_attr(std::slice::from_ref(val), type_hint);
        }
        return NcAttrValue::Chars(s.to_string());
    }
    if let Some(arr) = val.as_array() {
        if arr.is_empty() {
            return if is_numeric_type_hint(type_hint) {
                numeric_slice_to_nc_attr(arr, type_hint)
            } else {
                NcAttrValue::Strings(Vec::new())
            };
        }
        if arr.iter().all(Value::is_string) {
            if is_float_hint
                && arr
                    .iter()
                    .all(|v| v.as_str().and_then(parse_special_float_str).is_some())
            {
                return numeric_slice_to_nc_attr(arr, type_hint);
            }
            return NcAttrValue::Strings(
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect(),
            );
        }
        return numeric_slice_to_nc_attr(arr, type_hint);
    }
    if val.is_number() {
        return numeric_slice_to_nc_attr(std::slice::from_ref(val), type_hint);
    }
    if let Some(b) = val.as_bool() {
        return NcAttrValue::UBytes(vec![u8::from(b)]);
    }
    NcAttrValue::Chars(val.to_string())
}

fn numeric_slice_to_nc_attr(vals: &[Value], type_hint: Option<&str>) -> NcAttrValue {
    match type_hint {
        Some("<i1") | Some(">i1") | Some("|i1") => NcAttrValue::Bytes(
            vals.iter()
                .filter_map(json_to_i64)
                .map(|x| x as i8)
                .collect(),
        ),
        Some("<u1") | Some(">u1") | Some("|u1") => NcAttrValue::UBytes(
            vals.iter()
                .filter_map(json_to_u64)
                .map(|x| x as u8)
                .collect(),
        ),
        Some("<i2") | Some(">i2") => NcAttrValue::Shorts(
            vals.iter()
                .filter_map(json_to_i64)
                .map(|x| x as i16)
                .collect(),
        ),
        Some("<u2") | Some(">u2") => NcAttrValue::UShorts(
            vals.iter()
                .filter_map(json_to_u64)
                .map(|x| x as u16)
                .collect(),
        ),
        Some("<i4") | Some(">i4") => NcAttrValue::Ints(
            vals.iter()
                .filter_map(json_to_i64)
                .map(|x| x as i32)
                .collect(),
        ),
        Some("<u4") | Some(">u4") => NcAttrValue::UInts(
            vals.iter()
                .filter_map(json_to_u64)
                .map(|x| x as u32)
                .collect(),
        ),
        Some("<i8") | Some(">i8") => {
            NcAttrValue::Int64s(vals.iter().filter_map(json_to_i64).collect())
        }
        Some("<u8") | Some(">u8") => {
            NcAttrValue::UInt64s(vals.iter().filter_map(json_to_u64).collect())
        }
        Some("<f4") | Some(">f4") => {
            NcAttrValue::Floats(vals.iter().filter_map(|v| json_to_f32(v).ok()).collect())
        }
        Some("<f8") | Some(">f8") => {
            NcAttrValue::Doubles(vals.iter().filter_map(|v| json_to_f64(v).ok()).collect())
        }
        _ => {
            if vals.iter().all(|v| v.is_i64() || v.is_u64()) {
                if vals.iter().all(|v| v.as_i64().is_some()) {
                    NcAttrValue::Int64s(vals.iter().filter_map(json_to_i64).collect())
                } else if vals.iter().all(|v| json_to_u64(v).is_some()) {
                    NcAttrValue::UInt64s(vals.iter().filter_map(json_to_u64).collect())
                } else {
                    NcAttrValue::Doubles(vals.iter().filter_map(|v| json_to_f64(v).ok()).collect())
                }
            } else {
                NcAttrValue::Doubles(vals.iter().filter_map(|v| json_to_f64(v).ok()).collect())
            }
        }
    }
}

/// Convert an [`NcAttrValue`] into a JSON value and its NCZarr `_nczarr_attr.types` tag.
pub fn nc_attr_to_json(val: &NcAttrValue) -> (Value, &'static str) {
    fn scalar_or_array<T: serde::Serialize>(items: &[T]) -> Value {
        if items.len() == 1 {
            json!(items[0])
        } else {
            json!(items)
        }
    }

    match val {
        NcAttrValue::Bytes(v) => (scalar_or_array(v), "<i1"),
        NcAttrValue::UBytes(v) => (scalar_or_array(v), "<u1"),
        NcAttrValue::Chars(s) => (Value::String(s.clone()), ">S1"),
        NcAttrValue::Shorts(v) => (scalar_or_array(v), "<i2"),
        NcAttrValue::UShorts(v) => (scalar_or_array(v), "<u2"),
        NcAttrValue::Ints(v) => (scalar_or_array(v), "<i4"),
        NcAttrValue::UInts(v) => (scalar_or_array(v), "<u4"),
        NcAttrValue::Int64s(v) => (scalar_or_array(v), "<i8"),
        NcAttrValue::UInt64s(v) => (scalar_or_array(v), "<u8"),
        NcAttrValue::Floats(v) => {
            let j: Vec<Value> = v.iter().map(|&x| encode_f64_json(f64::from(x))).collect();
            (scalar_or_array(&j), "<f4")
        }
        NcAttrValue::Doubles(v) => {
            let j: Vec<Value> = v.iter().map(|&x| encode_f64_json(x)).collect();
            (scalar_or_array(&j), "<f8")
        }
        NcAttrValue::Strings(v) => (
            Value::Array(v.iter().map(|s| Value::String(s.clone())).collect()),
            "|S128",
        ),
        NcAttrValue::UserDefined { .. } => (Value::Null, "|J0"),
    }
}
