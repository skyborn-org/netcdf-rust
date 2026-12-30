//! Shared NetCDF data model used by reader and writer crates.

pub mod byteswap;
pub mod json;

/// Compute row-major element strides for `shape`, checking for `u64` overflow.
pub fn row_major_strides(shape: &[u64]) -> Result<Vec<u64>> {
    if shape.is_empty() {
        return Ok(Vec::new());
    }
    let mut strides = vec![1u64; shape.len()];
    for dim in (0..shape.len() - 1).rev() {
        strides[dim] = checked_mul_u64(strides[dim + 1], shape[dim + 1], "row-major stride")?;
    }
    Ok(strides)
}

/// Advance a row-major coordinate vector `coords` within `shape`, returning `true`
/// if another coordinate exists or `false` when the odometer wraps back to zero.
pub fn advance_row_major_coords(coords: &mut [u64], shape: &[u64]) -> bool {
    for d in (0..coords.len()).rev() {
        coords[d] += 1;
        if coords[d] < shape[d] {
            return true;
        }
        coords[d] = 0;
    }
    false
}

/// Errors produced by shared NetCDF model helpers.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid data: {0}")]
    InvalidData(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// NetCDF file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcFormat {
    Classic,
    Offset64,
    Cdf5,
    Nc4,
    Nc4Classic,
    Hdf4,
}

impl std::fmt::Display for NcFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let label = match self {
            Self::Classic => "CLASSIC",
            Self::Offset64 => "OFFSET64",
            Self::Cdf5 => "CDF5",
            Self::Nc4 => "NETCDF4",
            Self::Nc4Classic => "NETCDF4_CLASSIC",
            Self::Hdf4 => "HDF4",
        };
        f.write_str(label)
    }
}

/// NetCDF-4 metadata reconstruction policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NcMetadataMode {
    #[default]
    Strict,
    Lossy,
}

/// Naming policy for synthesized dimensions on HDF5 datasets lacking `DIMENSION_LIST`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhonyDimsMode {
    /// Allocate `phony_dim_N` in dataset traversal order as needed.
    Access,
    /// Allocate `phony_dim_N` deterministically sorted by ascending dimension size per group.
    Sort,
}

impl PhonyDimsMode {
    /// Parse a phony-dimension policy string (`"access"` or `"sort"`).
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "access" => Ok(Self::Access),
            "sort" => Ok(Self::Sort),
            other => Err(Error::InvalidData(format!(
                "unsupported phony_dims mode '{other}'; expected 'access' or 'sort'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Access => "access",
            Self::Sort => "sort",
        }
    }
}

/// File-backed storage strategy used when opening NetCDF files from disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NcStorageMode {
    /// Safe default: positional file I/O (avoids `SIGBUS` on parallel filesystems).
    #[default]
    Auto,
    /// Positional file reads (`pread` / `seek_read`) without memory mapping.
    File,
    /// Read-only memory mapping; callers must ensure files are not truncated concurrently.
    Mmap,
    /// Positional file reads wrapped in a block cache (NetCDF-4 uses `BlockCacheStorage`).
    BlockCache,
}

impl NcStorageMode {
    /// Parse a storage mode string (`"auto"`, `"file"`, `"mmap"`, `"block_cache"`).
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "file" => Ok(Self::File),
            "mmap" => Ok(Self::Mmap),
            "block_cache" | "block-cache" | "blockcache" => Ok(Self::BlockCache),
            other => Err(Error::InvalidData(format!(
                "unsupported storage mode '{other}'; expected 'auto', 'file', 'mmap', or 'block_cache'"
            ))),
        }
    }
}

/// NetCDF classic type codes.
pub const NC_BYTE: u32 = 1;
pub const NC_CHAR: u32 = 2;
pub const NC_SHORT: u32 = 3;
pub const NC_INT: u32 = 4;
pub const NC_FLOAT: u32 = 5;
pub const NC_DOUBLE: u32 = 6;
pub const NC_UBYTE: u32 = 7;
pub const NC_USHORT: u32 = 8;
pub const NC_UINT: u32 = 9;
pub const NC_INT64: u32 = 10;
pub const NC_UINT64: u32 = 11;

/// Default fill value for NC_BYTE variables when prefilled data is needed.
pub const NC_FILL_BYTE: i8 = -127;
/// Default fill value for NC_CHAR variables when prefilled data is needed.
pub const NC_FILL_CHAR: u8 = 0;
/// Default fill value for NC_SHORT variables when prefilled data is needed.
pub const NC_FILL_SHORT: i16 = -32767;
/// Default fill value for NC_INT variables when prefilled data is needed.
pub const NC_FILL_INT: i32 = -2147483647;
/// Default fill value for NC_FLOAT variables when prefilled data is needed.
pub const NC_FILL_FLOAT: f32 = 9.969_21e36_f32;
/// Default fill value for NC_DOUBLE variables when prefilled data is needed.
pub const NC_FILL_DOUBLE: f64 = 9.969_209_968_386_869e36_f64;
/// Default fill value for NC_UBYTE variables when prefilled data is needed.
pub const NC_FILL_UBYTE: u8 = 255;
/// Default fill value for NC_USHORT variables when prefilled data is needed.
pub const NC_FILL_USHORT: u16 = 65535;
/// Default fill value for NC_UINT variables when prefilled data is needed.
pub const NC_FILL_UINT: u32 = 4294967295;
/// Default fill value for NC_INT64 variables when prefilled data is needed.
pub const NC_FILL_INT64: i64 = -9223372036854775806;
/// Default fill value for NC_UINT64 variables when prefilled data is needed.
pub const NC_FILL_UINT64: u64 = 18446744073709551614;

/// A NetCDF dimension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcDimension {
    pub name: String,
    pub size: u64,
    pub is_unlimited: bool,
}

/// A field within a compound type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcCompoundField {
    pub name: String,
    pub offset: u64,
    pub dtype: NcType,
}

/// A typed integer value used by NetCDF-4 enum definitions and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcIntegerValue {
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
}

impl NcIntegerValue {
    pub fn as_i128(self) -> Option<i128> {
        match self {
            NcIntegerValue::I8(value) => Some(value as i128),
            NcIntegerValue::U8(value) => Some(value as i128),
            NcIntegerValue::I16(value) => Some(value as i128),
            NcIntegerValue::U16(value) => Some(value as i128),
            NcIntegerValue::I32(value) => Some(value as i128),
            NcIntegerValue::U32(value) => Some(value as i128),
            NcIntegerValue::I64(value) => Some(value as i128),
            NcIntegerValue::U64(value) => Some(i128::from(value)),
        }
    }

    pub fn as_u128(self) -> Option<u128> {
        match self {
            NcIntegerValue::I8(value) => u128::try_from(value).ok(),
            NcIntegerValue::U8(value) => Some(value as u128),
            NcIntegerValue::I16(value) => u128::try_from(value).ok(),
            NcIntegerValue::U16(value) => Some(value as u128),
            NcIntegerValue::I32(value) => u128::try_from(value).ok(),
            NcIntegerValue::U32(value) => Some(value as u128),
            NcIntegerValue::I64(value) => u128::try_from(value).ok(),
            NcIntegerValue::U64(value) => Some(value as u128),
        }
    }
}

/// A named member of a NetCDF-4 enum type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcEnumMember {
    pub name: String,
    pub value: NcIntegerValue,
}

/// Canonical `{ r, i }` NetCDF-4 compound type for IEEE `complex64` values,
/// matching `h5py` / `netCDF4-python` and `netcdf_reader::complex_compound_kind`.
pub fn nc_complex64_type() -> NcType {
    NcType::Compound {
        size: 8,
        fields: vec![
            NcCompoundField {
                name: "r".to_string(),
                offset: 0,
                dtype: NcType::Float,
            },
            NcCompoundField {
                name: "i".to_string(),
                offset: 4,
                dtype: NcType::Float,
            },
        ],
    }
}

/// Canonical `{ r, i }` NetCDF-4 compound type for IEEE `complex128` values,
/// matching `h5py` / `netCDF4-python` and `netcdf_reader::complex_compound_kind`.
pub fn nc_complex128_type() -> NcType {
    NcType::Compound {
        size: 16,
        fields: vec![
            NcCompoundField {
                name: "r".to_string(),
                offset: 0,
                dtype: NcType::Double,
            },
            NcCompoundField {
                name: "i".to_string(),
                offset: 8,
                dtype: NcType::Double,
            },
        ],
    }
}

/// Return the component byte width (`4` or `8`) when `dtype` is a canonical
/// `{ r, i }` complex compound type.
pub fn complex_compound_component_size(dtype: &NcType) -> Option<u8> {
    let NcType::Compound { size, fields } = dtype else {
        return None;
    };
    let [r, i] = fields.as_slice() else {
        return None;
    };
    if r.name != "r" || i.name != "i" {
        return None;
    }
    match (*size, r.offset, i.offset, &r.dtype, &i.dtype) {
        (8, 0, 4, NcType::Float, NcType::Float) => Some(4),
        (16, 0, 8, NcType::Double, NcType::Double) => Some(8),
        _ => None,
    }
}

/// NetCDF data types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NcType {
    Byte,
    Char,
    Short,
    Int,
    Float,
    Double,
    UByte,
    UShort,
    UInt,
    Int64,
    UInt64,
    String,
    Enum {
        base: Box<NcType>,
        members: Vec<NcEnumMember>,
    },
    Compound {
        size: u32,
        fields: Vec<NcCompoundField>,
    },
    Opaque {
        size: u32,
        tag: String,
    },
    Array {
        base: Box<NcType>,
        dims: Vec<u64>,
    },
    VLen {
        base: Box<NcType>,
    },
}

impl NcType {
    pub fn size(&self) -> Result<usize> {
        match self {
            NcType::Byte | NcType::Char | NcType::UByte => Ok(1),
            NcType::Short | NcType::UShort => Ok(2),
            NcType::Int | NcType::UInt | NcType::Float => Ok(4),
            NcType::Int64 | NcType::UInt64 | NcType::Double => Ok(8),
            NcType::String => Ok(std::mem::size_of::<usize>()),
            NcType::Enum { base, .. } => base.size(),
            NcType::Compound { size, .. } => Ok(*size as usize),
            NcType::Opaque { size, .. } => Ok(*size as usize),
            NcType::Array { base, dims } => {
                let base_size = base.size()?;
                let count = dims.iter().try_fold(1usize, |acc, &dim| {
                    let dim = usize::try_from(dim).map_err(|_| {
                        Error::InvalidData(
                            "NetCDF array type dimension exceeds platform usize capacity"
                                .to_string(),
                        )
                    })?;
                    acc.checked_mul(dim).ok_or_else(|| {
                        Error::InvalidData(
                            "NetCDF array type element count exceeds platform usize capacity"
                                .to_string(),
                        )
                    })
                })?;
                base_size.checked_mul(count).ok_or_else(|| {
                    Error::InvalidData(
                        "NetCDF array type byte size exceeds platform usize capacity".to_string(),
                    )
                })
            }
            NcType::VLen { .. } => Ok(std::mem::size_of::<usize>()),
        }
    }

    pub fn classic_type_code(&self) -> Option<u32> {
        match self {
            NcType::Byte => Some(NC_BYTE),
            NcType::Char => Some(NC_CHAR),
            NcType::Short => Some(NC_SHORT),
            NcType::Int => Some(NC_INT),
            NcType::Float => Some(NC_FLOAT),
            NcType::Double => Some(NC_DOUBLE),
            NcType::UByte => Some(NC_UBYTE),
            NcType::UShort => Some(NC_USHORT),
            NcType::UInt => Some(NC_UINT),
            NcType::Int64 => Some(NC_INT64),
            NcType::UInt64 => Some(NC_UINT64),
            NcType::String
            | NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => None,
        }
    }

    pub fn is_primitive(&self) -> bool {
        matches!(
            self,
            NcType::Byte
                | NcType::Char
                | NcType::Short
                | NcType::Int
                | NcType::Float
                | NcType::Double
                | NcType::UByte
                | NcType::UShort
                | NcType::UInt
                | NcType::Int64
                | NcType::UInt64
                | NcType::String
        )
    }
}

/// A decoded NetCDF-4 enum value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcEnumValue {
    /// The stored integer value.
    pub value: NcIntegerValue,
    /// The matching enum member name, if the stored value is declared by the type.
    pub member: Option<String>,
}

/// A decoded field of a NetCDF-4 compound value.
#[derive(Debug, Clone, PartialEq)]
pub struct NcCompoundValueField {
    pub name: String,
    pub value: NcValue,
}

/// A decoded fixed-size NetCDF-4 array value.
#[derive(Debug, Clone, PartialEq)]
pub struct NcArrayValue {
    pub dims: Vec<u64>,
    pub values: Vec<NcValue>,
}

/// A decoded NetCDF-4 value.
#[derive(Debug, Clone, PartialEq)]
pub enum NcValue {
    Byte(i8),
    Char(u8),
    Short(i16),
    Int(i32),
    Float(f32),
    Double(f64),
    UByte(u8),
    UShort(u16),
    UInt(u32),
    Int64(i64),
    UInt64(u64),
    String(String),
    Enum(NcEnumValue),
    Opaque(Vec<u8>),
    Compound(Vec<NcCompoundValueField>),
    Array(NcArrayValue),
    VLen(Vec<NcValue>),
}

/// A NetCDF attribute value.
#[derive(Debug, Clone, PartialEq)]
pub enum NcAttrValue {
    Bytes(Vec<i8>),
    Chars(String),
    Shorts(Vec<i16>),
    Ints(Vec<i32>),
    Floats(Vec<f32>),
    Doubles(Vec<f64>),
    UBytes(Vec<u8>),
    UShorts(Vec<u16>),
    UInts(Vec<u32>),
    Int64s(Vec<i64>),
    UInt64s(Vec<u64>),
    Strings(Vec<String>),
    /// Decoded compound, opaque, or non-string variable-length attribute values.
    UserDefined {
        dtype: NcType,
        values: Vec<NcValue>,
    },
}

impl NcAttrValue {
    pub fn as_string(&self) -> Option<String> {
        match self {
            NcAttrValue::Chars(s) => Some(s.clone()),
            NcAttrValue::Strings(v) if v.len() == 1 => Some(v[0].clone()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            NcAttrValue::Bytes(v) => v.first().map(|&x| x as f64),
            NcAttrValue::Shorts(v) => v.first().map(|&x| x as f64),
            NcAttrValue::Ints(v) => v.first().map(|&x| x as f64),
            NcAttrValue::Floats(v) => v.first().map(|&x| x as f64),
            NcAttrValue::Doubles(v) => v.first().copied(),
            NcAttrValue::UBytes(v) => v.first().map(|&x| x as f64),
            NcAttrValue::UShorts(v) => v.first().map(|&x| x as f64),
            NcAttrValue::UInts(v) => v.first().map(|&x| x as f64),
            NcAttrValue::Int64s(v) => v.first().map(|&x| x as f64),
            NcAttrValue::UInt64s(v) => v.first().map(|&x| x as f64),
            NcAttrValue::Chars(_) | NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. } => {
                None
            }
        }
    }

    pub fn as_f64_vec(&self) -> Option<Vec<f64>> {
        match self {
            NcAttrValue::Bytes(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::Shorts(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::Ints(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::Floats(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::Doubles(v) => Some(v.clone()),
            NcAttrValue::UBytes(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::UShorts(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::UInts(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::Int64s(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::UInt64s(v) => Some(v.iter().map(|&x| x as f64).collect()),
            NcAttrValue::Chars(_) | NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. } => {
                None
            }
        }
    }
}

/// On-disk character set recorded for a text attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcStringCharset {
    Ascii,
    Utf8,
}

/// On-disk padding rule recorded for a fixed- or variable-length string attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcStringPadding {
    NullTerminate,
    NullPad,
    SpacePad,
}

/// Optional on-disk encoding provenance retained for lossless text-attribute round-trips.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NcAttrMeta {
    /// Original NetCDF datatype (`NcType::Char` vs `NcType::String`).
    pub raw_type: Option<NcType>,
    /// Whether the on-disk attribute used a scalar (rank-0) dataspace.
    pub is_scalar: Option<bool>,
    /// Original HDF5 string charset (`Ascii` or `Utf8`), if known.
    pub charset: Option<NcStringCharset>,
    /// Original HDF5 string padding rule, if known.
    pub padding: Option<NcStringPadding>,
    /// Exact raw bytes when an `NC_CHAR` attribute contained trailing or embedded NUL bytes.
    pub raw_bytes: Option<Vec<u8>>,
}

/// A NetCDF attribute.
#[derive(Debug, Clone, PartialEq)]
pub struct NcAttribute {
    pub name: String,
    pub value: NcAttrValue,
}

/// A NetCDF variable. The offset fields are public for reader/writer crate
/// interoperability; they are not portable semantic metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct NcVariable {
    pub name: String,
    pub dimensions: Vec<NcDimension>,
    pub dtype: NcType,
    pub attributes: Vec<NcAttribute>,
    #[doc(hidden)]
    pub data_offset: u64,
    #[doc(hidden)]
    pub _data_size: u64,
    #[doc(hidden)]
    pub is_record_var: bool,
    #[doc(hidden)]
    pub record_size: u64,
    /// On-disk chunk dimensions for chunked NetCDF-4/HDF5 variables.
    pub chunk_shape: Option<Vec<u64>>,
}

impl NcVariable {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn dimensions(&self) -> &[NcDimension] {
        &self.dimensions
    }

    pub fn coordinate_dimension(&self) -> Option<&NcDimension> {
        match self.dimensions.as_slice() {
            [dim] if dim.name == self.name => Some(dim),
            _ => None,
        }
    }

    pub fn is_coordinate_variable(&self) -> bool {
        self.coordinate_dimension().is_some()
    }

    pub fn is_coordinate_variable_for(&self, dimension_name: &str) -> bool {
        self.coordinate_dimension()
            .is_some_and(|dim| dim.name == dimension_name)
    }

    pub fn dtype(&self) -> &NcType {
        &self.dtype
    }

    pub fn shape(&self) -> Vec<u64> {
        self.dimensions.iter().map(|d| d.size).collect()
    }

    pub fn attributes(&self) -> &[NcAttribute] {
        &self.attributes
    }

    pub fn attribute(&self, name: &str) -> Option<&NcAttribute> {
        self.attributes.iter().find(|a| a.name == name)
    }

    pub fn ndim(&self) -> usize {
        self.dimensions.len()
    }

    pub fn chunk_shape(&self) -> Option<&[u64]> {
        self.chunk_shape.as_deref()
    }

    pub fn num_elements(&self) -> Result<u64> {
        match self.dimensions.as_slice() {
            [] => Ok(1),
            [dim] => Ok(dim.size),
            dimensions => {
                let mut total = 1u64;
                for dim in dimensions {
                    total = total.checked_mul(dim.size).ok_or_else(|| {
                        Error::InvalidData(
                            "NetCDF variable element count overflows u64".to_string(),
                        )
                    })?;
                }
                Ok(total)
            }
        }
    }
}

/// A NetCDF group.
#[derive(Debug, Clone, PartialEq)]
pub struct NcGroup {
    pub name: String,
    pub dimensions: Vec<NcDimension>,
    pub variables: Vec<NcVariable>,
    pub attributes: Vec<NcAttribute>,
    pub groups: Vec<NcGroup>,
}

impl NcGroup {
    pub fn variable(&self, name: &str) -> Option<&NcVariable> {
        let (group_path, variable_name) = split_parent_path(name)?;
        let group = self.group(group_path)?;
        group.variables.iter().find(|v| v.name == variable_name)
    }

    pub fn dimension(&self, name: &str) -> Option<&NcDimension> {
        let (group_path, dimension_name) = split_parent_path(name)?;
        let group = self.group(group_path)?;
        group.dimensions.iter().find(|d| d.name == dimension_name)
    }

    /// Find a dimension visible from the group named by `name`, searching that
    /// group first and then each ancestor group up to `self`.
    pub fn dimension_in_scope(&self, name: &str) -> Option<&NcDimension> {
        let (mut group_path, dimension_name) = split_parent_path(name)?;
        loop {
            if let Some(group) = self.group(group_path) {
                if let Some(dim) = group.dimensions.iter().find(|d| d.name == dimension_name) {
                    return Some(dim);
                }
            }
            if group_path.is_empty() {
                return None;
            }
            group_path = group_path
                .rsplit_once('/')
                .map(|(parent, _)| parent)
                .unwrap_or("");
        }
    }

    pub fn coordinate_variable(&self, name: &str) -> Option<&NcVariable> {
        let (group_path, dimension_name) = split_parent_path(name)?;
        let group = self.group(group_path)?;
        group
            .variables
            .iter()
            .find(|var| var.is_coordinate_variable_for(dimension_name))
    }

    pub fn coordinate_variables(&self) -> impl Iterator<Item = &NcVariable> {
        self.variables
            .iter()
            .filter(|var| var.is_coordinate_variable())
    }

    pub fn attribute(&self, name: &str) -> Option<&NcAttribute> {
        let (group_path, attribute_name) = split_parent_path(name)?;
        let group = self.group(group_path)?;
        group.attributes.iter().find(|a| a.name == attribute_name)
    }

    pub fn group(&self, name: &str) -> Option<&NcGroup> {
        let trimmed = name.trim_matches('/');
        if trimmed.is_empty() {
            return Some(self);
        }

        let mut group = self;
        for component in trimmed.split('/').filter(|part| !part.is_empty()) {
            group = group.groups.iter().find(|child| child.name == component)?;
        }

        Some(group)
    }
}

fn split_parent_path(path: &str) -> Option<(&str, &str)> {
    let trimmed = path.trim_matches('/');
    if trimmed.is_empty() {
        return None;
    }

    match trimmed.rsplit_once('/') {
        Some((group_path, leaf_name)) if !leaf_name.is_empty() => Some((group_path, leaf_name)),
        Some(_) => None,
        None => Some(("", trimmed)),
    }
}

pub fn checked_usize_from_u64(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::InvalidData(format!("{context} exceeds platform usize")))
}

pub fn checked_mul_u64(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds u64 capacity")))
}

pub fn checked_shape_elements(shape: &[u64], context: &str) -> Result<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &dim| checked_mul_u64(acc, dim, context))
}

/// Compute the amount of padding needed to reach a 4-byte boundary.
pub fn padding_to_4(len: usize) -> usize {
    let rem = len % 4;
    if rem == 0 {
        0
    } else {
        4 - rem
    }
}

/// Round up to the next 4-byte boundary.
pub fn pad_to_4(len: usize) -> usize {
    len + padding_to_4(len)
}

/// Hyperslab selection for reading/writing slices of NetCDF variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NcSliceInfo {
    pub selections: Vec<NcSliceInfoElem>,
}

/// A single dimension selection within a hyperslab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NcSliceInfoElem {
    Index(u64),
    Slice { start: u64, end: u64, step: u64 },
}

impl NcSliceInfo {
    pub fn all(ndim: usize) -> Self {
        NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: u64::MAX,
                    step: 1,
                };
                ndim
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimension_in_scope_walks_ancestors_and_respects_shadowing() {
        let root_time = NcDimension {
            name: "time".into(),
            size: 7,
            is_unlimited: true,
        };
        let shadow_time = NcDimension {
            name: "time".into(),
            size: 3,
            is_unlimited: false,
        };
        let grandchild = NcGroup {
            name: "grandchild".into(),
            dimensions: vec![],
            variables: vec![],
            attributes: vec![],
            groups: vec![],
        };
        let child = NcGroup {
            name: "child".into(),
            dimensions: vec![],
            variables: vec![],
            attributes: vec![],
            groups: vec![grandchild],
        };
        let shadow = NcGroup {
            name: "shadow".into(),
            dimensions: vec![shadow_time],
            variables: vec![],
            attributes: vec![],
            groups: vec![],
        };
        let root = NcGroup {
            name: "/".into(),
            dimensions: vec![root_time],
            variables: vec![],
            attributes: vec![],
            groups: vec![child, shadow],
        };

        assert!(root.dimension("child/time").is_none());
        assert_eq!(root.dimension_in_scope("time").unwrap().size, 7);
        assert_eq!(root.dimension_in_scope("child/time").unwrap().size, 7);
        assert_eq!(
            root.dimension_in_scope("child/grandchild/time")
                .unwrap()
                .size,
            7
        );
        assert_eq!(root.dimension_in_scope("shadow/time").unwrap().size, 3);
        assert!(root.dimension_in_scope("child/missing").is_none());
    }
}
