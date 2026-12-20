//! Unified DAP2/DAP4 metadata and decoded value model with `netcdf-core` conversions.

use crate::error::{Error, Result};
use crate::url::DapVersion;
use netcdf_core::{
    NcAttrValue, NcAttribute, NcCompoundField, NcDimension, NcEnumMember, NcGroup, NcIntegerValue,
    NcType, NcVariable,
};

/// Primitive scalar types defined across DAP2 and DAP4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DapPrimitive {
    Int8,
    UInt8,
    Byte,
    Char,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float32,
    Float64,
    String,
    Url,
}

impl DapPrimitive {
    /// Parse a DAP2 primitive type keyword (case-insensitive).
    pub fn parse_dap2(token: &str) -> Option<Self> {
        match token.to_ascii_lowercase().as_str() {
            "byte" => Some(Self::Byte),
            "int16" => Some(Self::Int16),
            "uint16" => Some(Self::UInt16),
            "int32" => Some(Self::Int32),
            "uint32" => Some(Self::UInt32),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            "string" => Some(Self::String),
            "url" => Some(Self::Url),
            _ => None,
        }
    }

    /// Parse a DAP4 primitive type element or attribute type name.
    pub fn parse_dap4(token: &str) -> Option<Self> {
        match token.to_ascii_lowercase().as_str() {
            "int8" => Some(Self::Int8),
            "uint8" => Some(Self::UInt8),
            "byte" => Some(Self::Byte),
            "char" => Some(Self::Char),
            "int16" => Some(Self::Int16),
            "uint16" => Some(Self::UInt16),
            "int32" => Some(Self::Int32),
            "uint32" => Some(Self::UInt32),
            "int64" => Some(Self::Int64),
            "uint64" => Some(Self::UInt64),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            "string" => Some(Self::String),
            "url" => Some(Self::Url),
            _ => None,
        }
    }

    /// Convert to the corresponding `netcdf_core::NcType`.
    pub fn to_nc_type(self) -> NcType {
        match self {
            Self::Int8 => NcType::Byte,
            Self::UInt8 | Self::Byte => NcType::UByte,
            Self::Char => NcType::Char,
            Self::Int16 => NcType::Short,
            Self::UInt16 => NcType::UShort,
            Self::Int32 => NcType::Int,
            Self::UInt32 => NcType::UInt,
            Self::Int64 => NcType::Int64,
            Self::UInt64 => NcType::UInt64,
            Self::Float32 => NcType::Float,
            Self::Float64 => NcType::Double,
            Self::String | Self::Url => NcType::String,
        }
    }

    /// Fixed element width in bytes for numeric/byte types, or `None` for variable-length strings.
    pub fn wire_size_dap4(self) -> Option<usize> {
        match self {
            Self::Int8 | Self::UInt8 | Self::Byte | Self::Char => Some(1),
            Self::Int16 | Self::UInt16 => Some(2),
            Self::Int32 | Self::UInt32 | Self::Float32 => Some(4),
            Self::Int64 | Self::UInt64 | Self::Float64 => Some(8),
            Self::String | Self::Url => None,
        }
    }
}

/// Named enum constant inside a DAP4 `<Enumeration>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DapEnumMember {
    pub name: String,
    pub value: NcIntegerValue,
}

/// Shared DAP4 `<Enumeration>` definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DapEnumDef {
    pub name: String,
    pub base_type: DapPrimitive,
    pub members: Vec<DapEnumMember>,
}

/// Typed attribute value parsed from DAP2 DAS or DAP4 DMR.
#[derive(Debug, Clone, PartialEq)]
pub enum DapAttrValue {
    Int8(Vec<i8>),
    UInt8(Vec<u8>),
    Char(Vec<u8>),
    Int16(Vec<i16>),
    UInt16(Vec<u16>),
    Int32(Vec<i32>),
    UInt32(Vec<u32>),
    Int64(Vec<i64>),
    UInt64(Vec<u64>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Strings(Vec<String>),
    OtherXml(String),
    Container(Vec<DapAttr>),
}

impl DapAttrValue {
    /// Convert to `netcdf_core::NcAttrValue` when representable directly.
    pub fn to_nc_attr_value(&self) -> Option<NcAttrValue> {
        match self {
            Self::Int8(v) => Some(NcAttrValue::Bytes(v.clone())),
            Self::UInt8(v) => Some(NcAttrValue::UBytes(v.clone())),
            Self::Char(v) => Some(NcAttrValue::Chars(String::from_utf8_lossy(v).into_owned())),
            Self::Int16(v) => Some(NcAttrValue::Shorts(v.clone())),
            Self::UInt16(v) => Some(NcAttrValue::UShorts(v.clone())),
            Self::Int32(v) => Some(NcAttrValue::Ints(v.clone())),
            Self::UInt32(v) => Some(NcAttrValue::UInts(v.clone())),
            Self::Int64(v) => Some(NcAttrValue::Int64s(v.clone())),
            Self::UInt64(v) => Some(NcAttrValue::UInt64s(v.clone())),
            Self::Float32(v) => Some(NcAttrValue::Floats(v.clone())),
            Self::Float64(v) => Some(NcAttrValue::Doubles(v.clone())),
            Self::Strings(v) => Some(NcAttrValue::Strings(v.clone())),
            Self::OtherXml(xml) => Some(NcAttrValue::Strings(vec![xml.clone()])),
            Self::Container(_) => None,
        }
    }

    /// Return single string value when this attribute holds a single string.
    pub fn as_string(&self) -> Option<&str> {
        match self {
            Self::Strings(v) if v.len() == 1 => v.first().map(String::as_str),
            Self::OtherXml(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Return raw CRC32 attribute bytes when holding a single `UInt32` or hex string.
    pub fn as_crc32(&self) -> Option<u32> {
        match self {
            Self::UInt32(v) if v.len() == 1 => v.first().copied(),
            Self::Int32(v) if v.len() == 1 => {
                v.first().map(|&x| u32::from_ne_bytes(x.to_ne_bytes()))
            }
            Self::Strings(v) if v.len() == 1 => {
                let s = v.first()?.trim();
                let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
                u32::from_str_radix(hex, 16).ok()
            }
            _ => None,
        }
    }
}

/// Named metadata attribute attached to a dataset, group, or variable.
#[derive(Debug, Clone, PartialEq)]
pub struct DapAttr {
    pub name: String,
    pub value: DapAttrValue,
}

impl DapAttr {
    pub fn to_nc_attribute(&self) -> Option<NcAttribute> {
        self.value.to_nc_attr_value().map(|value| NcAttribute {
            name: self.name.clone(),
            value,
        })
    }
}

/// Variable or shared dimension entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DapDim {
    /// Dimension name (fully qualified or local), or `None` for anonymous dimensions.
    pub name: Option<String>,
    /// Fixed dimension extent.
    pub size: u64,
}

impl DapDim {
    pub fn to_nc_dimension(&self, fallback_index: usize) -> NcDimension {
        NcDimension {
            name: self
                .name
                .clone()
                .unwrap_or_else(|| format!("dim_{fallback_index}")),
            size: self.size,
            is_unlimited: false,
        }
    }
}

/// Structural type definition of a DAP variable.
#[derive(Debug, Clone, PartialEq)]
pub enum DapVarKind {
    Primitive(DapPrimitive),
    Opaque,
    Enum {
        enum_ref: String,
        base_type: DapPrimitive,
        members: Vec<DapEnumMember>,
    },
    Structure {
        fields: Vec<DapVar>,
    },
    Sequence {
        fields: Vec<DapVar>,
    },
    Grid {
        array: Box<DapVar>,
        maps: Vec<DapVar>,
    },
}

/// Variable declaration inside a DAP dataset or group.
#[derive(Debug, Clone, PartialEq)]
pub struct DapVar {
    pub name: String,
    pub kind: DapVarKind,
    pub dims: Vec<DapDim>,
    /// Referenced coordinate map paths (DAP4 `<Map name="..."/>`).
    pub maps: Vec<String>,
    pub attributes: Vec<DapAttr>,
}

impl DapVar {
    /// Return the effective array dimensions (for `Grid`, delegates to its `ARRAY`).
    pub fn effective_dims(&self) -> &[DapDim] {
        match &self.kind {
            DapVarKind::Grid { array, .. } => &array.dims,
            _ => &self.dims,
        }
    }

    /// Return dimension extents as `Vec<u64>`.
    pub fn shape(&self) -> Vec<u64> {
        self.effective_dims().iter().map(|d| d.size).collect()
    }

    /// Lookup an attribute by exact name.
    pub fn attribute(&self, name: &str) -> Option<&DapAttr> {
        self.attributes.iter().find(|a| a.name == name)
    }

    /// Convert to `netcdf_core::NcVariable`.
    pub fn to_nc_variable(&self) -> Result<NcVariable> {
        let dtype = dap_kind_to_nc_type(&self.kind)?;
        let dimensions = self
            .effective_dims()
            .iter()
            .enumerate()
            .map(|(idx, d)| d.to_nc_dimension(idx))
            .collect();
        let attributes = self
            .attributes
            .iter()
            .filter_map(DapAttr::to_nc_attribute)
            .collect();
        Ok(NcVariable {
            name: self.name.clone(),
            dimensions,
            dtype,
            attributes,
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        })
    }
}

fn dap_kind_to_nc_type(kind: &DapVarKind) -> Result<NcType> {
    match kind {
        DapVarKind::Primitive(p) => Ok(p.to_nc_type()),
        DapVarKind::Opaque => Ok(NcType::Opaque {
            size: 0,
            tag: "opaque".to_string(),
        }),
        DapVarKind::Enum {
            base_type, members, ..
        } => Ok(NcType::Enum {
            base: Box::new(base_type.to_nc_type()),
            members: members
                .iter()
                .map(|m| NcEnumMember {
                    name: m.name.clone(),
                    value: m.value,
                })
                .collect(),
        }),
        DapVarKind::Structure { fields } | DapVarKind::Sequence { fields } => {
            let mut offset = 0u64;
            let mut nc_fields = Vec::with_capacity(fields.len());
            for field in fields {
                let dtype = dap_kind_to_nc_type(&field.kind)?;
                let field_size = dtype.size().unwrap_or(0) as u64;
                nc_fields.push(NcCompoundField {
                    name: field.name.clone(),
                    offset,
                    dtype,
                });
                offset = offset.saturating_add(field_size);
            }
            let size = u32::try_from(offset)
                .map_err(|_| Error::InvalidDmr("compound type size exceeds u32".to_string()))?;
            let compound = NcType::Compound {
                size,
                fields: nc_fields,
            };
            if matches!(kind, DapVarKind::Sequence { .. }) {
                Ok(NcType::VLen {
                    base: Box::new(compound),
                })
            } else {
                Ok(compound)
            }
        }
        DapVarKind::Grid { array, .. } => dap_kind_to_nc_type(&array.kind),
    }
}

/// Hierarchical DAP group (DAP2 datasets contain only the root group).
#[derive(Debug, Clone, PartialEq)]
pub struct DapGroup {
    pub name: String,
    pub dimensions: Vec<DapDim>,
    pub enums: Vec<DapEnumDef>,
    pub variables: Vec<DapVar>,
    pub attributes: Vec<DapAttr>,
    pub groups: Vec<DapGroup>,
}

impl DapGroup {
    /// Construct an empty group with `name`.
    pub fn empty(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            dimensions: Vec::new(),
            enums: Vec::new(),
            variables: Vec::new(),
            attributes: Vec::new(),
            groups: Vec::new(),
        }
    }

    /// Navigate to a nested group by slash-separated path.
    pub fn group(&self, path: &str) -> Option<&DapGroup> {
        let trimmed = path.trim_matches('/');
        if trimmed.is_empty() {
            return Some(self);
        }
        let mut current = self;
        for part in trimmed.split('/').filter(|s| !s.is_empty()) {
            current = current.groups.iter().find(|g| g.name == part)?;
        }
        Some(current)
    }

    /// Navigate to a nested group mutably by slash-separated path.
    pub fn group_mut(&mut self, path: &str) -> Option<&mut DapGroup> {
        let trimmed = path.trim_matches('/');
        if trimmed.is_empty() {
            return Some(self);
        }
        let mut current = self;
        for part in trimmed.split('/').filter(|s| !s.is_empty()) {
            current = current.groups.iter_mut().find(|g| g.name == part)?;
        }
        Some(current)
    }

    /// Look up a variable by path relative to `self` (e.g. `"temp"` or `"/g1/sub/temp"`).
    pub fn variable(&self, path: &str) -> Option<&DapVar> {
        let (group_path, leaf) = split_path(path)?;
        let group = self.group(group_path)?;
        group.variables.iter().find(|v| v.name == leaf)
    }

    /// Look up a shared dimension visible from `scope_group`, walking up ancestors.
    pub fn resolve_dimension(&self, scope_group: &str, dim_ref: &str) -> Option<u64> {
        if dim_ref.starts_with('/') {
            let (gpath, dname) = split_path(dim_ref)?;
            return self
                .group(gpath)?
                .dimensions
                .iter()
                .find(|d| d.name.as_deref() == Some(dname))
                .map(|d| d.size);
        }
        walk_ancestors(self, scope_group, |g| {
            g.dimensions
                .iter()
                .find(|d| d.name.as_deref() == Some(dim_ref))
                .map(|d| d.size)
        })
    }

    /// Look up an enum definition visible from `scope_group`, walking up ancestors.
    pub fn resolve_enum(&self, scope_group: &str, enum_ref: &str) -> Option<&DapEnumDef> {
        if enum_ref.starts_with('/') {
            let (gpath, ename) = split_path(enum_ref)?;
            return self.group(gpath)?.enums.iter().find(|e| e.name == ename);
        }
        walk_ancestors(self, scope_group, |g| {
            g.enums.iter().find(|e| e.name == enum_ref)
        })
    }

    /// Lookup an attribute by exact name.
    pub fn attribute(&self, name: &str) -> Option<&DapAttr> {
        self.attributes.iter().find(|a| a.name == name)
    }

    /// Convert this group hierarchy into `netcdf_core::NcGroup`.
    pub fn to_nc_group(&self) -> Result<NcGroup> {
        let dimensions = self
            .dimensions
            .iter()
            .enumerate()
            .map(|(idx, d)| d.to_nc_dimension(idx))
            .collect();
        let mut variables = Vec::with_capacity(self.variables.len());
        for var in &self.variables {
            variables.push(var.to_nc_variable()?);
        }
        let attributes = self
            .attributes
            .iter()
            .filter_map(DapAttr::to_nc_attribute)
            .collect();
        let mut groups = Vec::with_capacity(self.groups.len());
        for child in &self.groups {
            groups.push(child.to_nc_group()?);
        }
        Ok(NcGroup {
            name: self.name.clone(),
            dimensions,
            variables,
            attributes,
            groups,
        })
    }
}

fn walk_ancestors<'a, T>(
    root: &'a DapGroup,
    scope_group: &str,
    lookup: impl Fn(&'a DapGroup) -> Option<T>,
) -> Option<T> {
    let mut current = scope_group.trim_matches('/');
    loop {
        if let Some(group) = root.group(current) {
            if let Some(hit) = lookup(group) {
                return Some(hit);
            }
        }
        if current.is_empty() {
            return None;
        }
        current = current.rsplit_once('/').map_or("", |(parent, _)| parent);
    }
}

/// Split a slash-separated path into `(parent_group_path, leaf_name)`.
pub(crate) fn split_path(path: &str) -> Option<(&str, &str)> {
    let trimmed = path.trim_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.rsplit_once('/') {
        Some((parent, leaf)) if !leaf.is_empty() => Some((parent, leaf)),
        Some(_) => None,
        None => Some(("", trimmed)),
    }
}

/// Complete parsed metadata for a DAP2 or DAP4 dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct DapDatasetMeta {
    pub name: String,
    pub version: DapVersion,
    pub dap_version: Option<String>,
    pub dmr_version: Option<String>,
    pub root: DapGroup,
    /// Unattached DAP2 DAS containers such as `DODS_EXTRA`.
    pub extra_containers: Vec<DapAttr>,
}

impl DapDatasetMeta {
    pub fn variable(&self, path: &str) -> Option<&DapVar> {
        self.root.variable(path)
    }

    pub fn to_nc_group(&self) -> Result<NcGroup> {
        self.root.to_nc_group()
    }
}

/// One decoded record of a DAP `Structure` or `Sequence`.
#[derive(Debug, Clone, PartialEq)]
pub struct DapStructRecord {
    pub fields: Vec<(String, DapData)>,
}

impl DapStructRecord {
    pub fn field(&self, name: &str) -> Option<&DapData> {
        self.fields
            .iter()
            .find(|(field_name, _)| field_name == name)
            .map(|(_, data)| data)
    }
}

/// Typed values decoded from a DAP2 `.dods` or DAP4 `.dap` binary payload.
#[derive(Debug, Clone, PartialEq)]
pub enum DapData {
    Int8(Vec<i8>),
    UInt8(Vec<u8>),
    Int16(Vec<i16>),
    UInt16(Vec<u16>),
    Int32(Vec<i32>),
    UInt32(Vec<u32>),
    Int64(Vec<i64>),
    UInt64(Vec<u64>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Strings(Vec<String>),
    Opaque(Vec<Vec<u8>>),
    Enum {
        enum_name: String,
        values: Box<DapData>,
    },
    Structure(Vec<DapStructRecord>),
    Sequence(Vec<DapStructRecord>),
    Grid {
        array: Box<DapData>,
        maps: Vec<DapArray>,
    },
}

impl DapData {
    /// Convert numeric values (including `Grid` primary array and `Enum` backing values) to `f64`.
    pub fn to_f64_vec(&self) -> Option<Vec<f64>> {
        match self {
            Self::Int8(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::UInt8(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::Int16(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::UInt16(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::Int32(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::UInt32(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::Int64(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Self::UInt64(v) => Some(v.iter().map(|&x| x as f64).collect()),
            Self::Float32(v) => Some(v.iter().map(|&x| f64::from(x)).collect()),
            Self::Float64(v) => Some(v.clone()),
            Self::Enum { values, .. } => values.to_f64_vec(),
            Self::Grid { array, .. } => array.to_f64_vec(),
            Self::Strings(_) | Self::Opaque(_) | Self::Structure(_) | Self::Sequence(_) => None,
        }
    }

    /// Number of logical elements (rows for `Sequence`, primary array length for `Grid`).
    pub fn len(&self) -> usize {
        match self {
            Self::Int8(v) => v.len(),
            Self::UInt8(v) => v.len(),
            Self::Int16(v) => v.len(),
            Self::UInt16(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::UInt32(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::UInt64(v) => v.len(),
            Self::Float32(v) => v.len(),
            Self::Float64(v) => v.len(),
            Self::Strings(v) => v.len(),
            Self::Opaque(v) => v.len(),
            Self::Enum { values, .. } => values.len(),
            Self::Structure(v) | Self::Sequence(v) => v.len(),
            Self::Grid { array, .. } => array.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Decoded variable payload together with its effective row-major shape.
#[derive(Debug, Clone, PartialEq)]
pub struct DapArray {
    pub name: String,
    pub shape: Vec<u64>,
    pub data: DapData,
}

/// All variables decoded from a single `.dods` or `.dap` response.
#[derive(Debug, Clone, PartialEq)]
pub struct DapDecodedDataset {
    pub metadata: DapDatasetMeta,
    /// `(full_path, decoded_array)` entries in wire declaration order.
    pub variables: Vec<(String, DapArray)>,
}

impl DapDecodedDataset {
    /// Lookup a decoded variable by exact or leading-slash-normalized path.
    pub fn variable(&self, path: &str) -> Option<&DapArray> {
        let target = path.trim_start_matches('/');
        self.variables
            .iter()
            .find(|(p, _)| p.trim_start_matches('/') == target)
            .map(|(_, arr)| arr)
    }
}
