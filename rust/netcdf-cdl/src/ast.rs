//! Abstract syntax tree for parsed CDL (Common Data Language) documents.

/// 1-based source location for syntax and semantic diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub line: usize,
    pub column: usize,
}

impl Span {
    pub const fn new(line: usize, column: usize) -> Self {
        Self { line, column }
    }
}

/// Top-level `netcdf <name> { ... }` CDL document.
#[derive(Debug, Clone, PartialEq)]
pub struct CdlFile {
    pub name: String,
    pub root: CdlGroup,
}

/// A CDL root or nested `group: <name> { ... }` definition.
#[derive(Debug, Clone, PartialEq)]
pub struct CdlGroup {
    pub name: String,
    pub span: Span,
    pub types: Vec<CdlTypeDef>,
    pub dimensions: Vec<CdlDimDef>,
    pub variables: Vec<CdlVarDef>,
    pub attributes: Vec<CdlAttrDef>,
    pub data: Vec<CdlDataStmt>,
    pub groups: Vec<CdlGroup>,
}

/// A type declaration inside a `types:` section.
#[derive(Debug, Clone, PartialEq)]
pub enum CdlTypeDef {
    Enum {
        name: String,
        base: CdlTypeRef,
        members: Vec<CdlEnumMember>,
        span: Span,
    },
    Compound {
        name: String,
        fields: Vec<CdlCompoundField>,
        span: Span,
    },
    VLen {
        name: String,
        base: CdlTypeRef,
        span: Span,
    },
    Opaque {
        name: String,
        size: u32,
        span: Span,
    },
}

/// A named integer member inside an `enum` definition.
#[derive(Debug, Clone, PartialEq)]
pub struct CdlEnumMember {
    pub name: String,
    pub value: i128,
    pub span: Span,
}

/// A field inside a `compound` definition.
#[derive(Debug, Clone, PartialEq)]
pub struct CdlCompoundField {
    pub name: String,
    pub ty: CdlTypeRef,
    pub array_dims: Vec<u64>,
    pub span: Span,
}

/// A type reference used in variables, fields, attributes, or type definitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CdlTypeRef {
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
    Named(String),
}

/// A dimension declaration inside a `dimensions:` section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CdlDimDef {
    pub name: String,
    pub size: Option<u64>,
    pub is_unlimited: bool,
    pub span: Span,
}

/// A variable declaration inside a `variables:` section.
#[derive(Debug, Clone, PartialEq)]
pub struct CdlVarDef {
    pub name: String,
    pub ty: CdlTypeRef,
    pub dimensions: Vec<String>,
    pub attributes: Vec<CdlAttrDef>,
    pub span: Span,
}

/// A global, group, or variable attribute declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct CdlAttrDef {
    pub var_name: Option<String>,
    pub name: String,
    pub explicit_type: Option<CdlTypeRef>,
    pub values: Vec<CdlAttrValue>,
    pub span: Span,
}

/// A single literal value inside an attribute assignment.
#[derive(Debug, Clone, PartialEq)]
pub enum CdlAttrValue {
    Scalar(CdlScalar),
    Compound(Vec<CdlDataValue>),
}

/// A `var = v1, v2, ... ;` assignment inside a `data:` section.
#[derive(Debug, Clone, PartialEq)]
pub struct CdlDataStmt {
    pub var_name: String,
    pub values: Vec<CdlDataValue>,
    pub span: Span,
}

/// A possibly nested value inside a `data:` assignment.
#[derive(Debug, Clone, PartialEq)]
pub enum CdlDataValue {
    Scalar(CdlScalar),
    Braced(Vec<CdlDataValue>, Span),
}

/// A typed or untyped CDL scalar literal.
#[derive(Debug, Clone, PartialEq)]
pub enum CdlScalar {
    Fill(Span),
    Ident(String, Span),
    Str(String, Span),
    /// Non-UTF-8 raw byte string literal (e.g. `"\200\201"` for `NC_CHAR`).
    RawStr(Vec<u8>, Span),
    Char(u8, Span),
    OpaqueHex(Vec<u8>, Span),
    Int {
        raw: String,
        value: i128,
        unsigned_value: Option<u128>,
        suffix: IntSuffix,
        span: Span,
    },
    Float {
        raw: String,
        value: f64,
        is_f32: bool,
        span: Span,
    },
}

impl CdlScalar {
    pub fn span(&self) -> Span {
        match self {
            CdlScalar::Fill(s)
            | CdlScalar::Ident(_, s)
            | CdlScalar::Str(_, s)
            | CdlScalar::RawStr(_, s)
            | CdlScalar::Char(_, s)
            | CdlScalar::OpaqueHex(_, s)
            | CdlScalar::Int { span: s, .. }
            | CdlScalar::Float { span: s, .. } => *s,
        }
    }

    /// Return raw bytes when this scalar is a string or raw-byte literal.
    pub fn as_str_bytes(&self) -> Option<&[u8]> {
        match self {
            CdlScalar::Str(s, _) => Some(s.as_bytes()),
            CdlScalar::RawStr(b, _) => Some(b.as_slice()),
            _ => None,
        }
    }
}

/// Optional integer type suffix on CDL numeric literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntSuffix {
    None,
    Byte,
    UByte,
    Short,
    UShort,
    Int,
    UInt,
    Int64,
    UInt64,
}
