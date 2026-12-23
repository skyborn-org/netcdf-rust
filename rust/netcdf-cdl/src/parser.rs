//! Recursive-descent parser for Unidata CDL documents.

use crate::ast::{
    CdlAttrDef, CdlAttrValue, CdlCompoundField, CdlDataStmt, CdlDataValue, CdlDimDef,
    CdlEnumMember, CdlFile, CdlGroup, CdlScalar, CdlTypeDef, CdlTypeRef, CdlVarDef, IntSuffix,
    Span,
};
use crate::lexer::{tokenize, Token, TokenKind};
use crate::{CdlError, Result};

const MAX_NESTING_DEPTH: usize = 64;

/// Parse CDL text into a [`CdlFile`] AST with line/column diagnostics on error.
pub fn parse_cdl(input: &str) -> Result<CdlFile> {
    let tokens = tokenize(input)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
    };
    parser.parse_file()
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .unwrap_or(&EOF_TOKEN)
    }

    fn peek_at(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos.saturating_add(offset))
            .or_else(|| self.tokens.last())
            .unwrap_or(&EOF_TOKEN)
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len().saturating_sub(1) {
            self.pos += 1;
        }
        tok
    }

    fn err(&self, span: Span, message: impl Into<String>) -> CdlError {
        CdlError::Syntax {
            line: span.line,
            column: span.column,
            message: message.into(),
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span)> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Ident(name) => Ok((name, tok.span)),
            _ => Err(self.err(tok.span, format!("expected {what}"))),
        }
    }

    fn expect_kind(&mut self, expected: TokenKind, label: &str) -> Result<Span> {
        let tok = self.bump();
        if tok.kind == expected {
            Ok(tok.span)
        } else {
            Err(self.err(tok.span, format!("expected {label}")))
        }
    }

    fn enter_nested(&mut self, span: Span) -> Result<()> {
        if self.depth >= MAX_NESTING_DEPTH {
            return Err(self.err(
                span,
                format!("nesting depth exceeds limit of {MAX_NESTING_DEPTH}"),
            ));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave_nested(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_file(&mut self) -> Result<CdlFile> {
        let (kw, kw_span) = self.expect_ident("'netcdf' keyword")?;
        if kw != "netcdf" {
            return Err(self.err(kw_span, format!("expected 'netcdf', found '{kw}'")));
        }
        let (name, name_span) = self.expect_ident("dataset name")?;
        self.expect_kind(TokenKind::LBrace, "'{'")?;
        let root = self.parse_group_body(name.clone(), name_span)?;
        self.expect_kind(TokenKind::RBrace, "'}'")?;
        if self.peek().kind != TokenKind::Eof {
            let extra = self.peek().span;
            return Err(self.err(extra, "unexpected trailing tokens after closing '}'"));
        }
        Ok(CdlFile { name, root })
    }

    fn parse_group_body(&mut self, name: String, span: Span) -> Result<CdlGroup> {
        let mut group = CdlGroup {
            name,
            span,
            types: Vec::new(),
            dimensions: Vec::new(),
            variables: Vec::new(),
            attributes: Vec::new(),
            data: Vec::new(),
            groups: Vec::new(),
        };

        let mut section = Section::None;
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            if let Some(next_sec) = self.try_consume_section_header(&group)? {
                section = next_sec;
                continue;
            }
            if self.is_group_decl(&group) {
                let child = self.parse_subgroup()?;
                group.groups.push(child);
                section = Section::None;
                continue;
            }
            // Global / group attributes may appear in any section (e.g. after variables).
            if self.is_attr_decl() {
                let attr = self.parse_attr_def(&group)?;
                if let Some(var_name) = attr.var_name.clone() {
                    if let Some(var) = group.variables.iter_mut().find(|v| v.name == var_name) {
                        var.attributes.push(attr);
                    } else {
                        return Err(CdlError::Semantic {
                            line: attr.span.line,
                            column: attr.span.column,
                            message: format!(
                                "undeclared variable '{var_name}' for attribute '{}'",
                                attr.name
                            ),
                        });
                    }
                } else {
                    group.attributes.push(attr);
                }
                continue;
            }

            match section {
                Section::Types => {
                    group.types.push(self.parse_type_def()?);
                }
                Section::Dimensions => {
                    group.dimensions.push(self.parse_dim_def()?);
                }
                Section::Variables => {
                    group.variables.push(self.parse_var_def()?);
                }
                Section::Data => {
                    group.data.push(self.parse_data_stmt()?);
                }
                Section::None => {
                    let sp = self.peek().span;
                    return Err(self.err(
                        sp,
                        "expected section header ('types:', 'dimensions:', 'variables:', 'data:', 'group:') or attribute",
                    ));
                }
            }
        }
        Ok(group)
    }

    fn is_named_attr_assign(&self, group: &CdlGroup) -> bool {
        let TokenKind::Ident(word) = &self.peek().kind else {
            return false;
        };
        let colon = self.peek_at(1);
        let attr = self.peek_at(2);
        let eq = self.peek_at(3);
        let TokenKind::Ident(attr_name) = &attr.kind else {
            return false;
        };
        if colon.kind != TokenKind::Colon
            || eq.kind != TokenKind::Equals
            || !group.variables.iter().any(|v| v.name == *word)
        {
            return false;
        }
        let tight = attr.span.line == colon.span.line && attr.span.column == colon.span.column + 1;
        if tight {
            return true;
        }
        if attr.span.line != colon.span.line {
            return false;
        }
        match word.as_str() {
            "data" => !group.variables.iter().any(|v| v.name == *attr_name),
            "dimensions" => {
                !matches!(self.peek_at(4).kind, TokenKind::Int { .. })
                    && !matches!(
                        &self.peek_at(4).kind,
                        TokenKind::Ident(s) if s.eq_ignore_ascii_case("UNLIMITED")
                    )
            }
            _ => true,
        }
    }

    fn try_consume_section_header(&mut self, group: &CdlGroup) -> Result<Option<Section>> {
        if self.is_named_attr_assign(group) {
            return Ok(None);
        }
        if let TokenKind::Ident(word) = &self.peek().kind {
            if self.peek_at(1).kind == TokenKind::Colon {
                let sec = match word.as_str() {
                    "types" => Some(Section::Types),
                    "dimensions" => Some(Section::Dimensions),
                    "variables" => Some(Section::Variables),
                    "data" => Some(Section::Data),
                    _ => None,
                };
                if let Some(s) = sec {
                    self.bump();
                    self.bump();
                    return Ok(Some(s));
                }
            }
        }
        Ok(None)
    }

    fn is_group_decl(&self, group: &CdlGroup) -> bool {
        !self.is_named_attr_assign(group)
            && matches!(&self.peek().kind, TokenKind::Ident(w) if w == "group")
            && self.peek_at(1).kind == TokenKind::Colon
    }

    fn parse_subgroup(&mut self) -> Result<CdlGroup> {
        let g_span = self.bump().span; // 'group'
        self.expect_kind(TokenKind::Colon, "':'")?;
        let (name, _) = self.expect_ident("group name")?;
        self.expect_kind(TokenKind::LBrace, "'{'")?;
        self.enter_nested(g_span)?;
        let res = self.parse_group_body(name, g_span);
        self.leave_nested();
        let child = res?;
        self.expect_kind(TokenKind::RBrace, "'}'")?;
        Ok(child)
    }

    fn is_attr_decl(&self) -> bool {
        match &self.peek().kind {
            TokenKind::Colon => true,
            TokenKind::Ident(_) => {
                // `<var>:<attr> = ...` or `<type> :<attr> = ...` or `<type> <var>:<attr> = ...`
                self.peek_at(1).kind == TokenKind::Colon
                    || (matches!(self.peek_at(1).kind, TokenKind::Ident(_))
                        && self.peek_at(2).kind == TokenKind::Colon)
            }
            _ => false,
        }
    }

    fn parse_attr_def(&mut self, group: &CdlGroup) -> Result<CdlAttrDef> {
        let start = self.peek().span;
        let typed_global = match (&self.peek().kind, &self.peek_at(1).kind) {
            (TokenKind::Ident(word), TokenKind::Colon) => {
                let colon = self.peek_at(1);
                let spaced = colon.span.line != start.line
                    || colon.span.column > start.column + word.chars().count();
                let is_known_type = !matches!(parse_type_ref(word), CdlTypeRef::Named(_))
                    || group
                        .types
                        .iter()
                        .any(|t| type_def_name(t) == word.as_str());
                spaced && is_known_type && !group.variables.iter().any(|v| v.name == *word)
            }
            _ => false,
        };
        let explicit_type = if typed_global
            || (self.peek().kind != TokenKind::Colon && self.peek_at(1).kind != TokenKind::Colon)
        {
            let (ty_name, _) = self.expect_ident("attribute type")?;
            Some(parse_type_ref(&ty_name))
        } else {
            None
        };

        let var_name = if self.peek().kind == TokenKind::Colon {
            None
        } else {
            let (v, _) = self.expect_ident("variable name")?;
            Some(v)
        };
        self.expect_kind(TokenKind::Colon, "':'")?;
        let (name, _) = self.expect_ident("attribute name")?;
        self.expect_kind(TokenKind::Equals, "'='")?;

        let mut values = Vec::new();
        if self.peek().kind != TokenKind::Semi {
            loop {
                if self.peek().kind == TokenKind::LBrace {
                    values.push(CdlAttrValue::Compound(self.parse_braced_values()?));
                } else {
                    values.push(CdlAttrValue::Scalar(self.parse_scalar()?));
                }
                if self.peek().kind == TokenKind::Comma {
                    self.bump();
                    continue;
                }
                break;
            }
        }
        self.expect_kind(TokenKind::Semi, "';'")?;
        Ok(CdlAttrDef {
            var_name,
            name,
            explicit_type,
            values,
            span: start,
        })
    }

    fn parse_type_def(&mut self) -> Result<CdlTypeDef> {
        let (first, span) = self.expect_ident("type declaration")?;
        if first == "compound" {
            let (name, _) = self.expect_ident("compound type name")?;
            self.expect_kind(TokenKind::LBrace, "'{'")?;
            self.enter_nested(span)?;
            let mut fields = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                let (ty_name, f_span) = self.expect_ident("compound field type")?;
                let ty = parse_type_ref(&ty_name);
                // Allow comma-separated field names sharing a type: `float a, b ;`
                loop {
                    let (field_name, _) = self.expect_ident("compound field name")?;
                    let mut array_dims = Vec::new();
                    if self.peek().kind == TokenKind::LParen {
                        self.bump();
                        loop {
                            let dim = self.parse_nonneg_u64("array dimension size")?;
                            array_dims.push(dim);
                            if self.peek().kind == TokenKind::Comma {
                                self.bump();
                                continue;
                            }
                            break;
                        }
                        self.expect_kind(TokenKind::RParen, "')'")?;
                    }
                    fields.push(CdlCompoundField {
                        name: field_name,
                        ty: ty.clone(),
                        array_dims,
                        span: f_span,
                    });
                    if self.peek().kind == TokenKind::Comma {
                        self.bump();
                        continue;
                    }
                    break;
                }
                self.expect_kind(TokenKind::Semi, "';'")?;
            }
            self.leave_nested();
            self.expect_kind(TokenKind::RBrace, "'}'")?;
            if self.peek().kind == TokenKind::Semi {
                self.bump();
            }
            return Ok(CdlTypeDef::Compound { name, fields, span });
        }

        if first == "opaque" {
            self.expect_kind(TokenKind::LParen, "'('")?;
            let size_u64 = self.parse_nonneg_u64("opaque size")?;
            let size = u32::try_from(size_u64).map_err(|_| {
                self.err(span, format!("opaque size {size_u64} exceeds u32 capacity"))
            })?;
            self.expect_kind(TokenKind::RParen, "')'")?;
            let (name, _) = self.expect_ident("opaque type name")?;
            self.expect_kind(TokenKind::Semi, "';'")?;
            return Ok(CdlTypeDef::Opaque { name, size, span });
        }

        let base = parse_type_ref(&first);
        if self.peek().kind == TokenKind::LParen {
            self.bump();
            self.expect_kind(TokenKind::Star, "'*'")?;
            self.expect_kind(TokenKind::RParen, "')'")?;
            let (name, _) = self.expect_ident("vlen type name")?;
            self.expect_kind(TokenKind::Semi, "';'")?;
            return Ok(CdlTypeDef::VLen { name, base, span });
        }

        let (kw, kw_span) = self.expect_ident("'enum' keyword")?;
        if kw != "enum" {
            return Err(self.err(kw_span, format!("expected 'enum' or '(*)', found '{kw}'")));
        }
        let (name, _) = self.expect_ident("enum type name")?;
        self.expect_kind(TokenKind::LBrace, "'{'")?;
        let mut members = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            let (m_name, m_span) = self.expect_ident("enum member name")?;
            self.expect_kind(TokenKind::Equals, "'='")?;
            let value = self.parse_signed_i128("enum member integer value")?;
            members.push(CdlEnumMember {
                name: m_name,
                value,
                span: m_span,
            });
            if self.peek().kind == TokenKind::Comma {
                self.bump();
                continue;
            }
            break;
        }
        self.expect_kind(TokenKind::RBrace, "'}'")?;
        if self.peek().kind == TokenKind::Semi {
            self.bump();
        }
        Ok(CdlTypeDef::Enum {
            name,
            base,
            members,
            span,
        })
    }

    fn parse_dim_def(&mut self) -> Result<CdlDimDef> {
        let (name, span) = self.expect_ident("dimension name")?;
        self.expect_kind(TokenKind::Equals, "'='")?;
        let (size, is_unlimited) = match &self.peek().kind {
            TokenKind::Ident(word) if word.eq_ignore_ascii_case("UNLIMITED") => {
                self.bump();
                (None, true)
            }
            _ => (Some(self.parse_nonneg_u64("dimension length")?), false),
        };
        self.expect_kind(TokenKind::Semi, "';'")?;
        Ok(CdlDimDef {
            name,
            size,
            is_unlimited,
            span,
        })
    }

    fn parse_var_def(&mut self) -> Result<CdlVarDef> {
        let (ty_name, span) = self.expect_ident("variable type")?;
        let ty = parse_type_ref(&ty_name);
        let (name, _) = self.expect_ident("variable name")?;
        let mut dimensions = Vec::new();
        if self.peek().kind == TokenKind::LParen {
            self.bump();
            if self.peek().kind != TokenKind::RParen {
                loop {
                    let (dim_name, _) = self.expect_ident("dimension name")?;
                    dimensions.push(dim_name);
                    if self.peek().kind == TokenKind::Comma {
                        self.bump();
                        continue;
                    }
                    break;
                }
            }
            self.expect_kind(TokenKind::RParen, "')'")?;
        }
        self.expect_kind(TokenKind::Semi, "';'")?;
        Ok(CdlVarDef {
            name,
            ty,
            dimensions,
            attributes: Vec::new(),
            span,
        })
    }

    fn parse_data_stmt(&mut self) -> Result<CdlDataStmt> {
        let (var_name, span) = self.expect_ident("variable name in data section")?;
        self.expect_kind(TokenKind::Equals, "'='")?;
        let mut values = Vec::new();
        if self.peek().kind != TokenKind::Semi {
            loop {
                values.push(self.parse_data_value()?);
                if self.peek().kind == TokenKind::Comma {
                    self.bump();
                    continue;
                }
                break;
            }
        }
        self.expect_kind(TokenKind::Semi, "';'")?;
        Ok(CdlDataStmt {
            var_name,
            values,
            span,
        })
    }

    fn parse_data_value(&mut self) -> Result<CdlDataValue> {
        if self.peek().kind == TokenKind::LBrace {
            let span = self.peek().span;
            let items = self.parse_braced_values()?;
            Ok(CdlDataValue::Braced(items, span))
        } else {
            Ok(CdlDataValue::Scalar(self.parse_scalar()?))
        }
    }

    fn parse_braced_values(&mut self) -> Result<Vec<CdlDataValue>> {
        let span = self.expect_kind(TokenKind::LBrace, "'{'")?;
        self.enter_nested(span)?;
        let mut items = Vec::new();
        if self.peek().kind != TokenKind::RBrace {
            loop {
                let res = self.parse_data_value();
                match res {
                    Ok(v) => items.push(v),
                    Err(e) => {
                        self.leave_nested();
                        return Err(e);
                    }
                }
                if self.peek().kind == TokenKind::Comma {
                    self.bump();
                    continue;
                }
                break;
            }
        }
        self.leave_nested();
        self.expect_kind(TokenKind::RBrace, "'}'")?;
        Ok(items)
    }

    fn parse_scalar(&mut self) -> Result<CdlScalar> {
        let sign = match self.peek().kind {
            TokenKind::Minus => {
                let sp = self.bump().span;
                Some((true, sp))
            }
            TokenKind::Plus => {
                let sp = self.bump().span;
                Some((false, sp))
            }
            _ => None,
        };

        let tok = self.bump();
        let span = sign.map_or(tok.span, |(_, s)| s);
        match tok.kind {
            TokenKind::Int {
                raw,
                value,
                unsigned_value,
                suffix,
            } => {
                if let Some((neg, _)) = sign {
                    if neg {
                        let signed_val = value.checked_neg().ok_or_else(|| {
                            self.err(span, format!("integer literal '-{raw}' overflows i128"))
                        })?;
                        return Ok(CdlScalar::Int {
                            raw: format!("-{raw}"),
                            value: signed_val,
                            unsigned_value: None,
                            suffix,
                            span,
                        });
                    }
                }
                Ok(CdlScalar::Int {
                    raw,
                    value,
                    unsigned_value,
                    suffix,
                    span,
                })
            }
            TokenKind::Float { raw, value, is_f32 } => {
                let (signed_val, signed_raw) = if let Some((true, _)) = sign {
                    (-value, format!("-{raw}"))
                } else {
                    (value, raw)
                };
                Ok(CdlScalar::Float {
                    raw: signed_raw,
                    value: signed_val,
                    is_f32,
                    span,
                })
            }
            TokenKind::Ident(ident) => {
                if let Some((neg, _)) = sign {
                    if let Some((val, is_f32)) = parse_special_float(&ident) {
                        return Ok(CdlScalar::Float {
                            raw: if neg { format!("-{ident}") } else { ident },
                            value: if neg { -val } else { val },
                            is_f32,
                            span,
                        });
                    }
                    return Err(
                        self.err(span, format!("unexpected sign before identifier '{ident}'"))
                    );
                }
                if ident == "_" {
                    Ok(CdlScalar::Fill(span))
                } else if let Some((val, is_f32)) = parse_special_float(&ident) {
                    Ok(CdlScalar::Float {
                        raw: ident,
                        value: val,
                        is_f32,
                        span,
                    })
                } else {
                    Ok(CdlScalar::Ident(ident, span))
                }
            }
            TokenKind::Str(bytes) if sign.is_none() => match String::from_utf8(bytes) {
                Ok(s) => Ok(CdlScalar::Str(s, span)),
                Err(err) => Ok(CdlScalar::RawStr(err.into_bytes(), span)),
            },
            TokenKind::Char(b) if sign.is_none() => Ok(CdlScalar::Char(b, span)),
            TokenKind::Hex(bytes, _) if sign.is_none() => Ok(CdlScalar::OpaqueHex(bytes, span)),
            _ => Err(self.err(span, "expected literal value")),
        }
    }

    fn parse_nonneg_u64(&mut self, what: &str) -> Result<u64> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Int {
                unsigned_value: Some(u),
                suffix:
                    IntSuffix::None
                    | IntSuffix::Int
                    | IntSuffix::UInt
                    | IntSuffix::Int64
                    | IntSuffix::UInt64,
                ..
            } => u64::try_from(u)
                .map_err(|_| self.err(tok.span, format!("{what} '{u}' exceeds u64 capacity"))),
            _ => Err(self.err(
                tok.span,
                format!("expected non-negative integer for {what}"),
            )),
        }
    }

    fn parse_signed_i128(&mut self, what: &str) -> Result<i128> {
        let neg = if self.peek().kind == TokenKind::Minus {
            self.bump();
            true
        } else {
            if self.peek().kind == TokenKind::Plus {
                self.bump();
            }
            false
        };
        let tok = self.bump();
        match tok.kind {
            TokenKind::Int { value, .. } => {
                if neg {
                    value
                        .checked_neg()
                        .ok_or_else(|| self.err(tok.span, format!("{what} overflows i128")))
                } else {
                    Ok(value)
                }
            }
            _ => Err(self.err(tok.span, format!("expected integer for {what}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    None,
    Types,
    Dimensions,
    Variables,
    Data,
}

static EOF_TOKEN: Token = Token {
    kind: TokenKind::Eof,
    span: Span::new(0, 0),
};

fn type_def_name(td: &CdlTypeDef) -> &str {
    match td {
        CdlTypeDef::Compound { name, .. }
        | CdlTypeDef::Enum { name, .. }
        | CdlTypeDef::VLen { name, .. }
        | CdlTypeDef::Opaque { name, .. } => name.as_str(),
    }
}

fn parse_type_ref(raw: &str) -> CdlTypeRef {
    match raw {
        "byte" => CdlTypeRef::Byte,
        "char" => CdlTypeRef::Char,
        "short" => CdlTypeRef::Short,
        "int" | "long" => CdlTypeRef::Int,
        "float" => CdlTypeRef::Float,
        "double" => CdlTypeRef::Double,
        "ubyte" => CdlTypeRef::UByte,
        "ushort" => CdlTypeRef::UShort,
        "uint" => CdlTypeRef::UInt,
        "int64" => CdlTypeRef::Int64,
        "uint64" => CdlTypeRef::UInt64,
        "string" => CdlTypeRef::String,
        other => CdlTypeRef::Named(other.to_string()),
    }
}

pub(crate) fn parse_special_float(ident: &str) -> Option<(f64, bool)> {
    match ident {
        "NaN" | "nan" | "NaNd" | "nand" => Some((f64::NAN, false)),
        "NaNf" | "nanf" => Some((f64::NAN, true)),
        "Infinity" | "infinity" | "Inf" | "inf" | "Infinityd" | "infd" => {
            Some((f64::INFINITY, false))
        }
        "Infinityf" | "infinityf" | "Inff" | "inff" => Some((f64::INFINITY, true)),
        _ => None,
    }
}
