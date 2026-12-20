//! Bounded iterative ODL parser for HDF-EOS5 `StructMetadata.0..N` chunks
//! and GCTP-to-[`CfCrs`] projection translation.

use std::collections::BTreeMap;

use crate::cf::crs::CfCrs;
use crate::error::{Error, Result};
use crate::types::{NcAttribute, NcGroup, NcType};
use crate::NcFile;

use super::{build_crs_from_attrs, f64_attr, f64_vec_attr, str_attr};

/// Explicit resource bounds enforced while scanning and parsing HDF-EOS5 ODL metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OdlLimits {
    /// Maximum concatenated byte length across `StructMetadata.*` chunks.
    pub max_bytes: usize,
    /// Maximum number of `StructMetadata.<index>` chunks inspected from a file.
    pub max_chunks: usize,
    /// Maximum combined nesting depth of `GROUP`/`OBJECT` blocks and `(...)` lists.
    pub max_depth: usize,
    /// Maximum number of lexical tokens accepted.
    pub max_tokens: usize,
    /// Maximum number of assignments, groups, and objects accepted.
    pub max_entries: usize,
    /// Maximum byte length of any single quoted string literal or identifier.
    pub max_string_len: usize,
    /// Maximum number of items allowed inside a single `(...)` list.
    pub max_list_len: usize,
}

impl Default for OdlLimits {
    fn default() -> Self {
        Self {
            max_bytes: 4 * 1024 * 1024,
            max_chunks: 128,
            max_depth: 32,
            max_tokens: 100_000,
            max_entries: 50_000,
            max_string_len: 65_536,
            max_list_len: 4_096,
        }
    }
}

impl OdlLimits {
    /// Validate that every configured limit is strictly positive.
    pub fn validate(&self) -> Result<()> {
        let checks = [
            ("max_bytes", self.max_bytes),
            ("max_chunks", self.max_chunks),
            ("max_depth", self.max_depth),
            ("max_tokens", self.max_tokens),
            ("max_entries", self.max_entries),
            ("max_string_len", self.max_string_len),
            ("max_list_len", self.max_list_len),
        ];
        for (name, val) in checks {
            if val == 0 {
                return Err(Error::InvalidData(format!(
                    "ODL limit '{name}' must be >= 1, got 0"
                )));
            }
        }
        Ok(())
    }
}

/// Scalar or list value inside an ODL assignment.
#[derive(Debug, Clone, PartialEq)]
pub enum OdlValue {
    String(String),
    Number(f64),
    Ident(String),
    List(Vec<OdlValue>),
}

impl OdlValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) | Self::Ident(s) => Some(s.as_str()),
            Self::Number(_) | Self::List(_) => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[OdlValue]> {
        match self {
            Self::List(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    fn as_f64_vec(&self, label: &str) -> Result<Vec<f64>> {
        let Some(items) = self.as_list() else {
            return Err(Error::InvalidData(format!(
                "HDF-EOS5 '{label}' must be a numeric list"
            )));
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let Some(v) = item.as_f64() else {
                return Err(Error::InvalidData(format!(
                    "HDF-EOS5 '{label}' contains a non-numeric element"
                )));
            };
            out.push(v);
        }
        Ok(out)
    }

    fn as_point2(&self, label: &str) -> Result<[f64; 2]> {
        let vals = self.as_f64_vec(label)?;
        if vals.len() != 2 {
            return Err(Error::InvalidData(format!(
                "HDF-EOS5 '{label}' must contain exactly 2 coordinates, got {}",
                vals.len()
            )));
        }
        Ok([vals[0], vals[1]])
    }

    fn as_u64(&self, label: &str) -> Result<u64> {
        let Some(v) = self.as_f64() else {
            return Err(Error::InvalidData(format!(
                "HDF-EOS5 '{label}' must be a numeric integer"
            )));
        };
        if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v >= 18_446_744_073_709_551_616.0 {
            return Err(Error::InvalidData(format!(
                "HDF-EOS5 '{label}' must be a non-negative integer, got {v}"
            )));
        }
        Ok(v as u64)
    }

    fn as_i32(&self, label: &str) -> Result<i32> {
        let Some(v) = self.as_f64() else {
            return Err(Error::InvalidData(format!(
                "HDF-EOS5 '{label}' must be an integer"
            )));
        };
        if !v.is_finite() || v.fract() != 0.0 || v < f64::from(i32::MIN) || v > f64::from(i32::MAX)
        {
            return Err(Error::InvalidData(format!(
                "HDF-EOS5 '{label}' value {v} is out of i32 range"
            )));
        }
        Ok(v as i32)
    }
}

/// One ODL `GROUP` or `OBJECT` node preserving child insertion order via `Vec` pairs.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OdlNode {
    pub values: BTreeMap<String, OdlValue>,
    pub groups: Vec<(String, OdlNode)>,
    pub objects: Vec<(String, OdlNode)>,
}

impl OdlNode {
    pub fn get(&self, key: &str) -> Option<&OdlValue> {
        self.values.get(key).or_else(|| {
            self.values
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v)
        })
    }

    pub fn get_group(&self, name: &str) -> Option<&OdlNode> {
        self.groups
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, node)| node)
    }
}

/// Parsed ODL document root.
#[derive(Debug, Clone, PartialEq)]
pub struct OdlDocument {
    pub root: OdlNode,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    Str(String),
    Number(f64),
    Equals,
    LParen,
    RParen,
    Comma,
}

struct Lexer<'a> {
    bytes: &'a [u8],
    pos: usize,
    tokens_emitted: usize,
    limits: &'a OdlLimits,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str, limits: &'a OdlLimits) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            tokens_emitted: 0,
            limits,
        }
    }

    fn count_token(&mut self) -> Result<()> {
        self.tokens_emitted = self
            .tokens_emitted
            .checked_add(1)
            .ok_or_else(|| Error::InvalidData("ODL token count overflow".into()))?;
        if self.tokens_emitted > self.limits.max_tokens {
            return Err(Error::InvalidData(format!(
                "ODL token limit exceeded ({})",
                self.limits.max_tokens
            )));
        }
        Ok(())
    }

    fn skip_ws_and_comments(&mut self) -> Result<()> {
        loop {
            while let Some(&b) = self.bytes.get(self.pos) {
                if b.is_ascii_whitespace() || b == 0 {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.bytes.get(self.pos) == Some(&b'/')
                && self.bytes.get(self.pos + 1) == Some(&b'*')
            {
                self.pos += 2;
                let mut closed = false;
                while self.pos + 1 < self.bytes.len() {
                    if self.bytes[self.pos] == b'*' && self.bytes[self.pos + 1] == b'/' {
                        self.pos += 2;
                        closed = true;
                        break;
                    }
                    self.pos += 1;
                }
                if !closed {
                    return Err(Error::InvalidData("unclosed ODL block comment".into()));
                }
            } else {
                break;
            }
        }
        Ok(())
    }

    fn next_token(&mut self) -> Result<Option<Token>> {
        self.skip_ws_and_comments()?;
        let Some(&b) = self.bytes.get(self.pos) else {
            return Ok(None);
        };
        let token = match b {
            b'=' => {
                self.pos += 1;
                Token::Equals
            }
            b'(' => {
                self.pos += 1;
                Token::LParen
            }
            b')' => {
                self.pos += 1;
                Token::RParen
            }
            b',' => {
                self.pos += 1;
                Token::Comma
            }
            b'"' => self.read_string()?,
            b'+' | b'-' | b'0'..=b'9' => self.read_number()?,
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => self.read_ident()?,
            other => {
                return Err(Error::InvalidData(format!(
                    "unexpected byte 0x{other:02x} in ODL at offset {}",
                    self.pos
                )));
            }
        };
        self.count_token()?;
        Ok(Some(token))
    }

    fn read_string(&mut self) -> Result<Token> {
        self.pos += 1;
        let mut out = Vec::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            if b == b'"' {
                let s = String::from_utf8(out)
                    .map_err(|_| Error::InvalidData("invalid UTF-8 in ODL string".into()))?;
                return Ok(Token::Str(s));
            }
            let ch = if b == b'\\' {
                let Some(&escaped) = self.bytes.get(self.pos) else {
                    return Err(Error::InvalidData(
                        "unterminated escape in ODL string".into(),
                    ));
                };
                self.pos += 1;
                match escaped {
                    b'"' => b'"',
                    b'\\' => b'\\',
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    other => other,
                }
            } else {
                b
            };
            if out.len() >= self.limits.max_string_len {
                return Err(Error::InvalidData(format!(
                    "ODL string exceeds max_string_len ({})",
                    self.limits.max_string_len
                )));
            }
            out.push(ch);
        }
        Err(Error::InvalidData("unclosed ODL string literal".into()))
    }

    fn read_ident(&mut self) -> Result<Token> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'.' {
                self.pos += 1;
                if self.pos - start > self.limits.max_string_len {
                    return Err(Error::InvalidData(format!(
                        "ODL identifier exceeds max_string_len ({})",
                        self.limits.max_string_len
                    )));
                }
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| Error::InvalidData("invalid UTF-8 in ODL identifier".into()))?;
        Ok(Token::Ident(s.to_string()))
    }

    fn read_number(&mut self) -> Result<Token> {
        let start = self.pos;
        if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if self.pos == digits_start
            || (self.pos == digits_start + 1 && self.bytes[digits_start] == b'.')
        {
            return Err(Error::InvalidData(format!(
                "invalid ODL numeric literal at offset {start}"
            )));
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(Error::InvalidData(format!(
                    "missing exponent digits in ODL number at offset {start}"
                )));
            }
        }
        if self.pos - start > self.limits.max_string_len {
            return Err(Error::InvalidData(format!(
                "ODL numeric literal exceeds max_string_len ({})",
                self.limits.max_string_len
            )));
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| Error::InvalidData("invalid UTF-8 in ODL number".into()))?;
        let val: f64 = raw
            .parse()
            .map_err(|_| Error::InvalidData(format!("invalid ODL number '{raw}'")))?;
        if !val.is_finite() {
            return Err(Error::InvalidData(format!("non-finite ODL number '{raw}'")));
        }
        Ok(Token::Number(val))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Group,
    Object,
}

struct ContainerFrame {
    kind: BlockKind,
    name: String,
    node: OdlNode,
}

/// Parse an ODL document iteratively under explicit resource bounds.
pub fn parse_odl(input: &str, limits: &OdlLimits) -> Result<OdlDocument> {
    limits.validate()?;
    if input.len() > limits.max_bytes {
        return Err(Error::InvalidData(format!(
            "ODL input size {} bytes exceeds max_bytes ({})",
            input.len(),
            limits.max_bytes
        )));
    }

    let mut lexer = Lexer::new(input, limits);
    let mut stack: Vec<ContainerFrame> = Vec::new();
    let mut root = OdlNode::default();
    let mut entries = 0usize;
    let mut saw_end = false;

    while let Some(tok) = lexer.next_token()? {
        let key = match tok {
            Token::Ident(name) => name,
            other => {
                return Err(Error::InvalidData(format!(
                    "expected ODL identifier, got {other:?}"
                )));
            }
        };
        if saw_end {
            return Err(Error::InvalidData(format!(
                "unexpected token '{key}' after ODL END"
            )));
        }
        if key.eq_ignore_ascii_case("END") {
            if !stack.is_empty() {
                return Err(Error::InvalidData(
                    "ODL END encountered with unclosed GROUP/OBJECT".into(),
                ));
            }
            saw_end = true;
            continue;
        }

        let Some(Token::Equals) = lexer.next_token()? else {
            return Err(Error::InvalidData(format!(
                "expected '=' after ODL key '{key}'"
            )));
        };

        if key.eq_ignore_ascii_case("GROUP") || key.eq_ignore_ascii_case("OBJECT") {
            let kind = if key.eq_ignore_ascii_case("GROUP") {
                BlockKind::Group
            } else {
                BlockKind::Object
            };
            entries = increment_bounded(entries, limits.max_entries, "ODL entry")?;
            let next_depth = stack
                .len()
                .checked_add(1)
                .ok_or_else(|| Error::InvalidData("ODL nesting depth overflow".into()))?;
            if next_depth > limits.max_depth {
                return Err(Error::InvalidData(format!(
                    "ODL nesting depth exceeds max_depth ({})",
                    limits.max_depth
                )));
            }
            let name = match lexer.next_token()? {
                Some(Token::Ident(s) | Token::Str(s)) => s,
                other => {
                    return Err(Error::InvalidData(format!(
                        "expected block name after '{key}=', got {other:?}"
                    )));
                }
            };
            stack.push(ContainerFrame {
                kind,
                name,
                node: OdlNode::default(),
            });
            continue;
        }

        if key.eq_ignore_ascii_case("END_GROUP") || key.eq_ignore_ascii_case("END_OBJECT") {
            let expected_kind = if key.eq_ignore_ascii_case("END_GROUP") {
                BlockKind::Group
            } else {
                BlockKind::Object
            };
            let close_name = match lexer.next_token()? {
                Some(Token::Ident(s) | Token::Str(s)) => s,
                other => {
                    return Err(Error::InvalidData(format!(
                        "expected block name after '{key}=', got {other:?}"
                    )));
                }
            };
            let Some(frame) = stack.pop() else {
                return Err(Error::InvalidData(format!(
                    "unexpected '{key}={close_name}' without matching open block"
                )));
            };
            if frame.kind != expected_kind || !frame.name.eq_ignore_ascii_case(&close_name) {
                return Err(Error::InvalidData(format!(
                    "mismatched ODL closing tag '{key}={close_name}' for open block '{}'",
                    frame.name
                )));
            }
            let parent = stack.last_mut().map_or(&mut root, |f| &mut f.node);
            match frame.kind {
                BlockKind::Group => parent.groups.push((frame.name, frame.node)),
                BlockKind::Object => parent.objects.push((frame.name, frame.node)),
            }
            continue;
        }

        entries = increment_bounded(entries, limits.max_entries, "ODL entry")?;
        let val = parse_odl_value(&mut lexer, limits, stack.len())?;
        let target = stack.last_mut().map_or(&mut root, |f| &mut f.node);
        target.values.insert(key, val);
    }

    if let Some(open) = stack.last() {
        return Err(Error::InvalidData(format!(
            "unclosed ODL block '{}' at EOF",
            open.name
        )));
    }
    Ok(OdlDocument { root })
}

fn increment_bounded(current: usize, limit: usize, label: &str) -> Result<usize> {
    let next = current
        .checked_add(1)
        .ok_or_else(|| Error::InvalidData(format!("{label} count overflow")))?;
    if next > limit {
        return Err(Error::InvalidData(format!(
            "{label} limit exceeded ({limit})"
        )));
    }
    Ok(next)
}

fn parse_odl_value(
    lexer: &mut Lexer<'_>,
    limits: &OdlLimits,
    base_depth: usize,
) -> Result<OdlValue> {
    let first = lexer
        .next_token()?
        .ok_or_else(|| Error::InvalidData("unexpected EOF while reading ODL value".into()))?;
    match first {
        Token::Str(s) => Ok(OdlValue::String(s)),
        Token::Number(n) => Ok(OdlValue::Number(n)),
        Token::Ident(s) => Ok(OdlValue::Ident(s)),
        Token::LParen => {
            let mut list_stack: Vec<(Vec<OdlValue>, bool)> = Vec::new();
            if base_depth.saturating_add(1) > limits.max_depth {
                return Err(Error::InvalidData(format!(
                    "ODL list nesting exceeds max_depth ({})",
                    limits.max_depth
                )));
            }
            // bool tracks whether the frame expects an element (true) or comma/')' (false).
            list_stack.push((Vec::new(), true));

            while let Some(tok) = lexer.next_token()? {
                let Some((items, expect_item)) = list_stack.last_mut() else {
                    break;
                };
                match tok {
                    Token::RParen => {
                        if *expect_item && !items.is_empty() {
                            return Err(Error::InvalidData("trailing comma in ODL list".into()));
                        }
                        let (finished, _) = list_stack
                            .pop()
                            .ok_or_else(|| Error::InvalidData("ODL list stack underflow".into()))?;
                        let val = OdlValue::List(finished);
                        if let Some((parent, parent_expect)) = list_stack.last_mut() {
                            if parent.len() >= limits.max_list_len {
                                return Err(Error::InvalidData(format!(
                                    "ODL list exceeds max_list_len ({})",
                                    limits.max_list_len
                                )));
                            }
                            parent.push(val);
                            *parent_expect = false;
                        } else {
                            return Ok(val);
                        }
                    }
                    Token::Comma => {
                        if *expect_item {
                            return Err(Error::InvalidData("unexpected comma in ODL list".into()));
                        }
                        *expect_item = true;
                    }
                    Token::LParen => {
                        if !*expect_item {
                            return Err(Error::InvalidData(
                                "expected ',' or ')' before nested ODL list".into(),
                            ));
                        }
                        let total_depth = base_depth
                            .checked_add(list_stack.len())
                            .and_then(|d| d.checked_add(1))
                            .ok_or_else(|| {
                                Error::InvalidData("ODL nesting depth overflow".into())
                            })?;
                        if total_depth > limits.max_depth {
                            return Err(Error::InvalidData(format!(
                                "ODL list nesting exceeds max_depth ({})",
                                limits.max_depth
                            )));
                        }
                        list_stack.push((Vec::new(), true));
                    }
                    Token::Str(s) => {
                        push_list_item(items, expect_item, OdlValue::String(s), limits)?;
                    }
                    Token::Number(n) => {
                        push_list_item(items, expect_item, OdlValue::Number(n), limits)?;
                    }
                    Token::Ident(s) => {
                        push_list_item(items, expect_item, OdlValue::Ident(s), limits)?;
                    }
                    Token::Equals => {
                        return Err(Error::InvalidData("unexpected '=' inside ODL list".into()));
                    }
                }
            }
            Err(Error::InvalidData("unclosed '(' in ODL list".into()))
        }
        other => Err(Error::InvalidData(format!(
            "unexpected token {other:?} in ODL value"
        ))),
    }
}

fn push_list_item(
    items: &mut Vec<OdlValue>,
    expect_item: &mut bool,
    value: OdlValue,
    limits: &OdlLimits,
) -> Result<()> {
    if !*expect_item {
        return Err(Error::InvalidData(
            "expected ',' or ')' between ODL list elements".into(),
        ));
    }
    if items.len() >= limits.max_list_len {
        return Err(Error::InvalidData(format!(
            "ODL list exceeds max_list_len ({})",
            limits.max_list_len
        )));
    }
    items.push(value);
    *expect_item = false;
    Ok(())
}

/// USGS GCTP / HDF-EOS5 projection identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GctpProjection {
    Geo,
    Albers,
    LambertConformalConic,
    Mercator,
    PolarStereographic,
    TransverseMercator,
    Stereographic,
    LambertAzimuthalEqualArea,
    AzimuthalEquidistant,
    Orthographic,
    VerticalPerspective,
    Sinusoidal,
    ObliqueMercator,
    CylindricalEqualArea,
    Bcea,
    IntegerizedSinusoidal,
    Other(i32),
}

impl GctpProjection {
    /// Parse an HDF-EOS5 projection name (`HE5_GCTP_*`, `GCTP_*`) or numeric GCTP code.
    pub fn from_odl_value(val: &OdlValue) -> Result<Self> {
        match val {
            OdlValue::Number(_) => Ok(Self::from_code(val.as_i32("Projection")?)),
            OdlValue::Ident(s) | OdlValue::String(s) => Self::from_name(s),
            OdlValue::List(_) => Err(Error::InvalidData(
                "HDF-EOS5 'Projection' must be a code or identifier".into(),
            )),
        }
    }

    pub fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Geo,
            3 => Self::Albers,
            4 => Self::LambertConformalConic,
            5 => Self::Mercator,
            6 => Self::PolarStereographic,
            9 => Self::TransverseMercator,
            10 => Self::Stereographic,
            11 => Self::LambertAzimuthalEqualArea,
            12 => Self::AzimuthalEquidistant,
            14 => Self::Orthographic,
            15 => Self::VerticalPerspective,
            16 => Self::Sinusoidal,
            20 => Self::ObliqueMercator,
            97 => Self::CylindricalEqualArea,
            98 => Self::Bcea,
            99 => Self::IntegerizedSinusoidal,
            other => Self::Other(other),
        }
    }

    pub fn from_name(raw: &str) -> Result<Self> {
        let upper = raw.trim().to_ascii_uppercase();
        let short = upper
            .strip_prefix("HE5_GCTP_")
            .or_else(|| upper.strip_prefix("GCTP_"))
            .unwrap_or(&upper);
        let proj = match short {
            "GEO" => Self::Geo,
            "ALBERS" => Self::Albers,
            "LAMCC" | "LCC" => Self::LambertConformalConic,
            "MERCAT" => Self::Mercator,
            "PS" => Self::PolarStereographic,
            "TM" => Self::TransverseMercator,
            "STEREO" => Self::Stereographic,
            "LAMAZ" | "LAZEA" => Self::LambertAzimuthalEqualArea,
            "AZMEQD" => Self::AzimuthalEquidistant,
            "ORTHO" => Self::Orthographic,
            "GVNSP" => Self::VerticalPerspective,
            "SNSOID" => Self::Sinusoidal,
            "HOM" => Self::ObliqueMercator,
            "CEA" => Self::CylindricalEqualArea,
            "BCEA" => Self::Bcea,
            "ISINUS" => Self::IntegerizedSinusoidal,
            other => {
                if let Ok(code) = other.parse::<i32>() {
                    Self::from_code(code)
                } else {
                    return Err(Error::InvalidData(format!(
                        "unrecognized HDF-EOS5 projection '{raw}'"
                    )));
                }
            }
        };
        Ok(proj)
    }

    pub fn code(self) -> i32 {
        match self {
            Self::Geo => 0,
            Self::Albers => 3,
            Self::LambertConformalConic => 4,
            Self::Mercator => 5,
            Self::PolarStereographic => 6,
            Self::TransverseMercator => 9,
            Self::Stereographic => 10,
            Self::LambertAzimuthalEqualArea => 11,
            Self::AzimuthalEquidistant => 12,
            Self::Orthographic => 14,
            Self::VerticalPerspective => 15,
            Self::Sinusoidal => 16,
            Self::ObliqueMercator => 20,
            Self::CylindricalEqualArea => 97,
            Self::Bcea => 98,
            Self::IntegerizedSinusoidal => 99,
            Self::Other(code) => code,
        }
    }
}

/// Convert GCTP packed `DDDMMMSSS.SSS` angle encoding into decimal degrees.
pub fn gctp_dms_to_degrees(packed: f64) -> Result<f64> {
    if !packed.is_finite() {
        return Err(Error::InvalidData(format!(
            "GCTP angle must be finite, got {packed}"
        )));
    }
    let sign = if packed < 0.0 { -1.0 } else { 1.0 };
    let abs = packed.abs();
    let deg = (abs / 1_000_000.0).floor();
    let rem = abs - deg * 1_000_000.0;
    let min = (rem / 1_000.0).floor();
    let sec = rem - min * 1_000.0;
    if min >= 60.0 || sec >= 60.0 {
        return Err(Error::InvalidData(format!(
            "invalid GCTP packed DMS angle {packed}: minutes={min}, seconds={sec}"
        )));
    }
    Ok(sign * (deg + min / 60.0 + sec / 3600.0))
}

fn param_at(params: &[f64], index: usize) -> f64 {
    params.get(index).copied().unwrap_or(0.0)
}

const GCTP_ELLIPSOIDS: &[(i32, f64, f64)] = &[
    (0, 6_378_206.4, 6_356_583.8),
    (1, 6_378_249.145, 6_356_514.869_55),
    (2, 6_377_397.155, 6_356_078.962_84),
    (3, 6_378_157.5, 6_356_772.2),
    (4, 6_378_388.0, 6_356_911.946_13),
    (5, 6_378_135.0, 6_356_750.52),
    (6, 6_377_276.345_2, 6_356_075.413_3),
    (7, 6_378_145.0, 6_356_759.769_356),
    (8, 6_378_137.0, 6_356_752.314_14),
    (9, 6_377_563.396, 6_356_256.91),
    (10, 6_377_304.063, 6_356_103.039),
    (11, 6_377_340.189, 6_356_034.448),
];

fn push_gctp_spheroid_attrs(
    attrs: &mut Vec<NcAttribute>,
    sphere_code: Option<i32>,
    params: &[f64],
) -> Result<()> {
    let p0 = param_at(params, 0);
    let p1 = param_at(params, 1);
    if !p0.is_finite() || !p1.is_finite() || p0 < 0.0 {
        return Err(Error::InvalidData(format!(
            "invalid GCTP ellipsoid parameters ({p0}, {p1})"
        )));
    }
    if p0 > 0.0 {
        if p1 > 0.0 && p1 < 1.0 {
            let one_minus_e2 = 1.0 - p1;
            if one_minus_e2 <= 0.0 {
                return Err(Error::InvalidData(format!(
                    "invalid GCTP eccentricity squared {p1}"
                )));
            }
            attrs.push(f64_attr("semi_major_axis", p0));
            attrs.push(f64_attr("semi_minor_axis", p0 * one_minus_e2.sqrt()));
        } else if p1 > 1.0 {
            attrs.push(f64_attr("semi_major_axis", p0));
            attrs.push(f64_attr("semi_minor_axis", p1));
        } else if p1 == 0.0 {
            attrs.push(f64_attr("earth_radius", p0));
        } else {
            return Err(Error::InvalidData(format!(
                "invalid GCTP semi-minor axis / eccentricity parameter {p1}"
            )));
        }
        return Ok(());
    }

    let Some(code) = sphere_code else {
        return Ok(());
    };
    if code == -1 {
        return Ok(());
    }
    if let Some(&(_, a, b)) = GCTP_ELLIPSOIDS.iter().find(|&&(c, _, _)| c == code) {
        attrs.push(f64_attr("semi_major_axis", a));
        attrs.push(f64_attr("semi_minor_axis", b));
        return Ok(());
    }
    match code {
        12 => {
            attrs.push(f64_attr("semi_major_axis", 6_378_137.0));
            attrs.push(f64_attr("inverse_flattening", 298.257_223_563));
        }
        19 => attrs.push(f64_attr("earth_radius", 6_370_997.0)),
        20 => attrs.push(f64_attr("earth_radius", 6_371_228.0)),
        21 => attrs.push(f64_attr("earth_radius", 6_371_007.181)),
        other => {
            return Err(Error::InvalidData(format!(
                "unsupported HDF-EOS5 SphereCode {other}"
            )));
        }
    }
    Ok(())
}

/// Translate an HDF-EOS5 GCTP projection code, `ProjParams`, and `SphereCode`
/// into a validated [`CfCrs`]. Returns `Ok(None)` for unsupported `Other` codes.
pub fn gctp_to_cf_crs(
    projection: GctpProjection,
    proj_params: &[f64],
    sphere_code: Option<i32>,
) -> Result<Option<CfCrs>> {
    let mut attrs = Vec::new();
    match projection {
        GctpProjection::Geo => {
            attrs.push(str_attr("grid_mapping_name", "latitude_longitude"));
        }
        GctpProjection::Albers | GctpProjection::LambertConformalConic => {
            let name = if matches!(projection, GctpProjection::Albers) {
                "albers_conical_equal_area"
            } else {
                "lambert_conformal_conic"
            };
            attrs.push(str_attr("grid_mapping_name", name));
            let sp1 = gctp_dms_to_degrees(param_at(proj_params, 2))?;
            let sp2 = gctp_dms_to_degrees(param_at(proj_params, 3))?;
            attrs.push(f64_vec_attr("standard_parallel", vec![sp1, sp2]));
            attrs.push(f64_attr(
                "longitude_of_central_meridian",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            attrs.push(f64_attr(
                "latitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 5))?,
            ));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::Mercator => {
            attrs.push(str_attr("grid_mapping_name", "mercator"));
            attrs.push(f64_attr(
                "longitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            attrs.push(f64_vec_attr(
                "standard_parallel",
                vec![gctp_dms_to_degrees(param_at(proj_params, 5))?],
            ));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::PolarStereographic => {
            let lat_ts = gctp_dms_to_degrees(param_at(proj_params, 5))?;
            attrs.push(str_attr("grid_mapping_name", "polar_stereographic"));
            attrs.push(f64_attr(
                "straight_vertical_longitude_from_pole",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            attrs.push(f64_attr(
                "latitude_of_projection_origin",
                if lat_ts >= 0.0 { 90.0 } else { -90.0 },
            ));
            attrs.push(f64_vec_attr("standard_parallel", vec![lat_ts]));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::TransverseMercator => {
            attrs.push(str_attr("grid_mapping_name", "transverse_mercator"));
            attrs.push(f64_attr(
                "scale_factor_at_central_meridian",
                param_at(proj_params, 2),
            ));
            attrs.push(f64_attr(
                "longitude_of_central_meridian",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            attrs.push(f64_attr(
                "latitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 5))?,
            ));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::Stereographic
        | GctpProjection::LambertAzimuthalEqualArea
        | GctpProjection::AzimuthalEquidistant
        | GctpProjection::Orthographic => {
            let name = match projection {
                GctpProjection::Stereographic => "stereographic",
                GctpProjection::LambertAzimuthalEqualArea => "lambert_azimuthal_equal_area",
                GctpProjection::AzimuthalEquidistant => "azimuthal_equidistant",
                _ => "orthographic",
            };
            attrs.push(str_attr("grid_mapping_name", name));
            attrs.push(f64_attr(
                "longitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            attrs.push(f64_attr(
                "latitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 5))?,
            ));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::VerticalPerspective => {
            attrs.push(str_attr("grid_mapping_name", "vertical_perspective"));
            attrs.push(f64_attr(
                "perspective_point_height",
                param_at(proj_params, 2),
            ));
            attrs.push(f64_attr(
                "longitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            attrs.push(f64_attr(
                "latitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 5))?,
            ));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::Sinusoidal | GctpProjection::IntegerizedSinusoidal => {
            attrs.push(str_attr("grid_mapping_name", "sinusoidal"));
            attrs.push(f64_attr(
                "longitude_of_central_meridian",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::ObliqueMercator => {
            attrs.push(str_attr("grid_mapping_name", "oblique_mercator"));
            attrs.push(f64_attr(
                "scale_factor_at_projection_origin",
                param_at(proj_params, 2),
            ));
            attrs.push(f64_attr(
                "azimuth_of_central_line",
                gctp_dms_to_degrees(param_at(proj_params, 3))?,
            ));
            attrs.push(f64_attr(
                "longitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            attrs.push(f64_attr(
                "latitude_of_projection_origin",
                gctp_dms_to_degrees(param_at(proj_params, 5))?,
            ));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::CylindricalEqualArea | GctpProjection::Bcea => {
            attrs.push(str_attr(
                "grid_mapping_name",
                "lambert_cylindrical_equal_area",
            ));
            attrs.push(f64_attr(
                "longitude_of_central_meridian",
                gctp_dms_to_degrees(param_at(proj_params, 4))?,
            ));
            attrs.push(f64_vec_attr(
                "standard_parallel",
                vec![gctp_dms_to_degrees(param_at(proj_params, 5))?],
            ));
            push_false_origin(&mut attrs, proj_params);
        }
        GctpProjection::Other(_) => return Ok(None),
    }

    push_gctp_spheroid_attrs(&mut attrs, sphere_code, proj_params)?;
    attrs.push(f64_attr(
        "gctp_projection_code",
        f64::from(projection.code()),
    ));
    if !proj_params.is_empty() {
        attrs.push(f64_vec_attr("gctp_proj_params", proj_params.to_vec()));
    }
    if let Some(code) = sphere_code {
        attrs.push(f64_attr("gctp_sphere_code", f64::from(code)));
    }
    build_crs_from_attrs("hdfeos5_crs", attrs).map(Some)
}

fn push_false_origin(attrs: &mut Vec<NcAttribute>, proj_params: &[f64]) {
    attrs.push(f64_attr("false_easting", param_at(proj_params, 6)));
    attrs.push(f64_attr("false_northing", param_at(proj_params, 7)));
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HdfEos5Dimension {
    pub name: String,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HdfEos5Field {
    pub name: String,
    pub dims: Vec<String>,
    pub data_type: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HdfEos5Grid {
    pub name: String,
    pub x_dim: Option<u64>,
    pub y_dim: Option<u64>,
    pub upper_left_point_mtrs: Option<[f64; 2]>,
    pub lower_right_mtrs: Option<[f64; 2]>,
    pub projection: Option<GctpProjection>,
    pub proj_params: Vec<f64>,
    pub sphere_code: Option<i32>,
    pub origin: Option<String>,
    pub pixel_registration: Option<String>,
    pub dimensions: Vec<HdfEos5Dimension>,
    pub data_fields: Vec<HdfEos5Field>,
    pub crs: Option<CfCrs>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HdfEos5Swath {
    pub name: String,
    pub dimensions: Vec<HdfEos5Dimension>,
    pub geo_fields: Vec<HdfEos5Field>,
    pub data_fields: Vec<HdfEos5Field>,
    pub projection: Option<GctpProjection>,
    pub proj_params: Vec<f64>,
    pub sphere_code: Option<i32>,
    pub crs: Option<CfCrs>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HdfEos5PointLevel {
    pub name: String,
    pub fields: Vec<HdfEos5Field>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HdfEos5Point {
    pub name: String,
    pub levels: Vec<HdfEos5PointLevel>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct HdfEos5Metadata {
    pub grids: Vec<HdfEos5Grid>,
    pub swaths: Vec<HdfEos5Swath>,
    pub points: Vec<HdfEos5Point>,
}

fn extract_dimensions(node: &OdlNode) -> Result<Vec<HdfEos5Dimension>> {
    let Some(dim_group) = node.get_group("Dimension") else {
        return Ok(Vec::new());
    };
    let mut dims = Vec::with_capacity(dim_group.objects.len());
    for (_, obj) in &dim_group.objects {
        let Some(name) = obj.get("DimensionName").and_then(OdlValue::as_str) else {
            continue;
        };
        let size = obj
            .get("Size")
            .map(|v| v.as_u64("Size"))
            .transpose()?
            .ok_or_else(|| {
                Error::InvalidData(format!("HDF-EOS5 dimension '{name}' missing Size"))
            })?;
        dims.push(HdfEos5Dimension {
            name: name.to_string(),
            size,
        });
    }
    Ok(dims)
}

fn extract_fields(node: &OdlNode, group_name: &str, name_key: &str) -> Vec<HdfEos5Field> {
    let Some(field_group) = node.get_group(group_name) else {
        return Vec::new();
    };
    let mut fields = Vec::with_capacity(field_group.objects.len());
    for (_, obj) in &field_group.objects {
        let Some(name) = obj.get(name_key).and_then(OdlValue::as_str) else {
            continue;
        };
        let dims = obj
            .get("DimList")
            .and_then(OdlValue::as_list)
            .map(|items| {
                items
                    .iter()
                    .filter_map(OdlValue::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let data_type = obj
            .get("DataType")
            .and_then(OdlValue::as_str)
            .map(str::to_string);
        fields.push(HdfEos5Field {
            name: name.to_string(),
            dims,
            data_type,
        });
    }
    fields
}

struct ExtractedProjection {
    projection: Option<GctpProjection>,
    proj_params: Vec<f64>,
    sphere_code: Option<i32>,
    crs: Option<CfCrs>,
}

fn extract_projection(node: &OdlNode) -> Result<ExtractedProjection> {
    let projection = node
        .get("Projection")
        .map(GctpProjection::from_odl_value)
        .transpose()?;
    let proj_params = node
        .get("ProjParams")
        .map(|v| v.as_f64_vec("ProjParams"))
        .transpose()?
        .unwrap_or_default();
    let sphere_code = node
        .get("SphereCode")
        .map(|v| v.as_i32("SphereCode"))
        .transpose()?;
    let crs = match projection {
        Some(proj) => gctp_to_cf_crs(proj, &proj_params, sphere_code)?,
        None => None,
    };
    Ok(ExtractedProjection {
        projection,
        proj_params,
        sphere_code,
        crs,
    })
}

/// Parse one `StructMetadata.0` string into typed Grid, Swath, and Point metadata.
pub fn parse_struct_metadata(raw: &str, limits: &OdlLimits) -> Result<HdfEos5Metadata> {
    let doc = parse_odl(raw, limits)?;
    let mut metadata = HdfEos5Metadata::default();

    if let Some(grid_structure) = doc.root.get_group("GridStructure") {
        for (fallback_name, grid_node) in &grid_structure.groups {
            let name = grid_node
                .get("GridName")
                .and_then(OdlValue::as_str)
                .unwrap_or(fallback_name)
                .to_string();
            let x_dim = grid_node
                .get("XDim")
                .map(|v| v.as_u64("XDim"))
                .transpose()?;
            let y_dim = grid_node
                .get("YDim")
                .map(|v| v.as_u64("YDim"))
                .transpose()?;
            let upper_left_point_mtrs = grid_node
                .get("UpperLeftPointMtrs")
                .map(|v| v.as_point2("UpperLeftPointMtrs"))
                .transpose()?;
            let lower_right_mtrs = grid_node
                .get("LowerRightMtrs")
                .map(|v| v.as_point2("LowerRightMtrs"))
                .transpose()?;
            let proj = extract_projection(grid_node)?;
            metadata.grids.push(HdfEos5Grid {
                name,
                x_dim,
                y_dim,
                upper_left_point_mtrs,
                lower_right_mtrs,
                projection: proj.projection,
                proj_params: proj.proj_params,
                sphere_code: proj.sphere_code,
                origin: grid_node
                    .get("GridOrigin")
                    .and_then(OdlValue::as_str)
                    .map(str::to_string),
                pixel_registration: grid_node
                    .get("PixelRegistration")
                    .and_then(OdlValue::as_str)
                    .map(str::to_string),
                dimensions: extract_dimensions(grid_node)?,
                data_fields: extract_fields(grid_node, "DataField", "DataFieldName"),
                crs: proj.crs,
            });
        }
    }

    if let Some(swath_structure) = doc.root.get_group("SwathStructure") {
        for (fallback_name, swath_node) in &swath_structure.groups {
            let name = swath_node
                .get("SwathName")
                .and_then(OdlValue::as_str)
                .unwrap_or(fallback_name)
                .to_string();
            let proj = extract_projection(swath_node)?;
            metadata.swaths.push(HdfEos5Swath {
                name,
                dimensions: extract_dimensions(swath_node)?,
                geo_fields: extract_fields(swath_node, "GeoField", "GeoFieldName"),
                data_fields: extract_fields(swath_node, "DataField", "DataFieldName"),
                projection: proj.projection,
                proj_params: proj.proj_params,
                sphere_code: proj.sphere_code,
                crs: proj.crs,
            });
        }
    }

    if let Some(point_structure) = doc.root.get_group("PointStructure") {
        for (fallback_name, point_node) in &point_structure.groups {
            let name = point_node
                .get("PointName")
                .and_then(OdlValue::as_str)
                .unwrap_or(fallback_name)
                .to_string();
            let mut levels = Vec::new();
            for (level_fallback, level_node) in &point_node.groups {
                let level_name = level_node
                    .get("LevelName")
                    .and_then(OdlValue::as_str)
                    .unwrap_or(level_fallback)
                    .to_string();
                levels.push(HdfEos5PointLevel {
                    name: level_name,
                    fields: extract_fields(level_node, "DataField", "DataFieldName"),
                });
            }
            metadata.points.push(HdfEos5Point { name, levels });
        }
    }

    Ok(metadata)
}

/// Concatenate ordered `StructMetadata.0..N` chunks (trimming trailing NUL padding per chunk)
/// under `limits` and parse the resulting HDF-EOS5 metadata.
pub fn parse_struct_metadata_chunks(
    chunks: &[&str],
    limits: &OdlLimits,
) -> Result<HdfEos5Metadata> {
    limits.validate()?;
    if chunks.len() > limits.max_chunks {
        return Err(Error::InvalidData(format!(
            "StructMetadata chunk count {} exceeds max_chunks ({})",
            chunks.len(),
            limits.max_chunks
        )));
    }
    let mut combined = String::new();
    for chunk in chunks {
        let trimmed = chunk.trim_end_matches('\0');
        let next_len = combined
            .len()
            .checked_add(trimmed.len())
            .ok_or_else(|| Error::InvalidData("StructMetadata size overflow".into()))?;
        if next_len > limits.max_bytes {
            return Err(Error::InvalidData(format!(
                "concatenated StructMetadata exceeds max_bytes ({})",
                limits.max_bytes
            )));
        }
        combined.push_str(trimmed);
    }
    parse_struct_metadata(&combined, limits)
}

fn find_struct_metadata_group(root: &NcGroup) -> Option<(&str, &NcGroup)> {
    if let Some(group) = root
        .groups
        .iter()
        .find(|g| g.name.eq_ignore_ascii_case("HDFEOS INFORMATION"))
    {
        return Some((group.name.as_str(), group));
    }
    root.variables
        .iter()
        .any(|v| v.name == "StructMetadata.0")
        .then_some(("", root))
}

/// Read and parse `HDFEOS INFORMATION/StructMetadata.0..N` from an opened [`NcFile`].
///
/// Returns `Ok(None)` when no `StructMetadata.0` variable is present.
pub fn parse_hdfeos5_from_file(
    file: &NcFile,
    limits: &OdlLimits,
) -> Result<Option<HdfEos5Metadata>> {
    limits.validate()?;
    let root = file.root_group()?;
    let Some((group_path, group)) = find_struct_metadata_group(root) else {
        return Ok(None);
    };

    let mut combined = String::new();
    for idx in 0..limits.max_chunks {
        let var_name = format!("StructMetadata.{idx}");
        let Some(var) = group.variables.iter().find(|v| v.name == var_name) else {
            break;
        };
        let full_path = if group_path.is_empty() {
            var_name.clone()
        } else {
            format!("{group_path}/{var_name}")
        };
        let elem_count = usize::try_from(var.num_elements()?).map_err(|_| {
            Error::InvalidData(format!("'{full_path}' element count exceeds usize"))
        })?;
        if (var.dtype == NcType::Char || var.dtype == NcType::UByte)
            && combined.len().saturating_add(elem_count) > limits.max_bytes
        {
            return Err(Error::InvalidData(format!(
                "StructMetadata '{full_path}' exceeds max_bytes ({})",
                limits.max_bytes
            )));
        }
        let chunk_str = match var.dtype {
            NcType::Char => {
                let raw = file.read_char_bytes(&full_path)?;
                utf8_trim_trailing_nul(raw.into_iter().collect(), &full_path)?
            }
            NcType::UByte => {
                let raw = file.read_variable::<u8>(&full_path)?;
                utf8_trim_trailing_nul(raw.into_iter().collect(), &full_path)?
            }
            NcType::String => file.read_variable_as_string(&full_path)?,
            ref other => {
                return Err(Error::InvalidData(format!(
                    "unsupported StructMetadata dtype {other:?} for '{full_path}'"
                )));
            }
        };
        let trimmed = chunk_str.trim_end_matches('\0');
        let next_len = combined
            .len()
            .checked_add(trimmed.len())
            .ok_or_else(|| Error::InvalidData("StructMetadata total size overflow".into()))?;
        if next_len > limits.max_bytes {
            return Err(Error::InvalidData(format!(
                "concatenated StructMetadata exceeds max_bytes ({})",
                limits.max_bytes
            )));
        }
        combined.push_str(trimmed);
    }

    if combined.is_empty() {
        return Ok(None);
    }
    parse_struct_metadata(&combined, limits).map(Some)
}

fn utf8_trim_trailing_nul(mut bytes: Vec<u8>, label: &str) -> Result<String> {
    let end = bytes.iter().rposition(|&b| b != 0).map_or(0, |pos| pos + 1);
    bytes.truncate(end);
    String::from_utf8(bytes)
        .map_err(|_| Error::InvalidData(format!("'{label}' contains invalid UTF-8")))
}
