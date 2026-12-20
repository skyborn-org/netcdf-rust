//! Minimal safe XML DOM parser for DAP4 DMR metadata and error documents.

use crate::error::{Error, Result};
use crate::limits::DapLimits;

/// Parsed XML element node preserving child order and raw attributes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlElement {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub text: String,
    pub children: Vec<XmlElement>,
    /// Verbatim source slice between the start tag `>` and matching end tag `</...>`.
    pub raw_inner: String,
}

impl XmlElement {
    /// Return the local element name without any XML namespace prefix.
    pub fn local_name(&self) -> &str {
        self.name
            .rsplit_once(':')
            .map_or(self.name.as_str(), |(_, local)| local)
    }

    /// Lookup an attribute value by exact name (or local name suffix).
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name || k.rsplit_once(':').is_some_and(|(_, local)| local == name))
            .map(|(_, v)| v.as_str())
    }

    /// Iterate direct child elements whose local name matches `name`.
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a XmlElement> {
        self.children
            .iter()
            .filter(move |child| child.local_name() == name)
    }
}

/// Parse an XML document into its root [`XmlElement`], rejecting DTD entity definitions
/// and enforcing `limits.max_xml_depth` and `limits.max_response_bytes`.
pub fn parse_xml(input: &str, limits: &DapLimits) -> Result<XmlElement> {
    limits.check_response_bytes(u64::try_from(input.len()).unwrap_or(u64::MAX))?;
    let mut parser = XmlParser {
        input,
        pos: 0,
        limits,
    };
    parser.skip_misc()?;
    let root = parser.parse_element(0)?;
    parser.skip_misc()?;
    if parser.pos != parser.input.len() {
        return Err(Error::InvalidDmr(
            "unexpected trailing content after XML root element".to_string(),
        ));
    }
    Ok(root)
}

struct XmlParser<'a> {
    input: &'a str,
    pos: usize,
    limits: &'a DapLimits,
}

impl<'a> XmlParser<'a> {
    fn rest(&self) -> &'a str {
        self.input.get(self.pos..).unwrap_or("")
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn skip_misc(&mut self) -> Result<()> {
        loop {
            self.skip_ws();
            let rest = self.rest();
            if rest.starts_with("<?") {
                let end = rest.find("?>").ok_or_else(|| {
                    Error::InvalidDmr("unterminated XML processing instruction".to_string())
                })?;
                self.pos += end + 2;
            } else if rest.starts_with("<!--") {
                let end = rest
                    .find("-->")
                    .ok_or_else(|| Error::InvalidDmr("unterminated XML comment".to_string()))?;
                self.pos += end + 3;
            } else if rest.starts_with("<!DOCTYPE") {
                self.skip_doctype()?;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn skip_doctype(&mut self) -> Result<()> {
        let rest = self.rest();
        if rest.contains("<!ENTITY") {
            return Err(Error::InvalidDmr(
                "XML DTD entity declarations are rejected".to_string(),
            ));
        }
        let mut depth = 0usize;
        let mut idx = 0usize;
        for ch in rest.chars() {
            idx += ch.len_utf8();
            match ch {
                '<' => depth += 1,
                '>' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        self.pos += idx;
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        Err(Error::InvalidDmr("unterminated XML DOCTYPE".to_string()))
    }

    fn parse_element(&mut self, depth: usize) -> Result<XmlElement> {
        self.limits.check_xml_depth(depth)?;
        if !self.rest().starts_with('<') {
            return Err(Error::InvalidDmr(
                "expected '<' starting XML element".to_string(),
            ));
        }
        self.pos += 1;
        let name = self.parse_name()?;
        let attrs = self.parse_attrs()?;
        self.skip_ws();

        if self.rest().starts_with("/>") {
            self.pos += 2;
            return Ok(XmlElement {
                name,
                attrs,
                text: String::new(),
                children: Vec::new(),
                raw_inner: String::new(),
            });
        }
        if !self.rest().starts_with('>') {
            return Err(Error::InvalidDmr(format!(
                "expected '>' closing start tag <{name}>"
            )));
        }
        self.pos += 1;
        let inner_start = self.pos;

        let mut text = String::new();
        let mut children = Vec::new();
        let inner_end;
        loop {
            let rest = self.rest();
            if rest.is_empty() {
                return Err(Error::InvalidDmr(format!("unclosed XML element <{name}>")));
            }
            if rest.starts_with("</") {
                inner_end = self.pos;
                self.pos += 2;
                let close_name = self.parse_name()?;
                self.skip_ws();
                if !self.rest().starts_with('>') {
                    return Err(Error::InvalidDmr(format!(
                        "expected '>' closing end tag </{close_name}>"
                    )));
                }
                self.pos += 1;
                if close_name != name {
                    return Err(Error::InvalidDmr(format!(
                        "mismatched XML end tag </{close_name}> for <{name}>"
                    )));
                }
                break;
            }
            if rest.starts_with("<!--") {
                let end = rest
                    .find("-->")
                    .ok_or_else(|| Error::InvalidDmr("unterminated XML comment".to_string()))?;
                self.pos += end + 3;
                continue;
            }
            if rest.starts_with("<![CDATA[") {
                let inner = rest.get(9..).unwrap_or("");
                let end = inner
                    .find("]]>")
                    .ok_or_else(|| Error::InvalidDmr("unterminated CDATA section".to_string()))?;
                text.push_str(inner.get(..end).unwrap_or(""));
                self.pos += 9 + end + 3;
                continue;
            }
            if rest.starts_with("<?") {
                let end = rest.find("?>").ok_or_else(|| {
                    Error::InvalidDmr("unterminated processing instruction".to_string())
                })?;
                self.pos += end + 2;
                continue;
            }
            if rest.starts_with('<') {
                children.push(self.parse_element(depth + 1)?);
            } else {
                let next_lt = rest.find('<').unwrap_or(rest.len());
                let raw = rest.get(..next_lt).unwrap_or("");
                text.push_str(&unescape_xml(raw)?);
                self.pos += next_lt;
            }
        }

        let raw_inner = self
            .input
            .get(inner_start..inner_end)
            .unwrap_or("")
            .to_string();
        Ok(XmlElement {
            name,
            attrs,
            text,
            children,
            raw_inner,
        })
    }

    fn parse_name(&mut self) -> Result<String> {
        let rest = self.rest();
        let mut len = 0usize;
        for ch in rest.chars() {
            if ch.is_whitespace() || matches!(ch, '>' | '/' | '=' | '<') {
                break;
            }
            len += ch.len_utf8();
        }
        if len == 0 {
            return Err(Error::InvalidDmr(
                "empty XML tag or attribute name".to_string(),
            ));
        }
        let name = rest.get(..len).unwrap_or("").to_string();
        self.pos += len;
        Ok(name)
    }

    fn parse_attrs(&mut self) -> Result<Vec<(String, String)>> {
        let mut attrs = Vec::new();
        loop {
            self.skip_ws();
            let rest = self.rest();
            if rest.starts_with('>') || rest.starts_with("/>") {
                break;
            }
            if rest.is_empty() {
                return Err(Error::InvalidDmr(
                    "unexpected EOF in XML start tag".to_string(),
                ));
            }
            let key = self.parse_name()?;
            self.skip_ws();
            if !self.rest().starts_with('=') {
                return Err(Error::InvalidDmr(format!(
                    "expected '=' after XML attribute '{key}'"
                )));
            }
            self.pos += 1;
            self.skip_ws();
            let quote = self
                .rest()
                .chars()
                .next()
                .filter(|&c| c == '"' || c == '\'')
                .ok_or_else(|| {
                    Error::InvalidDmr(format!("expected quoted value for XML attribute '{key}'"))
                })?;
            self.pos += quote.len_utf8();
            let val_rest = self.rest();
            let end = val_rest.find(quote).ok_or_else(|| {
                Error::InvalidDmr(format!("unterminated XML attribute value for '{key}'"))
            })?;
            let val = unescape_xml(val_rest.get(..end).unwrap_or(""))?;
            self.pos += end + quote.len_utf8();
            attrs.push((key, val));
        }
        Ok(attrs)
    }
}

fn unescape_xml(raw: &str) -> Result<String> {
    if !raw.contains('&') {
        return Ok(raw.to_string());
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(rest.get(..amp).unwrap_or(""));
        let after = rest.get(amp + 1..).unwrap_or("");
        let semi = after
            .find(';')
            .ok_or_else(|| Error::InvalidDmr("unterminated XML entity reference".to_string()))?;
        let entity = after.get(..semi).unwrap_or("");
        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            num if num.starts_with('#') => {
                let code =
                    if let Some(hex) = num.strip_prefix("#x").or_else(|| num.strip_prefix("#X")) {
                        u32::from_str_radix(hex, 16).map_err(|_| {
                            Error::InvalidDmr(format!("invalid XML hex entity '&{entity};'"))
                        })?
                    } else {
                        let dec = num.strip_prefix('#').unwrap_or("");
                        dec.parse::<u32>().map_err(|_| {
                            Error::InvalidDmr(format!("invalid XML entity '&{entity};'"))
                        })?
                    };
                let ch = char::from_u32(code).ok_or_else(|| {
                    Error::InvalidDmr(format!("out-of-range XML character entity '&{entity};'"))
                })?;
                out.push(ch);
            }
            other => {
                return Err(Error::InvalidDmr(format!(
                    "unsupported XML entity '&{other};'"
                )));
            }
        }
        rest = after.get(semi + 1..).unwrap_or("");
    }
    out.push_str(rest);
    Ok(out)
}
