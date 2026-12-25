//! Store key validation and `libnczarr`-compatible URI parsing.

use crate::error::{Error, Result};

/// Storage backend kind parsed from an NCZarr/Zarr URI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    File,
    Zip,
    S3,
    Bytes,
    Http,
}

/// Parsed NCZarr or Zarr URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NczarrUri {
    /// Lowercase URI scheme (`"file"`, `"s3"`, `"http"`, `"https"`, or `"memory"`).
    pub scheme: String,
    /// Decoded path or URL target with the `#fragment` stripped.
    pub target: String,
    /// Parsed storage backend kind.
    pub store_kind: StoreKind,
    /// True when the URI explicitly requested `#mode=nczarr,...`.
    pub is_nczarr: bool,
    /// Raw mode entries from `#mode=...` (lowercased).
    pub modes: Vec<String>,
}

/// Validate a relative forward-slash store key, rejecting path traversal and control bytes.
pub fn validate_store_key(key: &str) -> Result<String> {
    if key.is_empty() {
        return Err(Error::InvalidKey("store key must not be empty".to_string()));
    }
    if key.starts_with('/') || key.ends_with('/') {
        return Err(Error::InvalidKey(format!(
            "store key must not start or end with '/': '{key}'"
        )));
    }
    if key.contains('\\') {
        return Err(Error::InvalidKey(format!(
            "store key must not contain backslashes: '{key}'"
        )));
    }
    if key.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err(Error::InvalidKey(format!(
            "store key contains control character: '{key}'"
        )));
    }
    for (idx, segment) in key.split('/').enumerate() {
        if segment.is_empty() {
            return Err(Error::InvalidKey(format!(
                "store key contains empty path segment: '{key}'"
            )));
        }
        if segment == "." || segment == ".." {
            return Err(Error::InvalidKey(format!(
                "store key contains forbidden traversal segment '{segment}': '{key}'"
            )));
        }
        if idx == 0 && segment.len() == 2 {
            let bytes = segment.as_bytes();
            if bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
                return Err(Error::InvalidKey(format!(
                    "store key must not start with drive prefix: '{key}'"
                )));
            }
        }
    }
    Ok(key.to_string())
}

/// Validate an optional prefix (`""` means root; trailing `/` is trimmed before validation).
pub fn validate_store_prefix(prefix: &str) -> Result<String> {
    let trimmed = prefix.trim_end_matches('/');
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    validate_store_key(trimmed)
}

/// Join a normalized group/array prefix (`""` for root) with a child key segment.
pub fn join_key(prefix: &str, child: &str) -> Result<String> {
    let p = validate_store_prefix(prefix)?;
    let c = validate_store_key(child)?;
    if p.is_empty() {
        Ok(c)
    } else {
        Ok(format!("{p}/{c}"))
    }
}

/// Parse an NCZarr or Zarr URI matching `libnczarr` fragment syntax:
/// - `file:///path/to/store#mode=nczarr,file`
/// - `file:///path/to/store.zip#mode=nczarr,zip`
/// - `s3://bucket/prefix#mode=nczarr,s3`
/// - `https://host/store#mode=nczarr,bytes`
/// - bare local path (ending in `.zip` selects [`StoreKind::Zip`], otherwise [`StoreKind::File`]).
pub fn parse_nczarr_uri(uri: &str) -> Result<NczarrUri> {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidUri("URI must not be empty".to_string()));
    }

    let (base, fragment) = match trimmed.split_once('#') {
        Some((b, f)) => (b, Some(f)),
        None => (trimmed, None),
    };

    let mut is_nczarr = false;
    let mut explicit_kind: Option<StoreKind> = None;
    let mut modes = Vec::new();
    if let Some(frag) = fragment {
        for part in frag.split('&') {
            if part.is_empty() {
                continue;
            }
            if let Some(mode_val) = part.strip_prefix("mode=") {
                for tok in mode_val.split(',') {
                    let t = tok.trim().to_ascii_lowercase();
                    if t.is_empty() {
                        continue;
                    }
                    modes.push(t.clone());
                    match t.as_str() {
                        "nczarr" | "zarr" => {
                            if t == "nczarr" {
                                is_nczarr = true;
                            }
                        }
                        "file" => explicit_kind = Some(StoreKind::File),
                        "zip" => explicit_kind = Some(StoreKind::Zip),
                        "s3" => explicit_kind = Some(StoreKind::S3),
                        "bytes" => explicit_kind = Some(StoreKind::Bytes),
                        "http" | "https" => explicit_kind = Some(StoreKind::Http),
                        other => {
                            return Err(Error::InvalidUri(format!(
                                "unsupported NCZarr mode token '{other}' in '{uri}'"
                            )));
                        }
                    }
                }
            }
        }
    }

    let (scheme, target) = if let Some((s, rest)) = base.split_once("://") {
        let lower = s.to_ascii_lowercase();
        let target = if lower == "file" {
            let decoded = percent_decode(rest)?;
            if decoded.is_empty() {
                return Err(Error::InvalidUri(format!(
                    "file URI has empty path: '{uri}'"
                )));
            }
            decoded
        } else {
            base.to_string()
        };
        (lower, target)
    } else {
        ("file".to_string(), base.to_string())
    };

    let inferred_kind = match scheme.as_str() {
        "file" => {
            if target.to_ascii_lowercase().ends_with(".zip") {
                StoreKind::Zip
            } else {
                StoreKind::File
            }
        }
        "s3" | "gs" | "gcs" | "az" | "abfs" | "abfss" => StoreKind::S3,
        "http" | "https" => StoreKind::Http,
        "memory" => StoreKind::Bytes,
        other => {
            return Err(Error::InvalidUri(format!(
                "unsupported URI scheme '{other}' in '{uri}'"
            )));
        }
    };

    let store_kind = explicit_kind.unwrap_or(inferred_kind);
    if scheme == "file" && target.bytes().any(|b| b == 0) {
        return Err(Error::InvalidUri(
            "decoded file URI path contains NUL byte".to_string(),
        ));
    }

    Ok(NczarrUri {
        scheme,
        target,
        store_kind,
        is_nczarr,
        modes,
    })
}

fn percent_decode(input: &str) -> Result<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(Error::InvalidUri(format!(
                    "truncated percent-escape in URI path '{input}'"
                )));
            }
            let hi = hex_nibble(bytes[i + 1]).ok_or_else(|| {
                Error::InvalidUri(format!("invalid percent-escape in URI path '{input}'"))
            })?;
            let lo = hex_nibble(bytes[i + 2]).ok_or_else(|| {
                Error::InvalidUri(format!("invalid percent-escape in URI path '{input}'"))
            })?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out)
        .map_err(|_| Error::InvalidUri("percent-decoded URI path is not valid UTF-8".to_string()))
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
