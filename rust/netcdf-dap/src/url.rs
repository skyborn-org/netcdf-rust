//! DAP URL parsing, scheme normalization, suffix handling, and query encoding.

use crate::error::{Error, Result};

/// Protocol version selected for a DAP endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DapVersion {
    Dap2,
    Dap4,
}

/// Parsed HTTP/DAP endpoint URL without trailing query or fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedUrl {
    /// Transport scheme (`"http"` or `"https"`).
    pub scheme: String,
    /// Hostname or IP literal (without IPv6 brackets).
    pub host: String,
    /// Resolved TCP port.
    pub port: u16,
    /// Whether the URL explicitly specified a port.
    pub explicit_port: bool,
    /// Request path starting with `'/'` and stripped of DAP endpoint suffixes.
    pub path: String,
    /// Optional existing query string without leading `'?'`.
    pub query: Option<String>,
    /// Protocol hint inferred from `dap2://`, `dap4://`, or endpoint suffix.
    pub version_hint: Option<DapVersion>,
}

const DAP2_SUFFIXES: &[&str] = &[".dds", ".das", ".dods"];
const DAP4_SUFFIXES: &[&str] = &[".dmr", ".dap"];

impl ParsedUrl {
    /// Parse an `http://`, `https://`, `dap2://`, or `dap4://` dataset URL.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let (raw_scheme, rest) = trimmed
            .split_once("://")
            .ok_or_else(|| Error::InvalidUrl(format!("missing scheme in '{trimmed}'")))?;

        let scheme_lower = raw_scheme.to_ascii_lowercase();
        let (scheme, mut version_hint) = match scheme_lower.as_str() {
            "http" => ("http".to_string(), None),
            "https" => ("https".to_string(), None),
            "dap2" => ("http".to_string(), Some(DapVersion::Dap2)),
            "dap4" => ("http".to_string(), Some(DapVersion::Dap4)),
            other => {
                return Err(Error::InvalidUrl(format!(
                    "unsupported scheme '{other}'; expected http, https, dap2, or dap4"
                )));
            }
        };

        let no_frag = rest.split_once('#').map_or(rest, |(head, _)| head);
        let (before_query, query) = match no_frag.split_once('?') {
            Some((head, q)) if !q.is_empty() => (head, Some(q.to_string())),
            Some((head, _)) => (head, None),
            None => (no_frag, None),
        };

        let (authority, raw_path) = match before_query.find('/') {
            Some(idx) => {
                let auth = before_query.get(..idx).unwrap_or("");
                let path = before_query.get(idx..).unwrap_or("/");
                (auth, path)
            }
            None => (before_query, "/"),
        };

        if authority.is_empty() {
            return Err(Error::InvalidUrl(format!("missing host in '{trimmed}'")));
        }
        if authority.contains('\r')
            || authority.contains('\n')
            || raw_path.contains('\r')
            || raw_path.contains('\n')
        {
            return Err(Error::InvalidUrl(
                "URL must not contain CR/LF characters".to_string(),
            ));
        }

        let (host, port, explicit_port) = parse_authority(authority, &scheme)?;
        let (path, suffix_hint) = strip_dap_suffix(raw_path);
        if version_hint.is_none() {
            version_hint = suffix_hint;
        }

        Ok(Self {
            scheme,
            host,
            port,
            explicit_port,
            path,
            query,
            version_hint,
        })
    }

    /// Return origin tuple `(scheme, host_lowercase, port)`.
    pub fn origin(&self) -> (&str, String, u16) {
        (&self.scheme, self.host.to_ascii_lowercase(), self.port)
    }

    /// Format the HTTP `Host` header value.
    pub fn host_header(&self) -> String {
        let host_part = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        let default_port = if self.scheme == "https" { 443 } else { 80 };
        if self.explicit_port || self.port != default_port {
            format!("{host_part}:{}", self.port)
        } else {
            host_part
        }
    }

    /// Build the normalized base HTTP(S) dataset URL without suffix or query.
    pub fn base_url(&self) -> String {
        format!("{}://{}{}", self.scheme, self.host_header(), self.path)
    }

    /// Build a concrete endpoint URL with `suffix` (e.g. `".dds"`, `".dods"`, `".dmr"`, `".dap"`)
    /// and an optional raw query string (merged with any existing query parameters).
    pub fn endpoint_url(&self, suffix: &str, extra_query: Option<&str>) -> String {
        let mut out = format!(
            "{}://{}{}{}",
            self.scheme,
            self.host_header(),
            self.path,
            suffix
        );
        match (self.query.as_deref(), extra_query.filter(|q| !q.is_empty())) {
            (Some(base_q), Some(extra)) => {
                out.push('?');
                out.push_str(base_q);
                out.push('&');
                out.push_str(extra);
            }
            (Some(base_q), None) => {
                out.push('?');
                out.push_str(base_q);
            }
            (None, Some(extra)) => {
                out.push('?');
                out.push_str(extra);
            }
            (None, None) => {}
        }
        out
    }

    /// Return the request target (`path` + optional `?query`) for HTTP/1.1 start lines.
    pub fn request_target(&self) -> String {
        match &self.query {
            Some(q) => format!("{}?{q}", self.path),
            None => self.path.clone(),
        }
    }

    /// Parse a redirect `Location` header relative to `self`.
    pub fn resolve_redirect(&self, location: &str) -> Result<Self> {
        let loc = location.trim();
        if loc.is_empty() {
            return Err(Error::InvalidUrl(
                "empty redirect Location header".to_string(),
            ));
        }
        if loc.contains("://") {
            return Self::parse_raw_http(loc);
        }
        if let Some(rest) = loc.strip_prefix("//") {
            return Self::parse_raw_http(&format!("{}://{rest}", self.scheme));
        }
        if loc.starts_with('/') {
            return Self::parse_raw_http(&format!(
                "{}://{}{}",
                self.scheme,
                self.host_header(),
                loc
            ));
        }
        let base_dir = match self.path.rfind('/') {
            Some(idx) => self.path.get(..=idx).unwrap_or("/"),
            None => "/",
        };
        Self::parse_raw_http(&format!(
            "{}://{}{}{}",
            self.scheme,
            self.host_header(),
            base_dir,
            loc
        ))
    }

    /// Parse a concrete HTTP(S) URL while preserving any `.dds`/`.dmr`/`.dods`/`.dap` suffix.
    pub fn parse_raw_http(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let (raw_scheme, rest) = trimmed
            .split_once("://")
            .ok_or_else(|| Error::InvalidUrl(format!("missing scheme in '{trimmed}'")))?;
        let scheme = match raw_scheme.to_ascii_lowercase().as_str() {
            "http" => "http".to_string(),
            "https" => "https".to_string(),
            "dap2" | "dap4" => "http".to_string(),
            other => {
                return Err(Error::InvalidUrl(format!(
                    "unsupported redirect/request scheme '{other}'"
                )));
            }
        };
        let no_frag = rest.split_once('#').map_or(rest, |(h, _)| h);
        let (before_query, query) = match no_frag.split_once('?') {
            Some((h, q)) if !q.is_empty() => (h, Some(q.to_string())),
            Some((h, _)) => (h, None),
            None => (no_frag, None),
        };
        let (authority, path) = match before_query.find('/') {
            Some(idx) => (
                before_query.get(..idx).unwrap_or(""),
                before_query.get(idx..).unwrap_or("/").to_string(),
            ),
            None => (before_query, "/".to_string()),
        };
        if authority.is_empty() {
            return Err(Error::InvalidUrl(format!("missing host in '{trimmed}'")));
        }
        if authority.contains('\r')
            || authority.contains('\n')
            || path.contains('\r')
            || path.contains('\n')
            || query
                .as_deref()
                .is_some_and(|q| q.contains('\r') || q.contains('\n'))
        {
            return Err(Error::InvalidUrl(
                "URL must not contain CR/LF characters".to_string(),
            ));
        }
        let (host, port, explicit_port) = parse_authority(authority, &scheme)?;
        Ok(Self {
            scheme,
            host,
            port,
            explicit_port,
            path,
            query,
            version_hint: None,
        })
    }
}

fn parse_authority(authority: &str, scheme: &str) -> Result<(String, u16, bool)> {
    let default_port = if scheme == "https" { 443 } else { 80 };
    if let Some(after_open) = authority.strip_prefix('[') {
        let (host, rest) = after_open
            .split_once(']')
            .ok_or_else(|| Error::InvalidUrl(format!("unclosed IPv6 host in '{authority}'")))?;
        if host.is_empty() {
            return Err(Error::InvalidUrl("empty IPv6 host".to_string()));
        }
        if rest.is_empty() {
            return Ok((host.to_string(), default_port, false));
        }
        let port_str = rest
            .strip_prefix(':')
            .ok_or_else(|| Error::InvalidUrl(format!("invalid authority '{authority}'")))?;
        let port = port_str
            .parse::<u16>()
            .map_err(|_| Error::InvalidUrl(format!("invalid port '{port_str}'")))?;
        return Ok((host.to_string(), port, true));
    }

    if authority.contains('@') {
        return Err(Error::InvalidUrl(
            "userinfo credentials in URL are not supported; use AuthConfig instead".to_string(),
        ));
    }

    match authority.rsplit_once(':') {
        Some((host, port_str)) if !host.is_empty() && !port_str.is_empty() => {
            let port = port_str
                .parse::<u16>()
                .map_err(|_| Error::InvalidUrl(format!("invalid port '{port_str}'")))?;
            Ok((host.to_string(), port, true))
        }
        Some(_) => Err(Error::InvalidUrl(format!(
            "invalid authority '{authority}'"
        ))),
        None => Ok((authority.to_string(), default_port, false)),
    }
}

fn strip_dap_suffix(path: &str) -> (String, Option<DapVersion>) {
    let lower = path.to_ascii_lowercase();
    for suffix in DAP2_SUFFIXES {
        if lower.ends_with(suffix) {
            let keep = path.len().saturating_sub(suffix.len());
            return (
                path.get(..keep).unwrap_or(path).to_string(),
                Some(DapVersion::Dap2),
            );
        }
    }
    for suffix in DAP4_SUFFIXES {
        if lower.ends_with(suffix) {
            let keep = path.len().saturating_sub(suffix.len());
            return (
                path.get(..keep).unwrap_or(path).to_string(),
                Some(DapVersion::Dap4),
            );
        }
    }
    if lower.ends_with(".html") {
        let keep = path.len().saturating_sub(5);
        return (path.get(..keep).unwrap_or(path).to_string(), None);
    }
    (path.to_string(), None)
}

/// Percent-encode a DAP query component while keeping RFC 3986 unreserved characters
/// and characters explicitly allowed by `keep`.
pub fn percent_encode_with(input: &str, keep: impl Fn(u8) -> bool) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') || keep(b) {
            out.push(b as char);
        } else {
            out.push('%');
            let hi = usize::from(b >> 4);
            let lo = usize::from(b & 0x0f);
            out.push(HEX.get(hi).copied().unwrap_or(b'0') as char);
            out.push(HEX.get(lo).copied().unwrap_or(b'0') as char);
        }
    }
    out
}

/// Percent-encode a DAP4 `dap4.ce` query value (retaining `/`, `;`, `:`, `[`, `]`, `,`).
pub fn encode_dap4_ce(ce: &str) -> String {
    percent_encode_with(ce, |b| matches!(b, b'/' | b';' | b':' | b'[' | b']' | b','))
}

/// Percent-encode a DAP2 constraint expression query string (retaining `,`, `:`, `[`, `]`, `.`).
pub fn encode_dap2_ce(ce: &str) -> String {
    percent_encode_with(ce, |b| matches!(b, b',' | b':' | b'[' | b']' | b'.' | b'/'))
}
