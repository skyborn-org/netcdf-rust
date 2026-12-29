//! Pure-Rust SHA-256, HMAC-SHA256, cloud object-store URI resolution, and
//! request signing (AWS SigV4, GCS Bearer, Azure SAS/SharedKey).
//!
//! All implementations avoid `unsafe`, panics, and external crypto crates.

use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::transport::{
    encode_base64, validate_header_pair, DapRequest, DapResponse, DapTransport,
};
use crate::url::{percent_encode_with, ParsedUrl};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// SHA-256 digest of an empty byte slice (FIPS 180-4).
pub const EMPTY_SHA256_HEX: &str =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Compute the FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = SHA256_INIT;
    let mut iter = data.chunks_exact(64);
    for block in &mut iter {
        sha256_compress(&mut h, block);
    }
    let rem = iter.remainder();
    let mut tail = [0u8; 128];
    if let Some(dst) = tail.get_mut(..rem.len()) {
        dst.copy_from_slice(rem);
    }
    if let Some(slot) = tail.get_mut(rem.len()) {
        *slot = 0x80;
    }
    let total_bits = (data.len() as u64).wrapping_mul(8);
    let pad_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_pos = pad_len - 8;
    if let Some(dst) = tail.get_mut(bit_pos..pad_len) {
        dst.copy_from_slice(&total_bits.to_be_bytes());
    }
    if let Some(first) = tail.get(..64) {
        sha256_compress(&mut h, first);
    }
    if pad_len == 128 {
        if let Some(second) = tail.get(64..128) {
            sha256_compress(&mut h, second);
        }
    }
    let mut out = [0u8; 32];
    for (idx, word) in h.iter().enumerate() {
        let start = idx * 4;
        if let Some(dst) = out.get_mut(start..start + 4) {
            dst.copy_from_slice(&word.to_be_bytes());
        }
    }
    out
}

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let base = i * 4;
        let b0 = u32::from(block.get(base).copied().unwrap_or(0));
        let b1 = u32::from(block.get(base + 1).copied().unwrap_or(0));
        let b2 = u32::from(block.get(base + 2).copied().unwrap_or(0));
        let b3 = u32::from(block.get(base + 3).copied().unwrap_or(0));
        if let Some(slot) = w.get_mut(i) {
            *slot = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
        }
    }
    for i in 16..64 {
        let w15 = w.get(i - 15).copied().unwrap_or(0);
        let w2 = w.get(i - 2).copied().unwrap_or(0);
        let w16 = w.get(i - 16).copied().unwrap_or(0);
        let w7 = w.get(i - 7).copied().unwrap_or(0);
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        if let Some(slot) = w.get_mut(i) {
            *slot = w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1);
        }
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let ki = SHA256_K.get(i).copied().unwrap_or(0);
        let wi = w.get(i).copied().unwrap_or(0);
        let temp1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(ki)
            .wrapping_add(wi);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    let deltas = [a, b, c, d, e, f, g, hh];
    for (dst, add) in state.iter_mut().zip(deltas.iter()) {
        *dst = dst.wrapping_add(*add);
    }
}

/// Compute lowercase hexadecimal SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    hex_lower(&sha256(data))
}

/// Compute RFC 2104 HMAC-SHA256 for `key` and `message`.
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    const BLOCK_LEN: usize = 64;
    let mut padded = [0u8; BLOCK_LEN];
    if key.len() > BLOCK_LEN {
        let hashed = sha256(key);
        if let Some(dst) = padded.get_mut(..hashed.len()) {
            dst.copy_from_slice(&hashed);
        }
    } else if let Some(dst) = padded.get_mut(..key.len()) {
        dst.copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(BLOCK_LEN.saturating_add(message.len()));
    for b in &padded {
        inner.push(b ^ 0x36);
    }
    inner.extend_from_slice(message);
    let inner_hash = sha256(&inner);

    let mut outer = [0u8; BLOCK_LEN + 32];
    for (i, b) in padded.iter().enumerate() {
        if let Some(slot) = outer.get_mut(i) {
            *slot = b ^ 0x5c;
        }
    }
    if let Some(dst) = outer.get_mut(BLOCK_LEN..BLOCK_LEN + 32) {
        dst.copy_from_slice(&inner_hash);
    }
    sha256(&outer)
}

/// Encode bytes as lowercase hexadecimal.
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let hi = usize::from(b >> 4);
        let lo = usize::from(b & 0x0f);
        out.push(HEX.get(hi).copied().unwrap_or(b'0') as char);
        out.push(HEX.get(lo).copied().unwrap_or(b'0') as char);
    }
    out
}

pub(crate) fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if clean.len() % 4 != 0 {
        return Err(Error::InvalidPayload(
            "invalid base64 length for signing key".to_string(),
        ));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks_exact(4) {
        let c0 = chunk.first().copied().unwrap_or(b'=');
        let c1 = chunk.get(1).copied().unwrap_or(b'=');
        let c2 = chunk.get(2).copied().unwrap_or(b'=');
        let c3 = chunk.get(3).copied().unwrap_or(b'=');
        let v0 =
            val(c0).ok_or_else(|| Error::InvalidPayload("invalid base64 character".to_string()))?;
        let v1 =
            val(c1).ok_or_else(|| Error::InvalidPayload("invalid base64 character".to_string()))?;
        out.push((v0 << 2) | (v1 >> 4));
        if c2 != b'=' {
            let v2 = val(c2)
                .ok_or_else(|| Error::InvalidPayload("invalid base64 character".to_string()))?;
            out.push((v1 << 4) | (v2 >> 2));
            if c3 != b'=' {
                let v3 = val(c3)
                    .ok_or_else(|| Error::InvalidPayload("invalid base64 character".to_string()))?;
                out.push((v2 << 6) | v3);
            }
        } else if c3 != b'=' {
            return Err(Error::InvalidPayload("invalid base64 padding".to_string()));
        }
    }
    Ok(out)
}

/// Convert UNIX epoch seconds into `(year, month, day, weekday_sun0, hour, min, sec)`.
fn civil_from_unix(unix_secs: u64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let days = i64::try_from(unix_secs / 86_400).unwrap_or(i64::MAX);
    let sod = unix_secs % 86_400;
    let hour = u32::try_from(sod / 3_600).unwrap_or(0);
    let min = u32::try_from((sod % 3_600) / 60).unwrap_or(0);
    let sec = u32::try_from(sod % 60).unwrap_or(0);
    // 1970-01-01 was Thursday (4 with Sunday=0).
    let wday = u32::try_from((days + 4).rem_euclid(7)).unwrap_or(4);

    // Howard Hinnant's civil_from_days algorithm.
    let z = days.saturating_add(719_468);
    let era = if z >= 0 { z } else { z.saturating_sub(146_096) } / 146_097;
    let doe = u64::try_from(z - era * 146_097).unwrap_or(0);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = i64::try_from(yoe).unwrap_or(0) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = u32::try_from(doy - (153 * mp + 2) / 5 + 1).unwrap_or(1);
    let m = u32::try_from(if mp < 10 { mp + 3 } else { mp - 9 }).unwrap_or(1);
    let year = y + i64::from(m <= 2);
    (year, m, d, wday, hour, min, sec)
}

/// Format UNIX epoch seconds as AWS SigV4 basic ISO 8601 (`YYYYMMDDTHHMMSSZ`).
pub fn format_amz_date(unix_secs: u64) -> String {
    let (y, m, d, _w, hh, mm, ss) = civil_from_unix(unix_secs);
    format!("{y:04}{m:02}{d:02}T{hh:02}{mm:02}{ss:02}Z")
}

/// Format UNIX epoch seconds as an RFC 1123 HTTP date string for Azure SharedKey.
pub fn format_http_date(unix_secs: u64) -> String {
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let (y, m, d, w, hh, mm, ss) = civil_from_unix(unix_secs);
    let day_name = DAYS.get(w as usize).copied().unwrap_or("Thu");
    let month_name = MONTHS
        .get(m.saturating_sub(1) as usize)
        .copied()
        .unwrap_or("Jan");
    format!("{day_name}, {d:02} {month_name} {y:04} {hh:02}:{mm:02}:{ss:02} GMT")
}

fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Parsed cloud object-store URI (`s3://`, `gs://`/`gcs://`, `az://`/`abfs://`/`abfss://`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObjectStoreUri {
    S3 {
        bucket: String,
        key: String,
    },
    Gcs {
        bucket: String,
        object: String,
    },
    Azure {
        container: String,
        path: String,
        account: Option<String>,
        use_https: bool,
    },
}

/// Return `true` when `uri` uses a supported cloud object-store scheme.
pub fn is_object_store_uri(uri: &str) -> bool {
    let Some((scheme, _)) = uri.trim().split_once("://") else {
        return false;
    };
    matches!(
        scheme.to_ascii_lowercase().as_str(),
        "s3" | "gs" | "gcs" | "az" | "abfs" | "abfss"
    )
}

/// Parse an `s3://`, `gs://`, `gcs://`, `az://`, `abfs://`, or `abfss://` URI.
pub fn parse_object_store_uri(uri: &str) -> Result<ObjectStoreUri> {
    let trimmed = uri.trim();
    if trimmed.contains('\r') || trimmed.contains('\n') {
        return Err(Error::InvalidUrl(
            "object-store URI must not contain CR/LF".to_string(),
        ));
    }
    let (raw_scheme, rest) = trimmed
        .split_once("://")
        .ok_or_else(|| Error::InvalidUrl(format!("missing scheme in '{trimmed}'")))?;
    let scheme = raw_scheme.to_ascii_lowercase();
    let no_frag = rest.split_once('#').map_or(rest, |(h, _)| h);
    let no_query = no_frag.split_once('?').map_or(no_frag, |(h, _)| h);
    let (authority, key_raw) = no_query
        .split_once('/')
        .ok_or_else(|| Error::InvalidUrl(format!("missing object key in '{trimmed}'")))?;
    let key = key_raw.trim_start_matches('/').to_string();
    if authority.is_empty() || key.is_empty() {
        return Err(Error::InvalidUrl(format!(
            "object-store URI requires non-empty container/bucket and key: '{trimmed}'"
        )));
    }
    match scheme.as_str() {
        "s3" => Ok(ObjectStoreUri::S3 {
            bucket: authority.to_string(),
            key,
        }),
        "gs" | "gcs" => Ok(ObjectStoreUri::Gcs {
            bucket: authority.to_string(),
            object: key,
        }),
        "az" | "abfs" | "abfss" => {
            let use_https = scheme != "abfs";
            let (container, account) = if let Some((cont, host)) = authority.split_once('@') {
                let acct = host.split('.').next().unwrap_or(host);
                if cont.is_empty() || acct.is_empty() {
                    return Err(Error::InvalidUrl(format!(
                        "invalid Azure container@account authority in '{trimmed}'"
                    )));
                }
                (cont.to_string(), Some(acct.to_string()))
            } else {
                (authority.to_string(), None)
            };
            Ok(ObjectStoreUri::Azure {
                container,
                path: key,
                account,
                use_https,
            })
        }
        other => Err(Error::InvalidUrl(format!(
            "unsupported object-store scheme '{other}'"
        ))),
    }
}

/// AWS SigV4 credentials (secret values are redacted in `Debug` output).
#[derive(Clone, PartialEq, Eq)]
pub struct S3Credentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

impl fmt::Debug for S3Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3Credentials")
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"[REDACTED]")
            .field(
                "session_token",
                &self.session_token.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// Configuration for `s3://` URI resolution and AWS SigV4 request signing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct S3Config {
    pub region: String,
    pub service: String,
    pub endpoint: Option<String>,
    pub path_style: bool,
    pub default_host_suffix: String,
    pub use_https: bool,
    pub unsigned_payload: bool,
    pub credentials: Option<S3Credentials>,
}

impl Default for S3Config {
    fn default() -> Self {
        Self {
            region: "us-east-1".to_string(),
            service: "s3".to_string(),
            endpoint: None,
            path_style: false,
            default_host_suffix: "amazonaws.com".to_string(),
            use_https: true,
            unsigned_payload: false,
            credentials: None,
        }
    }
}

/// Inputs for computing an AWS Signature Version 4 header set.
#[derive(Debug, Clone)]
pub struct SigV4Request<'a> {
    pub method: &'a str,
    pub uri: &'a str,
    pub query: &'a str,
    pub host: &'a str,
    pub headers: &'a [(String, String)],
    pub payload_hash: &'a str,
    pub amz_date: &'a str,
    pub include_content_sha256_header: bool,
}

/// Intermediate and final AWS SigV4 outputs (useful for diagnostics and vector verification).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigV4Artifacts {
    pub canonical_request: String,
    pub string_to_sign: String,
    pub signed_headers: String,
    pub signature: String,
    pub authorization: String,
}

fn decode_percent_once(input: &str) -> Result<String> {
    fn hex_val(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'%' {
            let h1 = bytes.get(i + 1).copied().and_then(hex_val);
            let h2 = bytes.get(i + 2).copied().and_then(hex_val);
            if let (Some(hi), Some(lo)) = (h1, h2) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
            return Err(Error::InvalidUrl(format!(
                "invalid percent-encoding in '{input}'"
            )));
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out)
        .map_err(|_| Error::InvalidUrl(format!("non-UTF-8 percent-encoded value in '{input}'")))
}

/// RFC 3986 percent-encode a URI path while preserving `'/'` segment separators.
pub fn encode_uri_path(path: &str) -> String {
    let base = if path.is_empty() { "/" } else { path };
    percent_encode_with(base, |b| b == b'/')
}

fn canonical_query_string_inner(raw_query: &str, decode_first: bool) -> String {
    if raw_query.is_empty() {
        return String::new();
    }
    let mut pairs: Vec<(String, String)> = raw_query
        .split('&')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let (k_raw, v_raw) = part.split_once('=').unwrap_or((part, ""));
            let k_src = if decode_first {
                decode_percent_once(k_raw).unwrap_or_else(|_| k_raw.to_string())
            } else {
                k_raw.to_string()
            };
            let v_src = if decode_first {
                decode_percent_once(v_raw).unwrap_or_else(|_| v_raw.to_string())
            } else {
                v_raw.to_string()
            };
            (
                percent_encode_with(&k_src, |_| false),
                percent_encode_with(&v_src, |_| false),
            )
        })
        .collect();
    pairs.sort();
    pairs
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&")
}

fn canonical_query_string(raw_query: &str) -> String {
    canonical_query_string_inner(raw_query, false)
}

fn normalize_header_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.trim().chars() {
        if ch == ' ' || ch == '\t' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

/// Compute full AWS SigV4 signing artifacts for `req` (with optional flag when
/// `req.uri` and `req.query` are already percent-encoded for the HTTP wire).
fn compute_aws_sigv4_inner(
    req: &SigV4Request<'_>,
    creds: &S3Credentials,
    region: &str,
    service: &str,
    already_encoded: bool,
) -> Result<SigV4Artifacts> {
    if req.amz_date.len() < 8 {
        return Err(Error::InvalidPayload(format!(
            "invalid SigV4 amz_date '{}'",
            req.amz_date
        )));
    }
    let date_stamp = req.amz_date.get(..8).unwrap_or("");
    let mut canon_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    canon_map
        .entry("host".to_string())
        .or_default()
        .push(normalize_header_value(req.host));
    canon_map
        .entry("x-amz-date".to_string())
        .or_default()
        .push(normalize_header_value(req.amz_date));
    if req.include_content_sha256_header {
        canon_map
            .entry("x-amz-content-sha256".to_string())
            .or_default()
            .push(normalize_header_value(req.payload_hash));
    }
    if let Some(tok) = &creds.session_token {
        validate_header_pair("x-amz-security-token", tok)?;
        canon_map
            .entry("x-amz-security-token".to_string())
            .or_default()
            .push(normalize_header_value(tok));
    }
    for (name, value) in req.headers {
        validate_header_pair(name, value)?;
        let low = name.to_ascii_lowercase();
        if low == "host"
            || low == "x-amz-date"
            || low == "x-amz-content-sha256"
            || low == "x-amz-security-token"
            || low == "authorization"
        {
            continue;
        }
        canon_map
            .entry(low)
            .or_default()
            .push(normalize_header_value(value));
    }

    let mut canonical_headers = String::new();
    let mut signed_names = Vec::with_capacity(canon_map.len());
    for (name, vals) in canon_map {
        canonical_headers.push_str(&name);
        canonical_headers.push(':');
        canonical_headers.push_str(&vals.join(","));
        canonical_headers.push('\n');
        signed_names.push(name);
    }
    let signed_headers = signed_names.join(";");
    let canonical_uri = if already_encoded {
        if req.uri.is_empty() {
            "/".to_string()
        } else {
            req.uri.to_string()
        }
    } else {
        encode_uri_path(req.uri)
    };
    let canonical_query = if already_encoded {
        canonical_query_string_inner(req.query, true)
    } else {
        canonical_query_string(req.query)
    };
    let canonical_request = format!(
        "{}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{}",
        req.method.to_ascii_uppercase(),
        req.payload_hash
    );

    let scope = format!("{date_stamp}/{region}/{service}/aws4_request");
    let hashed_req = sha256_hex(canonical_request.as_bytes());
    let string_to_sign = format!("AWS4-HMAC-SHA256\n{}\n{scope}\n{hashed_req}", req.amz_date);

    let k_secret = format!("AWS4{}", creds.secret_access_key);
    let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let signature = hex_lower(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));
    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
        creds.access_key_id
    );
    Ok(SigV4Artifacts {
        canonical_request,
        string_to_sign,
        signed_headers,
        signature,
        authorization,
    })
}

/// Compute full AWS SigV4 signing artifacts for `req` (raw unencoded `uri` and `query`).
pub fn compute_aws_sigv4(
    req: &SigV4Request<'_>,
    creds: &S3Credentials,
    region: &str,
    service: &str,
) -> Result<SigV4Artifacts> {
    compute_aws_sigv4_inner(req, creds, region, service, false)
}

fn sign_aws_sigv4_inner(
    req: &SigV4Request<'_>,
    creds: &S3Credentials,
    region: &str,
    service: &str,
    already_encoded: bool,
) -> Result<Vec<(String, String)>> {
    let art = compute_aws_sigv4_inner(req, creds, region, service, already_encoded)?;
    let mut headers = vec![
        ("x-amz-date".to_string(), req.amz_date.to_string()),
        ("Authorization".to_string(), art.authorization),
    ];
    if req.include_content_sha256_header {
        headers.push((
            "x-amz-content-sha256".to_string(),
            req.payload_hash.to_string(),
        ));
    }
    if let Some(tok) = &creds.session_token {
        headers.push(("x-amz-security-token".to_string(), tok.clone()));
    }
    Ok(headers)
}

/// Produce the HTTP headers required to authorize `req` using AWS SigV4.
pub fn sign_aws_sigv4(
    req: &SigV4Request<'_>,
    creds: &S3Credentials,
    region: &str,
    service: &str,
) -> Result<Vec<(String, String)>> {
    sign_aws_sigv4_inner(req, creds, region, service, false)
}

/// Configuration for `gs://` / `gcs://` URI resolution and Bearer authentication.
#[derive(Clone, PartialEq, Eq)]
pub struct GcsConfig {
    pub endpoint: String,
    pub bearer_token: Option<String>,
}

impl Default for GcsConfig {
    fn default() -> Self {
        Self {
            endpoint: "https://storage.googleapis.com".to_string(),
            bearer_token: None,
        }
    }
}

impl fmt::Debug for GcsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GcsConfig")
            .field("endpoint", &self.endpoint)
            .field(
                "bearer_token",
                &self.bearer_token.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// Azure Blob authentication mode (secret values redacted in `Debug` output).
#[derive(Clone, PartialEq, Eq, Default)]
pub enum AzureAuth {
    #[default]
    Anonymous,
    SasToken(String),
    SharedKey {
        account_name: String,
        account_key_b64: String,
    },
}

impl fmt::Debug for AzureAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Anonymous => write!(f, "AzureAuth::Anonymous"),
            Self::SasToken(_) => write!(f, "AzureAuth::SasToken([REDACTED])"),
            Self::SharedKey { account_name, .. } => f
                .debug_struct("AzureAuth::SharedKey")
                .field("account_name", account_name)
                .field("account_key_b64", &"[REDACTED]")
                .finish(),
        }
    }
}

/// Configuration for `az://` / `abfs://` / `abfss://` URI resolution and auth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AzureConfig {
    pub account: Option<String>,
    pub endpoint: Option<String>,
    pub default_host_suffix: String,
    pub api_version: String,
    pub auth: AzureAuth,
}

impl Default for AzureConfig {
    fn default() -> Self {
        Self {
            account: None,
            endpoint: None,
            default_host_suffix: "blob.core.windows.net".to_string(),
            api_version: "2023-11-03".to_string(),
            auth: AzureAuth::Anonymous,
        }
    }
}

/// Combined cloud object-store client settings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ObjectStoreConfig {
    pub s3: S3Config,
    pub gcs: GcsConfig,
    pub azure: AzureConfig,
}

/// Resolved HTTPS/HTTP URL and signing strategy for an object-store URI.
#[derive(Debug, Clone)]
pub struct ResolvedObjectStore {
    pub url: String,
    pub parsed: ParsedUrl,
    auth: ResolvedAuth,
}

#[derive(Debug, Clone)]
enum ResolvedAuth {
    None,
    S3SigV4 {
        region: String,
        service: String,
        payload_hash: String,
        creds: S3Credentials,
    },
    Bearer(String),
    AzureSharedKey {
        account_name: String,
        account_key_b64: String,
        api_version: String,
        canonical_resource_path: String,
    },
}

fn join_endpoint_url(endpoint: &str, path_suffix: &str, query: Option<&str>) -> String {
    let base = endpoint.trim_end_matches('/');
    let mut url = format!("{base}/{path_suffix}");
    if let Some(q) = query.filter(|q| !q.is_empty()) {
        url.push('?');
        url.push_str(q.trim_start_matches('?'));
    }
    url
}

/// Resolve a cloud object-store URI into a concrete HTTP(S) URL and signing plan.
pub fn resolve_object_store_uri(
    uri: &str,
    config: &ObjectStoreConfig,
) -> Result<ResolvedObjectStore> {
    let parsed_uri = parse_object_store_uri(uri)?;
    match parsed_uri {
        ObjectStoreUri::S3 { bucket, key } => {
            let enc_key = encode_uri_path(&key);
            let enc_key = enc_key.trim_start_matches('/');
            let url = if let Some(endpoint) = &config.s3.endpoint {
                if config.s3.path_style {
                    join_endpoint_url(endpoint, &format!("{bucket}/{enc_key}"), None)
                } else {
                    let ep = ParsedUrl::parse_raw_http(endpoint)?;
                    let host = format!("{bucket}.{}", ep.host_header());
                    format!("{}://{host}/{enc_key}", ep.scheme)
                }
            } else {
                let scheme = if config.s3.use_https { "https" } else { "http" };
                let suffix = &config.s3.default_host_suffix;
                let region = &config.s3.region;
                if config.s3.path_style {
                    format!("{scheme}://s3.{region}.{suffix}/{bucket}/{enc_key}")
                } else {
                    format!("{scheme}://{bucket}.s3.{region}.{suffix}/{enc_key}")
                }
            };
            let parsed = ParsedUrl::parse_raw_http(&url)?;
            let auth = match &config.s3.credentials {
                Some(creds) => ResolvedAuth::S3SigV4 {
                    region: config.s3.region.clone(),
                    service: config.s3.service.clone(),
                    payload_hash: if config.s3.unsigned_payload {
                        "UNSIGNED-PAYLOAD".to_string()
                    } else {
                        EMPTY_SHA256_HEX.to_string()
                    },
                    creds: creds.clone(),
                },
                None => ResolvedAuth::None,
            };
            Ok(ResolvedObjectStore { url, parsed, auth })
        }
        ObjectStoreUri::Gcs { bucket, object } => {
            let enc_obj = encode_uri_path(&object);
            let enc_obj = enc_obj.trim_start_matches('/');
            let url = join_endpoint_url(&config.gcs.endpoint, &format!("{bucket}/{enc_obj}"), None);
            let parsed = ParsedUrl::parse_raw_http(&url)?;
            let auth = match &config.gcs.bearer_token {
                Some(tok) => {
                    validate_header_pair("Authorization", &format!("Bearer {tok}"))?;
                    ResolvedAuth::Bearer(tok.clone())
                }
                None => ResolvedAuth::None,
            };
            Ok(ResolvedObjectStore { url, parsed, auth })
        }
        ObjectStoreUri::Azure {
            container,
            path,
            account,
            use_https,
        } => {
            let enc_path = encode_uri_path(&path);
            let enc_path = enc_path.trim_start_matches('/');
            let shared_acct = match &config.azure.auth {
                AzureAuth::SharedKey { account_name, .. } => Some(account_name.as_str()),
                _ => None,
            };
            if let (Some(uri_acct), Some(sk_acct)) = (account.as_deref(), shared_acct) {
                if !uri_acct.eq_ignore_ascii_case(sk_acct) {
                    return Err(Error::InvalidUrl(format!(
                        "Azure URI account '{uri_acct}' does not match SharedKey account '{sk_acct}'"
                    )));
                }
            }
            if let (Some(cfg_acct), Some(sk_acct)) = (config.azure.account.as_deref(), shared_acct)
            {
                if !cfg_acct.eq_ignore_ascii_case(sk_acct) {
                    return Err(Error::InvalidUrl(format!(
                        "AzureConfig account '{cfg_acct}' does not match SharedKey account '{sk_acct}'"
                    )));
                }
            }
            let resolved_acct = account
                .or_else(|| config.azure.account.clone())
                .or_else(|| shared_acct.map(str::to_string));
            let sas = match &config.azure.auth {
                AzureAuth::SasToken(tok) => Some(tok.as_str()),
                _ => None,
            };
            let url = if let Some(endpoint) = &config.azure.endpoint {
                join_endpoint_url(endpoint, &format!("{container}/{enc_path}"), sas)
            } else {
                let acct = resolved_acct.as_deref().ok_or_else(|| {
                    Error::InvalidUrl(
                        "Azure URI requires an account name (account in URI, AzureConfig::account, or AzureConfig::endpoint)".to_string(),
                    )
                })?;
                let scheme = if use_https { "https" } else { "http" };
                let host = format!("{acct}.{}", config.azure.default_host_suffix);
                join_endpoint_url(
                    &format!("{scheme}://{host}"),
                    &format!("{container}/{enc_path}"),
                    sas,
                )
            };
            let parsed = ParsedUrl::parse_raw_http(&url)?;
            let auth = match &config.azure.auth {
                AzureAuth::SharedKey {
                    account_name,
                    account_key_b64,
                } => ResolvedAuth::AzureSharedKey {
                    account_name: account_name.clone(),
                    account_key_b64: account_key_b64.clone(),
                    api_version: config.azure.api_version.clone(),
                    canonical_resource_path: format!("/{account_name}/{container}/{enc_path}"),
                },
                AzureAuth::Anonymous | AzureAuth::SasToken(_) => ResolvedAuth::None,
            };
            Ok(ResolvedObjectStore { url, parsed, auth })
        }
    }
}

/// Sign an Azure Blob `GET`/`HEAD` request using SharedKey HMAC-SHA256.
#[expect(
    clippy::too_many_arguments,
    reason = "public Azure SharedKey signing API"
)]
pub fn sign_azure_shared_key(
    method: &str,
    account_name: &str,
    account_key_b64: &str,
    api_version: &str,
    canonical_resource_path: &str,
    query: Option<&str>,
    http_date: &str,
    headers: &[(String, String)],
) -> Result<Vec<(String, String)>> {
    let key_bytes = decode_base64(account_key_b64)?;
    let find_hdr = |target: &str| -> &str {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(target))
            .map(|(_, v)| v.trim())
            .unwrap_or("")
    };
    let mut xms: BTreeMap<String, String> = BTreeMap::new();
    xms.insert("x-ms-date".to_string(), http_date.to_string());
    xms.insert("x-ms-version".to_string(), api_version.to_string());
    for (k, v) in headers {
        validate_header_pair(k, v)?;
        let low = k.to_ascii_lowercase();
        if low.starts_with("x-ms-") && low != "x-ms-date" && low != "x-ms-version" {
            xms.insert(low, normalize_header_value(v));
        }
    }
    let mut canon_hdrs = String::new();
    for (k, v) in xms {
        canon_hdrs.push_str(&k);
        canon_hdrs.push(':');
        canon_hdrs.push_str(&v);
        canon_hdrs.push('\n');
    }
    let mut canon_res = canonical_resource_path.to_string();
    if let Some(q) = query.filter(|q| !q.is_empty()) {
        let mut params: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for pair in q.split('&').filter(|p| !p.is_empty()) {
            let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
            let k = decode_percent_once(k_raw)?.to_ascii_lowercase();
            let v = decode_percent_once(v_raw)?;
            params.entry(k).or_default().push(v);
        }
        for (k, mut vals) in params {
            vals.sort();
            canon_res.push('\n');
            canon_res.push_str(&k);
            canon_res.push(':');
            canon_res.push_str(&vals.join(","));
        }
    }
    let string_to_sign = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{canon_hdrs}{canon_res}",
        method.to_ascii_uppercase(),
        find_hdr("content-encoding"),
        find_hdr("content-language"),
        find_hdr("content-length"),
        find_hdr("content-md5"),
        find_hdr("content-type"),
        "",
        find_hdr("if-modified-since"),
        find_hdr("if-match"),
        find_hdr("if-none-match"),
        find_hdr("if-unmodified-since"),
        find_hdr("range"),
    );
    let mac = hmac_sha256(&key_bytes, string_to_sign.as_bytes());
    let sig_b64 = encode_base64(&mac);
    Ok(vec![
        ("x-ms-date".to_string(), http_date.to_string()),
        ("x-ms-version".to_string(), api_version.to_string()),
        (
            "Authorization".to_string(),
            format!("SharedKey {account_name}:{sig_b64}"),
        ),
    ])
}

/// [`DapTransport`] wrapper that signs each outgoing request for a resolved
/// cloud object-store target (AWS SigV4, GCS Bearer, or Azure SharedKey).
pub struct SigningTransport<T> {
    inner: T,
    target: ResolvedObjectStore,
    clock: Arc<dyn Fn() -> u64 + Send + Sync>,
}

impl<T: DapTransport> SigningTransport<T> {
    /// Wrap `inner` using the system UTC clock for request signatures.
    pub fn new(inner: T, target: ResolvedObjectStore) -> Self {
        Self {
            inner,
            target,
            clock: Arc::new(current_unix_secs),
        }
    }

    /// Wrap `inner` with a deterministic clock callback (useful for testing).
    pub fn with_clock(
        inner: T,
        target: ResolvedObjectStore,
        clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    ) -> Self {
        Self {
            inner,
            target,
            clock,
        }
    }
}

#[inline(never)]
fn execute_signed(
    inner: &dyn DapTransport,
    target: &ResolvedObjectStore,
    clock: &(dyn Fn() -> u64 + Send + Sync),
    request: &DapRequest,
    limits: &DapLimits,
) -> Result<DapResponse> {
    let mut req = request.clone();
    let now = clock();
    let extra = match &target.auth {
        ResolvedAuth::None => Vec::new(),
        ResolvedAuth::Bearer(tok) => {
            vec![("Authorization".to_string(), format!("Bearer {tok}"))]
        }
        ResolvedAuth::S3SigV4 {
            region,
            service,
            payload_hash,
            creds,
        } => {
            let amz_date = format_amz_date(now);
            let parsed = if req.url == target.url {
                &target.parsed
            } else {
                // Sign the concrete request target (e.g. Zarr sub-keys under a store prefix).
                &ParsedUrl::parse_raw_http(&req.url)?
            };
            let host = parsed.host_header();
            let computed_hash;
            let eff_payload_hash: &str = if payload_hash == "UNSIGNED-PAYLOAD" {
                "UNSIGNED-PAYLOAD"
            } else if let Some(body) = &req.body {
                computed_hash = sha256_hex(body);
                &computed_hash
            } else {
                payload_hash
            };
            let sig_req = SigV4Request {
                method: req.method.as_str(),
                uri: &parsed.path,
                query: parsed.query.as_deref().unwrap_or(""),
                host: &host,
                headers: &req.headers,
                payload_hash: eff_payload_hash,
                amz_date: &amz_date,
                include_content_sha256_header: true,
            };
            sign_aws_sigv4_inner(&sig_req, creds, region, service, true)?
        }
        ResolvedAuth::AzureSharedKey {
            account_name,
            account_key_b64,
            api_version,
            canonical_resource_path,
        } => {
            let http_date = format_http_date(now);
            if let Some(body) = &req.body {
                if !body.is_empty()
                    && !req
                        .headers
                        .iter()
                        .any(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                {
                    req.headers
                        .push(("Content-Length".to_string(), body.len().to_string()));
                }
            }
            let parsed_owned;
            let (parsed, res_path): (&ParsedUrl, std::borrow::Cow<'_, str>) =
                if req.url == target.url {
                    (
                        &target.parsed,
                        std::borrow::Cow::Borrowed(canonical_resource_path.as_str()),
                    )
                } else {
                    parsed_owned = ParsedUrl::parse_raw_http(&req.url)?;
                    let derived =
                        match canonical_resource_path.strip_suffix(target.parsed.path.as_str()) {
                            Some(prefix) => format!("{prefix}{}", parsed_owned.path),
                            None => format!("/{account_name}{}", parsed_owned.path),
                        };
                    (&parsed_owned, std::borrow::Cow::Owned(derived))
                };
            sign_azure_shared_key(
                req.method.as_str(),
                account_name,
                account_key_b64,
                api_version,
                res_path.as_ref(),
                parsed.query.as_deref(),
                &http_date,
                &req.headers,
            )?
        }
    };
    for (name, value) in extra {
        req.headers
            .retain(|(existing, _)| !existing.eq_ignore_ascii_case(&name));
        req.headers.push((name, value));
    }
    inner.execute(&req, limits)
}

impl<T: DapTransport> DapTransport for SigningTransport<T> {
    fn execute(&self, request: &DapRequest, limits: &DapLimits) -> Result<DapResponse> {
        execute_signed(
            &self.inner,
            &self.target,
            self.clock.as_ref(),
            request,
            limits,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_and_hmac_vectors() {
        assert_eq!(sha256_hex(b""), EMPTY_SHA256_HEX);
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // RFC 4231 Test Case 2
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex_lower(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // Long key (> 64 bytes) hashes key first per RFC 2104.
        let long_key = vec![0xaa_u8; 131];
        let mac_long = hmac_sha256(
            &long_key,
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            hex_lower(&mac_long),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn aws_sigv4_official_s3_get_and_vanilla_vectors() {
        let s3_creds = S3Credentials {
            access_key_id: "AKIAIOSFODNN7EXAMPLE".to_string(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string(),
            session_token: None,
        };
        let s3_hdrs = vec![("Range".to_string(), "bytes=0-9".to_string())];
        let s3_req = SigV4Request {
            method: "GET",
            uri: "/test.txt",
            query: "",
            host: "examplebucket.s3.amazonaws.com",
            headers: &s3_hdrs,
            payload_hash: EMPTY_SHA256_HEX,
            amz_date: "20130524T000000Z",
            include_content_sha256_header: true,
        };
        let art = compute_aws_sigv4(&s3_req, &s3_creds, "us-east-1", "s3").unwrap();
        assert_eq!(
            sha256_hex(art.canonical_request.as_bytes()),
            "7344ae5b7ee6c3e7e6b0fe0640412a37625d1fbfff95c48bbb2dc43964946972"
        );
        assert_eq!(
            art.signature,
            "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );
        assert_eq!(
            art.authorization,
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );

        // AWS SigV4 test suite: get-vanilla
        let suite_creds = S3Credentials {
            access_key_id: "AKIDEXAMPLE".to_string(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".to_string(),
            session_token: None,
        };
        let suite_req = SigV4Request {
            method: "GET",
            uri: "/",
            query: "",
            host: "example.amazonaws.com",
            headers: &[],
            payload_hash: EMPTY_SHA256_HEX,
            amz_date: "20150830T123600Z",
            include_content_sha256_header: false,
        };
        let suite_art =
            compute_aws_sigv4(&suite_req, &suite_creds, "us-east-1", "service").unwrap();
        assert_eq!(
            suite_art.signature,
            "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
        );
        assert_eq!(suite_art.signed_headers, "host;x-amz-date");

        // Debug redacts secrets.
        let dbg = format!("{s3_creds:?}");
        assert!(!dbg.contains(&s3_creds.secret_access_key));
    }

    #[test]
    fn date_formatting_and_uri_resolution() {
        assert_eq!(format_amz_date(1_369_353_600), "20130524T000000Z");
        assert_eq!(
            format_http_date(1_369_353_600),
            "Fri, 24 May 2013 00:00:00 GMT"
        );
        let cfg = ObjectStoreConfig::default();
        let s3 = resolve_object_store_uri("s3://my-bucket/dir/file.nc", &cfg).unwrap();
        assert_eq!(
            s3.url,
            "https://my-bucket.s3.us-east-1.amazonaws.com/dir/file.nc"
        );
        let mut custom = ObjectStoreConfig::default();
        custom.s3.endpoint = Some("http://127.0.0.1:9000".to_string());
        custom.s3.path_style = true;
        let s3_path = resolve_object_store_uri("s3://my-bucket/dir/file.nc", &custom).unwrap();
        assert_eq!(s3_path.url, "http://127.0.0.1:9000/my-bucket/dir/file.nc");
        let gs = resolve_object_store_uri("gs://pub-bucket/a/b.nc", &cfg).unwrap();
        assert_eq!(gs.url, "https://storage.googleapis.com/pub-bucket/a/b.nc");
        let abfs =
            resolve_object_store_uri("abfss://data@acct.dfs.core.windows.net/x.nc", &cfg).unwrap();
        assert_eq!(abfs.url, "https://acct.blob.core.windows.net/data/x.nc");
        let mut az_sas = ObjectStoreConfig::default();
        az_sas.azure.auth = AzureAuth::SasToken("?sv=2023-11-03&sig=abc".to_string());
        let az = resolve_object_store_uri("abfs://cont@acct.blob.core.windows.net/x.nc", &az_sas)
            .unwrap();
        assert_eq!(
            az.url,
            "http://acct.blob.core.windows.net/cont/x.nc?sv=2023-11-03&sig=abc"
        );
    }

    #[test]
    fn azure_shared_key_and_base64_roundtrip() {
        let raw_key = b"0123456789abcdef0123456789abcdef";
        let key_b64 = encode_base64(raw_key);
        assert_eq!(decode_base64(&key_b64).unwrap(), raw_key);
        let hdrs = vec![("Range".to_string(), "bytes=0-15".to_string())];
        let signed = sign_azure_shared_key(
            "GET",
            "acct",
            &key_b64,
            "2023-11-03",
            "/acct/cont/file.nc",
            Some("comp=metadata"),
            "Fri, 24 May 2013 00:00:00 GMT",
            &hdrs,
        )
        .unwrap();
        assert!(signed
            .iter()
            .any(|(k, v)| k == "Authorization" && v.starts_with("SharedKey acct:")));
        assert!(signed
            .iter()
            .any(|(k, v)| k == "x-ms-version" && v == "2023-11-03"));
    }

    #[test]
    fn signing_transport_avoids_double_encoding_and_rejects_azure_account_mismatch() {
        let mut s3_cfg = ObjectStoreConfig::default();
        s3_cfg.s3.endpoint = Some("http://127.0.0.1:9000".to_string());
        s3_cfg.s3.path_style = true;
        let creds = S3Credentials {
            access_key_id: "AKIDEXAMPLE".to_string(),
            secret_access_key: "SECRETEXAMPLE".to_string(),
            session_token: None,
        };
        s3_cfg.s3.credentials = Some(creds.clone());
        let resolved = resolve_object_store_uri("s3://bucket/dir/my file+1.nc", &s3_cfg).unwrap();
        assert_eq!(resolved.parsed.path, "/bucket/dir/my%20file%2B1.nc");

        let direct_art = compute_aws_sigv4_inner(
            &SigV4Request {
                method: "GET",
                uri: "/bucket/dir/my%20file%2B1.nc",
                query: "versionId=foo%2Bbar&a=1",
                host: "127.0.0.1:9000",
                headers: &[],
                payload_hash: EMPTY_SHA256_HEX,
                amz_date: "20130524T000000Z",
                include_content_sha256_header: true,
            },
            &creds,
            "us-east-1",
            "s3",
            true,
        )
        .unwrap();
        assert!(direct_art
            .canonical_request
            .contains("\n/bucket/dir/my%20file%2B1.nc\n"));
        assert!(direct_art
            .canonical_request
            .contains("\na=1&versionId=foo%2Bbar\n"));
        assert!(!direct_art.canonical_request.contains("%2520"));
        assert!(!direct_art.canonical_request.contains("%252B"));

        // Verify SigningTransport produces the exact same non-double-encoded signature.
        struct CaptureTransport(std::sync::Mutex<Option<String>>);
        impl DapTransport for CaptureTransport {
            fn execute(&self, req: &DapRequest, _limits: &DapLimits) -> Result<DapResponse> {
                if let Some((_, v)) = req
                    .headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
                {
                    *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(v.clone());
                }
                Ok(DapResponse {
                    status: 200,
                    reason: "OK".to_string(),
                    headers: vec![],
                    body: vec![],
                })
            }
        }
        let expected_art = compute_aws_sigv4_inner(
            &SigV4Request {
                method: "GET",
                uri: "/bucket/dir/my%20file%2B1.nc",
                query: "",
                host: "127.0.0.1:9000",
                headers: &[],
                payload_hash: EMPTY_SHA256_HEX,
                amz_date: "20130524T000000Z",
                include_content_sha256_header: true,
            },
            &creds,
            "us-east-1",
            "s3",
            true,
        )
        .unwrap();
        let cap = Arc::new(CaptureTransport(std::sync::Mutex::new(None)));
        let st =
            SigningTransport::with_clock(cap.clone(), resolved.clone(), Arc::new(|| 1_369_353_600));
        st.execute(
            &DapRequest::get(&resolved.url, std::time::Duration::from_secs(1)),
            &DapLimits::default(),
        )
        .unwrap();
        assert_eq!(
            cap.0.lock().unwrap_or_else(|e| e.into_inner()).as_deref(),
            Some(expected_art.authorization.as_str())
        );

        let mut az_cfg = ObjectStoreConfig::default();
        az_cfg.azure.auth = AzureAuth::SharedKey {
            account_name: "acct2".to_string(),
            account_key_b64: "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY=".to_string(),
        };
        let mismatch =
            resolve_object_store_uri("abfss://data@acct1.dfs.core.windows.net/x.nc", &az_cfg);
        assert!(matches!(mismatch, Err(Error::InvalidUrl(_))));
    }

    #[test]
    fn signing_transport_signs_put_payload_and_subkeys() {
        let mut s3_cfg = ObjectStoreConfig::default();
        s3_cfg.s3.endpoint = Some("http://127.0.0.1:9000".to_string());
        s3_cfg.s3.path_style = true;
        let creds = S3Credentials {
            access_key_id: "AKIDEXAMPLE".to_string(),
            secret_access_key: "SECRETEXAMPLE".to_string(),
            session_token: None,
        };
        s3_cfg.s3.credentials = Some(creds.clone());
        let resolved = resolve_object_store_uri("s3://bucket/store.zarr", &s3_cfg).unwrap();

        struct CaptureHeaders(std::sync::Mutex<Vec<(String, String)>>);
        impl DapTransport for CaptureHeaders {
            fn execute(&self, req: &DapRequest, _limits: &DapLimits) -> Result<DapResponse> {
                *self.0.lock().unwrap_or_else(|e| e.into_inner()) = req.headers.clone();
                Ok(DapResponse {
                    status: 200,
                    reason: "OK".to_string(),
                    headers: vec![],
                    body: vec![],
                })
            }
        }
        let body = b"{\"zarr_format\":3}".to_vec();
        let sub_url = format!("{}/zarr.json", resolved.url);
        let expected_hash = sha256_hex(&body);
        let expected_art = compute_aws_sigv4_inner(
            &SigV4Request {
                method: "PUT",
                uri: "/bucket/store.zarr/zarr.json",
                query: "",
                host: "127.0.0.1:9000",
                headers: &[],
                payload_hash: &expected_hash,
                amz_date: "20130524T000000Z",
                include_content_sha256_header: true,
            },
            &creds,
            "us-east-1",
            "s3",
            true,
        )
        .unwrap();

        let cap = Arc::new(CaptureHeaders(std::sync::Mutex::new(Vec::new())));
        let st = SigningTransport::with_clock(cap.clone(), resolved, Arc::new(|| 1_369_353_600));
        st.execute(
            &DapRequest::put(sub_url, body, std::time::Duration::from_secs(1)),
            &DapLimits::default(),
        )
        .unwrap();
        let captured = cap.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert!(captured
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("x-amz-content-sha256") && v == &expected_hash));
        assert!(captured
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("authorization")
                && v == &expected_art.authorization));
    }

    #[test]
    fn signing_transport_azure_subkey_container_equals_account_name() {
        let key_b64 = "aGVsbG8td29ybGQtMzItYnl0ZS10ZXN0LWtleS0xMjM0NTY=";
        let mut cfg = ObjectStoreConfig::default();
        cfg.azure.account = Some("myacct".to_string());
        cfg.azure.auth = AzureAuth::SharedKey {
            account_name: "myacct".to_string(),
            account_key_b64: key_b64.to_string(),
        };

        struct CaptureAuth(std::sync::Mutex<Vec<(String, String)>>);
        impl DapTransport for CaptureAuth {
            fn execute(&self, req: &DapRequest, _limits: &DapLimits) -> Result<DapResponse> {
                *self.0.lock().unwrap_or_else(|e| e.into_inner()) = req.headers.clone();
                Ok(DapResponse {
                    status: 200,
                    reason: "OK".to_string(),
                    headers: vec![],
                    body: vec![],
                })
            }
        }

        // Standard Azure Blob where container == account_name ("myacct").
        let resolved = resolve_object_store_uri("az://myacct/store.zarr", &cfg).unwrap();
        let cap = Arc::new(CaptureAuth(std::sync::Mutex::new(Vec::new())));
        let st =
            SigningTransport::with_clock(cap.clone(), resolved.clone(), Arc::new(|| 1_700_000_000));
        let sub_url = format!("{}/zarr.json", resolved.url);
        let body = b"{\"zarr_format\":3}".to_vec();
        st.execute(
            &DapRequest::put(sub_url, body.clone(), std::time::Duration::from_secs(1)),
            &DapLimits::default(),
        )
        .unwrap();
        let captured = cap.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let expected = sign_azure_shared_key(
            "PUT",
            "myacct",
            key_b64,
            &cfg.azure.api_version,
            "/myacct/myacct/store.zarr/zarr.json",
            None,
            &format_http_date(1_700_000_000),
            &[("Content-Length".to_string(), body.len().to_string())],
        )
        .unwrap();
        let expected_auth = expected
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
            .map(|(_, v)| v.as_str())
            .unwrap();
        assert!(captured
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == expected_auth));

        // Azurite emulator endpoint already carrying /{account_name} must not double-prefix.
        let mut azurite_cfg = cfg.clone();
        azurite_cfg.azure.endpoint = Some("http://127.0.0.1:10000/myacct".to_string());
        let az_resolved = resolve_object_store_uri("az://data/store.zarr", &azurite_cfg).unwrap();
        let cap2 = Arc::new(CaptureAuth(std::sync::Mutex::new(Vec::new())));
        let st2 = SigningTransport::with_clock(
            cap2.clone(),
            az_resolved.clone(),
            Arc::new(|| 1_700_000_000),
        );
        st2.execute(
            &DapRequest::get(
                format!("{}/zarr.json", az_resolved.url),
                std::time::Duration::from_secs(1),
            ),
            &DapLimits::default(),
        )
        .unwrap();
        let captured2 = cap2.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let expected2 = sign_azure_shared_key(
            "GET",
            "myacct",
            key_b64,
            &azurite_cfg.azure.api_version,
            "/myacct/data/store.zarr/zarr.json",
            None,
            &format_http_date(1_700_000_000),
            &[],
        )
        .unwrap();
        let expected_auth2 = expected2
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
            .map(|(_, v)| v.as_str())
            .unwrap();
        assert!(captured2
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == expected_auth2));
    }
}
