//! Pluggable blocking HTTP transport, direct-only `std::net` HTTP/1.1 client,
//! authentication helpers, bounded retry/backoff, redirects, and cookie jar.

use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::tls::{TlsConnector, TlsStream};
use crate::url::ParsedUrl;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// HTTP method used by DAP, range-request, and object-store operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Head,
    Put,
    Delete,
}

impl HttpMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Head => "HEAD",
            Self::Put => "PUT",
            Self::Delete => "DELETE",
        }
    }
}

/// Outgoing DAP / object-store HTTP request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DapRequest {
    pub method: HttpMethod,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub timeout: Duration,
    pub body: Option<Vec<u8>>,
}

impl DapRequest {
    pub fn get(url: impl Into<String>, timeout: Duration) -> Self {
        Self {
            method: HttpMethod::Get,
            url: url.into(),
            headers: Vec::new(),
            timeout,
            body: None,
        }
    }

    pub fn head(url: impl Into<String>, timeout: Duration) -> Self {
        Self {
            method: HttpMethod::Head,
            url: url.into(),
            headers: Vec::new(),
            timeout,
            body: None,
        }
    }

    pub fn put(url: impl Into<String>, body: Vec<u8>, timeout: Duration) -> Self {
        Self {
            method: HttpMethod::Put,
            url: url.into(),
            headers: Vec::new(),
            timeout,
            body: Some(body),
        }
    }

    pub fn delete(url: impl Into<String>, timeout: Duration) -> Self {
        Self {
            method: HttpMethod::Delete,
            url: url.into(),
            headers: Vec::new(),
            timeout,
            body: None,
        }
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }
}

/// Incoming DAP HTTP response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DapResponse {
    pub status: u16,
    pub reason: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl DapResponse {
    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// Return the first header value matching `name` (case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Return all header values matching `name` (case-insensitive).
    pub fn header_all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.headers
            .iter()
            .filter(move |(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn content_type(&self) -> Option<&str> {
        self.header("content-type")
    }
}

/// Blocking HTTP transport abstraction (zero forced async runtime).
///
/// Implementors can supply custom TLS clients, Earthdata cookie/OAuth flows,
/// or deterministic in-memory mock servers for testing.
pub trait DapTransport: Send + Sync {
    fn execute(&self, request: &DapRequest, limits: &DapLimits) -> Result<DapResponse>;
}

impl<T: DapTransport + ?Sized> DapTransport for std::sync::Arc<T> {
    fn execute(&self, request: &DapRequest, limits: &DapLimits) -> Result<DapResponse> {
        (**self).execute(request, limits)
    }
}

/// Authentication material attached to outgoing DAP requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthConfig {
    /// `Authorization: Bearer <token>`.
    Bearer(String),
    /// `Authorization: Basic <base64(user:pass)>`.
    Basic { username: String, password: String },
    /// Arbitrary custom header name/value pair.
    Header { name: String, value: String },
}

impl AuthConfig {
    /// Convert into an `(header_name, header_value)` pair.
    pub fn to_header(&self) -> Result<(String, String)> {
        let (name, value) = match self {
            Self::Bearer(token) => ("Authorization".to_string(), format!("Bearer {token}")),
            Self::Basic { username, password } => {
                let raw = format!("{username}:{password}");
                (
                    "Authorization".to_string(),
                    format!("Basic {}", encode_base64(raw.as_bytes())),
                )
            }
            Self::Header { name, value } => (name.clone(), value.clone()),
        };
        validate_header_pair(&name, &value)?;
        Ok((name, value))
    }

    /// Parse credentials for `host` from `.netrc`-formatted text.
    ///
    /// An exact `machine <host>` entry always takes precedence over a `default`
    /// entry, regardless of order in the file.
    pub fn from_netrc_str(content: &str, host: &str) -> Option<Self> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum MatchKind {
            None,
            Exact,
            Default,
        }

        let tokens: Vec<&str> = content.split_whitespace().collect();
        let mut idx = 0usize;
        let mut active = MatchKind::None;
        let mut cur_login: Option<String> = None;
        let mut cur_password: Option<String> = None;
        let mut default_creds: Option<(String, String)> = None;
        let mut exact_creds: Option<(String, String)> = None;

        let commit = |kind: MatchKind,
                      login: &mut Option<String>,
                      password: &mut Option<String>,
                      exact_out: &mut Option<(String, String)>,
                      default_out: &mut Option<(String, String)>| {
            let l = login.take();
            let p = password.take();
            if let (Some(u), Some(pw)) = (l, p) {
                match kind {
                    MatchKind::Exact => *exact_out = Some((u, pw)),
                    MatchKind::Default => *default_out = Some((u, pw)),
                    MatchKind::None => {}
                }
            }
        };

        while let Some(&tok) = tokens.get(idx) {
            idx += 1;
            match tok {
                "machine" => {
                    commit(
                        active,
                        &mut cur_login,
                        &mut cur_password,
                        &mut exact_creds,
                        &mut default_creds,
                    );
                    if active == MatchKind::Exact && exact_creds.is_some() {
                        break;
                    }
                    let machine = tokens.get(idx).copied()?;
                    idx += 1;
                    active = if machine.eq_ignore_ascii_case(host) {
                        MatchKind::Exact
                    } else {
                        MatchKind::None
                    };
                }
                "default" => {
                    commit(
                        active,
                        &mut cur_login,
                        &mut cur_password,
                        &mut exact_creds,
                        &mut default_creds,
                    );
                    if active == MatchKind::Exact && exact_creds.is_some() {
                        break;
                    }
                    active = MatchKind::Default;
                }
                "login" if active != MatchKind::None => {
                    cur_login = tokens.get(idx).copied().map(str::to_string);
                    idx += 1;
                }
                "password" if active != MatchKind::None => {
                    cur_password = tokens.get(idx).copied().map(str::to_string);
                    idx += 1;
                }
                _ => {}
            }
        }
        commit(
            active,
            &mut cur_login,
            &mut cur_password,
            &mut exact_creds,
            &mut default_creds,
        );

        let (username, password) = exact_creds.or(default_creds)?;
        Some(Self::Basic { username, password })
    }
}

/// Bounded retry/backoff configuration for transient HTTP and I/O failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetryPolicy {
    pub max_retries: usize,
    pub base_backoff: Duration,
    pub max_backoff: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_backoff: Duration::from_millis(100),
            max_backoff: Duration::from_secs(5),
        }
    }
}

impl RetryPolicy {
    pub fn is_retryable_status(status: u16) -> bool {
        matches!(status, 429 | 502 | 503 | 504)
    }

    pub fn backoff_for_attempt(&self, attempt: usize, retry_after_secs: Option<u64>) -> Duration {
        if let Some(secs) = retry_after_secs {
            return Duration::from_secs(secs).min(self.max_backoff);
        }
        let shift = attempt.min(16) as u32;
        let factor = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
        self.base_backoff
            .checked_mul(factor)
            .unwrap_or(self.max_backoff)
            .min(self.max_backoff)
    }
}

/// Configuration for per-origin HTTP/1.1 keep-alive connection pooling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionPoolConfig {
    /// Whether idle HTTP/1.1 connections are retained and reused across requests.
    pub enabled: bool,
    /// Maximum idle connections cached per `(scheme, host, port)` origin.
    pub max_idle_per_origin: usize,
    /// Maximum total idle connections retained across all origins.
    pub max_idle_total: usize,
    /// Evict pooled connections idle longer than this duration.
    pub idle_timeout: Duration,
}

impl Default for ConnectionPoolConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_idle_per_origin: 8,
            max_idle_total: 32,
            idle_timeout: Duration::from_secs(60),
        }
    }
}

impl ConnectionPoolConfig {
    fn is_active(&self) -> bool {
        self.enabled
            && self.max_idle_per_origin > 0
            && self.max_idle_total > 0
            && !self.idle_timeout.is_zero()
    }
}

/// Configuration for [`StdHttpTransport`] (strictly direct-only; never reads proxy env vars).
#[derive(Clone)]
pub struct HttpClientConfig {
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
    pub user_agent: String,
    pub auth: Option<AuthConfig>,
    pub extra_headers: Vec<(String, String)>,
    pub retry: RetryPolicy,
    pub follow_redirects: bool,
    pub use_cookies: bool,
    /// Optional pluggable TLS connector enabling direct `https://` without OpenSSL.
    pub tls_connector: Option<Arc<dyn TlsConnector>>,
    /// Per-origin HTTP/1.1 keep-alive connection pooling settings.
    pub pool: ConnectionPoolConfig,
}

impl fmt::Debug for HttpClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpClientConfig")
            .field("connect_timeout", &self.connect_timeout)
            .field("read_timeout", &self.read_timeout)
            .field("user_agent", &self.user_agent)
            .field("auth", &self.auth)
            .field("extra_headers", &self.extra_headers)
            .field("retry", &self.retry)
            .field("follow_redirects", &self.follow_redirects)
            .field("use_cookies", &self.use_cookies)
            .field(
                "tls_connector",
                &self.tls_connector.as_ref().map(|_| "<TlsConnector>"),
            )
            .field("pool", &self.pool)
            .finish()
    }
}

impl Default for HttpClientConfig {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(10),
            read_timeout: Duration::from_secs(30),
            user_agent: concat!("netcdf-dap/", env!("CARGO_PKG_VERSION")).to_string(),
            auth: None,
            extra_headers: Vec::new(),
            retry: RetryPolicy::default(),
            follow_redirects: true,
            use_cookies: true,
            tls_connector: None,
            pool: ConnectionPoolConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
struct StoredCookie {
    domain: String,
    path: String,
    name: String,
    value: String,
}

#[derive(Default)]
struct CookieJar {
    cookies: Mutex<Vec<StoredCookie>>,
}

impl CookieJar {
    fn store_from_headers(&self, url: &ParsedUrl, headers: &[(String, String)]) {
        let Ok(mut guard) = self.cookies.lock() else {
            return;
        };
        let default_domain = url.host.to_ascii_lowercase();
        let default_path = url
            .path
            .rfind('/')
            .and_then(|idx| url.path.get(..=idx))
            .unwrap_or("/")
            .to_string();

        for (k, v) in headers {
            if !k.eq_ignore_ascii_case("set-cookie") {
                continue;
            }
            let mut parts = v.split(';');
            let Some(nv) = parts.next() else {
                continue;
            };
            let Some((name, value)) = nv.split_once('=') else {
                continue;
            };
            let name = name.trim().to_string();
            let value = value.trim().to_string();
            if name.is_empty() {
                continue;
            }
            let mut domain = default_domain.clone();
            let mut path = default_path.clone();
            for attr in parts {
                let attr = attr.trim();
                if let Some((ak, av)) = attr.split_once('=') {
                    let ak = ak.trim().to_ascii_lowercase();
                    let av = av.trim();
                    if ak == "domain" && !av.is_empty() {
                        let candidate = av.trim_start_matches('.').to_ascii_lowercase();
                        if cookie_domain_matches(&default_domain, &candidate) {
                            domain = candidate;
                        } else {
                            // Reject cross-domain cookie spoofing.
                            domain.clear();
                        }
                    } else if ak == "path" && !av.is_empty() {
                        path = av.to_string();
                    }
                }
            }
            if domain.is_empty() {
                continue;
            }
            if let Some(existing) = guard
                .iter_mut()
                .find(|c| c.domain == domain && c.path == path && c.name == name)
            {
                existing.value = value;
            } else {
                guard.push(StoredCookie {
                    domain,
                    path,
                    name,
                    value,
                });
            }
        }
    }

    fn cookie_header(&self, url: &ParsedUrl) -> Option<String> {
        let guard = self.cookies.lock().ok()?;
        let host = url.host.to_ascii_lowercase();
        let mut pairs = Vec::new();
        for c in guard.iter() {
            let domain_ok = cookie_domain_matches(&host, &c.domain);
            let path_ok = cookie_path_matches(&url.path, &c.path);
            if domain_ok && path_ok {
                pairs.push(format!("{}={}", c.name, c.value));
            }
        }
        if pairs.is_empty() {
            None
        } else {
            Some(pairs.join("; "))
        }
    }
}

type OriginKey = (String, String, u16);

enum TransportStream {
    Plain(TcpStream),
    Tls(Box<dyn TlsStream>),
}

impl TransportStream {
    fn set_timeouts(&self, timeout: Duration) -> io::Result<()> {
        match self {
            Self::Plain(s) => {
                s.set_read_timeout(Some(timeout))?;
                s.set_write_timeout(Some(timeout))
            }
            Self::Tls(s) => {
                s.set_read_timeout(Some(timeout))?;
                s.set_write_timeout(Some(timeout))
            }
        }
    }

    fn close_gracefully(&mut self) {
        if let Self::Tls(s) = self {
            let _ = s.close_notify();
        }
    }
}

impl Read for TransportStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for TransportStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

struct PooledConn {
    stream: TransportStream,
    idle_since: Instant,
}

#[derive(Default)]
struct PoolState {
    by_origin: HashMap<OriginKey, VecDeque<PooledConn>>,
    total_idle: usize,
    reused_count: u64,
    opened_count: u64,
}

impl PoolState {
    fn evict_expired(&mut self, idle_timeout: Duration, now: Instant) {
        let mut removed = 0usize;
        self.by_origin.retain(|_, queue| {
            queue.retain(|conn| {
                let keep = now.saturating_duration_since(conn.idle_since) < idle_timeout;
                if !keep {
                    removed += 1;
                }
                keep
            });
            !queue.is_empty()
        });
        self.total_idle = self.total_idle.saturating_sub(removed);
    }

    fn checkout(&mut self, key: &OriginKey, idle_timeout: Duration) -> Option<TransportStream> {
        let now = Instant::now();
        let queue = self.by_origin.get_mut(key)?;
        while let Some(mut conn) = queue.pop_back() {
            self.total_idle = self.total_idle.saturating_sub(1);
            if now.saturating_duration_since(conn.idle_since) < idle_timeout {
                self.reused_count = self.reused_count.saturating_add(1);
                if queue.is_empty() {
                    self.by_origin.remove(key);
                }
                return Some(conn.stream);
            }
            conn.stream.close_gracefully();
        }
        self.by_origin.remove(key);
        None
    }

    fn checkin(&mut self, key: OriginKey, mut stream: TransportStream, cfg: &ConnectionPoolConfig) {
        let now = Instant::now();
        self.evict_expired(cfg.idle_timeout, now);
        if self.total_idle >= cfg.max_idle_total {
            // Evict the oldest idle entry from any origin to preserve the global cap.
            let oldest_key = self
                .by_origin
                .iter()
                .filter_map(|(k, q)| q.front().map(|c| (k.clone(), c.idle_since)))
                .min_by_key(|(_, ts)| *ts)
                .map(|(k, _)| k);
            if let Some(evict_key) = oldest_key {
                if let Some(q) = self.by_origin.get_mut(&evict_key) {
                    if let Some(mut evicted) = q.pop_front() {
                        evicted.stream.close_gracefully();
                        self.total_idle = self.total_idle.saturating_sub(1);
                    }
                    if q.is_empty() {
                        self.by_origin.remove(&evict_key);
                    }
                }
            }
        }
        if self.total_idle >= cfg.max_idle_total {
            stream.close_gracefully();
            return;
        }
        let queue = self.by_origin.entry(key).or_default();
        while queue.len() >= cfg.max_idle_per_origin {
            if let Some(mut evicted) = queue.pop_front() {
                evicted.stream.close_gracefully();
                self.total_idle = self.total_idle.saturating_sub(1);
            } else {
                break;
            }
        }
        queue.push_back(PooledConn {
            stream,
            idle_since: now,
        });
        self.total_idle = self.total_idle.saturating_add(1);
    }
}

/// Direct-only blocking HTTP/1.1 client built on `std::net::TcpStream` with an
/// optional pluggable [`TlsConnector`] for `https://` and bounded per-origin
/// keep-alive connection pooling.
///
/// Does not read `HTTP_PROXY`, `HTTPS_PROXY`, or `ALL_PROXY`. Plain `http://` is
/// supported natively; `https://` requires [`HttpClientConfig::tls_connector`]
/// (returning [`Error::Unsupported`] when unset).
pub struct StdHttpTransport {
    config: HttpClientConfig,
    cookies: CookieJar,
    pool: Mutex<PoolState>,
}

impl StdHttpTransport {
    pub fn new(config: HttpClientConfig) -> Self {
        Self {
            config,
            cookies: CookieJar::default(),
            pool: Mutex::new(PoolState::default()),
        }
    }

    /// Number of idle keep-alive connections currently cached in the pool.
    pub fn pool_idle_count(&self) -> usize {
        self.pool.lock().map(|g| g.total_idle).unwrap_or(0)
    }

    /// Cumulative number of requests dispatched over reused pooled connections.
    pub fn pool_reused_count(&self) -> u64 {
        self.pool.lock().map(|g| g.reused_count).unwrap_or(0)
    }

    /// Cumulative number of newly opened TCP/TLS connections.
    pub fn pool_opened_count(&self) -> u64 {
        self.pool.lock().map(|g| g.opened_count).unwrap_or(0)
    }

    fn connect_stream(&self, url: &ParsedUrl, io_timeout: Duration) -> Result<TransportStream> {
        let tls_opt = match url.scheme.as_str() {
            "http" => None,
            "https" => Some(self.config.tls_connector.as_ref().ok_or_else(|| {
                Error::Unsupported(
                    "https:// requires HttpClientConfig::tls_connector (e.g. a rustls TlsConnector) or a custom DapTransport".to_string(),
                )
            })?),
            other => {
                return Err(Error::Unsupported(format!(
                    "StdHttpTransport supports http:// and https:// (with TlsConnector) only; scheme '{other}' is unsupported"
                )));
            }
        };

        let addr = (url.host.as_str(), url.port)
            .to_socket_addrs()
            .map_err(Error::Io)?
            .next()
            .ok_or_else(|| Error::InvalidUrl(format!("could not resolve host '{}'", url.host)))?;

        let tcp = TcpStream::connect_timeout(&addr, self.config.connect_timeout)?;
        let _ = tcp.set_nodelay(true);
        tcp.set_read_timeout(Some(io_timeout))?;
        tcp.set_write_timeout(Some(io_timeout))?;

        let stream = match tls_opt {
            None => TransportStream::Plain(tcp),
            Some(connector) => {
                let tls_stream = connector.connect(&url.host, tcp)?;
                let wrapped = TransportStream::Tls(tls_stream);
                wrapped.set_timeouts(io_timeout)?;
                wrapped
            }
        };
        if let Ok(mut guard) = self.pool.lock() {
            guard.opened_count = guard.opened_count.saturating_add(1);
        }
        Ok(stream)
    }

    fn build_request_bytes(
        &self,
        url: &ParsedUrl,
        request: &DapRequest,
        include_auth: bool,
        keep_alive: bool,
    ) -> Result<(Vec<u8>, bool)> {
        let mut req_keep_alive = keep_alive;
        let conn_val = if keep_alive { "keep-alive" } else { "close" };
        let mut headers = vec![
            ("Host".to_string(), url.host_header()),
            ("User-Agent".to_string(), self.config.user_agent.clone()),
            ("Accept".to_string(), "*/*".to_string()),
            ("Connection".to_string(), conn_val.to_string()),
        ];

        let mut push_dedup = |k: &str, v: &str| {
            if k.eq_ignore_ascii_case("host") {
                return;
            }
            if k.eq_ignore_ascii_case("connection") {
                if v.split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("close"))
                {
                    req_keep_alive = false;
                    upsert_header(&mut headers, "Connection", "close");
                } else {
                    upsert_header(&mut headers, "Connection", conn_val);
                }
                return;
            }
            upsert_header(&mut headers, k, v);
        };

        if include_auth {
            if let Some(auth) = &self.config.auth {
                let (ak, av) = auth.to_header()?;
                push_dedup(&ak, &av);
            }
            for (k, v) in &self.config.extra_headers {
                push_dedup(k, v);
            }
            for (k, v) in &request.headers {
                push_dedup(k, v);
            }
        } else {
            // On cross-origin redirects, forward only safe non-credential headers.
            for (k, v) in &request.headers {
                if is_safe_cross_origin_header(k) {
                    push_dedup(k, v);
                }
            }
        }
        if include_auth && self.config.use_cookies {
            if let Some(cookie_val) = self.cookies.cookie_header(url) {
                if let Some((_, existing)) = headers
                    .iter_mut()
                    .find(|(hk, _)| hk.eq_ignore_ascii_case("cookie"))
                {
                    existing.push_str("; ");
                    existing.push_str(&cookie_val);
                } else {
                    headers.push(("Cookie".to_string(), cookie_val));
                }
            }
        }

        if let Some(body) = &request.body {
            upsert_header(&mut headers, "Content-Length", &body.len().to_string());
        }

        let mut raw_req = format!(
            "{} {} HTTP/1.1\r\n",
            request.method.as_str(),
            url.request_target()
        );
        for (k, v) in &headers {
            validate_header_pair(k, v)?;
            raw_req.push_str(k);
            raw_req.push_str(": ");
            raw_req.push_str(v);
            raw_req.push_str("\r\n");
        }
        raw_req.push_str("\r\n");
        let mut bytes = raw_req.into_bytes();
        if let Some(body) = &request.body {
            bytes.extend_from_slice(body);
        }
        Ok((bytes, req_keep_alive))
    }

    fn execute_once(
        &self,
        url: &ParsedUrl,
        request: &DapRequest,
        limits: &DapLimits,
        include_auth: bool,
    ) -> Result<DapResponse> {
        let io_timeout = if request.timeout.is_zero() {
            self.config.read_timeout
        } else {
            request.timeout
        };
        let pool_active = self.config.pool.is_active();
        let (raw_req, keep_alive) =
            self.build_request_bytes(url, request, include_auth, pool_active)?;
        let origin_key: OriginKey = (url.scheme.clone(), url.host.to_ascii_lowercase(), url.port);

        let mut retried_stale = false;
        loop {
            let pooled = if pool_active && !retried_stale {
                self.pool
                    .lock()
                    .ok()
                    .and_then(|mut g| g.checkout(&origin_key, self.config.pool.idle_timeout))
            } else {
                None
            };
            let reused = pooled.is_some();
            let mut stream = match pooled {
                Some(mut s) => {
                    if let Err(err) = s.set_timeouts(io_timeout) {
                        s.close_gracefully();
                        if !retried_stale {
                            retried_stale = true;
                            continue;
                        }
                        return Err(Error::Io(err));
                    }
                    s
                }
                None => self.connect_stream(url, io_timeout)?,
            };

            let write_res = stream.write_all(&raw_req).and_then(|()| stream.flush());
            if let Err(err) = write_res {
                stream.close_gracefully();
                if reused && !retried_stale && is_stale_io_error(&err) {
                    retried_stale = true;
                    continue;
                }
                return Err(Error::Io(err));
            }

            match read_http_response_inner(&mut stream, limits, request.method == HttpMethod::Head)
            {
                Ok((resp, reusable)) => {
                    if keep_alive && reusable {
                        if let Ok(mut guard) = self.pool.lock() {
                            guard.checkin(origin_key, stream, &self.config.pool);
                        }
                    } else {
                        stream.close_gracefully();
                    }
                    return Ok(resp);
                }
                Err((err, stale)) => {
                    stream.close_gracefully();
                    if reused && !retried_stale && stale {
                        retried_stale = true;
                        continue;
                    }
                    return Err(err);
                }
            }
        }
    }

    fn execute_with_redirects(
        &self,
        request: &DapRequest,
        limits: &DapLimits,
    ) -> Result<DapResponse> {
        let initial_url = ParsedUrl::parse_raw_http(&request.url)?;
        let initial_origin = initial_url.origin();
        let mut current_url = initial_url.clone();

        for hop in 0..=limits.max_redirects {
            let same_origin = current_url.origin() == initial_origin;
            let resp = self.execute_once(&current_url, request, limits, same_origin)?;
            if self.config.use_cookies {
                self.cookies.store_from_headers(&current_url, &resp.headers);
            }
            let is_redirect = matches!(resp.status, 301 | 302 | 303 | 307 | 308);
            if !self.config.follow_redirects || !is_redirect {
                return Ok(resp);
            }
            if hop == limits.max_redirects {
                return Err(Error::LimitExceeded {
                    label: "max_redirects",
                    actual: u64::try_from(hop + 1).unwrap_or(u64::MAX),
                    limit: u64::try_from(limits.max_redirects).unwrap_or(u64::MAX),
                });
            }
            let location = resp.header("location").ok_or_else(|| {
                Error::InvalidPayload(format!(
                    "HTTP {} redirect missing Location header",
                    resp.status
                ))
            })?;
            current_url = current_url.resolve_redirect(location)?;
        }

        Err(Error::InvalidPayload(
            "redirect loop terminated unexpectedly".to_string(),
        ))
    }
}

impl Default for StdHttpTransport {
    fn default() -> Self {
        Self::new(HttpClientConfig::default())
    }
}

impl DapTransport for StdHttpTransport {
    fn execute(&self, request: &DapRequest, limits: &DapLimits) -> Result<DapResponse> {
        execute_with_retry(&self.config.retry, || {
            self.execute_with_redirects(request, limits)
        })
    }
}

/// Wrapper adding auth/extra headers and bounded retry/backoff around any [`DapTransport`].
pub struct RetryingTransport<T> {
    inner: T,
    retry: RetryPolicy,
    auth: Option<AuthConfig>,
    extra_headers: Vec<(String, String)>,
}

impl<T: DapTransport> RetryingTransport<T> {
    pub fn new(
        inner: T,
        retry: RetryPolicy,
        auth: Option<AuthConfig>,
        extra_headers: Vec<(String, String)>,
    ) -> Self {
        Self {
            inner,
            retry,
            auth,
            extra_headers,
        }
    }
}

impl<T: DapTransport> DapTransport for RetryingTransport<T> {
    fn execute(&self, request: &DapRequest, limits: &DapLimits) -> Result<DapResponse> {
        let mut req = request.clone();
        if let Some(auth) = &self.auth {
            let (name, value) = auth.to_header()?;
            if !req
                .headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case(&name))
            {
                req.headers.push((name, value));
            }
        }
        for (name, value) in &self.extra_headers {
            validate_header_pair(name, value)?;
            req.headers.push((name.clone(), value.clone()));
        }
        execute_with_retry(&self.retry, || self.inner.execute(&req, limits))
    }
}

/// Shared retry loop honoring HTTP 429/502/503/504, `Retry-After`, and transient I/O errors.
pub fn execute_with_retry<F>(retry: &RetryPolicy, mut op: F) -> Result<DapResponse>
where
    F: FnMut() -> Result<DapResponse>,
{
    let mut attempt = 0usize;
    loop {
        match op() {
            Ok(resp) => {
                if RetryPolicy::is_retryable_status(resp.status) && attempt < retry.max_retries {
                    let retry_after = resp
                        .header("retry-after")
                        .and_then(|v| v.trim().parse::<u64>().ok());
                    let delay = retry.backoff_for_attempt(attempt, retry_after);
                    if !delay.is_zero() {
                        thread::sleep(delay);
                    }
                    attempt += 1;
                    continue;
                }
                return Ok(resp);
            }
            Err(Error::Io(err))
                if matches!(
                    err.kind(),
                    io::ErrorKind::TimedOut
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::Interrupted
                        | io::ErrorKind::WouldBlock
                ) && attempt < retry.max_retries =>
            {
                let delay = retry.backoff_for_attempt(attempt, None);
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                attempt += 1;
            }
            Err(err) => return Err(err),
        }
    }
}

fn upsert_header(headers: &mut Vec<(String, String)>, name: &str, value: &str) {
    if let Some((_, existing)) = headers
        .iter_mut()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
    {
        *existing = value.to_string();
    } else {
        headers.push((name.to_string(), value.to_string()));
    }
}

pub(crate) fn validate_header_pair(name: &str, value: &str) -> Result<()> {
    if name.is_empty()
        || name.contains('\r')
        || name.contains('\n')
        || name.contains(':')
        || value.contains('\r')
        || value.contains('\n')
    {
        return Err(Error::InvalidUrl(format!("invalid HTTP header '{name}'")));
    }
    Ok(())
}

/// Parse an HTTP `Content-Range` header such as `bytes 0-1023/4096`, `bytes 0-0/*`,
/// or `bytes */4096`.
///
/// Returns `Some((range_inclusive, total_len))` when syntactically valid in the
/// `bytes` unit, or `None` otherwise.
#[expect(
    clippy::type_complexity,
    reason = "preserves public (range_inclusive, total_len) return contract"
)]
pub fn parse_content_range_header(value: &str) -> Option<(Option<(u64, u64)>, Option<u64>)> {
    let trimmed = value.trim();
    let rest = trimmed.strip_prefix("bytes ")?;
    let (span_part, total_part) = rest.split_once('/')?;
    let total_str = total_part.trim();
    let total = if total_str == "*" {
        None
    } else if !total_str.is_empty() && total_str.bytes().all(|b| b.is_ascii_digit()) {
        Some(total_str.parse::<u64>().ok()?)
    } else {
        return None;
    };
    let span_str = span_part.trim();
    let span = if span_str == "*" {
        None
    } else {
        let (start_s, end_s) = span_str.split_once('-')?;
        if start_s.is_empty()
            || end_s.is_empty()
            || !start_s.bytes().all(|b| b.is_ascii_digit())
            || !end_s.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let start = start_s.parse::<u64>().ok()?;
        let end = end_s.parse::<u64>().ok()?;
        if end < start {
            return None;
        }
        Some((start, end))
    };
    Some((span, total))
}

/// Parse an HTTP `Content-Length` header value strictly as ASCII digits.
pub fn parse_content_length_value(value: &str) -> Option<u64> {
    let trimmed = value.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn is_stale_io_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::UnexpectedEof
    )
}

fn response_allows_keep_alive(version: &str, headers: &[(String, String)]) -> bool {
    let mut saw_keep_alive = false;
    for (k, v) in headers {
        if !k.eq_ignore_ascii_case("connection") {
            continue;
        }
        for tok in v.split(',') {
            let t = tok.trim();
            if t.eq_ignore_ascii_case("close") {
                return false;
            }
            if t.eq_ignore_ascii_case("keep-alive") {
                saw_keep_alive = true;
            }
        }
    }
    version == "HTTP/1.1" || saw_keep_alive
}

fn read_http_response_inner(
    stream: &mut impl Read,
    limits: &DapLimits,
    skip_body: bool,
) -> std::result::Result<(DapResponse, bool), (Error, bool)> {
    let mut buf = Vec::with_capacity(4096);
    let mut temp = [0u8; 4096];
    let mut scan_from = 0usize;
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf, scan_from) {
            break pos;
        }
        if buf.len() >= limits.max_header_bytes {
            return Err((
                Error::LimitExceeded {
                    label: "max_header_bytes",
                    actual: u64::try_from(buf.len()).unwrap_or(u64::MAX),
                    limit: u64::try_from(limits.max_header_bytes).unwrap_or(u64::MAX),
                },
                false,
            ));
        }
        let remain = limits.max_header_bytes.saturating_sub(buf.len());
        let to_read = temp.len().min(remain);
        let slice = temp.get_mut(..to_read).unwrap_or(&mut []);
        let n = stream.read(slice).map_err(|err| {
            let stale = buf.is_empty() && is_stale_io_error(&err);
            (Error::Io(err), stale)
        })?;
        if n == 0 {
            let stale = buf.is_empty();
            return Err((
                Error::InvalidPayload("HTTP connection closed before end of headers".to_string()),
                stale,
            ));
        }
        scan_from = buf.len().saturating_sub(3);
        let chunk = temp.get(..n).unwrap_or(&[]);
        buf.extend_from_slice(chunk);
    };

    let header_bytes = buf.get(..header_end).unwrap_or(&[]);
    let body_prefix = buf.get(header_end + 4..).unwrap_or(&[]);
    let header_text = std::str::from_utf8(header_bytes).map_err(|_| {
        (
            Error::InvalidPayload("HTTP headers are not valid UTF-8".to_string()),
            false,
        )
    })?;

    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().ok_or_else(|| {
        (
            Error::InvalidPayload("missing HTTP status line".to_string()),
            false,
        )
    })?;
    let mut status_parts = status_line.splitn(3, ' ');
    let version = status_parts.next().unwrap_or("");
    if !version.starts_with("HTTP/1.") {
        return Err((
            Error::InvalidPayload(format!("unsupported HTTP response version '{version}'")),
            false,
        ));
    }
    let status = status_parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            (
                Error::InvalidPayload(format!("invalid HTTP status line '{status_line}'")),
                false,
            )
        })?;
    let reason = status_parts.next().unwrap_or("").to_string();

    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if headers.len() >= limits.max_headers {
            return Err((
                Error::LimitExceeded {
                    label: "max_headers",
                    actual: u64::try_from(headers.len() + 1).unwrap_or(u64::MAX),
                    limit: u64::try_from(limits.max_headers).unwrap_or(u64::MAX),
                },
                false,
            ));
        }
        let (k, v) = line.split_once(':').ok_or_else(|| {
            (
                Error::InvalidPayload(format!("malformed HTTP header '{line}'")),
                false,
            )
        })?;
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }

    let is_chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    let content_length = parse_content_length(&headers).map_err(|e| (e, false))?;

    let mut reader = PrefixedReader {
        prefix: body_prefix,
        offset: 0,
        inner: stream,
    };

    let (body, framed_clean) = if skip_body || matches!(status, 204 | 304) {
        (Vec::new(), body_prefix.is_empty())
    } else if is_chunked {
        let data = read_chunked_body(&mut reader, limits, headers.len()).map_err(|e| (e, false))?;
        (data, !reader.has_unconsumed_prefix())
    } else if let Some(len) = content_length {
        limits.check_response_bytes(len).map_err(|e| (e, false))?;
        let data = read_exact_bounded(&mut reader, len).map_err(|e| (e, false))?;
        (data, !reader.has_unconsumed_prefix())
    } else {
        let data = read_to_end_bounded(&mut reader, limits).map_err(|e| (e, false))?;
        (data, false)
    };

    let has_dual_framing = is_chunked && content_length.is_some();
    let reusable =
        !has_dual_framing && framed_clean && response_allows_keep_alive(version, &headers);
    Ok((
        DapResponse {
            status,
            reason,
            headers,
            body,
        },
        reusable,
    ))
}

fn find_header_end(buf: &[u8], start: usize) -> Option<usize> {
    let slice = buf.get(start..)?;
    slice
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|rel| start + rel)
}

fn cookie_domain_matches(host: &str, domain: &str) -> bool {
    if host == domain {
        return true;
    }
    // IP addresses only match exactly.
    if host.parse::<std::net::IpAddr>().is_ok() || domain.parse::<std::net::IpAddr>().is_ok() {
        return false;
    }
    host.len() > domain.len()
        && host.ends_with(domain)
        && host.as_bytes().get(host.len() - domain.len() - 1) == Some(&b'.')
}

fn cookie_path_matches(req_path: &str, cookie_path: &str) -> bool {
    if req_path == cookie_path {
        return true;
    }
    if !req_path.starts_with(cookie_path) {
        return false;
    }
    cookie_path.ends_with('/') || req_path.as_bytes().get(cookie_path.len()) == Some(&b'/')
}

fn is_safe_cross_origin_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("accept")
        || name.eq_ignore_ascii_case("accept-encoding")
        || name.eq_ignore_ascii_case("accept-language")
        || name.eq_ignore_ascii_case("cache-control")
        || name.eq_ignore_ascii_case("pragma")
        || name.eq_ignore_ascii_case("range")
        || name.eq_ignore_ascii_case("if-range")
}

fn parse_content_length(headers: &[(String, String)]) -> Result<Option<u64>> {
    let mut parsed: Option<u64> = None;
    for (k, v) in headers {
        if !k.eq_ignore_ascii_case("content-length") {
            continue;
        }
        let val = parse_content_length_value(v)
            .ok_or_else(|| Error::InvalidPayload(format!("invalid Content-Length header '{v}'")))?;
        if let Some(prev) = parsed {
            if prev != val {
                return Err(Error::InvalidPayload(format!(
                    "conflicting Content-Length headers: {prev} vs {val}"
                )));
            }
        } else {
            parsed = Some(val);
        }
    }
    Ok(parsed)
}

struct PrefixedReader<'a, R> {
    prefix: &'a [u8],
    offset: usize,
    inner: &'a mut R,
}

impl<R> PrefixedReader<'_, R> {
    fn has_unconsumed_prefix(&self) -> bool {
        self.offset < self.prefix.len()
    }
}

impl<R: Read> Read for PrefixedReader<'_, R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.offset < self.prefix.len() {
            let avail = self.prefix.get(self.offset..).unwrap_or(&[]);
            let take = avail.len().min(out.len());
            if let (Some(dst), Some(src)) = (out.get_mut(..take), avail.get(..take)) {
                dst.copy_from_slice(src);
                self.offset += take;
                return Ok(take);
            }
        }
        self.inner.read(out)
    }
}

fn read_exact_bounded(reader: &mut impl Read, expected: u64) -> Result<Vec<u8>> {
    let cap = usize::try_from(expected)
        .map_err(|_| Error::InvalidPayload("Content-Length exceeds usize".to_string()))?;
    let mut out = vec![0u8; cap];
    reader.read_exact(&mut out).map_err(|err| {
        Error::InvalidPayload(format!(
            "truncated HTTP body (expected {expected} bytes): {err}"
        ))
    })?;
    Ok(out)
}

fn read_to_end_bounded(reader: &mut impl Read, limits: &DapLimits) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let next_len = u64::try_from(out.len().saturating_add(n)).unwrap_or(u64::MAX);
        limits.check_response_bytes(next_len)?;
        out.extend_from_slice(buf.get(..n).unwrap_or(&[]));
    }
    Ok(out)
}

fn read_line_crlf(reader: &mut impl Read, max_len: usize) -> Result<String> {
    let mut bytes = Vec::new();
    let mut ch = [0u8; 1];
    loop {
        let n = reader.read(&mut ch)?;
        if n == 0 {
            return Err(Error::InvalidPayload(
                "truncated chunked HTTP stream".to_string(),
            ));
        }
        let b = ch[0];
        if b == b'\n' {
            if bytes.last() == Some(&b'\r') {
                bytes.pop();
            }
            return String::from_utf8(bytes)
                .map_err(|_| Error::InvalidPayload("non-UTF-8 chunk header line".to_string()));
        }
        if bytes.len() >= max_len {
            return Err(Error::InvalidPayload(
                "HTTP chunk line exceeds limit".to_string(),
            ));
        }
        bytes.push(b);
    }
}

fn read_chunked_body(
    reader: &mut impl Read,
    limits: &DapLimits,
    existing_headers: usize,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let size_line = read_line_crlf(reader, 1024)?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| Error::InvalidPayload(format!("invalid HTTP chunk size '{hex_part}'")))?;
        if chunk_len == 0 {
            let mut trailer_count = 0usize;
            let mut trailer_bytes = 0usize;
            loop {
                let remain_bytes = limits.max_header_bytes.saturating_sub(trailer_bytes);
                if remain_bytes == 0 {
                    return Err(Error::LimitExceeded {
                        label: "max_header_bytes",
                        actual: u64::try_from(trailer_bytes.saturating_add(1)).unwrap_or(u64::MAX),
                        limit: u64::try_from(limits.max_header_bytes).unwrap_or(u64::MAX),
                    });
                }
                let trailer = read_line_crlf(reader, remain_bytes.min(4096))?;
                if trailer.is_empty() {
                    break;
                }
                trailer_count += 1;
                if existing_headers.saturating_add(trailer_count) > limits.max_headers {
                    return Err(Error::LimitExceeded {
                        label: "max_headers",
                        actual: u64::try_from(existing_headers.saturating_add(trailer_count))
                            .unwrap_or(u64::MAX),
                        limit: u64::try_from(limits.max_headers).unwrap_or(u64::MAX),
                    });
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer.len().saturating_add(2));
            }
            break;
        }
        let next_total = u64::try_from(out.len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(chunk_len).unwrap_or(u64::MAX));
        limits.check_response_bytes(next_total)?;
        let mut chunk = vec![0u8; chunk_len];
        reader
            .read_exact(&mut chunk)
            .map_err(|err| Error::InvalidPayload(format!("truncated HTTP chunk body: {err}")))?;
        out.extend_from_slice(&chunk);
        let term = read_line_crlf(reader, 4)?;
        if !term.is_empty() {
            return Err(Error::InvalidPayload(
                "missing CRLF after HTTP chunk body".to_string(),
            ));
        }
    }
    Ok(out)
}

pub(crate) fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk.first().copied().unwrap_or(0));
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        let idx = [
            ((triple >> 18) & 0x3f) as usize,
            ((triple >> 12) & 0x3f) as usize,
            ((triple >> 6) & 0x3f) as usize,
            (triple & 0x3f) as usize,
        ];
        out.push(TABLE.get(idx[0]).copied().unwrap_or(b'A') as char);
        out.push(TABLE.get(idx[1]).copied().unwrap_or(b'A') as char);
        if chunk.len() > 1 {
            out.push(TABLE.get(idx[2]).copied().unwrap_or(b'A') as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE.get(idx[3]).copied().unwrap_or(b'A') as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct PassThroughTls(TcpStream);

    impl Read for PassThroughTls {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.0.read(buf)
        }
    }

    impl Write for PassThroughTls {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.0.flush()
        }
    }

    impl TlsStream for PassThroughTls {
        fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
            self.0.set_read_timeout(timeout)
        }

        fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
            self.0.set_write_timeout(timeout)
        }
    }

    struct MockTlsConnector {
        calls: AtomicUsize,
    }

    impl TlsConnector for MockTlsConnector {
        fn connect(&self, _server_name: &str, stream: TcpStream) -> Result<Box<dyn TlsStream>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(PassThroughTls(stream)))
        }
    }

    #[test]
    fn keep_alive_pool_reuses_and_recovers_from_stale_eof() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            // Conn 1: serve two keep-alive requests, then close.
            let (mut s1, _) = listener.accept().unwrap();
            let _ = s1.set_read_timeout(Some(Duration::from_secs(2)));
            for body in [b"one", b"two"] {
                let mut buf = [0u8; 1024];
                let _ = s1.read(&mut buf).unwrap();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                    body.len(),
                    String::from_utf8_lossy(body)
                );
                s1.write_all(resp.as_bytes()).unwrap();
            }
            drop(s1);
            // Conn 2: client hits stale EOF on s1 and retries transparently.
            let (mut s2, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = s2.read(&mut buf).unwrap();
            s2.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nthree")
                .unwrap();
        });

        let connector = Arc::new(MockTlsConnector {
            calls: AtomicUsize::new(0),
        });
        let cfg = HttpClientConfig {
            tls_connector: Some(connector.clone()),
            retry: RetryPolicy {
                max_retries: 0,
                ..RetryPolicy::default()
            },
            ..HttpClientConfig::default()
        };
        let transport = StdHttpTransport::new(cfg);
        let url = format!("https://127.0.0.1:{port}/item");
        let limits = DapLimits::default();
        let r1 = transport
            .execute(&DapRequest::get(&url, Duration::from_secs(2)), &limits)
            .unwrap();
        let r2 = transport
            .execute(&DapRequest::get(&url, Duration::from_secs(2)), &limits)
            .unwrap();
        let r3 = transport
            .execute(&DapRequest::get(&url, Duration::from_secs(2)), &limits)
            .unwrap();
        assert_eq!(r1.body, b"one");
        assert_eq!(r2.body, b"two");
        assert_eq!(r3.body, b"three");
        assert_eq!(connector.calls.load(Ordering::SeqCst), 2);
        assert_eq!(transport.pool_opened_count(), 2);
        assert!(transport.pool_reused_count() >= 1);
        assert_eq!(transport.pool_idle_count(), 0);
        srv.join().unwrap();
    }

    #[test]
    fn cross_origin_redirect_strips_cookies_and_cloud_auth_headers() {
        let target = TcpListener::bind("127.0.0.1:0").unwrap();
        let target_port = target.local_addr().unwrap().port();
        let origin = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin_port = origin.local_addr().unwrap().port();

        let t1 = thread::spawn(move || {
            let (mut s, _) = origin.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = s.read(&mut buf).unwrap();
            let resp = format!(
                "HTTP/1.1 302 Found\r\nSet-Cookie: sid=secret; Path=/\r\nLocation: http://127.0.0.1:{target_port}/next\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            s.write_all(resp.as_bytes()).unwrap();
        });
        let t2 = thread::spawn(move || {
            let (mut s, _) = target.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
            for forbidden in [
                "authorization:",
                "cookie:",
                "x-amz-security-token:",
                "x-ms-date:",
            ] {
                assert!(
                    !req.contains(forbidden),
                    "leaked header {forbidden} across origins"
                );
            }
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .unwrap();
        });

        let transport = StdHttpTransport::new(HttpClientConfig {
            auth: Some(AuthConfig::Bearer("tok".into())),
            ..HttpClientConfig::default()
        });
        let req = DapRequest::get(
            format!("http://127.0.0.1:{origin_port}/start"),
            Duration::from_secs(2),
        )
        .with_header("x-amz-security-token", "sts-tok")
        .with_header("x-ms-date", "Fri, 24 May 2013 00:00:00 GMT")
        .with_header("Cookie", "pre=val");
        let resp = transport.execute(&req, &DapLimits::default()).unwrap();
        assert_eq!(resp.status, 200);
        t1.join().unwrap();
        t2.join().unwrap();
    }

    #[test]
    fn pool_handles_dual_framing_stale_set_timeout_and_header_dedup() {
        // 1) Dual Transfer-Encoding: chunked + Content-Length forces reusable=false.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
            assert_eq!(req.matches("\nhost:").count(), 1);
            assert_eq!(req.matches("\nconnection:").count(), 1);
            assert!(req.contains("\nconnection: close\r\n"));
            s.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n2\r\nok\r\n0\r\n\r\n",
            )
            .unwrap();
        });
        let transport = StdHttpTransport::default();
        let req = DapRequest::get(
            format!("http://127.0.0.1:{port}/df"),
            Duration::from_secs(2),
        )
        .with_header("Host", "spoof.invalid")
        .with_header("connection", "close");
        let resp = transport.execute(&req, &DapLimits::default()).unwrap();
        assert_eq!(resp.body, b"ok");
        assert_eq!(transport.pool_idle_count(), 0);
        srv.join().unwrap();

        // 2) Stale set_read_timeout failure on pooled TLS stream evicts and reconnects.
        struct FailSecondTimeoutTls {
            inner: TcpStream,
            set_calls: AtomicUsize,
        }
        impl Read for FailSecondTimeoutTls {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.inner.read(buf)
            }
        }
        impl Write for FailSecondTimeoutTls {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.inner.write(buf)
            }
            fn flush(&mut self) -> io::Result<()> {
                self.inner.flush()
            }
        }
        impl TlsStream for FailSecondTimeoutTls {
            fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
                if self.set_calls.fetch_add(1, Ordering::SeqCst) == 1 {
                    return Err(io::Error::new(io::ErrorKind::ConnectionReset, "stale"));
                }
                self.inner.set_read_timeout(timeout)
            }
            fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
                self.inner.set_write_timeout(timeout)
            }
        }
        struct FlakyTimeoutConnector(AtomicUsize);
        impl TlsConnector for FlakyTimeoutConnector {
            fn connect(&self, _server_name: &str, stream: TcpStream) -> Result<Box<dyn TlsStream>> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(FailSecondTimeoutTls {
                    inner: stream,
                    set_calls: AtomicUsize::new(0),
                }))
            }
        }

        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let port2 = listener2.local_addr().unwrap().port();
        let srv2 = thread::spawn(move || {
            for _ in 0..2 {
                let (mut s, _) = listener2.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf).unwrap();
                s.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok",
                )
                .unwrap();
            }
        });
        let conn = Arc::new(FlakyTimeoutConnector(AtomicUsize::new(0)));
        let t2 = StdHttpTransport::new(HttpClientConfig {
            tls_connector: Some(conn.clone()),
            retry: RetryPolicy {
                max_retries: 0,
                ..RetryPolicy::default()
            },
            ..HttpClientConfig::default()
        });
        let url2 = format!("https://127.0.0.1:{port2}/item");
        let limits = DapLimits::default();
        assert_eq!(
            t2.execute(&DapRequest::get(&url2, Duration::from_secs(2)), &limits)
                .unwrap()
                .body,
            b"ok"
        );
        assert_eq!(
            t2.execute(&DapRequest::get(&url2, Duration::from_secs(2)), &limits)
                .unwrap()
                .body,
            b"ok"
        );
        assert_eq!(conn.0.load(Ordering::SeqCst), 2);
        srv2.join().unwrap();
    }
}
