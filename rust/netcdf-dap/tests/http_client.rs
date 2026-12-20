use netcdf_core::{NcSliceInfo, NcSliceInfoElem};
use netcdf_dap::{
    crc32_dap4, parse_content_length_value, parse_content_range_header, AuthConfig, ChecksumMode,
    DapClientOptions, DapData, DapDataset, DapLimits, DapRequest, DapResponse, DapTransport,
    DapVersion, Error, HttpClientConfig, ParsedUrl, RetryPolicy, RetryingTransport,
    StdHttpTransport, CHUNK_END, CHUNK_LITTLE_ENDIAN,
};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

fn build_dods_f32(var_name: &str, dims: &[(Option<&str>, u64)], vals: &[f32]) -> Vec<u8> {
    let dim_str: String = dims
        .iter()
        .map(|(n, s)| match n {
            Some(name) => format!("[{name} = {s}]"),
            None => format!("[{s}]"),
        })
        .collect();
    let dds = format!("Dataset {{\n  Float32 {var_name}{dim_str};\n}} test.nc;\n");
    let mut out = dds.into_bytes();
    out.extend_from_slice(b"\nData:\n");
    out.extend_from_slice(&(vals.len() as u32).to_be_bytes());
    out.extend_from_slice(&(vals.len() as u32).to_be_bytes());
    for v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}

fn build_dap4_f32_le(path_var: &str, shape: &[u64], vals: &[f32]) -> Vec<u8> {
    let (group_name, var_name) = path_var.rsplit_once('/').unwrap_or(("", path_var));
    let dims_xml: String = shape
        .iter()
        .map(|s| format!(r#"<Dim size="{s}"/>"#))
        .collect::<Vec<_>>()
        .join("");
    let var_xml = format!(r#"<Float32 name="{var_name}">{dims_xml}</Float32>"#);
    let body = if group_name.is_empty() {
        var_xml
    } else {
        format!(r#"<Group name="{group_name}">{var_xml}</Group>"#)
    };
    let mut dmr_bytes =
        format!(r#"<Dataset name="sub" dapVersion="4.0" dmrVersion="1.0">{body}</Dataset>"#)
            .into_bytes();
    dmr_bytes.extend_from_slice(b"\r\n\r\n");
    let mut data = Vec::with_capacity(vals.len() * 4 + 4);
    for v in vals {
        data.extend_from_slice(&v.to_le_bytes());
    }
    let crc = crc32_dap4(&data);
    data.extend_from_slice(&crc.to_le_bytes());

    let mut wire = vec![
        CHUNK_LITTLE_ENDIAN,
        ((dmr_bytes.len() >> 16) & 0xff) as u8,
        ((dmr_bytes.len() >> 8) & 0xff) as u8,
        (dmr_bytes.len() & 0xff) as u8,
    ];
    wire.extend_from_slice(&dmr_bytes);
    wire.push(CHUNK_END);
    wire.push(((data.len() >> 16) & 0xff) as u8);
    wire.push(((data.len() >> 8) & 0xff) as u8);
    wire.push((data.len() & 0xff) as u8);
    wire.extend_from_slice(&data);
    wire
}

struct SpyTransport {
    requests: Mutex<Vec<String>>,
    bytes_downloaded: Mutex<usize>,
    handler: Box<dyn Fn(&str) -> DapResponse + Send + Sync>,
}

impl SpyTransport {
    fn new(handler: impl Fn(&str) -> DapResponse + Send + Sync + 'static) -> Arc<Self> {
        Arc::new(Self {
            requests: Mutex::new(Vec::new()),
            bytes_downloaded: Mutex::new(0),
            handler: Box::new(handler),
        })
    }
}

impl DapTransport for SpyTransport {
    fn execute(
        &self,
        request: &DapRequest,
        _limits: &DapLimits,
    ) -> netcdf_dap::Result<DapResponse> {
        self.requests.lock().unwrap().push(request.url.clone());
        let resp = (self.handler)(&request.url);
        *self.bytes_downloaded.lock().unwrap() += resp.body.len();
        Ok(resp)
    }
}

fn ok_resp(body: Vec<u8>) -> DapResponse {
    DapResponse {
        status: 200,
        reason: "OK".to_string(),
        headers: vec![],
        body,
    }
}

#[test]
fn dap2_subset_sends_server_constraint_and_downloads_strictly_subset() {
    let full_rows = 10usize;
    let full_cols = 10usize;
    let full_grid: Vec<f32> = (0..(full_rows * full_cols)).map(|i| i as f32).collect();
    let full_dods_len = build_dods_f32(
        "temp",
        &[(Some("y"), full_rows as u64), (Some("x"), full_cols as u64)],
        &full_grid,
    )
    .len();

    let subset_vals = vec![20.0f32, 21.0, 22.0, 23.0, 40.0, 41.0, 42.0, 43.0];
    let subset_dods = build_dods_f32("temp", &[(Some("y"), 2), (Some("x"), 4)], &subset_vals);
    let subset_dods_len = subset_dods.len();
    assert!(subset_dods_len < full_dods_len);

    let spy = SpyTransport::new(move |url| {
        if url.ends_with(".dds") {
            ok_resp(b"Dataset { Float32 temp[y = 10][x = 10]; } grid.nc;".to_vec())
        } else if url.ends_with(".das") {
            ok_resp(b"Attributes { temp { String units \"C\"; } }".to_vec())
        } else if url.contains(".dods?temp[2:2:4][0:1:3]") {
            ok_resp(subset_dods.clone())
        } else {
            panic!("unexpected DAP2 request URL: {url}");
        }
    });

    let ds = DapDataset::open(
        "dap2://mock.local/grid.nc",
        spy.clone(),
        DapClientOptions::default(),
    )
    .unwrap();
    assert_eq!(ds.protocol(), DapVersion::Dap2);
    *spy.bytes_downloaded.lock().unwrap() = 0;

    let slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 2,
                end: 6,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
        ],
    };
    let arr = ds.read_variable_slice("temp", &slice).unwrap();
    assert_eq!(arr.shape, vec![2, 4]);
    assert_eq!(arr.data, DapData::Float32(subset_vals));
    assert_eq!(*spy.bytes_downloaded.lock().unwrap(), subset_dods_len);
    assert!(spy
        .requests
        .lock()
        .unwrap()
        .iter()
        .any(|u| u == "http://mock.local/grid.nc.dods?temp[2:2:4][0:1:3]"));
}

#[test]
fn dap4_subset_negotiates_from_http_url_and_pushes_down_ce() {
    let subset_vals = vec![20.0f32, 21.0, 22.0, 23.0, 40.0, 41.0, 42.0, 43.0];
    let subset_wire = build_dap4_f32_le("g/temp", &[2, 4], &subset_vals);

    let spy = SpyTransport::new(move |url| {
        if url.ends_with(".dmr") {
            ok_resp(
                br#"<Dataset name="gds" dapVersion="4.0" dmrVersion="1.0">
                  <Dimension name="y" size="10"/>
                  <Dimension name="x" size="10"/>
                  <Group name="g">
                    <Float32 name="temp"><Dim name="/y"/><Dim name="/x"/></Float32>
                  </Group>
                </Dataset>"#
                    .to_vec(),
            )
        } else if url.contains(".dap?dap4.ce=/g/temp[2:2:4][0:1:3]") {
            ok_resp(subset_wire.clone())
        } else {
            panic!("unexpected DAP4 request URL: {url}");
        }
    });

    let opts = DapClientOptions {
        dap4_checksum: ChecksumMode::Verify,
        ..DapClientOptions::default()
    };
    let ds = DapDataset::open("http://mock.local/gds", spy.clone(), opts).unwrap();
    assert_eq!(ds.protocol(), DapVersion::Dap4);

    let slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 2,
                end: 6,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
        ],
    };
    let arr = ds.read_variable_slice("/g/temp", &slice).unwrap();
    assert_eq!(arr.shape, vec![2, 4]);
    assert_eq!(arr.data, DapData::Float32(subset_vals));
}

#[test]
fn auto_negotiation_falls_back_to_dap2_on_404_dmr() {
    let spy = SpyTransport::new(|url| {
        if url.ends_with(".dmr") {
            DapResponse {
                status: 404,
                reason: "Not Found".to_string(),
                headers: vec![],
                body: b"no dap4".to_vec(),
            }
        } else if url.ends_with(".dds") {
            ok_resp(b"Dataset { Int32 x[2]; } fallback.nc;".to_vec())
        } else {
            DapResponse {
                status: 404,
                reason: "Not Found".to_string(),
                headers: vec![],
                body: vec![],
            }
        }
    });

    let ds = DapDataset::open(
        "http://mock.local/fallback.nc",
        spy,
        DapClientOptions::default(),
    )
    .unwrap();
    assert_eq!(ds.protocol(), DapVersion::Dap2);
    assert!(ds.variable("x").is_some());
}

#[test]
fn std_http_transport_handles_chunked_redirect_cookies_auth_and_retries() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_srv = attempts.clone();

    let server = thread::spawn(move || {
        // 1) .dmr -> 429 retry
        // 2) .dmr -> 302 redirect setting cookie
        // 3) /auth/ds.dmr -> 200 chunked (checking cookie & auth header)
        for _ in 0..3 {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            let count = attempts_srv.fetch_add(1, Ordering::SeqCst);
            let resp = match count {
                0 => {
                    assert!(req.contains("Authorization: Bearer tok123"));
                    b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 4\r\n\r\nwait"
                        .to_vec()
                }
                1 => b"HTTP/1.1 302 Found\r\nLocation: /auth/ds.dmr\r\nSet-Cookie: sid=abc; Path=/\r\nContent-Length: 0\r\n\r\n".to_vec(),
                _ => {
                    assert!(req.contains("Cookie: sid=abc"));
                    assert!(req.contains("Authorization: Bearer tok123"));
                    let body = br#"<Dataset name="loop" dapVersion="4.0" dmrVersion="1.0"><Int32 name="v"/></Dataset>"#;
                    let mut out = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
                    out.extend_from_slice(format!("{:x}\r\n", body.len()).as_bytes());
                    out.extend_from_slice(body);
                    out.extend_from_slice(b"\r\n0\r\nX-Trailer: done\r\n\r\n");
                    out
                }
            };
            sock.write_all(&resp).unwrap();
        }
    });

    let cfg = HttpClientConfig {
        auth: Some(AuthConfig::Bearer("tok123".to_string())),
        retry: RetryPolicy {
            max_retries: 2,
            base_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(10),
        },
        ..HttpClientConfig::default()
    };
    let transport = StdHttpTransport::new(cfg);
    let url = format!("dap4://127.0.0.1:{}/ds", addr.port());
    let ds = DapDataset::open(&url, transport, DapClientOptions::default()).unwrap();
    assert_eq!(ds.metadata().name, "loop");
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    server.join().unwrap();

    // https:// cleanly reports Unsupported without external TLS crate.
    let https_transport = StdHttpTransport::default();
    let err = https_transport.execute(
        &DapRequest::get("https://example.invalid/ds.dmr", Duration::from_secs(1)),
        &DapLimits::default(),
    );
    assert!(matches!(err, Err(Error::Unsupported(_))));

    // netrc parsing helper.
    let netrc = "machine data.example.org login alice password secret";
    assert_eq!(
        AuthConfig::from_netrc_str(netrc, "data.example.org"),
        Some(AuthConfig::Basic {
            username: "alice".into(),
            password: "secret".into()
        })
    );
    let netrc_precedence = "default login fallback password fbpass machine data.example.org login exact password expass";
    assert_eq!(
        AuthConfig::from_netrc_str(netrc_precedence, "data.example.org"),
        Some(AuthConfig::Basic {
            username: "exact".into(),
            password: "expass".into()
        })
    );
    assert_eq!(
        AuthConfig::from_netrc_str(netrc_precedence, "other.example.org"),
        Some(AuthConfig::Basic {
            username: "fallback".into(),
            password: "fbpass".into()
        })
    );

    // URL parser checks (IPv6, suffix stripping, CRLF rejection).
    let ipv6 = ParsedUrl::parse("dap4://[::1]:8080/thredds/dodsC/a.nc.dmr?foo=1").unwrap();
    assert_eq!(ipv6.host, "::1");
    assert_eq!(ipv6.port, 8080);
    assert_eq!(ipv6.version_hint, Some(DapVersion::Dap4));
    assert_eq!(
        ipv6.endpoint_url(".dap", Some("dap4.ce=/t")),
        "http://[::1]:8080/thredds/dodsC/a.nc.dap?foo=1&dap4.ce=/t"
    );
    assert!(matches!(
        ParsedUrl::parse("http://bad.local/a\r\nb"),
        Err(Error::InvalidUrl(_))
    ));
    assert!(matches!(
        ParsedUrl::parse("http://bad.local/a?x=1\r\n2"),
        Err(Error::InvalidUrl(_))
    ));
}

#[test]
fn retrying_transport_retries_transient_503_and_injects_auth() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_inner = calls.clone();
    let inner = SpyTransport::new(move |_| {
        let idx = calls_inner.fetch_add(1, Ordering::SeqCst);
        if idx == 0 {
            DapResponse {
                status: 503,
                reason: "Unavailable".into(),
                headers: vec![("Retry-After".into(), "0".into())],
                body: vec![],
            }
        } else {
            ok_resp(b"ok".to_vec())
        }
    });
    let wrapped = RetryingTransport::new(
        inner,
        RetryPolicy {
            max_retries: 2,
            base_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(5),
        },
        Some(AuthConfig::Basic {
            username: "u".into(),
            password: "p".into(),
        }),
        vec![("X-Custom".into(), "1".into())],
    );
    let resp = wrapped
        .execute(
            &DapRequest::get("http://mock.local/x", Duration::from_secs(1)),
            &DapLimits::default(),
        )
        .unwrap();
    assert_eq!(resp.status, 200);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn cross_origin_redirect_strips_authorization_header() {
    let target = TcpListener::bind("127.0.0.1:0").unwrap();
    let target_port = target.local_addr().unwrap().port();
    let origin = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin_port = origin.local_addr().unwrap().port();

    let t1 = thread::spawn(move || {
        let (mut sock, _) = origin.accept().unwrap();
        let mut buf = [0u8; 2048];
        let n = sock.read(&mut buf).unwrap();
        let req = String::from_utf8_lossy(&buf[..n]);
        assert!(req.contains("Authorization: Bearer secret-tok"));
        let resp = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{target_port}/final.dmr\r\nContent-Length: 0\r\n\r\n"
        );
        sock.write_all(resp.as_bytes()).unwrap();
    });

    let t2 = thread::spawn(move || {
        let (mut sock, _) = target.accept().unwrap();
        let mut buf = [0u8; 2048];
        let n = sock.read(&mut buf).unwrap();
        let req = String::from_utf8_lossy(&buf[..n]);
        let req_lower = req.to_ascii_lowercase();
        for forbidden in [
            "authorization:",
            "proxy-authorization:",
            "x-api-key:",
            "x-custom-auth:",
        ] {
            assert!(
                !req_lower.contains(forbidden),
                "unexpected leaked header '{forbidden}' on cross-origin redirect"
            );
        }
        let body = br#"<Dataset name="redir" dapVersion="4.0" dmrVersion="1.0"><Int32 name="v"/></Dataset>"#;
        let header = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
        sock.write_all(header.as_bytes()).unwrap();
        sock.write_all(body).unwrap();
    });

    let cfg = HttpClientConfig {
        auth: Some(AuthConfig::Bearer("secret-tok".to_string())),
        extra_headers: vec![("X-API-Key".to_string(), "top-secret".to_string())],
        ..HttpClientConfig::default()
    };
    let transport = RetryingTransport::new(
        StdHttpTransport::new(cfg),
        RetryPolicy {
            max_retries: 0,
            ..RetryPolicy::default()
        },
        Some(AuthConfig::Header {
            name: "X-Custom-Auth".to_string(),
            value: "secret-hdr".to_string(),
        }),
        vec![(
            "Proxy-Authorization".to_string(),
            "Basic secret".to_string(),
        )],
    );
    let url = format!("dap4://127.0.0.1:{origin_port}/start");
    let ds = DapDataset::open(&url, transport, DapClientOptions::default()).unwrap();
    assert_eq!(ds.metadata().name, "redir");
    t1.join().unwrap();
    t2.join().unwrap();
}

#[test]
fn http_hardening_rejects_spoofed_cookies_bad_content_length_and_trailer_flood() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        // 1) Set spoofed domain cookie + /admin cookie.
        {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).unwrap();
            let resp = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Set-Cookie: evil=1; Domain=other.invalid; Path=/\r\n",
                "Set-Cookie: ok=1; Path=/admin\r\n",
                "Content-Length: 2\r\n\r\nok"
            );
            sock.write_all(resp.as_bytes()).unwrap();
        }
        // 2) Request to /admin2 must NOT receive ok=1 or evil=1.
        {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = sock.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
            assert!(!req.contains("cookie:"));
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .unwrap();
        }
        // 3) Conflicting duplicate Content-Length headers.
        {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).unwrap();
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\nok")
                .unwrap();
        }
        // 4) Leading '+' in Content-Length.
        {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).unwrap();
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: +2\r\n\r\nok")
                .unwrap();
        }
        // 5) Chunked trailer flood exceeding max_headers.
        {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).unwrap();
            let mut resp = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
            for i in 0..20 {
                resp.extend_from_slice(format!("X-T{i}: val\r\n").as_bytes());
            }
            resp.extend_from_slice(b"\r\n");
            let _ = sock.write_all(&resp);
        }
    });

    let transport = StdHttpTransport::default();
    let limits = DapLimits {
        max_headers: 8,
        ..DapLimits::default()
    };
    let req = |p: &str| {
        DapRequest::get(
            format!("http://127.0.0.1:{port}{p}"),
            Duration::from_secs(2),
        )
    };
    assert_eq!(
        transport.execute(&req("/admin/a"), &limits).unwrap().status,
        200
    );
    assert_eq!(
        transport
            .execute(&req("/admin2/a"), &limits)
            .unwrap()
            .status,
        200
    );
    assert!(matches!(
        transport.execute(&req("/dup"), &limits),
        Err(Error::InvalidPayload(_))
    ));
    assert!(matches!(
        transport.execute(&req("/plus"), &limits),
        Err(Error::InvalidPayload(_))
    ));
    assert!(matches!(
        transport.execute(&req("/flood"), &limits),
        Err(Error::LimitExceeded { .. })
    ));
    server.join().unwrap();

    // Oversized optional .das response is bounded by max_response_bytes.
    let big_das = vec![b' '; 256];
    let spy = SpyTransport::new(move |url| {
        if url.ends_with(".dds") {
            ok_resp(b"Dataset { Int32 x; } d;".to_vec())
        } else {
            ok_resp(big_das.clone())
        }
    });
    let opts = DapClientOptions {
        limits: DapLimits {
            max_response_bytes: 64,
            ..DapLimits::default()
        },
        ..DapClientOptions::default()
    };
    assert!(matches!(
        DapDataset::open("dap2://mock.local/d", spy, opts),
        Err(Error::LimitExceeded { .. })
    ));
}

#[test]
fn head_request_skips_body_and_parses_content_range() {
    assert_eq!(
        parse_content_range_header("bytes 0-15/128"),
        Some((Some((0, 15)), Some(128)))
    );
    assert_eq!(
        parse_content_range_header("bytes 0-0/*"),
        Some((Some((0, 0)), None))
    );
    assert_eq!(
        parse_content_range_header("bytes */0"),
        Some((None, Some(0)))
    );
    assert_eq!(parse_content_range_header("bytes 10-5/100"), None);
    assert_eq!(parse_content_range_header("items 0-1/2"), None);
    assert_eq!(parse_content_length_value(" 4096 "), Some(4096));
    assert_eq!(parse_content_length_value("+4096"), None);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 1024];
        let n = stream.read(&mut buf).unwrap();
        let req = String::from_utf8_lossy(&buf[..n]);
        assert!(req.starts_with("HEAD /probe.nc HTTP/1.1\r\n"));
        let resp = "HTTP/1.1 200 OK\r\nContent-Length: 4096\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n";
        stream.write_all(resp.as_bytes()).unwrap();
    });

    let transport = StdHttpTransport::default();
    let resp = transport
        .execute(
            &DapRequest::head(
                format!("http://127.0.0.1:{port}/probe.nc"),
                Duration::from_secs(2),
            ),
            &DapLimits::default(),
        )
        .unwrap();
    assert_eq!(resp.status, 200);
    assert!(resp.body.is_empty());
    assert_eq!(resp.header("content-length"), Some("4096"));
    server.join().unwrap();
}

#[test]
fn ipv6_loopback_and_cross_origin_range_redirect() {
    // 1) IPv6 literal host connect via StdHttpTransport.
    if let Ok(v6_listener) = TcpListener::bind("[::1]:0") {
        let port = v6_listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            let (mut sock, _) = v6_listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let n = sock.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains(&format!("Host: [::1]:{port}")));
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .unwrap();
        });
        let transport = StdHttpTransport::default();
        let resp = transport
            .execute(
                &DapRequest::get(format!("http://[::1]:{port}/test"), Duration::from_secs(2)),
                &DapLimits::default(),
            )
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, b"ok");
        srv.join().unwrap();
    }

    // 2) Cross-origin 301/302/307/308 redirects preserve Range and If-Range while stripping auth.
    for status in [301u16, 302, 307, 308] {
        let target = TcpListener::bind("127.0.0.1:0").unwrap();
        let target_port = target.local_addr().unwrap().port();
        let origin = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin_port = origin.local_addr().unwrap().port();

        let t1 = thread::spawn(move || {
            let (mut sock, _) = origin.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = sock.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
            assert!(req.contains("range: bytes=0-0"));
            assert!(req.contains("if-range: \"etag-1\""));
            assert!(req.contains("authorization: bearer secret"));
            let resp = format!(
                "HTTP/1.1 {status} Redirect\r\nLocation: http://127.0.0.1:{target_port}/obj\r\nContent-Length: 0\r\n\r\n"
            );
            sock.write_all(resp.as_bytes()).unwrap();
        });

        let t2 = thread::spawn(move || {
            let (mut sock, _) = target.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = sock.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
            assert!(
                !req.contains("authorization:") && !req.contains("x-api-key:"),
                "leaked credentials on HTTP {status} cross-origin redirect"
            );
            let resp = if req.contains("range: bytes=0-0") && req.contains("if-range: \"etag-1\"") {
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-0/4\r\nContent-Length: 1\r\n\r\nA"
            } else {
                "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nABCD"
            };
            sock.write_all(resp.as_bytes()).unwrap();
        });

        let transport = StdHttpTransport::new(HttpClientConfig {
            auth: Some(AuthConfig::Bearer("secret".into())),
            extra_headers: vec![("X-API-Key".into(), "top-secret".into())],
            ..HttpClientConfig::default()
        });
        let mut req = DapRequest::get(
            format!("http://127.0.0.1:{origin_port}/obj"),
            Duration::from_secs(2),
        );
        req.headers.push(("Range".into(), "bytes=0-0".into()));
        req.headers.push(("If-Range".into(), "\"etag-1\"".into()));
        let resp = transport.execute(&req, &DapLimits::default()).unwrap();
        assert_eq!(resp.status, 206, "expected 206 on HTTP {status} redirect");
        assert_eq!(resp.body, b"A");
        t1.join().unwrap();
        t2.join().unwrap();
    }
}

#[test]
fn dap_single_index_slice_validates_wire_shape_and_squeezes() {
    let idx_row = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Index(0),
            NcSliceInfoElem::Slice {
                start: 0,
                end: 3,
                step: 1,
            },
        ],
    };
    let idx_scalar = NcSliceInfo {
        selections: vec![NcSliceInfoElem::Index(0), NcSliceInfoElem::Index(2)],
    };
    let len1_slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 1,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 3,
                step: 1,
            },
        ],
    };

    // DAP2 spec-compliant responses preserve length-1 axis for [idx].
    let row_dods = build_dods_f32("temp", &[(Some("y"), 1), (Some("x"), 3)], &[1.0, 2.0, 3.0]);
    let scalar_dods = build_dods_f32("temp", &[(Some("y"), 1), (Some("x"), 1)], &[3.0]);
    let bad_squeezed_dods = build_dods_f32("temp", &[(Some("x"), 3)], &[1.0, 2.0, 3.0]);
    let spy2 = SpyTransport::new(move |url| {
        if url.ends_with(".dds") {
            ok_resp(b"Dataset { Float32 temp[y = 4][x = 3]; } t.nc;".to_vec())
        } else if url.ends_with(".das") {
            ok_resp(b"Attributes {}".to_vec())
        } else if url.contains("temp[0][0:1:2]") && url.contains("bad") {
            ok_resp(bad_squeezed_dods.clone())
        } else if url.contains("temp[0][0:1:2]") {
            ok_resp(row_dods.clone())
        } else if url.contains("temp[0][2]") {
            ok_resp(scalar_dods.clone())
        } else if url.contains("temp[0:1:0][0:1:2]") {
            ok_resp(row_dods.clone())
        } else {
            panic!("unexpected DAP2 URL: {url}");
        }
    });
    let ds2 = DapDataset::open(
        "dap2://mock.local/ok",
        spy2.clone(),
        DapClientOptions::default(),
    )
    .unwrap();
    let arr_row = ds2.read_variable_slice("temp", &idx_row).unwrap();
    assert_eq!(arr_row.shape, vec![3]);
    assert_eq!(arr_row.data, DapData::Float32(vec![1.0, 2.0, 3.0]));
    let arr_scalar = ds2.read_variable_slice("temp", &idx_scalar).unwrap();
    assert_eq!(arr_scalar.shape, Vec::<u64>::new());
    assert_eq!(arr_scalar.data, DapData::Float32(vec![3.0]));
    let arr_len1 = ds2.read_variable_slice("temp", &len1_slice).unwrap();
    assert_eq!(arr_len1.shape, vec![1, 3]);

    let ds2_bad =
        DapDataset::open("dap2://mock.local/bad", spy2, DapClientOptions::default()).unwrap();
    assert!(matches!(
        ds2_bad.read_variable_slice("temp", &idx_row),
        Err(Error::InvalidPayload(_))
    ));

    // DAP4 spec-compliant response preserves length-1 axis for [idx].
    let row_dap4 = build_dap4_f32_le("g/temp", &[1, 3], &[4.0, 5.0, 6.0]);
    let scalar_dap4 = build_dap4_f32_le("g/temp", &[1, 1], &[6.0]);
    let spy4 = SpyTransport::new(move |url| {
        if url.ends_with(".dmr") {
            ok_resp(
                br#"<Dataset name="gds" dapVersion="4.0" dmrVersion="1.0">
                  <Dimension name="y" size="4"/>
                  <Dimension name="x" size="3"/>
                  <Group name="g">
                    <Float32 name="temp"><Dim name="/y"/><Dim name="/x"/></Float32>
                  </Group>
                </Dataset>"#
                    .to_vec(),
            )
        } else if url.contains("/g/temp[0][0:1:2]") {
            ok_resp(row_dap4.clone())
        } else if url.contains("/g/temp[0][2]") {
            ok_resp(scalar_dap4.clone())
        } else {
            panic!("unexpected DAP4 URL: {url}");
        }
    });
    let ds4 = DapDataset::open("dap4://mock.local/gds", spy4, DapClientOptions::default()).unwrap();
    let arr4 = ds4.read_variable_slice("/g/temp", &idx_row).unwrap();
    assert_eq!(arr4.shape, vec![3]);
    assert_eq!(arr4.data, DapData::Float32(vec![4.0, 5.0, 6.0]));
    let s4 = ds4.read_variable_slice("/g/temp", &idx_scalar).unwrap();
    assert_eq!(s4.shape, Vec::<u64>::new());
    assert_eq!(s4.data, DapData::Float32(vec![6.0]));
}
