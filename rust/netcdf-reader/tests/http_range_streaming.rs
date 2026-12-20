//! Loopback HTTP/1.1 range streaming, coalescing, single-flight async caching,
//! retry, short-read rejection, format parity, and simulated-RTT benchmarks.

#![cfg(feature = "remote")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use netcdf_reader::{
    block_on, AsyncBlockCacheStorage, BoundedJoin, BoxFuture, CoalescePolicy, DynAsyncStorage,
    Error, HttpRangeConfig, HttpRangeStorage, NcFile, NcOpenOptions, NcType, RangeRequestStorage,
    RetryPolicy, Storage, StorageBuffer,
};

#[derive(Default)]
struct ServerBehavior {
    reject_head_405: bool,
    ignore_range_return_200: bool,
    omit_content_range_on_206: bool,
    unsatisfied_content_range_on_206: bool,
    short_read_once: bool,
    fail_statuses: Vec<u16>,
    rtt_delay: Duration,
}

struct ServerStats {
    head_count: AtomicUsize,
    get_count: AtomicUsize,
    bytes_sent: AtomicUsize,
    ranges_seen: Mutex<Vec<(u64, u64)>>,
}

struct MockRangeServer {
    port: u16,
    stop: Arc<AtomicBool>,
    stats: Arc<ServerStats>,
    join: Option<thread::JoinHandle<()>>,
}

impl MockRangeServer {
    fn start(payload: Vec<u8>, behavior: ServerBehavior) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(ServerStats {
            head_count: AtomicUsize::new(0),
            get_count: AtomicUsize::new(0),
            bytes_sent: AtomicUsize::new(0),
            ranges_seen: Mutex::new(Vec::new()),
        });
        let payload = Arc::new(payload);
        let behavior = Arc::new(Mutex::new(behavior));

        let stop_bg = Arc::clone(&stop);
        let stats_bg = Arc::clone(&stats);
        let join = thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let payload = Arc::clone(&payload);
                        let stats = Arc::clone(&stats_bg);
                        let behavior = Arc::clone(&behavior);
                        workers.push(thread::spawn(move || {
                            handle_conn(stream, &payload, &stats, &behavior);
                        }));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        Self {
            port,
            stop,
            stats,
            join: Some(join),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }
}

impl Drop for MockRangeServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn handle_conn(
    mut stream: std::net::TcpStream,
    payload: &[u8],
    stats: &ServerStats,
    behavior: &Mutex<ServerBehavior>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0u8; 512];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            Err(_) => return,
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.split("\r\n");
    let first = lines.next().unwrap_or("");
    let method = first.split_whitespace().next().unwrap_or("");
    let mut range_hdr: Option<String> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("range") {
                range_hdr = Some(v.trim().to_string());
            }
        }
    }

    let (reject_head, ignore_range, omit_cr, unsatisfied_cr, short_once, inject_status, rtt_delay) = {
        let mut guard = behavior.lock().unwrap();
        let status = if method == "GET" && !guard.fail_statuses.is_empty() {
            Some(guard.fail_statuses.remove(0))
        } else {
            None
        };
        let short = if method == "GET" && guard.short_read_once {
            guard.short_read_once = false;
            true
        } else {
            false
        };
        (
            guard.reject_head_405,
            guard.ignore_range_return_200,
            guard.omit_content_range_on_206,
            guard.unsatisfied_content_range_on_206,
            short,
            status,
            guard.rtt_delay,
        )
    };

    if !rtt_delay.is_zero() {
        thread::sleep(rtt_delay);
    }

    if method == "HEAD" {
        stats.head_count.fetch_add(1, Ordering::SeqCst);
        if reject_head {
            let resp =
                "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(resp.as_bytes());
            return;
        }
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    stats.get_count.fetch_add(1, Ordering::SeqCst);
    if let Some(code) = inject_status {
        let reason = match code {
            429 => "Too Many Requests",
            503 => "Service Unavailable",
            _ => "Temporary Error",
        };
        let resp = format!(
            "HTTP/1.1 {code} {reason}\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    if let Some(rh) = range_hdr {
        if !ignore_range {
            if let Some(span) = rh.strip_prefix("bytes=") {
                if let Some((s, e)) = span.split_once('-') {
                    if let (Ok(start), Ok(end)) = (s.parse::<u64>(), e.parse::<u64>()) {
                        let start_usize = usize::try_from(start).unwrap_or(payload.len());
                        let end_usize = usize::try_from(end).unwrap_or(payload.len());
                        if start_usize < payload.len() && end_usize >= start_usize {
                            let clamped_end = end_usize.min(payload.len() - 1);
                            stats
                                .ranges_seen
                                .lock()
                                .unwrap()
                                .push((start, clamped_end as u64));
                            let slice = &payload[start_usize..=clamped_end];
                            let body = if short_once && slice.len() > 2 {
                                &slice[..slice.len() - 2]
                            } else {
                                slice
                            };
                            stats.bytes_sent.fetch_add(body.len(), Ordering::SeqCst);
                            let cr_line = if omit_cr {
                                String::new()
                            } else if unsatisfied_cr {
                                format!("Content-Range: bytes */{}\r\n", payload.len())
                            } else {
                                format!(
                                    "Content-Range: bytes {start}-{clamped_end}/{}\r\n",
                                    payload.len()
                                )
                            };
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\n{cr_line}Content-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(body);
                            return;
                        }
                    }
                }
            }
        }
    }

    stats.bytes_sent.fetch_add(payload.len(), Ordering::SeqCst);
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(payload);
}

fn fixture_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn assert_file_bit_exact(local: &NcFile, remote: &NcFile) {
    assert_eq!(local.format(), remote.format());
    let vars = local.variables().unwrap();
    for var in vars {
        let name = var.name();
        match var.dtype() {
            NcType::Float => {
                let a = local.read_variable::<f32>(name).unwrap();
                let b = remote.read_variable::<f32>(name).unwrap();
                assert_eq!(a.shape(), b.shape(), "shape mismatch for {name}");
                for (&x, &y) in a.iter().zip(b.iter()) {
                    assert_eq!(x.is_nan(), y.is_nan(), "NaN mask mismatch for {name}");
                    if !x.is_nan() {
                        assert_eq!(x.to_bits(), y.to_bits(), "bit mismatch for {name}");
                    }
                }
            }
            NcType::Double => {
                let a = local.read_variable::<f64>(name).unwrap();
                let b = remote.read_variable::<f64>(name).unwrap();
                assert_eq!(a.shape(), b.shape(), "shape mismatch for {name}");
                for (&x, &y) in a.iter().zip(b.iter()) {
                    assert_eq!(x.is_nan(), y.is_nan(), "NaN mask mismatch for {name}");
                    if !x.is_nan() {
                        assert_eq!(x.to_bits(), y.to_bits(), "bit mismatch for {name}");
                    }
                }
            }
            NcType::Int => {
                assert_eq!(
                    local.read_variable::<i32>(name).unwrap(),
                    remote.read_variable::<i32>(name).unwrap(),
                    "i32 mismatch for {name}"
                );
            }
            NcType::Short => {
                assert_eq!(
                    local.read_variable::<i16>(name).unwrap(),
                    remote.read_variable::<i16>(name).unwrap(),
                    "i16 mismatch for {name}"
                );
            }
            NcType::UInt64 => {
                assert_eq!(
                    local.read_variable::<u64>(name).unwrap(),
                    remote.read_variable::<u64>(name).unwrap(),
                    "u64 mismatch for {name}"
                );
            }
            _ => {}
        }
    }
}

#[test]
fn http_range_rejects_unsupported_scheme_and_validates_retries_and_short_reads() {
    let err =
        match HttpRangeStorage::open("https://example.invalid/a.nc", HttpRangeConfig::default()) {
            Ok(_) => panic!("https must require custom transport or Python bridge"),
            Err(e) => e,
        };
    assert!(matches!(err, Error::UnsupportedFeature(_)));

    let data: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
    let srv_retry = MockRangeServer::start(
        data.clone(),
        ServerBehavior {
            reject_head_405: true,
            fail_statuses: vec![429, 503],
            ..ServerBehavior::default()
        },
    );
    let mut cfg = HttpRangeConfig::default();
    cfg.http.retry = RetryPolicy {
        max_retries: 3,
        base_backoff: Duration::from_millis(1),
        max_backoff: Duration::from_millis(5),
    };
    let storage = HttpRangeStorage::open(&srv_retry.url("/file.nc"), cfg.clone()).unwrap();
    assert_eq!(Storage::len(&storage), data.len() as u64);
    let got = Storage::read_range(&storage, 100, 64).unwrap();
    assert_eq!(got.as_ref(), &data[100..164]);
    assert!(srv_retry.stats.get_count.load(Ordering::SeqCst) >= 3);

    let srv_short = MockRangeServer::start(
        data.clone(),
        ServerBehavior {
            short_read_once: true,
            ..ServerBehavior::default()
        },
    );
    let short_storage = HttpRangeStorage::open(&srv_short.url("/short.nc"), cfg.clone()).unwrap();
    assert!(Storage::read_range(&short_storage, 0, 32).is_err());

    let srv_200 = MockRangeServer::start(
        data.clone(),
        ServerBehavior {
            ignore_range_return_200: true,
            ..ServerBehavior::default()
        },
    );
    let ignored_storage = HttpRangeStorage::open(&srv_200.url("/full.nc"), cfg.clone()).unwrap();
    assert!(matches!(
        Storage::read_range(&ignored_storage, 16, 32),
        Err(netcdf_reader::hdf5_error::Error::InvalidData(_))
    ));

    let srv_missing_cr = MockRangeServer::start(
        data.clone(),
        ServerBehavior {
            omit_content_range_on_206: true,
            ..ServerBehavior::default()
        },
    );
    let missing_cr_storage =
        HttpRangeStorage::open(&srv_missing_cr.url("/missing_cr.nc"), cfg.clone()).unwrap();
    assert!(matches!(
        Storage::read_range(&missing_cr_storage, 16, 32),
        Err(netcdf_reader::hdf5_error::Error::InvalidData(_))
    ));

    let srv_unsat_cr = MockRangeServer::start(
        data,
        ServerBehavior {
            unsatisfied_content_range_on_206: true,
            ..ServerBehavior::default()
        },
    );
    let unsat_cr_storage = HttpRangeStorage::open(&srv_unsat_cr.url("/unsat_cr.nc"), cfg).unwrap();
    assert!(matches!(
        Storage::read_range(&unsat_cr_storage, 16, 32),
        Err(netcdf_reader::hdf5_error::Error::InvalidData(_))
    ));
}

#[test]
fn http_range_and_async_block_cache_coalesce_and_deduplicate() {
    let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
    let srv = MockRangeServer::start(data.clone(), ServerBehavior::default());
    let cfg = HttpRangeConfig {
        coalesce: CoalescePolicy {
            max_gap_bytes: 64,
            max_coalesced_bytes: 512,
            max_concurrency: 4,
        },
        ..HttpRangeConfig::default()
    };
    let http = Arc::new(HttpRangeStorage::open(&srv.url("/coalesce.nc"), cfg).unwrap());
    let bufs = http
        .read_ranges_concurrent(&[(100, 32), (160, 32), (110, 40), (1000, 64)])
        .unwrap();
    assert_eq!(bufs[0].as_ref(), &data[100..132]);
    assert_eq!(bufs[1].as_ref(), &data[160..192]);
    assert_eq!(bufs[2].as_ref(), &data[110..150]);
    assert_eq!(bufs[3].as_ref(), &data[1000..1064]);
    // First three ranges coalesce into one HTTP GET; fourth is separate => 2 GETs total.
    assert_eq!(srv.stats.get_count.load(Ordering::SeqCst), 2);

    // Concurrent single-flight deduplication on AsyncBlockCacheStorage => 1 remote GET for 8 readers.
    let srv_sf = MockRangeServer::start(
        data.clone(),
        ServerBehavior {
            rtt_delay: Duration::from_millis(20),
            ..ServerBehavior::default()
        },
    );
    let raw_sf: DynAsyncStorage = Arc::new(
        HttpRangeStorage::open(&srv_sf.url("/singleflight.nc"), HttpRangeConfig::default())
            .unwrap(),
    );
    let cache = Arc::new(AsyncBlockCacheStorage::new(raw_sf, 256, 8));
    let futs: Vec<BoxFuture<'_, netcdf_reader::hdf5_error::Result<StorageBuffer>>> = (0..8)
        .map(|_| netcdf_reader::AsyncStorage::read_range(&*cache, 512, 64))
        .collect();
    let results = block_on(BoundedJoin::new(futs, 8)).unwrap();
    for buf in results {
        assert_eq!(buf.as_ref(), &data[512..576]);
    }
    assert_eq!(srv_sf.stats.get_count.load(Ordering::SeqCst), 1);
}

#[test]
fn http_and_async_open_match_local_bit_exact_across_formats() {
    let fixtures = [
        "testdata/pnetcdf/pnetcdf_cdf1_fixed.nc",
        "testdata/pnetcdf/pnetcdf_cdf2_interleaved_records.nc",
        "testdata/pnetcdf/pnetcdf_cdf5_unsigned_int64.nc",
        "testdata/netcdf4/nc4_basic.nc",
        "testdata/netcdf4/nc4_compressed.nc",
    ];
    for rel in fixtures {
        let path = fixture_path(rel);
        if !path.exists() {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        let srv = MockRangeServer::start(bytes, ServerBehavior::default());
        let local = NcFile::open(&path).unwrap();
        let cfg = HttpRangeConfig {
            block_size: 512,
            max_blocks: 64,
            ..HttpRangeConfig::default()
        };
        let remote_sync = NcFile::open_http_with_config(
            &srv.url("/dataset.nc"),
            cfg.clone(),
            NcOpenOptions::default(),
        )
        .unwrap();
        assert_file_bit_exact(&local, &remote_sync);

        let remote_async = block_on(NcFile::open_http_async(
            srv.url("/dataset.nc"),
            cfg,
            NcOpenOptions::default(),
        ))
        .unwrap();
        assert_file_bit_exact(&local, &remote_async);
    }
}

#[test]
fn concurrent_range_fetch_beats_serial_under_simulated_50ms_rtt() {
    let data: Vec<u8> = (0..(16 * 1024)).map(|i| (i % 251) as u8).collect();
    let srv = MockRangeServer::start(
        data.clone(),
        ServerBehavior {
            rtt_delay: Duration::from_millis(50),
            ..ServerBehavior::default()
        },
    );
    let cfg = HttpRangeConfig {
        coalesce: CoalescePolicy {
            max_gap_bytes: 0,
            max_coalesced_bytes: 1024,
            max_concurrency: 8,
        },
        ..HttpRangeConfig::default()
    };
    let http = Arc::new(HttpRangeStorage::open(&srv.url("/rtt.nc"), cfg).unwrap());
    let spans: Vec<(u64, usize)> = (0..8).map(|i| (i * 2048, 64)).collect();

    let serial = RangeRequestStorage::new(data.len() as u64, {
        let http = Arc::clone(&http);
        move |off, ln| Storage::read_range(&*http, off, ln).map(|b| b.as_ref().to_vec())
    });
    let t_serial = Instant::now();
    for &(off, ln) in &spans {
        let b = serial.read_range(off, ln).unwrap();
        assert_eq!(b.len(), ln);
    }
    let serial_ms = t_serial.elapsed().as_secs_f64() * 1000.0;

    let t_conc = Instant::now();
    let conc_bufs = http.read_ranges_concurrent(&spans).unwrap();
    let conc_ms = t_conc.elapsed().as_secs_f64() * 1000.0;
    for (&(off, ln), buf) in spans.iter().zip(conc_bufs.iter()) {
        assert_eq!(buf.as_ref(), &data[off as usize..off as usize + ln]);
    }
    eprintln!(
        "RTT50_BENCH serial_ms={serial_ms:.1} concurrent_ms={conc_ms:.1} speedup={:.2}x",
        serial_ms / conc_ms.max(0.1)
    );
    assert!(
        conc_ms * 2.0 < serial_ms,
        "expected >=2x speedup under 50ms RTT: serial={serial_ms:.1}ms concurrent={conc_ms:.1}ms"
    );
}
