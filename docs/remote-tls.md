# Remote TLS, Keep-Alive Pooling, and Object-Store Signing

`netcdf-dap` and `netcdf-reader` support direct-only HTTP/1.1 keep-alive range
streaming, pluggable zero-OpenSSL TLS (`rustls`), and pure-Rust cloud
object-store signing without adding mandatory TLS dependencies to default
wheels.

## Zero-OpenSSL Design

Default builds of `netcdfrust` keep the compiled wheel compact (`<= 6.00 MiB`)
and link only pure system libraries (zero OpenSSL, zero libcurl, zero C TLS
libraries). `StdHttpTransport` supports:

- Plain `http://` natively over `std::net::TcpStream` with bounded per-origin
  keep-alive connection pooling (`ConnectionPoolConfig`), `TCP_NODELAY`, and
  transparent single retry on stale idle EOF.
- Direct `https://` whenever callers install an `Arc<dyn TlsConnector>` on
  `HttpClientConfig::tls_connector` (otherwise returning `Error::Unsupported`).
- Cloud URIs (`s3://`, `gs://`, `gcs://`, `az://`, `abfs://`, `abfss://`) via
  `netcdf_dap::signing` and `HttpRangeStorage::open_object_store`, using
  zero-`unsafe` pure-Rust SHA-256, HMAC-SHA256, AWS SigV4, GCS Bearer, and
  Azure SAS/SharedKey authentication.

## Integrating `rustls` (Rust Callers)

Add `rustls` (and `rustls-platform-verifier` or `webpki-roots`) to your
application crate, then implement `netcdf_dap::tls::{TlsStream, TlsConnector}`:

```rust
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use netcdf_dap::tls::{TlsConnector, TlsStream};
use netcdf_dap::{Error, HttpClientConfig, Result};
use netcdf_reader::{HttpRangeConfig, HttpRangeStorage, NcFile, NcOpenOptions};

struct RustlsStream(rustls::StreamOwned<rustls::ClientConnection, TcpStream>);

impl Read for RustlsStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

impl Write for RustlsStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl TlsStream for RustlsStream {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.0.sock.set_read_timeout(timeout)
    }

    fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.0.sock.set_write_timeout(timeout)
    }

    fn close_notify(&mut self) -> io::Result<()> {
        self.0.conn.send_close_notify();
        self.0.conn.complete_io(&mut self.0.sock).map(|_| ())
    }
}

struct RustlsConnector {
    config: Arc<rustls::ClientConfig>,
}

impl TlsConnector for RustlsConnector {
    fn connect(&self, server_name: &str, stream: TcpStream) -> Result<Box<dyn TlsStream>> {
        let name = rustls::pki_types::ServerName::try_from(server_name.to_owned())
            .map_err(|e| Error::InvalidUrl(format!("invalid TLS server name: {e}")))?;
        let conn = rustls::ClientConnection::new(Arc::clone(&self.config), name)
            .map_err(|e| Error::InvalidPayload(format!("TLS init failed: {e}")))?;
        let mut tls = rustls::StreamOwned::new(conn, stream);
        tls.conn.complete_io(&mut tls.sock).map_err(Error::Io)?;
        Ok(Box::new(RustlsStream(tls)))
    }
}

fn open_https(url: &str, tls_config: Arc<rustls::ClientConfig>) -> netcdf_reader::Result<NcFile> {
    let mut cfg = HttpRangeConfig::default();
    cfg.http.tls_connector = Some(Arc::new(RustlsConnector { config: tls_config }));
    let storage = HttpRangeStorage::open(url, cfg.clone())?;
    let cache = std::sync::Arc::new(netcdf_reader::BlockCacheStorage::new(
        std::sync::Arc::new(storage),
        cfg.block_size,
        cfg.max_blocks,
    ));
    NcFile::from_storage_with_options(cache, NcOpenOptions::default())
}
```

Set `alpn_protocols = vec![b"http/1.1".to_vec()]` on `rustls::ClientConfig`
when connecting to servers that default to HTTP/2 over ALPN.

## Object-Store Signing & Security Invariants

- **AWS S3 (`s3://bucket/key`)**: Supports virtual-host style, path style,
  custom endpoints (`http://` or `https://`), optional STS session token, and
  anonymous access. Pure-Rust SigV4 implementation verified against official
  AWS S3 GET Object and `get-vanilla` test vectors.
- **Google Cloud Storage (`gs://bucket/object`, `gcs://`)**: Supports Bearer
  token authentication and anonymous access with custom endpoints.
- **Azure Blob (`az://`, `abfs://`, `abfss://`)**: Supports anonymous access,
  SAS query tokens, and SharedKey HMAC-SHA256 authentication.
- **Strict transport safety**:
  - Cross-origin redirects strip `Authorization`, `Cookie`, `x-amz-*`,
    `x-ms-*`, and custom credential headers while preserving safe range
    headers (`Range`, `If-Range`, `Accept`, `Accept-Encoding`).
  - HTTP `206` responses require exact `Content-Range` start/end/total match,
    `identity` `Content-Encoding`, and exact body length on both `bytes=0-0`
    probes and data range fetches.
  - All `DapLimits` header, redirect, and response-body caps remain enforced.
  - No proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`)
    are read automatically.
  - Secret credentials are redacted in `Debug` implementations.

## Python Fallback (`netcdfrust.remote`)

In Python, `https://` URLs use a lazy, thread-safe, bounded per-origin
`http.client` keep-alive pool (`_UrllibRangeSource`) with separate connect/read
timeouts, stale-socket recovery, cross-origin redirect credential stripping,
strict HTTP `206` validation, and concurrent multi-thread range fetching
(`read_ranges` / `read_ranges_coalesced`). Importing `netcdfrust` never loads
`http.client`, `ssl`, `urllib.request`, `fsspec`, or `obstore`. When `obstore`
or `fsspec` is installed, cloud URIs continue to dispatch through them.
