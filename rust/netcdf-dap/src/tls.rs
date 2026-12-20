//! Pluggable TLS stream and connector traits for direct `https://` transport.
//!
//! `netcdf-dap` keeps zero mandatory TLS dependencies in default builds so the
//! compiled Python wheel stays small and links only pure system libraries.
//! Callers needing native Rust TLS (such as zero-C-library `rustls`) implement
//! [`TlsStream`] and [`TlsConnector`] and install the connector on
//! [`crate::HttpClientConfig::tls_connector`].

use crate::error::Result;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

/// Bidirectional byte stream returned by a [`TlsConnector`] after handshake.
///
/// Implementations typically wrap `rustls::StreamOwned<rustls::ClientConnection, TcpStream>`
/// (forwarding timeout updates to `self.sock`) or a deterministic test double.
pub trait TlsStream: Read + Write + Send {
    /// Update the read timeout on the underlying socket, if supported.
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        let _ = timeout;
        Ok(())
    }

    /// Update the write timeout on the underlying socket, if supported.
    fn set_write_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        let _ = timeout;
        Ok(())
    }

    /// Attempt to send a graceful TLS close notification before dropping.
    fn close_notify(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Pluggable TLS handshake factory used by [`crate::StdHttpTransport`] for `https://`.
///
/// Callers inject a `rustls`-backed or custom TLS connector via
/// `Arc<dyn TlsConnector>` without pulling OpenSSL or TLS crates into default builds.
pub trait TlsConnector: Send + Sync {
    /// Upgrade an already-connected `TcpStream` to a TLS stream for `server_name`.
    fn connect(&self, server_name: &str, stream: TcpStream) -> Result<Box<dyn TlsStream>>;
}

impl<T: TlsConnector + ?Sized> TlsConnector for Arc<T> {
    fn connect(&self, server_name: &str, stream: TcpStream) -> Result<Box<dyn TlsStream>> {
        (**self).connect(server_name, stream)
    }
}

/// Convenience alias for a shared pluggable TLS connector handle.
pub type SharedTlsConnector = Arc<dyn TlsConnector>;
