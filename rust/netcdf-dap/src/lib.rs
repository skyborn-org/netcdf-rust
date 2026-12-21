//! Pure-Rust DAP2 and DAP4 (OPeNDAP, THREDDS, ERDDAP) remote dataset reader
//! with server-side constraint expression subsetting.
//!
//! Features:
//! - **DAP2**: `.dds` parser, `.das` parser (with `Alias` resolution and attribute
//!   attachment), big-endian XDR `.dods` decoder (`Byte`, `Int16`, `UInt16`, `Int32`,
//!   `UInt32`, `Float32`, `Float64`, `String`, `Url`, arrays, `Grid`, `Structure`,
//!   `Sequence`), and server-side constraint expression builder (`var[start:stride:stop]`).
//! - **DAP4**: safe zero-dependency `.dmr` XML parser (groups, shared dimensions,
//!   enumerations, structures, sequences, opaque, `Int8`/`UInt64`, attributes), chunked
//!   binary `.dap` wire decoder (little/big-endian flag, `LAST`/`ERROR` flags, optional
//!   IEEE 802.3 CRC32 verification), and `dap4.ce` builder.
//! - **Unified client**: [`DapDataset`] bridging directly to `netcdf-core` metadata
//!   types with lazy server-side hyperslab subsetting over a pluggable [`DapTransport`].
//! - **Direct-only HTTP/1.1 transport**: [`StdHttpTransport`] uses `std::net::TcpStream`
//!   with zero external dependencies, zero hardcoded proxies, per-origin keep-alive pooling,
//!   pluggable [`TlsConnector`] for `https://`, pure-Rust cloud signing (AWS SigV4, GCS
//!   Bearer, Azure SAS/SharedKey), bounded retries/redirects, cookie jar support, and
//!   explicit size/depth safety limits ([`DapLimits`]).

#![forbid(unsafe_code)]

pub mod client;
pub mod dap2;
pub mod dap4;
pub mod dap_common;
pub mod error;
pub mod limits;
pub mod model;
pub mod signing;
pub mod tls;
pub mod transport;
pub mod url;

pub use client::{DapClientOptions, DapDataset};
pub use dap2::{attach_das, build_dap2_ce, decode_dods, parse_das, parse_dds};
pub use dap4::{
    build_dap4_ce, decode_dap4_chunks, decode_dap4_data, decode_dap4_response, parse_dmr,
    ChecksumMode, Dap4ChunkStream, CHUNK_END, CHUNK_ERR, CHUNK_LITTLE_ENDIAN,
};
pub use dap_common::{crc32_dap4, resolve_dap_slices, ByteOrder, DapSliceRange};
pub use error::{Error, Result};
pub use limits::DapLimits;
pub use model::{
    DapArray, DapAttr, DapAttrValue, DapData, DapDatasetMeta, DapDecodedDataset, DapDim,
    DapEnumDef, DapEnumMember, DapGroup, DapPrimitive, DapStructRecord, DapVar, DapVarKind,
};
pub use signing::{
    compute_aws_sigv4, format_amz_date, format_http_date, hex_lower, hmac_sha256,
    is_object_store_uri, parse_object_store_uri, resolve_object_store_uri, sha256, sha256_hex,
    sign_aws_sigv4, sign_azure_shared_key, AzureAuth, AzureConfig, GcsConfig, ObjectStoreConfig,
    ObjectStoreUri, ResolvedObjectStore, S3Config, S3Credentials, SigV4Artifacts, SigV4Request,
    SigningTransport, EMPTY_SHA256_HEX,
};
pub use tls::{SharedTlsConnector, TlsConnector, TlsStream};
pub use transport::{
    execute_with_retry, parse_content_length_value, parse_content_range_header, AuthConfig,
    ConnectionPoolConfig, DapRequest, DapResponse, DapTransport, HttpClientConfig, HttpMethod,
    RetryPolicy, RetryingTransport, StdHttpTransport,
};
pub use url::{encode_dap2_ce, encode_dap4_ce, DapVersion, ParsedUrl};
