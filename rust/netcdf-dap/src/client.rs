//! Unified lazy remote DAP2/DAP4 dataset client bridging to `netcdf-core` metadata.

use crate::dap2::{attach_das, build_dap2_ce, decode_dods, parse_dap2_error, parse_das, parse_dds};
use crate::dap4::{build_dap4_ce, decode_dap4_response, parse_dap4_error, parse_dmr, ChecksumMode};
use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::model::{DapArray, DapDatasetMeta, DapVar};
use crate::transport::{DapRequest, DapTransport, StdHttpTransport};
use crate::url::{encode_dap2_ce, encode_dap4_ce, DapVersion, ParsedUrl};
use netcdf_core::{NcGroup, NcSliceInfo, NcSliceInfoElem};
use std::time::Duration;

/// Client configuration shared across DAP2 and DAP4 remote dataset sessions.
#[derive(Debug, Clone)]
pub struct DapClientOptions {
    /// Explicit protocol selection (`None` infers from scheme/suffix or probes DAP4 then DAP2).
    pub version: Option<DapVersion>,
    /// Per-request timeout passed to [`DapTransport`].
    pub timeout: Duration,
    /// Size and nesting limits guarding against runaway remote responses.
    pub limits: DapLimits,
    /// DAP4 CRC32 verification policy for `.dap` responses.
    pub dap4_checksum: ChecksumMode,
    /// Whether to append `dap4.checksum=true`/`false` to DAP4 data requests.
    pub send_dap4_checksum_param: bool,
    /// Whether to fetch optional DAP2 `.das` attributes when opening a DAP2 dataset.
    pub fetch_dap2_das: bool,
}

impl Default for DapClientOptions {
    fn default() -> Self {
        Self {
            version: None,
            timeout: Duration::from_secs(30),
            limits: DapLimits::default(),
            dap4_checksum: ChecksumMode::Verify,
            send_dap4_checksum_param: false,
            fetch_dap2_das: true,
        }
    }
}

/// Remote DAP2 or DAP4 dataset supporting metadata inspection and lazy server-side subsetting.
pub struct DapDataset<T: DapTransport = StdHttpTransport> {
    url: ParsedUrl,
    metadata: DapDatasetMeta,
    transport: T,
    options: DapClientOptions,
}

impl<T: DapTransport> DapDataset<T> {
    /// Open a DAP2 or DAP4 dataset using the supplied [`DapTransport`] and options.
    ///
    /// When `options.version` and URL scheme/suffix hints are absent, probes `.dmr`
    /// (DAP4) first and falls back to `.dds` (+ optional `.das`) for DAP2 endpoints.
    pub fn open(url: &str, transport: T, options: DapClientOptions) -> Result<Self> {
        let parsed = ParsedUrl::parse(url)?;
        let chosen = options.version.or(parsed.version_hint);
        let metadata = match chosen {
            Some(DapVersion::Dap2) => fetch_dap2_metadata(&parsed, &transport, &options)?,
            Some(DapVersion::Dap4) => fetch_dap4_metadata(&parsed, &transport, &options)?,
            None => match fetch_dap4_metadata(&parsed, &transport, &options) {
                Ok(meta) => meta,
                Err(Error::HttpStatus {
                    status: 400 | 404 | 405 | 415 | 501,
                    ..
                }) => fetch_dap2_metadata(&parsed, &transport, &options)?,
                Err(err) => return Err(err),
            },
        };

        Ok(Self {
            url: parsed,
            metadata,
            transport,
            options,
        })
    }

    /// Return the negotiated DAP protocol version.
    pub fn protocol(&self) -> DapVersion {
        self.metadata.version
    }

    /// Return the normalized base endpoint URL without protocol suffixes.
    pub fn base_url(&self) -> String {
        self.url.base_url()
    }

    /// Access the full parsed DAP metadata tree.
    pub fn metadata(&self) -> &DapDatasetMeta {
        &self.metadata
    }

    /// Convert dataset metadata into `netcdf_core::NcGroup`.
    pub fn to_nc_group(&self) -> Result<NcGroup> {
        self.metadata.to_nc_group()
    }

    /// Lookup a variable declaration by name or group path.
    pub fn variable(&self, path: &str) -> Option<&DapVar> {
        self.metadata.variable(path)
    }

    /// Access the underlying transport (useful for inspecting request telemetry).
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Fetch the entire variable payload using a server-side projection constraint.
    pub fn read_variable(&self, path: &str) -> Result<DapArray> {
        let mut results = self.read_variables(&[(path, None)])?;
        results
            .pop()
            .ok_or_else(|| Error::NotFound(format!("variable '{path}' not returned by server")))
    }

    /// Fetch a strided hyperslab subset via server-side constraint expression pushdown.
    pub fn read_variable_slice(&self, path: &str, slice: &NcSliceInfo) -> Result<DapArray> {
        let mut results = self.read_variables(&[(path, Some(slice))])?;
        results
            .pop()
            .ok_or_else(|| Error::NotFound(format!("variable '{path}' not returned by server")))
    }

    /// Fetch one or more variables (optionally sliced) in a single constrained HTTP request.
    pub fn read_variables(
        &self,
        requests: &[(&str, Option<&NcSliceInfo>)],
    ) -> Result<Vec<DapArray>> {
        match self.metadata.version {
            DapVersion::Dap2 => self.read_dap2_variables(requests),
            DapVersion::Dap4 => self.read_dap4_variables(requests),
        }
    }

    fn read_dap2_variables(
        &self,
        requests: &[(&str, Option<&NcSliceInfo>)],
    ) -> Result<Vec<DapArray>> {
        let (ce, expected_shapes) = build_dap2_ce(&self.metadata, requests)?;
        let query = encode_dap2_ce(&ce);
        let endpoint = self.url.endpoint_url(".dods", Some(&query));
        let resp = execute_checked(
            &self.transport,
            &endpoint,
            self.options.timeout,
            &self.options.limits,
            DapVersion::Dap2,
        )?;
        let decoded = decode_dods(&resp.body, &self.options.limits)?;
        collect_and_verify_shapes(decoded, requests, &expected_shapes)
    }

    fn read_dap4_variables(
        &self,
        requests: &[(&str, Option<&NcSliceInfo>)],
    ) -> Result<Vec<DapArray>> {
        let (ce, expected_shapes) = build_dap4_ce(&self.metadata, requests)?;
        let mut query = format!("dap4.ce={}", encode_dap4_ce(&ce));
        if self.options.send_dap4_checksum_param {
            let flag = match self.options.dap4_checksum {
                ChecksumMode::None => "false",
                ChecksumMode::Verify | ChecksumMode::Skip => "true",
            };
            query.push_str("&dap4.checksum=");
            query.push_str(flag);
        }
        let endpoint = self.url.endpoint_url(".dap", Some(&query));
        let resp = execute_checked(
            &self.transport,
            &endpoint,
            self.options.timeout,
            &self.options.limits,
            DapVersion::Dap4,
        )?;
        let decoded =
            decode_dap4_response(&resp.body, self.options.dap4_checksum, &self.options.limits)?;
        collect_and_verify_shapes(decoded, requests, &expected_shapes)
    }
}

fn collect_and_verify_shapes(
    decoded: crate::model::DapDecodedDataset,
    requests: &[(&str, Option<&NcSliceInfo>)],
    expected_shapes: &[Vec<u64>],
) -> Result<Vec<DapArray>> {
    let mut out = Vec::with_capacity(requests.len());
    for (&(path, opt_slice), expected_shape) in requests.iter().zip(expected_shapes.iter()) {
        let mut arr = decoded.variable(path).cloned().ok_or_else(|| {
            Error::InvalidPayload(format!(
                "constrained DAP response did not contain requested variable '{path}'"
            ))
        })?;
        if arr.shape != *expected_shape {
            return Err(Error::InvalidPayload(format!(
                "variable '{path}' returned shape {:?}, expected requested subset shape {:?}",
                arr.shape, expected_shape
            )));
        }
        // Spec-compliant DAP2/DAP4 servers keep length-1 axes for `[idx]`; squeeze them out
        // to match the caller's logical selection rank.
        if let Some(slice) = opt_slice {
            arr.shape = arr
                .shape
                .into_iter()
                .zip(slice.selections.iter())
                .filter_map(|(len, sel)| {
                    if matches!(sel, NcSliceInfoElem::Index(_)) {
                        None
                    } else {
                        Some(len)
                    }
                })
                .collect();
        }
        out.push(arr);
    }
    Ok(out)
}

fn fetch_dap2_metadata(
    url: &ParsedUrl,
    transport: &dyn DapTransport,
    options: &DapClientOptions,
) -> Result<DapDatasetMeta> {
    let dds_url = url.endpoint_url(".dds", None);
    let dds_resp = execute_checked(
        transport,
        &dds_url,
        options.timeout,
        &options.limits,
        DapVersion::Dap2,
    )?;
    let dds_text = std::str::from_utf8(&dds_resp.body)
        .map_err(|_| Error::InvalidDds("DAP2 .dds response is not valid UTF-8".to_string()))?;
    let mut meta = parse_dds(dds_text, &options.limits)?;

    if options.fetch_dap2_das {
        let das_url = url.endpoint_url(".das", None);
        let das_req = DapRequest::get(das_url, options.timeout);
        if let Ok(das_resp) = transport.execute(&das_req, &options.limits) {
            options
                .limits
                .check_response_bytes(u64::try_from(das_resp.body.len()).unwrap_or(u64::MAX))?;
            if das_resp.is_success() {
                let das_text = std::str::from_utf8(&das_resp.body).map_err(|_| {
                    Error::InvalidDas("DAP2 .das response is not valid UTF-8".to_string())
                })?;
                let containers = parse_das(das_text, &options.limits)?;
                attach_das(&mut meta, containers);
            }
        }
    }

    Ok(meta)
}

fn fetch_dap4_metadata(
    url: &ParsedUrl,
    transport: &dyn DapTransport,
    options: &DapClientOptions,
) -> Result<DapDatasetMeta> {
    let dmr_url = url.endpoint_url(".dmr", None);
    let dmr_resp = execute_checked(
        transport,
        &dmr_url,
        options.timeout,
        &options.limits,
        DapVersion::Dap4,
    )?;
    let dmr_text = std::str::from_utf8(&dmr_resp.body)
        .map_err(|_| Error::InvalidDmr("DAP4 .dmr response is not valid UTF-8".to_string()))?;
    parse_dmr(dmr_text, &options.limits)
}

fn execute_checked(
    transport: &dyn DapTransport,
    url: &str,
    timeout: Duration,
    limits: &DapLimits,
    version: DapVersion,
) -> Result<crate::transport::DapResponse> {
    let req = DapRequest::get(url, timeout);
    let resp = transport.execute(&req, limits)?;
    limits.check_response_bytes(u64::try_from(resp.body.len()).unwrap_or(u64::MAX))?;
    if resp.is_success() {
        return Ok(resp);
    }
    let body_text = String::from_utf8_lossy(&resp.body).into_owned();
    if version == DapVersion::Dap2 {
        if let Some(err) = parse_dap2_error(&body_text) {
            return Err(err);
        }
    } else if body_text.trim_start().starts_with('<') {
        let err = parse_dap4_error(&body_text, limits);
        if matches!(err, Error::RemoteError { code: Some(_), .. }) {
            return Err(err);
        }
    }
    Err(Error::HttpStatus {
        status: resp.status,
        reason: resp.reason,
        body: body_text,
    })
}
