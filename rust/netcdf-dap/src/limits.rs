//! Resource and safety caps guarding against oversized or malformed remote DAP responses.

use crate::error::{Error, Result};

/// Explicit size and recursion caps for DAP metadata, HTTP responses, and wire decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DapLimits {
    /// Maximum total bytes accepted for a single HTTP response body.
    pub max_response_bytes: u64,
    /// Maximum bytes accepted in a single DAP4 binary chunk payload.
    pub max_chunk_bytes: u64,
    /// Maximum bytes allowed when decoding a single variable or request payload.
    pub max_read_bytes: u64,
    /// Maximum element count permitted for a single decoded array.
    pub max_elements: u64,
    /// Maximum byte length permitted for a single decoded string or opaque value.
    pub max_string_bytes: usize,
    /// Maximum XML element nesting depth for DAP4 DMR parsing.
    pub max_xml_depth: usize,
    /// Maximum container/group nesting depth for DDS, DAS, and DMR hierarchies.
    pub max_nesting_depth: usize,
    /// Maximum rows allowed when decoding a DAP2/DAP4 `Sequence`.
    pub max_sequence_rows: usize,
    /// Maximum HTTP response header count.
    pub max_headers: usize,
    /// Maximum combined HTTP response header block size in bytes.
    pub max_header_bytes: usize,
    /// Maximum HTTP redirect hops followed for a single request.
    pub max_redirects: usize,
}

impl Default for DapLimits {
    fn default() -> Self {
        Self {
            max_response_bytes: 256 * 1024 * 1024,
            max_chunk_bytes: 64 * 1024 * 1024,
            max_read_bytes: 256 * 1024 * 1024,
            max_elements: 64 * 1024 * 1024,
            max_string_bytes: 16 * 1024 * 1024,
            max_xml_depth: 128,
            max_nesting_depth: 64,
            max_sequence_rows: 1_000_000,
            max_headers: 256,
            max_header_bytes: 64 * 1024,
            max_redirects: 5,
        }
    }
}

impl DapLimits {
    pub fn check_response_bytes(&self, actual: u64) -> Result<()> {
        check_cap("max_response_bytes", actual, self.max_response_bytes)
    }

    pub fn check_chunk_bytes(&self, actual: u64) -> Result<()> {
        check_cap("max_chunk_bytes", actual, self.max_chunk_bytes)
    }

    pub fn check_read_bytes(&self, actual: u64) -> Result<()> {
        check_cap("max_read_bytes", actual, self.max_read_bytes)
    }

    pub fn check_elements(&self, actual: u64) -> Result<()> {
        check_cap("max_elements", actual, self.max_elements)
    }

    pub fn check_string_bytes(&self, actual: usize) -> Result<()> {
        check_cap(
            "max_string_bytes",
            u64::try_from(actual).unwrap_or(u64::MAX),
            u64::try_from(self.max_string_bytes).unwrap_or(u64::MAX),
        )
    }

    pub fn check_xml_depth(&self, actual: usize) -> Result<()> {
        check_cap(
            "max_xml_depth",
            u64::try_from(actual).unwrap_or(u64::MAX),
            u64::try_from(self.max_xml_depth).unwrap_or(u64::MAX),
        )
    }

    pub fn check_nesting_depth(&self, actual: usize) -> Result<()> {
        check_cap(
            "max_nesting_depth",
            u64::try_from(actual).unwrap_or(u64::MAX),
            u64::try_from(self.max_nesting_depth).unwrap_or(u64::MAX),
        )
    }

    pub fn check_sequence_rows(&self, actual: u64) -> Result<()> {
        check_cap(
            "max_sequence_rows",
            actual,
            u64::try_from(self.max_sequence_rows).unwrap_or(u64::MAX),
        )
    }
}

fn check_cap(label: &'static str, actual: u64, limit: u64) -> Result<()> {
    if actual > limit {
        return Err(Error::LimitExceeded {
            label,
            actual,
            limit,
        });
    }
    Ok(())
}
