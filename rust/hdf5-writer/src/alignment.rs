//! File-offset alignment helpers for striped parallel filesystems.
//!
//! Mirrors HDF5 `H5Pset_alignment(threshold, alignment)` and NetCDF
//! `nc_set_alignment(threshold, alignment)` without altering logical dataset
//! contents or reader compatibility.

use std::path::Path;

use crate::{Error, Result};

/// Minimum-size threshold and byte alignment boundary for HDF5 allocations.
///
/// Any raw-data region or chunk whose encoded byte length is at least
/// `threshold` is placed at an absolute file offset divisible by `alignment`.
/// When `alignment <= 1`, alignment padding is disabled and layout stays compact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignmentHint {
    pub threshold: u64,
    pub alignment: u64,
}

impl AlignmentHint {
    /// Construct and validate an alignment hint.
    pub fn new(threshold: u64, alignment: u64) -> Result<Self> {
        let hint = Self {
            threshold,
            alignment,
        };
        hint.validate()?;
        Ok(hint)
    }

    /// Return `Ok(())` when `alignment` is at least 1 byte.
    pub fn validate(&self) -> Result<()> {
        if self.alignment == 0 {
            return Err(Error::InvalidDefinition(
                "alignment must be greater than zero".into(),
            ));
        }
        Ok(())
    }

    /// Return `true` when this hint can insert non-trivial alignment padding.
    pub fn is_active(&self) -> bool {
        self.alignment > 1
    }

    /// Round `address` up to `alignment` when `size >= threshold`.
    pub fn align_address(&self, address: u64, size: u64) -> Result<u64> {
        self.validate()?;
        if self.alignment <= 1 || size < self.threshold {
            return Ok(address);
        }
        let rem = address % self.alignment;
        if rem == 0 {
            return Ok(address);
        }
        address
            .checked_add(self.alignment - rem)
            .ok_or_else(|| Error::InvalidDefinition("aligned file address overflow".into()))
    }

    /// Align `address` unconditionally to `meta_block_size` when configured.
    pub fn align_metadata_end(address: u64, meta_block_size: Option<u64>) -> Result<u64> {
        let Some(block) = meta_block_size else {
            return Ok(address);
        };
        if block <= 1 {
            return Ok(address);
        }
        let rem = address % block;
        let next = if rem == 0 {
            address
        } else {
            address
                .checked_add(block - rem)
                .ok_or_else(|| Error::InvalidDefinition("metadata block address overflow".into()))?
        };
        Ok(next)
    }
}

/// Parse `NETCDFRUST_ALIGNMENT` if present in the environment.
///
/// Accepts either `"<alignment>"` (using threshold 0) or
/// `"<threshold>,<alignment>"`. Values support optional `K`, `M`, or `G`
/// binary (1024-based) suffixes, case-insensitively.
pub fn alignment_from_env() -> Option<AlignmentHint> {
    let raw = std::env::var("NETCDFRUST_ALIGNMENT").ok()?;
    parse_alignment_spec(&raw)
}

/// Parse an alignment specification string (`"<align>"` or `"<thresh>,<align>"`).
pub fn parse_alignment_spec(spec: &str) -> Option<AlignmentHint> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (threshold, alignment) = match trimmed.split_once(',') {
        Some((t, a)) => (parse_byte_size(t)?, parse_byte_size(a)?),
        None => (0, parse_byte_size(trimmed)?),
    };
    AlignmentHint::new(threshold, alignment).ok()
}

fn parse_byte_size(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (num, mult) = match s.as_bytes().last().copied() {
        Some(b'k' | b'K') => (&s[..s.len() - 1], 1024u64),
        Some(b'm' | b'M') => (&s[..s.len() - 1], 1024u64 * 1024),
        Some(b'g' | b'G') => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
        _ => (s, 1u64),
    };
    num.trim().parse::<u64>().ok()?.checked_mul(mult)
}

/// Best-effort probe for a striped parallel filesystem's preferred block size.
///
/// Never fails: returns `None` on unsupported platforms or when the path does
/// not reside on a recognized striped filesystem (Lustre / GPFS) with an I/O
/// block size larger than 4 KiB.
pub fn probe_filesystem_stripe_size(path: &Path) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        let probe_path = if path.exists() { path } else { path.parent()? };
        if !is_striped_linux_mount(probe_path) {
            return None;
        }
        let blksize = std::fs::metadata(probe_path).ok()?.blksize();
        (blksize > 4096).then_some(blksize)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        None
    }
}

#[cfg(target_os = "linux")]
fn is_striped_linux_mount(path: &Path) -> bool {
    let Ok(canonical) = std::fs::canonicalize(path) else {
        return false;
    };
    let Ok(mounts) = std::fs::read_to_string("/proc/self/mounts") else {
        return false;
    };
    let mut best_len = 0usize;
    let mut best_fstype = "";
    let canon_str = canonical.to_string_lossy();
    for line in mounts.lines() {
        let mut fields = line.split_whitespace();
        let Some(_dev) = fields.next() else {
            continue;
        };
        let Some(raw_mount_point) = fields.next() else {
            continue;
        };
        let Some(fstype) = fields.next() else {
            continue;
        };
        let mount_point = unescape_mount_field(raw_mount_point);
        if (canon_str == mount_point
            || canon_str.starts_with(&format!("{}/", mount_point.trim_end_matches('/')))
            || mount_point == "/")
            && mount_point.len() >= best_len
        {
            best_len = mount_point.len();
            best_fstype = fstype;
        }
    }
    matches!(best_fstype, "lustre" | "gpfs" | "mmfs")
}

#[cfg(target_os = "linux")]
fn unescape_mount_field(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_string();
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            if let Ok(oct) = std::str::from_utf8(&bytes[i + 1..i + 4]) {
                if let Ok(code) = u8::from_str_radix(oct, 8) {
                    out.push(char::from(code));
                    i += 4;
                    continue;
                }
            }
        }
        if let Some(ch) = raw[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}
