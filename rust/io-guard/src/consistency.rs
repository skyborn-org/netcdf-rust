//! HDF5 superblock consistency-flag (SWMR) read policy.

use std::time::Duration;

use crate::{GuardError, Result};

/// `H5F_SUPER_WRITE_ACCESS`: a writer has the file open for writing.
pub const HDF5_CONSISTENCY_WRITE_ACCESS: u32 = 0x01;
/// `H5F_SUPER_SWMR_WRITE_ACCESS`: a writer is active in SWMR write mode (superblock v3).
pub const HDF5_CONSISTENCY_SWMR_WRITE: u32 = 0x04;

/// Policy governing how readers react when an HDF5 superblock signals an active writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConsistencyPolicy {
    /// Proceed without checking `consistency_flags` (default).
    #[default]
    Ignore,
    /// Emit a warning to stderr and proceed.
    Warn,
    /// Fail immediately with [`GuardError::SwmrWriterInProgress`].
    Error,
    /// Re-check the superblock up to `max_attempts` times with bounded exponential
    /// backoff starting at `initial_backoff`, failing if still active.
    Retry {
        max_attempts: usize,
        initial_backoff: Duration,
    },
}

impl ConsistencyPolicy {
    /// Parse a policy name (`"ignore"`, `"warn"`, `"error"`).
    ///
    /// Use [`ConsistencyPolicy::Retry`] directly in Rust to configure retry counts and backoff.
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "ignore" | "" => Ok(Self::Ignore),
            "warn" => Ok(Self::Warn),
            "error" | "strict" => Ok(Self::Error),
            other => Err(GuardError::InvalidPolicy(format!(
                "unsupported consistency policy '{other}'; expected 'ignore', 'warn', or 'error'"
            ))),
        }
    }
}

/// Returns `true` if `superblock_version` and `consistency_flags` indicate a
/// writer currently has the HDF5 file open (including SWMR write mode on v3).
pub fn is_writer_in_progress(superblock_version: u8, consistency_flags: u32) -> bool {
    if superblock_version >= 3 {
        (consistency_flags & (HDF5_CONSISTENCY_WRITE_ACCESS | HDF5_CONSISTENCY_SWMR_WRITE)) != 0
    } else if superblock_version == 2 {
        (consistency_flags & HDF5_CONSISTENCY_WRITE_ACCESS) != 0
    } else {
        false
    }
}

/// Apply `policy` to an already-parsed `(version, consistency_flags)` pair,
/// re-reading via `reload` when [`ConsistencyPolicy::Retry`] is configured.
pub fn evaluate_consistency_policy<R>(
    policy: ConsistencyPolicy,
    initial_version: u8,
    initial_flags: u32,
    mut reload: R,
) -> Result<(u8, u32)>
where
    R: FnMut() -> Result<(u8, u32)>,
{
    evaluate_consistency_policy_with_sleep(
        policy,
        initial_version,
        initial_flags,
        &mut reload,
        std::thread::sleep,
    )
}

/// Same as [`evaluate_consistency_policy`] with an injectable sleeper for tests.
pub fn evaluate_consistency_policy_with_sleep<R, S>(
    policy: ConsistencyPolicy,
    mut version: u8,
    mut flags: u32,
    mut reload: R,
    mut sleep_fn: S,
) -> Result<(u8, u32)>
where
    R: FnMut() -> Result<(u8, u32)>,
    S: FnMut(Duration),
{
    if !is_writer_in_progress(version, flags) {
        return Ok((version, flags));
    }
    match policy {
        ConsistencyPolicy::Ignore => Ok((version, flags)),
        ConsistencyPolicy::Warn => {
            eprintln!(
                "netcdf-rust warning: HDF5 superblock v{version} has writer-in-progress consistency_flags={flags:#x}"
            );
            Ok((version, flags))
        }
        ConsistencyPolicy::Error => Err(GuardError::SwmrWriterInProgress { flags }),
        ConsistencyPolicy::Retry {
            max_attempts,
            initial_backoff,
        } => {
            for attempt in 0..max_attempts {
                let shift = u32::try_from(attempt.min(31)).unwrap_or(31);
                let factor = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
                sleep_fn(
                    initial_backoff
                        .saturating_mul(factor)
                        .min(Duration::from_secs(1)),
                );
                let (next_ver, next_flags) = reload()?;
                version = next_ver;
                flags = next_flags;
                if !is_writer_in_progress(version, flags) {
                    return Ok((version, flags));
                }
            }
            Err(GuardError::SwmrWriterInProgress { flags })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn writer_in_progress_checks_v2_and_v3_bits() {
        assert!(!is_writer_in_progress(3, 0));
        assert!(is_writer_in_progress(3, HDF5_CONSISTENCY_WRITE_ACCESS));
        assert!(is_writer_in_progress(3, HDF5_CONSISTENCY_SWMR_WRITE));
        assert!(is_writer_in_progress(2, HDF5_CONSISTENCY_WRITE_ACCESS));
        assert!(!is_writer_in_progress(2, HDF5_CONSISTENCY_SWMR_WRITE));
        assert!(!is_writer_in_progress(0, 0x05));
    }

    #[test]
    fn consistency_policies_handle_active_writer_flag() {
        let flags = HDF5_CONSISTENCY_WRITE_ACCESS | HDF5_CONSISTENCY_SWMR_WRITE;
        assert!(
            evaluate_consistency_policy(ConsistencyPolicy::Ignore, 3, flags, || Ok((3, 0))).is_ok()
        );
        assert!(
            evaluate_consistency_policy(ConsistencyPolicy::Warn, 3, flags, || Ok((3, 0))).is_ok()
        );
        assert!(matches!(
            evaluate_consistency_policy(ConsistencyPolicy::Error, 3, flags, || Ok((3, 0))),
            Err(GuardError::SwmrWriterInProgress { .. })
        ));

        let reloads = AtomicUsize::new(0);
        let mut sleeps = Vec::new();
        let res = evaluate_consistency_policy_with_sleep(
            ConsistencyPolicy::Retry {
                max_attempts: 3,
                initial_backoff: Duration::from_millis(2),
            },
            3,
            flags,
            || {
                let n = reloads.fetch_add(1, Ordering::SeqCst);
                Ok((3, if n == 1 { 0 } else { flags }))
            },
            |d| sleeps.push(d),
        )
        .unwrap();
        assert_eq!(res, (3, 0));
        assert_eq!(
            sleeps,
            vec![Duration::from_millis(2), Duration::from_millis(4)]
        );
    }
}
