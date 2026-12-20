//! `netcdf-c` and NCO-compatible default chunking policies for NetCDF-4 variables.
//!
//! Implements `nc4_find_default_chunksizes2` proportional scaling, 1-D unlimited
//! defaults in bytes (`DEFAULT_1D_UNLIM_SIZE`), optional compact/contiguous
//! storage selection thresholds, NCO `--cnk_plc` policies, and the legacy
//! greedy 1 MiB last-dimension heuristic for explicit reproducibility.

use std::collections::BTreeMap;

use crate::{Error, Result};

/// Default target chunk size in bytes matching `netcdf-c` 4.9+/4.10 (`16 MiB`).
pub const NC4_DEFAULT_CHUNK_SIZE: u64 = 16 * 1024 * 1024;

/// Default 1-D unlimited variable chunk budget in bytes (`DEFAULT_1D_UNLIM_SIZE`).
pub const NC4_DEFAULT_1D_UNLIM_SIZE: u64 = 4096;

/// Legacy greedy last-dimension target chunk budget (`1 MiB`).
pub const LEGACY_GREEDY_CHUNK_SIZE: u64 = 1024 * 1024;

/// Maximum HDF5 compact object-header payload size (64 KiB minus message framing).
pub const HDF5_MAX_COMPACT_BYTES: u64 = 60 * 1024;

/// NCO `--cnk_map` strategy names exposed for policy parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcoChunkMap {
    Rd1,
    Rew,
    Nco,
    Xst,
}

/// NCO `--cnk_plc` policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcoChunkPolicy {
    /// Chunk the trailing 2 spatial dimensions (`g2d`), leading axes set to 1.
    G2d,
    /// Chunk the trailing 3 dimensions (`g3d`), leading axes set to 1.
    G3d,
    /// Balanced proportional scaling across non-unlimited axes (`xpl`).
    /// Currently delegates to `nc4_find_default_chunksizes2`.
    Xpl,
    /// Strip policy: unlimited axes set to 1, fixed axes sized to fit target (`xst`).
    /// Currently delegates to `nc4_find_default_chunksizes2`.
    Xst,
    /// Record-1D policy: 1-D unlimited uses `unlim_1d_bytes`; N-D uses 1 on unlimited axes (`r1d`).
    /// Currently delegates to `nc4_find_default_chunksizes2`.
    R1d,
    /// Prefer contiguous storage for unfiltered fixed variables (`uck`).
    /// Currently delegates to `nc4_find_default_chunksizes2`.
    Uck,
    /// Explicit NCO chunk map family (`rd1` selects the trailing axis;
    /// `rew`/`nco`/`xst` currently delegate to `nc4_find_default_chunksizes2`).
    Map(NcoChunkMap),
}

/// Chunking strategy used when no explicit chunk shape is set on a variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChunkPolicy {
    /// `netcdf-c`'s `nc4_find_default_chunksizes2` balanced divisor policy.
    #[default]
    NetcdfC,
    /// Legacy 1 MiB greedy last-dimension filler kept for exact reproducibility.
    GreedyLastDim,
    /// NCO `--cnk_plc` policy family.
    Nco(NcoChunkPolicy),
}

/// Configuration controlling default NetCDF-4 chunking and storage class selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkingConfig {
    pub policy: ChunkPolicy,
    /// Target maximum chunk byte size for N-D chunked variables.
    pub target_bytes: u64,
    /// Minimum chunk byte floor (`--cnk_min`) used when splitting fixed axes.
    pub min_chunk_bytes: u64,
    /// Target byte budget for 1-D unlimited variables (`DEFAULT_1D_UNLIM_SIZE`).
    pub unlim_1d_bytes: u64,
    /// Optional byte threshold below which unfiltered fixed variables use HDF5
    /// compact storage (monolithic writer only; capped at 60 KiB).
    pub compact_threshold_bytes: Option<u64>,
    /// Optional sanity cap on expected chunk count.
    pub max_chunk_count: Option<u64>,
    /// Per-dimension chunk overrides (`--cnk_dmn`).
    pub dim_overrides: BTreeMap<String, u64>,
    /// Uniform scalar chunk override (`--cnk_scl`).
    pub scalar_override: Option<u64>,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            policy: ChunkPolicy::NetcdfC,
            target_bytes: NC4_DEFAULT_CHUNK_SIZE,
            min_chunk_bytes: 1,
            unlim_1d_bytes: NC4_DEFAULT_1D_UNLIM_SIZE,
            compact_threshold_bytes: None,
            max_chunk_count: None,
            dim_overrides: BTreeMap::new(),
            scalar_override: None,
        }
    }
}

/// Selected HDF5 storage class for a variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageClass {
    Contiguous,
    Compact,
    Chunked(Vec<u64>),
}

/// Planner report describing storage class, policy, and expected chunk count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkPlanSummary {
    pub storage: StorageClass,
    pub policy: ChunkPolicy,
    pub expected_chunk_count: u64,
    pub chunk_bytes: u64,
}

/// Compute a variable's default chunk shape under `config`.
///
/// `is_unlimited` must match `shape.len()`. Unlimited dimensions with current
/// extent `0` never collapse a 1-D variable to chunk length `1`: they use
/// `(unlim_1d_bytes / element_size).max(1)`.
pub fn choose_chunk_shape(
    shape: &[u64],
    is_unlimited: &[bool],
    dim_names: &[&str],
    element_size: usize,
    config: &ChunkingConfig,
) -> Result<Vec<u64>> {
    if shape.is_empty() {
        return Err(Error::InvalidDefinition(
            "chunked NetCDF-4 scalar variables are not supported".into(),
        ));
    }
    if shape.len() != is_unlimited.len() {
        return Err(Error::InvalidDefinition(
            "chunking unlimited flag rank must match variable rank".into(),
        ));
    }
    let elem = (element_size.max(1)) as u64;
    let target_bytes = config.target_bytes.max(elem);
    let mut chunks = match config.policy {
        ChunkPolicy::GreedyLastDim => greedy_last_dim_chunks(shape, element_size),
        ChunkPolicy::Nco(NcoChunkPolicy::G2d) => trailing_spatial_chunks(
            shape,
            is_unlimited,
            2,
            elem,
            target_bytes,
            config.min_chunk_bytes,
            config.unlim_1d_bytes,
        ),
        ChunkPolicy::Nco(NcoChunkPolicy::G3d) => trailing_spatial_chunks(
            shape,
            is_unlimited,
            3,
            elem,
            target_bytes,
            config.min_chunk_bytes,
            config.unlim_1d_bytes,
        ),
        ChunkPolicy::Nco(NcoChunkPolicy::Map(NcoChunkMap::Rd1)) => trailing_spatial_chunks(
            shape,
            is_unlimited,
            1,
            elem,
            target_bytes,
            config.min_chunk_bytes,
            config.unlim_1d_bytes,
        ),
        ChunkPolicy::NetcdfC
        | ChunkPolicy::Nco(
            NcoChunkPolicy::Xpl
            | NcoChunkPolicy::Xst
            | NcoChunkPolicy::R1d
            | NcoChunkPolicy::Uck
            | NcoChunkPolicy::Map(NcoChunkMap::Rew | NcoChunkMap::Nco | NcoChunkMap::Xst),
        ) => netcdf_c_default_chunks(
            shape,
            is_unlimited,
            elem,
            target_bytes,
            config.min_chunk_bytes,
            config.unlim_1d_bytes,
        ),
    };

    if let Some(scl) = config.scalar_override {
        let scl = scl.max(1);
        for (idx, chunk) in chunks.iter_mut().enumerate() {
            *chunk = if is_unlimited[idx] {
                scl
            } else {
                scl.min(shape[idx].max(1))
            };
        }
    }
    for (idx, name) in dim_names.iter().enumerate() {
        if let Some(&ovr) = config.dim_overrides.get(*name) {
            let ovr = ovr.max(1);
            chunks[idx] = if is_unlimited[idx] {
                ovr
            } else {
                ovr.min(shape[idx].max(1))
            };
        }
    }

    check_max_chunk_count(
        if let Some(_max_chunks) = config.max_chunk_count {
            expected_chunk_count(shape, &chunks)
        } else {
            0
        },
        config.max_chunk_count,
    )?;
    Ok(chunks)
}

/// Choose full storage class (compact, contiguous, or chunked) plus summary.
#[expect(
    clippy::too_many_arguments,
    reason = "storage class selection takes variable geometry, filter state, and policy config"
)]
pub fn plan_storage(
    shape: &[u64],
    is_unlimited: &[bool],
    dim_names: &[&str],
    element_size: usize,
    has_filters: bool,
    explicit_chunks: Option<&[u64]>,
    allow_compact: bool,
    config: &ChunkingConfig,
) -> Result<ChunkPlanSummary> {
    let any_unlimited = is_unlimited.iter().any(|&u| u);
    let elem = element_size.max(1) as u64;
    let total_bytes = shape_bytes(shape, elem);

    if let Some(cs) = explicit_chunks {
        let chunk_bytes = shape_bytes(cs, elem);
        let count = expected_chunk_count(shape, cs);
        check_max_chunk_count(count, config.max_chunk_count)?;
        return Ok(ChunkPlanSummary {
            storage: StorageClass::Chunked(cs.to_vec()),
            policy: config.policy,
            expected_chunk_count: count,
            chunk_bytes,
        });
    }

    let force_chunked = any_unlimited || has_filters;
    if !force_chunked {
        if allow_compact {
            if let Some(threshold) = config.compact_threshold_bytes {
                let capped = threshold.min(HDF5_MAX_COMPACT_BYTES);
                if total_bytes > 0 && total_bytes <= capped {
                    return Ok(ChunkPlanSummary {
                        storage: StorageClass::Compact,
                        policy: config.policy,
                        expected_chunk_count: 0,
                        chunk_bytes: total_bytes,
                    });
                }
            }
        }
        return Ok(ChunkPlanSummary {
            storage: StorageClass::Contiguous,
            policy: config.policy,
            expected_chunk_count: 0,
            chunk_bytes: total_bytes,
        });
    }

    let chunks = choose_chunk_shape(shape, is_unlimited, dim_names, element_size, config)?;
    let chunk_bytes = shape_bytes(&chunks, elem);
    let count = expected_chunk_count(shape, &chunks);
    Ok(ChunkPlanSummary {
        storage: StorageClass::Chunked(chunks),
        policy: config.policy,
        expected_chunk_count: count,
        chunk_bytes,
    })
}

/// Legacy greedy 1 MiB last-dimension chunk heuristic.
pub fn greedy_last_dim_chunks(shape: &[u64], element_size: usize) -> Vec<u64> {
    let elem = element_size.max(1) as u64;
    let target_elements = (LEGACY_GREEDY_CHUNK_SIZE / elem).max(1);
    let mut remaining = target_elements;
    let mut chunk_shape = vec![1u64; shape.len()];
    for dim in (0..shape.len()).rev() {
        let extent = shape[dim].max(1);
        let chunk = extent.min(remaining.max(1));
        chunk_shape[dim] = chunk;
        remaining = (remaining / chunk).max(1);
    }
    chunk_shape
}

/// Proportional divisor scaling matching `netcdf-c`'s `nc4_find_default_chunksizes2`.
fn netcdf_c_default_chunks(
    shape: &[u64],
    is_unlimited: &[bool],
    element_size: u64,
    target_bytes: u64,
    min_chunk_bytes: u64,
    unlim_1d_bytes: u64,
) -> Vec<u64> {
    let ndims = shape.len();
    if ndims == 1 && is_unlimited[0] {
        return vec![(unlim_1d_bytes / element_size).max(1)];
    }

    let mut chunks = Vec::with_capacity(ndims);
    let mut fixed_dims = Vec::new();
    for (idx, (&extent, &unlim)) in shape.iter().zip(is_unlimited).enumerate() {
        if unlim {
            chunks.push(1u64);
        } else {
            let len = extent.max(1);
            chunks.push(len);
            if len > 1 {
                fixed_dims.push(idx);
            }
        }
    }

    if fixed_dims.is_empty() {
        // Pure multi-unlimited variable: keep every axis at 1 element.
        return chunks;
    }

    let chunk_bytes = |cs: &[u64]| -> u128 {
        cs.iter().copied().fold(u128::from(element_size), |acc, d| {
            acc.saturating_mul(u128::from(d))
        })
    };
    let target = u128::from(target_bytes);
    let floor = u128::from(min_chunk_bytes.max(element_size)).min(target);
    let total_bytes = chunk_bytes(&chunks);
    if total_bytes < target {
        return chunks;
    }

    // Match netcdf-c's `nc4_find_default_chunksizes2` geometric suggestion
    // followed by balanced divisor rounding (`ceil(len / suggested)` then
    // `ceil(len / div)`), keeping results invariant to axis ordering.
    let n_fixed = fixed_dims.len() as f64;
    let scale = (target as f64 / total_bytes as f64).powf(1.0 / n_fixed);
    let mut divisors = vec![1u64; ndims];
    for &dim in &fixed_dims {
        let len = shape[dim].max(1);
        let raw_suggested = scale * (len as f64) - 0.5;
        let suggested = if raw_suggested <= 1.0 {
            1u64
        } else {
            (raw_suggested as u64).min(len)
        };
        let div = len.div_ceil(suggested).max(1);
        divisors[dim] = div;
        chunks[dim] = len.div_ceil(div).max(1);
    }

    // If the caller asked for a chunk floor above `element_size`, relax
    // divisors back down where doing so stays below `target`.
    if chunk_bytes(&chunks) < floor {
        let mut by_len = fixed_dims.clone();
        by_len.sort_by_key(|&idx| (std::cmp::Reverse(shape[idx]), idx));
        while chunk_bytes(&chunks) < floor {
            let mut relaxed = false;
            for &dim in &by_len {
                if divisors[dim] <= 1 {
                    continue;
                }
                let prev_div = divisors[dim];
                let prev_chunk = chunks[dim];
                let next_div = prev_div - 1;
                let next_chunk = shape[dim].max(1).div_ceil(next_div).max(1);
                chunks[dim] = next_chunk;
                if chunk_bytes(&chunks) < target {
                    divisors[dim] = next_div;
                    relaxed = true;
                    if chunk_bytes(&chunks) >= floor {
                        break;
                    }
                } else {
                    chunks[dim] = prev_chunk;
                }
            }
            if !relaxed {
                break;
            }
        }
    }
    chunks
}

fn trailing_spatial_chunks(
    shape: &[u64],
    is_unlimited: &[bool],
    spatial_dims: usize,
    element_size: u64,
    target_bytes: u64,
    min_chunk_bytes: u64,
    unlim_1d_bytes: u64,
) -> Vec<u64> {
    if shape.len() == 1 && is_unlimited[0] {
        return vec![(unlim_1d_bytes / element_size).max(1)];
    }
    let split_start = shape.len().saturating_sub(spatial_dims);
    let sub_shape = &shape[split_start..];
    let sub_unlim = &is_unlimited[split_start..];
    let tail = netcdf_c_default_chunks(
        sub_shape,
        sub_unlim,
        element_size,
        target_bytes,
        min_chunk_bytes,
        unlim_1d_bytes,
    );
    let mut out = vec![1u64; split_start];
    out.extend(tail);
    out
}

fn shape_bytes(shape: &[u64], element_size: u64) -> u64 {
    shape
        .iter()
        .copied()
        .fold(1u64, |acc, d| acc.saturating_mul(d))
        .saturating_mul(element_size)
}

fn check_max_chunk_count(count: u64, max_chunk_count: Option<u64>) -> Result<()> {
    if let Some(max_chunks) = max_chunk_count {
        if count > max_chunks {
            return Err(Error::InvalidDefinition(format!(
                "planned chunk count {count} exceeds configured limit {max_chunks}"
            )));
        }
    }
    Ok(())
}

fn expected_chunk_count(shape: &[u64], chunk_shape: &[u64]) -> u64 {
    if shape.contains(&0) {
        return 0;
    }
    shape
        .iter()
        .zip(chunk_shape)
        .fold(1u64, |acc, (&dim, &cd)| {
            acc.saturating_mul(dim.div_ceil(cd.max(1)))
        })
}
