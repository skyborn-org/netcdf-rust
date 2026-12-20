//! Deterministic HDF5 dataset layout promotion rules (`StrictLayout` vs `AutoPromote`).

use crate::{datatype_element_size, expected_data_len, PlannedLayout};
use crate::{Error, Result};
use hdf5_core::{Datatype, UNLIMITED};

/// Default maximum payload byte size eligible for HDF5 compact storage (60 KiB,
/// leaving headroom inside the 64 KiB object-header ceiling).
pub const DEFAULT_COMPACT_MAX_BYTES: u64 = 60 * 1024;

/// Default target chunk size used when promoting a dataset to chunked layout (16 MiB).
pub const DEFAULT_PROMOTION_CHUNK_TARGET_BYTES: u64 = 16 * 1024 * 1024;

/// Default chunk byte budget for 1-D unlimited datasets promoted to chunked layout (4 KiB).
pub const DEFAULT_PROMOTION_UNLIM_1D_BYTES: u64 = 4096;

/// Policy controlling how incompatible or oversized dataset layouts are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayoutPromotionPolicy {
    /// Reject definitions whose requested layout cannot satisfy size, filter, or
    /// unlimited-dimension constraints.
    #[default]
    StrictLayout,
    /// Deterministically promote `Compact -> Contiguous -> Chunked` when needed.
    AutoPromote,
}

/// Configurable thresholds for [`promote_dataset_layout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutPromotionConfig {
    /// Maximum raw payload byte size permitted for `PlannedLayout::Compact`.
    pub compact_max_bytes: u64,
    /// Target byte budget per chunk when promoting to `PlannedLayout::Chunked`.
    pub chunk_target_bytes: u64,
    /// Target byte budget for 1-D unlimited datasets promoted to chunked layout.
    pub unlim_1d_bytes: u64,
}

impl Default for LayoutPromotionConfig {
    fn default() -> Self {
        Self {
            compact_max_bytes: DEFAULT_COMPACT_MAX_BYTES,
            chunk_target_bytes: DEFAULT_PROMOTION_CHUNK_TARGET_BYTES,
            unlim_1d_bytes: DEFAULT_PROMOTION_UNLIM_1D_BYTES,
        }
    }
}

/// Description of a dataset layout request passed to [`promote_dataset_layout`].
#[derive(Debug, Clone)]
pub struct LayoutPromotionInput<'a> {
    pub name: &'a str,
    pub requested: PlannedLayout,
    pub datatype: &'a Datatype,
    pub shape: &'a [u64],
    pub max_shape: Option<&'a [u64]>,
    pub has_filters: bool,
    pub object_header_exhausted: bool,
}

/// Compute a deterministic chunk shape suitable for `AutoPromote` transitions.
///
/// Unlimited dimensions receive chunk extent `1` for N-D datasets or
/// `(unlim_1d_bytes / elem_size).max(1)` for 1-D datasets. Fixed dimensions are
/// scaled proportionally from the trailing axis down toward `chunk_target_bytes`.
pub fn default_promoted_chunk_shape(
    shape: &[u64],
    max_shape: Option<&[u64]>,
    element_size: usize,
    config: LayoutPromotionConfig,
) -> Result<Vec<u64>> {
    if shape.is_empty() {
        return Err(Error::InvalidDefinition(
            "scalar (0-D) HDF5 datasets cannot be promoted to chunked layout".into(),
        ));
    }
    let elem = u64::try_from(element_size.max(1)).unwrap_or(u64::MAX);
    let is_unlim = |idx: usize| max_shape.is_some_and(|ms| ms.get(idx).copied() == Some(UNLIMITED));

    if shape.len() == 1 && is_unlim(0) {
        let count = (config.unlim_1d_bytes / elem).max(1);
        return Ok(vec![count]);
    }

    let target_elems = (config.chunk_target_bytes / elem).max(1);
    let mut remaining = target_elems;
    let mut chunks = vec![1u64; shape.len()];
    for idx in (0..shape.len()).rev() {
        if is_unlim(idx) {
            chunks[idx] = 1;
            continue;
        }
        let extent = shape[idx].max(1);
        let dim_chunk = extent.min(remaining.max(1));
        chunks[idx] = dim_chunk;
        remaining = (remaining / dim_chunk).max(1);
    }
    Ok(chunks)
}

/// Apply `policy` and `config` to determine the effective [`PlannedLayout`].
///
/// Rules:
/// - Unlimited dimensions or attached filters require `Chunked`.
/// - `Compact` payloads larger than `config.compact_max_bytes` (or when
///   `object_header_exhausted` is set) promote to `Contiguous` (or `Chunked` if
///   unlimited/filtered).
/// - Under [`LayoutPromotionPolicy::StrictLayout`], any violation returns
///   [`Error::InvalidDefinition`].
pub fn promote_dataset_layout(
    input: &LayoutPromotionInput<'_>,
    policy: LayoutPromotionPolicy,
    config: LayoutPromotionConfig,
) -> Result<PlannedLayout> {
    let elem_size = datatype_element_size(input.datatype)?;
    let any_unlimited = input
        .max_shape
        .is_some_and(|ms| ms.iter().any(|&d| d == UNLIMITED));
    let requires_chunked = any_unlimited || input.has_filters;
    let payload_bytes = expected_data_len(input.shape, elem_size).map(|n| n as u64);
    let exceeds_compact = input.object_header_exhausted
        || match payload_bytes {
            Ok(bytes) => bytes > config.compact_max_bytes,
            Err(_) => true,
        };

    match &input.requested {
        PlannedLayout::Virtual(spec) => Ok(PlannedLayout::Virtual(spec.clone())),
        PlannedLayout::Chunked { chunk_shape } => Ok(PlannedLayout::Chunked {
            chunk_shape: chunk_shape.clone(),
        }),
        PlannedLayout::Contiguous => {
            if !requires_chunked {
                return Ok(PlannedLayout::Contiguous);
            }
            if policy == LayoutPromotionPolicy::StrictLayout {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' requires chunked layout when filters or unlimited dimensions are present",
                    input.name
                )));
            }
            let chunk_shape =
                default_promoted_chunk_shape(input.shape, input.max_shape, elem_size, config)?;
            Ok(PlannedLayout::Chunked { chunk_shape })
        }
        PlannedLayout::Compact => {
            if !requires_chunked && !exceeds_compact {
                return Ok(PlannedLayout::Compact);
            }
            if policy == LayoutPromotionPolicy::StrictLayout {
                let reason = if requires_chunked {
                    "filters or unlimited dimensions are present"
                } else {
                    "payload exceeds compact object-header limit"
                };
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' cannot use compact layout because {reason}",
                    input.name
                )));
            }
            if requires_chunked {
                let chunk_shape =
                    default_promoted_chunk_shape(input.shape, input.max_shape, elem_size, config)?;
                Ok(PlannedLayout::Chunked { chunk_shape })
            } else {
                Ok(PlannedLayout::Contiguous)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hdf5_core::ByteOrder;

    fn i32_le() -> Datatype {
        Datatype::FixedPoint {
            size: 4,
            signed: true,
            byte_order: ByteOrder::LittleEndian,
        }
    }

    #[test]
    fn strict_layout_rejects_oversized_compact_and_filtered_contiguous() {
        let dt = i32_le();
        let big_compact = LayoutPromotionInput {
            name: "big",
            requested: PlannedLayout::Compact,
            datatype: &dt,
            shape: &[20_000],
            max_shape: None,
            has_filters: false,
            object_header_exhausted: false,
        };
        assert!(promote_dataset_layout(
            &big_compact,
            LayoutPromotionPolicy::StrictLayout,
            LayoutPromotionConfig::default(),
        )
        .is_err());

        let filtered_contig = LayoutPromotionInput {
            name: "filt",
            requested: PlannedLayout::Contiguous,
            datatype: &dt,
            shape: &[16],
            max_shape: None,
            has_filters: true,
            object_header_exhausted: false,
        };
        assert!(promote_dataset_layout(
            &filtered_contig,
            LayoutPromotionPolicy::StrictLayout,
            LayoutPromotionConfig::default(),
        )
        .is_err());
    }

    #[test]
    fn auto_promote_transitions_compact_to_contiguous_and_chunked() {
        let dt = i32_le();
        let small = LayoutPromotionInput {
            name: "small",
            requested: PlannedLayout::Compact,
            datatype: &dt,
            shape: &[16],
            max_shape: None,
            has_filters: false,
            object_header_exhausted: false,
        };
        assert_eq!(
            promote_dataset_layout(
                &small,
                LayoutPromotionPolicy::AutoPromote,
                LayoutPromotionConfig::default(),
            )
            .unwrap(),
            PlannedLayout::Compact
        );

        let oversized = LayoutPromotionInput {
            name: "big",
            requested: PlannedLayout::Compact,
            datatype: &dt,
            shape: &[20_000],
            max_shape: None,
            has_filters: false,
            object_header_exhausted: false,
        };
        assert_eq!(
            promote_dataset_layout(
                &oversized,
                LayoutPromotionPolicy::AutoPromote,
                LayoutPromotionConfig::default(),
            )
            .unwrap(),
            PlannedLayout::Contiguous
        );

        let filtered = LayoutPromotionInput {
            name: "filt",
            requested: PlannedLayout::Compact,
            datatype: &dt,
            shape: &[8, 8],
            max_shape: None,
            has_filters: true,
            object_header_exhausted: false,
        };
        assert!(matches!(
            promote_dataset_layout(
                &filtered,
                LayoutPromotionPolicy::AutoPromote,
                LayoutPromotionConfig::default(),
            )
            .unwrap(),
            PlannedLayout::Chunked { .. }
        ));

        let unlim = LayoutPromotionInput {
            name: "unlim",
            requested: PlannedLayout::Contiguous,
            datatype: &dt,
            shape: &[4, 8],
            max_shape: Some(&[UNLIMITED, 8]),
            has_filters: false,
            object_header_exhausted: false,
        };
        assert_eq!(
            promote_dataset_layout(
                &unlim,
                LayoutPromotionPolicy::AutoPromote,
                LayoutPromotionConfig::default(),
            )
            .unwrap(),
            PlannedLayout::Chunked {
                chunk_shape: vec![1, 8]
            }
        );
    }
}
