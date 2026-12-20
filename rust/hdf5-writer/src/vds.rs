//! HDF5 Virtual Dataset (VDS) write-side layout builders and validators.

use hdf5_core::vds::{has_parent_dir_traversal, is_absolute_or_rooted_vds_path};
pub use hdf5_core::vds::{MissingSourcePolicy, VdsView, VirtualMapping, VirtualSelection};
use hdf5_core::{has_printf_block_token, UNLIMITED};

use crate::{checked_add_u64, Error, Result};

/// One source dataset concatenated into a virtual dataset along a chosen axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualConcatSource {
    pub path: String,
    pub dataset_path: String,
    pub shape: Vec<u64>,
}

impl VirtualConcatSource {
    pub fn new(
        path: impl Into<String>,
        dataset_path: impl Into<String>,
        shape: impl Into<Vec<u64>>,
    ) -> Self {
        Self {
            path: path.into(),
            dataset_path: dataset_path.into(),
            shape: shape.into(),
        }
    }
}

/// Complete virtual layout specification attached to a [`crate::DatasetBuilder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualLayoutSpec {
    pub mappings: Vec<VirtualMapping>,
    pub missing_source_policy: MissingSourcePolicy,
    pub allow_absolute_paths: bool,
}

impl VirtualLayoutSpec {
    /// Build a custom virtual layout from explicit HDF5 VDS mappings.
    pub fn new(mappings: Vec<VirtualMapping>) -> Self {
        Self {
            mappings,
            missing_source_policy: MissingSourcePolicy::FillValue,
            allow_absolute_paths: false,
        }
    }

    /// Allow absolute source file paths inside this VDS mapping specification.
    pub fn allow_absolute_paths(mut self, allow: bool) -> Self {
        self.allow_absolute_paths = allow;
        self
    }

    /// Set the missing-source behavior (defaults to returning `fill_value`).
    pub fn missing_source_policy(mut self, policy: MissingSourcePolicy) -> Self {
        self.missing_source_policy = policy;
        self
    }

    /// Map the entire source dataset (`H5S_ALL`) into the entire virtual dataset.
    pub fn all(
        source_file: impl Into<String>,
        source_dataset: impl Into<String>,
        allow_absolute_paths: bool,
    ) -> Result<Self> {
        let spec = Self {
            mappings: vec![VirtualMapping {
                source_file: source_file.into(),
                source_dataset: source_dataset.into(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::All,
            }],
            missing_source_policy: MissingSourcePolicy::FillValue,
            allow_absolute_paths,
        };
        spec.validate_paths()?;
        Ok(spec)
    }

    /// Concatenate `sources` sequentially along `axis`, checking rank, non-concat
    /// dimensions, and that `virtual_shape[axis]` equals the sum of source extents.
    pub fn concat_along_axis(
        virtual_shape: &[u64],
        axis: usize,
        sources: &[VirtualConcatSource],
        allow_absolute_paths: bool,
    ) -> Result<Self> {
        if sources.is_empty() {
            return Err(Error::InvalidDefinition(
                "VDS concatenation requires at least one source".into(),
            ));
        }
        let rank = virtual_shape.len();
        if rank == 0 || axis >= rank {
            return Err(Error::InvalidDefinition(format!(
                "VDS concat axis {axis} out of range for rank {rank}"
            )));
        }
        let mut cursor = 0u64;
        let mut mappings = Vec::with_capacity(sources.len());
        for src in sources {
            if src.shape.len() != rank {
                return Err(Error::InvalidDefinition(format!(
                    "VDS source '{}':{} rank {} does not match virtual rank {rank}",
                    src.path,
                    src.dataset_path,
                    src.shape.len()
                )));
            }
            for d in 0..rank {
                if d != axis && src.shape[d] != virtual_shape[d] {
                    return Err(Error::InvalidDefinition(format!(
                        "VDS source '{}':{} non-aggregated dim {d} size {} does not match virtual size {}",
                        src.path, src.dataset_path, src.shape[d], virtual_shape[d]
                    )));
                }
            }
            let extent = src.shape[axis];
            if extent == 0 {
                return Err(Error::InvalidDefinition(format!(
                    "VDS source '{}':{} has zero extent along concat axis {axis}",
                    src.path, src.dataset_path
                )));
            }
            let mut start = vec![0u64; rank];
            start[axis] = cursor;
            let vsel = VirtualSelection::slice_block(start, src.shape.clone())
                .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
            cursor = checked_add_u64(cursor, extent, "VDS virtual extent")?;
            mappings.push(VirtualMapping {
                source_file: src.path.clone(),
                source_dataset: src.dataset_path.clone(),
                source_selection: VirtualSelection::All,
                virtual_selection: vsel,
            });
        }
        if cursor != virtual_shape[axis] {
            return Err(Error::InvalidDefinition(format!(
                "VDS virtual extent along axis {axis} ({}) does not equal sum of source extents ({cursor})",
                virtual_shape[axis]
            )));
        }
        let spec = Self {
            mappings,
            missing_source_policy: MissingSourcePolicy::FillValue,
            allow_absolute_paths,
        };
        spec.validate_paths()?;
        Ok(spec)
    }

    /// Create an unlimited-extent mapping using a `%b` block template along `axis`.
    pub fn unlimited_printf(
        source_file_template: impl Into<String>,
        source_dataset: impl Into<String>,
        virtual_shape: &[u64],
        source_shape: &[u64],
        axis: usize,
        allow_absolute_paths: bool,
    ) -> Result<Self> {
        let template = source_file_template.into();
        if !has_printf_block_token(&template) {
            return Err(Error::InvalidDefinition(
                "unlimited VDS template path must contain '%b'".into(),
            ));
        }
        let rank = virtual_shape.len();
        if rank == 0 || axis >= rank || source_shape.len() != rank {
            return Err(Error::InvalidDefinition(
                "unlimited VDS source_shape/virtual_shape rank or axis mismatch".into(),
            ));
        }
        for d in 0..rank {
            if d != axis && source_shape[d] != virtual_shape[d] {
                return Err(Error::InvalidDefinition(format!(
                    "unlimited VDS non-aggregated dim {d} mismatch: source {}, virtual {}",
                    source_shape[d], virtual_shape[d]
                )));
            }
        }
        let block_len = source_shape[axis];
        if block_len == 0 {
            return Err(Error::InvalidDefinition(
                "unlimited VDS source block extent must be non-zero".into(),
            ));
        }
        let mut stride = vec![1u64; rank];
        stride[axis] = block_len;
        let mut count = vec![1u64; rank];
        count[axis] = UNLIMITED;
        let vsel = VirtualSelection::Hyperslab {
            start: vec![0u64; rank],
            stride,
            count,
            block: source_shape.to_vec(),
        };
        let spec = Self {
            mappings: vec![VirtualMapping {
                source_file: template,
                source_dataset: source_dataset.into(),
                source_selection: VirtualSelection::All,
                virtual_selection: vsel,
            }],
            missing_source_policy: MissingSourcePolicy::FillValue,
            allow_absolute_paths,
        };
        spec.validate_paths()?;
        Ok(spec)
    }

    fn validate_paths(&self) -> Result<()> {
        for m in &self.mappings {
            m.validate()
                .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
            let is_abs = is_absolute_or_rooted_vds_path(&m.source_file);
            if !self.allow_absolute_paths && (is_abs || has_parent_dir_traversal(&m.source_file)) {
                return Err(Error::InvalidDefinition(format!(
                    "VDS source path '{}' is absolute or traverses parent directories; pass allow_absolute_paths=true to permit it",
                    m.source_file
                )));
            }
        }
        Ok(())
    }

    /// Validate mappings against the virtual dataset's declared shape and max_shape.
    pub fn validate(&self, shape: &[u64], max_shape: Option<&[u64]>) -> Result<()> {
        if self.mappings.is_empty() {
            return Err(Error::InvalidDefinition(
                "virtual dataset must define at least one mapping".into(),
            ));
        }
        self.validate_paths()?;
        for m in &self.mappings {
            if let VirtualSelection::Hyperslab {
                start,
                stride,
                count,
                block,
            } = &m.virtual_selection
            {
                if start.len() != shape.len() {
                    return Err(Error::InvalidDefinition(format!(
                        "VDS mapping rank {} does not match dataset rank {}",
                        start.len(),
                        shape.len()
                    )));
                }
                for d in 0..shape.len() {
                    if count[d] == UNLIMITED {
                        let is_unlim = max_shape
                            .and_then(|ms| ms.get(d))
                            .is_some_and(|&v| v == UNLIMITED);
                        if !is_unlim {
                            return Err(Error::InvalidDefinition(format!(
                                "UNLIMITED VDS mapping along axis {d} requires max_shape[{d}] == UNLIMITED"
                            )));
                        }
                        continue;
                    }
                    let span = count[d]
                        .checked_sub(1)
                        .and_then(|c| c.checked_mul(stride[d]))
                        .and_then(|s| s.checked_add(block[d]))
                        .and_then(|end| start[d].checked_add(end))
                        .ok_or_else(|| {
                            Error::InvalidDefinition("VDS virtual hyperslab end overflow".into())
                        })?;
                    let limit = max_shape
                        .and_then(|ms| ms.get(d).copied())
                        .unwrap_or(shape[d]);
                    if limit != UNLIMITED && span > limit {
                        return Err(Error::InvalidDefinition(format!(
                            "VDS mapping extent {span} along axis {d} exceeds dataset limit {limit}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}
