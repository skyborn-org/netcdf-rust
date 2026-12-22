//! NetCDF-4 virtual dataset (VDS) variable helpers.

use hdf5_writer::vds::{MissingSourcePolicy, VirtualConcatSource, VirtualLayoutSpec};
use netcdf_core::NcType;

use crate::{
    checked_add, hdf5_error_to_unsupported, validate_path_name, DimensionId, Error, NcFileBuilder,
    Result, VariableId,
};

/// One source variable contributing a slab to a virtual NetCDF-4 variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualSourceSpec {
    pub path: String,
    pub var_name: String,
    pub shape: Vec<u64>,
}

impl VirtualSourceSpec {
    pub fn new(
        path: impl Into<String>,
        var_name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
    ) -> Self {
        Self {
            path: path.into(),
            var_name: var_name.into(),
            shape: shape.into(),
        }
    }
}

/// Options controlling how a virtual NetCDF-4 variable resolves its sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VirtualVariableOptions {
    pub allow_absolute_paths: bool,
    pub missing_source_policy: MissingSourcePolicy,
}

impl NcFileBuilder {
    /// Register a zero-copy virtual NetCDF-4 variable backed by an HDF5 VDS
    /// mapping concatenated along `concat_dim_name`.
    ///
    /// Source data bytes are never read; callers supply metadata `(path, var_name, shape)`
    /// and attach CF attributes / fill value as on any regular variable.
    pub fn create_virtual_variable(
        &mut self,
        name: impl Into<String>,
        dtype: NcType,
        dimensions: &[DimensionId],
        sources: &[VirtualSourceSpec],
        concat_dim_name: &str,
        options: VirtualVariableOptions,
    ) -> Result<VariableId> {
        let name = validate_path_name(name.into(), "virtual variable")?;
        if sources.is_empty() {
            return Err(Error::InvalidDefinition(
                "virtual variable requires at least one source".into(),
            ));
        }
        let target_dim = concat_dim_name.trim_matches('/');
        let axis = dimensions
            .iter()
            .position(|did| {
                self.dimensions
                    .get(did.0)
                    .is_some_and(|d| d.name.trim_matches('/') == target_dim)
            })
            .ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "virtual variable '{name}' does not span concat dimension '{target_dim}'"
                ))
            })?;

        let mut virtual_shape = Vec::with_capacity(dimensions.len());
        for (d_idx, did) in dimensions.iter().enumerate() {
            let dim = self
                .dimensions
                .get(did.0)
                .ok_or_else(|| Error::InvalidDefinition("invalid dimension handle".into()))?;
            if d_idx == axis {
                let total = sources.iter().try_fold(0u64, |acc, s| {
                    let ext = s.shape.get(axis).copied().ok_or_else(|| {
                        Error::InvalidDefinition(format!(
                            "virtual source '{}' rank {} too small for axis {axis}",
                            s.path,
                            s.shape.len()
                        ))
                    })?;
                    checked_add(acc, ext, "virtual concat extent")
                })?;
                if !dim.is_unlimited && dim.size != total {
                    return Err(Error::InvalidDefinition(format!(
                        "dimension '{}' size {} does not match sum of virtual source extents {total}",
                        dim.name, dim.size
                    )));
                }
                virtual_shape.push(total);
            } else {
                for s in sources {
                    if s.shape.len() != dimensions.len() {
                        return Err(Error::InvalidDefinition(format!(
                            "virtual source '{}' rank {} does not match variable '{}' rank {}",
                            s.path,
                            s.shape.len(),
                            name,
                            dimensions.len()
                        )));
                    }
                }
                if dim.is_unlimited {
                    let ext = sources[0].shape[d_idx];
                    for s in &sources[1..] {
                        if s.shape[d_idx] != ext {
                            return Err(Error::InvalidDefinition(format!(
                                "virtual source '{}' non-concat unlimited dimension '{}' extent {} does not match {}",
                                s.path, dim.name, s.shape[d_idx], ext
                            )));
                        }
                    }
                    virtual_shape.push(ext);
                } else {
                    virtual_shape.push(dim.size);
                }
            }
        }

        let concat_sources: Vec<VirtualConcatSource> = sources
            .iter()
            .map(|s| VirtualConcatSource::new(s.path.clone(), s.var_name.clone(), s.shape.clone()))
            .collect();
        let spec = VirtualLayoutSpec::concat_along_axis(
            &virtual_shape,
            axis,
            &concat_sources,
            options.allow_absolute_paths,
        )
        .map_err(hdf5_error_to_unsupported)?
        .missing_source_policy(options.missing_source_policy);

        let var_id = self.add_variable_path_with_type(name, dimensions, dtype)?;
        let var = self.variable_mut(var_id)?;
        var.virtual_layout = Some(spec);
        let unlimited_count = dimensions
            .iter()
            .filter(|id| self.dimensions[id.0].is_unlimited)
            .count();
        if unlimited_count == 1 {
            if let Some(pos) = dimensions
                .iter()
                .position(|id| self.dimensions[id.0].is_unlimited)
            {
                self.update_single_unlimited_contribution(
                    var_id,
                    Some((dimensions[pos], virtual_shape[pos])),
                );
            }
        } else if unlimited_count > 1 {
            self.update_unlimited_extents_from_shape(var_id, &virtual_shape)?;
        }
        Ok(var_id)
    }

    /// Register a zero-copy virtual NetCDF-4 variable using an explicit
    /// [`VirtualLayoutSpec`] (for `H5S_ALL` or `%b` unlimited block templates).
    pub fn add_virtual_variable_with_spec(
        &mut self,
        name: impl Into<String>,
        dtype: NcType,
        dimensions: &[DimensionId],
        spec: VirtualLayoutSpec,
    ) -> Result<VariableId> {
        let name = validate_path_name(name.into(), "virtual variable")?;
        let var_id = self.add_variable_path_with_type(name, dimensions, dtype)?;
        let var = self.variable_mut(var_id)?;
        var.virtual_layout = Some(spec);
        Ok(var_id)
    }
}
