//! UGRID unstructured mesh topology and SGRID staggered-grid conventions.
//!
//! References:
//! - UGRID Conventions 1.0 (`mesh_topology`, `start_index`, `_FillValue`, transposed layout)
//! - SGRID Conventions (`grid_topology`, `face_dimensions`, `vertical_dimensions`, `padding`)

use crate::error::{Error, Result};
use crate::types::{NcDimension, NcGroup, NcVariable};
use crate::NcFile;

use super::{integer_attr_i128, read_raw_integer_array, split_whitespace_names, RawIntegerArray};

/// UGRID location attribute on data variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UgridLocation {
    Node,
    Edge,
    Face,
    Volume,
}

impl UgridLocation {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "node" => Ok(Self::Node),
            "edge" => Ok(Self::Edge),
            "face" => Ok(Self::Face),
            "volume" => Ok(Self::Volume),
            other => Err(Error::InvalidData(format!(
                "unsupported UGRID location '{other}'; expected node, edge, face, or volume"
            ))),
        }
    }
}

/// Parsed UGRID `cf_role = "mesh_topology"` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UgridTopology {
    pub name: String,
    pub topology_dimension: u32,
    pub node_coordinates: Vec<String>,
    pub edge_coordinates: Vec<String>,
    pub face_coordinates: Vec<String>,
    pub volume_coordinates: Vec<String>,
    pub edge_node_connectivity: Option<String>,
    pub face_node_connectivity: Option<String>,
    pub face_face_connectivity: Option<String>,
    pub face_edge_connectivity: Option<String>,
    pub edge_face_connectivity: Option<String>,
    pub boundary_node_connectivity: Option<String>,
    pub node_dimension: Option<String>,
    pub edge_dimension: Option<String>,
    pub face_dimension: Option<String>,
    pub volume_dimension: Option<String>,
}

/// Association between a data variable and a UGRID mesh entity location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UgridDataVarRef {
    pub variable_name: String,
    pub mesh_name: String,
    pub location: UgridLocation,
}

/// CSR (Compressed Sparse Row) representation of variable-arity UGRID connectivity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrConnectivity {
    pub row_offsets: Vec<usize>,
    pub indices: Vec<u32>,
}

/// Raw integer UGRID connectivity array with `start_index` and integer `_FillValue`
/// kept separate from the raw array so callers can retain zero-loss integer storage
/// or decode zero-based `Option<u32>` / CSR views without touching floating-point `NaN`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UgridConnectivity {
    pub name: String,
    pub raw: RawIntegerArray,
    pub shape: Vec<u64>,
    pub start_index: i128,
    pub fill_value: Option<i128>,
    pub transposed: bool,
}

impl UgridConnectivity {
    /// Construct a [`UgridConnectivity`] from a variable descriptor and its exact integer values.
    pub fn from_raw(
        var: &NcVariable,
        raw: RawIntegerArray,
        entity_dimension: Option<&str>,
    ) -> Result<Self> {
        if var.ndim() != 2 {
            return Err(Error::InvalidData(format!(
                "UGRID connectivity '{}' must be 2-D, got rank {}",
                var.name,
                var.ndim()
            )));
        }
        let shape = var.shape();
        let expected = usize::try_from(
            shape[0]
                .checked_mul(shape[1])
                .ok_or_else(|| Error::InvalidData("UGRID connectivity shape overflow".into()))?,
        )
        .map_err(|_| Error::InvalidData("UGRID connectivity size exceeds usize".into()))?;
        if raw.len() != expected {
            return Err(Error::InvalidData(format!(
                "UGRID connectivity '{}' has {} elements, expected {expected}",
                var.name,
                raw.len()
            )));
        }

        let start_index = integer_attr_i128(var, "start_index")?.unwrap_or_default();
        if start_index < 0 {
            return Err(Error::InvalidData(format!(
                "UGRID connectivity '{}' start_index must be non-negative, got {start_index}",
                var.name
            )));
        }
        let fill_value = integer_attr_i128(var, "_FillValue")?;

        let transposed = if let Some(entity_dim) = entity_dimension {
            if var.dimensions[0].name == entity_dim {
                false
            } else if var.dimensions[1].name == entity_dim {
                true
            } else {
                return Err(Error::InvalidData(format!(
                    "UGRID connectivity '{}' dimensions [{}, {}] do not include '{entity_dim}'",
                    var.name, var.dimensions[0].name, var.dimensions[1].name
                )));
            }
        } else {
            false
        };

        Ok(Self {
            name: var.name.clone(),
            raw,
            shape,
            start_index,
            fill_value,
            transposed,
        })
    }

    /// Number of mesh entities (rows after accounting for transposition) and max neighbors per row.
    pub fn logical_dims(&self) -> Result<(usize, usize)> {
        let d0 = usize::try_from(self.shape[0])
            .map_err(|_| Error::InvalidData("UGRID connectivity dim 0 exceeds usize".into()))?;
        let d1 = usize::try_from(self.shape[1])
            .map_err(|_| Error::InvalidData("UGRID connectivity dim 1 exceeds usize".into()))?;
        Ok(if self.transposed { (d1, d0) } else { (d0, d1) })
    }

    /// Decode into zero-based `Vec<Vec<Option<u32>>>` in logical `(n_entities, max_nodes)` order.
    ///
    /// `_FillValue` is matched in raw integer space *before* subtracting `start_index`,
    /// and fill entries are recognized anywhere in a row (not only trailing positions).
    pub fn decode_zero_based(&self) -> Result<Vec<Vec<Option<u32>>>> {
        let (n_entities, max_nodes) = self.logical_dims()?;
        let mut rows = Vec::with_capacity(n_entities);
        for entity in 0..n_entities {
            let mut row = Vec::with_capacity(max_nodes);
            for slot in 0..max_nodes {
                row.push(self.decode_entry(entity, slot, max_nodes, n_entities)?);
            }
            rows.push(row);
        }
        Ok(rows)
    }

    /// Decode into a flat row-major `(n_entities, max_nodes, values)` zero-based buffer.
    pub fn decode_zero_based_flat(&self) -> Result<(usize, usize, Vec<Option<u32>>)> {
        let (n_entities, max_nodes) = self.logical_dims()?;
        let mut out = Vec::with_capacity(n_entities.saturating_mul(max_nodes));
        for entity in 0..n_entities {
            for slot in 0..max_nodes {
                out.push(self.decode_entry(entity, slot, max_nodes, n_entities)?);
            }
        }
        Ok((n_entities, max_nodes, out))
    }

    /// Convert to CSR format, omitting fill values regardless of where they appear in a row.
    pub fn to_csr(&self) -> Result<CsrConnectivity> {
        let (n_entities, max_nodes) = self.logical_dims()?;
        let mut row_offsets = Vec::with_capacity(n_entities.saturating_add(1));
        let mut indices = Vec::new();
        row_offsets.push(0);
        for entity in 0..n_entities {
            for slot in 0..max_nodes {
                if let Some(node) = self.decode_entry(entity, slot, max_nodes, n_entities)? {
                    indices.push(node);
                }
            }
            row_offsets.push(indices.len());
        }
        Ok(CsrConnectivity {
            row_offsets,
            indices,
        })
    }

    fn decode_entry(
        &self,
        entity: usize,
        slot: usize,
        max_nodes: usize,
        n_entities: usize,
    ) -> Result<Option<u32>> {
        let flat_idx = if self.transposed {
            slot * n_entities + entity
        } else {
            entity * max_nodes + slot
        };
        let raw_val = self.raw.get_i128(flat_idx).ok_or_else(|| {
            Error::InvalidData(format!(
                "UGRID connectivity '{}' flat index {flat_idx} out of bounds",
                self.name
            ))
        })?;
        // Match _FillValue before subtracting start_index so fill=0 on 1-based meshes maps to None.
        if self.fill_value == Some(raw_val) {
            return Ok(None);
        }
        let zero_based = raw_val.checked_sub(self.start_index).ok_or_else(|| {
            Error::InvalidData(format!(
                "UGRID connectivity '{}' value {raw_val} overflows subtracting start_index {}",
                self.name, self.start_index
            ))
        })?;
        if zero_based < 0 {
            return Err(Error::InvalidData(format!(
                "UGRID connectivity '{}' value {raw_val} is less than start_index {}",
                self.name, self.start_index
            )));
        }
        u32::try_from(zero_based).map(Some).map_err(|_| {
            Error::InvalidData(format!(
                "UGRID connectivity '{}' zero-based index {zero_based} exceeds u32 capacity",
                self.name
            ))
        })
    }
}

fn attr_string(var: &NcVariable, name: &str) -> Option<String> {
    var.attribute(name)
        .and_then(|a| a.value.as_string())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn attr_list(var: &NcVariable, name: &str) -> Vec<String> {
    var.attribute(name)
        .and_then(|a| a.value.as_string())
        .map(|s| split_whitespace_names(&s))
        .unwrap_or_default()
}

/// Discover all UGRID `cf_role = "mesh_topology"` variables in a group.
pub fn discover_ugrid_topologies(group: &NcGroup) -> Result<Vec<UgridTopology>> {
    let mut topologies = Vec::new();
    for var in &group.variables {
        let is_mesh = var
            .attribute("cf_role")
            .and_then(|a| a.value.as_string())
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("mesh_topology"));
        if !is_mesh {
            continue;
        }
        let topo_dim_raw = integer_attr_i128(var, "topology_dimension")?.ok_or_else(|| {
            Error::InvalidData(format!(
                "UGRID mesh topology '{}' missing topology_dimension attribute",
                var.name
            ))
        })?;
        if !(1..=3).contains(&topo_dim_raw) {
            return Err(Error::InvalidData(format!(
                "UGRID mesh topology '{}' has invalid topology_dimension {topo_dim_raw}; expected 1, 2, or 3",
                var.name
            )));
        }
        topologies.push(UgridTopology {
            name: var.name.clone(),
            topology_dimension: topo_dim_raw as u32,
            node_coordinates: attr_list(var, "node_coordinates"),
            edge_coordinates: attr_list(var, "edge_coordinates"),
            face_coordinates: attr_list(var, "face_coordinates"),
            volume_coordinates: attr_list(var, "volume_coordinates"),
            edge_node_connectivity: attr_string(var, "edge_node_connectivity"),
            face_node_connectivity: attr_string(var, "face_node_connectivity"),
            face_face_connectivity: attr_string(var, "face_face_connectivity"),
            face_edge_connectivity: attr_string(var, "face_edge_connectivity"),
            edge_face_connectivity: attr_string(var, "edge_face_connectivity"),
            boundary_node_connectivity: attr_string(var, "boundary_node_connectivity"),
            node_dimension: attr_string(var, "node_dimension"),
            edge_dimension: attr_string(var, "edge_dimension"),
            face_dimension: attr_string(var, "face_dimension"),
            volume_dimension: attr_string(var, "volume_dimension"),
        });
    }
    Ok(topologies)
}

/// Discover data variables associated with a UGRID mesh via `mesh` + `location`.
pub fn discover_ugrid_variables(group: &NcGroup) -> Result<Vec<UgridDataVarRef>> {
    let mut refs = Vec::new();
    for var in &group.variables {
        let Some(mesh_name) = attr_string(var, "mesh") else {
            continue;
        };
        let Some(location_raw) = attr_string(var, "location") else {
            continue;
        };
        refs.push(UgridDataVarRef {
            variable_name: var.name.clone(),
            mesh_name,
            location: UgridLocation::parse(&location_raw)?,
        });
    }
    Ok(refs)
}

/// Read a UGRID connectivity variable preserving its exact integer dtype,
/// `start_index`, and integer `_FillValue`.
pub fn read_ugrid_connectivity(
    file: &NcFile,
    name: &str,
    entity_dimension: Option<&str>,
) -> Result<UgridConnectivity> {
    let var = file.variable(name)?;
    let raw = read_raw_integer_array(file, name)?;
    UgridConnectivity::from_raw(var, raw, entity_dimension)
}

/// SGRID padding mode between a staggered face dimension and its node dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SgridPadding {
    None,
    Low,
    High,
    Both,
}

impl SgridPadding {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "both" => Ok(Self::Both),
            other => Err(Error::InvalidData(format!(
                "unsupported SGRID padding '{other}'; expected none, low, high, or both"
            ))),
        }
    }

    /// Expected `face_dim` length given `node_dim` length under SGRID Conventions.
    pub fn expected_face_len(self, node_len: u64) -> Result<u64> {
        match self {
            Self::None => node_len.checked_sub(1).ok_or_else(|| {
                Error::InvalidData(
                    "SGRID node dimension length must be >= 1 for padding=none".into(),
                )
            }),
            Self::Low | Self::High => Ok(node_len),
            Self::Both => node_len
                .checked_add(1)
                .ok_or_else(|| Error::InvalidData("SGRID dimension length overflow".into())),
        }
    }
}

/// One axis mapping in SGRID `face_dimensions` or `vertical_dimensions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SgridDimensionMapping {
    pub face_dim: String,
    pub node_dim: String,
    pub padding: SgridPadding,
}

/// Parsed SGRID `cf_role = "grid_topology"` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SgridTopology {
    pub name: String,
    pub topology_dimension: u32,
    pub node_dimensions: Vec<String>,
    pub face_dimensions: Vec<SgridDimensionMapping>,
    pub vertical_dimensions: Vec<SgridDimensionMapping>,
    pub node_coordinates: Vec<String>,
    pub face_coordinates: Vec<String>,
    pub edge1_coordinates: Vec<String>,
    pub edge2_coordinates: Vec<String>,
}

/// Parse SGRID dimension-mapping syntax:
/// `"face_dim1: node_dim1 (padding: both) face_dim2: node_dim2 (padding: none)"`.
pub fn parse_sgrid_dimension_mappings(raw: &str) -> Result<Vec<SgridDimensionMapping>> {
    let mut mappings = Vec::new();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(mappings);
    }

    let mut rest = trimmed;
    while !rest.is_empty() {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let Some((face_raw, after_colon)) = rest.split_once(':') else {
            return Err(Error::InvalidData(format!(
                "invalid SGRID dimension mapping '{raw}': missing ':'"
            )));
        };
        let face_dim = face_raw.trim();
        if face_dim.is_empty() {
            return Err(Error::InvalidData(format!(
                "invalid SGRID dimension mapping '{raw}': empty face dimension"
            )));
        }
        let after_colon = after_colon.trim_start();
        let node_end = after_colon
            .find(|c: char| c.is_whitespace() || c == '(')
            .unwrap_or(after_colon.len());
        let node_dim = after_colon[..node_end].trim();
        if node_dim.is_empty() {
            return Err(Error::InvalidData(format!(
                "invalid SGRID dimension mapping '{raw}': empty node dimension"
            )));
        }
        rest = after_colon[node_end..].trim_start();

        let padding = if let Some(after_open) = rest.strip_prefix('(') {
            let Some((inside, after_close)) = after_open.split_once(')') else {
                return Err(Error::InvalidData(format!(
                    "unclosed '(' in SGRID dimension mapping '{raw}'"
                )));
            };
            rest = after_close;
            let pad_val = inside
                .split_once(':')
                .map(|(k, v)| {
                    if k.trim().eq_ignore_ascii_case("padding") {
                        v.trim()
                    } else {
                        inside.trim()
                    }
                })
                .unwrap_or_else(|| inside.trim());
            SgridPadding::parse(pad_val)?
        } else {
            SgridPadding::None
        };

        mappings.push(SgridDimensionMapping {
            face_dim: face_dim.to_string(),
            node_dim: node_dim.to_string(),
            padding,
        });
    }
    Ok(mappings)
}

fn find_dim<'a>(group: &'a NcGroup, name: &str) -> Option<&'a NcDimension> {
    group.dimensions.iter().find(|d| d.name == name)
}

fn validate_sgrid_mappings(
    var_name: &str,
    attr_name: &str,
    mappings: &[SgridDimensionMapping],
    group: &NcGroup,
) -> Result<()> {
    for mapping in mappings {
        let Some(face) = find_dim(group, &mapping.face_dim) else {
            return Err(Error::InvalidData(format!(
                "SGRID topology '{var_name}' {attr_name} references unknown face dimension '{}'",
                mapping.face_dim
            )));
        };
        let Some(node) = find_dim(group, &mapping.node_dim) else {
            return Err(Error::InvalidData(format!(
                "SGRID topology '{var_name}' {attr_name} references unknown node dimension '{}'",
                mapping.node_dim
            )));
        };
        let expected = mapping.padding.expected_face_len(node.size)?;
        if face.size != expected {
            return Err(Error::InvalidData(format!(
                "SGRID topology '{var_name}' dimension length mismatch for '{}: {} (padding: {:?})': face len {} != expected {}",
                mapping.face_dim, mapping.node_dim, mapping.padding, face.size, expected
            )));
        }
    }
    Ok(())
}

/// Discover and validate all SGRID `cf_role = "grid_topology"` variables in a group.
pub fn discover_sgrid_topologies(group: &NcGroup) -> Result<Vec<SgridTopology>> {
    let mut topologies = Vec::new();
    for var in &group.variables {
        let is_sgrid = var
            .attribute("cf_role")
            .and_then(|a| a.value.as_string())
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("grid_topology"));
        if !is_sgrid {
            continue;
        }
        let topo_dim_raw = integer_attr_i128(var, "topology_dimension")?.unwrap_or(2);
        if !(2..=3).contains(&topo_dim_raw) {
            return Err(Error::InvalidData(format!(
                "SGRID topology '{}' has invalid topology_dimension {topo_dim_raw}; expected 2 or 3",
                var.name
            )));
        }
        let face_dimensions = attr_string(var, "face_dimensions")
            .map(|raw| parse_sgrid_dimension_mappings(&raw))
            .transpose()?
            .unwrap_or_default();
        let vertical_dimensions = attr_string(var, "vertical_dimensions")
            .map(|raw| parse_sgrid_dimension_mappings(&raw))
            .transpose()?
            .unwrap_or_default();

        validate_sgrid_mappings(&var.name, "face_dimensions", &face_dimensions, group)?;
        validate_sgrid_mappings(
            &var.name,
            "vertical_dimensions",
            &vertical_dimensions,
            group,
        )?;

        topologies.push(SgridTopology {
            name: var.name.clone(),
            topology_dimension: topo_dim_raw as u32,
            node_dimensions: attr_list(var, "node_dimensions"),
            face_dimensions,
            vertical_dimensions,
            node_coordinates: attr_list(var, "node_coordinates"),
            face_coordinates: attr_list(var, "face_coordinates"),
            edge1_coordinates: attr_list(var, "edge1_coordinates"),
            edge2_coordinates: attr_list(var, "edge2_coordinates"),
        });
    }
    Ok(topologies)
}
