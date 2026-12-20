//! ESM unstructured mesh connectivity adapters (MPAS, ICON, and FVCOM/FESOM)
//! converting vendor 1-based arrays into [`UgridConnectivity`] and [`CsrConnectivity`].

use crate::cf::grids::{CsrConnectivity, UgridConnectivity};
use crate::cf::{read_raw_integer_array, RawIntegerArray};
use crate::error::{Error, Result};
use crate::types::NcVariable;
use crate::NcFile;

const MIN_POLYGON_EDGES: usize = 3;
const TRIANGLE_ARITY: usize = 3;

fn checked_matrix_dims(var: &NcVariable, raw_len: usize, label: &str) -> Result<(usize, usize)> {
    if var.ndim() != 2 {
        return Err(Error::InvalidData(format!(
            "{label} connectivity '{}' must be 2-D, got rank {}",
            var.name,
            var.ndim()
        )));
    }
    let d0 = usize::try_from(var.dimensions[0].size).map_err(|_| {
        Error::InvalidData(format!(
            "{label} connectivity '{}' dim 0 exceeds usize",
            var.name
        ))
    })?;
    let d1 = usize::try_from(var.dimensions[1].size).map_err(|_| {
        Error::InvalidData(format!(
            "{label} connectivity '{}' dim 1 exceeds usize",
            var.name
        ))
    })?;
    let expected = d0.checked_mul(d1).ok_or_else(|| {
        Error::InvalidData(format!(
            "{label} connectivity '{}' shape overflow",
            var.name
        ))
    })?;
    if raw_len != expected {
        return Err(Error::InvalidData(format!(
            "{label} connectivity '{}' has {raw_len} elements, expected {expected}",
            var.name
        )));
    }
    Ok((d0, d1))
}

fn validate_one_based_vertex(
    raw_val: i128,
    vertex_count: Option<usize>,
    label: &str,
    entity: usize,
    slot: usize,
) -> Result<u32> {
    if raw_val < 1 {
        return Err(Error::InvalidData(format!(
            "{label} connectivity entry ({entity}, {slot}) must be 1-based (>= 1), got {raw_val}"
        )));
    }
    let zero_based = raw_val - 1;
    let idx = u32::try_from(zero_based).map_err(|_| {
        Error::InvalidData(format!(
            "{label} connectivity entry ({entity}, {slot}) value {raw_val} exceeds u32 index range"
        ))
    })?;
    if let Some(limit) = vertex_count {
        if (idx as usize) >= limit {
            return Err(Error::InvalidData(format!(
                "{label} connectivity entry ({entity}, {slot}) value {raw_val} exceeds vertex count {limit}"
            )));
        }
    }
    Ok(idx)
}

fn set_raw_zero(raw: &mut RawIntegerArray, index: usize) -> Result<()> {
    macro_rules! assign_zero {
        ($vec:expr) => {{
            let Some(slot) = $vec.get_mut(index) else {
                return Err(Error::InvalidData(format!(
                    "connectivity flat index {index} out of bounds"
                )));
            };
            *slot = 0;
        }};
    }
    match raw {
        RawIntegerArray::I8(v) => assign_zero!(v),
        RawIntegerArray::U8(v) => assign_zero!(v),
        RawIntegerArray::I16(v) => assign_zero!(v),
        RawIntegerArray::U16(v) => assign_zero!(v),
        RawIntegerArray::I32(v) => assign_zero!(v),
        RawIntegerArray::U32(v) => assign_zero!(v),
        RawIntegerArray::I64(v) => assign_zero!(v),
        RawIntegerArray::U64(v) => assign_zero!(v),
    }
    Ok(())
}

fn resolve_entity_transposed(
    var: &NcVariable,
    entity_dimension: Option<&str>,
    default_transposed: bool,
    label: &str,
) -> Result<bool> {
    if let Some(entity_dim) = entity_dimension {
        if var.dimensions[0].name == entity_dim {
            Ok(false)
        } else if var.dimensions[1].name == entity_dim {
            Ok(true)
        } else {
            Err(Error::InvalidData(format!(
                "{label} connectivity '{}' dimensions [{}, {}] do not include '{entity_dim}'",
                var.name, var.dimensions[0].name, var.dimensions[1].name
            )))
        }
    } else {
        Ok(default_transposed)
    }
}

/// Adapt an MPAS `verticesOnCell` / `nEdgesOnCell` pair into a 1-based [`UgridConnectivity`].
///
/// Validates `3 <= nEdgesOnCell[cell] <= maxEdges`, validates every active vertex ID is
/// 1-based (`>= 1`, within `vertex_count` when supplied, and fitting in `u32`), and replaces
/// trailing padded or duplicated slots with fill value `0` so [`UgridConnectivity::to_csr`]
/// trims every cell to its exact edge count.
pub fn mpas_to_ugrid_connectivity(
    vertices_var: &NcVariable,
    mut vertices_raw: RawIntegerArray,
    n_edges_raw: &RawIntegerArray,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<UgridConnectivity> {
    let (d0, d1) = checked_matrix_dims(vertices_var, vertices_raw.len(), "MPAS")?;
    let transposed = resolve_entity_transposed(vertices_var, entity_dimension, false, "MPAS")?;
    let (n_cells, max_edges) = if transposed { (d1, d0) } else { (d0, d1) };

    if n_edges_raw.len() != n_cells {
        return Err(Error::InvalidData(format!(
            "MPAS nEdgesOnCell length {} does not match nCells {n_cells}",
            n_edges_raw.len()
        )));
    }

    for cell in 0..n_cells {
        let arity_raw = n_edges_raw.get_i128(cell).ok_or_else(|| {
            Error::InvalidData(format!("MPAS nEdgesOnCell index {cell} out of bounds"))
        })?;
        let arity = usize::try_from(arity_raw).map_err(|_| {
            Error::InvalidData(format!(
                "MPAS nEdgesOnCell[{cell}] must be a non-negative integer, got {arity_raw}"
            ))
        })?;
        if arity < MIN_POLYGON_EDGES || arity > max_edges {
            return Err(Error::InvalidData(format!(
                "MPAS nEdgesOnCell[{cell}]={arity} out of valid range [{MIN_POLYGON_EDGES}, {max_edges}]"
            )));
        }
        for slot in 0..arity {
            let flat_idx = if transposed {
                slot * n_cells + cell
            } else {
                cell * max_edges + slot
            };
            let v = vertices_raw.get_i128(flat_idx).ok_or_else(|| {
                Error::InvalidData(format!(
                    "MPAS connectivity flat index {flat_idx} out of bounds"
                ))
            })?;
            let _ = validate_one_based_vertex(v, vertex_count, "MPAS", cell, slot)?;
        }
        for slot in arity..max_edges {
            let flat_idx = if transposed {
                slot * n_cells + cell
            } else {
                cell * max_edges + slot
            };
            set_raw_zero(&mut vertices_raw, flat_idx)?;
        }
    }

    Ok(UgridConnectivity {
        name: vertices_var.name.clone(),
        raw: vertices_raw,
        shape: vertices_var.shape(),
        start_index: 1,
        fill_value: Some(0),
        transposed,
    })
}

/// Convert an MPAS `verticesOnCell` / `nEdgesOnCell` pair directly to [`CsrConnectivity`].
pub fn mpas_to_csr(
    vertices_var: &NcVariable,
    vertices_raw: RawIntegerArray,
    n_edges_raw: &RawIntegerArray,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<CsrConnectivity> {
    mpas_to_ugrid_connectivity(
        vertices_var,
        vertices_raw,
        n_edges_raw,
        entity_dimension,
        vertex_count,
    )?
    .to_csr()
}

/// Read MPAS cell-vertex connectivity variables from an [`NcFile`] and adapt to [`UgridConnectivity`].
pub fn mpas_connectivity_from_file(
    file: &NcFile,
    vertices_var_name: &str,
    n_edges_var_name: &str,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<UgridConnectivity> {
    let vertices_var = file.variable(vertices_var_name)?;
    let vertices_raw = read_raw_integer_array(file, vertices_var_name)?;
    let n_edges_raw = read_raw_integer_array(file, n_edges_var_name)?;
    mpas_to_ugrid_connectivity(
        vertices_var,
        vertices_raw,
        &n_edges_raw,
        entity_dimension,
        vertex_count,
    )
}

fn triangular_one_based_to_ugrid(
    var: &NcVariable,
    raw: RawIntegerArray,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
    label: &str,
) -> Result<UgridConnectivity> {
    let (d0, d1) = checked_matrix_dims(var, raw.len(), label)?;
    let default_transposed = d0 == TRIANGLE_ARITY || d1 != TRIANGLE_ARITY;
    let transposed = resolve_entity_transposed(var, entity_dimension, default_transposed, label)?;
    let (n_cells, arity) = if transposed { (d1, d0) } else { (d0, d1) };
    if arity != TRIANGLE_ARITY {
        return Err(Error::InvalidData(format!(
            "{label} connectivity '{}' node axis must have length {TRIANGLE_ARITY}, got {arity}",
            var.name
        )));
    }
    for cell in 0..n_cells {
        for slot in 0..TRIANGLE_ARITY {
            let flat_idx = if transposed {
                slot * n_cells + cell
            } else {
                cell * TRIANGLE_ARITY + slot
            };
            let v = raw.get_i128(flat_idx).ok_or_else(|| {
                Error::InvalidData(format!(
                    "{label} connectivity flat index {flat_idx} out of bounds"
                ))
            })?;
            let _ = validate_one_based_vertex(v, vertex_count, label, cell, slot)?;
        }
    }
    Ok(UgridConnectivity {
        name: var.name.clone(),
        raw,
        shape: var.shape(),
        start_index: 1,
        fill_value: None,
        transposed,
    })
}

/// Adapt an ICON `vertex_of_cell` triangular connectivity array (default transposed `(3, ncells)`)
/// into a validated 1-based [`UgridConnectivity`].
pub fn icon_to_ugrid_connectivity(
    var: &NcVariable,
    raw: RawIntegerArray,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<UgridConnectivity> {
    triangular_one_based_to_ugrid(var, raw, entity_dimension, vertex_count, "ICON")
}

/// Convert an ICON `vertex_of_cell` array directly into [`CsrConnectivity`].
pub fn icon_to_csr(
    var: &NcVariable,
    raw: RawIntegerArray,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<CsrConnectivity> {
    icon_to_ugrid_connectivity(var, raw, entity_dimension, vertex_count)?.to_csr()
}

/// Read an ICON `vertex_of_cell` variable from an [`NcFile`] and adapt to [`UgridConnectivity`].
pub fn icon_connectivity_from_file(
    file: &NcFile,
    var_name: &str,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<UgridConnectivity> {
    let var = file.variable(var_name)?;
    let raw = read_raw_integer_array(file, var_name)?;
    icon_to_ugrid_connectivity(var, raw, entity_dimension, vertex_count)
}

/// Adapt an FVCOM/FESOM `nv` triangular connectivity array (default transposed Fortran `(3, nelem)`)
/// into a validated 1-based [`UgridConnectivity`].
pub fn fvcom_to_ugrid_connectivity(
    var: &NcVariable,
    raw: RawIntegerArray,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<UgridConnectivity> {
    triangular_one_based_to_ugrid(var, raw, entity_dimension, vertex_count, "FVCOM/FESOM")
}

/// Convert an FVCOM/FESOM `nv` array directly into [`CsrConnectivity`].
pub fn fvcom_to_csr(
    var: &NcVariable,
    raw: RawIntegerArray,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<CsrConnectivity> {
    fvcom_to_ugrid_connectivity(var, raw, entity_dimension, vertex_count)?.to_csr()
}

/// Read an FVCOM/FESOM `nv` variable from an [`NcFile`] and adapt to [`UgridConnectivity`].
pub fn fvcom_connectivity_from_file(
    file: &NcFile,
    var_name: &str,
    entity_dimension: Option<&str>,
    vertex_count: Option<usize>,
) -> Result<UgridConnectivity> {
    let var = file.variable(var_name)?;
    let raw = read_raw_integer_array(file, var_name)?;
    fvcom_to_ugrid_connectivity(var, raw, entity_dimension, vertex_count)
}

/// Convert radian coordinates to degrees, rejecting non-finite entries.
pub fn radians_to_degrees(values: &[f64]) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(values.len());
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::InvalidData(format!(
                "radian coordinate at index {idx} must be finite, got {v}"
            )));
        }
        out.push(v.to_degrees());
    }
    Ok(out)
}

/// Convert ICON cell-center longitude/latitude arrays (`clon`, `clat`) from radians to degrees.
///
/// Validates matching lengths, finiteness, and `|clat| <= pi / 2`.
pub fn icon_cell_coords_to_degrees(
    clon_rad: &[f64],
    clat_rad: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    if clon_rad.len() != clat_rad.len() {
        return Err(Error::InvalidData(format!(
            "ICON clon length {} does not match clat length {}",
            clon_rad.len(),
            clat_rad.len()
        )));
    }
    for (idx, &lat) in clat_rad.iter().enumerate() {
        if !lat.is_finite() || lat.abs() > std::f64::consts::FRAC_PI_2 {
            return Err(Error::InvalidData(format!(
                "ICON clat[{idx}]={lat} radians is out of valid range [-pi/2, pi/2]"
            )));
        }
    }
    Ok((radians_to_degrees(clon_rad)?, radians_to_degrees(clat_rad)?))
}
