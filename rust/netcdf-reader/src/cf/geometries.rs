//! CF-1.8+ Simple Geometries (CF §7.5) with flat GeoArrow-compatible storage,
//! single-instance bounding-slice I/O, and pure-Rust OGC WKB & GeoJSON exporters.
//!
//! Supported geometry types: `point`, `line`, and `polygon` (single-part, multi-part,
//! polygons with interior rings/holes, and 2-D XY or 3-D XYZ `node_coordinates`).
//!
//! ## GeoArrow Buffer Mapping
//! [`CfGeometryCollection`] stores contiguous coordinate arrays (`x`, `y`, optional `z`)
//! and monotonic offset vectors (`instance_part_offsets`, `part_node_offsets`,
//! `part_is_hole`) mirroring `geoarrow.point`, `geoarrow.linestring`, `geoarrow.polygon`,
//! and their `multi*` variants so Arrow C Data Interface adapters can wrap them without
//! per-vertex heap allocations.

use crate::error::{Error, Result};
use crate::json::JsonWriter;
use crate::types::{NcGroup, NcSliceInfo, NcSliceInfoElem, NcVariable};
use crate::NcFile;

use super::{
    raw_ints_to_non_negative_usize, read_raw_integer_array, resolve_var_path_in_tree,
    split_whitespace_names, RawIntegerArray,
};

/// CF §7.5 `geometry_type` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfGeometryType {
    Point,
    Line,
    Polygon,
}

impl CfGeometryType {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "point" => Ok(Self::Point),
            "line" => Ok(Self::Line),
            "polygon" => Ok(Self::Polygon),
            other => Err(Error::InvalidData(format!(
                "unsupported CF geometry_type '{other}'; expected point, line, or polygon"
            ))),
        }
    }
}

/// Coordinate dimensionality of `node_coordinates` (2-D XY or 3-D XYZ).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordDim {
    Xy,
    Xyz,
}

/// Discovered CF §7.5 geometry container schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfGeometrySchema {
    pub container_name: String,
    pub geometry_type: CfGeometryType,
    pub node_coordinates: Vec<String>,
    pub node_count: Option<String>,
    pub part_node_count: Option<String>,
    pub interior_ring: Option<String>,
    pub grid_mapping: Option<String>,
}

impl CfGeometrySchema {
    pub fn coord_dim(&self) -> CoordDim {
        if self.node_coordinates.len() == 3 {
            CoordDim::Xyz
        } else {
            CoordDim::Xy
        }
    }

    /// Discover the CF §7.5 geometry schema attached to a data variable via `geometry`.
    pub fn discover_for_variable(
        root: &NcGroup,
        data_var: &NcVariable,
        data_var_path: &str,
    ) -> Result<Option<Self>> {
        let Some(container_name) = data_var
            .attribute("geometry")
            .and_then(|a| a.value.as_string())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        else {
            return Ok(None);
        };
        let (container_path, container) =
            resolve_var_path_in_tree(root, data_var_path, &container_name).ok_or_else(|| {
                Error::InvalidData(format!(
                    "variable '{data_var_path}' references missing geometry container '{container_name}'"
                ))
            })?;
        Self::from_container(root, container, &container_path).map(Some)
    }

    /// Parse and validate a CF §7.5 geometry container variable.
    pub fn from_container(
        root: &NcGroup,
        container: &NcVariable,
        scope_path: &str,
    ) -> Result<Self> {
        let gtype_raw = container
            .attribute("geometry_type")
            .and_then(|a| a.value.as_string())
            .ok_or_else(|| {
                Error::InvalidData(format!(
                    "geometry container '{}' is missing 'geometry_type'",
                    container.name
                ))
            })?;
        let geometry_type = CfGeometryType::parse(&gtype_raw)?;

        let nc_raw = container
            .attribute("node_coordinates")
            .and_then(|a| a.value.as_string())
            .ok_or_else(|| {
                Error::InvalidData(format!(
                    "geometry container '{}' is missing 'node_coordinates'",
                    container.name
                ))
            })?;
        let raw_node_coordinates = split_whitespace_names(&nc_raw);
        if !(2..=3).contains(&raw_node_coordinates.len()) {
            return Err(Error::InvalidData(format!(
                "geometry container '{}' node_coordinates must list 2 or 3 variables, got {}",
                container.name,
                raw_node_coordinates.len()
            )));
        }
        let mut node_coordinates = Vec::with_capacity(raw_node_coordinates.len());
        for name in &raw_node_coordinates {
            let (full_path, _) =
                resolve_var_path_in_tree(root, scope_path, name).ok_or_else(|| {
                    Error::InvalidData(format!(
                        "geometry container '{}' references missing node coordinate '{name}'",
                        container.name
                    ))
                })?;
            node_coordinates.push(full_path);
        }

        let opt_attr = |attr: &str| -> Result<Option<String>> {
            let Some(raw) = container
                .attribute(attr)
                .and_then(|a| a.value.as_string())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            else {
                return Ok(None);
            };
            let (full_path, _) =
                resolve_var_path_in_tree(root, scope_path, &raw).ok_or_else(|| {
                    Error::InvalidData(format!(
                        "geometry container '{}' references missing '{attr}' variable '{raw}'",
                        container.name
                    ))
                })?;
            Ok(Some(full_path))
        };

        let node_count = opt_attr("node_count")?;
        let part_node_count = opt_attr("part_node_count")?;
        let interior_ring = opt_attr("interior_ring")?;
        if interior_ring.is_some() && geometry_type != CfGeometryType::Polygon {
            return Err(Error::InvalidData(format!(
                "geometry container '{}' specifies interior_ring for non-polygon type {:?}",
                container.name, geometry_type
            )));
        }
        if interior_ring.is_some() && part_node_count.is_none() {
            return Err(Error::InvalidData(format!(
                "geometry container '{}' specifies interior_ring without part_node_count",
                container.name
            )));
        }
        let grid_mapping = container
            .attribute("grid_mapping")
            .and_then(|a| a.value.as_string())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        Ok(Self {
            container_name: container.name.clone(),
            geometry_type,
            node_coordinates,
            node_count,
            part_node_count,
            interior_ring,
            grid_mapping,
        })
    }
}

/// Flat GeoArrow-compatible storage for CF §7.5 simple geometries.
#[derive(Debug, Clone, PartialEq)]
pub struct CfGeometryCollection {
    pub geometry_type: CfGeometryType,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Option<Vec<f64>>,
    /// Maps instance `i` to part slice `instance_part_offsets[i]..instance_part_offsets[i + 1]`.
    pub instance_part_offsets: Vec<usize>,
    /// Maps part `p` to vertex slice `part_node_offsets[p]..part_node_offsets[p + 1]`.
    pub part_node_offsets: Vec<usize>,
    /// Per-part hole indicator (`true` = interior ring, `false` = exterior ring).
    pub part_is_hole: Vec<bool>,
    pub grid_mapping: Option<String>,
}

/// Owned view of a single geometry instance extracted from a [`CfGeometryCollection`].
#[derive(Debug, Clone, PartialEq)]
pub struct CfGeometry {
    pub geometry_type: CfGeometryType,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Option<Vec<f64>>,
    pub part_node_offsets: Vec<usize>,
    pub part_is_hole: Vec<bool>,
    pub grid_mapping: Option<String>,
}

fn validate_ring_flags(raw: &RawIntegerArray) -> Result<Vec<bool>> {
    let mut out = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        let v = raw
            .get_i128(i)
            .ok_or_else(|| Error::InvalidData(format!("interior_ring entry {i} out of bounds")))?;
        match v {
            0 => out.push(false),
            1 => out.push(true),
            other => {
                return Err(Error::InvalidData(format!(
                    "interior_ring entry {i} must be 0 or 1, got {other}"
                )));
            }
        }
    }
    Ok(out)
}

fn validate_part_geometry(
    geometry_type: CfGeometryType,
    x: &[f64],
    y: &[f64],
    z: Option<&[f64]>,
    start: usize,
    end: usize,
    part_idx: usize,
) -> Result<()> {
    let len = end.saturating_sub(start);
    match geometry_type {
        CfGeometryType::Point => {
            if len == 0 {
                return Err(Error::InvalidData(format!(
                    "point part {part_idx} has zero vertices"
                )));
            }
        }
        CfGeometryType::Line => {
            if len < 2 {
                return Err(Error::InvalidData(format!(
                    "line part {part_idx} must have at least 2 vertices, got {len}"
                )));
            }
        }
        CfGeometryType::Polygon => {
            if len < 4 {
                return Err(Error::InvalidData(format!(
                    "polygon ring {part_idx} must have at least 4 vertices, got {len}"
                )));
            }
            let last = end - 1;
            let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) =
                (x.get(start), x.get(last), y.get(start), y.get(last))
            else {
                return Err(Error::InvalidData(format!(
                    "polygon ring {part_idx} vertex range {start}..{end} out of bounds for x/y lengths ({}, {})",
                    x.len(),
                    y.len()
                )));
            };
            let closed_xy = x0 == x1 && y0 == y1;
            let closed_z = match z {
                Some(zs) => {
                    let (Some(&z0), Some(&z1)) = (zs.get(start), zs.get(last)) else {
                        return Err(Error::InvalidData(format!(
                            "polygon ring {part_idx} vertex range {start}..{end} out of bounds for z length {}",
                            zs.len()
                        )));
                    };
                    z0 == z1
                }
                None => true,
            };
            if !closed_xy || !closed_z {
                return Err(Error::InvalidData(format!(
                    "polygon ring {part_idx} is not closed (first vertex != last vertex)"
                )));
            }
        }
    }
    Ok(())
}

fn build_offsets(
    geometry_type: CfGeometryType,
    total_nodes: usize,
    node_count: Option<&RawIntegerArray>,
    part_node_count: Option<&RawIntegerArray>,
    interior_ring: Option<&RawIntegerArray>,
) -> Result<(Vec<usize>, Vec<usize>, Vec<bool>)> {
    if interior_ring.is_some() && geometry_type != CfGeometryType::Polygon {
        return Err(Error::InvalidData(
            "interior_ring is only permitted for polygon geometries".into(),
        ));
    }
    if interior_ring.is_some() && part_node_count.is_none() {
        return Err(Error::InvalidData(
            "interior_ring requires part_node_count".into(),
        ));
    }

    let inst_counts = match node_count {
        Some(raw) => raw_ints_to_non_negative_usize(raw, "node_count")?,
        None => {
            if geometry_type != CfGeometryType::Point {
                return Err(Error::InvalidData(format!(
                    "node_count is required for CF {:?} geometries",
                    geometry_type
                )));
            }
            vec![1usize; total_nodes]
        }
    };
    let inst_sum = inst_counts.iter().try_fold(0usize, |acc, &c| {
        acc.checked_add(c)
            .ok_or_else(|| Error::InvalidData("node_count sum overflows usize".into()))
    })?;
    if inst_sum != total_nodes {
        return Err(Error::InvalidData(format!(
            "node_count sum {inst_sum} does not match coordinate count {total_nodes}"
        )));
    }

    let part_counts = match part_node_count {
        Some(raw) => raw_ints_to_non_negative_usize(raw, "part_node_count")?,
        None => inst_counts.clone(),
    };
    let part_sum = part_counts.iter().try_fold(0usize, |acc, &c| {
        acc.checked_add(c)
            .ok_or_else(|| Error::InvalidData("part_node_count sum overflows usize".into()))
    })?;
    if part_sum != total_nodes {
        return Err(Error::InvalidData(format!(
            "part_node_count sum {part_sum} does not match coordinate count {total_nodes}"
        )));
    }

    let is_hole = match interior_ring {
        Some(raw) => {
            let flags = validate_ring_flags(raw)?;
            if flags.len() != part_counts.len() {
                return Err(Error::InvalidData(format!(
                    "interior_ring length {} does not match part_node_count length {}",
                    flags.len(),
                    part_counts.len()
                )));
            }
            flags
        }
        None => vec![false; part_counts.len()],
    };

    let mut instance_part_offsets = Vec::with_capacity(inst_counts.len() + 1);
    let mut part_node_offsets = Vec::with_capacity(part_counts.len() + 1);
    instance_part_offsets.push(0);
    part_node_offsets.push(0);

    let mut part_cursor = 0usize;
    let mut node_cursor = 0usize;
    for (inst_idx, &inst_nodes) in inst_counts.iter().enumerate() {
        let mut remaining = inst_nodes;
        let first_part = part_cursor;
        while remaining > 0 {
            let Some(&pnodes) = part_counts.get(part_cursor) else {
                return Err(Error::InvalidData(format!(
                    "ran out of part_node_count entries while decoding instance {inst_idx}"
                )));
            };
            if pnodes > remaining {
                return Err(Error::InvalidData(format!(
                    "part_node_count {pnodes} at part {part_cursor} exceeds remaining node_count {remaining} for instance {inst_idx}"
                )));
            }
            if part_cursor == first_part && is_hole[part_cursor] {
                return Err(Error::InvalidData(format!(
                    "polygon instance {inst_idx} begins with an interior ring (hole) before any exterior ring"
                )));
            }
            remaining -= pnodes;
            node_cursor += pnodes;
            part_node_offsets.push(node_cursor);
            part_cursor += 1;
        }
        instance_part_offsets.push(part_cursor);
    }
    if part_cursor != part_counts.len() {
        return Err(Error::InvalidData(format!(
            "unconsumed trailing part_node_count entries: used {part_cursor} of {}",
            part_counts.len()
        )));
    }
    Ok((instance_part_offsets, part_node_offsets, is_hole))
}

impl CfGeometryCollection {
    /// Validate and construct a flat CF §7.5 geometry collection from coordinate
    /// vectors and exact integer topology arrays.
    #[expect(
        clippy::too_many_arguments,
        reason = "public CF geometry collection constructor"
    )]
    pub fn from_parts(
        geometry_type: CfGeometryType,
        x: Vec<f64>,
        y: Vec<f64>,
        z: Option<Vec<f64>>,
        node_count: Option<&RawIntegerArray>,
        part_node_count: Option<&RawIntegerArray>,
        interior_ring: Option<&RawIntegerArray>,
        grid_mapping: Option<String>,
    ) -> Result<Self> {
        if x.len() != y.len() || z.as_ref().is_some_and(|zs| zs.len() != x.len()) {
            return Err(Error::InvalidData(
                "node coordinate vectors x, y (and optional z) must have identical lengths".into(),
            ));
        }
        let (instance_part_offsets, part_node_offsets, part_is_hole) = build_offsets(
            geometry_type,
            x.len(),
            node_count,
            part_node_count,
            interior_ring,
        )?;
        for p in 0..part_is_hole.len() {
            validate_part_geometry(
                geometry_type,
                &x,
                &y,
                z.as_deref(),
                part_node_offsets[p],
                part_node_offsets[p + 1],
                p,
            )?;
        }
        Ok(Self {
            geometry_type,
            x,
            y,
            z,
            instance_part_offsets,
            part_node_offsets,
            part_is_hole,
            grid_mapping,
        })
    }

    pub fn len(&self) -> usize {
        self.instance_part_offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn coord_dim(&self) -> CoordDim {
        if self.z.is_some() {
            CoordDim::Xyz
        } else {
            CoordDim::Xy
        }
    }

    /// Extract one geometry instance into an owned [`CfGeometry`].
    pub fn geometry(&self, index: usize) -> Option<CfGeometry> {
        let p0 = *self.instance_part_offsets.get(index)?;
        let p1 = *self.instance_part_offsets.get(index + 1)?;
        let n0 = self.part_node_offsets[p0];
        let n1 = self.part_node_offsets[p1];
        let part_node_offsets = self.part_node_offsets[p0..=p1]
            .iter()
            .map(|&off| off - n0)
            .collect();
        Some(CfGeometry {
            geometry_type: self.geometry_type,
            x: self.x[n0..n1].to_vec(),
            y: self.y[n0..n1].to_vec(),
            z: self.z.as_ref().map(|zs| zs[n0..n1].to_vec()),
            part_node_offsets,
            part_is_hole: self.part_is_hole[p0..p1].to_vec(),
            grid_mapping: self.grid_mapping.clone(),
        })
    }

    /// Export all instances as a GeoJSON `FeatureCollection` using `crate::json::JsonWriter`.
    pub fn to_geojson(&self) -> String {
        let mut w = JsonWriter::new();
        w.raw("{\"type\":\"FeatureCollection\",\"features\":[");
        for i in 0..self.len() {
            if i > 0 {
                w.ch(',');
            }
            w.raw("{\"type\":\"Feature\",\"properties\":{},\"geometry\":");
            if let Some(geom) = self.geometry(i) {
                w.raw(&geom.to_geojson());
            } else {
                w.raw("null");
            }
            w.ch('}');
        }
        w.raw("]}");
        w.into_string()
    }
}

type GeometryTopologyArrays = (
    Option<RawIntegerArray>,
    Option<RawIntegerArray>,
    Option<RawIntegerArray>,
);

fn read_geometry_topology(
    file: &NcFile,
    schema: &CfGeometrySchema,
) -> Result<GeometryTopologyArrays> {
    let read_opt = |name: Option<&str>| name.map(|n| read_raw_integer_array(file, n)).transpose();
    Ok((
        read_opt(schema.node_count.as_deref())?,
        read_opt(schema.part_node_count.as_deref())?,
        read_opt(schema.interior_ring.as_deref())?,
    ))
}

type NodeCoords = (Vec<f64>, Vec<f64>, Option<Vec<f64>>);

fn read_node_coords(
    file: &NcFile,
    schema: &CfGeometrySchema,
    slice: Option<&NcSliceInfo>,
) -> Result<NodeCoords> {
    let read_one = |name: &str| -> Result<Vec<f64>> {
        let arr = match slice {
            Some(sel) => file.read_variable_slice_as_f64(name, sel)?,
            None => file.read_variable_as_f64(name)?,
        };
        Ok(crate::array_to_vec(arr))
    };
    let x = read_one(&schema.node_coordinates[0])?;
    let y = read_one(&schema.node_coordinates[1])?;
    let z = if schema.node_coordinates.len() == 3 {
        Some(read_one(&schema.node_coordinates[2])?)
    } else {
        None
    };
    Ok((x, y, z))
}

/// Read the entire CF §7.5 geometry collection described by `schema`.
pub fn read_geometry_collection(
    file: &NcFile,
    schema: &CfGeometrySchema,
) -> Result<CfGeometryCollection> {
    let (x, y, z) = read_node_coords(file, schema, None)?;
    let (node_count, part_node_count, interior_ring) = read_geometry_topology(file, schema)?;
    CfGeometryCollection::from_parts(
        schema.geometry_type,
        x,
        y,
        z,
        node_count.as_ref(),
        part_node_count.as_ref(),
        interior_ring.as_ref(),
        schema.grid_mapping.clone(),
    )
}

fn validate_node_coord_var(file: &NcFile, name: &str, expected_len: Option<u64>) -> Result<u64> {
    let var = file.variable(name)?;
    if var.ndim() != 1 {
        return Err(Error::InvalidData(format!(
            "geometry node coordinate '{}' must be 1-D, got rank {}",
            var.name,
            var.ndim()
        )));
    }
    let len = var.dimensions[0].size;
    if let Some(expected) = expected_len {
        if len != expected {
            return Err(Error::InvalidData(format!(
                "geometry node coordinate '{}' length {len} does not match expected length {expected}",
                var.name
            )));
        }
    }
    Ok(len)
}

/// Read a single geometry instance via bounding-slice I/O without loading all vertices.
pub fn read_geometry(
    file: &NcFile,
    schema: &CfGeometrySchema,
    instance: usize,
) -> Result<CfGeometry> {
    let x_len = validate_node_coord_var(file, &schema.node_coordinates[0], None)?;
    let _ = validate_node_coord_var(file, &schema.node_coordinates[1], Some(x_len))?;
    if let Some(z_name) = schema.node_coordinates.get(2) {
        let _ = validate_node_coord_var(file, z_name, Some(x_len))?;
    }
    let total_nodes = crate::types::checked_usize_from_u64(x_len, "geometry node count")?;
    let (node_count, part_node_count, interior_ring) = read_geometry_topology(file, schema)?;
    let (inst_offsets, part_offsets, is_hole) = build_offsets(
        schema.geometry_type,
        total_nodes,
        node_count.as_ref(),
        part_node_count.as_ref(),
        interior_ring.as_ref(),
    )?;
    let (Some(&p0), Some(&p1)) = (inst_offsets.get(instance), inst_offsets.get(instance + 1))
    else {
        return Err(Error::InvalidData(format!(
            "geometry instance {instance} out of bounds (count {})",
            inst_offsets.len().saturating_sub(1)
        )));
    };
    let n0 = part_offsets[p0];
    let n1 = part_offsets[p1];
    let slice = NcSliceInfo {
        selections: vec![NcSliceInfoElem::Slice {
            start: n0 as u64,
            end: n1 as u64,
            step: 1,
        }],
    };
    let (x, y, z) = read_node_coords(file, schema, Some(&slice))?;
    if y.len() != x.len() || z.as_ref().is_some_and(|zs| zs.len() != x.len()) {
        return Err(Error::InvalidData(format!(
            "geometry node coordinate lengths mismatch for instance {instance}"
        )));
    }
    let local_offsets: Vec<usize> = part_offsets[p0..=p1].iter().map(|&o| o - n0).collect();
    for p in 0..(p1 - p0) {
        validate_part_geometry(
            schema.geometry_type,
            &x,
            &y,
            z.as_deref(),
            local_offsets[p],
            local_offsets[p + 1],
            p0 + p,
        )?;
    }
    Ok(CfGeometry {
        geometry_type: schema.geometry_type,
        x,
        y,
        z,
        part_node_offsets: local_offsets,
        part_is_hole: is_hole[p0..p1].to_vec(),
        grid_mapping: schema.grid_mapping.clone(),
    })
}

fn signed_area(x: &[f64], y: &[f64]) -> f64 {
    let (Some(&x0), Some(&y0)) = (x.first(), y.first()) else {
        return 0.0;
    };
    let mut sum = 0.0;
    for i in 0..x.len().saturating_sub(1) {
        sum += (x[i] - x0) * (y[i + 1] - y0) - (x[i + 1] - x0) * (y[i] - y0);
    }
    0.5 * sum
}

/// Group flat polygon rings `(exterior, hole...)` preserving exact vertices and
/// orienting exterior rings CCW (area > 0) and holes CW (area < 0).
fn group_polygon_rings(geom: &CfGeometry) -> Vec<Vec<Vec<[f64; 3]>>> {
    let mut polygons: Vec<Vec<Vec<[f64; 3]>>> = Vec::new();
    for p in 0..geom.part_is_hole.len() {
        let s = geom.part_node_offsets[p];
        let e = geom.part_node_offsets[p + 1];
        let want_ccw = !geom.part_is_hole[p];
        let area = signed_area(&geom.x[s..e], &geom.y[s..e]);
        let reverse = (want_ccw && area < 0.0) || (!want_ccw && area > 0.0);
        let mut ring = Vec::with_capacity(e - s);
        for idx in s..e {
            let z = geom.z.as_ref().map_or(0.0, |zs| zs[idx]);
            ring.push([geom.x[idx], geom.y[idx], z]);
        }
        if reverse {
            ring.reverse();
        }
        if !geom.part_is_hole[p] || polygons.is_empty() {
            polygons.push(vec![ring]);
        } else if let Some(last) = polygons.last_mut() {
            last.push(ring);
        }
    }
    polygons
}

fn push_coord_wkb(buf: &mut Vec<u8>, x: f64, y: f64, z: Option<f64>) {
    buf.extend_from_slice(&x.to_le_bytes());
    buf.extend_from_slice(&y.to_le_bytes());
    if let Some(zv) = z {
        buf.extend_from_slice(&zv.to_le_bytes());
    }
}

fn push_coord_json(w: &mut JsonWriter, x: f64, y: f64, z: Option<f64>) {
    w.ch('[');
    w.opt_f64(Some(x));
    w.ch(',');
    w.opt_f64(Some(y));
    if let Some(zv) = z {
        w.ch(',');
        w.opt_f64(Some(zv));
    }
    w.ch(']');
}

fn push_wkb_len(buf: &mut Vec<u8>, len: usize, label: &str) -> Result<()> {
    let count = u32::try_from(len)
        .map_err(|_| Error::InvalidData(format!("WKB {label} count {len} exceeds u32 maximum")))?;
    buf.extend_from_slice(&count.to_le_bytes());
    Ok(())
}

impl CfGeometry {
    /// Encode this geometry instance as little-endian OGC WKB (ISO Z `+1000` for 3-D XYZ).
    pub fn to_wkb(&self) -> Result<Vec<u8>> {
        let has_z = self.z.is_some();
        let z_off = if has_z { 1000u32 } else { 0u32 };
        let mut buf = Vec::new();
        let header = |buf: &mut Vec<u8>, code: u32| {
            buf.push(1u8); // NDR little-endian
            buf.extend_from_slice(&(code + z_off).to_le_bytes());
        };
        let write_ring = |buf: &mut Vec<u8>, ring: &[[f64; 3]]| -> Result<()> {
            push_wkb_len(buf, ring.len(), "ring vertex")?;
            for pt in ring {
                push_coord_wkb(buf, pt[0], pt[1], has_z.then_some(pt[2]));
            }
            Ok(())
        };
        match self.geometry_type {
            CfGeometryType::Point => {
                if self.x.len() == 1 {
                    header(&mut buf, 1);
                    push_coord_wkb(
                        &mut buf,
                        self.x[0],
                        self.y[0],
                        self.z.as_ref().map(|z| z[0]),
                    );
                } else {
                    header(&mut buf, 4);
                    push_wkb_len(&mut buf, self.x.len(), "multipoint")?;
                    for i in 0..self.x.len() {
                        header(&mut buf, 1);
                        push_coord_wkb(
                            &mut buf,
                            self.x[i],
                            self.y[i],
                            self.z.as_ref().map(|z| z[i]),
                        );
                    }
                }
            }
            CfGeometryType::Line => {
                let nparts = self.part_node_offsets.len().saturating_sub(1);
                if nparts == 1 {
                    header(&mut buf, 2);
                    let n = self.x.len();
                    push_wkb_len(&mut buf, n, "linestring vertex")?;
                    for i in 0..n {
                        push_coord_wkb(
                            &mut buf,
                            self.x[i],
                            self.y[i],
                            self.z.as_ref().map(|z| z[i]),
                        );
                    }
                } else {
                    header(&mut buf, 5);
                    push_wkb_len(&mut buf, nparts, "multilinestring part")?;
                    for p in 0..nparts {
                        let s = self.part_node_offsets[p];
                        let e = self.part_node_offsets[p + 1];
                        header(&mut buf, 2);
                        push_wkb_len(&mut buf, e - s, "linestring part vertex")?;
                        for i in s..e {
                            push_coord_wkb(
                                &mut buf,
                                self.x[i],
                                self.y[i],
                                self.z.as_ref().map(|z| z[i]),
                            );
                        }
                    }
                }
            }
            CfGeometryType::Polygon => {
                let polygons = group_polygon_rings(self);
                if polygons.len() == 1 {
                    header(&mut buf, 3);
                    push_wkb_len(&mut buf, polygons[0].len(), "polygon ring")?;
                    for ring in &polygons[0] {
                        write_ring(&mut buf, ring)?;
                    }
                } else {
                    header(&mut buf, 6);
                    push_wkb_len(&mut buf, polygons.len(), "multipolygon")?;
                    for poly in &polygons {
                        header(&mut buf, 3);
                        push_wkb_len(&mut buf, poly.len(), "polygon ring")?;
                        for ring in poly {
                            write_ring(&mut buf, ring)?;
                        }
                    }
                }
            }
        }
        Ok(buf)
    }

    /// Encode this geometry instance as a GeoJSON Geometry object string.
    pub fn to_geojson(&self) -> String {
        let mut w = JsonWriter::new();
        let has_z = self.z.is_some();
        match self.geometry_type {
            CfGeometryType::Point => {
                if self.x.len() == 1 {
                    w.raw("{\"type\":\"Point\",\"coordinates\":");
                    push_coord_json(&mut w, self.x[0], self.y[0], self.z.as_ref().map(|z| z[0]));
                    w.ch('}');
                } else {
                    w.raw("{\"type\":\"MultiPoint\",\"coordinates\":[");
                    for i in 0..self.x.len() {
                        if i > 0 {
                            w.ch(',');
                        }
                        push_coord_json(
                            &mut w,
                            self.x[i],
                            self.y[i],
                            self.z.as_ref().map(|z| z[i]),
                        );
                    }
                    w.raw("]}");
                }
            }
            CfGeometryType::Line => {
                let nparts = self.part_node_offsets.len().saturating_sub(1);
                if nparts == 1 {
                    w.raw("{\"type\":\"LineString\",\"coordinates\":[");
                    for i in 0..self.x.len() {
                        if i > 0 {
                            w.ch(',');
                        }
                        push_coord_json(
                            &mut w,
                            self.x[i],
                            self.y[i],
                            self.z.as_ref().map(|z| z[i]),
                        );
                    }
                    w.raw("]}");
                } else {
                    w.raw("{\"type\":\"MultiLineString\",\"coordinates\":[");
                    for p in 0..nparts {
                        if p > 0 {
                            w.ch(',');
                        }
                        w.ch('[');
                        let s = self.part_node_offsets[p];
                        let e = self.part_node_offsets[p + 1];
                        for i in s..e {
                            if i > s {
                                w.ch(',');
                            }
                            push_coord_json(
                                &mut w,
                                self.x[i],
                                self.y[i],
                                self.z.as_ref().map(|z| z[i]),
                            );
                        }
                        w.ch(']');
                    }
                    w.raw("]}");
                }
            }
            CfGeometryType::Polygon => {
                let polygons = group_polygon_rings(self);
                let write_poly = |w: &mut JsonWriter, poly: &[Vec<[f64; 3]>]| {
                    w.ch('[');
                    for (ri, ring) in poly.iter().enumerate() {
                        if ri > 0 {
                            w.ch(',');
                        }
                        w.ch('[');
                        for (pi, pt) in ring.iter().enumerate() {
                            if pi > 0 {
                                w.ch(',');
                            }
                            push_coord_json(w, pt[0], pt[1], has_z.then_some(pt[2]));
                        }
                        w.ch(']');
                    }
                    w.ch(']');
                };
                if polygons.len() == 1 {
                    w.raw("{\"type\":\"Polygon\",\"coordinates\":");
                    write_poly(&mut w, &polygons[0]);
                    w.ch('}');
                } else {
                    w.raw("{\"type\":\"MultiPolygon\",\"coordinates\":[");
                    for (pi, poly) in polygons.iter().enumerate() {
                        if pi > 0 {
                            w.ch(',');
                        }
                        write_poly(&mut w, poly);
                    }
                    w.raw("]}");
                }
            }
        }
        w.into_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_polygon_with_hole_and_z_to_wkb_and_geojson() {
        // Exterior square (given CW to verify CCW orientation normalization) + interior hole (given CCW -> CW).
        let x = vec![0.0, 0.0, 10.0, 10.0, 0.0, 2.0, 8.0, 8.0, 2.0, 2.0];
        let y = vec![0.0, 10.0, 10.0, 0.0, 0.0, 2.0, 2.0, 8.0, 8.0, 2.0];
        let z = vec![1.0; 10];
        let node_count = RawIntegerArray::I32(vec![10]);
        let part_count = RawIntegerArray::I32(vec![5, 5]);
        let interior = RawIntegerArray::I8(vec![0, 1]);

        let coll = CfGeometryCollection::from_parts(
            CfGeometryType::Polygon,
            x,
            y,
            Some(z),
            Some(&node_count),
            Some(&part_count),
            Some(&interior),
            None,
        )
        .unwrap();
        assert_eq!(coll.len(), 1);
        let geom = coll.geometry(0).unwrap();
        let wkb = geom.to_wkb().unwrap();
        // Little-endian PolygonZ (1003), 2 rings, 5 points each, 3*8 bytes per point.
        assert_eq!(wkb[0], 1);
        assert_eq!(u32::from_le_bytes(wkb[1..5].try_into().unwrap()), 1003);
        assert_eq!(u32::from_le_bytes(wkb[5..9].try_into().unwrap()), 2);
        assert_eq!(wkb.len(), 1 + 4 + 4 + 2 * (4 + 5 * 24));

        let gj = geom.to_geojson();
        assert!(gj.contains("\"type\":\"Polygon\""));
        assert!(gj.contains("[0,0,1]"));
        let fc = coll.to_geojson();
        assert!(fc.contains("\"type\":\"FeatureCollection\""));
    }

    #[test]
    fn encodes_point_and_multiline_geometries() {
        let pts = CfGeometryCollection::from_parts(
            CfGeometryType::Point,
            vec![1.5, 2.5],
            vec![3.5, 4.5],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(pts.len(), 2);
        let wkb = pts.geometry(1).unwrap().to_wkb().unwrap();
        assert_eq!(u32::from_le_bytes(wkb[1..5].try_into().unwrap()), 1);
        assert_eq!(f64::from_le_bytes(wkb[5..13].try_into().unwrap()), 2.5);

        let lines = CfGeometryCollection::from_parts(
            CfGeometryType::Line,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.0, 1.0, 0.0, 1.0],
            None,
            Some(&RawIntegerArray::I32(vec![4])),
            Some(&RawIntegerArray::I32(vec![2, 2])),
            None,
            None,
        )
        .unwrap();
        let lwkb = lines.geometry(0).unwrap().to_wkb().unwrap();
        assert_eq!(u32::from_le_bytes(lwkb[1..5].try_into().unwrap()), 5);
        assert!(lines
            .geometry(0)
            .unwrap()
            .to_geojson()
            .contains("MultiLineString"));
    }

    #[test]
    fn rejects_malformed_counts_holes_and_unclosed_rings() {
        // Count sum mismatch.
        assert!(CfGeometryCollection::from_parts(
            CfGeometryType::Line,
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            None,
            Some(&RawIntegerArray::I32(vec![3])),
            None,
            None,
            None,
        )
        .is_err());

        // Hole before exterior ring.
        assert!(CfGeometryCollection::from_parts(
            CfGeometryType::Polygon,
            vec![0.0, 1.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            None,
            Some(&RawIntegerArray::I32(vec![4])),
            Some(&RawIntegerArray::I32(vec![4])),
            Some(&RawIntegerArray::I8(vec![1])),
            None,
        )
        .is_err());

        // Unclosed polygon ring.
        assert!(CfGeometryCollection::from_parts(
            CfGeometryType::Polygon,
            vec![0.0, 1.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0, 1.0],
            None,
            Some(&RawIntegerArray::I32(vec![4])),
            None,
            None,
            None,
        )
        .is_err());

        // Invalid interior_ring value (2).
        assert!(CfGeometryCollection::from_parts(
            CfGeometryType::Polygon,
            vec![0.0, 1.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            None,
            Some(&RawIntegerArray::I32(vec![4])),
            Some(&RawIntegerArray::I32(vec![4])),
            Some(&RawIntegerArray::I8(vec![2])),
            None,
        )
        .is_err());

        // Negative count.
        assert!(CfGeometryCollection::from_parts(
            CfGeometryType::Line,
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            None,
            Some(&RawIntegerArray::I32(vec![-1, 3])),
            None,
            None,
            None,
        )
        .is_err());
    }

    #[test]
    fn preserves_subgroup_paths_and_shifted_signed_area() {
        let make = |name: &str, attrs: Vec<crate::types::NcAttribute>| NcVariable {
            name: name.into(),
            dimensions: vec![],
            dtype: crate::types::NcType::Double,
            attributes: attrs,
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let str_attr = |k: &str, v: &str| crate::types::NcAttribute {
            name: k.into(),
            value: crate::types::NcAttrValue::Chars(v.into()),
        };
        let container = make(
            "geom",
            vec![
                str_attr("geometry_type", "polygon"),
                str_attr("node_coordinates", "x y"),
                str_attr("node_count", "nc"),
            ],
        );
        let sub = crate::types::NcGroup {
            name: "sub".into(),
            dimensions: vec![],
            variables: vec![
                container.clone(),
                make("x", vec![]),
                make("y", vec![]),
                make("nc", vec![]),
            ],
            attributes: vec![],
            groups: vec![],
        };
        // Decoy root variables with identical names must NOT shadow subgroup variables.
        let root = crate::types::NcGroup {
            name: "/".into(),
            dimensions: vec![],
            variables: vec![make("x", vec![]), make("y", vec![]), make("nc", vec![])],
            attributes: vec![],
            groups: vec![sub],
        };
        let schema = CfGeometrySchema::from_container(&root, &container, "sub/basin").unwrap();
        assert_eq!(schema.node_coordinates, vec!["sub/x", "sub/y"]);
        assert_eq!(schema.node_count.as_deref(), Some("sub/nc"));

        // Large UTM-scale coordinates where unshifted shoelace would cancel heavily.
        let ox = 5e8;
        let oy = 5e9;
        let area = signed_area(
            &[ox, ox + 10.0, ox + 10.0, ox, ox],
            &[oy, oy, oy + 10.0, oy + 10.0, oy],
        );
        assert!((area - 100.0).abs() < 1e-12);
    }

    #[test]
    fn read_geometry_rejects_mismatched_y_and_z_coordinates() {
        let mut bytes = Vec::new();
        // Minimal CDF-1 file with x(5), y(3), and z(2, 2).
        bytes.extend_from_slice(b"CDF\x01");
        bytes.extend_from_slice(&0u32.to_be_bytes()); // numrecs
                                                      // Dimensions (tag 10 = NC_DIMENSION)
        bytes.extend_from_slice(&10u32.to_be_bytes());
        bytes.extend_from_slice(&3u32.to_be_bytes());
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u32).to_be_bytes());
            buf.extend_from_slice(s.as_bytes());
            let pad = (4 - (s.len() % 4)) % 4;
            buf.resize(buf.len() + pad, 0);
        };
        write_str(&mut bytes, "dx");
        bytes.extend_from_slice(&5u32.to_be_bytes());
        write_str(&mut bytes, "dy");
        bytes.extend_from_slice(&3u32.to_be_bytes());
        write_str(&mut bytes, "dz");
        bytes.extend_from_slice(&2u32.to_be_bytes());
        // Global attrs: absent
        bytes.extend_from_slice(&0u64.to_be_bytes());
        // Variables (tag 11 = NC_VARIABLE)
        bytes.extend_from_slice(&11u32.to_be_bytes());
        bytes.extend_from_slice(&3u32.to_be_bytes());
        let mut data_off = 0u32;
        let header_placeholder_x: usize;
        let header_placeholder_y: usize;
        let header_placeholder_z: usize;
        write_str(&mut bytes, "x");
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&0u32.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.extend_from_slice(&6u32.to_be_bytes()); // NC_DOUBLE
        bytes.extend_from_slice(&40u32.to_be_bytes());
        header_placeholder_x = bytes.len();
        bytes.extend_from_slice(&data_off.to_be_bytes());
        data_off += 40;

        write_str(&mut bytes, "y");
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.extend_from_slice(&6u32.to_be_bytes());
        bytes.extend_from_slice(&24u32.to_be_bytes());
        header_placeholder_y = bytes.len();
        bytes.extend_from_slice(&data_off.to_be_bytes());
        data_off += 24;

        write_str(&mut bytes, "z");
        bytes.extend_from_slice(&2u32.to_be_bytes());
        bytes.extend_from_slice(&2u32.to_be_bytes());
        bytes.extend_from_slice(&2u32.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.extend_from_slice(&6u32.to_be_bytes());
        bytes.extend_from_slice(&32u32.to_be_bytes());
        header_placeholder_z = bytes.len();
        bytes.extend_from_slice(&data_off.to_be_bytes());

        let base = bytes.len() as u32;
        bytes[header_placeholder_x..header_placeholder_x + 4].copy_from_slice(&base.to_be_bytes());
        bytes[header_placeholder_y..header_placeholder_y + 4]
            .copy_from_slice(&(base + 40).to_be_bytes());
        bytes[header_placeholder_z..header_placeholder_z + 4]
            .copy_from_slice(&(base + 64).to_be_bytes());
        bytes.resize(bytes.len() + 96, 0);

        let file = NcFile::from_bytes(&bytes).unwrap();
        let bad_len = CfGeometrySchema {
            container_name: "g".into(),
            geometry_type: CfGeometryType::Polygon,
            node_coordinates: vec!["x".into(), "y".into()],
            node_count: None,
            part_node_count: None,
            interior_ring: None,
            grid_mapping: None,
        };
        assert!(read_geometry(&file, &bad_len, 0).is_err());

        let bad_rank = CfGeometrySchema {
            container_name: "g".into(),
            geometry_type: CfGeometryType::Polygon,
            node_coordinates: vec!["x".into(), "x".into(), "z".into()],
            node_count: None,
            part_node_count: None,
            interior_ring: None,
            grid_mapping: None,
        };
        assert!(read_geometry(&file, &bad_rank, 0).is_err());
    }
}
