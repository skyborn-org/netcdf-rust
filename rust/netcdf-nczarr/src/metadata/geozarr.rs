//! GeoZarr modular convention tracking (`zarr_conventions`, `proj:`, `spatial:`,
//! and `multiscales`) for Zarr v2/v3 and NCZarr datasets.
//!
//! Zero `unsafe` code; reuses `serde_json` already used across `netcdf-nczarr`.

use std::collections::{BTreeMap, BTreeSet};

use netcdf_core::NcAttribute;
use serde_json::{json, Map, Value};

use crate::error::{Error, Result};
use crate::metadata::ArrayMetadata;

/// Official Zarr Convention UUID for the `proj:` CRS convention.
pub const GEOZARR_PROJ_UUID: &str = "f17cb550-5864-4468-aeb7-f3180cfb622f";
/// Official Zarr Convention UUID for the `spatial:` transform convention.
pub const GEOZARR_SPATIAL_UUID: &str = "689b58e2-cf7b-45e0-9fff-9cfc0883d6b4";
/// Official Zarr Convention UUID for the `multiscales` pyramid convention.
pub const GEOZARR_MULTISCALES_UUID: &str = "d35379db-88df-4056-af3a-620245f8e347";

/// One registered entry inside the `zarr_conventions` metadata array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZarrConventionEntry {
    pub uuid: Option<String>,
    pub schema_url: Option<String>,
    pub spec_url: Option<String>,
    pub name: Option<String>,
    pub description: Option<String>,
}

/// Geospatial CRS metadata extracted from the `proj:` convention namespace.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjMetadata {
    pub code: Option<String>,
    pub wkt2: Option<String>,
    pub projjson: Option<Value>,
}

/// Spatial transform and footprint metadata from the `spatial:` namespace.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialMetadata {
    pub dimensions: Option<Vec<String>>,
    pub transform: Option<[f64; 6]>,
    pub bbox: Option<Vec<f64>>,
    pub shape: Option<Vec<u64>>,
    pub registration: Option<String>,
}

/// Optional scale/translation transform on a multiscale pyramid level.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiscaleTransform {
    pub scale: Option<Vec<f64>>,
    pub translation: Option<Vec<f64>>,
}

/// One asset entry inside `multiscales.layout`.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiscaleLayoutEntry {
    pub asset: String,
    pub derived_from: Option<String>,
    pub transform: Option<MultiscaleTransform>,
}

/// Multi-resolution pyramid metadata extracted from `multiscales`.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiscalesMetadata {
    pub layout: Vec<MultiscaleLayoutEntry>,
    pub resampling_method: Option<String>,
}

/// Validation diagnostic produced by [`GeoZarrMetadata::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeoZarrDiagnostic {
    pub code: &'static str,
    pub message: String,
}

/// Combined GeoZarr metadata extracted from Zarr group/array attributes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GeoZarrMetadata {
    pub conventions: Vec<ZarrConventionEntry>,
    pub proj: Option<ProjMetadata>,
    pub spatial: Option<SpatialMetadata>,
    pub multiscales: Option<MultiscalesMetadata>,
}

impl GeoZarrMetadata {
    /// Extract GeoZarr convention metadata from raw JSON attribute maps.
    ///
    /// Returns `Ok(None)` when none of `zarr_conventions`, `proj:*`, `spatial:*`,
    /// or `multiscales` attributes are present.
    pub fn from_json_attrs(attrs: &BTreeMap<String, Value>) -> Result<Option<Self>> {
        let conventions = match attrs.get("zarr_conventions") {
            Some(v) => parse_conventions(v)?,
            None => Vec::new(),
        };
        let proj = parse_proj(attrs)?;
        let spatial = parse_spatial(attrs)?;
        let multiscales = match attrs.get("multiscales") {
            Some(v) => Some(parse_multiscales(v)?),
            None => None,
        };
        if conventions.is_empty() && proj.is_none() && spatial.is_none() && multiscales.is_none() {
            return Ok(None);
        }
        Ok(Some(Self {
            conventions,
            proj,
            spatial,
            multiscales,
        }))
    }

    /// Extract GeoZarr convention metadata directly from an [`ArrayMetadata`].
    pub fn from_array_metadata(arr: &ArrayMetadata) -> Result<Option<Self>> {
        Self::from_json_attrs(&arr.raw_attributes)
    }

    /// Extract GeoZarr convention metadata from NetCDF-style attributes
    /// (decoding JSON-serialized `zarr_conventions`, `proj:projjson`, and
    /// `multiscales` payloads when stored as string attributes).
    pub fn from_nc_attributes(attrs: &[NcAttribute]) -> Result<Option<Self>> {
        let mut map = BTreeMap::new();
        for attr in attrs {
            if !is_geozarr_key(&attr.name) {
                continue;
            }
            let (val, _dtype_tag) = crate::dtype::nc_attr_to_json(&attr.value);
            let parsed = if matches!(
                attr.name.as_str(),
                "zarr_conventions" | "proj:projjson" | "multiscales"
            ) {
                match val.as_str() {
                    Some(text) => serde_json::from_str::<Value>(text).map_err(|e| {
                        Error::InvalidMetadata(format!(
                            "malformed JSON in GeoZarr attribute '{}': {e}",
                            attr.name
                        ))
                    })?,
                    None => val,
                }
            } else {
                val
            };
            map.insert(attr.name.clone(), parsed);
        }
        Self::from_json_attrs(&map)
    }

    /// True when `zarr_conventions` registers the `proj:` UUID or `proj:*` is present.
    pub fn has_proj_convention(&self) -> bool {
        self.proj.is_some() || self.has_convention_uuid(GEOZARR_PROJ_UUID)
    }

    /// True when `zarr_conventions` registers the `spatial:` UUID or `spatial:*` is present.
    pub fn has_spatial_convention(&self) -> bool {
        self.spatial.is_some() || self.has_convention_uuid(GEOZARR_SPATIAL_UUID)
    }

    /// True when `zarr_conventions` registers the `multiscales` UUID or `multiscales` is present.
    pub fn has_multiscales_convention(&self) -> bool {
        self.multiscales.is_some() || self.has_convention_uuid(GEOZARR_MULTISCALES_UUID)
    }

    fn has_convention_uuid(&self, uuid: &str) -> bool {
        self.conventions.iter().any(|c| {
            c.uuid
                .as_deref()
                .is_some_and(|u| u.eq_ignore_ascii_case(uuid))
        })
    }

    /// Validate internal consistency of registered conventions, CRS fields,
    /// spatial transforms/bounds, and multiscale layout entries.
    pub fn validate(&self) -> Vec<GeoZarrDiagnostic> {
        let mut diags = Vec::new();
        if self.has_convention_uuid(GEOZARR_PROJ_UUID) && self.proj.is_none() {
            diags.push(GeoZarrDiagnostic {
                code: "GEOZARR-PROJ-001",
                message: "zarr_conventions declares proj: UUID without any proj:* metadata".into(),
            });
        }
        if let Some(proj) = &self.proj {
            if proj.code.is_none() && proj.wkt2.is_none() && proj.projjson.is_none() {
                diags.push(GeoZarrDiagnostic {
                    code: "GEOZARR-PROJ-002",
                    message: "proj: metadata must define at least one of proj:code, proj:wkt2, or proj:projjson".into(),
                });
            }
            if let Some(code) = &proj.code {
                let valid = code
                    .split_once(':')
                    .is_some_and(|(auth, num)| !auth.trim().is_empty() && !num.trim().is_empty());
                if !valid {
                    diags.push(GeoZarrDiagnostic {
                        code: "GEOZARR-PROJ-003",
                        message: format!("invalid proj:code '{code}'; expected 'AUTHORITY:CODE'"),
                    });
                }
            }
        }
        if self.has_convention_uuid(GEOZARR_SPATIAL_UUID) && self.spatial.is_none() {
            diags.push(GeoZarrDiagnostic {
                code: "GEOZARR-SPATIAL-001",
                message: "zarr_conventions declares spatial: UUID without any spatial:* metadata"
                    .into(),
            });
        }
        if let Some(sp) = &self.spatial {
            if let Some(tr) = sp.transform {
                if tr.iter().any(|v| !v.is_finite()) {
                    diags.push(GeoZarrDiagnostic {
                        code: "GEOZARR-SPATIAL-002",
                        message: "spatial:transform entries must all be finite numbers".into(),
                    });
                }
            }
            if let Some(bbox) = &sp.bbox {
                if !matches!(bbox.len(), 4 | 6) {
                    diags.push(GeoZarrDiagnostic {
                        code: "GEOZARR-SPATIAL-003",
                        message: format!(
                            "spatial:bbox must have length 4 or 6, got {}",
                            bbox.len()
                        ),
                    });
                } else if bbox.iter().any(|v| !v.is_finite()) {
                    diags.push(GeoZarrDiagnostic {
                        code: "GEOZARR-SPATIAL-003",
                        message: "spatial:bbox entries must all be finite numbers".into(),
                    });
                } else {
                    let is_geographic_crs = self
                        .proj
                        .as_ref()
                        .and_then(|p| p.code.as_deref())
                        .is_some_and(|code| {
                            let norm = code.trim().to_ascii_uppercase();
                            matches!(
                                norm.as_str(),
                                "EPSG:4326"
                                    | "EPSG:4979"
                                    | "OGC:CRS84"
                                    | "URN:OGC:DEF:CRS:OGC:1.3:CRS84"
                            )
                        });
                    let half = bbox.len() / 2;
                    for i in 0..half {
                        let antimeridian_lon = i == 0
                            && is_geographic_crs
                            && (-180.0..=180.0).contains(&bbox[0])
                            && (-180.0..=180.0).contains(&bbox[half]);
                        if bbox[i] > bbox[i + half] && !antimeridian_lon {
                            diags.push(GeoZarrDiagnostic {
                                code: "GEOZARR-SPATIAL-003",
                                message: format!(
                                    "spatial:bbox axis {i} is inverted ({} > {})",
                                    bbox[i],
                                    bbox[i + half]
                                ),
                            });
                        }
                    }
                }
            }
            if let Some(dims) = &sp.dimensions {
                if dims.is_empty() || dims.iter().any(|d| d.trim().is_empty()) {
                    diags.push(GeoZarrDiagnostic {
                        code: "GEOZARR-SPATIAL-004",
                        message: "spatial:dimensions must contain non-empty axis names".into(),
                    });
                }
            }
            if let Some(shape) = &sp.shape {
                if shape.is_empty() || shape.contains(&0) {
                    diags.push(GeoZarrDiagnostic {
                        code: "GEOZARR-SPATIAL-005",
                        message: "spatial:shape must be non-empty with strictly positive extents"
                            .into(),
                    });
                }
            }
        }
        if self.has_convention_uuid(GEOZARR_MULTISCALES_UUID) && self.multiscales.is_none() {
            diags.push(GeoZarrDiagnostic {
                code: "GEOZARR-MULTI-001",
                message: "zarr_conventions declares multiscales UUID without multiscales metadata"
                    .into(),
            });
        }
        if let Some(ms) = &self.multiscales {
            if ms.layout.is_empty() {
                diags.push(GeoZarrDiagnostic {
                    code: "GEOZARR-MULTI-002",
                    message: "multiscales.layout must contain at least one asset entry".into(),
                });
            }
            let mut seen = BTreeSet::new();
            for entry in &ms.layout {
                if entry.asset.trim().is_empty() {
                    diags.push(GeoZarrDiagnostic {
                        code: "GEOZARR-MULTI-002",
                        message: "multiscales.layout asset name must not be empty".into(),
                    });
                } else if !seen.insert(entry.asset.as_str()) {
                    diags.push(GeoZarrDiagnostic {
                        code: "GEOZARR-MULTI-002",
                        message: format!(
                            "multiscales.layout contains duplicate asset '{}'",
                            entry.asset
                        ),
                    });
                }
            }
            for entry in &ms.layout {
                if let Some(parent) = &entry.derived_from {
                    if parent == &entry.asset {
                        diags.push(GeoZarrDiagnostic {
                            code: "GEOZARR-MULTI-003",
                            message: format!(
                                "multiscales.layout asset '{}' cannot derive from itself",
                                entry.asset
                            ),
                        });
                    } else if !seen.contains(parent.as_str()) {
                        diags.push(GeoZarrDiagnostic {
                            code: "GEOZARR-MULTI-003",
                            message: format!(
                                "multiscales.layout asset '{}' derived_from unknown asset '{parent}'",
                                entry.asset
                            ),
                        });
                    }
                }
            }
        }
        diags
    }

    /// Serialize this GeoZarr metadata block back into JSON attributes.
    pub fn to_json_attrs(&self) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        if !self.conventions.is_empty() {
            let items: Vec<Value> = self
                .conventions
                .iter()
                .map(|c| {
                    let mut m = Map::new();
                    if let Some(v) = &c.uuid {
                        m.insert("uuid".into(), Value::String(v.clone()));
                    }
                    if let Some(v) = &c.schema_url {
                        m.insert("schema_url".into(), Value::String(v.clone()));
                    }
                    if let Some(v) = &c.spec_url {
                        m.insert("spec_url".into(), Value::String(v.clone()));
                    }
                    if let Some(v) = &c.name {
                        m.insert("name".into(), Value::String(v.clone()));
                    }
                    if let Some(v) = &c.description {
                        m.insert("description".into(), Value::String(v.clone()));
                    }
                    Value::Object(m)
                })
                .collect();
            out.insert("zarr_conventions".into(), Value::Array(items));
        }
        if let Some(proj) = &self.proj {
            if let Some(code) = &proj.code {
                out.insert("proj:code".into(), Value::String(code.clone()));
            }
            if let Some(wkt2) = &proj.wkt2 {
                out.insert("proj:wkt2".into(), Value::String(wkt2.clone()));
            }
            if let Some(pj) = &proj.projjson {
                out.insert("proj:projjson".into(), pj.clone());
            }
        }
        if let Some(sp) = &self.spatial {
            if let Some(dims) = &sp.dimensions {
                out.insert("spatial:dimensions".into(), json!(dims));
            }
            if let Some(tr) = sp.transform {
                out.insert("spatial:transform".into(), json!(tr));
            }
            if let Some(bbox) = &sp.bbox {
                out.insert("spatial:bbox".into(), json!(bbox));
            }
            if let Some(shape) = &sp.shape {
                out.insert("spatial:shape".into(), json!(shape));
            }
            if let Some(reg) = &sp.registration {
                out.insert("spatial:registration".into(), Value::String(reg.clone()));
            }
        }
        if let Some(ms) = &self.multiscales {
            let mut m = Map::new();
            let layout: Vec<Value> = ms
                .layout
                .iter()
                .map(|entry| {
                    let mut em = Map::new();
                    em.insert("asset".into(), Value::String(entry.asset.clone()));
                    if let Some(df) = &entry.derived_from {
                        em.insert("derived_from".into(), Value::String(df.clone()));
                    }
                    if let Some(tr) = &entry.transform {
                        let mut tm = Map::new();
                        if let Some(scale) = &tr.scale {
                            tm.insert("scale".into(), json!(scale));
                        }
                        if let Some(trans) = &tr.translation {
                            tm.insert("translation".into(), json!(trans));
                        }
                        em.insert("transform".into(), Value::Object(tm));
                    }
                    Value::Object(em)
                })
                .collect();
            m.insert("layout".into(), Value::Array(layout));
            if let Some(rm) = &ms.resampling_method {
                m.insert("resampling_method".into(), Value::String(rm.clone()));
            }
            out.insert("multiscales".into(), Value::Object(m));
        }
        out
    }
}

fn is_geozarr_key(key: &str) -> bool {
    key == "zarr_conventions"
        || key == "multiscales"
        || key.starts_with("proj:")
        || key.starts_with("spatial:")
}

fn opt_str_field(obj: &Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(str::to_string)
}

fn parse_conventions(value: &Value) -> Result<Vec<ZarrConventionEntry>> {
    let arr = value.as_array().ok_or_else(|| {
        Error::InvalidMetadata("'zarr_conventions' must be a JSON array".to_string())
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.as_object().ok_or_else(|| {
            Error::InvalidMetadata("each 'zarr_conventions' entry must be a JSON object".into())
        })?;
        out.push(ZarrConventionEntry {
            uuid: opt_str_field(obj, "uuid"),
            schema_url: opt_str_field(obj, "schema_url"),
            spec_url: opt_str_field(obj, "spec_url"),
            name: opt_str_field(obj, "name"),
            description: opt_str_field(obj, "description"),
        });
    }
    Ok(out)
}

fn parse_proj(attrs: &BTreeMap<String, Value>) -> Result<Option<ProjMetadata>> {
    let has_any = attrs.keys().any(|k| k.starts_with("proj:"));
    if !has_any {
        return Ok(None);
    }
    let code = match attrs.get("proj:code") {
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| Error::InvalidMetadata("'proj:code' must be a string".into()))?
                .to_string(),
        ),
        None => None,
    };
    let wkt2 = match attrs.get("proj:wkt2") {
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| Error::InvalidMetadata("'proj:wkt2' must be a string".into()))?
                .to_string(),
        ),
        None => None,
    };
    let projjson = attrs.get("proj:projjson").cloned();
    Ok(Some(ProjMetadata {
        code,
        wkt2,
        projjson,
    }))
}

fn parse_f64_vec(value: &Value, label: &str) -> Result<Vec<f64>> {
    let arr = value
        .as_array()
        .ok_or_else(|| Error::InvalidMetadata(format!("'{label}' must be a numeric array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let num = v
            .as_f64()
            .ok_or_else(|| Error::InvalidMetadata(format!("'{label}' entry must be numeric")))?;
        out.push(num);
    }
    Ok(out)
}

fn parse_spatial(attrs: &BTreeMap<String, Value>) -> Result<Option<SpatialMetadata>> {
    let has_any = attrs.keys().any(|k| k.starts_with("spatial:"));
    if !has_any {
        return Ok(None);
    }
    let dimensions = match attrs.get("spatial:dimensions") {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                Error::InvalidMetadata("'spatial:dimensions' must be a string array".into())
            })?;
            let mut dims = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    Error::InvalidMetadata("'spatial:dimensions' entries must be strings".into())
                })?;
                dims.push(s.to_string());
            }
            Some(dims)
        }
        None => None,
    };
    let transform = match attrs.get("spatial:transform") {
        Some(v) => {
            let vals = parse_f64_vec(v, "spatial:transform")?;
            let arr: [f64; 6] = vals.try_into().map_err(|_| {
                Error::InvalidMetadata("'spatial:transform' must contain exactly 6 numbers".into())
            })?;
            Some(arr)
        }
        None => None,
    };
    let bbox = match attrs.get("spatial:bbox") {
        Some(v) => Some(parse_f64_vec(v, "spatial:bbox")?),
        None => None,
    };
    let shape = match attrs.get("spatial:shape") {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                Error::InvalidMetadata("'spatial:shape' must be an integer array".into())
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(item.as_u64().ok_or_else(|| {
                    Error::InvalidMetadata(
                        "'spatial:shape' entries must be non-negative integers".into(),
                    )
                })?);
            }
            Some(out)
        }
        None => None,
    };
    let registration = match attrs.get("spatial:registration") {
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| {
                    Error::InvalidMetadata("'spatial:registration' must be a string".into())
                })?
                .to_string(),
        ),
        None => None,
    };
    Ok(Some(SpatialMetadata {
        dimensions,
        transform,
        bbox,
        shape,
        registration,
    }))
}

fn parse_multiscales(value: &Value) -> Result<MultiscalesMetadata> {
    let obj = value
        .as_object()
        .ok_or_else(|| Error::InvalidMetadata("'multiscales' must be a JSON object".into()))?;
    let layout_arr = obj.get("layout").and_then(Value::as_array).ok_or_else(|| {
        Error::InvalidMetadata("'multiscales.layout' must be a JSON array".into())
    })?;
    let mut layout = Vec::with_capacity(layout_arr.len());
    for item in layout_arr {
        let entry = item.as_object().ok_or_else(|| {
            Error::InvalidMetadata("each 'multiscales.layout' item must be a JSON object".into())
        })?;
        let asset = entry
            .get("asset")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Error::InvalidMetadata("multiscales.layout item missing string 'asset'".into())
            })?
            .to_string();
        let derived_from = opt_str_field(entry, "derived_from");
        let transform = if let Some(tv) = entry.get("transform").and_then(Value::as_object) {
            let scale = match tv.get("scale") {
                Some(v) => Some(parse_f64_vec(v, "multiscales.layout.transform.scale")?),
                None => None,
            };
            let translation = match tv.get("translation") {
                Some(v) => Some(parse_f64_vec(
                    v,
                    "multiscales.layout.transform.translation",
                )?),
                None => None,
            };
            Some(MultiscaleTransform { scale, translation })
        } else {
            None
        };
        layout.push(MultiscaleLayoutEntry {
            asset,
            derived_from,
            transform,
        });
    }
    Ok(MultiscalesMetadata {
        layout,
        resampling_method: opt_str_field(obj, "resampling_method"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_validates_geozarr_conventions() {
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "zarr_conventions".to_string(),
            json!([
                {"uuid": GEOZARR_PROJ_UUID, "name": "proj:"},
                {"uuid": GEOZARR_SPATIAL_UUID, "name": "spatial:"},
                {"uuid": GEOZARR_MULTISCALES_UUID, "name": "multiscales"}
            ]),
        );
        attrs.insert("proj:code".to_string(), json!("EPSG:4326"));
        attrs.insert("spatial:dimensions".to_string(), json!(["y", "x"]));
        attrs.insert(
            "spatial:transform".to_string(),
            json!([0.25, 0.0, -180.0, 0.0, -0.25, 90.0]),
        );
        attrs.insert(
            "spatial:bbox".to_string(),
            json!([-180.0, -90.0, 180.0, 90.0]),
        );
        attrs.insert("spatial:shape".to_string(), json!([720, 1440]));
        attrs.insert(
            "multiscales".to_string(),
            json!({
                "resampling_method": "average",
                "layout": [
                    {"asset": "0"},
                    {"asset": "1", "derived_from": "0", "transform": {"scale": [2.0, 2.0]}}
                ]
            }),
        );

        let parsed = GeoZarrMetadata::from_json_attrs(&attrs).unwrap().unwrap();
        assert!(parsed.has_proj_convention());
        assert!(parsed.has_spatial_convention());
        assert!(parsed.has_multiscales_convention());
        assert!(parsed.validate().is_empty(), "{:?}", parsed.validate());

        let emitted = parsed.to_json_attrs();
        let reparsed = GeoZarrMetadata::from_json_attrs(&emitted).unwrap().unwrap();
        assert_eq!(parsed, reparsed);
    }

    #[test]
    fn reports_missing_blocks_bad_bbox_and_unknown_derived_from() {
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "zarr_conventions".to_string(),
            json!([{"uuid": GEOZARR_PROJ_UUID}]),
        );
        attrs.insert("spatial:bbox".to_string(), json!([10.0, 0.0, 5.0, 20.0]));
        attrs.insert("spatial:dimensions".to_string(), json!(["y", ""]));
        attrs.insert("spatial:shape".to_string(), json!([0, 10]));
        attrs.insert(
            "multiscales".to_string(),
            json!({"layout": [{"asset": "1", "derived_from": "missing"}]}),
        );
        let parsed = GeoZarrMetadata::from_json_attrs(&attrs).unwrap().unwrap();
        let codes: Vec<&str> = parsed.validate().into_iter().map(|d| d.code).collect();
        assert!(codes.contains(&"GEOZARR-PROJ-001"), "{codes:?}");
        assert!(codes.contains(&"GEOZARR-SPATIAL-003"), "{codes:?}");
        assert!(codes.contains(&"GEOZARR-SPATIAL-004"), "{codes:?}");
        assert!(codes.contains(&"GEOZARR-SPATIAL-005"), "{codes:?}");
        assert!(codes.contains(&"GEOZARR-MULTI-003"), "{codes:?}");

        // Valid antimeridian-crossing lon bbox under EPSG:4326 passes; self-derived asset fails.
        let mut am_attrs = BTreeMap::new();
        am_attrs.insert("proj:code".to_string(), json!("EPSG:4326"));
        am_attrs.insert(
            "spatial:bbox".to_string(),
            json!([170.0, -10.0, -170.0, 10.0]),
        );
        am_attrs.insert(
            "multiscales".to_string(),
            json!({"layout": [{"asset": "0", "derived_from": "0"}]}),
        );
        let am = GeoZarrMetadata::from_json_attrs(&am_attrs)
            .unwrap()
            .unwrap();
        let am_diags = am.validate();
        assert!(
            !am_diags.iter().any(|d| d.code == "GEOZARR-SPATIAL-003"),
            "{am_diags:?}"
        );
        assert!(
            am_diags
                .iter()
                .any(|d| d.code == "GEOZARR-MULTI-003" && d.message.contains("itself")),
            "{am_diags:?}"
        );
    }

    #[test]
    fn returns_none_for_non_geozarr_attrs() {
        let mut attrs = BTreeMap::new();
        attrs.insert("title".to_string(), json!("plain dataset"));
        assert!(GeoZarrMetadata::from_json_attrs(&attrs).unwrap().is_none());
    }
}
