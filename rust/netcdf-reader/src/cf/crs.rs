//! CF coordinate reference system (CRS) extraction.
//!
//! Reads `grid_mapping` attributes to determine the projection/CRS of
//! spatial data. Supports common projections:
//! - latitude_longitude (EPSG:4326)
//! - transverse_mercator
//! - lambert_conformal_conic
//! - polar_stereographic
//! - rotated_latitude_longitude
//!
//! Reference: CF Conventions §5.6 "Grid Mappings and Projections"

use crate::types::{NcGroup, NcVariable};

/// Extracted CRS information from CF grid_mapping attributes.
#[derive(Debug, Clone)]
pub struct CfCrs {
    /// The grid_mapping_name (e.g., "latitude_longitude", "transverse_mercator").
    pub grid_mapping_name: String,
    /// Semi-major axis of the ellipsoid in meters.
    pub semi_major_axis: Option<f64>,
    /// Semi-minor axis of the ellipsoid in meters.
    pub semi_minor_axis: Option<f64>,
    /// Radius of the spherical Earth in meters.
    pub earth_radius: Option<f64>,
    /// Inverse flattening of the ellipsoid.
    pub inverse_flattening: Option<f64>,
    /// Name of the prime meridian (e.g., "Greenwich").
    pub prime_meridian_name: Option<String>,
    /// Name of the reference ellipsoid (e.g., "WGS 84").
    pub reference_ellipsoid_name: Option<String>,
    /// Name of the horizontal datum (e.g., "World Geodetic System 1984").
    pub horizontal_datum_name: Option<String>,
    /// Latitude of projection origin.
    pub latitude_of_projection_origin: Option<f64>,
    /// Longitude of central meridian.
    pub longitude_of_central_meridian: Option<f64>,
    /// Scale factor at the central meridian or natural origin.
    pub scale_factor_at_projection_origin: Option<f64>,
    /// False easting in projection units.
    pub false_easting: Option<f64>,
    /// False northing in projection units.
    pub false_northing: Option<f64>,
    /// Standard parallel(s) for conic projections.
    pub standard_parallel: Vec<f64>,
    /// Longitude of projection center (for some projections).
    pub longitude_of_projection_origin: Option<f64>,
    /// Straight vertical longitude from pole (polar stereographic).
    pub straight_vertical_longitude_from_pole: Option<f64>,
    /// North pole grid longitude (rotated pole, `grid_north_pole_longitude`).
    pub grid_north_pole_longitude: Option<f64>,
    /// North pole grid longitude angle (CF `north_pole_grid_longitude`).
    pub north_pole_grid_longitude: Option<f64>,
    /// North pole grid latitude (rotated pole).
    pub grid_north_pole_latitude: Option<f64>,
    /// EPSG code if identifiable.
    pub epsg: Option<u32>,
}

impl CfCrs {
    /// Returns true if this is a geographic CRS (`latitude_longitude`).
    pub fn is_geographic(&self) -> bool {
        self.grid_mapping_name == "latitude_longitude"
    }
}

/// Extract CRS from a variable's grid_mapping attribute.
///
/// Looks up the `grid_mapping` attribute on the variable, finds the
/// referenced grid mapping variable in the group, and extracts its
/// CRS attributes.
pub fn extract_crs(var: &NcVariable, group: &NcGroup) -> Option<CfCrs> {
    let mapping_name = var.attribute("grid_mapping")?.value.as_string()?;
    let mapping_var = group.variables.iter().find(|v| v.name == mapping_name)?;
    Some(parse_grid_mapping(mapping_var))
}

/// Extract CRS from a variable addressed by `var_path`, resolving a
/// single-name `grid_mapping` attribute in the variable's own group first and
/// then each ancestor group up to `root`.
pub fn extract_crs_in_tree(root: &NcGroup, var: &NcVariable, var_path: &str) -> Option<CfCrs> {
    super::ancestor_groups(root, var_path)
        .into_iter()
        .find_map(|group| extract_crs(var, group))
}

/// Parse CRS attributes from a grid mapping variable.
pub fn parse_grid_mapping(mapping_var: &NcVariable) -> CfCrs {
    let grid_mapping_name = mapping_var
        .attribute("grid_mapping_name")
        .and_then(|a| a.value.as_string())
        .unwrap_or_default();

    let semi_major_axis = mapping_var
        .attribute("semi_major_axis")
        .and_then(|a| a.value.as_f64());
    let semi_minor_axis = mapping_var
        .attribute("semi_minor_axis")
        .and_then(|a| a.value.as_f64());
    let earth_radius = mapping_var
        .attribute("earth_radius")
        .and_then(|a| a.value.as_f64());
    let inverse_flattening = mapping_var
        .attribute("inverse_flattening")
        .and_then(|a| a.value.as_f64());
    let prime_meridian_name = mapping_var
        .attribute("prime_meridian_name")
        .and_then(|a| a.value.as_string());
    let reference_ellipsoid_name = mapping_var
        .attribute("reference_ellipsoid_name")
        .and_then(|a| a.value.as_string());
    let horizontal_datum_name = mapping_var
        .attribute("horizontal_datum_name")
        .and_then(|a| a.value.as_string());
    let latitude_of_projection_origin = mapping_var
        .attribute("latitude_of_projection_origin")
        .and_then(|a| a.value.as_f64());
    let longitude_of_central_meridian = mapping_var
        .attribute("longitude_of_central_meridian")
        .and_then(|a| a.value.as_f64());
    let scale_factor_at_projection_origin = mapping_var
        .attribute("scale_factor_at_projection_origin")
        .or_else(|| mapping_var.attribute("scale_factor_at_central_meridian"))
        .and_then(|a| a.value.as_f64());
    let false_easting = mapping_var
        .attribute("false_easting")
        .and_then(|a| a.value.as_f64());
    let false_northing = mapping_var
        .attribute("false_northing")
        .and_then(|a| a.value.as_f64());
    let standard_parallel = mapping_var
        .attribute("standard_parallel")
        .and_then(|a| a.value.as_f64_vec())
        .unwrap_or_default();
    let longitude_of_projection_origin = mapping_var
        .attribute("longitude_of_projection_origin")
        .and_then(|a| a.value.as_f64());
    let straight_vertical_longitude_from_pole = mapping_var
        .attribute("straight_vertical_longitude_from_pole")
        .and_then(|a| a.value.as_f64());
    let grid_north_pole_longitude = mapping_var
        .attribute("grid_north_pole_longitude")
        .and_then(|a| a.value.as_f64());
    let north_pole_grid_longitude = mapping_var
        .attribute("north_pole_grid_longitude")
        .and_then(|a| a.value.as_f64());
    let grid_north_pole_latitude = mapping_var
        .attribute("grid_north_pole_latitude")
        .and_then(|a| a.value.as_f64());

    let mut crs = CfCrs {
        grid_mapping_name,
        semi_major_axis,
        semi_minor_axis,
        earth_radius,
        inverse_flattening,
        prime_meridian_name,
        reference_ellipsoid_name,
        horizontal_datum_name,
        latitude_of_projection_origin,
        longitude_of_central_meridian,
        scale_factor_at_projection_origin,
        false_easting,
        false_northing,
        standard_parallel,
        longitude_of_projection_origin,
        straight_vertical_longitude_from_pole,
        grid_north_pole_longitude,
        north_pole_grid_longitude,
        grid_north_pole_latitude,
        epsg: None,
    };
    crs.epsg = identify_epsg(&crs);
    crs
}

fn is_wgs84_name(name: &str) -> bool {
    let normalized: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    matches!(normalized.as_str(), "wgs84" | "worldgeodeticsystem1984")
}

fn is_greenwich_meridian(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case("greenwich")
}

/// Try to identify the EPSG code from common parameter combinations.
///
/// For `latitude_longitude`, returns `Some(4326)` when WGS84 is explicitly
/// matched (within ellipsoid tolerances and without a conflicting datum/prime
/// meridian) or when no ellipsoid/datum parameter of any kind is declared
/// (legacy CF assumption). Spherical definitions (`earth_radius`,
/// `inverse_flattening == 0`, or `semi_major_axis == semi_minor_axis`) never
/// map to EPSG:4326.
fn identify_epsg(crs: &CfCrs) -> Option<u32> {
    if crs.grid_mapping_name != "latitude_longitude" {
        return None;
    }

    if let Some(pm) = crs.prime_meridian_name.as_deref() {
        if !is_greenwich_meridian(pm) {
            return None;
        }
    }
    if let Some(ellipsoid) = crs.reference_ellipsoid_name.as_deref() {
        if !is_wgs84_name(ellipsoid) {
            return None;
        }
    }
    if let Some(datum) = crs.horizontal_datum_name.as_deref() {
        if !is_wgs84_name(datum) {
            return None;
        }
    }

    if crs.earth_radius.is_some() || crs.inverse_flattening == Some(0.0) {
        return None;
    }

    const WGS84_A: f64 = 6_378_137.0;
    const WGS84_INV_F: f64 = 298.257_223_563;

    match (
        crs.semi_major_axis,
        crs.inverse_flattening,
        crs.semi_minor_axis,
    ) {
        (Some(a), Some(inv_f), _) => {
            ((a - WGS84_A).abs() < 1.0 && (inv_f - WGS84_INV_F).abs() < 0.001).then_some(4326)
        }
        (Some(a), None, Some(b)) => {
            let diff = a - b;
            if diff <= 0.0 {
                return None;
            }
            let inv_f = a / diff;
            ((a - WGS84_A).abs() < 1.0 && (inv_f - WGS84_INV_F).abs() < 0.001).then_some(4326)
        }
        (None, None, None) => Some(4326),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NcAttrValue, NcAttribute, NcType};

    fn mapping_var(attrs: Vec<NcAttribute>) -> NcVariable {
        NcVariable {
            name: "crs".into(),
            dimensions: vec![],
            dtype: NcType::Int,
            attributes: attrs,
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    #[test]
    fn geographic_wgs84() {
        let var = mapping_var(vec![
            NcAttribute {
                name: "grid_mapping_name".into(),
                value: NcAttrValue::Chars("latitude_longitude".into()),
            },
            NcAttribute {
                name: "semi_major_axis".into(),
                value: NcAttrValue::Doubles(vec![6378137.0]),
            },
            NcAttribute {
                name: "inverse_flattening".into(),
                value: NcAttrValue::Doubles(vec![298.257223563]),
            },
        ]);
        let crs = parse_grid_mapping(&var);
        assert!(crs.is_geographic());
        assert_eq!(crs.epsg, Some(4326));
    }

    #[test]
    fn transverse_mercator() {
        let var = mapping_var(vec![
            NcAttribute {
                name: "grid_mapping_name".into(),
                value: NcAttrValue::Chars("transverse_mercator".into()),
            },
            NcAttribute {
                name: "latitude_of_projection_origin".into(),
                value: NcAttrValue::Doubles(vec![0.0]),
            },
            NcAttribute {
                name: "longitude_of_central_meridian".into(),
                value: NcAttrValue::Doubles(vec![9.0]),
            },
            NcAttribute {
                name: "scale_factor_at_central_meridian".into(),
                value: NcAttrValue::Doubles(vec![0.9996]),
            },
            NcAttribute {
                name: "false_easting".into(),
                value: NcAttrValue::Doubles(vec![500000.0]),
            },
            NcAttribute {
                name: "false_northing".into(),
                value: NcAttrValue::Doubles(vec![0.0]),
            },
        ]);
        let crs = parse_grid_mapping(&var);
        assert_eq!(crs.grid_mapping_name, "transverse_mercator");
        assert_eq!(crs.latitude_of_projection_origin, Some(0.0));
        assert_eq!(crs.longitude_of_central_meridian, Some(9.0));
        assert_eq!(crs.scale_factor_at_projection_origin, Some(0.9996));
        assert!(!crs.is_geographic());
    }

    #[test]
    fn extract_crs_finds_grid_mapping_variable() {
        let mapping = NcVariable {
            name: "crs".into(),
            dimensions: vec![],
            dtype: NcType::Int,
            attributes: vec![NcAttribute {
                name: "grid_mapping_name".into(),
                value: NcAttrValue::Chars("latitude_longitude".into()),
            }],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let data_var = NcVariable {
            name: "temperature".into(),
            dimensions: vec![],
            dtype: NcType::Float,
            attributes: vec![NcAttribute {
                name: "grid_mapping".into(),
                value: NcAttrValue::Chars("crs".into()),
            }],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let group = NcGroup {
            name: "/".into(),
            dimensions: vec![],
            variables: vec![data_var.clone(), mapping],
            attributes: vec![],
            groups: vec![],
        };

        let crs = extract_crs(&data_var, &group).unwrap();
        assert!(crs.is_geographic());
        assert_eq!(crs.epsg, Some(4326));
    }

    #[test]
    fn spherical_and_non_wgs84_latitude_longitude_are_not_epsg_4326() {
        let sphere = mapping_var(vec![
            NcAttribute {
                name: "grid_mapping_name".into(),
                value: NcAttrValue::Chars("latitude_longitude".into()),
            },
            NcAttribute {
                name: "earth_radius".into(),
                value: NcAttrValue::Doubles(vec![6_371_229.0]),
            },
        ]);
        let crs = parse_grid_mapping(&sphere);
        assert!(crs.is_geographic());
        assert_eq!(crs.earth_radius, Some(6_371_229.0));
        assert_eq!(crs.epsg, None);

        let zero_inv_f = mapping_var(vec![
            NcAttribute {
                name: "grid_mapping_name".into(),
                value: NcAttrValue::Chars("latitude_longitude".into()),
            },
            NcAttribute {
                name: "inverse_flattening".into(),
                value: NcAttrValue::Doubles(vec![0.0]),
            },
        ]);
        assert_eq!(parse_grid_mapping(&zero_inv_f).epsg, None);

        let wgs84_by_minor = mapping_var(vec![
            NcAttribute {
                name: "grid_mapping_name".into(),
                value: NcAttrValue::Chars("latitude_longitude".into()),
            },
            NcAttribute {
                name: "semi_major_axis".into(),
                value: NcAttrValue::Doubles(vec![6_378_137.0]),
            },
            NcAttribute {
                name: "semi_minor_axis".into(),
                value: NcAttrValue::Doubles(vec![6_356_752.314_245]),
            },
        ]);
        let crs = parse_grid_mapping(&wgs84_by_minor);
        assert_eq!(crs.semi_minor_axis, Some(6_356_752.314_245));
        assert_eq!(crs.epsg, Some(4326));

        let non_greenwich = mapping_var(vec![
            NcAttribute {
                name: "grid_mapping_name".into(),
                value: NcAttrValue::Chars("latitude_longitude".into()),
            },
            NcAttribute {
                name: "prime_meridian_name".into(),
                value: NcAttrValue::Chars("Paris".into()),
            },
            NcAttribute {
                name: "horizontal_datum_name".into(),
                value: NcAttrValue::Chars("NTF".into()),
            },
            NcAttribute {
                name: "reference_ellipsoid_name".into(),
                value: NcAttrValue::Chars("Clarke 1880".into()),
            },
            NcAttribute {
                name: "north_pole_grid_longitude".into(),
                value: NcAttrValue::Doubles(vec![18.0]),
            },
        ]);
        let crs = parse_grid_mapping(&non_greenwich);
        assert_eq!(crs.epsg, None);
        assert_eq!(crs.prime_meridian_name.as_deref(), Some("Paris"));
        assert_eq!(crs.horizontal_datum_name.as_deref(), Some("NTF"));
        assert_eq!(crs.reference_ellipsoid_name.as_deref(), Some("Clarke 1880"));
        assert_eq!(crs.north_pole_grid_longitude, Some(18.0));
    }

    #[test]
    fn extract_crs_in_tree_walks_ancestor_groups() {
        let mapping = mapping_var(vec![NcAttribute {
            name: "grid_mapping_name".into(),
            value: NcAttrValue::Chars("latitude_longitude".into()),
        }]);
        let data_var = NcVariable {
            name: "temperature".into(),
            dimensions: vec![],
            dtype: NcType::Float,
            attributes: vec![NcAttribute {
                name: "grid_mapping".into(),
                value: NcAttrValue::Chars("crs".into()),
            }],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };
        let sub = NcGroup {
            name: "sub".into(),
            dimensions: vec![],
            variables: vec![data_var.clone()],
            attributes: vec![],
            groups: vec![],
        };
        let root = NcGroup {
            name: "/".into(),
            dimensions: vec![],
            variables: vec![mapping],
            attributes: vec![],
            groups: vec![sub],
        };

        assert!(extract_crs(&data_var, &root.groups[0]).is_none());
        let crs = extract_crs_in_tree(&root, &data_var, "sub/temperature").unwrap();
        assert!(crs.is_geographic());
        assert_eq!(crs.epsg, Some(4326));
    }
}
