//! CF coordinate reference system (CRS) extraction.
//!
//! Reads `grid_mapping` attributes (both single-variable and CF-1.7+
//! multi-mapping `"<var>: <coord1> <coord2>"` forms) to determine the
//! projection/CRS of spatial data. Covers CF-1.11/1.12 Appendix F projections
//! including `geostationary`, `vertical_perspective`, `sinusoidal`,
//! `lambert_azimuthal_equal_area`, `albers_conical_equal_area`, `mercator`,
//! `oblique_mercator`, `stereographic`, `polar_stereographic`, `orthographic`,
//! `azimuthal_equidistant`, `lambert_cylindrical_equal_area`,
//! `lambert_conformal_conic`, `transverse_mercator`,
//! `rotated_latitude_longitude`, `latitude_longitude`, and `healpix` (CF-1.12),
//! while retaining every declared numeric and string attribute in its original
//! spelling.
//!
//! Reference: CF Conventions §5.6 and Appendix F "Grid Mappings".

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::types::{NcGroup, NcVariable};

/// Geostationary scan sweep axis direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepAngleAxis {
    X,
    Y,
}

impl SweepAngleAxis {
    fn parse(raw: &str, attr_name: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            other => Err(Error::InvalidData(format!(
                "invalid {attr_name} value '{other}'; expected 'x' or 'y'"
            ))),
        }
    }

    fn opposite(self) -> Self {
        match self {
            Self::X => Self::Y,
            Self::Y => Self::X,
        }
    }
}

/// Resolve geostationary `sweep_angle_axis` vs `fixed_angle_axis`.
///
/// The two attributes denote opposite axes: `fixed_angle_axis = "x"` is
/// equivalent to `sweep_angle_axis = "y"` and vice versa. Conflicting pairs
/// (such as both `"x"` or both `"y"`) and unrecognized spellings return an error.
pub fn parse_geostationary_axis(
    sweep_angle_axis: Option<&str>,
    fixed_angle_axis: Option<&str>,
) -> Result<Option<SweepAngleAxis>> {
    let sweep = sweep_angle_axis
        .map(|s| SweepAngleAxis::parse(s, "sweep_angle_axis"))
        .transpose()?;
    let fixed_as_sweep = fixed_angle_axis
        .map(|s| SweepAngleAxis::parse(s, "fixed_angle_axis").map(SweepAngleAxis::opposite))
        .transpose()?;
    match (sweep, fixed_as_sweep) {
        (Some(s), Some(f)) if s != f => Err(Error::InvalidData(
            "conflicting geostationary sweep_angle_axis and fixed_angle_axis".to_string(),
        )),
        (Some(s), _) => Ok(Some(s)),
        (None, Some(f)) => Ok(Some(f)),
        (None, None) => Ok(None),
    }
}

/// Parameters for converting geostationary scan angles to projection metres or geodetic coords.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeostationaryParams {
    pub perspective_point_height: f64,
    pub longitude_of_projection_origin: f64,
    pub semi_major_axis: f64,
    pub semi_minor_axis: f64,
    pub sweep_angle_axis: SweepAngleAxis,
}

/// Convert geostationary scan angles `(x_rad, y_rad)` to projection coordinates in metres.
pub fn scan_angle_to_projection_meters(
    x_rad: f64,
    y_rad: f64,
    perspective_point_height: f64,
) -> (f64, f64) {
    (
        x_rad * perspective_point_height,
        y_rad * perspective_point_height,
    )
}

/// Convert geostationary scan angles `(x_rad, y_rad)` to geodetic `(latitude_deg, longitude_deg)`.
///
/// Follows the GOES-R Product Definition and Users' Guide fixed-grid projection
/// equations. Returns `Ok(None)` when the line of sight misses the ellipsoid
/// (off-limb space view).
pub fn scan_angle_to_geodetic(
    x_rad: f64,
    y_rad: f64,
    params: &GeostationaryParams,
) -> Result<Option<(f64, f64)>> {
    if !x_rad.is_finite()
        || !y_rad.is_finite()
        || !params.perspective_point_height.is_finite()
        || params.perspective_point_height <= 0.0
        || !params.semi_major_axis.is_finite()
        || params.semi_major_axis <= 0.0
        || !params.semi_minor_axis.is_finite()
        || params.semi_minor_axis <= 0.0
        || !params.longitude_of_projection_origin.is_finite()
    {
        return Err(Error::InvalidData(
            "geostationary scan-angle parameters must be finite with positive height and axes"
                .to_string(),
        ));
    }

    let r_eq = params.semi_major_axis;
    let r_pol = params.semi_minor_axis;
    let h = params.perspective_point_height + r_eq;
    let lon0 = params.longitude_of_projection_origin.to_radians();

    let (sin_x, cos_x) = x_rad.sin_cos();
    let (sin_y, cos_y) = y_rad.sin_cos();
    let ratio_sq = (r_eq / r_pol) * (r_eq / r_pol);

    // Per CF/PROJ geostationary conventions: sweep='x' uses sin_x for s_y and cos_x*sin_y for s_z.
    let (sx_dir, sy_dir, sz_dir) = match params.sweep_angle_axis {
        SweepAngleAxis::X => (cos_x * cos_y, sin_x, cos_x * sin_y),
        SweepAngleAxis::Y => (cos_x * cos_y, sin_x * cos_y, sin_y),
    };

    let a = sx_dir * sx_dir + sy_dir * sy_dir + ratio_sq * sz_dir * sz_dir;
    let b = -2.0 * h * sx_dir;
    let c = h * h - r_eq * r_eq;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return Ok(None);
    }

    let s_d = disc.sqrt();
    let s_n = (-b - s_d) / (2.0 * a);
    let sx = h - s_n * sx_dir;
    let sy = s_n * sy_dir;
    let sz = s_n * sz_dir;

    let lat_rad = (ratio_sq * sz / (sx * sx + sy * sy).sqrt()).atan();
    let lon_rad = lon0 + sy.atan2(sx);
    Ok(Some((lat_rad.to_degrees(), lon_rad.to_degrees())))
}

/// Typed CF-1.11 / CF-1.12 Appendix F grid-mapping representation.
#[derive(Debug, Clone, PartialEq)]
pub enum CfGridMapping {
    LatitudeLongitude,
    AlbersConicalEqualArea {
        standard_parallel: Vec<f64>,
        longitude_of_central_meridian: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    AzimuthalEquidistant {
        longitude_of_projection_origin: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    Geostationary {
        latitude_of_projection_origin: Option<f64>,
        longitude_of_projection_origin: Option<f64>,
        perspective_point_height: Option<f64>,
        sweep_angle_axis: Option<String>,
        fixed_angle_axis: Option<String>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    LambertAzimuthalEqualArea {
        longitude_of_projection_origin: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    LambertConformalConic {
        standard_parallel: Vec<f64>,
        longitude_of_central_meridian: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    LambertCylindricalEqualArea {
        longitude_of_central_meridian: Option<f64>,
        standard_parallel: Vec<f64>,
        scale_factor_at_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    Mercator {
        longitude_of_projection_origin: Option<f64>,
        standard_parallel: Vec<f64>,
        scale_factor_at_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    ObliqueMercator {
        azimuth_of_central_line: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        longitude_of_projection_origin: Option<f64>,
        scale_factor_at_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    Orthographic {
        longitude_of_projection_origin: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    PolarStereographic {
        straight_vertical_longitude_from_pole: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        standard_parallel: Vec<f64>,
        scale_factor_at_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    RotatedLatitudeLongitude {
        grid_north_pole_latitude: Option<f64>,
        grid_north_pole_longitude: Option<f64>,
        north_pole_grid_longitude: Option<f64>,
    },
    Sinusoidal {
        longitude_of_central_meridian: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    Stereographic {
        longitude_of_projection_origin: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        scale_factor_at_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    TransverseMercator {
        scale_factor_at_central_meridian: Option<f64>,
        longitude_of_central_meridian: Option<f64>,
        latitude_of_projection_origin: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    VerticalPerspective {
        latitude_of_projection_origin: Option<f64>,
        longitude_of_projection_origin: Option<f64>,
        perspective_point_height: Option<f64>,
        false_easting: Option<f64>,
        false_northing: Option<f64>,
    },
    Healpix {
        refinement_level: Option<u32>,
        nside: Option<u64>,
        order: Option<String>,
        indexing_scheme: Option<String>,
    },
    Other {
        name: String,
        params: BTreeMap<String, Vec<f64>>,
    },
}

/// Extracted CRS information from CF `grid_mapping` attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct CfCrs {
    /// The `grid_mapping_name` (e.g., `"latitude_longitude"`, `"geostationary"`, `"healpix"`).
    pub grid_mapping_name: String,
    /// Semi-major axis of the ellipsoid in meters.
    pub semi_major_axis: Option<f64>,
    /// Semi-minor axis of the ellipsoid in meters.
    pub semi_minor_axis: Option<f64>,
    /// Radius of the spherical Earth in meters.
    pub earth_radius: Option<f64>,
    /// Inverse flattening of the ellipsoid (`0.0` explicitly denotes a sphere per CF).
    pub inverse_flattening: Option<f64>,
    /// Longitude of the prime meridian in degrees.
    pub longitude_of_prime_meridian: Option<f64>,
    /// Name of the prime meridian (e.g., `"Greenwich"`).
    pub prime_meridian_name: Option<String>,
    /// Name of the reference ellipsoid (e.g., `"WGS 84"`).
    pub reference_ellipsoid_name: Option<String>,
    /// Name of the horizontal datum (e.g., `"World Geodetic System 1984"`).
    pub horizontal_datum_name: Option<String>,
    /// Optional Helmert datum transform parameters (`towgs84`).
    pub towgs84: Vec<f64>,
    /// Optional WKT CRS string from `crs_wkt`.
    pub crs_wkt: Option<String>,
    /// Optional GDAL/pyproj WKT CRS string from `spatial_ref`.
    pub spatial_ref: Option<String>,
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
    /// Standard parallel(s) for conic/cylindrical/polar projections.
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
    /// Typed projection representation covering CF-1.11/1.12 Appendix F and `healpix`.
    pub grid_mapping: CfGridMapping,
    /// All numeric attributes of the grid-mapping variable in original spelling.
    pub numeric_params: BTreeMap<String, Vec<f64>>,
    /// All string/char attributes of the grid-mapping variable in original spelling.
    pub string_params: BTreeMap<String, String>,
    /// EPSG code if identifiable.
    pub epsg: Option<u32>,
}

impl CfCrs {
    /// Returns true if this is a geographic CRS (`latitude_longitude`).
    pub fn is_geographic(&self) -> bool {
        self.grid_mapping_name == "latitude_longitude"
    }

    /// Returns true for `latitude_longitude` or a fully specified `rotated_latitude_longitude`.
    pub fn is_geographic_like(&self) -> bool {
        self.is_geographic()
            || (self.grid_mapping_name == "rotated_latitude_longitude"
                && self.grid_north_pole_latitude.is_some()
                && self.grid_north_pole_longitude.is_some())
    }

    /// Returns true if the ellipsoid/datum defines a spherical Earth.
    pub fn is_spherical(&self) -> bool {
        if self.earth_radius.is_some() || self.inverse_flattening == Some(0.0) {
            return true;
        }
        matches!(
            (self.semi_major_axis, self.semi_minor_axis),
            (Some(a), Some(b)) if (a - b).abs() == 0.0
        )
    }

    /// Resolve effective `(semi_major_axis, semi_minor_axis)` in metres,
    /// handling `earth_radius` and `inverse_flattening == 0.0` (sphere) without
    /// dividing by zero.
    pub fn effective_earth_axes(&self) -> Option<(f64, f64)> {
        if let Some(r) = self.earth_radius {
            return (r.is_finite() && r > 0.0).then_some((r, r));
        }
        let a = self.semi_major_axis?;
        if !a.is_finite() || a <= 0.0 {
            return None;
        }
        if let Some(b) = self.semi_minor_axis {
            return (b.is_finite() && b > 0.0).then_some((a, b));
        }
        if let Some(inv_f) = self.inverse_flattening {
            if !inv_f.is_finite() || inv_f < 0.0 {
                return None;
            }
            if inv_f == 0.0 {
                return Some((a, a));
            }
            let b = a * (1.0 - 1.0 / inv_f);
            return (b.is_finite() && b > 0.0).then_some((a, b));
        }
        None
    }

    /// Return the embedded WKT string (`crs_wkt`, falling back to `spatial_ref`).
    pub fn wkt(&self) -> Option<&str> {
        self.crs_wkt.as_deref().or(self.spatial_ref.as_deref())
    }

    /// Build [`GeostationaryParams`] for scan-angle conversion when this mapping is
    /// `geostationary` and carries valid Earth-axis and height parameters.
    pub fn geostationary_params(&self) -> Result<GeostationaryParams> {
        let CfGridMapping::Geostationary {
            longitude_of_projection_origin,
            perspective_point_height,
            ref sweep_angle_axis,
            ref fixed_angle_axis,
            ..
        } = self.grid_mapping
        else {
            return Err(Error::InvalidData(format!(
                "grid_mapping '{}' is not geostationary",
                self.grid_mapping_name
            )));
        };
        let sweep =
            parse_geostationary_axis(sweep_angle_axis.as_deref(), fixed_angle_axis.as_deref())?
                .ok_or_else(|| {
                    Error::InvalidData(
                        "geostationary mapping requires sweep_angle_axis or fixed_angle_axis"
                            .to_string(),
                    )
                })?;
        let height = perspective_point_height.ok_or_else(|| {
            Error::InvalidData("geostationary mapping missing perspective_point_height".to_string())
        })?;
        let lon0 = longitude_of_projection_origin.unwrap_or(0.0);
        let (semi_major_axis, semi_minor_axis) = self.effective_earth_axes().ok_or_else(|| {
            Error::InvalidData(
                "geostationary mapping missing earth_radius or ellipsoid axes".to_string(),
            )
        })?;
        Ok(GeostationaryParams {
            perspective_point_height: height,
            longitude_of_projection_origin: lon0,
            semi_major_axis,
            semi_minor_axis,
            sweep_angle_axis: sweep,
        })
    }
}

/// One parsed entry from a CF `grid_mapping` attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridMappingRef {
    pub variable_name: String,
    pub coordinates: Vec<String>,
}

/// A resolved CF `grid_mapping` entry pairing the variable reference and parsed CRS.
#[derive(Debug, Clone, PartialEq)]
pub struct CfGridMappingEntry {
    pub variable_name: String,
    pub coordinates: Vec<String>,
    pub crs: CfCrs,
}

/// Parse single-name or CF-1.7+ extended `grid_mapping` syntax:
/// `"crs"` or `"crsOSGB: x y crsWGS84: lat lon"`.
pub fn parse_grid_mapping_attr(raw: &str) -> Vec<GridMappingRef> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if !tokens.iter().any(|t| t.contains(':')) {
        return vec![GridMappingRef {
            variable_name: tokens[0].to_string(),
            coordinates: Vec::new(),
        }];
    }

    let mut entries: Vec<GridMappingRef> = Vec::new();
    let mut idx = 0usize;
    while idx < tokens.len() {
        let token = tokens[idx];
        if let Some(name) = token.strip_suffix(':') {
            if !name.is_empty() {
                entries.push(GridMappingRef {
                    variable_name: name.to_string(),
                    coordinates: Vec::new(),
                });
            }
            idx += 1;
        } else if tokens.get(idx + 1).is_some_and(|next| *next == ":") {
            entries.push(GridMappingRef {
                variable_name: token.to_string(),
                coordinates: Vec::new(),
            });
            idx += 2;
        } else if let Some(current) = entries.last_mut() {
            current.coordinates.push(token.to_string());
            idx += 1;
        } else {
            idx += 1;
        }
    }
    entries
}

/// Extract the first resolvable CRS from a variable's `grid_mapping` attribute.
///
/// Handles both single-variable (`"crs"`) and CF-1.7+ extended (`"crs: x y"`) forms
/// through [`parse_grid_mapping_attr`].
pub fn extract_crs(var: &NcVariable, group: &NcGroup) -> Option<CfCrs> {
    extract_all_crs(var, group)
        .into_iter()
        .next()
        .map(|entry| entry.crs)
}

/// Extract all CRS entries referenced by a variable's `grid_mapping` attribute.
pub fn extract_all_crs(var: &NcVariable, group: &NcGroup) -> Vec<CfGridMappingEntry> {
    let Some(raw) = var
        .attribute("grid_mapping")
        .and_then(|a| a.value.as_string())
    else {
        return Vec::new();
    };
    parse_grid_mapping_attr(&raw)
        .into_iter()
        .filter_map(|mapping_ref| {
            let mapping_var = group
                .variables
                .iter()
                .find(|v| v.name == mapping_ref.variable_name)?;
            Some(CfGridMappingEntry {
                variable_name: mapping_ref.variable_name,
                coordinates: mapping_ref.coordinates,
                crs: parse_grid_mapping(mapping_var),
            })
        })
        .collect()
}

/// Extract CRS from a variable addressed by `var_path`, resolving in the
/// variable's own group first and then each ancestor group up to `root`.
pub fn extract_crs_in_tree(root: &NcGroup, var: &NcVariable, var_path: &str) -> Option<CfCrs> {
    extract_all_crs_in_tree(root, var, var_path)
        .into_iter()
        .next()
        .map(|entry| entry.crs)
}

/// Extract all CRS entries for `var_path`, resolving each mapping variable in
/// the variable's own group first and then each ancestor group up to `root`.
pub fn extract_all_crs_in_tree(
    root: &NcGroup,
    var: &NcVariable,
    var_path: &str,
) -> Vec<CfGridMappingEntry> {
    let Some(raw) = var
        .attribute("grid_mapping")
        .and_then(|a| a.value.as_string())
    else {
        return Vec::new();
    };
    let groups = super::ancestor_groups(root, var_path);
    parse_grid_mapping_attr(&raw)
        .into_iter()
        .filter_map(|mapping_ref| {
            groups.iter().find_map(|group| {
                group
                    .variables
                    .iter()
                    .find(|v| v.name == mapping_ref.variable_name)
                    .map(|mapping_var| CfGridMappingEntry {
                        variable_name: mapping_ref.variable_name.clone(),
                        coordinates: mapping_ref.coordinates.clone(),
                        crs: parse_grid_mapping(mapping_var),
                    })
            })
        })
        .collect()
}

fn scalar_param(params: &BTreeMap<String, Vec<f64>>, name: &str) -> Option<f64> {
    params.get(name).and_then(|v| v.first().copied())
}

fn vec_param(params: &BTreeMap<String, Vec<f64>>, name: &str) -> Vec<f64> {
    params.get(name).cloned().unwrap_or_default()
}

fn str_param(params: &BTreeMap<String, String>, name: &str) -> Option<String> {
    params.get(name).cloned()
}

/// Parse CRS attributes from a grid mapping variable, retaining every numeric
/// and string attribute under its original spelling.
pub fn parse_grid_mapping(mapping_var: &NcVariable) -> CfCrs {
    let mut numeric_params = BTreeMap::new();
    let mut string_params = BTreeMap::new();
    for attr in &mapping_var.attributes {
        if let Some(values) = attr.value.as_f64_vec() {
            numeric_params.insert(attr.name.clone(), values);
        } else if let Some(text) = attr.value.as_string() {
            string_params.insert(attr.name.clone(), text);
        }
    }

    let grid_mapping_name = str_param(&string_params, "grid_mapping_name").unwrap_or_default();
    let semi_major_axis = scalar_param(&numeric_params, "semi_major_axis");
    let semi_minor_axis = scalar_param(&numeric_params, "semi_minor_axis");
    let earth_radius = scalar_param(&numeric_params, "earth_radius");
    let inverse_flattening = scalar_param(&numeric_params, "inverse_flattening");
    let longitude_of_prime_meridian = scalar_param(&numeric_params, "longitude_of_prime_meridian");
    let prime_meridian_name = str_param(&string_params, "prime_meridian_name");
    let reference_ellipsoid_name = str_param(&string_params, "reference_ellipsoid_name");
    let horizontal_datum_name = str_param(&string_params, "horizontal_datum_name");
    let towgs84 = vec_param(&numeric_params, "towgs84");
    let crs_wkt = str_param(&string_params, "crs_wkt");
    let spatial_ref = str_param(&string_params, "spatial_ref");
    let latitude_of_projection_origin =
        scalar_param(&numeric_params, "latitude_of_projection_origin");
    let longitude_of_central_meridian =
        scalar_param(&numeric_params, "longitude_of_central_meridian");
    let scale_factor_at_projection_origin =
        scalar_param(&numeric_params, "scale_factor_at_projection_origin")
            .or_else(|| scalar_param(&numeric_params, "scale_factor_at_central_meridian"));
    let false_easting = scalar_param(&numeric_params, "false_easting");
    let false_northing = scalar_param(&numeric_params, "false_northing");
    let standard_parallel = vec_param(&numeric_params, "standard_parallel");
    let longitude_of_projection_origin =
        scalar_param(&numeric_params, "longitude_of_projection_origin");
    let straight_vertical_longitude_from_pole =
        scalar_param(&numeric_params, "straight_vertical_longitude_from_pole");
    let grid_north_pole_longitude = scalar_param(&numeric_params, "grid_north_pole_longitude");
    let north_pole_grid_longitude = scalar_param(&numeric_params, "north_pole_grid_longitude");
    let grid_north_pole_latitude = scalar_param(&numeric_params, "grid_north_pole_latitude");

    let grid_mapping = match grid_mapping_name.as_str() {
        "latitude_longitude" => CfGridMapping::LatitudeLongitude,
        "albers_conical_equal_area" => CfGridMapping::AlbersConicalEqualArea {
            standard_parallel: standard_parallel.clone(),
            longitude_of_central_meridian,
            latitude_of_projection_origin,
            false_easting,
            false_northing,
        },
        "azimuthal_equidistant" => CfGridMapping::AzimuthalEquidistant {
            longitude_of_projection_origin,
            latitude_of_projection_origin,
            false_easting,
            false_northing,
        },
        "geostationary" => CfGridMapping::Geostationary {
            latitude_of_projection_origin,
            longitude_of_projection_origin,
            perspective_point_height: scalar_param(&numeric_params, "perspective_point_height"),
            sweep_angle_axis: str_param(&string_params, "sweep_angle_axis"),
            fixed_angle_axis: str_param(&string_params, "fixed_angle_axis"),
            false_easting,
            false_northing,
        },
        "lambert_azimuthal_equal_area" => CfGridMapping::LambertAzimuthalEqualArea {
            longitude_of_projection_origin,
            latitude_of_projection_origin,
            false_easting,
            false_northing,
        },
        "lambert_conformal_conic" => CfGridMapping::LambertConformalConic {
            standard_parallel: standard_parallel.clone(),
            longitude_of_central_meridian,
            latitude_of_projection_origin,
            false_easting,
            false_northing,
        },
        "lambert_cylindrical_equal_area" => CfGridMapping::LambertCylindricalEqualArea {
            longitude_of_central_meridian,
            standard_parallel: standard_parallel.clone(),
            scale_factor_at_projection_origin,
            false_easting,
            false_northing,
        },
        "mercator" => CfGridMapping::Mercator {
            longitude_of_projection_origin,
            standard_parallel: standard_parallel.clone(),
            scale_factor_at_projection_origin,
            false_easting,
            false_northing,
        },
        "oblique_mercator" => CfGridMapping::ObliqueMercator {
            azimuth_of_central_line: scalar_param(&numeric_params, "azimuth_of_central_line"),
            latitude_of_projection_origin,
            longitude_of_projection_origin,
            scale_factor_at_projection_origin,
            false_easting,
            false_northing,
        },
        "orthographic" => CfGridMapping::Orthographic {
            longitude_of_projection_origin,
            latitude_of_projection_origin,
            false_easting,
            false_northing,
        },
        "polar_stereographic" => CfGridMapping::PolarStereographic {
            straight_vertical_longitude_from_pole,
            latitude_of_projection_origin,
            standard_parallel: standard_parallel.clone(),
            scale_factor_at_projection_origin,
            false_easting,
            false_northing,
        },
        "rotated_latitude_longitude" => CfGridMapping::RotatedLatitudeLongitude {
            grid_north_pole_latitude,
            grid_north_pole_longitude,
            north_pole_grid_longitude,
        },
        "sinusoidal" => CfGridMapping::Sinusoidal {
            longitude_of_central_meridian,
            false_easting,
            false_northing,
        },
        "stereographic" => CfGridMapping::Stereographic {
            longitude_of_projection_origin,
            latitude_of_projection_origin,
            scale_factor_at_projection_origin,
            false_easting,
            false_northing,
        },
        "transverse_mercator" => CfGridMapping::TransverseMercator {
            scale_factor_at_central_meridian: scalar_param(
                &numeric_params,
                "scale_factor_at_central_meridian",
            )
            .or(scale_factor_at_projection_origin),
            longitude_of_central_meridian,
            latitude_of_projection_origin,
            false_easting,
            false_northing,
        },
        "vertical_perspective" => CfGridMapping::VerticalPerspective {
            latitude_of_projection_origin,
            longitude_of_projection_origin,
            perspective_point_height: scalar_param(&numeric_params, "perspective_point_height"),
            false_easting,
            false_northing,
        },
        "healpix" => {
            let refinement_level = scalar_param(&numeric_params, "refinement_level")
                .filter(|v| v.is_finite() && *v >= 0.0 && v.fract() == 0.0)
                .map(|v| v as u32);
            let nside = scalar_param(&numeric_params, "healpix_nside")
                .filter(|v| v.is_finite() && *v > 0.0 && v.fract() == 0.0)
                .map(|v| v as u64);
            CfGridMapping::Healpix {
                refinement_level,
                nside,
                order: str_param(&string_params, "healpix_order"),
                indexing_scheme: str_param(&string_params, "indexing_scheme"),
            }
        }
        other => CfGridMapping::Other {
            name: other.to_string(),
            params: numeric_params.clone(),
        },
    };

    let mut crs = CfCrs {
        grid_mapping_name,
        semi_major_axis,
        semi_minor_axis,
        earth_radius,
        inverse_flattening,
        longitude_of_prime_meridian,
        prime_meridian_name,
        reference_ellipsoid_name,
        horizontal_datum_name,
        towgs84,
        crs_wkt,
        spatial_ref,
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
        grid_mapping,
        numeric_params,
        string_params,
        epsg: None,
    };
    crs.epsg = identify_epsg(&crs);
    crs
}

/// Validate projection-specific CF Appendix F constraints on a parsed [`CfCrs`].
pub fn validate_grid_mapping(crs: &CfCrs) -> Result<()> {
    if let Some(inv_f) = crs.inverse_flattening {
        if !inv_f.is_finite() || inv_f < 0.0 {
            return Err(Error::InvalidData(format!(
                "inverse_flattening must be finite and >= 0 (0 denotes sphere), got {inv_f}"
            )));
        }
    }
    if let Some(r) = crs.earth_radius {
        if !r.is_finite() || r <= 0.0 {
            return Err(Error::InvalidData(format!(
                "earth_radius must be positive and finite, got {r}"
            )));
        }
    }

    match &crs.grid_mapping {
        CfGridMapping::Geostationary {
            perspective_point_height,
            sweep_angle_axis,
            fixed_angle_axis,
            ..
        } => {
            parse_geostationary_axis(sweep_angle_axis.as_deref(), fixed_angle_axis.as_deref())?;
            if let Some(h) = perspective_point_height {
                if !h.is_finite() || *h <= 0.0 {
                    return Err(Error::InvalidData(format!(
                        "geostationary perspective_point_height must be positive, got {h}"
                    )));
                }
            }
        }
        CfGridMapping::VerticalPerspective {
            perspective_point_height: Some(h),
            ..
        } => {
            if !h.is_finite() || *h <= 0.0 {
                return Err(Error::InvalidData(format!(
                    "vertical_perspective perspective_point_height must be positive, got {h}"
                )));
            }
        }
        CfGridMapping::PolarStereographic {
            standard_parallel,
            scale_factor_at_projection_origin,
            ..
        }
        | CfGridMapping::LambertCylindricalEqualArea {
            standard_parallel,
            scale_factor_at_projection_origin,
            ..
        }
        | CfGridMapping::Mercator {
            standard_parallel,
            scale_factor_at_projection_origin,
            ..
        } => {
            if !standard_parallel.is_empty() && scale_factor_at_projection_origin.is_some() {
                return Err(Error::InvalidData(format!(
                    "{} cannot specify both standard_parallel and scale_factor_at_projection_origin",
                    crs.grid_mapping_name
                )));
            }
        }
        CfGridMapping::Healpix {
            refinement_level,
            nside,
            order,
            indexing_scheme,
        } => {
            if let Some(n) = nside {
                if *n == 0 || !n.is_power_of_two() {
                    return Err(Error::InvalidData(format!(
                        "healpix_nside must be a positive power of two, got {n}"
                    )));
                }
            }
            if refinement_level.is_none() && nside.is_none() {
                return Err(Error::InvalidData(
                    "healpix grid mapping requires refinement_level or healpix_nside".to_string(),
                ));
            }
            if let Some(ord) = order.as_deref().or(indexing_scheme.as_deref()) {
                let lower = ord.trim().to_ascii_lowercase();
                if !matches!(lower.as_str(), "ring" | "nested" | "nuniq") {
                    return Err(Error::InvalidData(format!(
                        "unsupported healpix order/indexing_scheme '{ord}'"
                    )));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Parse and validate a CF grid mapping variable.
pub fn parse_grid_mapping_checked(mapping_var: &NcVariable) -> Result<CfCrs> {
    let crs = parse_grid_mapping(mapping_var);
    validate_grid_mapping(&crs)?;
    Ok(crs)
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

    if let Some(pm_lon) = crs.longitude_of_prime_meridian {
        if pm_lon != 0.0 {
            return None;
        }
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
