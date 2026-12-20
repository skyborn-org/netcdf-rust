//! WRF global-attribute CRS (`MAP_PROJ`) and Arakawa-C staggering adapters.

use crate::cf::crs::CfCrs;
use crate::error::{Error, Result};
use crate::types::{NcAttribute, NcGroup, NcVariable};

use super::{
    build_crs_from_attrs, f64_attr, f64_vec_attr, find_attr, integer_scalar_i64,
    numeric_scalar_f64, str_attr,
};

/// Configurable constants for translating WRF global projection attributes into [`CfCrs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrfCrsConfig {
    /// Spherical Earth radius in metres used when attributes omit an explicit radius.
    /// Defaults to WRF's standard `EARTH_RADIUS_M` (`6_370_000.0` m).
    pub default_earth_radius: f64,
}

impl Default for WrfCrsConfig {
    fn default() -> Self {
        Self {
            default_earth_radius: 6_370_000.0,
        }
    }
}

impl WrfCrsConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.default_earth_radius.is_finite() || self.default_earth_radius <= 0.0 {
            return Err(Error::InvalidData(format!(
                "WRF default_earth_radius must be positive and finite, got {}",
                self.default_earth_radius
            )));
        }
        Ok(())
    }
}

/// Extract a validated [`CfCrs`] from WRF global attributes using [`WrfCrsConfig::default`].
///
/// Returns `Ok(None)` when `MAP_PROJ` is absent.
pub fn extract_wrf_crs(root_attrs: &[NcAttribute]) -> Result<Option<CfCrs>> {
    extract_wrf_crs_with_config(root_attrs, &WrfCrsConfig::default())
}

/// Extract a validated [`CfCrs`] from WRF global attributes using explicit configuration.
///
/// Supports `MAP_PROJ` values:
/// - `1`: Lambert Conformal Conic (`lambert_conformal_conic`)
/// - `2`: Polar Stereographic (`polar_stereographic`)
/// - `3`: Mercator (`mercator`)
/// - `6`: Cylindrical Equidistant (`latitude_longitude`, or
///   `rotated_latitude_longitude` when `POLE_LAT != 90` or `POLE_LON != 0`)
pub fn extract_wrf_crs_with_config(
    root_attrs: &[NcAttribute],
    config: &WrfCrsConfig,
) -> Result<Option<CfCrs>> {
    config.validate()?;
    let Some(map_proj) = integer_scalar_i64(root_attrs, "MAP_PROJ")? else {
        return Ok(None);
    };

    let cen_lat = numeric_scalar_f64(root_attrs, "CEN_LAT")?;
    let cen_lon = numeric_scalar_f64(root_attrs, "CEN_LON")?;
    let moad_cen_lat = numeric_scalar_f64(root_attrs, "MOAD_CEN_LAT")?;
    let stand_lon = numeric_scalar_f64(root_attrs, "STAND_LON")?;
    let truelat1 = numeric_scalar_f64(root_attrs, "TRUELAT1")?;
    let truelat2 = numeric_scalar_f64(root_attrs, "TRUELAT2")?;
    let pole_lat = numeric_scalar_f64(root_attrs, "POLE_LAT")?;
    let pole_lon = numeric_scalar_f64(root_attrs, "POLE_LON")?;
    let dx = numeric_scalar_f64(root_attrs, "DX")?;
    let dy = numeric_scalar_f64(root_attrs, "DY")?;
    let earth_radius =
        numeric_scalar_f64(root_attrs, "EARTH_RADIUS")?.unwrap_or(config.default_earth_radius);

    for (label, val) in [("DX", dx), ("DY", dy)] {
        if let Some(v) = val {
            if v <= 0.0 {
                return Err(Error::InvalidData(format!(
                    "WRF attribute '{label}' must be positive, got {v}"
                )));
            }
        }
    }

    let mut attrs = vec![
        f64_attr("earth_radius", earth_radius),
        f64_attr("MAP_PROJ", map_proj as f64),
    ];

    match map_proj {
        1 => {
            attrs.push(str_attr("grid_mapping_name", "lambert_conformal_conic"));
            let sp1 = truelat1.ok_or_else(|| {
                Error::InvalidData("WRF MAP_PROJ=1 (LCC) requires TRUELAT1".into())
            })?;
            let parallels = match truelat2 {
                Some(sp2) => vec![sp1, sp2],
                None => vec![sp1],
            };
            attrs.push(f64_vec_attr("standard_parallel", parallels));
            let lon0 = stand_lon.or(cen_lon).ok_or_else(|| {
                Error::InvalidData("WRF MAP_PROJ=1 (LCC) requires STAND_LON or CEN_LON".into())
            })?;
            let lat0 = moad_cen_lat.or(cen_lat).ok_or_else(|| {
                Error::InvalidData("WRF MAP_PROJ=1 (LCC) requires MOAD_CEN_LAT or CEN_LAT".into())
            })?;
            attrs.push(f64_attr("longitude_of_central_meridian", lon0));
            attrs.push(f64_attr("latitude_of_projection_origin", lat0));
        }
        2 => {
            attrs.push(str_attr("grid_mapping_name", "polar_stereographic"));
            let lon0 = stand_lon.or(cen_lon).ok_or_else(|| {
                Error::InvalidData(
                    "WRF MAP_PROJ=2 (Polar Stereographic) requires STAND_LON or CEN_LON".into(),
                )
            })?;
            let lat_ts = truelat1.or(cen_lat).ok_or_else(|| {
                Error::InvalidData(
                    "WRF MAP_PROJ=2 (Polar Stereographic) requires TRUELAT1 or CEN_LAT".into(),
                )
            })?;
            attrs.push(f64_attr("straight_vertical_longitude_from_pole", lon0));
            attrs.push(f64_attr(
                "latitude_of_projection_origin",
                if lat_ts >= 0.0 { 90.0 } else { -90.0 },
            ));
            attrs.push(f64_vec_attr("standard_parallel", vec![lat_ts]));
        }
        3 => {
            attrs.push(str_attr("grid_mapping_name", "mercator"));
            let lon0 = stand_lon.or(cen_lon).ok_or_else(|| {
                Error::InvalidData("WRF MAP_PROJ=3 (Mercator) requires STAND_LON or CEN_LON".into())
            })?;
            attrs.push(f64_attr("longitude_of_projection_origin", lon0));
            if let Some(lat_ts) = truelat1 {
                attrs.push(f64_vec_attr("standard_parallel", vec![lat_ts]));
            }
        }
        6 => {
            let eff_pole_lat = pole_lat.unwrap_or(90.0);
            let eff_pole_lon = pole_lon.unwrap_or(0.0);
            let is_rotated = eff_pole_lat != 90.0 || eff_pole_lon != 0.0;
            if is_rotated {
                attrs.push(str_attr("grid_mapping_name", "rotated_latitude_longitude"));
                attrs.push(f64_attr("grid_north_pole_latitude", eff_pole_lat));
                attrs.push(f64_attr("grid_north_pole_longitude", eff_pole_lon));
                if let Some(rot_lon) = stand_lon {
                    attrs.push(f64_attr("north_pole_grid_longitude", rot_lon));
                }
            } else {
                attrs.push(str_attr("grid_mapping_name", "latitude_longitude"));
            }
        }
        other => {
            return Err(Error::InvalidData(format!(
                "unsupported WRF MAP_PROJ value {other}; expected 1, 2, 3, or 6"
            )));
        }
    }

    for (name, val) in [
        ("CEN_LAT", cen_lat),
        ("CEN_LON", cen_lon),
        ("MOAD_CEN_LAT", moad_cen_lat),
        ("STAND_LON", stand_lon),
        ("TRUELAT1", truelat1),
        ("TRUELAT2", truelat2),
        ("POLE_LAT", pole_lat),
        ("POLE_LON", pole_lon),
        ("DX", dx),
        ("DY", dy),
    ] {
        if let Some(v) = val {
            attrs.push(f64_attr(name, v));
        }
    }

    build_crs_from_attrs("wrf_crs", attrs).map(Some)
}

/// WRF Arakawa-C staggering role declared by a variable's `stagger` attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrfStagger {
    Mass,
    X,
    Y,
    Z,
}

impl WrfStagger {
    /// Parse a WRF `stagger` string (`""`, `"X"`, `"Y"`, or `"Z"`, case-insensitive).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "" => Ok(Self::Mass),
            "X" => Ok(Self::X),
            "Y" => Ok(Self::Y),
            "Z" => Ok(Self::Z),
            other => Err(Error::InvalidData(format!(
                "unsupported WRF stagger value '{other}'; expected '', 'X', 'Y', or 'Z'"
            ))),
        }
    }

    /// Extract [`WrfStagger`] from a variable's `stagger` attribute (defaults to `Mass` if absent).
    pub fn from_variable(var: &NcVariable) -> Result<Self> {
        let Some(attr) = find_attr(&var.attributes, "stagger") else {
            return Ok(Self::Mass);
        };
        let Some(raw) = attr.value.as_string() else {
            return Err(Error::InvalidData(format!(
                "WRF 'stagger' attribute on '{}' must be a string",
                var.name
            )));
        };
        Self::parse(&raw)
    }

    pub fn staggered_dim_name(self) -> Option<&'static str> {
        match self {
            Self::Mass => None,
            Self::X => Some("west_east_stag"),
            Self::Y => Some("south_north_stag"),
            Self::Z => Some("bottom_top_stag"),
        }
    }

    pub fn mass_dim_name(self) -> Option<&'static str> {
        match self {
            Self::Mass => None,
            Self::X => Some("west_east"),
            Self::Y => Some("south_north"),
            Self::Z => Some("bottom_top"),
        }
    }
}

/// Map a standard WRF staggered dimension name to its unstaggered mass dimension name.
pub fn unstagger_dim_name(dim_name: &str) -> Option<&'static str> {
    match dim_name {
        "west_east_stag" => Some("west_east"),
        "south_north_stag" => Some("south_north"),
        "bottom_top_stag" => Some("bottom_top"),
        _ => None,
    }
}

/// Link between a WRF variable's staggered dimension and its unstaggered mass coordinate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrfStaggerLink {
    pub stagger: WrfStagger,
    pub staggered_dim: Option<String>,
    pub mass_dim: Option<String>,
    pub staggered_axis: Option<usize>,
    pub staggered_len: Option<u64>,
    pub mass_len: Option<u64>,
    pub mass_coordinate: Option<String>,
}

/// Resolve Arakawa-C staggering linkage for `var` inside `group`.
///
/// Validates that when both the staggered dimension and its unstaggered mass
/// counterpart exist in `group`, `staggered_len == mass_len + 1`.
pub fn resolve_wrf_stagger(var: &NcVariable, group: &NcGroup) -> Result<WrfStaggerLink> {
    let stagger = WrfStagger::from_variable(var)?;
    let (Some(stag_name), Some(mass_name)) =
        (stagger.staggered_dim_name(), stagger.mass_dim_name())
    else {
        return Ok(WrfStaggerLink {
            stagger,
            staggered_dim: None,
            mass_dim: None,
            staggered_axis: None,
            staggered_len: None,
            mass_len: None,
            mass_coordinate: None,
        });
    };

    let staggered_axis = var.dimensions.iter().position(|d| d.name == stag_name);
    let Some(axis) = staggered_axis else {
        return Err(Error::InvalidData(format!(
            "WRF variable '{}' declares stagger={stagger:?} but lacks dimension '{stag_name}'",
            var.name
        )));
    };
    let staggered_len = Some(var.dimensions[axis].size);
    let mass_len = group
        .dimensions
        .iter()
        .find(|d| d.name == mass_name)
        .map(|d| d.size);

    if let (Some(s_len), Some(m_len)) = (staggered_len, mass_len) {
        let expected = m_len.checked_add(1).ok_or_else(|| {
            Error::InvalidData(format!("WRF dimension '{mass_name}' length overflow"))
        })?;
        if s_len != expected {
            return Err(Error::InvalidData(format!(
                "WRF stagger mismatch for '{}': '{stag_name}' length {s_len} != '{mass_name}' ({m_len}) + 1",
                var.name
            )));
        }
    }

    let mass_coordinate = group
        .variables
        .iter()
        .find(|v| v.is_coordinate_variable_for(mass_name))
        .map(|v| v.name.clone())
        .or_else(|| match stagger {
            WrfStagger::X => group
                .variables
                .iter()
                .find(|v| v.name == "XLONG")
                .map(|v| v.name.clone()),
            WrfStagger::Y => group
                .variables
                .iter()
                .find(|v| v.name == "XLAT")
                .map(|v| v.name.clone()),
            WrfStagger::Z => group
                .variables
                .iter()
                .find(|v| v.name == "ZNU")
                .map(|v| v.name.clone()),
            WrfStagger::Mass => None,
        });

    Ok(WrfStaggerLink {
        stagger,
        staggered_dim: Some(stag_name.to_string()),
        mass_dim: Some(mass_name.to_string()),
        staggered_axis: Some(axis),
        staggered_len,
        mass_len,
        mass_coordinate,
    })
}
