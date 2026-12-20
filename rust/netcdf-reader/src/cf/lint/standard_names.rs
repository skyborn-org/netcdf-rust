//! Offline CF Standard Name Table loader and curated built-in snapshot.
//!
//! Performs zero runtime network calls. Callers can pass an official CF
//! Standard Name Table XML file via [`StandardNameTable::from_xml_path`] or
//! rely on the compact built-in snapshot for common earth-science variables.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::{Error, Result};

/// Maximum accepted CF Standard Name XML document size (64 MiB guard against untrusted input).
const MAX_XML_BYTES: usize = 64 * 1024 * 1024;

/// Offline mapping of CF `standard_name` identifiers and aliases to canonical units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StandardNameTable {
    entries: BTreeMap<String, String>,
    aliases: BTreeMap<String, String>,
    authoritative: bool,
}

impl StandardNameTable {
    /// Construct an authoritative table from explicit `(standard_name, canonical_units)` pairs.
    pub fn from_entries<I, K, V>(entries: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        Self {
            entries: entries
                .into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
            aliases: BTreeMap::new(),
            authoritative: true,
        }
    }

    /// True when loaded from a caller-supplied full table (unknown names trigger `Error`).
    pub fn is_authoritative(&self) -> bool {
        self.authoritative
    }

    /// Number of canonical entries (excluding aliases).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up the canonical unit string for a `standard_name`, resolving aliases.
    pub fn lookup(&self, name: &str) -> Option<&str> {
        if let Some(units) = self.entries.get(name) {
            return Some(units.as_str());
        }
        let target = self.aliases.get(name)?;
        self.entries.get(target).map(String::as_str)
    }

    /// Load and parse an official CF Standard Name Table XML document from memory.
    pub fn from_xml(xml: &str) -> Result<Self> {
        if xml.len() > MAX_XML_BYTES {
            return Err(Error::InvalidData(format!(
                "CF standard_name XML exceeds {} byte limit",
                MAX_XML_BYTES
            )));
        }
        let mut entries = BTreeMap::new();
        let mut aliases = BTreeMap::new();
        let mut cursor = xml;
        while let Some((attrs, body, rest)) = next_xml_element(cursor, "entry")? {
            cursor = rest;
            if let Some(id) = extract_xml_attr(attrs, "id") {
                let units = extract_xml_element(body, "canonical_units")
                    .map(|s| decode_xml_entities(s.trim()))
                    .unwrap_or_else(|| "1".to_string());
                entries.insert(decode_xml_entities(id), units);
            }
        }

        let mut acur = xml;
        while let Some((attrs, body, rest)) = next_xml_element(acur, "alias")? {
            acur = rest;
            if let (Some(id), Some(target)) = (
                extract_xml_attr(attrs, "id"),
                extract_xml_element(body, "entry_id"),
            ) {
                aliases.insert(decode_xml_entities(id), decode_xml_entities(target.trim()));
            }
        }

        if entries.is_empty() {
            return Err(Error::InvalidData(
                "CF standard_name XML contained zero <entry> elements".to_string(),
            ));
        }
        Ok(Self {
            entries,
            aliases,
            authoritative: true,
        })
    }

    /// Read and parse a CF Standard Name Table XML file from disk.
    pub fn from_xml_path(path: impl AsRef<Path>) -> Result<Self> {
        let content = fs::read_to_string(io_guard::normalize_open_path(path.as_ref()))?;
        Self::from_xml(&content)
    }

    /// Compact curated offline snapshot covering common CF-1.12 variables and coordinates.
    pub fn builtin_snapshot() -> Self {
        let entries = BUILTIN_STANDARD_NAMES
            .iter()
            .map(|&(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Self {
            entries,
            aliases: BTreeMap::new(),
            authoritative: false,
        }
    }
}

fn extract_xml_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=\"");
    let pos = attrs.find(&needle)?;
    let rest = &attrs[pos + needle.len()..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn extract_xml_element<'a>(body: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = body.find(&open)? + open.len();
    let end = body[start..].find(&close)?;
    Some(&body[start..start + end])
}

fn next_xml_element<'a>(
    mut src: &'a str,
    tag: &str,
) -> Result<Option<(&'a str, &'a str, &'a str)>> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    loop {
        let Some(pos) = src.find(&open) else {
            return Ok(None);
        };
        let after_name = &src[pos + open.len()..];
        let Some(delim) = after_name.chars().next() else {
            return Err(Error::InvalidData(format!(
                "unclosed <{tag}> tag in standard_name XML"
            )));
        };
        if !(delim.is_ascii_whitespace() || delim == '>' || delim == '/') {
            src = after_name;
            continue;
        }
        let Some(tag_end) = after_name.find('>') else {
            return Err(Error::InvalidData(format!(
                "unclosed <{tag}> tag in standard_name XML"
            )));
        };
        let raw_attrs = &after_name[..tag_end];
        let rest = &after_name[tag_end + 1..];
        if let Some(attrs) = raw_attrs.strip_suffix('/') {
            return Ok(Some((attrs, "", rest)));
        }
        let Some(body_end) = rest.find(&close) else {
            return Err(Error::InvalidData(format!(
                "missing </{tag}> in standard_name XML"
            )));
        };
        return Ok(Some((
            raw_attrs,
            &rest[..body_end],
            &rest[body_end + close.len()..],
        )));
    }
}

fn decode_xml_entities(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let entity = &rest[pos..];
        if let Some(tail) = entity.strip_prefix("&amp;") {
            out.push('&');
            rest = tail;
        } else if let Some(tail) = entity.strip_prefix("&lt;") {
            out.push('<');
            rest = tail;
        } else if let Some(tail) = entity.strip_prefix("&gt;") {
            out.push('>');
            rest = tail;
        } else if let Some(tail) = entity.strip_prefix("&quot;") {
            out.push('"');
            rest = tail;
        } else if let Some(tail) = entity.strip_prefix("&apos;") {
            out.push('\'');
            rest = tail;
        } else {
            out.push('&');
            rest = &entity[1..];
        }
    }
    out.push_str(rest);
    out
}

/// CF Appendix C standard-name modifiers.
const VALID_MODIFIERS: &[&str] = &[
    "detection_minimum",
    "number_of_observations",
    "standard_error",
    "status_flag",
    "area_type",
    "mean_over_area_type",
];

/// Split a `standard_name` value into `(base_name, optional_modifier)`.
///
/// Returns `None` when more than two whitespace-separated tokens are present.
pub(crate) fn split_standard_name(raw: &str) -> Option<(&str, Option<&str>)> {
    let mut parts = raw.split_whitespace();
    let base = parts.next().unwrap_or("");
    let modifier = parts.next();
    if parts.next().is_some() {
        return None;
    }
    Some((base, modifier))
}

pub(crate) fn is_valid_modifier(modifier: &str) -> bool {
    VALID_MODIFIERS.contains(&modifier)
}

/// Validate CF syntax rules: lowercase ASCII identifier starting with a letter.
pub(crate) fn is_valid_standard_name_syntax(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && !name.ends_with('_')
        && !name.contains("__")
}

/// Canonical units for a curated set of core CF standard names (verified against CF Table).
const BUILTIN_STANDARD_NAMES: &[(&str, &str)] = &[
    ("latitude", "degree_north"),
    ("longitude", "degree_east"),
    ("grid_latitude", "degree"),
    ("grid_longitude", "degree"),
    ("projection_x_coordinate", "m"),
    ("projection_y_coordinate", "m"),
    ("time", "s"),
    ("forecast_reference_time", "s"),
    ("forecast_period", "s"),
    ("altitude", "m"),
    ("height", "m"),
    ("height_above_mean_sea_level", "m"),
    ("depth", "m"),
    ("geopotential", "m2 s-2"),
    ("geopotential_height", "m"),
    ("surface_altitude", "m"),
    ("air_pressure", "Pa"),
    ("air_pressure_at_mean_sea_level", "Pa"),
    ("air_pressure_at_sea_level", "Pa"),
    ("surface_air_pressure", "Pa"),
    ("air_temperature", "K"),
    ("air_potential_temperature", "K"),
    ("dew_point_temperature", "K"),
    ("surface_temperature", "K"),
    ("sea_surface_temperature", "K"),
    ("sea_water_temperature", "K"),
    ("sea_water_potential_temperature", "K"),
    ("sea_water_salinity", "0.001"),
    ("sea_surface_height", "m"),
    ("sea_surface_height_above_geoid", "m"),
    ("specific_humidity", "1"),
    ("relative_humidity", "1"),
    ("mole_fraction_of_carbon_dioxide_in_air", "1"),
    ("eastward_wind", "m s-1"),
    ("northward_wind", "m s-1"),
    ("upward_air_velocity", "m s-1"),
    ("lagrangian_tendency_of_air_pressure", "Pa s-1"),
    ("wind_speed", "m s-1"),
    ("wind_from_direction", "degree"),
    ("eastward_sea_water_velocity", "m s-1"),
    ("northward_sea_water_velocity", "m s-1"),
    ("air_density", "kg m-3"),
    ("sea_water_density", "kg m-3"),
    ("precipitation_amount", "kg m-2"),
    ("precipitation_flux", "kg m-2 s-1"),
    ("convective_precipitation_flux", "kg m-2 s-1"),
    ("snowfall_flux", "kg m-2 s-1"),
    ("water_evaporation_flux", "kg m-2 s-1"),
    ("atmosphere_water_vapor_content", "kg m-2"),
    ("cloud_area_fraction", "1"),
    ("land_area_fraction", "1"),
    ("sea_area_fraction", "1"),
    ("sea_ice_area_fraction", "1"),
    ("surface_downwelling_shortwave_flux_in_air", "W m-2"),
    ("surface_upwelling_shortwave_flux_in_air", "W m-2"),
    ("surface_downwelling_longwave_flux_in_air", "W m-2"),
    ("surface_upwelling_longwave_flux_in_air", "W m-2"),
    ("toa_incoming_shortwave_flux", "W m-2"),
    ("toa_outgoing_shortwave_flux", "W m-2"),
    ("toa_outgoing_longwave_flux", "W m-2"),
    ("surface_upward_sensible_heat_flux", "W m-2"),
    ("surface_upward_latent_heat_flux", "W m-2"),
    ("soil_moisture_content", "kg m-2"),
    ("soil_temperature", "K"),
    ("atmosphere_sigma_coordinate", "1"),
    ("atmosphere_hybrid_sigma_pressure_coordinate", "1"),
    ("atmosphere_hybrid_height_coordinate", "m"),
    ("atmosphere_ln_pressure_coordinate", "1"),
    ("ocean_sigma_coordinate", "1"),
    ("ocean_s_coordinate", "1"),
    ("ocean_s_coordinate_g1", "1"),
    ("ocean_s_coordinate_g2", "1"),
];
