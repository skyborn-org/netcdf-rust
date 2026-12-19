//! CF Conventions support for NetCDF files.
//!
//! This module provides helpers for interpreting NetCDF data according to
//! the [CF (Climate and Forecast) Conventions](https://cfconventions.org/):
//!
//! - **Axis identification** (`axes`): Determines coordinate variable roles
//!   (T, X, Y, Z) from coordinate variables and their `axis`,
//!   `standard_name`, `units`, and `positive` attributes.
//! - **CRS extraction** (`crs`): Parses `grid_mapping` attributes to extract
//!   projection parameters and identify EPSG codes.
//! - **Time decoding** (`time`): Parses CF time units strings and converts
//!   numeric values to exact CF calendar date-times using pure-Rust calendar
//!   arithmetic.
//! - **Bounds variables** (`bounds`): Resolves cell boundary variables from
//!   the `bounds` attribute on coordinate variables.

pub mod axes;
pub mod bounds;
pub mod crs;
pub mod time;

pub use axes::{
    discover_coordinate_axes, discover_variable_axes, identify_axis, CfAxisType, CfCoordinateAxis,
};
pub use bounds::{find_bounds_variable, find_bounds_variable_in_tree};
pub use crs::{extract_crs, extract_crs_in_tree, CfCrs};
pub use time::{
    decode_time_coordinate_values_exact, decode_time_exact, decode_times_exact,
    discover_time_coordinates, discover_time_coordinates_with_errors,
    discover_variable_time_coordinate, parse_time_units, time_ref_from_variable, CfCalendar,
    CfDate, CfDateTime, CfTimeCoordinate, CfTimeOfDay, CfTimeRef, CfTimeUnit,
};

use crate::types::NcGroup;

/// Groups from the variable's own group up to the root group (nearest first).
pub(crate) fn ancestor_groups<'a>(root: &'a NcGroup, name: &str) -> Vec<&'a NcGroup> {
    let mut path = parent_group_path(name);
    let mut groups = Vec::new();
    loop {
        if let Some(group) = root.group(path) {
            groups.push(group);
        }
        if path.is_empty() {
            break;
        }
        path = path
            .rsplit_once('/')
            .map(|(parent, _)| parent)
            .unwrap_or("");
    }
    groups
}

fn parent_group_path(path: &str) -> &str {
    let trimmed = path.trim_matches('/');
    trimmed
        .rsplit_once('/')
        .map(|(group_path, _)| group_path)
        .unwrap_or("")
}
