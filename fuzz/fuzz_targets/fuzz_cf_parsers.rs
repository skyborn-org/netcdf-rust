#![no_main]

use libfuzzer_sys::fuzz_target;
use netcdf_reader::cf::discover_sgrid_topologies;
use netcdf_reader::cf::lint::{lint_cf, LintOptions};
use netcdf_reader::cf::time::{parse_time_units, CfCalendar};
use netcdf_reader::{NcFile, NcOpenOptions, SecurityLimits};

const MAX_INPUT_BYTES: usize = 1 << 19;
const MAX_VARIABLES: usize = 32;
const MAX_TIME_STR_BYTES: usize = 256;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    if let Ok(text) = std::str::from_utf8(&data[..data.len().min(MAX_TIME_STR_BYTES)]) {
        let _ = parse_time_units(text, CfCalendar::Standard);
        let _ = parse_time_units(text, CfCalendar::NoLeap);
        let _ = parse_time_units(text, CfCalendar::Day360);
    }

    let options = NcOpenOptions::default().with_security_limits(SecurityLimits::untrusted());
    let Ok(file) = NcFile::from_bytes_with_options(data, options) else {
        return;
    };
    let _ = lint_cf(&file, &LintOptions::default());
    let _ = file.cf_coordinate_axes("/");
    let _ = file.cf_time_coordinates_with_errors("/");
    if let Ok(root) = file.root_group() {
        let _ = discover_sgrid_topologies(root);
    }
    if let Ok(variables) = file.variables() {
        for var in variables.iter().take(MAX_VARIABLES) {
            let name = &var.name;
            let _ = file.cf_variable_crs(name);
            let _ = file.cf_variable_grid_mappings(name);
            let _ = file.cf_variable_bounds(name);
            let _ = file.cf_variable_climatology(name);
            let _ = file.cf_variable_cell_methods(name);
            let _ = file.cf_variable_cell_measures(name);
            let _ = file.cf_variable_formula_terms(name);
            let _ = file.cf_variable_flags(name);
            let _ = file.cf_variable_geometry_schema(name);
            let _ = file.cf_variable_subsampling(name);
            let _ = file.cf_variable_ancillary_variables(name);
            let _ = file.cf_variable_time_coordinate(name);
            let _ = file.cf_variable_auxiliary_axes(name);
        }
    }
});
