#![no_main]

use libfuzzer_sys::fuzz_target;
use netcdf_reader::{NcFile, NcOpenOptions, NcSliceInfo, NcSliceInfoElem, SecurityLimits};

const MAX_INPUT_BYTES: usize = 1 << 20;
const MAX_VARIABLES: usize = 16;
const MAX_ELEMENTS: u64 = 1 << 16;

fn clamped_slice(shape: &[u64], seed: u8) -> NcSliceInfo {
    let selections = shape
        .iter()
        .enumerate()
        .map(|(i, &dim)| {
            if dim == 0 {
                return NcSliceInfoElem::Slice {
                    start: 0,
                    end: 0,
                    step: 1,
                };
            }
            let start = u64::from(seed.wrapping_add(i as u8)) % dim;
            let end = (start + 1 + (u64::from(seed) % dim.min(8))).min(dim);
            let step = 1 + (u64::from(seed >> 2) % 2);
            NcSliceInfoElem::Slice { start, end, step }
        })
        .collect();
    NcSliceInfo { selections }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let seed = data.first().copied().unwrap_or(0);
    let options = NcOpenOptions::default().with_security_limits(SecurityLimits::untrusted());
    let Ok(file) = NcFile::from_bytes_with_options(data, options) else {
        return;
    };
    let _ = file.global_attributes();
    let _ = file.dimensions();
    let _ = file.chunk_manifests();
    let _ = file.cf_time_coordinates_with_errors("/");
    let _ = file.cf_coordinate_axes("/");
    if let Ok(root) = file.root_group() {
        let _ = netcdf_reader::cf::discover_sgrid_topologies(root);
    }
    let Ok(variables) = file.variables() else {
        return;
    };
    for var in variables.iter().take(MAX_VARIABLES) {
        let name = &var.name;
        let _ = file.chunk_manifest(name);
        let _ = file.cf_variable_crs(name);
        let _ = file.cf_variable_bounds(name);
        let _ = file.cf_variable_time_coordinate(name);
        let _ = file.cf_variable_axes(name);
        let _ = file.cf_variable_geometry_schema(name);
        let _ = file.cf_variable_flags(name);
        let elements = var.num_elements();
        if elements.is_ok_and(|n| n <= MAX_ELEMENTS) {
            let _ = file.read_variable::<i8>(name);
            let _ = file.read_variable::<u8>(name);
            let _ = file.read_variable::<i16>(name);
            let _ = file.read_variable::<u16>(name);
            let _ = file.read_variable::<i32>(name);
            let _ = file.read_variable::<u32>(name);
            let _ = file.read_variable::<i64>(name);
            let _ = file.read_variable::<u64>(name);
            let _ = file.read_variable::<f32>(name);
            let _ = file.read_variable::<f64>(name);
            let _ = file.read_variable_as_strings(name);
            let _ = file.read_variable_user_defined(name);
            let _ = file.read_variable_raw_bytes(name);
            let shape = var.shape();
            if !shape.is_empty() {
                let sel = clamped_slice(&shape, seed);
                let _ = file.read_variable_slice::<f64>(name, &sel);
                let _ = file.read_variable_user_defined_slice(name, &sel);
            }
        }
    }
});
