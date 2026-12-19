#![no_main]

use libfuzzer_sys::fuzz_target;
use netcdf_reader::NcFile;

const MAX_INPUT_BYTES: usize = 1 << 20;
const MAX_VARIABLES: usize = 16;
const MAX_ELEMENTS: u64 = 1 << 16;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let Ok(file) = NcFile::from_bytes(data) else {
        return;
    };
    let _ = file.global_attributes();
    let _ = file.dimensions();
    let Ok(variables) = file.variables() else {
        return;
    };
    for var in variables.iter().take(MAX_VARIABLES) {
        let elements = var.num_elements();
        if elements.is_ok_and(|n| n <= MAX_ELEMENTS) {
            let _ = file.read_variable::<f64>(&var.name);
            let _ = file.read_variable_raw_bytes(&var.name);
        }
    }
});
