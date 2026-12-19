#![no_main]

use libfuzzer_sys::fuzz_target;
use netcdf_reader::NcFile;

const MAX_INPUT_BYTES: usize = 1 << 18;
const MAX_ELEMENTS: u64 = 1 << 14;
const MAGICS: [&[u8; 4]; 3] = [b"CDF\x01", b"CDF\x02", b"CDF\x05"];

// Force the classic-family header parser by prefixing a valid magic.
fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let selector = data.first().copied().unwrap_or(0) as usize % MAGICS.len();
    let mut buf = Vec::with_capacity(data.len() + 4);
    buf.extend_from_slice(MAGICS[selector]);
    buf.extend_from_slice(data.get(1..).unwrap_or(&[]));
    let Ok(file) = NcFile::from_bytes(&buf) else {
        return;
    };
    if let Ok(variables) = file.variables() {
        for var in variables.iter().take(8) {
            if var.num_elements().is_ok_and(|n| n <= MAX_ELEMENTS) {
                let _ = file.read_variable::<f64>(&var.name);
            }
        }
    }
});
