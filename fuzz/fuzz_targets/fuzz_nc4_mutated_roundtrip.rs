#![no_main]

use libfuzzer_sys::fuzz_target;
use netcdf_reader::NcFile;
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};

const MAX_INPUT_BYTES: usize = 1 << 12;
const MAX_LEN: u64 = 64;

// Build a small valid NetCDF-4 file, then flip bytes chosen by the fuzzer.
fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES || data.len() < 2 {
        return;
    }
    let len = 1 + u64::from(data[0]) % MAX_LEN;
    let mut builder = NcFileBuilder::new();
    let Ok(dim) = builder.add_dimension("x", len) else {
        return;
    };
    let Ok(var) = builder.add_variable::<f32>("v", &[dim]) else {
        return;
    };
    let _ = builder.set_variable_chunking(var, vec![len]);
    let _ = builder.set_variable_deflate(var, Some(1), data[1] & 1 == 1);
    let values: Vec<f32> = (0..len).map(|i| i as f32).collect();
    if builder.write_variable(var, &values).is_err() {
        return;
    }
    let Ok((_, mut bytes)) = builder.to_vec(NcWriteOptions {
        format: NcWriteFormat::Nc4,
    }) else {
        return;
    };
    for pair in data[2..].chunks_exact(3) {
        let pos = (usize::from(pair[0]) << 8 | usize::from(pair[1])) % bytes.len();
        if let Some(b) = bytes.get_mut(pos) {
            *b ^= pair[2];
        }
    }
    if let Ok(file) = NcFile::from_bytes(&bytes) {
        let _ = file.read_variable::<f32>("v");
    }
});
