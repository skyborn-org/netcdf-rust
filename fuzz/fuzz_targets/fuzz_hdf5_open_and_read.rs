#![no_main]

use hdf5_reader::group::Group;
use hdf5_reader::{Hdf5File, OpenOptions, SecurityLimits, SliceInfo, SliceInfoElem};
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_BYTES: usize = 1 << 20;
const MAX_DATASETS: usize = 16;
const MAX_ELEMENTS: u64 = 1 << 16;
const MAX_DEPTH: usize = 4;

fn clamped_slice(shape: &[u64], seed: u8) -> SliceInfo {
    let selections = shape
        .iter()
        .enumerate()
        .map(|(i, &dim)| {
            if dim == 0 {
                return SliceInfoElem::Slice {
                    start: 0,
                    end: 0,
                    step: 1,
                };
            }
            let start = u64::from(seed.wrapping_add(i as u8)) % dim;
            let end = (start + 1 + (u64::from(seed) % dim.min(8))).min(dim);
            let step = 1 + (u64::from(seed >> 2) % 2);
            SliceInfoElem::Slice { start, end, step }
        })
        .collect();
    SliceInfo { selections }
}

fn walk(group: &Group, depth: usize, seed: u8, budget: &mut usize) {
    if depth > MAX_DEPTH {
        return;
    }
    let _ = group.attributes();
    let Ok((groups, datasets)) = group.members() else {
        return;
    };
    for dataset in datasets {
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        let _ = dataset.try_attributes();
        let _ = dataset.chunk_manifest();
        let shape = dataset.shape();
        let elements = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
        if elements.is_some_and(|n| n <= MAX_ELEMENTS) {
            let _ = dataset.read_array::<i8>();
            let _ = dataset.read_array::<u8>();
            let _ = dataset.read_array::<i16>();
            let _ = dataset.read_array::<u16>();
            let _ = dataset.read_array::<i32>();
            let _ = dataset.read_array::<u32>();
            let _ = dataset.read_array::<i64>();
            let _ = dataset.read_array::<u64>();
            let _ = dataset.read_array::<f32>();
            let _ = dataset.read_array::<f64>();
            let _ = dataset.read_strings();
            let _ = dataset.read_raw_bytes();
            let _ = dataset.read_native_bytes();
            if !shape.is_empty() {
                let sel = clamped_slice(shape, seed);
                let _ = dataset.read_slice::<f64>(&sel);
            }
        }
    }
    for child in groups {
        walk(&child, depth + 1, seed, budget);
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let seed = data.first().copied().unwrap_or(0);
    let options = OpenOptions::default().with_security_limits(SecurityLimits::untrusted());
    let Ok(file) = Hdf5File::from_bytes_with_options(data, options) else {
        return;
    };
    if let Ok(root) = file.root_group() {
        let mut budget = MAX_DATASETS;
        walk(&root, 0, seed, &mut budget);
    }
});
