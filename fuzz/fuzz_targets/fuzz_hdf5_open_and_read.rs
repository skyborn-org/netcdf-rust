#![no_main]

use hdf5_reader::{Group, Hdf5File};
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_BYTES: usize = 1 << 20;
const MAX_DATASETS: usize = 16;
const MAX_ELEMENTS: u64 = 1 << 16;
const MAX_DEPTH: usize = 3;

fn walk(group: &Group, depth: usize, budget: &mut usize) {
    if depth > MAX_DEPTH {
        return;
    }
    let Ok((groups, datasets)) = group.members() else {
        return;
    };
    for dataset in datasets {
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        let elements = dataset
            .shape()
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d));
        if elements.is_some_and(|n| n <= MAX_ELEMENTS) {
            let _ = dataset.read_array::<f64>();
            let _ = dataset.read_raw_bytes();
        }
    }
    for child in groups {
        walk(&child, depth + 1, budget);
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_BYTES {
        return;
    }
    let Ok(file) = Hdf5File::from_bytes(data) else {
        return;
    };
    if let Ok(root) = file.root_group() {
        let mut budget = MAX_DATASETS;
        walk(&root, 0, &mut budget);
    }
});
