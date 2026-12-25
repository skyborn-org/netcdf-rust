#![no_main]

use hdf5_reader::filters::{
    apply_pipeline_with_limit, FILTER_DEFLATE, FILTER_FCIDECOMP, FILTER_FLETCHER32, FILTER_LZF,
    FILTER_NBIT, FILTER_SCALEOFFSET, FILTER_SHUFFLE,
};
use hdf5_reader::messages::filter_pipeline::FilterDescription;
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_BYTES: usize = 1 << 16;
const MAX_OUTPUT_BYTES: usize = 1 << 22;
const IDS: [u16; 7] = [
    FILTER_DEFLATE,
    FILTER_SHUFFLE,
    FILTER_FLETCHER32,
    FILTER_NBIT,
    FILTER_SCALEOFFSET,
    FILTER_LZF,
    FILTER_FCIDECOMP,
];

// First bytes select filter id, element size, filter mask and client data.
fuzz_target!(|data: &[u8]| {
    if data.len() < 8 || data.len() > MAX_INPUT_BYTES {
        return;
    }
    let (head, payload) = data.split_at(8);
    let id = IDS[head[0] as usize % IDS.len()];
    let element_size = 1 + (head[1] as usize % 16);
    let filter_mask = u32::from(head[2] & 1);
    let client_data: Vec<u32> = if id == FILTER_FCIDECOMP && (head[2] & 2) == 0 {
        // Exercise raw JPEG-LS bitstream decoding even with empty cd_values.
        Vec::new()
    } else {
        head[3..].iter().map(|&b| u32::from(b)).collect()
    };
    let filters = [FilterDescription {
        id,
        name: None,
        client_data,
    }];
    let _ = apply_pipeline_with_limit(
        payload,
        &filters,
        filter_mask,
        element_size,
        None,
        Some(MAX_OUTPUT_BYTES),
    );
});
