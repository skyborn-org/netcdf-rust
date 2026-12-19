use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use flate2::write::ZlibEncoder;
use flate2::Compression;
use hdf5_reader::filters::{apply_pipeline_into, FILTER_DEFLATE, FILTER_SHUFFLE};
use hdf5_reader::messages::filter_pipeline::FilterDescription;
use std::io::Write;

struct CountingAllocator;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards allocation and deallocation unchanged to `System`, recording
// only a relaxed atomic counter.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: caller upholds `GlobalAlloc::alloc` contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: caller upholds `GlobalAlloc::dealloc` contract.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: caller upholds `GlobalAlloc::realloc` contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn shuffle_bytes(data: &[u8], element_size: usize) -> Vec<u8> {
    let n_elements = data.len() / element_size;
    let mut output = vec![0u8; data.len()];
    for byte_idx in 0..element_size {
        for elem in 0..n_elements {
            output[byte_idx * n_elements + elem] = data[elem * element_size + byte_idx];
        }
    }
    output
}

#[test]
fn shuffle_deflate_pipeline_reuses_scratch_without_heap_allocations() {
    let n_elements = 256 * 256usize;
    let mut original = Vec::with_capacity(n_elements * 4);
    for i in 0..n_elements {
        let value = (i as f32) * 0.25 - 10.0;
        original.extend_from_slice(&value.to_le_bytes());
    }
    let shuffled = shuffle_bytes(&original, 4);
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(5));
    encoder.write_all(&shuffled).unwrap();
    let compressed = encoder.finish().unwrap();

    let filters = [
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![4],
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![5],
        },
    ];
    let limit = Some(original.len() + 1);
    let mut output = Vec::new();

    // Warm up thread-local inflate state, scratch buffer, and caller output buffer.
    apply_pipeline_into(&compressed, &filters, 0, 4, None, limit, &mut output).unwrap();
    assert_eq!(output, original);

    let before = ALLOC_COUNT.load(Ordering::Relaxed);
    for _ in 0..8 {
        apply_pipeline_into(&compressed, &filters, 0, 4, None, limit, &mut output).unwrap();
    }
    let after = ALLOC_COUNT.load(Ordering::Relaxed);
    assert_eq!(after - before, 0, "steady-state decode must not allocate");
    assert_eq!(output, original);
}
