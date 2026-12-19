use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use hdf5_reader::filters::{apply_pipeline_into, FILTER_DEFLATE, FILTER_SHUFFLE};
use hdf5_reader::messages::filter_pipeline::FilterDescription;

struct CountingAllocator;

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: delegates every allocation and deallocation directly to `System` and
// only increments a thread-local counter.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.try_with(Cell::get).unwrap_or(false) {
            let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
        }
        // SAFETY: caller upholds `GlobalAlloc::alloc` contract; forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: caller upholds `GlobalAlloc::dealloc` contract; forwarded unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.try_with(Cell::get).unwrap_or(false) {
            let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
        }
        // SAFETY: caller upholds `GlobalAlloc::alloc_zeroed` contract; forwarded unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.try_with(Cell::get).unwrap_or(false) {
            let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
        }
        // SAFETY: caller upholds `GlobalAlloc::realloc` contract; forwarded unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    COUNTING_ENABLED.with(|c| c.set(true));
    let result = f();
    COUNTING_ENABLED.with(|c| c.set(false));
    let allocs = THREAD_ALLOCS.with(Cell::get);
    (result, allocs)
}

/// Minimal stored-block zlib stream (`CM=8, CINFO=7`, `FCHECK=0x9c`, stored
/// DEFLATE blocks with `<= 65535` bytes each, plus Adler-32 trailer).
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x9c];
    let max_block = 65_535usize;
    let mut offset = 0usize;
    loop {
        let end = (offset + max_block).min(data.len());
        let final_bit = u8::from(end == data.len());
        let block = &data[offset..end];
        let len = block.len() as u16;
        out.push(final_bit);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(block);
        offset = end;
        if offset == data.len() {
            break;
        }
    }
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn shuffle_bytes(input: &[u8], elem_size: usize) -> Vec<u8> {
    let count = input.len() / elem_size;
    let mut out = vec![0u8; input.len()];
    for i in 0..count {
        for b in 0..elem_size {
            out[b * count + i] = input[i * elem_size + b];
        }
    }
    out
}

#[test]
fn smaller_chunks_after_larger_chunk_perform_zero_heap_allocations() {
    let large_len = 1_048_576usize;
    let small_len = 65_536usize;
    let large_raw: Vec<u8> = (0..large_len).map(|i| (i.wrapping_mul(31)) as u8).collect();
    let small_raw: Vec<u8> = (0..small_len)
        .map(|i| (i.wrapping_mul(17) ^ 0x5a) as u8)
        .collect();
    let large_shuffled_z = zlib_stored(&shuffle_bytes(&large_raw, 4));
    let small_shuffled_z = zlib_stored(&shuffle_bytes(&small_raw, 4));
    let large_z = zlib_stored(&large_raw);
    let small_z = zlib_stored(&small_raw);

    let shuffle_deflate = [
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![4],
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![1],
        },
    ];
    let deflate_only = [FilterDescription {
        id: FILTER_DEFLATE,
        name: None,
        client_data: vec![1],
    }];

    // Warm up thread-local inflate state, FILTER_SCRATCH, and caller output buffer.
    let mut output = Vec::new();
    apply_pipeline_into(
        &large_shuffled_z,
        &shuffle_deflate,
        0,
        4,
        None,
        Some(large_len),
        &mut output,
    )
    .unwrap();
    assert_eq!(output, large_raw);

    let out_ptr = output.as_ptr();
    let out_cap = output.capacity();
    for _ in 0..8 {
        let (res, allocs) = count_allocs(|| {
            apply_pipeline_into(
                &small_shuffled_z,
                &shuffle_deflate,
                0,
                4,
                None,
                Some(small_len),
                &mut output,
            )
        });
        res.unwrap();
        assert_eq!(allocs, 0, "smaller [shuffle, deflate] chunk allocated");
        assert_eq!(output.as_ptr(), out_ptr);
        assert_eq!(output.capacity(), out_cap);
        assert_eq!(output, small_raw);
    }

    // Same invariant for `[deflate]` fast path with an oversized caller buffer.
    apply_pipeline_into(
        &large_z,
        &deflate_only,
        0,
        4,
        None,
        Some(large_len),
        &mut output,
    )
    .unwrap();
    assert_eq!(output, large_raw);
    let out_ptr = output.as_ptr();
    let out_cap = output.capacity();
    for _ in 0..8 {
        let (res, allocs) = count_allocs(|| {
            apply_pipeline_into(
                &small_z,
                &deflate_only,
                0,
                4,
                None,
                Some(small_len),
                &mut output,
            )
        });
        res.unwrap();
        assert_eq!(allocs, 0, "smaller [deflate] chunk allocated");
        assert_eq!(output.as_ptr(), out_ptr);
        assert_eq!(output.capacity(), out_cap);
        assert_eq!(output, small_raw);
    }

    // Strict max_output_len bound is still enforced without reallocating.
    let (res, allocs) = count_allocs(|| {
        apply_pipeline_into(&small_z, &deflate_only, 0, 4, None, Some(123), &mut output)
    });
    res.unwrap();
    assert_eq!(allocs, 0);
    assert_eq!(output.len(), 123);
    assert_eq!(output, small_raw[..123]);
}
