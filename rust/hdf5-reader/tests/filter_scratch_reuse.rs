use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use hdf5_reader::checksum::fletcher32;
use hdf5_reader::error::Error;
use hdf5_reader::filters::{
    apply_pipeline, apply_pipeline_into, apply_pipeline_with_limit, FilterRegistry, FILTER_DEFLATE,
    FILTER_FLETCHER32, FILTER_SHUFFLE,
};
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

#[test]
fn fletcher32_shuffle_deflate_fast_paths_avoid_steady_state_allocations() {
    let raw_len = 65_536usize;
    let small_len = 8_192usize;
    let raw_large: Vec<u8> = (0..raw_len).map(|i| i.wrapping_mul(29) as u8).collect();
    let raw_small: Vec<u8> = (0..small_len)
        .map(|i| (i.wrapping_mul(13) ^ 0x3c) as u8)
        .collect();

    let append_fletcher = |data: &[u8]| {
        let mut out = data.to_vec();
        out.extend_from_slice(&fletcher32(data).to_le_bytes());
        out
    };

    // NetCDF-4 forward order: [fletcher32, shuffle, deflate].
    let fsd_filters = [
        FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        },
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
    let fsd_large = zlib_stored(&shuffle_bytes(&append_fletcher(&raw_large), 4));
    let fsd_small = zlib_stored(&shuffle_bytes(&append_fletcher(&raw_small), 4));

    let mut output = Vec::new();
    apply_pipeline_into(
        &fsd_large,
        &fsd_filters,
        0,
        4,
        None,
        Some(raw_len),
        &mut output,
    )
    .unwrap();
    assert_eq!(output, raw_large);
    let out_ptr = output.as_ptr();
    let out_cap = output.capacity();
    for _ in 0..8 {
        let (res, allocs) = count_allocs(|| {
            apply_pipeline_into(
                &fsd_small,
                &fsd_filters,
                0,
                4,
                None,
                Some(small_len),
                &mut output,
            )
        });
        res.unwrap();
        assert_eq!(
            allocs, 0,
            "[fletcher32, shuffle, deflate] allocated after warmup"
        );
        assert_eq!(output.as_ptr(), out_ptr);
        assert_eq!(output.capacity(), out_cap);
        assert_eq!(output, raw_small);
    }

    // Corrupt checksum must be rejected cleanly.
    let mut bad_payload = append_fletcher(&raw_small);
    let last = bad_payload.len() - 1;
    bad_payload[last] ^= 0xFF;
    let bad_fsd = zlib_stored(&shuffle_bytes(&bad_payload, 4));
    let err = apply_pipeline_into(
        &bad_fsd,
        &fsd_filters,
        0,
        4,
        None,
        Some(small_len),
        &mut output,
    )
    .unwrap_err();
    assert!(matches!(err, Error::ChecksumMismatch { .. }), "{err:?}");

    // Alternate forward order: [shuffle, deflate, fletcher32].
    let sdf_filters = [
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
        FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        },
    ];
    let sdf_large = append_fletcher(&zlib_stored(&shuffle_bytes(&raw_large, 4)));
    let sdf_small = append_fletcher(&zlib_stored(&shuffle_bytes(&raw_small, 4)));
    apply_pipeline_into(
        &sdf_large,
        &sdf_filters,
        0,
        4,
        None,
        Some(raw_len),
        &mut output,
    )
    .unwrap();
    assert_eq!(output, raw_large);
    let out_ptr = output.as_ptr();
    let out_cap = output.capacity();
    for _ in 0..8 {
        let (res, allocs) = count_allocs(|| {
            apply_pipeline_into(
                &sdf_small,
                &sdf_filters,
                0,
                4,
                None,
                Some(small_len),
                &mut output,
            )
        });
        res.unwrap();
        assert_eq!(
            allocs, 0,
            "[shuffle, deflate, fletcher32] allocated after warmup"
        );
        assert_eq!(output.as_ptr(), out_ptr);
        assert_eq!(output.capacity(), out_cap);
        assert_eq!(output, raw_small);
    }

    // Single [fletcher32] fast path also reuses caller buffer.
    let f_only = [FilterDescription {
        id: FILTER_FLETCHER32,
        name: None,
        client_data: Vec::new(),
    }];
    let f_small = append_fletcher(&raw_small);
    let (res, allocs) = count_allocs(|| {
        apply_pipeline_into(&f_small, &f_only, 0, 4, None, Some(small_len), &mut output)
    });
    res.unwrap();
    assert_eq!(allocs, 0);
    assert_eq!(output, raw_small);
}

#[test]
fn shuffle_filter_honors_client_data_width_and_rejects_zero() {
    let values: Vec<i32> = (1..=16).map(|i| if i == 1 { 999 } else { i }).collect();
    let mut raw = Vec::with_capacity(values.len() * 4);
    for value in values {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    // Deliberately shuffle with width=2 on a 4-byte i32 dataset.
    let shuffled = shuffle_bytes(&raw, 2);
    let compressed = zlib_stored(&shuffled);
    let mut with_checksum = raw.clone();
    with_checksum.extend_from_slice(&fletcher32(&raw).to_le_bytes());
    let fsd_encoded = zlib_stored(&shuffle_bytes(&with_checksum, 2));

    let shuffle_only = [FilterDescription {
        id: FILTER_SHUFFLE,
        name: None,
        client_data: vec![2],
    }];
    let shuffle_deflate = [
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![2],
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![1],
        },
    ];
    let fsd = [
        FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        },
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![2],
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![1],
        },
    ];
    let registry = FilterRegistry::new();
    let mut output = Vec::new();

    // Fast paths and general pipeline must all honor client_data[0] == 2.
    apply_pipeline_into(
        &shuffled,
        &shuffle_only,
        0,
        4,
        None,
        Some(raw.len()),
        &mut output,
    )
    .unwrap();
    assert_eq!(output, raw);
    assert_eq!(
        apply_pipeline(&shuffled, &shuffle_only, 0, 4, Some(&registry)).unwrap(),
        raw
    );
    apply_pipeline_into(
        &compressed,
        &shuffle_deflate,
        0,
        4,
        None,
        Some(raw.len()),
        &mut output,
    )
    .unwrap();
    assert_eq!(output, raw);
    assert_eq!(
        apply_pipeline_with_limit(
            &compressed,
            &shuffle_deflate,
            0,
            4,
            Some(&registry),
            Some(raw.len())
        )
        .unwrap(),
        raw
    );
    apply_pipeline_into(&fsd_encoded, &fsd, 0, 4, None, Some(raw.len()), &mut output).unwrap();
    assert_eq!(output, raw);

    // Explicit width 0 must fail cleanly across every decode path.
    let zero_only = [FilterDescription {
        id: FILTER_SHUFFLE,
        name: None,
        client_data: vec![0],
    }];
    let zero_sd = [
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![0],
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![1],
        },
    ];
    assert!(matches!(
        apply_pipeline_into(
            &shuffled,
            &zero_only,
            0,
            4,
            None,
            Some(raw.len()),
            &mut output
        ),
        Err(Error::InvalidData(_))
    ));
    assert!(matches!(
        apply_pipeline(&shuffled, &zero_only, 0, 4, Some(&registry)),
        Err(Error::InvalidData(_))
    ));
    assert!(matches!(
        apply_pipeline_into(
            &compressed,
            &zero_sd,
            0,
            4,
            None,
            Some(raw.len()),
            &mut output
        ),
        Err(Error::InvalidData(_))
    ));
    assert!(matches!(
        apply_pipeline_with_limit(
            &compressed,
            &zero_sd,
            0,
            4,
            Some(&registry),
            Some(raw.len())
        ),
        Err(Error::InvalidData(_))
    ));
}
