use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

use hdf5_reader::Storage;
use netcdf_core::NcAttrValue;
use netcdf_wasm::abi::{
    netcdf_wasm_alloc, netcdf_wasm_binary_len, netcdf_wasm_binary_ptr, netcdf_wasm_dealloc,
    netcdf_wasm_feed_range, netcdf_wasm_last_error_len, netcdf_wasm_last_error_ptr,
    netcdf_wasm_pending_len, netcdf_wasm_pending_offset, netcdf_wasm_result_len,
    netcdf_wasm_result_ptr, netcdf_wasm_seed_prefix, netcdf_wasm_session_free,
    netcdf_wasm_session_new, netcdf_wasm_stats_json, netcdf_wasm_step_open,
    netcdf_wasm_step_read_slice, netcdf_wasm_summary_json,
};
use netcdf_wasm::{
    AsyncByteRangeReader, AsyncRemoteNetcdfReader, BoxRangeFuture, BudgetedRangeStorage,
    ByteRangeReader, InMemoryByteRangeReader, RemoteNetcdfReader, Result, SparseRangeStorage,
    WasmAttrValue, WasmError, WasmRangeConfig, WasmSecurityConfig, WasmSliceElement,
    WasmSliceMetaJson, WasmSliceRequest, WasmSummary,
};
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};

struct MockHttpRangeReader {
    data: Arc<[u8]>,
    requests: Mutex<Vec<(u64, usize)>>,
    short_read_once: AtomicUsize,
}

impl MockHttpRangeReader {
    fn new(data: Vec<u8>) -> Self {
        Self {
            data: Arc::from(data),
            requests: Mutex::new(Vec::new()),
            short_read_once: AtomicUsize::new(0),
        }
    }

    fn with_short_read(data: Vec<u8>) -> Self {
        Self {
            data: Arc::from(data),
            requests: Mutex::new(Vec::new()),
            short_read_once: AtomicUsize::new(1),
        }
    }

    fn recorded_requests(&self) -> Vec<(u64, usize)> {
        self.requests
            .lock()
            .map_or_else(|_| Vec::new(), |g| g.clone())
    }
}

impl ByteRangeReader for MockHttpRangeReader {
    fn total_len(&self) -> u64 {
        u64::try_from(self.data.len()).unwrap_or(u64::MAX)
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        if let Ok(mut guard) = self.requests.lock() {
            guard.push((offset, len));
        }
        let start = usize::try_from(offset).map_err(|_| {
            WasmError::InvalidRangeResponse(format!("offset {offset} exceeds usize"))
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            WasmError::InvalidRangeResponse(format!("range {offset}+{len} overflows"))
        })?;
        let slice = self.data.get(start..end).ok_or_else(|| {
            WasmError::InvalidRangeResponse(format!(
                "requested {offset}..{end} exceeds length {}",
                self.data.len()
            ))
        })?;
        if self.short_read_once.swap(0, Ordering::AcqRel) == 1 && !slice.is_empty() {
            return Ok(slice[..slice.len() - 1].to_vec());
        }
        Ok(slice.to_vec())
    }
}

struct MockAsyncRangeReader {
    inner: MockHttpRangeReader,
}

impl MockAsyncRangeReader {
    fn new(data: Vec<u8>) -> Self {
        Self {
            inner: MockHttpRangeReader::new(data),
        }
    }
}

impl AsyncByteRangeReader for MockAsyncRangeReader {
    fn total_len(&self) -> u64 {
        self.inner.total_len()
    }

    fn read_range<'a>(&'a self, offset: u64, len: usize) -> BoxRangeFuture<'a> {
        Box::pin(async move { self.inner.read_range(offset, len) })
    }
}

fn noop_waker() -> Waker {
    const VTABLE: RawWakerVTable =
        RawWakerVTable::new(|ptr| RawWaker::new(ptr, &VTABLE), |_| {}, |_| {}, |_| {});
    let raw = RawWaker::new(std::ptr::null(), &VTABLE);
    // SAFETY: `VTABLE` functions are stateless no-ops suitable for single-step polling of ready futures.
    unsafe { Waker::from_raw(raw) }
}

fn poll_ready<F: Future>(fut: F) -> F::Output {
    let mut pinned = Box::pin(fut);
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    match Pin::as_mut(&mut pinned).poll(&mut cx) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("mock async future unexpectedly returned Pending"),
    }
}

fn build_classic_2d_fixture() -> Vec<u8> {
    let mut writer = NcFileBuilder::new();
    let time_dim = writer.add_dimension("time", 3).unwrap();
    let lat_dim = writer.add_dimension("lat", 4).unwrap();
    let lon_dim = writer.add_dimension("lon", 5).unwrap();
    writer
        .add_attribute("title", NcAttrValue::Chars("Classic Range Fixture".into()))
        .unwrap();

    let lat_var = writer.add_variable::<f32>("lat", &[lat_dim]).unwrap();
    writer
        .write_variable(lat_var, &[-45.0f32, -15.0, 15.0, 45.0])
        .unwrap();

    let temp = writer
        .add_variable::<f32>("temp", &[time_dim, lat_dim, lon_dim])
        .unwrap();
    writer
        .add_variable_attribute(temp, "units", NcAttrValue::Chars("K".into()))
        .unwrap();
    let values: Vec<f32> = (0..(3 * 4 * 5)).map(|i| 270.0 + i as f32 * 0.5).collect();
    writer.write_variable(temp, &values).unwrap();

    let (_fmt, bytes) = writer.into_vec(NcWriteOptions::classic()).unwrap();
    bytes
}

fn build_netcdf4_chunked_fixture() -> Vec<u8> {
    let mut writer = NcFileBuilder::new();
    let t_dim = writer.add_dimension("time", 4).unwrap();
    let y_dim = writer.add_dimension("y", 6).unwrap();
    let x_dim = writer.add_dimension("x", 8).unwrap();
    writer
        .add_attribute("Conventions", NcAttrValue::Chars("CF-1.8".into()))
        .unwrap();
    writer.add_group("diagnostics").unwrap();
    writer
        .add_group_attribute(
            "diagnostics",
            "note",
            NcAttrValue::Chars("nested-group".into()),
        )
        .unwrap();

    let var = writer
        .add_variable::<i16>("sst", &[t_dim, y_dim, x_dim])
        .unwrap();
    writer.set_variable_chunking(var, vec![2, 3, 4]).unwrap();
    writer.set_variable_deflate(var, Some(4), true).unwrap();
    writer.set_variable_fill_value(var, -9999i16).unwrap();
    writer
        .add_variable_attribute(var, "scale_factor", NcAttrValue::Doubles(vec![0.1]))
        .unwrap();
    writer
        .add_variable_attribute(var, "add_offset", NcAttrValue::Doubles(vec![20.0]))
        .unwrap();

    let mut raw = Vec::with_capacity(4 * 6 * 8);
    for t in 0..4i16 {
        for y in 0..6i16 {
            for x in 0..8i16 {
                if t == 1 && y == 2 && x == 3 {
                    raw.push(-9999i16);
                } else {
                    raw.push(t * 100 + y * 10 + x);
                }
            }
        }
    }
    writer.write_variable(var, &raw).unwrap();

    let nested = writer
        .add_variable_path::<f64>("diagnostics/mean_bias", &[y_dim])
        .unwrap();
    writer
        .write_variable(nested, &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        .unwrap();

    let (_fmt, bytes) = writer
        .into_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    bytes
}

#[test]
fn classic_http_range_summary_and_slice() {
    let bytes = build_classic_2d_fixture();
    let mock = Arc::new(MockHttpRangeReader::new(bytes));
    let config = WasmRangeConfig {
        max_range_bytes: 256,
        max_total_fetch_bytes: 8192,
        speculative_prefetch_bytes: 128,
        block_size: 256,
        ..WasmRangeConfig::default()
    };
    let reader = RemoteNetcdfReader::open(Arc::clone(&mock) as Arc<dyn ByteRangeReader>, config)
        .expect("open classic over HTTP Range");

    let summary = reader.summary().expect("classic summary");
    assert_eq!(summary.format, "classic");
    assert_eq!(summary.all_variables().len(), 2);
    let temp = summary.variable("temp").expect("temp variable present");
    assert_eq!(temp.shape, vec![3, 4, 5]);
    assert_eq!(temp.dtype, "f32");

    let slice = reader
        .read_slice(
            "temp",
            &[
                WasmSliceElement::Index { index: 1 },
                WasmSliceElement::Slice {
                    start: 1,
                    end: Some(3),
                    step: 1,
                },
                WasmSliceElement::Slice {
                    start: 0,
                    end: Some(5),
                    step: 2,
                },
            ],
        )
        .expect("read classic 2D slice");
    assert_eq!(slice.shape, vec![2, 3]);
    // t=1, y=1..3, x=0,2,4 -> linear indices: 1*20 + y*5 + x -> 25,27,29, 30,32,34
    let expected: Vec<f64> = [25, 27, 29, 30, 32, 34]
        .into_iter()
        .map(|i| 270.0 + f64::from(i) * 0.5)
        .collect();
    assert_eq!(slice.values, expected);

    let recorded = mock.recorded_requests();
    assert!(!recorded.is_empty());
    assert!(recorded.iter().all(|&(_off, len)| len <= 256));
    assert!(reader.stats().prefetched_bytes > 0);
}

#[test]
fn netcdf4_chunked_deflate_range_summary_and_cf_slice() {
    let bytes = build_netcdf4_chunked_fixture();
    let total_len = bytes.len();
    let mock = Arc::new(MockHttpRangeReader::new(bytes));
    let config = WasmRangeConfig {
        max_range_bytes: 1024,
        max_total_fetch_bytes: 65_536,
        speculative_prefetch_bytes: 512,
        block_size: 1024,
        ..WasmRangeConfig::default()
    };
    let reader = RemoteNetcdfReader::open(Arc::clone(&mock) as Arc<dyn ByteRangeReader>, config)
        .expect("open netcdf4 over HTTP Range");

    let summary = reader.summary().expect("netcdf4 summary");
    assert_eq!(summary.format, "netcdf4");
    assert_eq!(summary.total_len, total_len as u64);
    assert!(summary.variable("diagnostics/mean_bias").is_some());
    let sst = summary.variable("sst").expect("sst variable present");
    assert_eq!(sst.chunk_shape, Some(vec![2, 3, 4]));

    let slice = reader
        .read_slice_with_request(&WasmSliceRequest {
            variable: "sst".to_string(),
            slices: vec![
                WasmSliceElement::Index { index: 1 },
                WasmSliceElement::Slice {
                    start: 1,
                    end: Some(4),
                    step: 1,
                },
                WasmSliceElement::Slice {
                    start: 2,
                    end: Some(5),
                    step: 1,
                },
            ],
            cf_decode: true,
            mask_default_fill: true,
        })
        .expect("read netcdf4 2D CF slice");
    assert_eq!(slice.shape, vec![3, 3]);
    // At t=1, y=2, x=3 (row=1, col=1 in 3x3), fill value -9999 becomes NaN.
    assert!(slice.values[4].is_nan());
    // At t=1, y=1, x=2 (index 0): raw = 112 -> 112 * 0.1 + 20.0 = 31.2
    assert!((slice.values[0] - 31.2).abs() < 1e-12);
    assert!(mock
        .recorded_requests()
        .iter()
        .all(|&(_o, len)| len <= 1024));
}

#[test]
fn enforces_range_chunk_and_total_fetch_budgets() {
    let bytes = build_classic_2d_fixture();
    let reader = Arc::new(InMemoryByteRangeReader::new(bytes.clone()));

    let tight_single = WasmRangeConfig {
        max_range_bytes: 64,
        max_total_fetch_bytes: 4096,
        speculative_prefetch_bytes: 64,
        block_size: 64,
        ..WasmRangeConfig::default()
    };
    let budgeted = BudgetedRangeStorage::new(
        Arc::clone(&reader) as Arc<dyn ByteRangeReader>,
        tight_single,
    )
    .expect("valid config");
    let err = budgeted
        .fetch_single_range_checked(0, 128)
        .expect_err("single wire request > max_range_bytes must fail");
    assert!(matches!(
        err,
        WasmError::RangeTooLarge {
            requested: 128,
            max_range_bytes: 64
        }
    ));

    let tight_total = WasmRangeConfig {
        max_range_bytes: 128,
        max_total_fetch_bytes: 100,
        speculative_prefetch_bytes: 0,
        block_size: 128,
        ..WasmRangeConfig::default()
    };
    let err = RemoteNetcdfReader::open(reader, tight_total)
        .err()
        .expect("exceeding max_total_fetch_bytes must fail");
    assert!(matches!(err, WasmError::FetchBudgetExceeded { .. }));
}

#[test]
fn rejects_short_http_range_responses() {
    let bytes = build_classic_2d_fixture();
    let mock = Arc::new(MockHttpRangeReader::with_short_read(bytes));
    let config = WasmRangeConfig {
        max_range_bytes: 512,
        max_total_fetch_bytes: 8192,
        speculative_prefetch_bytes: 64,
        block_size: 512,
        ..WasmRangeConfig::default()
    };
    let err = RemoteNetcdfReader::open(mock, config)
        .err()
        .expect("short range read must fail");
    assert!(matches!(err, WasmError::InvalidRangeResponse(_)));
}

#[test]
fn enforces_security_limits_on_untrusted_headers() {
    let bytes = build_netcdf4_chunked_fixture();
    let mock = Arc::new(MockHttpRangeReader::new(bytes.clone()));
    let strict_groups = WasmRangeConfig {
        security: WasmSecurityConfig {
            max_groups: 0,
            ..WasmSecurityConfig::default()
        },
        ..WasmRangeConfig::default()
    };
    let err = RemoteNetcdfReader::open(mock, strict_groups)
        .err()
        .expect("exceeding max_groups must be rejected");
    assert!(matches!(err, WasmError::SecurityLimit(_)));

    let mock_attrs = Arc::new(MockHttpRangeReader::new(bytes));
    let strict_attrs = WasmRangeConfig {
        security: WasmSecurityConfig {
            max_attrs_per_object: 0,
            ..WasmSecurityConfig::default()
        },
        ..WasmRangeConfig::default()
    };
    let err_attrs = RemoteNetcdfReader::open(mock_attrs, strict_attrs)
        .err()
        .expect("exceeding max_attrs_per_object must be rejected");
    assert!(matches!(err_attrs, WasmError::SecurityLimit(_)));
}

#[test]
fn async_replay_fetches_missing_ranges_for_classic_and_netcdf4() {
    for bytes in [build_classic_2d_fixture(), build_netcdf4_chunked_fixture()] {
        let reader = MockAsyncRangeReader::new(bytes);
        let config = WasmRangeConfig {
            max_range_bytes: 256,
            max_total_fetch_bytes: 65_536,
            speculative_prefetch_bytes: 64,
            block_size: 256,
            ..WasmRangeConfig::default()
        };
        let remote =
            poll_ready(AsyncRemoteNetcdfReader::open(&reader, config)).expect("async replay open");
        let summary = remote.summary().expect("async summary");
        let target_var = if summary.format == "classic" {
            "temp"
        } else {
            "sst"
        };
        let slice = poll_ready(remote.read_slice(
            target_var,
            &[
                WasmSliceElement::Index { index: 0 },
                WasmSliceElement::Slice {
                    start: 0,
                    end: Some(2),
                    step: 1,
                },
                WasmSliceElement::Slice {
                    start: 0,
                    end: Some(2),
                    step: 1,
                },
            ],
        ))
        .expect("async replay slice");
        assert_eq!(slice.shape, vec![2, 2]);
        assert!(reader
            .inner
            .recorded_requests()
            .iter()
            .all(|&(_o, len)| len <= 256));
    }
}

#[test]
fn wasm_c_abi_roundtrip_classic_and_netcdf4() {
    for (bytes, var_name, expected_first) in [
        (build_classic_2d_fixture(), "temp", 270.0),
        (
            build_netcdf4_chunked_fixture(),
            "diagnostics/mean_bias",
            0.1,
        ),
    ] {
        let cfg_json = r#"{"max_range_bytes":512,"max_total_fetch_bytes":65536,"speculative_prefetch_bytes":128,"block_size":512}"#;
        let cfg_ptr = netcdf_wasm_alloc(cfg_json.len());
        // SAFETY: `cfg_ptr` was allocated for `cfg_json.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(cfg_json.as_ptr(), cfg_ptr, cfg_json.len());
        }
        let total_len = u64::try_from(bytes.len()).expect("len fits u64");
        // SAFETY: `cfg_ptr` holds `cfg_json.len()` readable UTF-8 bytes.
        let handle = unsafe { netcdf_wasm_session_new(total_len, cfg_ptr, cfg_json.len()) };
        // SAFETY: `cfg_ptr` was allocated with `cfg_json.len()`.
        unsafe {
            netcdf_wasm_dealloc(cfg_ptr, cfg_json.len());
        }
        assert_ne!(handle, 0);

        let seed_ptr = netcdf_wasm_alloc(1);
        // SAFETY: `seed_ptr` was allocated for 1 byte and `bytes` is non-empty.
        unsafe {
            *seed_ptr = bytes[0];
            assert_eq!(netcdf_wasm_seed_prefix(handle, seed_ptr, 1), 0);
            netcdf_wasm_dealloc(seed_ptr, 1);
        }

        let mut first_open_step = true;
        loop {
            let status = netcdf_wasm_step_open(handle);
            if status == 0 {
                break;
            }
            assert_eq!(status, 1, "unexpected open error");
            let off = usize::try_from(netcdf_wasm_pending_offset(handle)).unwrap();
            if first_open_step {
                assert_eq!(off, 1, "initial prefetch must skip already-seeded byte 0");
                first_open_step = false;
            }
            let len = netcdf_wasm_pending_len(handle);
            let slice = &bytes[off..off + len];
            let buf = netcdf_wasm_alloc(len);
            // SAFETY: `buf` was allocated for `len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), buf, len);
                assert_eq!(netcdf_wasm_feed_range(handle, off as u64, buf, len), 0);
                netcdf_wasm_dealloc(buf, len);
            }
        }

        assert_eq!(netcdf_wasm_summary_json(handle), 0);
        let summary_len = netcdf_wasm_result_len(handle);
        let summary_ptr = netcdf_wasm_result_ptr(handle);
        // SAFETY: `summary_ptr..summary_ptr+summary_len` is valid until next ABI call.
        let summary_bytes = unsafe { std::slice::from_raw_parts(summary_ptr, summary_len) };
        let summary: WasmSummary =
            serde_json::from_slice(summary_bytes).expect("valid summary JSON");
        assert!(summary.variable(var_name).is_some());
        if summary.format == "classic" {
            assert!(matches!(
                summary.root.attributes[0].value,
                WasmAttrValue::Text(_)
            ));
        }

        let slices_json = if var_name == "temp" {
            r#"{"variable":"temp","slices":[{"kind":"index","index":0},{"kind":"slice","start":0,"end":2,"step":1},{"kind":"slice","start":0,"end":2,"step":1}]}"#
        } else {
            r#"{"variable":"diagnostics/mean_bias","slices":[{"kind":"slice","start":0,"end":3,"step":1}]}"#
        };
        let req_ptr = netcdf_wasm_alloc(slices_json.len());
        // SAFETY: `req_ptr` was allocated for `slices_json.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(slices_json.as_ptr(), req_ptr, slices_json.len());
        }
        loop {
            // SAFETY: `req_ptr` holds `slices_json.len()` valid UTF-8 bytes.
            let status = unsafe { netcdf_wasm_step_read_slice(handle, req_ptr, slices_json.len()) };
            if status == 0 {
                break;
            }
            assert_eq!(status, 1);
            let off = usize::try_from(netcdf_wasm_pending_offset(handle)).unwrap();
            let len = netcdf_wasm_pending_len(handle);
            let slice = &bytes[off..off + len];
            let buf = netcdf_wasm_alloc(len);
            // SAFETY: `buf` was allocated for `len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), buf, len);
                assert_eq!(netcdf_wasm_feed_range(handle, off as u64, buf, len), 0);
                netcdf_wasm_dealloc(buf, len);
            }
        }
        // SAFETY: `req_ptr` was allocated with `slices_json.len()`.
        unsafe {
            netcdf_wasm_dealloc(req_ptr, slices_json.len());
        }

        let meta_len = netcdf_wasm_result_len(handle);
        let meta_ptr = netcdf_wasm_result_ptr(handle);
        // SAFETY: `meta_ptr..meta_ptr+meta_len` is valid until next ABI call.
        let meta_bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len) };
        let meta: WasmSliceMetaJson = serde_json::from_slice(meta_bytes).expect("slice meta JSON");
        let bin_len = netcdf_wasm_binary_len(handle);
        let bin_ptr = netcdf_wasm_binary_ptr(handle);
        if var_name == "temp" {
            assert_eq!(meta.output_dtype, "f32");
            assert_eq!(bin_len, meta.len * 4);
            // SAFETY: `bin_ptr..bin_ptr+bin_len` holds little-endian `f32` bytes.
            let bin_bytes = unsafe { std::slice::from_raw_parts(bin_ptr, bin_len) };
            let first = f32::from_le_bytes(bin_bytes[0..4].try_into().unwrap());
            assert!((f64::from(first) - expected_first).abs() < 1e-6);
        } else {
            assert_eq!(meta.output_dtype, "f64");
            assert_eq!(bin_len, meta.len * 8);
            // SAFETY: `bin_ptr..bin_ptr+bin_len` holds little-endian `f64` bytes.
            let bin_bytes = unsafe { std::slice::from_raw_parts(bin_ptr, bin_len) };
            let first = f64::from_le_bytes(bin_bytes[0..8].try_into().unwrap());
            assert!((first - expected_first).abs() < 1e-12);
        }

        assert_eq!(netcdf_wasm_stats_json(handle), 0);
        assert_eq!(netcdf_wasm_last_error_len(), 0);
        assert!(netcdf_wasm_last_error_ptr().is_null());
        netcdf_wasm_session_free(handle);
    }
}

#[test]
fn sparse_cache_honors_block_lru_eviction_and_rejects_empty_or_mismatched_feed() {
    let payload: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
    let config = WasmRangeConfig {
        max_range_bytes: 128,
        max_total_fetch_bytes: 4096,
        speculative_prefetch_bytes: 0,
        block_size: 128,
        max_cached_blocks: 2,
        ..WasmRangeConfig::default()
    };
    let sparse = SparseRangeStorage::new(payload.len() as u64, config).unwrap();

    // Empty feed must be rejected rather than looping forever.
    assert!(matches!(
        sparse.insert_fetched_range(0, &[]),
        Err(WasmError::InvalidRangeResponse(_))
    ));

    // Read blocks 0..4 sequentially; LRU capacity (2) must bound resident blocks.
    for blk in 0..4u64 {
        let off = blk * 128;
        assert!(sparse.read_range(off, 128).is_err());
        let (miss_off, miss_len) = sparse.take_pending_miss().expect("pending miss recorded");
        assert_eq!((miss_off, miss_len), (off, 128));

        // Mismatched feed must be rejected without clearing pending miss or corrupting cache.
        assert!(matches!(
            sparse.insert_fetched_range(off, &payload[off as usize..off as usize + 64]),
            Err(WasmError::InvalidRangeResponse(_))
        ));

        sparse
            .insert_fetched_range(
                miss_off,
                &payload[miss_off as usize..miss_off as usize + miss_len],
            )
            .expect("exact range insert succeeds");
        let got = sparse.read_range(off, 128).expect("block hit after feed");
        assert_eq!(got.as_ref(), &payload[off as usize..off as usize + 128]);
        assert!(sparse.cached_block_count() <= 2);
    }
    assert_eq!(sparse.cached_block_count(), 2);
}

#[test]
fn sparse_range_avoids_infinite_loop_on_tight_budget_multi_block_exact_miss() {
    let payload: Vec<u8> = (0..2048u32).map(|i| (i % 251) as u8).collect();

    // 1. MRE from #390: budget (400) < block_size (512), read_range(500, 300) spans blocks 0..=1.
    // Must fetch exact span once and succeed without looping until FetchBudgetExceeded.
    let cfg = WasmRangeConfig {
        block_size: 512,
        max_range_bytes: 512,
        max_total_fetch_bytes: 400,
        speculative_prefetch_bytes: 0,
        ..WasmRangeConfig::default()
    };
    let sparse = SparseRangeStorage::new(payload.len() as u64, cfg).unwrap();
    let mut requests = Vec::new();
    let got = loop {
        match sparse.read_range(500, 300) {
            Ok(buf) => break buf,
            Err(_) => {
                if let Some(err) = sparse.take_last_error() {
                    panic!("unexpected error: {err}");
                }
                let (off, len) = sparse.take_pending_miss().expect("pending miss");
                requests.push((off, len));
                assert!(
                    requests.len() <= 2,
                    "must not spin on repeated misses: {requests:?}"
                );
                sparse
                    .insert_fetched_range(off, &payload[off as usize..off as usize + len])
                    .expect("insert fetched range");
            }
        }
    };
    assert_eq!(got.as_ref(), &payload[500..800]);
    assert_eq!(requests, vec![(500, 300)]);
    assert_eq!(sparse.stats().bytes_fetched, 300);

    // 2. Budget strictly below total_min_needed (250 < 300): must fail immediately on first call
    // with FetchBudgetExceeded instead of issuing repeated partial misses.
    let too_tight_cfg = WasmRangeConfig {
        block_size: 512,
        max_range_bytes: 512,
        max_total_fetch_bytes: 250,
        speculative_prefetch_bytes: 0,
        ..WasmRangeConfig::default()
    };
    let tight = SparseRangeStorage::new(payload.len() as u64, too_tight_cfg).unwrap();
    let Err(err) = tight.read_range(500, 300) else {
        panic!("budget below requested span must fail immediately");
    };
    assert!(matches!(err, hdf5_reader::error::Error::ResourceLimit(_)));
    assert!(tight.take_pending_miss().is_none());
    assert!(matches!(
        tight.take_last_error(),
        Some(WasmError::FetchBudgetExceeded {
            requested: 300,
            fetched: 0,
            max_total_fetch_bytes: 250,
        })
    ));
    assert_eq!(tight.stats().bytes_fetched, 0);

    // 3. Mixed whole-block + exact-miss fallback: budget 850 allows block 0 (512) + exact tail (288).
    let mixed_cfg = WasmRangeConfig {
        block_size: 512,
        max_range_bytes: 512,
        max_total_fetch_bytes: 850,
        speculative_prefetch_bytes: 0,
        ..WasmRangeConfig::default()
    };
    let mixed = SparseRangeStorage::new(payload.len() as u64, mixed_cfg).unwrap();
    let mut mixed_reqs = Vec::new();
    let got_mixed = loop {
        match mixed.read_range(500, 300) {
            Ok(buf) => break buf,
            Err(_) => {
                if let Some(err) = mixed.take_last_error() {
                    panic!("unexpected mixed error: {err}");
                }
                let (off, len) = mixed.take_pending_miss().expect("pending miss");
                mixed_reqs.push((off, len));
                assert!(mixed_reqs.len() <= 2, "must not spin: {mixed_reqs:?}");
                mixed
                    .insert_fetched_range(off, &payload[off as usize..off as usize + len])
                    .expect("insert range");
            }
        }
    };
    assert_eq!(got_mixed.as_ref(), &payload[500..800]);
    assert_eq!(mixed_reqs, vec![(0, 512), (512, 288)]);

    // 4. Cached middle block splitting two exact-miss ends (500..512 + cached block 1 + 1024..1040).
    let split_cfg = WasmRangeConfig {
        block_size: 512,
        max_range_bytes: 512,
        max_total_fetch_bytes: 600,
        speculative_prefetch_bytes: 0,
        max_cached_blocks: 3,
        ..WasmRangeConfig::default()
    };
    let split = SparseRangeStorage::new(payload.len() as u64, split_cfg).unwrap();
    assert!(split.read_range(512, 512).is_err());
    assert_eq!(split.take_pending_miss(), Some((512, 512)));
    split
        .insert_fetched_range(512, &payload[512..1024])
        .unwrap();
    let mut split_reqs = Vec::new();
    let got_split = loop {
        match split.read_range(500, 540) {
            Ok(buf) => break buf,
            Err(_) => {
                if let Some(err) = split.take_last_error() {
                    panic!("unexpected split error: {err}");
                }
                let (off, len) = split.take_pending_miss().expect("pending miss");
                split_reqs.push((off, len));
                assert!(split_reqs.len() <= 2, "must not spin: {split_reqs:?}");
                split
                    .insert_fetched_range(off, &payload[off as usize..off as usize + len])
                    .expect("insert range");
            }
        }
    };
    assert_eq!(got_split.as_ref(), &payload[500..1040]);
    assert_eq!(split_reqs, vec![(500, 12), (1024, 16)]);

    // 5. Scenario A: adjacent exact spans [500..600) + [600..700) coalesce and serve [500..700)
    // as a 100% cache hit even when remaining_budget (50) < requested length (200).
    let adj_cfg = WasmRangeConfig {
        block_size: 512,
        max_range_bytes: 512,
        max_total_fetch_bytes: 250,
        speculative_prefetch_bytes: 0,
        ..WasmRangeConfig::default()
    };
    let adj = SparseRangeStorage::new(payload.len() as u64, adj_cfg).unwrap();
    for (off, req_len) in [(500u64, 100usize), (600u64, 100usize)] {
        assert!(adj.read_range(off, req_len).is_err());
        let (miss_off, miss_len) = adj.take_pending_miss().expect("pending miss");
        assert_eq!((miss_off, miss_len), (off, req_len));
        adj.insert_fetched_range(
            miss_off,
            &payload[miss_off as usize..miss_off as usize + miss_len],
        )
        .unwrap();
    }
    assert_eq!(adj.stats().remaining_fetch_budget_bytes, 50);
    let hit = adj
        .read_range(500, 200)
        .expect("adjacent cached exact spans must satisfy combined range");
    assert_eq!(hit.as_ref(), &payload[500..700]);
    assert!(adj.take_pending_miss().is_none());
    assert_eq!(adj.stats().bytes_fetched, 200);

    // 6. Scenario B: overlapping exact span [500..600) leaves only [600..650) uncached,
    // so read_range(550, 100) with remaining_budget=50 fetches only (600, 50) and succeeds.
    let ov_cfg = WasmRangeConfig {
        block_size: 512,
        max_range_bytes: 512,
        max_total_fetch_bytes: 150,
        speculative_prefetch_bytes: 0,
        ..WasmRangeConfig::default()
    };
    let ov = SparseRangeStorage::new(payload.len() as u64, ov_cfg).unwrap();
    assert!(ov.read_range(500, 100).is_err());
    assert_eq!(ov.take_pending_miss(), Some((500, 100)));
    ov.insert_fetched_range(500, &payload[500..600]).unwrap();
    assert_eq!(ov.stats().remaining_fetch_budget_bytes, 50);

    assert!(ov.read_range(550, 100).is_err());
    assert!(ov.take_last_error().is_none());
    assert_eq!(ov.take_pending_miss(), Some((600, 50)));
    ov.insert_fetched_range(600, &payload[600..650]).unwrap();
    let got_ov = ov
        .read_range(550, 100)
        .expect("overlapping exact span + newly fetched tail must succeed");
    assert_eq!(got_ov.as_ref(), &payload[550..650]);
    assert_eq!(ov.stats().bytes_fetched, 150);
}
