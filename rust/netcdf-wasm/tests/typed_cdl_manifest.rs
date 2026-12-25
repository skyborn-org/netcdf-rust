use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

use netcdf_core::NcAttrValue;
use netcdf_wasm::abi::{
    netcdf_wasm_alloc, netcdf_wasm_binary_len, netcdf_wasm_binary_ptr, netcdf_wasm_dealloc,
    netcdf_wasm_feed_range, netcdf_wasm_last_error_len, netcdf_wasm_pending_len,
    netcdf_wasm_pending_offset, netcdf_wasm_result_len, netcdf_wasm_result_ptr,
    netcdf_wasm_session_free, netcdf_wasm_session_new, netcdf_wasm_stats_json,
    netcdf_wasm_step_chunk_manifest, netcdf_wasm_step_open, netcdf_wasm_step_read_slice,
    netcdf_wasm_step_to_cdl,
};
use netcdf_wasm::{
    AsyncByteRangeReader, AsyncRemoteNetcdfReader, BoxRangeFuture, ByteRangeReader,
    InMemoryByteRangeReader, RemoteNetcdfReader, WasmCdlOptions, WasmChunkManifestReport,
    WasmChunkManifestRequest, WasmRangeConfig, WasmSliceElement, WasmSliceMetaJson,
    WasmSliceValues, WasmTypedSliceRequest,
};
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};

struct AsyncMemReader {
    inner: InMemoryByteRangeReader,
}

impl AsyncMemReader {
    fn new(data: Vec<u8>) -> Self {
        Self {
            inner: InMemoryByteRangeReader::new(data),
        }
    }
}

impl AsyncByteRangeReader for AsyncMemReader {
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
    // SAFETY: `VTABLE` functions are stateless no-ops suitable for polling ready futures.
    unsafe { Waker::from_raw(raw) }
}

fn poll_ready<F: Future>(fut: F) -> F::Output {
    let mut pinned = Box::pin(fut);
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    match Pin::as_mut(&mut pinned).poll(&mut cx) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("async future unexpectedly returned Pending"),
    }
}

fn build_all_dtypes_netcdf4_fixture() -> Vec<u8> {
    let mut writer = NcFileBuilder::new();
    let n = writer.add_dimension("n", 3).unwrap();
    let rows = writer.add_dimension("rows", 2).unwrap();
    let cols = writer.add_dimension("cols", 3).unwrap();
    let strlen = writer.add_dimension("strlen", 5).unwrap();
    writer
        .add_attribute("title", NcAttrValue::Chars("Typed Fixture".into()))
        .unwrap();

    let v_f32 = writer.add_variable::<f32>("v_f32", &[n]).unwrap();
    writer
        .write_variable(v_f32, &[1.5f32, -2.25, 3.75])
        .unwrap();

    let v_f64 = writer.add_variable::<f64>("v_f64", &[n]).unwrap();
    writer
        .write_variable(v_f64, &[10.125f64, -20.5, 30.875])
        .unwrap();

    let v_i8 = writer.add_variable::<i8>("v_i8", &[n]).unwrap();
    writer.write_variable(v_i8, &[-10i8, 0, 120]).unwrap();

    let v_u8 = writer.add_variable::<u8>("v_u8", &[n]).unwrap();
    writer.write_variable(v_u8, &[1u8, 128, 250]).unwrap();

    let v_i16 = writer.add_variable::<i16>("v_i16", &[n]).unwrap();
    writer.set_variable_chunking(v_i16, vec![2]).unwrap();
    writer.set_variable_deflate(v_i16, Some(3), true).unwrap();
    writer.set_variable_fill_value(v_i16, -999i16).unwrap();
    writer
        .add_variable_attribute(v_i16, "scale_factor", NcAttrValue::Doubles(vec![0.5]))
        .unwrap();
    writer.write_variable(v_i16, &[-999i16, 4, -8]).unwrap();

    let v_u16 = writer.add_variable::<u16>("v_u16", &[n]).unwrap();
    writer.write_variable(v_u16, &[10u16, 500, 65000]).unwrap();

    let v_i32 = writer.add_variable::<i32>("v_i32", &[n]).unwrap();
    writer
        .write_variable(v_i32, &[-100_000i32, 0, 100_000])
        .unwrap();

    let v_u32 = writer.add_variable::<u32>("v_u32", &[n]).unwrap();
    writer
        .write_variable(v_u32, &[0u32, 1_000_000, 4_000_000_000])
        .unwrap();

    // Precision > 2^53 to verify BigInt64Array / BigUint64Array lossless path.
    let v_i64 = writer.add_variable::<i64>("v_i64", &[n]).unwrap();
    writer
        .write_variable(
            v_i64,
            &[-9_007_199_254_740_995i64, 0, 9_007_199_254_740_995],
        )
        .unwrap();

    let v_u64 = writer.add_variable::<u64>("v_u64", &[n]).unwrap();
    writer
        .write_variable(v_u64, &[0u64, 42, 18_014_398_509_481_987])
        .unwrap();

    let v_char = writer.add_char_variable("v_char", &[rows, strlen]).unwrap();
    writer
        .write_char_variable(v_char, b"alpha\0\0\0\0\0" /* 10 bytes */)
        .unwrap();

    let v_str = writer.add_string_variable("v_str", &[rows, cols]).unwrap();
    writer
        .write_string_variable(
            v_str,
            &["r0c0", "r0c1", "r0c2", "r1c0", "hello UTF-8", "r1c2"],
        )
        .unwrap();

    let (_fmt, bytes) = writer
        .into_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    bytes
}

fn build_classic_record_and_contiguous_fixture() -> Vec<u8> {
    let mut writer = NcFileBuilder::new();
    let rec = writer.add_unlimited_dimension("time").unwrap();
    let x = writer.add_dimension("x", 4).unwrap();

    let coord = writer.add_variable::<f32>("x", &[x]).unwrap();
    writer
        .write_variable(coord, &[0.0f32, 1.0, 2.0, 3.0])
        .unwrap();

    let obs = writer.add_variable::<i32>("obs", &[rec, x]).unwrap();
    writer
        .add_variable_attribute(obs, "units", NcAttrValue::Chars("count".into()))
        .unwrap();
    writer
        .write_variable(obs, &[1i32, 2, 3, 4, 5, 6, 7, 8])
        .unwrap();

    let (_fmt, bytes) = writer.into_vec(NcWriteOptions::classic()).unwrap();
    bytes
}

fn abi_step_loop(handle: u32, bytes: &[u8], mut step: impl FnMut() -> i32) {
    loop {
        let status = step();
        if status == 0 {
            return;
        }
        assert_eq!(status, 1, "unexpected ABI error status {status}");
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
}

fn abi_call_with_json(
    handle: u32,
    bytes: &[u8],
    json: &str,
    mut step_fn: impl FnMut(*const u8, usize) -> i32,
) {
    let ptr = netcdf_wasm_alloc(json.len());
    // SAFETY: `ptr` was allocated for `json.len()` bytes.
    unsafe {
        if !json.is_empty() {
            std::ptr::copy_nonoverlapping(json.as_ptr(), ptr, json.len());
        }
    }
    abi_step_loop(handle, bytes, || step_fn(ptr, json.len()));
    // SAFETY: `ptr` was allocated with `json.len()`.
    unsafe {
        netcdf_wasm_dealloc(ptr, json.len());
    }
}

#[test]
fn preserves_native_numeric_char_and_string_slices() {
    let bytes = build_all_dtypes_netcdf4_fixture();
    let reader = RemoteNetcdfReader::open(
        Arc::new(InMemoryByteRangeReader::new(bytes.clone())),
        WasmRangeConfig::default(),
    )
    .expect("open fixture");

    assert_eq!(
        reader.read_typed_slice("v_f32", &[]).unwrap().values,
        WasmSliceValues::F32(vec![1.5, -2.25, 3.75])
    );
    assert_eq!(
        reader.read_typed_slice("v_f64", &[]).unwrap().values,
        WasmSliceValues::F64(vec![10.125, -20.5, 30.875])
    );
    assert_eq!(
        reader.read_typed_slice("v_i8", &[]).unwrap().values,
        WasmSliceValues::I8(vec![-10, 0, 120])
    );
    assert_eq!(
        reader.read_typed_slice("v_u8", &[]).unwrap().values,
        WasmSliceValues::U8(vec![1, 128, 250])
    );
    assert_eq!(
        reader.read_typed_slice("v_i16", &[]).unwrap().values,
        WasmSliceValues::I16(vec![-999, 4, -8])
    );
    assert_eq!(
        reader.read_typed_slice("v_u16", &[]).unwrap().values,
        WasmSliceValues::U16(vec![10, 500, 65000])
    );
    assert_eq!(
        reader.read_typed_slice("v_i32", &[]).unwrap().values,
        WasmSliceValues::I32(vec![-100_000, 0, 100_000])
    );
    assert_eq!(
        reader.read_typed_slice("v_u32", &[]).unwrap().values,
        WasmSliceValues::U32(vec![0, 1_000_000, 4_000_000_000])
    );
    assert_eq!(
        reader.read_typed_slice("v_i64", &[]).unwrap().values,
        WasmSliceValues::I64(vec![-9_007_199_254_740_995, 0, 9_007_199_254_740_995])
    );
    assert_eq!(
        reader.read_typed_slice("v_u64", &[]).unwrap().values,
        WasmSliceValues::U64(vec![0, 42, 18_014_398_509_481_987])
    );

    let char_slice = reader
        .read_typed_slice(
            "v_char",
            &[
                WasmSliceElement::Index { index: 0 },
                WasmSliceElement::Slice {
                    start: 0,
                    end: Some(5),
                    step: 1,
                },
            ],
        )
        .unwrap();
    assert_eq!(char_slice.dtype, "char");
    assert_eq!(char_slice.output_dtype, "u8");
    assert_eq!(char_slice.shape, vec![5]);
    assert_eq!(char_slice.values, WasmSliceValues::Char(b"alpha".to_vec()));

    let str_slice = reader
        .read_typed_slice(
            "v_str",
            &[
                WasmSliceElement::Index { index: 1 },
                WasmSliceElement::Slice {
                    start: 1,
                    end: Some(3),
                    step: 1,
                },
            ],
        )
        .unwrap();
    assert_eq!(str_slice.dtype, "string");
    assert_eq!(str_slice.output_dtype, "string");
    assert_eq!(str_slice.shape, vec![2]);
    assert_eq!(
        str_slice.values,
        WasmSliceValues::Strings(vec!["hello UTF-8".to_string(), "r1c2".to_string()])
    );

    // CF decode still produces masked/unpacked Float64Array values.
    let cf_i16 = reader
        .read_typed_slice_with_request(&WasmTypedSliceRequest {
            variable: "v_i16".to_string(),
            slices: Vec::new(),
            cf_decode: true,
            mask_default_fill: true,
            as_float64: false,
            raw: false,
        })
        .unwrap();
    assert_eq!(cf_i16.output_dtype, "f64");
    match cf_i16.values {
        WasmSliceValues::F64(vals) => {
            assert!(vals[0].is_nan());
            assert_eq!(vals[1], 2.0);
            assert_eq!(vals[2], -4.0);
        }
        other => panic!("expected F64, got {other:?}"),
    }

    // Async reader parity check.
    let async_reader = AsyncMemReader::new(bytes);
    let async_ds = poll_ready(AsyncRemoteNetcdfReader::open(
        &async_reader,
        WasmRangeConfig::default(),
    ))
    .unwrap();
    let async_str = poll_ready(async_ds.read_typed_slice("v_str", &[])).unwrap();
    assert_eq!(async_str.shape, vec![2, 3]);
    assert_eq!(async_str.values.len(), 6);
}

#[test]
fn abi_roundtrips_typed_slices_strings_and_coercions() {
    let bytes = build_all_dtypes_netcdf4_fixture();
    let total_len = u64::try_from(bytes.len()).unwrap();
    let cfg_json = r#"{"max_range_bytes":1024,"max_total_fetch_bytes":262144,"speculative_prefetch_bytes":256,"block_size":1024}"#;
    let cfg_ptr = netcdf_wasm_alloc(cfg_json.len());
    // SAFETY: `cfg_ptr` was allocated for `cfg_json.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(cfg_json.as_ptr(), cfg_ptr, cfg_json.len());
    }
    // SAFETY: `cfg_ptr` holds `cfg_json.len()` valid UTF-8 bytes.
    let handle = unsafe { netcdf_wasm_session_new(total_len, cfg_ptr, cfg_json.len()) };
    // SAFETY: `cfg_ptr` was allocated with `cfg_json.len()`.
    unsafe {
        netcdf_wasm_dealloc(cfg_ptr, cfg_json.len());
    }
    assert_ne!(handle, 0);

    abi_step_loop(handle, &bytes, || netcdf_wasm_step_open(handle));

    // Native i64 binary buffer preserves >53-bit integer precision and 8-byte alignment.
    abi_call_with_json(handle, &bytes, r#"{"variable":"v_i64"}"#, |ptr, len| {
        // SAFETY: `ptr..ptr+len` holds UTF-8 JSON.
        unsafe { netcdf_wasm_step_read_slice(handle, ptr, len) }
    });
    // SAFETY: result buffer is valid until next ABI call.
    let meta_i64: WasmSliceMetaJson = unsafe {
        serde_json::from_slice(std::slice::from_raw_parts(
            netcdf_wasm_result_ptr(handle),
            netcdf_wasm_result_len(handle),
        ))
    }
    .unwrap();
    assert_eq!(meta_i64.output_dtype, "i64");
    assert_eq!(netcdf_wasm_binary_len(handle), 24);
    assert_eq!((netcdf_wasm_binary_ptr(handle) as usize) % 8, 0);
    // SAFETY: binary buffer holds 3 little-endian i64s.
    let i64_bytes = unsafe {
        std::slice::from_raw_parts(
            netcdf_wasm_binary_ptr(handle),
            netcdf_wasm_binary_len(handle),
        )
    };
    assert_eq!(
        i64::from_le_bytes(i64_bytes[0..8].try_into().unwrap()),
        -9_007_199_254_740_995
    );

    // Explicit `as_float64: true` coerces `v_i16` to f64 without CF decode.
    abi_call_with_json(
        handle,
        &bytes,
        r#"{"variable":"v_i16","as_float64":true}"#,
        |ptr, len| {
            // SAFETY: `ptr..ptr+len` holds UTF-8 JSON.
            unsafe { netcdf_wasm_step_read_slice(handle, ptr, len) }
        },
    );
    // SAFETY: result buffer is valid until next ABI call.
    let meta_f64: WasmSliceMetaJson = unsafe {
        serde_json::from_slice(std::slice::from_raw_parts(
            netcdf_wasm_result_ptr(handle),
            netcdf_wasm_result_len(handle),
        ))
    }
    .unwrap();
    assert_eq!(meta_f64.dtype, "i16");
    assert_eq!(meta_f64.output_dtype, "f64");
    assert_eq!(netcdf_wasm_binary_len(handle), 24);

    // `NC_STRING` slice returns strings in `meta.strings` and empty binary buffer.
    abi_call_with_json(
        handle,
        &bytes,
        r#"{"variable":"v_str","slices":[{"kind":"index","index":1},{"kind":"slice","start":0,"end":2,"step":1}]}"#,
        |ptr, len| {
            // SAFETY: `ptr..ptr+len` holds UTF-8 JSON.
            unsafe { netcdf_wasm_step_read_slice(handle, ptr, len) }
        },
    );
    // SAFETY: result buffer is valid until next ABI call.
    let meta_str: WasmSliceMetaJson = unsafe {
        serde_json::from_slice(std::slice::from_raw_parts(
            netcdf_wasm_result_ptr(handle),
            netcdf_wasm_result_len(handle),
        ))
    }
    .unwrap();
    assert_eq!(meta_str.dtype, "string");
    assert_eq!(meta_str.output_dtype, "string");
    assert_eq!(meta_str.shape, vec![2]);
    assert_eq!(
        meta_str.strings,
        Some(vec!["r1c0".to_string(), "hello UTF-8".to_string()])
    );
    assert_eq!(netcdf_wasm_binary_len(handle), 0);
    assert_eq!(netcdf_wasm_stats_json(handle), 0);
    assert_eq!(netcdf_wasm_last_error_len(), 0);
    netcdf_wasm_session_free(handle);
}

#[test]
fn exports_cdl_header_and_data_sections() {
    let bytes = build_all_dtypes_netcdf4_fixture();
    let reader = RemoteNetcdfReader::open(
        Arc::new(InMemoryByteRangeReader::new(bytes.clone())),
        WasmRangeConfig::default(),
    )
    .expect("open fixture");

    let stats_before = reader.stats();
    let header_cdl = reader
        .to_cdl(&WasmCdlOptions {
            header_only: true,
            special_attrs: true,
            dataset_name: Some("typed_sample".to_string()),
            ..WasmCdlOptions::default()
        })
        .unwrap();
    assert_eq!(
        reader.stats().bytes_fetched,
        stats_before.bytes_fetched,
        "header-only CDL must not trigger extra HTTP Range reads"
    );
    assert!(header_cdl.starts_with("netcdf typed_sample {"));
    assert!(header_cdl.contains("string v_str(rows, cols) ;"));
    assert!(header_cdl.contains("v_i16:_Storage = \"chunked\" ;"));
    assert!(header_cdl.contains(":_Format = \"netCDF-4\" ;"));
    assert!(!header_cdl.contains("data:"));

    let summary_cdl = reader
        .summary()
        .unwrap()
        .to_cdl(&WasmCdlOptions::default())
        .unwrap();
    assert!(summary_cdl.contains("dimensions:"));
    assert!(summary_cdl.contains("int64 v_i64(n) ;"));

    let full_cdl = reader
        .to_cdl(&WasmCdlOptions {
            header_only: false,
            variables: Some(vec!["v_i16".to_string(), "v_str".to_string()]),
            ..WasmCdlOptions::default()
        })
        .unwrap();
    assert!(full_cdl.contains("data:"));
    assert!(full_cdl.contains("v_i16 = _, 4s, -8s ;"));
    assert!(full_cdl
        .contains("v_str = \"r0c0\", \"r0c1\", \"r0c2\", \"r1c0\", \"hello UTF-8\", \"r1c2\" ;"));

    // ABI CDL roundtrip.
    let total_len = u64::try_from(bytes.len()).unwrap();
    // SAFETY: empty config slice is valid.
    let handle = unsafe { netcdf_wasm_session_new(total_len, std::ptr::null(), 0) };
    abi_step_loop(handle, &bytes, || netcdf_wasm_step_open(handle));
    abi_call_with_json(
        handle,
        &bytes,
        r#"{"header_only":false,"variables":["v_f32"]}"#,
        |ptr, len| {
            // SAFETY: `ptr..ptr+len` holds UTF-8 JSON.
            unsafe { netcdf_wasm_step_to_cdl(handle, ptr, len) }
        },
    );
    // SAFETY: result buffer holds UTF-8 CDL.
    let abi_cdl = unsafe {
        std::str::from_utf8(std::slice::from_raw_parts(
            netcdf_wasm_result_ptr(handle),
            netcdf_wasm_result_len(handle),
        ))
        .unwrap()
        .to_string()
    };
    assert!(abi_cdl.contains("v_f32 = 1.5f, -2.25f, 3.75f ;"));
    netcdf_wasm_session_free(handle);
}

#[test]
fn exports_chunk_manifests_for_classic_and_netcdf4() {
    let nc4_bytes = build_all_dtypes_netcdf4_fixture();
    let nc4_reader = RemoteNetcdfReader::open(
        Arc::new(InMemoryByteRangeReader::new(nc4_bytes.clone())),
        WasmRangeConfig::default(),
    )
    .expect("open nc4");

    let single = nc4_reader
        .chunk_manifest(&WasmChunkManifestRequest {
            variable: Some("v_i16".to_string()),
            virtual_chunk_bytes: None,
        })
        .unwrap();
    assert_eq!(single.format, "netcdf4");
    assert_eq!(single.manifests.len(), 1);
    let m = &single.manifests[0];
    assert_eq!(m.variable, "v_i16");
    assert_eq!(m.layout, "chunked");
    assert_eq!(m.chunk_shape, vec![2]);
    assert_eq!(m.chunk_grid_shape, vec![2]);
    assert_eq!(m.chunks.len(), 2);
    assert!(m.chunks.iter().all(|c| c.offset > 0 && c.length > 0));
    assert!(m
        .filters
        .iter()
        .any(|f| f.name.as_deref() == Some("deflate")));
    assert!(m
        .filters
        .iter()
        .any(|f| f.name.as_deref() == Some("shuffle")));

    let classic_bytes = build_classic_record_and_contiguous_fixture();
    let classic_total = u64::try_from(classic_bytes.len()).unwrap();
    // SAFETY: empty config slice is valid.
    let handle = unsafe { netcdf_wasm_session_new(classic_total, std::ptr::null(), 0) };
    abi_step_loop(handle, &classic_bytes, || netcdf_wasm_step_open(handle));
    abi_call_with_json(handle, &classic_bytes, "", |ptr, len| {
        // SAFETY: `ptr..ptr+len` is empty.
        unsafe { netcdf_wasm_step_chunk_manifest(handle, ptr, len) }
    });
    // SAFETY: result buffer holds serialized `WasmChunkManifestReport`.
    let report: WasmChunkManifestReport = unsafe {
        serde_json::from_slice(std::slice::from_raw_parts(
            netcdf_wasm_result_ptr(handle),
            netcdf_wasm_result_len(handle),
        ))
    }
    .unwrap();
    assert_eq!(report.format, "classic");
    assert_eq!(report.manifests.len(), 2);
    let x_man = report.manifests.iter().find(|v| v.variable == "x").unwrap();
    assert_eq!(x_man.layout, "classic_contiguous");
    assert_eq!(x_man.chunks.len(), 1);
    assert_eq!(x_man.chunks[0].length, 16);
    let obs_man = report
        .manifests
        .iter()
        .find(|v| v.variable == "obs")
        .unwrap();
    assert_eq!(obs_man.layout, "classic_record");
    assert_eq!(obs_man.chunks.len(), 2);
    assert!(obs_man.record_stride.unwrap() >= 16);
    netcdf_wasm_session_free(handle);
}
