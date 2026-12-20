//! Integration tests for NetCDF-4 SWMR writer and Onion VFD revision writer.

#![cfg(feature = "netcdf4")]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

use hdf5_reader::vfd::onion::{OnionRevision, OnionStorage};
use hdf5_reader::{Hdf5File, OpenOptions as ReaderOpenOptions};
use netcdf_core::{NcAttrValue, NcAttribute};
use netcdf_writer::{
    Nc4OnionWriter, Nc4SwmrWriter, NcFileBuilder, NcWriteFormat, NcWriteOptions, OnionWriterOptions,
};

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn fnv1a_256(bytes: &[u8]) -> [u8; 32] {
    let mut state = [
        0xcbf2_9ce4_8422_2325u64,
        0x8422_2325_cbf2_9ce4u64,
        0x9e37_79b9_7f4a_7c15u64,
        0xbf58_476d_1ce4_e5b9u64,
    ];
    for (i, &b) in bytes.iter().enumerate() {
        let lane = i & 3;
        state[lane] ^= u64::from(b);
        state[lane] = state[lane].wrapping_mul(0x0000_0100_0000_01b3);
        state[(lane + 1) & 3] ^= state[lane].rotate_left(13);
    }
    let mut out = [0u8; 32];
    for (i, w) in state.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn make_nc4_builder(initial: &[f32], tag: &str) -> NcFileBuilder {
    let mut b = NcFileBuilder::new();
    b.add_attribute("stage", NcAttrValue::Chars(tag.to_string()))
        .unwrap();
    let time = b.add_unlimited_dimension("time").unwrap();
    let var = b.add_variable::<f32>("temp", &[time]).unwrap();
    b.set_variable_chunking(var, [4]).unwrap();
    b.write_variable(var, initial).unwrap();
    b
}

#[test]
fn nc4_swmr_concurrent_append_and_reader_stress() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("live.nc");
    let initial: Vec<f32> = (0..8).map(|i| i as f32).collect();

    let mut writer = Nc4SwmrWriter::create(&path, &make_nc4_builder(&initial, "init")).unwrap();
    writer.enter_swmr_write().unwrap();
    assert!(writer.is_swmr_active());
    assert_eq!(writer.consistency_flags(), 0x05);

    let done = Arc::new(AtomicBool::new(false));
    let rpath = path.clone();
    let rdone = Arc::clone(&done);
    let reader = thread::spawn(move || {
        let mut h5 = Hdf5File::open_swmr(&rpath).unwrap();
        let mut prev_len = 0usize;
        while !rdone.load(Ordering::Acquire) {
            h5.refresh().unwrap();
            let raw = h5.dataset("temp").unwrap().read_raw_bytes().unwrap();
            let vals = decode_f32_le(&raw);
            assert!(vals.len() >= prev_len);
            for (i, &v) in vals.iter().enumerate() {
                assert_eq!(v, i as f32, "corrupt value at index {i}");
            }
            prev_len = vals.len();
        }
        h5.refresh().unwrap();
        decode_f32_le(&h5.dataset("temp").unwrap().read_raw_bytes().unwrap()).len()
    });

    for step in 0..24usize {
        let start = 8 + step * 4;
        let vals: Vec<f32> = (start..start + 4).map(|i| i as f32).collect();
        writer.append_variable("time", "temp", 4, &vals).unwrap();
        writer.flush().unwrap();
    }

    done.store(true, Ordering::Release);
    let final_len = reader.join().unwrap();
    assert_eq!(final_len, 8 + 24 * 4);
    let _ = writer.close().unwrap();

    let closed = Hdf5File::open(&path).unwrap();
    assert_eq!(closed.consistency_status().raw, 0);
}

#[test]
fn nc4_onion_writer_preserves_origin_and_snapshots() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("versioned.nc");
    let initial: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let (_fmt, origin_bytes) = make_nc4_builder(&initial, "v0")
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    std::fs::write(&path, &origin_bytes).unwrap();
    let origin_digest = fnv1a_256(&origin_bytes);

    let mut onion = Nc4OnionWriter::create(&path, OnionWriterOptions::default()).unwrap();
    onion
        .with_appender(|app| {
            app.append_variable("time", "temp", 2, &[5.0_f32, 6.0])?;
            app.set_attribute(
                None,
                &NcAttribute {
                    name: "stage".into(),
                    value: NcAttrValue::Chars("v1".into()),
                },
            )
        })
        .unwrap();
    assert_eq!(onion.commit("rev1").unwrap(), 1);

    onion
        .with_appender(|app| {
            app.append_variable("time", "temp", 2, &[7.0_f32, 8.0])?;
            app.set_attribute(
                None,
                &NcAttribute {
                    name: "stage".into(),
                    value: NcAttrValue::Chars("v2".into()),
                },
            )
        })
        .unwrap();
    let eof_before_err = onion.logical_eof();
    let err = onion.with_appender(|app| {
        app.append_variable("time", "temp", 2, &[99.0_f32, 100.0])?;
        Err::<(), _>(netcdf_writer::Error::InvalidDefinition(
            "simulated nc4 failure".into(),
        ))
    });
    assert!(matches!(
        err,
        Err(netcdf_writer::Error::InvalidDefinition(_))
    ));
    assert_eq!(onion.logical_eof(), eof_before_err);
    assert_eq!(onion.commit("rev2").unwrap(), 2);
    drop(onion.finish().unwrap());

    let after = std::fs::read(&path).unwrap();
    assert_eq!(fnv1a_256(&after), origin_digest);

    for (rev, exp_len, exp_stage) in [
        (OnionRevision::Number(0), 4usize, "v0"),
        (OnionRevision::Number(1), 6, "v1"),
        (OnionRevision::Number(2), 8, "v2"),
        (OnionRevision::Latest, 8, "v2"),
    ] {
        let h5 = OnionStorage::open_hdf5(&path, rev, ReaderOpenOptions::default()).unwrap();
        let got = decode_f32_le(&h5.dataset("temp").unwrap().read_raw_bytes().unwrap());
        let expected: Vec<f32> = (1..=exp_len).map(|i| i as f32).collect();
        assert_eq!(got, expected);
        let stage = h5
            .root_group()
            .unwrap()
            .attribute("stage")
            .unwrap()
            .read_string()
            .unwrap();
        assert_eq!(stage, exp_stage);
    }
}
