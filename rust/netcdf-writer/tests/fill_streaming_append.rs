#![cfg(feature = "netcdf4")]

use std::io::Cursor;

use netcdf_reader::{NcFile, NcFormat};
use netcdf_writer::{
    AppendVarSlice, AppendVariableSpec, Nc4Appender, NcAttrValue, NcFileBuilder, NcFillMode,
    NcFillTime, NcType, NcWriteFormat, NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter,
    NC_FILL_FLOAT,
};

fn equal_f32_nan(lhs: &[f32], rhs: &[f32]) -> bool {
    lhs.len() == rhs.len()
        && lhs
            .iter()
            .zip(rhs)
            .all(|(a, b)| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits())
}

fn nc4_opts() -> NcWriteOptions {
    NcWriteOptions {
        format: NcWriteFormat::Nc4,
    }
}

#[test]
fn no_fill_skips_prefill_on_nc4_and_reads_fill_value() {
    let mut builder = NcFileBuilder::new();
    let old = builder.set_fill_off();
    assert_eq!(old, NcFillMode::Fill);
    assert_eq!(builder.fill_mode(), NcFillMode::NoFill);

    let y = builder.add_dimension("y", 128).unwrap();
    let x = builder.add_dimension("x", 128).unwrap();
    let v = builder.add_variable::<f32>("field", &[y, x]).unwrap();
    builder.set_variable_chunking(v, [32, 32]).unwrap();
    builder.set_variable_fill_value(v, -9999.0_f32).unwrap();

    let (_, bytes) = builder.to_vec(nc4_opts()).unwrap();
    assert!(
        bytes.len() < 8192,
        "expected metadata-only NC4 file, got {} bytes",
        bytes.len()
    );

    let nc = NcFile::from_bytes(&bytes).unwrap();
    let arr = nc.read_variable::<f32>("field").unwrap();
    assert_eq!(arr.shape(), &[128, 128]);
    assert!(arr.iter().all(|&val| val == -9999.0_f32));
}

#[test]
fn incremental_unlimited_extent_tracking_handles_many_vars_and_shrinks() {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let lat = builder.add_dimension("lat", 2).unwrap();
    let mut vars = Vec::new();
    for i in 0..64 {
        let v = builder
            .add_variable::<f32>(format!("v{i}"), &[time, lat])
            .unwrap();
        let data = vec![i as f32; 6 * 2];
        builder.write_variable_native(v, &data).unwrap();
        vars.push(v);
    }
    let long_var = builder.add_variable::<f32>("long_v", &[time, lat]).unwrap();
    builder
        .write_variable_native(long_var, &vec![1.0_f32; 10 * 2])
        .unwrap();
    // Overwrite the sole longest variable with fewer records; extent must shrink back to 6.
    builder
        .write_variable_native(long_var, &vec![2.0_f32; 6 * 2])
        .unwrap();

    let mut sink = Cursor::new(Vec::new());
    builder.write_seek(&mut sink, nc4_opts()).unwrap();
    let bytes = sink.into_inner();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(nc.dimension("time").unwrap().size, 6);
    assert_eq!(nc.read_variable::<f32>("long_v").unwrap().shape(), &[6, 2]);
}

#[test]
fn streaming_classic_matches_monolithic_across_formats() {
    let fixed_vals: Vec<f32> = vec![1.0, 2.5, 3.0, 4.5, 5.0, 6.25];
    let rec_vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
    let rec_b: Vec<i16> = (0..6).map(|i| i as i16 - 2).collect();

    for format in [
        NcWriteFormat::Classic,
        NcWriteFormat::Offset64,
        NcWriteFormat::Cdf5,
    ] {
        let mut mono = NcFileBuilder::new();
        let t = mono.add_unlimited_dimension("time").unwrap();
        let x = mono.add_dimension("x", 3).unwrap();
        let y = mono.add_dimension("y", 2).unwrap();
        let fx = mono.add_variable::<f32>("fx", &[y, x]).unwrap();
        let ra = mono.add_variable::<f32>("ra", &[t, x]).unwrap();
        let rb = mono.add_variable::<i16>("rb", &[t]).unwrap();
        mono.write_variable(fx, &fixed_vals).unwrap();
        mono.write_variable(ra, &rec_vals).unwrap();
        mono.write_variable(rb, &rec_b[..4]).unwrap();
        let (_, mono_bytes) = mono.to_vec(NcWriteOptions { format }).unwrap();

        let mut schema = StreamingNcSchema::new();
        let st = schema.add_unlimited_dimension("time").unwrap();
        let sx = schema.add_dimension("x", 3).unwrap();
        let sy = schema.add_dimension("y", 2).unwrap();
        let sfx = schema.add_variable::<f32>("fx", &[sy, sx]).unwrap();
        let sra = schema.add_variable::<f32>("ra", &[st, sx]).unwrap();
        let srb = schema.add_variable::<i16>("rb", &[st]).unwrap();

        let mut writer = StreamingNetcdfWriter::create(
            Cursor::new(Vec::new()),
            schema,
            NcWriteOptions { format },
        )
        .unwrap();
        writer.write_variable(sfx, &fixed_vals).unwrap();
        writer.write_records(sra, 0, 2, &rec_vals[..6]).unwrap();
        writer.write_records(sra, 2, 2, &rec_vals[6..]).unwrap();
        for (i, &val) in rec_b[..4].iter().enumerate() {
            writer.write_record(srb, i as u64, &[val]).unwrap();
        }
        let stream_bytes = writer.finish().unwrap().into_inner();
        assert_eq!(mono_bytes, stream_bytes);
    }
}

#[test]
fn streaming_classic_no_fill_skips_prefill_on_gaps() {
    let mut schema = StreamingNcSchema::new();
    schema.set_fill_off();
    let t = schema.add_unlimited_dimension("time").unwrap();
    let v = schema.add_variable::<f32>("a", &[t]).unwrap();
    let mut writer =
        StreamingNetcdfWriter::create(Cursor::new(Vec::new()), schema, NcWriteOptions::classic())
            .unwrap();
    // Write record 3 skipping 0..3 under NoFill: unwritten slots stay zero rather than NC_FILL_FLOAT.
    writer.write_record(v, 3, &[9.0_f32]).unwrap();
    let bytes = writer.finish().unwrap().into_inner();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    let arr = nc.read_variable::<f32>("a").unwrap();
    assert_eq!(arr.as_slice_memory_order().unwrap(), &[0.0, 0.0, 0.0, 9.0]);

    // Contrast with default Fill mode: skipped slots carry NC_FILL_FLOAT.
    let mut fill_schema = StreamingNcSchema::new();
    let ft = fill_schema.add_unlimited_dimension("time").unwrap();
    let fv = fill_schema.add_variable::<f32>("a", &[ft]).unwrap();
    let mut fwriter = StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        fill_schema,
        NcWriteOptions::classic(),
    )
    .unwrap();
    fwriter.write_record(fv, 2, &[5.0_f32]).unwrap();
    let fbytes = fwriter.finish().unwrap().into_inner();
    let fnc = NcFile::from_bytes(&fbytes).unwrap();
    let farr = fnc.read_variable::<f32>("a").unwrap();
    assert_eq!(
        farr.as_slice_memory_order().unwrap(),
        &[NC_FILL_FLOAT, NC_FILL_FLOAT, 5.0]
    );
}

#[test]
fn streaming_nc4_matches_monolithic_with_nans_and_filters() {
    let time_vals: Vec<f64> = (0..6).map(|i| i as f64 * 6.0).collect();
    let lat_vals: Vec<f32> = vec![-10.0, 0.0, 10.0, 20.0];
    let temp_vals: Vec<f32> = (0..(6 * 4))
        .map(|i| {
            if i == 5 || i == 17 {
                f32::NAN
            } else {
                280.0 + i as f32
            }
        })
        .collect();

    let mut mono = NcFileBuilder::new();
    let t = mono.add_unlimited_dimension("time").unwrap();
    let lat = mono.add_dimension("lat", 4).unwrap();
    let _hidden = mono.add_unlimited_dimension("ens").unwrap();
    let tv = mono.add_variable::<f64>("time", &[t]).unwrap();
    let lv = mono.add_variable::<f32>("lat", &[lat]).unwrap();
    let temp = mono.add_variable::<f32>("temp", &[t, lat]).unwrap();
    mono.set_variable_chunking(temp, [2, 2]).unwrap();
    mono.set_variable_deflate(temp, Some(4), true).unwrap();
    mono.set_variable_fletcher32(temp, true).unwrap();
    mono.set_variable_fill_time(temp, NcFillTime::IfSet)
        .unwrap();
    mono.write_variable_native(tv, &time_vals).unwrap();
    mono.write_variable_native(lv, &lat_vals).unwrap();
    mono.write_variable_native(temp, &temp_vals).unwrap();
    let (_, mono_bytes) = mono.to_vec(nc4_opts()).unwrap();

    let mut schema = StreamingNcSchema::new();
    let st = schema.add_unlimited_dimension("time").unwrap();
    let slat = schema.add_dimension("lat", 4).unwrap();
    let _shidden = schema.add_unlimited_dimension("ens").unwrap();
    let stv = schema.add_variable::<f64>("time", &[st]).unwrap();
    let slv = schema.add_variable::<f32>("lat", &[slat]).unwrap();
    let stemp = schema.add_variable::<f32>("temp", &[st, slat]).unwrap();
    schema.set_variable_chunking(stemp, [2, 2]).unwrap();
    schema.set_variable_deflate(stemp, Some(4), true).unwrap();
    schema.set_variable_fletcher32(stemp, true).unwrap();
    schema
        .add_attribute("source", NcAttrValue::Chars("streaming".into()))
        .unwrap();

    let mut writer =
        StreamingNetcdfWriter::create(Cursor::new(Vec::new()), schema, nc4_opts()).unwrap();
    assert_eq!(writer.format(), NcFormat::Nc4);
    writer.write_variable(slv, &lat_vals).unwrap();
    writer.write_records(stv, 0, 3, &time_vals[..3]).unwrap();
    writer.write_records(stv, 3, 3, &time_vals[3..]).unwrap();
    writer.write_records(stemp, 0, 2, &temp_vals[..8]).unwrap();
    writer.write_records(stemp, 2, 4, &temp_vals[8..]).unwrap();
    let stream_bytes = writer.finish().unwrap().into_inner();

    let m = NcFile::from_bytes(&mono_bytes).unwrap();
    let s = NcFile::from_bytes(&stream_bytes).unwrap();
    assert_eq!(s.dimension("time").unwrap().size, 6);
    assert_eq!(s.dimension("lat").unwrap().size, 4);
    assert_eq!(
        s.read_variable::<f64>("time")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        m.read_variable::<f64>("time")
            .unwrap()
            .as_slice_memory_order()
            .unwrap()
    );
    assert!(equal_f32_nan(
        s.read_variable::<f32>("temp")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        m.read_variable::<f32>("temp")
            .unwrap()
            .as_slice_memory_order()
            .unwrap()
    ));
}

#[test]
fn nc4_appender_appends_along_dim_updates_region_and_adds_variable() {
    let mut schema = StreamingNcSchema::new();
    let time = schema.add_unlimited_dimension("time").unwrap();
    let lev = schema.add_dimension("lev", 2).unwrap();
    let lat = schema.add_dimension("lat", 3).unwrap();
    let tv = schema.add_variable::<f64>("time", &[time]).unwrap();
    let temp = schema.add_variable::<f32>("t", &[time, lev, lat]).unwrap();
    schema.set_variable_chunking(tv, [2]).unwrap();
    schema.set_variable_chunking(temp, [2, 2, 3]).unwrap();
    schema.set_variable_deflate(temp, Some(4), true).unwrap();
    schema.set_variable_fletcher32(temp, true).unwrap();

    let mut writer =
        StreamingNetcdfWriter::create(Cursor::new(Vec::new()), schema, nc4_opts()).unwrap();
    let times_a: Vec<f64> = (0..6).map(|i| i as f64).collect();
    let temp_a: Vec<f32> = (0..(6 * 2 * 3)).map(|i| 250.0 + i as f32).collect();
    writer.write_records(tv, 0, 6, &times_a).unwrap();
    writer.write_records(temp, 0, 6, &temp_a).unwrap();
    let initial = writer.finish().unwrap().into_inner();

    let mut appender = Nc4Appender::open(Cursor::new(initial)).unwrap();
    assert_eq!(appender.dimension_size("time").unwrap(), 6);
    assert_eq!(appender.variable_shape("t").unwrap(), vec![6, 2, 3]);

    let times_b: Vec<f64> = (6..12).map(|i| i as f64).collect();
    let temp_b: Vec<f32> = (36..72).map(|i| 250.0 + i as f32).collect();
    let times_b_bytes: Vec<u8> = times_b.iter().flat_map(|v| v.to_le_bytes()).collect();
    let temp_b_bytes: Vec<u8> = temp_b.iter().flat_map(|v| v.to_le_bytes()).collect();
    appender
        .append_along_dim(
            "time",
            6,
            &[
                AppendVarSlice::from_le_bytes("time", NcType::Double, &times_b_bytes),
                AppendVarSlice::from_le_bytes("t", NcType::Float, &temp_b_bytes),
            ],
        )
        .unwrap();

    // Partial-chunk region overwrite at t=1, lev=1, lat=1..3.
    appender
        .write_region("t", &[1, 1, 1], &[1, 1, 2], &[500.0_f32, 501.0_f32])
        .unwrap();

    // Add a brand-new compressed variable sharing the extended unlimited dimension.
    let q_spec = AppendVariableSpec::new::<f32>("q", vec!["time".into(), "lat".into()])
        .chunked(vec![3, 3])
        .deflate(4, true)
        .fletcher32(true)
        .attribute("units", NcAttrValue::Chars("kg kg-1".into()));
    let q_vals: Vec<f32> = (0..(12 * 3)).map(|i| i as f32 * 0.001).collect();
    appender.add_variable(&q_spec, &q_vals).unwrap();
    let updated = appender.finish().unwrap().into_inner();

    let nc = NcFile::from_bytes(&updated).unwrap();
    assert_eq!(nc.dimension("time").unwrap().size, 12);
    let read_time = nc.read_variable::<f64>("time").unwrap();
    let exp_time: Vec<f64> = (0..12).map(|i| i as f64).collect();
    assert_eq!(
        read_time.as_slice_memory_order().unwrap(),
        exp_time.as_slice()
    );

    let read_t = nc.read_variable::<f32>("t").unwrap();
    assert_eq!(read_t.shape(), &[12, 2, 3]);
    let mut exp_t: Vec<f32> = (0..72).map(|i| 250.0 + i as f32).collect();
    exp_t[6 + 3 + 1] = 500.0;
    exp_t[6 + 3 + 2] = 501.0;
    assert_eq!(read_t.as_slice_memory_order().unwrap(), exp_t.as_slice());

    let read_q = nc.read_variable::<f32>("q").unwrap();
    assert_eq!(read_q.shape(), &[12, 3]);
    assert_eq!(read_q.as_slice_memory_order().unwrap(), q_vals.as_slice());
}

#[test]
fn nc4_appender_extends_hidden_unlimited_dimension_scale() {
    let mut schema = StreamingNcSchema::new();
    let time = schema.add_unlimited_dimension("time").unwrap();
    let x = schema.add_dimension("x", 4).unwrap();
    let v = schema.add_variable::<i32>("data", &[time, x]).unwrap();
    schema.set_variable_chunking(v, [2, 4]).unwrap();

    let mut writer =
        StreamingNetcdfWriter::create(Cursor::new(Vec::new()), schema, nc4_opts()).unwrap();
    let part1: Vec<i32> = (0..8).collect();
    writer.write_records(v, 0, 2, &part1).unwrap();
    let initial = writer.finish().unwrap().into_inner();

    let mut appender = Nc4Appender::open(Cursor::new(initial)).unwrap();
    let part2: Vec<i32> = (8..20).collect();
    appender.append_variable("time", "data", 3, &part2).unwrap();
    let updated = appender.finish().unwrap().into_inner();

    let nc = NcFile::from_bytes(&updated).unwrap();
    assert_eq!(nc.dimension("time").unwrap().size, 5);
    let expected: Vec<i32> = (0..20).collect();
    assert_eq!(
        nc.read_variable::<i32>("data")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        expected.as_slice()
    );
}
