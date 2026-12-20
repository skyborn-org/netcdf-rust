//! Emit deterministic classic (CDF-1/2/5) and NetCDF-4 parity fixtures plus a
//! JSON manifest containing exact expected little-endian raw bytes so Python
//! oracle checks can verify both readers against the writer ground truth.

use std::error::Error;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use netcdf_writer::{
    AppendVarSlice, AppendVariableSpec, Nc4Appender, NcAttrValue, NcFileBuilder, NcFillTime,
    NcType, NcWriteFormat, NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter,
};
use serde_json::{json, Value};

fn hex_encode(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(DIGITS[usize::from(b >> 4)]));
        out.push(char::from(DIGITS[usize::from(b & 0x0f)]));
    }
    out
}

trait LeBytes {
    const DTYPE: &'static str;
    fn push_le(self, out: &mut Vec<u8>);
}

macro_rules! impl_le_bytes {
    ($ty:ty, $dtype:literal) => {
        impl LeBytes for $ty {
            const DTYPE: &'static str = $dtype;
            fn push_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
    };
}

impl_le_bytes!(i8, "<i1");
impl_le_bytes!(i16, "<i2");
impl_le_bytes!(i32, "<i4");
impl_le_bytes!(i64, "<i8");
impl_le_bytes!(u8, "<u1");
impl_le_bytes!(u16, "<u2");
impl_le_bytes!(u32, "<u4");
impl_le_bytes!(u64, "<u8");
impl_le_bytes!(f32, "<f4");
impl_le_bytes!(f64, "<f8");

fn var_manifest<T: LeBytes + Copy>(
    group: Option<&str>,
    name: &str,
    shape: &[usize],
    values: &[T],
    fill_value: Option<Value>,
    check_slices: bool,
) -> Value {
    var_manifest_with_defined(group, name, shape, values, fill_value, check_slices, None)
}

fn var_manifest_with_defined<T: LeBytes + Copy>(
    group: Option<&str>,
    name: &str,
    shape: &[usize],
    values: &[T],
    fill_value: Option<Value>,
    check_slices: bool,
    defined_slice: Option<Vec<[usize; 2]>>,
) -> Value {
    let mut raw = Vec::with_capacity(values.len() * std::mem::size_of::<T>());
    for &v in values {
        v.push_le(&mut raw);
    }
    json!({
        "group": group,
        "name": name,
        "dtype": T::DTYPE,
        "shape": shape,
        "raw_le_hex": hex_encode(&raw),
        "fill_value": fill_value,
        "check_slices": check_slices,
        "defined_slice": defined_slice,
    })
}

fn nc4_opts() -> NcWriteOptions {
    NcWriteOptions {
        format: NcWriteFormat::Nc4,
    }
}

fn write_builder(
    dir: &Path,
    filename: &str,
    builder: &NcFileBuilder,
    opts: NcWriteOptions,
) -> Result<(), Box<dyn Error>> {
    let file = File::create(dir.join(filename))?;
    let mut sink = BufWriter::new(file);
    builder.write_seek(&mut sink, opts)?;
    Ok(())
}

fn emit_cdf1(dir: &Path) -> Result<Value, Box<dyn Error>> {
    let mut b = NcFileBuilder::new();
    let time = b.add_unlimited_dimension("time")?;
    let y = b.add_dimension("y", 5)?;
    let x = b.add_dimension("x", 6)?;

    let time_vals: Vec<f64> = (0..4).map(|i| f64::from(i) * 6.0).collect();
    let tv = b.add_variable::<f64>("time", &[time])?;
    b.add_variable_attribute(
        tv,
        "units",
        NcAttrValue::Chars("hours since 2024-01-01 00:00:00".into()),
    )?;
    b.add_variable_attribute(tv, "calendar", NcAttrValue::Chars("standard".into()))?;
    b.write_variable(tv, &time_vals)?;

    let f32_vals: Vec<f32> = (0..120_i32)
        .map(|i| match i {
            7 | 65 => f32::NAN,
            19 | 99 => -9999.0_f32,
            _ => 250.0_f32 + f32::from(i as i16) * 0.25_f32,
        })
        .collect();
    let f32_v = b.add_variable::<f32>("f32_rec", &[time, y, x])?;
    b.set_variable_fill_value(f32_v, -9999.0_f32)?;
    b.write_variable(f32_v, &f32_vals)?;

    let f64_vals: Vec<f64> = (0..30_i32)
        .map(|i| match i {
            3 => f64::NAN,
            11 => f64::INFINITY,
            17 => f64::NEG_INFINITY,
            23 => -1.0e20_f64,
            _ => 1013.25_f64 - f64::from(i) * 0.125_f64,
        })
        .collect();
    let f64_v = b.add_variable::<f64>("f64_fix", &[y, x])?;
    b.set_variable_fill_value(f64_v, -1.0e20_f64)?;
    b.write_variable(f64_v, &f64_vals)?;

    let i32_vals: Vec<i32> = (0..24_i32)
        .map(|i| if i == 5 { -999_999 } else { i * 17 - 100 })
        .collect();
    let i32_v = b.add_variable::<i32>("i32_rec", &[time, x])?;
    b.set_variable_fill_value(i32_v, -999_999_i32)?;
    b.write_variable(i32_v, &i32_vals)?;

    let packed_vals: Vec<i16> = (0..120_i16)
        .map(|i| {
            if i == 13 || i == 88 {
                -32767
            } else {
                i * 11 - 500
            }
        })
        .collect();
    let packed_v = b.add_variable::<i16>("i16_packed", &[time, y, x])?;
    b.set_variable_fill_value(packed_v, -32767_i16)?;
    b.add_variable_attribute(packed_v, "scale_factor", NcAttrValue::Doubles(vec![0.01]))?;
    b.add_variable_attribute(packed_v, "add_offset", NcAttrValue::Doubles(vec![273.15]))?;
    b.write_variable(packed_v, &packed_vals)?;

    let i8_vals: Vec<i8> = vec![-120, -1, 0, 1, 42, 127];
    let i8_v = b.add_variable::<i8>("i8_fix", &[x])?;
    b.set_variable_fill_value(i8_v, -120_i8)?;
    b.write_variable(i8_v, &i8_vals)?;

    write_builder(dir, "writer_cdf1.nc", &b, NcWriteOptions::classic())?;
    Ok(json!({
        "path": "writer_cdf1.nc",
        "format": "NETCDF3_CLASSIC",
        "variables": [
            var_manifest(None, "time", &[4], &time_vals, None, false),
            var_manifest(None, "f32_rec", &[4, 5, 6], &f32_vals, Some(json!(-9999.0)), false),
            var_manifest(None, "f64_fix", &[5, 6], &f64_vals, Some(json!(-1.0e20)), false),
            var_manifest(None, "i32_rec", &[4, 6], &i32_vals, Some(json!(-999_999)), false),
            var_manifest(None, "i16_packed", &[4, 5, 6], &packed_vals, Some(json!(-32767)), false),
            var_manifest(None, "i8_fix", &[6], &i8_vals, Some(json!(-120)), false),
        ],
    }))
}

fn emit_cdf2(dir: &Path) -> Result<Value, Box<dyn Error>> {
    let mut b = NcFileBuilder::new();
    let time = b.add_unlimited_dimension("time")?;
    let y = b.add_dimension("y", 4)?;
    let x = b.add_dimension("x", 5)?;

    let f64_vals: Vec<f64> = (0..60_i32)
        .map(|i| match i {
            4 => f64::NAN,
            29 => -9999.0_f64,
            _ => f64::from(i) * 0.5_f64 - 10.0_f64,
        })
        .collect();
    let f64_v = b.add_variable::<f64>("f64_rec", &[time, y, x])?;
    b.set_variable_fill_value(f64_v, -9999.0_f64)?;
    b.write_variable(f64_v, &f64_vals)?;

    let f32_vals: Vec<f32> = (0..20_i16).map(|i| f32::from(i) * 1.25_f32).collect();
    let f32_v = b.add_variable::<f32>("f32_fix", &[y, x])?;
    b.write_variable(f32_v, &f32_vals)?;

    let i32_vals: Vec<i32> = (0..15_i32).map(|i| i * 31 - 7).collect();
    let i32_v = b.add_variable::<i32>("i32_rec", &[time, x])?;
    b.write_variable(i32_v, &i32_vals)?;

    let packed_vals: Vec<i16> = (0..20_i16)
        .map(|i| if i == 9 { -32767 } else { i * 5 - 40 })
        .collect();
    let packed_v = b.add_variable::<i16>("i16_packed", &[y, x])?;
    b.set_variable_fill_value(packed_v, -32767_i16)?;
    b.add_variable_attribute(packed_v, "scale_factor", NcAttrValue::Doubles(vec![0.1]))?;
    b.add_variable_attribute(packed_v, "add_offset", NcAttrValue::Doubles(vec![100.0]))?;
    b.write_variable(packed_v, &packed_vals)?;

    write_builder(dir, "writer_cdf2.nc", &b, NcWriteOptions::offset64())?;
    Ok(json!({
        "path": "writer_cdf2.nc",
        "format": "NETCDF3_64BIT_OFFSET",
        "variables": [
            var_manifest(None, "f64_rec", &[3, 4, 5], &f64_vals, Some(json!(-9999.0)), false),
            var_manifest(None, "f32_fix", &[4, 5], &f32_vals, None, false),
            var_manifest(None, "i32_rec", &[3, 5], &i32_vals, None, false),
            var_manifest(None, "i16_packed", &[4, 5], &packed_vals, Some(json!(-32767)), false),
        ],
    }))
}

fn emit_cdf5(dir: &Path) -> Result<Value, Box<dyn Error>> {
    let mut b = NcFileBuilder::new();
    let time = b.add_unlimited_dimension("time")?;
    let x = b.add_dimension("x", 6)?;

    let u8_vals: Vec<u8> = vec![0, 1, 7, 128, 254, 255];
    let u16_vals: Vec<u16> = vec![0, 1, 512, 32768, 65000, 65534];
    let u32_vals: Vec<u32> = vec![0, 1, 65536, 2_000_000_000, 4_000_000_000, 4_294_967_294];
    let i64_vals: Vec<i64> = vec![
        -9_007_199_254_740_995,
        -9_007_199_254_740_993,
        -1,
        0,
        9_007_199_254_740_993,
        9_007_199_254_740_995,
    ];
    let u64_vals: Vec<u64> = vec![
        0,
        1,
        9_007_199_254_740_993,
        9_007_199_254_740_995,
        18_000_000_000_000_000_001,
        u64::MAX - 2,
    ];
    let f64_vals: Vec<f64> = (0..18_i32)
        .map(|i| match i {
            2 => f64::NAN,
            10 => -9999.0_f64,
            _ => f64::from(i) * 2.5_f64,
        })
        .collect();
    let i32_vals: Vec<i32> = (0..18_i32)
        .map(|i| if i == 14 { -888_888 } else { i * 13 - 50 })
        .collect();

    let u8_v = b.add_variable::<u8>("u8_v", &[x])?;
    let u16_v = b.add_variable::<u16>("u16_v", &[x])?;
    let u32_v = b.add_variable::<u32>("u32_v", &[x])?;
    let i64_v = b.add_variable::<i64>("i64_v", &[x])?;
    let u64_v = b.add_variable::<u64>("u64_v", &[x])?;
    let f64_v = b.add_variable::<f64>("f64_rec", &[time, x])?;
    let i32_v = b.add_variable::<i32>("i32_rec", &[time, x])?;
    b.set_variable_fill_value(f64_v, -9999.0_f64)?;
    b.set_variable_fill_value(i32_v, -888_888_i32)?;

    b.write_variable(u8_v, &u8_vals)?;
    b.write_variable(u16_v, &u16_vals)?;
    b.write_variable(u32_v, &u32_vals)?;
    b.write_variable(i64_v, &i64_vals)?;
    b.write_variable(u64_v, &u64_vals)?;
    b.write_variable(f64_v, &f64_vals)?;
    b.write_variable(i32_v, &i32_vals)?;

    write_builder(dir, "writer_cdf5.nc", &b, NcWriteOptions::cdf5())?;
    Ok(json!({
        "path": "writer_cdf5.nc",
        "format": "NETCDF3_64BIT_DATA",
        "variables": [
            var_manifest(None, "u8_v", &[6], &u8_vals, None, false),
            var_manifest(None, "u16_v", &[6], &u16_vals, None, false),
            var_manifest(None, "u32_v", &[6], &u32_vals, None, false),
            var_manifest(None, "i64_v", &[6], &i64_vals, None, false),
            var_manifest(None, "u64_v", &[6], &u64_vals, None, false),
            var_manifest(None, "f64_rec", &[3, 6], &f64_vals, Some(json!(-9999.0)), false),
            var_manifest(None, "i32_rec", &[3, 6], &i32_vals, Some(json!(-888_888)), false),
        ],
    }))
}

fn emit_nc4_chunked(dir: &Path) -> Result<Value, Box<dyn Error>> {
    let mut b = NcFileBuilder::new();
    let time = b.add_unlimited_dimension("time")?;
    let y = b.add_dimension("y", 10)?;
    let x = b.add_dimension("x", 14)?;
    let station = b.add_dimension_path("obs/profile/station", 6)?;

    let time_vals: Vec<f64> = (0..12_i32).map(|i| f64::from(i) * 6.0).collect();
    let tv = b.add_variable::<f64>("time", &[time])?;
    b.set_variable_chunking(tv, [4])?;
    b.add_variable_attribute(
        tv,
        "units",
        NcAttrValue::Chars("hours since 2024-01-01 00:00:00".into()),
    )?;
    b.add_variable_attribute(tv, "calendar", NcAttrValue::Chars("standard".into()))?;
    b.write_variable_native(tv, &time_vals)?;

    let n = 12 * 10 * 14;
    let f32_vals: Vec<f32> = (0..n as i32)
        .map(|i| match i {
            17 | 311 | 1025 | 1611 => f32::NAN,
            43 | 709 | 1299 => -9999.0_f32,
            _ => 260.0_f32 + f32::from((i % 251) as i16) * 0.125_f32 - f32::from((i / 251) as i16),
        })
        .collect();
    let f32_v = b.add_variable::<f32>("f32_chk", &[time, y, x])?;
    b.set_variable_chunking(f32_v, [3, 5, 7])?;
    b.set_variable_deflate(f32_v, Some(4), true)?;
    b.set_variable_fletcher32(f32_v, true)?;
    b.set_variable_fill_value(f32_v, -9999.0_f32)?;
    b.write_variable_native(f32_v, &f32_vals)?;

    let f64_vals: Vec<f64> = (0..n as i32)
        .map(|i| match i {
            9 | 803 => f64::NAN,
            211 => f64::INFINITY,
            509 => f64::NEG_INFINITY,
            997 | 1401 => -1.0e20_f64,
            _ => f64::from(i) * 0.0625_f64 - 50.0_f64,
        })
        .collect();
    let f64_v = b.add_variable::<f64>("f64_chk", &[time, y, x])?;
    b.set_variable_chunking(f64_v, [3, 5, 7])?;
    b.set_variable_deflate(f64_v, Some(4), true)?;
    b.set_variable_fletcher32(f64_v, true)?;
    b.set_variable_fill_value(f64_v, -1.0e20_f64)?;
    b.write_variable_native(f64_v, &f64_vals)?;

    let i32_vals: Vec<i32> = (0..n as i32)
        .map(|i| {
            if i == 101 || i == 777 || i == 1500 {
                -999_999
            } else {
                i * 7 - 5000
            }
        })
        .collect();
    let i32_v = b.add_variable::<i32>("i32_chk", &[time, y, x])?;
    b.set_variable_chunking(i32_v, [3, 5, 7])?;
    b.set_variable_deflate(i32_v, Some(4), true)?;
    b.set_variable_fletcher32(i32_v, true)?;
    b.set_variable_fill_value(i32_v, -999_999_i32)?;
    b.write_variable_native(i32_v, &i32_vals)?;

    let packed_vals: Vec<i16> = (0..n as i32)
        .map(|i| {
            if i == 23 || i == 613 || i == 1499 {
                -32767
            } else {
                ((i * 19) % 3000 - 1500) as i16
            }
        })
        .collect();
    let packed_v = b.add_variable::<i16>("i16_packed", &[time, y, x])?;
    b.set_variable_chunking(packed_v, [3, 5, 7])?;
    b.set_variable_deflate(packed_v, Some(4), true)?;
    b.set_variable_fletcher32(packed_v, true)?;
    b.set_variable_fill_value(packed_v, -32767_i16)?;
    b.add_variable_attribute(packed_v, "scale_factor", NcAttrValue::Doubles(vec![0.01]))?;
    b.add_variable_attribute(packed_v, "add_offset", NcAttrValue::Doubles(vec![273.15]))?;
    b.write_variable_native(packed_v, &packed_vals)?;

    let u16_vals: Vec<u16> = (0..14_u16).map(|i| i * 4500).collect();
    let u32_vals: Vec<u32> = (0..14_u32).map(|i| i * 300_000_000).collect();
    let i64_vals: Vec<i64> = (0..14_i64)
        .map(|i| {
            if i % 2 == 0 {
                9_007_199_254_740_993 + i
            } else {
                -9_007_199_254_740_993 - i
            }
        })
        .collect();
    let u64_vals: Vec<u64> = (0..14_u64)
        .map(|i| 9_007_199_254_740_993 + i * 1_000_000_000_003)
        .collect();

    let u16_v = b.add_variable::<u16>("u16_v", &[x])?;
    let u32_v = b.add_variable::<u32>("u32_v", &[x])?;
    let i64_v = b.add_variable::<i64>("i64_v", &[x])?;
    let u64_v = b.add_variable::<u64>("u64_v", &[x])?;
    b.write_variable_native(u16_v, &u16_vals)?;
    b.write_variable_native(u32_v, &u32_vals)?;
    b.write_variable_native(i64_v, &i64_vals)?;
    b.write_variable_native(u64_v, &u64_vals)?;

    let grp_temp_vals: Vec<f32> = vec![290.25, f32::NAN, 291.5, -9999.0, 288.75, 293.0];
    let grp_temp = b.add_variable_path::<f32>("obs/profile/temp", &[station])?;
    b.set_variable_chunking(grp_temp, [3])?;
    b.set_variable_deflate(grp_temp, Some(4), true)?;
    b.set_variable_fletcher32(grp_temp, true)?;
    b.set_variable_fill_value(grp_temp, -9999.0_f32)?;
    b.write_variable_native(grp_temp, &grp_temp_vals)?;

    let grp_code_vals: Vec<i16> = vec![101, 202, 303, 404, 505, 606];
    let grp_code = b.add_variable_path::<i16>("obs/profile/code", &[station])?;
    b.write_variable_native(grp_code, &grp_code_vals)?;

    write_builder(dir, "writer_nc4_chunked.nc", &b, nc4_opts())?;
    Ok(json!({
        "path": "writer_nc4_chunked.nc",
        "format": "NETCDF4",
        "variables": [
            var_manifest(None, "time", &[12], &time_vals, None, false),
            var_manifest(None, "f32_chk", &[12, 10, 14], &f32_vals, Some(json!(-9999.0)), true),
            var_manifest(None, "f64_chk", &[12, 10, 14], &f64_vals, Some(json!(-1.0e20)), true),
            var_manifest(None, "i32_chk", &[12, 10, 14], &i32_vals, Some(json!(-999_999)), true),
            var_manifest(None, "i16_packed", &[12, 10, 14], &packed_vals, Some(json!(-32767)), true),
            var_manifest(None, "u16_v", &[14], &u16_vals, None, false),
            var_manifest(None, "u32_v", &[14], &u32_vals, None, false),
            var_manifest(None, "i64_v", &[14], &i64_vals, None, false),
            var_manifest(None, "u64_v", &[14], &u64_vals, None, false),
            var_manifest(Some("obs/profile"), "temp", &[6], &grp_temp_vals, Some(json!(-9999.0)), false),
            var_manifest(Some("obs/profile"), "code", &[6], &grp_code_vals, None, false),
        ],
    }))
}

fn emit_nc4_nofill(dir: &Path) -> Result<Value, Box<dyn Error>> {
    let mut schema = StreamingNcSchema::new();
    schema.set_fill_off();
    let y = schema.add_dimension("y", 8)?;
    let x = schema.add_dimension("x", 8)?;

    let fv = schema.add_variable::<f32>("f32_partial", &[y, x])?;
    schema.set_variable_chunking(fv, [4, 4])?;
    schema.set_variable_deflate(fv, Some(4), true)?;
    schema.set_variable_fletcher32(fv, true)?;
    schema.set_variable_fill_value(fv, -9999.0_f32)?;

    let iv = schema.add_variable::<i32>("i32_partial", &[y, x])?;
    schema.set_variable_chunking(iv, [4, 4])?;
    schema.set_variable_fill_value(iv, -777_i32)?;

    let file = File::create(dir.join("writer_nc4_nofill.nc"))?;
    let mut writer = StreamingNetcdfWriter::create(BufWriter::new(file), schema, nc4_opts())?;

    let f_tile: Vec<f32> = (0..16_i16)
        .map(|i| 10.0_f32 + f32::from(i) * 0.5_f32)
        .collect();
    writer.write_slab(fv, &[0, 0], &[4, 4], &f_tile)?;

    let i_tile: Vec<i32> = (0..16_i32).map(|i| 100 + i * 3).collect();
    writer.write_slab(iv, &[4, 4], &[4, 4], &i_tile)?;
    writer.finish()?;

    let mut f_expected = vec![-9999.0_f32; 64];
    for r in 0..4 {
        for c in 0..4 {
            f_expected[r * 8 + c] = f_tile[r * 4 + c];
        }
    }
    let mut i_expected = vec![-777_i32; 64];
    for r in 0..4 {
        for c in 0..4 {
            i_expected[(r + 4) * 8 + (c + 4)] = i_tile[r * 4 + c];
        }
    }

    Ok(json!({
        "path": "writer_nc4_nofill.nc",
        "format": "NETCDF4",
        "variables": [
            var_manifest_with_defined(
                None,
                "f32_partial",
                &[8, 8],
                &f_expected,
                Some(json!(-9999.0)),
                false,
                Some(vec![[0, 4], [0, 4]]),
            ),
            var_manifest_with_defined(
                None,
                "i32_partial",
                &[8, 8],
                &i_expected,
                Some(json!(-777)),
                false,
                Some(vec![[4, 8], [4, 8]]),
            ),
        ],
    }))
}

fn emit_nc4_streaming(dir: &Path) -> Result<Value, Box<dyn Error>> {
    let mut schema = StreamingNcSchema::new();
    let time = schema.add_unlimited_dimension("time")?;
    let y = schema.add_dimension("y", 6)?;
    let x = schema.add_dimension("x", 8)?;

    let tv = schema.add_variable::<f64>("time", &[time])?;
    schema.set_variable_chunking(tv, [4])?;
    schema.add_variable_attribute(
        tv,
        "units",
        NcAttrValue::Chars("days since 2024-01-01 00:00:00".into()),
    )?;
    schema.add_variable_attribute(tv, "calendar", NcAttrValue::Chars("standard".into()))?;

    let fv = schema.add_variable::<f32>("f32_stream", &[time, y, x])?;
    schema.set_variable_chunking(fv, [3, 3, 4])?;
    schema.set_variable_deflate(fv, Some(4), true)?;
    schema.set_variable_fletcher32(fv, true)?;
    schema.set_variable_fill_value(fv, -9999.0_f32)?;
    schema.set_variable_fill_time(fv, NcFillTime::IfSet)?;

    let iv = schema.add_variable::<i32>("i32_stream", &[time, y, x])?;
    schema.set_variable_chunking(iv, [3, 3, 4])?;
    schema.set_variable_deflate(iv, Some(4), true)?;
    schema.set_variable_fletcher32(iv, true)?;
    schema.set_variable_fill_value(iv, -999_i32)?;

    let time_vals: Vec<f64> = (0..12_i32).map(f64::from).collect();
    let plane = 6 * 8;
    let f_vals: Vec<f32> = (0..(12 * plane) as i32)
        .map(|i| match i {
            19 | 205 | 499 => f32::NAN,
            73 | 313 => -9999.0_f32,
            _ => 270.0_f32 + f32::from((i % 127) as i16) * 0.25_f32,
        })
        .collect();
    let i_vals: Vec<i32> = (0..(12 * plane) as i32)
        .map(|i| {
            if i == 41 || i == 419 {
                -999
            } else {
                i * 5 - 300
            }
        })
        .collect();

    let file = File::create(dir.join("writer_nc4_streaming.nc"))?;
    let mut writer = StreamingNetcdfWriter::create(BufWriter::new(file), schema, nc4_opts())?;
    for (start, count) in [(0_usize, 4_usize), (4, 5), (9, 3)] {
        let end = start + count;
        writer.write_records(tv, start as u64, count as u64, &time_vals[start..end])?;
        writer.write_records(
            fv,
            start as u64,
            count as u64,
            &f_vals[start * plane..end * plane],
        )?;
        writer.write_records(
            iv,
            start as u64,
            count as u64,
            &i_vals[start * plane..end * plane],
        )?;
    }
    writer.finish()?;

    Ok(json!({
        "path": "writer_nc4_streaming.nc",
        "format": "NETCDF4",
        "variables": [
            var_manifest(None, "time", &[12], &time_vals, None, false),
            var_manifest(None, "f32_stream", &[12, 6, 8], &f_vals, Some(json!(-9999.0)), true),
            var_manifest(None, "i32_stream", &[12, 6, 8], &i_vals, Some(json!(-999)), true),
        ],
    }))
}

fn emit_nc4_appended(dir: &Path) -> Result<Value, Box<dyn Error>> {
    let path = dir.join("writer_nc4_appended.nc");
    let mut schema = StreamingNcSchema::new();
    let time = schema.add_unlimited_dimension("time")?;
    let lev = schema.add_dimension("lev", 2)?;
    let lat = schema.add_dimension("lat", 3)?;

    let tv = schema.add_variable::<f64>("time", &[time])?;
    schema.set_variable_chunking(tv, [2])?;
    let temp = schema.add_variable::<f32>("temp", &[time, lev, lat])?;
    schema.set_variable_chunking(temp, [2, 2, 3])?;
    schema.set_variable_deflate(temp, Some(4), true)?;
    schema.set_variable_fletcher32(temp, true)?;
    schema.set_variable_fill_value(temp, -9999.0_f32)?;

    let times_a: Vec<f64> = (0..6_i32).map(f64::from).collect();
    let temp_a: Vec<f32> = (0..36_i16)
        .map(|i| {
            if i == 11 {
                -9999.0_f32
            } else {
                250.0_f32 + f32::from(i) * 0.5_f32
            }
        })
        .collect();

    let file = File::create(&path)?;
    let mut writer = StreamingNetcdfWriter::create(BufWriter::new(file), schema, nc4_opts())?;
    writer.write_records(tv, 0, 6, &times_a)?;
    writer.write_records(temp, 0, 6, &temp_a)?;
    writer.finish()?;

    let mut appender = Nc4Appender::open_path(&path)?;
    let times_b: Vec<f64> = (6..12_i32).map(f64::from).collect();
    let temp_b: Vec<f32> = (36..72_i16)
        .map(|i| {
            if i == 55 {
                f32::NAN
            } else {
                250.0_f32 + f32::from(i) * 0.5_f32
            }
        })
        .collect();
    let mut times_b_bytes = Vec::with_capacity(times_b.len() * 8);
    for &v in &times_b {
        v.push_le(&mut times_b_bytes);
    }
    let mut temp_b_bytes = Vec::with_capacity(temp_b.len() * 4);
    for &v in &temp_b {
        v.push_le(&mut temp_b_bytes);
    }
    appender.append_along_dim(
        "time",
        6,
        &[
            AppendVarSlice::from_le_bytes("time", NcType::Double, &times_b_bytes),
            AppendVarSlice::from_le_bytes("temp", NcType::Float, &temp_b_bytes),
        ],
    )?;

    appender.write_region("temp", &[1, 1, 1], &[1, 1, 2], &[500.25_f32, f32::NAN])?;

    let q_spec = AppendVariableSpec::new::<f32>("q", vec!["time".into(), "lat".into()])
        .chunked(vec![3, 3])
        .deflate(4, true)
        .fletcher32(true)
        .fill_value(-1.0_f32)?;
    let q_vals: Vec<f32> = (0..36_i16)
        .map(|i| {
            if i == 14 {
                -1.0_f32
            } else {
                f32::from(i) * 0.001_f32
            }
        })
        .collect();
    appender.add_variable(&q_spec, &q_vals)?;
    appender.finish()?;

    let mut exp_time = times_a;
    exp_time.extend(times_b);
    let mut exp_temp = temp_a;
    exp_temp.extend(temp_b);
    exp_temp[6 + 3 + 1] = 500.25_f32;
    exp_temp[6 + 3 + 2] = f32::NAN;

    Ok(json!({
        "path": "writer_nc4_appended.nc",
        "format": "NETCDF4",
        "variables": [
            var_manifest(None, "time", &[12], &exp_time, None, false),
            var_manifest(None, "temp", &[12, 2, 3], &exp_temp, Some(json!(-9999.0)), true),
            var_manifest(None, "q", &[12, 3], &q_vals, Some(json!(-1.0)), false),
        ],
    }))
}

fn emit_cdf1_streaming(dir: &Path) -> Result<Value, Box<dyn Error>> {
    let mut schema = StreamingNcSchema::new();
    let time = schema.add_unlimited_dimension("time")?;
    let x = schema.add_dimension("x", 4)?;
    let fv = schema.add_variable::<f32>("s_f32", &[time, x])?;
    schema.set_variable_fill_value(fv, -9999.0_f32)?;
    let iv = schema.add_variable::<i32>("s_i32", &[time, x])?;

    let f_vals: Vec<f32> = (0..20_i16)
        .map(|i| match i {
            6 => f32::NAN,
            13 => -9999.0_f32,
            _ => f32::from(i) * 1.5_f32,
        })
        .collect();
    let i_vals: Vec<i32> = (0..20_i32).map(|i| i * 9 - 25).collect();

    let file = File::create(dir.join("writer_cdf1_streaming.nc"))?;
    let mut writer =
        StreamingNetcdfWriter::create(BufWriter::new(file), schema, NcWriteOptions::classic())?;
    writer.write_records(fv, 0, 2, &f_vals[..8])?;
    writer.write_records(fv, 2, 3, &f_vals[8..])?;
    for r in 0..5_usize {
        writer.write_record(iv, r as u64, &i_vals[r * 4..(r + 1) * 4])?;
    }
    writer.finish()?;

    Ok(json!({
        "path": "writer_cdf1_streaming.nc",
        "format": "NETCDF3_CLASSIC",
        "variables": [
            var_manifest(None, "s_f32", &[5, 4], &f_vals, Some(json!(-9999.0)), false),
            var_manifest(None, "s_i32", &[5, 4], &i_vals, None, false),
        ],
    }))
}

fn main() -> Result<(), Box<dyn Error>> {
    let out_dir: PathBuf = std::env::args_os()
        .nth(1)
        .ok_or("usage: emit_parity_fixtures <output_dir>")?
        .into();
    fs::create_dir_all(&out_dir)?;

    let files = vec![
        emit_cdf1(&out_dir)?,
        emit_cdf2(&out_dir)?,
        emit_cdf5(&out_dir)?,
        emit_nc4_chunked(&out_dir)?,
        emit_nc4_nofill(&out_dir)?,
        emit_nc4_streaming(&out_dir)?,
        emit_nc4_appended(&out_dir)?,
        emit_cdf1_streaming(&out_dir)?,
    ];
    let manifest = json!({ "files": files });
    fs::write(
        out_dir.join("writer_manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    println!(
        "WRITER_FIXTURES_OK count={} dir={}",
        files.len(),
        out_dir.display()
    );
    Ok(())
}
