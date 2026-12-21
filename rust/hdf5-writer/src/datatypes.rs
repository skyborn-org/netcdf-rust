//! Bit-preserving HDF5 datatype constructors and payload helpers for IEEE
//! `binary16` (`float16`), `bfloat16`, and complex (`H5T_COMPLEX` and
//! `{ r, i }` compound) datasets.
//!
//! Zero `unsafe` code; reuses `hdf5_core::float16` for exact narrowing/widening.

use hdf5_core::float16::{f32_bits_to_bf16_bits, f32_bits_to_f16_bits};
use hdf5_core::{ByteOrder, CompoundField, Datatype};

use crate::{Error, Result};

/// Return the standard IEEE 754 `binary16` HDF5 floating-point descriptor
/// (`bit_offset=0, bit_precision=16, epos=10, esize=5, mpos=0, msize=10, ebias=15`).
#[inline]
pub const fn ieee_float16_datatype(byte_order: ByteOrder) -> Datatype {
    Datatype::FloatingPoint {
        size: 2,
        byte_order,
    }
}

/// Return the `bfloat16` HDF5 floating-point descriptor
/// (`bit_offset=0, bit_precision=16, epos=7, esize=8, mpos=0, msize=7, ebias=127`).
#[inline]
pub const fn bfloat16_datatype(byte_order: ByteOrder) -> Datatype {
    Datatype::BFloat16 { byte_order }
}

/// Return the native HDF5 2.0 `H5T_COMPLEX` (class 11, version 5) descriptor
/// for 2-, 4-, or 8-byte IEEE floating-point components.
pub fn complex_datatype(component_size: u8, byte_order: ByteOrder) -> Result<Datatype> {
    if !matches!(component_size, 2 | 4 | 8) {
        return Err(Error::UnsupportedFeature(format!(
            "unsupported H5T_COMPLEX component size {component_size}; expected 2, 4, or 8"
        )));
    }
    Ok(Datatype::Complex {
        component_size,
        byte_order,
    })
}

/// Return the `h5py` / `netCDF4-python` compatible `{ r, i }` compound complex
/// descriptor for 2-, 4-, or 8-byte IEEE floating-point components.
pub fn complex_compound_datatype(component_size: u8, byte_order: ByteOrder) -> Result<Datatype> {
    if !matches!(component_size, 2 | 4 | 8) {
        return Err(Error::UnsupportedFeature(format!(
            "unsupported complex compound component size {component_size}; expected 2, 4, or 8"
        )));
    }
    let comp = Datatype::FloatingPoint {
        size: component_size,
        byte_order,
    };
    let size = u32::from(component_size).saturating_mul(2);
    Ok(Datatype::Compound {
        size,
        fields: vec![
            CompoundField {
                name: "r".to_string(),
                byte_offset: 0,
                datatype: comp.clone(),
            },
            CompoundField {
                name: "i".to_string(),
                byte_offset: u32::from(component_size),
                datatype: comp,
            },
        ],
    })
}

#[inline]
fn push_u16_ordered(out: &mut Vec<u8>, bits: u16, byte_order: ByteOrder) {
    let pair = match byte_order {
        ByteOrder::LittleEndian => bits.to_le_bytes(),
        ByteOrder::BigEndian => bits.to_be_bytes(),
    };
    out.extend_from_slice(&pair);
}

/// Encode raw 16-bit bit patterns into bytes using `byte_order`.
pub fn encode_u16_bits_slice(bits: &[u16], byte_order: ByteOrder) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len().saturating_mul(2));
    for &b in bits {
        push_u16_ordered(&mut out, b, byte_order);
    }
    out
}

/// Narrow `f32` values to IEEE 754 `binary16` bytes using round-to-nearest-even
/// while preserving signed zeros, infinities, and NaN payloads.
pub fn encode_f16_slice(values: &[f32], byte_order: ByteOrder) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(2));
    for &v in values {
        push_u16_ordered(&mut out, f32_bits_to_f16_bits(v.to_bits()), byte_order);
    }
    out
}

/// Narrow `f32` values to `bfloat16` bytes using round-to-nearest-even while
/// preserving signed zeros, infinities, and NaN payloads.
pub fn encode_bf16_slice(values: &[f32], byte_order: ByteOrder) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(2));
    for &v in values {
        push_u16_ordered(&mut out, f32_bits_to_bf16_bits(v.to_bits()), byte_order);
    }
    out
}

/// Encode `(re, im)` `f32` pairs as contiguous 8-byte `complex64` bytes.
pub fn encode_complex64_slice(values: &[(f32, f32)], byte_order: ByteOrder) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(8));
    for &(re, im) in values {
        match byte_order {
            ByteOrder::LittleEndian => {
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&im.to_le_bytes());
            }
            ByteOrder::BigEndian => {
                out.extend_from_slice(&re.to_be_bytes());
                out.extend_from_slice(&im.to_be_bytes());
            }
        }
    }
    out
}

/// Encode `(re, im)` `f64` pairs as contiguous 16-byte `complex128` bytes.
pub fn encode_complex128_slice(values: &[(f64, f64)], byte_order: ByteOrder) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(16));
    for &(re, im) in values {
        match byte_order {
            ByteOrder::LittleEndian => {
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&im.to_le_bytes());
            }
            ByteOrder::BigEndian => {
                out.extend_from_slice(&re.to_be_bytes());
                out.extend_from_slice(&im.to_be_bytes());
            }
        }
    }
    out
}

/// Swap byte order in place for each `component_size`-byte scalar component.
pub fn swap_component_bytes_in_place(bytes: &mut [u8], component_size: usize) -> Result<()> {
    if component_size == 0 || bytes.len() % component_size != 0 {
        return Err(Error::InvalidDefinition(format!(
            "buffer length {} is not divisible by component size {component_size}",
            bytes.len()
        )));
    }
    if component_size > 1 {
        for elem in bytes.chunks_exact_mut(component_size) {
            elem.reverse();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        encode_datatype_message, AttributeBuilder, DatasetBuilder, FilterDescription, Hdf5Appender,
        Hdf5Builder, WriteOptions, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE,
    };
    use hdf5_reader::Hdf5File;
    use std::io::Cursor;

    fn raw_u16_from_slice(bytes: &[u8], byte_order: ByteOrder) -> Vec<u16> {
        bytes
            .chunks_exact(2)
            .map(|c| match byte_order {
                ByteOrder::LittleEndian => u16::from_le_bytes([c[0], c[1]]),
                ByteOrder::BigEndian => u16::from_be_bytes([c[0], c[1]]),
            })
            .collect()
    }

    #[test]
    fn datatype_messages_match_exact_ieee_f16_bf16_and_complex_layouts() {
        for order in [ByteOrder::LittleEndian, ByteOrder::BigEndian] {
            let f16_msg = encode_datatype_message(&ieee_float16_datatype(order)).unwrap();
            assert_eq!(f16_msg[0] & 0x0f, 1); // class 1 (floating-point)
            assert_eq!(f16_msg[0] >> 4, 1); // version 1
            assert_eq!(f16_msg[1] & 0x01, u8::from(order == ByteOrder::BigEndian));
            assert_eq!(f16_msg[2], 15); // sign location = bit 15
            assert_eq!(u32::from_le_bytes(f16_msg[4..8].try_into().unwrap()), 2);
            assert_eq!(u16::from_le_bytes(f16_msg[8..10].try_into().unwrap()), 0);
            assert_eq!(u16::from_le_bytes(f16_msg[10..12].try_into().unwrap()), 16);
            assert_eq!(&f16_msg[12..16], &[10, 5, 0, 10]); // epos, esize, mpos, msize
            assert_eq!(u32::from_le_bytes(f16_msg[16..20].try_into().unwrap()), 15); // ebias

            let bf16_msg = encode_datatype_message(&bfloat16_datatype(order)).unwrap();
            assert_eq!(bf16_msg[0] & 0x0f, 1);
            assert_eq!(bf16_msg[1] & 0x01, u8::from(order == ByteOrder::BigEndian));
            assert_eq!(bf16_msg[2], 15);
            assert_eq!(u32::from_le_bytes(bf16_msg[4..8].try_into().unwrap()), 2);
            assert_eq!(u16::from_le_bytes(bf16_msg[8..10].try_into().unwrap()), 0);
            assert_eq!(u16::from_le_bytes(bf16_msg[10..12].try_into().unwrap()), 16);
            assert_eq!(&bf16_msg[12..16], &[7, 8, 0, 7]);
            assert_eq!(
                u32::from_le_bytes(bf16_msg[16..20].try_into().unwrap()),
                127
            );

            for comp_size in [2u8, 4, 8] {
                let c_dt = complex_datatype(comp_size, order).unwrap();
                let c_msg = encode_datatype_message(&c_dt).unwrap();
                assert_eq!(c_msg[0] & 0x0f, 11); // class 11 (H5T_COMPLEX)
                assert_eq!(c_msg[0] >> 4, 5); // version 5
                assert_eq!(
                    u32::from_le_bytes(c_msg[4..8].try_into().unwrap()),
                    u32::from(comp_size) * 2
                );
            }
        }
        assert!(complex_datatype(16, ByteOrder::LittleEndian).is_err());
        assert!(complex_compound_datatype(3, ByteOrder::LittleEndian).is_err());
    }

    #[test]
    fn round_trips_f16_bf16_and_complex_bit_exact_across_endianness_fill_and_filters() {
        let f16_bits: [u16; 8] = [
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest positive subnormal
            0x83ff, // largest negative subnormal
            0x3c00, // +1.0
            0x7c00, // +inf
            0xfc00, // -inf
            0x7e5a, // quiet NaN with payload
        ];
        let bf16_bits: [u16; 8] = [
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest positive subnormal
            0x807f, // largest negative subnormal
            0x3f80, // +1.0
            0x7f80, // +inf
            0xff80, // -inf
            0x7fc9, // quiet NaN with payload
        ];
        let c64_vals: [(f32, f32); 4] = [
            (0.0, -0.0),
            (f32::from_bits(0x0000_0001), f32::INFINITY),
            (f32::NEG_INFINITY, f32::from_bits(0x7fc0_1234)),
            (1.5, -2.25),
        ];
        let c128_vals: [(f64, f64); 4] = [
            (-0.0, 0.0),
            (f64::from_bits(0x0000_0000_0000_0001), f64::INFINITY),
            (f64::NEG_INFINITY, f64::from_bits(0x7ff8_0000_0000_abcd)),
            (std::f64::consts::PI, -std::f64::consts::E),
        ];

        for order in [ByteOrder::LittleEndian, ByteOrder::BigEndian] {
            let f16_raw = encode_u16_bits_slice(&f16_bits, order);
            let f16_fill = encode_u16_bits_slice(&[0x7e11], order);
            let bf16_raw = encode_u16_bits_slice(&bf16_bits, order);
            let bf16_fill = encode_u16_bits_slice(&[0x7fc7], order);
            let c64_raw = encode_complex64_slice(&c64_vals, order);
            let c64_fill = encode_complex64_slice(&[(9.5, -9.5)], order);
            let c128_raw = encode_complex128_slice(&c128_vals, order);
            let c128_fill = encode_complex128_slice(&[(12.25, -12.25)], order);

            let bytes = Hdf5Builder::new()
                .dataset(
                    DatasetBuilder::new("f16", ieee_float16_datatype(order), vec![2, 4])
                        .chunked(vec![1, 4])
                        .filter(FilterDescription {
                            id: FILTER_SHUFFLE,
                            name: None,
                            client_data: vec![2],
                        })
                        .filter(FilterDescription {
                            id: FILTER_DEFLATE,
                            name: None,
                            client_data: vec![3],
                        })
                        .filter(FilterDescription {
                            id: FILTER_FLETCHER32,
                            name: None,
                            client_data: vec![],
                        })
                        .fill_value(f16_fill.clone())
                        .attribute(AttributeBuilder::new(
                            "_FillValue",
                            ieee_float16_datatype(order),
                            Vec::new(),
                            f16_fill.clone(),
                        ))
                        .raw_data(f16_raw.clone()),
                )
                .dataset(
                    DatasetBuilder::new("bf16", bfloat16_datatype(order), vec![2, 4])
                        .chunked(vec![1, 4])
                        .filter(FilterDescription {
                            id: FILTER_SHUFFLE,
                            name: None,
                            client_data: vec![2],
                        })
                        .filter(FilterDescription {
                            id: FILTER_DEFLATE,
                            name: None,
                            client_data: vec![3],
                        })
                        .fill_value(bf16_fill.clone())
                        .attribute(AttributeBuilder::new(
                            "_FillValue",
                            bfloat16_datatype(order),
                            Vec::new(),
                            bf16_fill.clone(),
                        ))
                        .raw_data(bf16_raw.clone()),
                )
                .dataset(
                    DatasetBuilder::new("c64_h5", complex_datatype(4, order).unwrap(), vec![4])
                        .chunked(vec![2])
                        .filter(FilterDescription {
                            id: FILTER_DEFLATE,
                            name: None,
                            client_data: vec![2],
                        })
                        .fill_value(c64_fill.clone())
                        .raw_data(c64_raw.clone()),
                )
                .dataset(
                    DatasetBuilder::new("c128_h5", complex_datatype(8, order).unwrap(), vec![4])
                        .chunked(vec![2])
                        .fill_value(c128_fill.clone())
                        .raw_data(c128_raw.clone()),
                )
                .dataset(
                    DatasetBuilder::new(
                        "c64_cmpd",
                        complex_compound_datatype(4, order).unwrap(),
                        vec![4],
                    )
                    .chunked(vec![2])
                    .fill_value(c64_fill.clone())
                    .raw_data(c64_raw.clone()),
                )
                .dataset(
                    DatasetBuilder::new(
                        "c128_cmpd",
                        complex_compound_datatype(8, order).unwrap(),
                        vec![4],
                    )
                    .chunked(vec![2])
                    .fill_value(c128_fill.clone())
                    .raw_data(c128_raw.clone()),
                )
                .dataset(
                    // Unwritten chunked dataset verifying custom fill value survives on disk.
                    DatasetBuilder::new("f16_fill_only", ieee_float16_datatype(order), vec![4])
                        .chunked(vec![2])
                        .fill_value(f16_fill.clone()),
                )
                .into_plan()
                .unwrap()
                .encode(WriteOptions::default())
                .unwrap();

            let file = Hdf5File::from_bytes(&bytes).unwrap();
            let f16_ds = file.dataset("/f16").unwrap();
            assert_eq!(f16_ds.dtype(), &ieee_float16_datatype(order));
            let f16_back = f16_ds.read_raw_bytes().unwrap();
            assert_eq!(raw_u16_from_slice(&f16_back, order), f16_bits);
            assert_eq!(
                f16_ds.read_array::<f32>().unwrap()[[1, 3]].to_bits(),
                hdf5_core::float16::f16_bits_to_f32_bits(0x7e5a)
            );
            let f16_fill_attr = f16_ds
                .raw_attributes()
                .unwrap()
                .into_iter()
                .find(|a| a.message().name == "_FillValue")
                .unwrap();
            assert_eq!(f16_fill_attr.message().raw_data, f16_fill);

            let bf16_ds = file.dataset("/bf16").unwrap();
            assert_eq!(bf16_ds.dtype(), &bfloat16_datatype(order));
            let bf16_back = bf16_ds.read_raw_bytes().unwrap();
            assert_eq!(raw_u16_from_slice(&bf16_back, order), bf16_bits);
            assert_eq!(
                bf16_ds.read_array::<f32>().unwrap()[[1, 3]].to_bits(),
                hdf5_core::float16::bf16_bits_to_f32_bits(0x7fc9)
            );

            let fill_only = file
                .dataset("/f16_fill_only")
                .unwrap()
                .read_raw_bytes()
                .unwrap();
            assert_eq!(raw_u16_from_slice(&fill_only, order), [0x7e11; 4]);

            // Native-endian read_native_bytes() swaps BE components into host LE order.
            let c64_native_expected = encode_complex64_slice(&c64_vals, ByteOrder::LittleEndian);
            let c128_native_expected = encode_complex128_slice(&c128_vals, ByteOrder::LittleEndian);
            assert_eq!(
                file.dataset("/c64_h5")
                    .unwrap()
                    .read_native_bytes()
                    .unwrap(),
                c64_native_expected
            );
            assert_eq!(
                file.dataset("/c128_h5")
                    .unwrap()
                    .read_native_bytes()
                    .unwrap(),
                c128_native_expected
            );
            assert_eq!(
                file.dataset("/c64_cmpd")
                    .unwrap()
                    .read_native_bytes()
                    .unwrap(),
                c64_native_expected
            );
            assert_eq!(
                file.dataset("/c128_cmpd")
                    .unwrap()
                    .read_native_bytes()
                    .unwrap(),
                c128_native_expected
            );

            // Verify Hdf5Appender can inspect and overwrite a slab on f16/bf16.
            let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
            let replacement = encode_u16_bits_slice(&[0x3e00, 0xbe00, 0x0002, 0x7c00], order);
            app.write_slab("/f16", &[1, 0], &[1, 4], &replacement)
                .unwrap();
            let updated = app.finish().unwrap().into_inner();
            let reopened = Hdf5File::from_bytes(&updated).unwrap();
            let back = reopened.dataset("/f16").unwrap().read_raw_bytes().unwrap();
            assert_eq!(
                raw_u16_from_slice(&back, order)[4..],
                [0x3e00, 0xbe00, 0x0002, 0x7c00]
            );
        }
    }

    #[test]
    fn encode_narrow_slices_and_swap_component_bytes() {
        let vals = [-0.0f32, 1.5, -2.25, f32::INFINITY];
        let f16_le = encode_f16_slice(&vals, ByteOrder::LittleEndian);
        let f16_be = encode_f16_slice(&vals, ByteOrder::BigEndian);
        assert_eq!(
            raw_u16_from_slice(&f16_le, ByteOrder::LittleEndian),
            [0x8000, 0x3e00, 0xc080, 0x7c00]
        );
        assert_eq!(
            raw_u16_from_slice(&f16_be, ByteOrder::BigEndian),
            [0x8000, 0x3e00, 0xc080, 0x7c00]
        );

        let bf16_le = encode_bf16_slice(&vals, ByteOrder::LittleEndian);
        let bf16_be = encode_bf16_slice(&vals, ByteOrder::BigEndian);
        assert_eq!(
            raw_u16_from_slice(&bf16_le, ByteOrder::LittleEndian),
            [0x8000, 0x3fc0, 0xc010, 0x7f80]
        );
        assert_eq!(
            raw_u16_from_slice(&bf16_be, ByteOrder::BigEndian),
            [0x8000, 0x3fc0, 0xc010, 0x7f80]
        );

        let mut swapped = f16_le.clone();
        swap_component_bytes_in_place(&mut swapped, 2).unwrap();
        assert_eq!(swapped, f16_be);
        assert!(swap_component_bytes_in_place(&mut swapped, 0).is_err());
        assert!(swap_component_bytes_in_place(&mut swapped[..3], 2).is_err());
    }
}
