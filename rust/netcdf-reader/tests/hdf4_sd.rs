#![cfg(feature = "hdf4")]

use std::io::Read;

use flate2::read::GzDecoder;
use netcdf_reader::{
    BatchSelection, Error, NcAttrValue, NcFile, NcFormat, NcOpenOptions, NcSliceInfo,
    NcSliceInfoElem, ReadRequest, SecurityLimits,
};

const CERES_GZ: &[u8] = include_bytes!("../../../tests/fixtures/hdf4/ceres_like.hdf.gz");
const LITEND_GZ: &[u8] = include_bytes!("../../../tests/fixtures/hdf4/litend.hdf.gz");
const LINKED_GZ: &[u8] = include_bytes!("../../../tests/fixtures/hdf4/linked.hdf.gz");
const CODECS_GZ: &[u8] = include_bytes!("../../../tests/fixtures/hdf4/codecs.hdf.gz");
const CHUNKED_GZ: &[u8] = include_bytes!("../../../tests/fixtures/hdf4/chunked.hdf.gz");
const NON_SDS_GZ: &[u8] = include_bytes!("../../../tests/fixtures/hdf4/non_sds.hdf.gz");
const VGROUPS_GZ: &[u8] = include_bytes!("../../../tests/fixtures/hdf4/vgroups.hdf.gz");

fn gunzip(gz: &[u8]) -> Vec<u8> {
    let mut dec = GzDecoder::new(gz);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).expect("gunzip fixture");
    out
}

struct Hdf4SyntheticBuilder {
    dds: Vec<(u16, u16, Vec<u8>)>,
}

impl Hdf4SyntheticBuilder {
    fn new() -> Self {
        Self { dds: Vec::new() }
    }

    fn add(&mut self, tag: u16, ref_id: u16, payload: Vec<u8>) {
        self.dds.push((tag, ref_id, payload));
    }

    fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0x0E, 0x03, 0x13, 0x01]);
        let ndds = u16::try_from(self.dds.len()).expect("dd count");
        out.extend_from_slice(&ndds.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes()); // single DDH block

        let dd_table_start = out.len();
        out.resize(dd_table_start + self.dds.len() * 12, 0);

        for (idx, (tag, ref_id, payload)) in self.dds.into_iter().enumerate() {
            let offset = out.len() as u32;
            let len = payload.len() as u32;
            out.extend_from_slice(&payload);
            let slot = dd_table_start + idx * 12;
            out[slot..slot + 2].copy_from_slice(&tag.to_be_bytes());
            out[slot + 2..slot + 4].copy_from_slice(&ref_id.to_be_bytes());
            out[slot + 4..slot + 8].copy_from_slice(&offset.to_be_bytes());
            out[slot + 8..slot + 12].copy_from_slice(&len.to_be_bytes());
        }
        out
    }
}

fn nt_be(dfnt_code: u32) -> Vec<u8> {
    // DFTAG_NT: [version=0, code_u8, width_bits=0, class=1(IEEE BE)]
    let width = match dfnt_code {
        4 | 20 | 21 => 8,
        22 | 23 => 16,
        5 | 24 | 25 => 32,
        6 | 26 | 27 => 64,
        _ => 32,
    };
    vec![0, dfnt_code as u8, width, 1]
}

fn make_sdd(dims: &[u32], data_nt_ref: u16) -> Vec<u8> {
    let mut b = Vec::new();
    let rank = u16::try_from(dims.len()).expect("rank");
    b.extend_from_slice(&rank.to_be_bytes());
    for &d in dims {
        b.extend_from_slice(&d.to_be_bytes());
    }
    b.extend_from_slice(&106u16.to_be_bytes());
    b.extend_from_slice(&data_nt_ref.to_be_bytes());
    for _ in dims {
        b.extend_from_slice(&106u16.to_be_bytes());
        b.extend_from_slice(&0u16.to_be_bytes());
    }
    b
}

#[derive(Default)]
struct MsbBitWriter {
    bytes: Vec<u8>,
    used: u32,
}

impl MsbBitWriter {
    fn write(&mut self, value: u32, bits: u32) {
        for bit in (0..bits).rev() {
            if self.used.is_multiple_of(8) {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= (((value >> bit) & 1) as u8) << (7 - self.used % 8);
            self.used += 1;
        }
    }
}

#[test]
fn ceres_like_hdf4_sd_schema_attributes_and_calibration() {
    let bytes = gunzip(CERES_GZ);
    let nc = NcFile::from_bytes(&bytes).expect("open ceres_like.hdf");
    assert_eq!(nc.format(), NcFormat::Hdf4);

    assert_eq!(
        nc.global_attribute("title").unwrap().value,
        NcAttrValue::Chars("CERES-like HDF4-SD oracle".to_string())
    );
    assert_eq!(
        nc.global_attribute("version").unwrap().value,
        NcAttrValue::Ints(vec![42])
    );

    let lat = nc.read_variable::<f32>("lat").unwrap();
    assert_eq!(lat.as_slice().unwrap(), &[-60.0, -20.0, 20.0, 60.0]);

    let toa = nc.read_variable::<f32>("toa_lw").unwrap();
    assert_eq!(toa.shape(), &[4, 6]);
    assert_eq!(toa[[0, 0]], -999.0);
    assert_eq!(toa[[0, 1]], 102.5);

    let toa_unpacked = nc.read_variable_unpacked_masked("toa_lw").unwrap();
    assert!(toa_unpacked[[0, 0]].is_nan());
    assert!((toa_unpacked[[0, 1]] - (102.5 * 0.5 + 10.0)).abs() < 1e-12);

    let packed = nc.read_variable_unpacked_masked("packed_i2").unwrap();
    assert!(packed[[0, 5]].is_nan());
    assert!((packed[[0, 0]] - (-50.0 * 0.01 + 273.15)).abs() < 1e-12);

    let stn = nc.read_variable_as_strings("station").unwrap();
    assert_eq!(stn, vec!["ALPHA", "BETA", "GAMMA"]);
}

#[test]
fn hdf4_little_endian_linked_codecs_chunked_and_vgroups() {
    // Little-endian numeric SDS
    let le = NcFile::from_bytes(&gunzip(LITEND_GZ)).unwrap();
    let le_f4 = le.read_variable::<f32>("le_f4").unwrap();
    assert_eq!(le_f4[[0, 0]], -3.5);
    assert_eq!(le_f4[[2, 3]], 11.0 * 1.25 - 3.5);
    let le_i4 = le.read_variable::<i32>("le_i4").unwrap();
    assert_eq!(le_i4[[0, 0]], 100_000);
    assert_eq!(le_i4[[0, 1]], -100_077);

    // SPECIAL_LINKED unlimited dimension
    let linked = NcFile::from_bytes(&gunzip(LINKED_GZ)).unwrap();
    assert!(linked.dimension("fakeDim0").unwrap().is_unlimited);
    let arr = linked.read_variable::<i32>("unlim_a").unwrap();
    assert_eq!(arr[[0, 0]], -50);
    assert_eq!(arr[[3, 4]], 254);

    // Codecs: RLE, NBIT, SKPHUFF, DEFLATE
    let codecs = NcFile::from_bytes(&gunzip(CODECS_GZ)).unwrap();
    let rle = codecs.read_variable::<u8>("rle_u8").unwrap();
    assert!(rle.as_slice().unwrap()[..20].iter().all(|&x| x == 77));
    assert_eq!(rle[[3, 0]], (24 % 13 + 3) as u8);

    let nbit = codecs.read_variable::<i32>("nbit_i32").unwrap();
    for (idx, &v) in nbit.iter().enumerate() {
        assert_eq!(v, (idx as i32) * 19 - 450);
    }

    let skp = codecs.read_variable::<f32>("skp_f4").unwrap();
    for (idx, &v) in skp.iter().enumerate() {
        assert_eq!(v, ((idx % 5) as f32) * 1.5 - 2.25);
    }

    let def = codecs.read_variable::<f64>("def_f8").unwrap();
    for (idx, &v) in def.iter().enumerate() {
        assert_eq!(v, (idx as f64) * 0.125 - 1.5);
    }

    // Chunked: sparse fill parity, 3D deflate, 2D RLE + strided hyperslab
    let chunked = NcFile::from_bytes(&gunzip(CHUNKED_GZ)).unwrap();
    let sparse = chunked.read_variable::<f32>("chunk_sparse_f4").unwrap();
    assert_eq!(sparse[[0, 0]], 10.0);
    assert_eq!(sparse[[0, 5]], -888.0);
    assert_eq!(sparse[[5, 7]], 57.0);

    let sel = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 6,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 1,
                end: 7,
                step: 2,
            },
        ],
    };
    let sub_sparse = chunked
        .read_variable_slice::<f32>("chunk_sparse_f4", &sel)
        .unwrap();
    assert_eq!(sub_sparse.shape(), &[3, 3]);
    assert_eq!(sub_sparse[[0, 0]], 11.0);
    assert_eq!(sub_sparse[[0, 1]], 13.0);
    assert_eq!(sub_sparse[[0, 2]], -888.0);
    assert_eq!(sub_sparse[[2, 2]], 51.0);

    let cd = chunked.read_variable::<i32>("chunk_deflate_i4").unwrap();
    assert_eq!(cd[[0, 0, 0]], -40);
    assert_eq!(cd[[3, 5, 7]], 191 * 3 - 40);

    let cr = chunked.read_variable::<u8>("chunk_rle_u1").unwrap();
    assert_eq!(cr[[5, 5]], ((35 / 4) * 11 + 5) as u8);

    // Nested Vgroups
    let vg = NcFile::from_bytes(&gunzip(VGROUPS_GZ)).unwrap();
    assert!(vg.variable("nested_var").is_ok());
    assert_eq!(
        vg.read_variable::<f64>("nested_var")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.5, 2.5, 3.5, 4.5, 5.5, 6.5]
    );
    let nested = vg.read_variable::<f64>("obs/level1/nested_var").unwrap();
    assert_eq!(nested.as_slice().unwrap(), &[1.5, 2.5, 3.5, 4.5, 5.5, 6.5]);

    // Non-SDS HDF4 reports UnsupportedFeature instead of InvalidMagic
    let err = NcFile::from_bytes(&gunzip(NON_SDS_GZ))
        .err()
        .expect("non-SDS HDF4 must fail");
    assert!(
        matches!(err, Error::UnsupportedFeature(_)),
        "unexpected error: {err:?}"
    );
}

#[cfg(feature = "archive")]
#[test]
fn hdf4_gzip_archive_opens_transparently() {
    let nc = NcFile::from_bytes(CERES_GZ).expect("open gzipped HDF4 stream");
    assert_eq!(nc.format(), NcFormat::Hdf4);
    let lat = nc.read_variable::<f32>("lat").unwrap();
    assert_eq!(lat.len(), 4);
}

#[test]
fn hdf4_szip_vlinked_standalone_ndg_and_multi_read_plan() {
    // 1. Standalone DFTAG_NDG + SPECIAL_COMP(SZIP) + SPECIAL_VLINKED
    let mut b = Hdf4SyntheticBuilder::new();
    // SZIP raw uncompressed stream for 4 u8 bytes: [11, 22, 33, 44]
    let mut sw = MsbBitWriter::default();
    sw.write(0b111, 3);
    for v in [11, 22, 33, 44] {
        sw.write(v, 8);
    }
    b.add(106, 1, nt_be(21)); // DFNT_UINT8
    b.add(701, 1, make_sdd(&[4], 1)); // SDD 1D[4]
    b.add(40, 2, sw.bytes); // DFTAG_COMPRESSED ref=2
    let mut sp_comp = Vec::new();
    sp_comp.extend_from_slice(&3u16.to_be_bytes()); // SPECIAL_COMP
    sp_comp.extend_from_slice(&0u16.to_be_bytes()); // COMP_HEADER_VERSION
    sp_comp.extend_from_slice(&4u32.to_be_bytes()); // uncomp len
    sp_comp.extend_from_slice(&2u16.to_be_bytes()); // data ref
    sp_comp.extend_from_slice(&0u16.to_be_bytes()); // model type STDIO
    sp_comp.extend_from_slice(&5u16.to_be_bytes()); // COMP_CODE_SZIP
    sp_comp.extend_from_slice(&(128u32 | 8u32).to_be_bytes()); // RAW | LSB
    sp_comp.extend_from_slice(&4u32.to_be_bytes()); // pixels_per_block
    sp_comp.extend_from_slice(&8u32.to_be_bytes()); // pixels_per_scanline
    sp_comp.extend_from_slice(&8u32.to_be_bytes()); // bits_per_pixel
    sp_comp.extend_from_slice(&0u32.to_be_bytes()); // pixels
    b.add(0x4000 | 702, 1, sp_comp);
    b.add(704, 1, b"szip_arr\0x\0".to_vec()); // DFTAG_SDL
    let mut ndg1 = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg1.extend_from_slice(&t.to_be_bytes());
        ndg1.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 1, ndg1);

    // 2. SPECIAL_VLINKED SDS (i16[4]: [-10, 20, -30, 40])
    b.add(106, 2, nt_be(22)); // DFNT_INT16
    b.add(701, 2, make_sdd(&[4], 2));
    b.add(
        51,
        10,
        (-10i16)
            .to_be_bytes()
            .into_iter()
            .chain((20i16).to_be_bytes())
            .collect(),
    );
    b.add(
        51,
        11,
        (-30i16)
            .to_be_bytes()
            .into_iter()
            .chain((40i16).to_be_bytes())
            .collect(),
    );
    let mut vlink_tbl = Vec::new();
    vlink_tbl.extend_from_slice(&0u16.to_be_bytes()); // next table ref
    vlink_tbl.extend_from_slice(&4u32.to_be_bytes());
    vlink_tbl.extend_from_slice(&10u16.to_be_bytes());
    vlink_tbl.extend_from_slice(&4u32.to_be_bytes());
    vlink_tbl.extend_from_slice(&11u16.to_be_bytes());
    b.add(50, 3, vlink_tbl);
    let mut sp_vlink = Vec::new();
    sp_vlink.extend_from_slice(&4u16.to_be_bytes()); // SPECIAL_VLINKED
    sp_vlink.extend_from_slice(&8u32.to_be_bytes()); // logical len
    sp_vlink.extend_from_slice(&3u16.to_be_bytes()); // DFTAG_VLINKED ref=3
    b.add(0x4000 | 702, 2, sp_vlink);
    b.add(704, 2, b"vlink_arr\0y\0".to_vec());
    let mut ndg2 = Vec::new();
    for (t, r) in [(701u16, 2u16), (106, 2), (702, 2), (704, 2)] {
        ndg2.extend_from_slice(&t.to_be_bytes());
        ndg2.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 2, ndg2);

    let raw = b.build();
    let nc = NcFile::from_bytes(&raw).expect("open synthetic NDG HDF4");
    assert_eq!(
        nc.read_variable::<u8>("szip_arr")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[11, 22, 33, 44]
    );
    assert_eq!(
        nc.read_variable::<i16>("vlink_arr")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[-10, 20, -30, 40]
    );

    // Multi-variable read plan (read_batch)
    let mut plan = nc.batch();
    let r1 = plan.post(ReadRequest::full("szip_arr"));
    let r2 = plan.post(ReadRequest {
        variable: "vlink_arr".to_string(),
        selection: BatchSelection::Slice {
            selection: NcSliceInfo {
                selections: vec![NcSliceInfoElem::Slice {
                    start: 1,
                    end: 4,
                    step: 2,
                }],
            },
            flip_axes: Vec::new(),
        },
    });
    let vals = plan.wait_all().unwrap();
    match (&vals[r1.0], &vals[r2.0]) {
        (netcdf_reader::BatchValue::UByte(a), netcdf_reader::BatchValue::Short(s)) => {
            assert_eq!(a.as_slice().unwrap(), &[11, 22, 33, 44]);
            assert_eq!(s.as_slice().unwrap(), &[20, 40]);
        }
        other => panic!("unexpected multi-read variants: {other:?}"),
    }
}

#[test]
fn hdf4_external_special_element_and_ddh_cycle_limits() {
    let mut b = Hdf4SyntheticBuilder::new();
    b.add(106, 1, nt_be(21));
    b.add(701, 1, make_sdd(&[2], 1));
    let mut sp_ext = Vec::new();
    sp_ext.extend_from_slice(&2u16.to_be_bytes()); // SPECIAL_EXT
    sp_ext.extend_from_slice(&2u32.to_be_bytes());
    b.add(0x4000 | 702, 1, sp_ext);
    b.add(704, 1, b"ext_arr\0d\0".to_vec());
    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 1, ndg);

    let err = NcFile::from_bytes(&b.build())
        .err()
        .expect("SPECIAL_EXT must fail");
    assert!(matches!(err, Error::UnsupportedFeature(_)), "{err:?}");

    // Cyclic DDH chain at offset 4 pointing to next_ddh_offset = 4
    let mut cyclic = Vec::new();
    cyclic.extend_from_slice(&[0x0E, 0x03, 0x13, 0x01]);
    cyclic.extend_from_slice(&0u16.to_be_bytes());
    cyclic.extend_from_slice(&4u32.to_be_bytes());
    let limits = SecurityLimits {
        max_visited_objects: 16,
        ..SecurityLimits::default()
    };
    let opts = NcOpenOptions::default().with_security_limits(limits);
    let cyc_err = NcFile::from_bytes_with_options(&cyclic, opts)
        .err()
        .expect("cyclic DDH must fail");
    assert!(matches!(cyc_err, Error::InvalidData(_)), "{cyc_err:?}");
}

#[test]
fn hdf4_partial_axis_slices_contiguous_and_linked() {
    // Contiguous [4, 6] f32 (`toa_lw` in ceres_like) and SPECIAL_LINKED [4, 5] i32 (`unlim_a` in linked)
    let ceres = NcFile::from_bytes(&gunzip(CERES_GZ)).unwrap();
    let full_toa = ceres.read_variable::<f32>("toa_lw").unwrap();

    // [:, 1:4]
    let sel_inner_partial = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 1,
                end: 4,
                step: 1,
            },
        ],
    };
    let got = ceres
        .read_variable_slice::<f32>("toa_lw", &sel_inner_partial)
        .unwrap();
    assert_eq!(got.shape(), &[4, 3]);
    for r in 0..4 {
        for c in 0..3 {
            assert_eq!(got[[r, c]], full_toa[[r, c + 1]]);
        }
    }

    // [1:3, :]
    let sel_outer_partial = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 1,
                end: 3,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 6,
                step: 1,
            },
        ],
    };
    let got_outer = ceres
        .read_variable_slice::<f32>("toa_lw", &sel_outer_partial)
        .unwrap();
    assert_eq!(got_outer.shape(), &[2, 6]);
    for r in 0..2 {
        for c in 0..6 {
            assert_eq!(got_outer[[r, c]], full_toa[[r + 1, c]]);
        }
    }

    // [:, ::2]
    let sel_strided = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 6,
                step: 2,
            },
        ],
    };
    let got_strided = ceres
        .read_variable_slice::<f32>("toa_lw", &sel_strided)
        .unwrap();
    assert_eq!(got_strided.shape(), &[4, 3]);
    for r in 0..4 {
        for c in 0..3 {
            assert_eq!(got_strided[[r, c]], full_toa[[r, c * 2]]);
        }
    }

    // SPECIAL_LINKED [4, 5] i32: [:, 1:4], [1:3, :], [:, ::2]
    let linked = NcFile::from_bytes(&gunzip(LINKED_GZ)).unwrap();
    let full_linked = linked.read_variable::<i32>("unlim_a").unwrap();
    let got_l1 = linked
        .read_variable_slice::<i32>("unlim_a", &sel_inner_partial)
        .unwrap();
    assert_eq!(got_l1.shape(), &[4, 3]);
    for r in 0..4 {
        for c in 0..3 {
            assert_eq!(got_l1[[r, c]], full_linked[[r, c + 1]]);
        }
    }
    let sel_l2 = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 1,
                end: 3,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 5,
                step: 1,
            },
        ],
    };
    let got_l2 = linked
        .read_variable_slice::<i32>("unlim_a", &sel_l2)
        .unwrap();
    assert_eq!(got_l2.shape(), &[2, 5]);
    for r in 0..2 {
        for c in 0..5 {
            assert_eq!(got_l2[[r, c]], full_linked[[r + 1, c]]);
        }
    }
    let sel_l3 = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 5,
                step: 2,
            },
        ],
    };
    let got_l3 = linked
        .read_variable_slice::<i32>("unlim_a", &sel_l3)
        .unwrap();
    assert_eq!(got_l3.shape(), &[4, 3]);
    for r in 0..4 {
        for c in 0..3 {
            assert_eq!(got_l3[[r, c]], full_linked[[r, c * 2]]);
        }
    }

    // Contiguous 3-D [2, 3, 4] i32: [0:1, :, 1:3] and [:, 1:3, :]
    let mut b = Hdf4SyntheticBuilder::new();
    b.add(106, 1, nt_be(24)); // DFNT_INT32 BE
    b.add(701, 1, make_sdd(&[2, 3, 4], 1));
    let mut raw3d = Vec::new();
    for i in 0..24i32 {
        raw3d.extend_from_slice(&i.to_be_bytes());
    }
    b.add(702, 1, raw3d);
    b.add(704, 1, b"cube\0z\0y\0x\0".to_vec());
    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 1, ndg);
    let nc3d = NcFile::from_bytes(&b.build()).unwrap();

    let s3a = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 1,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 3,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 1,
                end: 3,
                step: 1,
            },
        ],
    };
    let got_3a = nc3d.read_variable_slice::<i32>("cube", &s3a).unwrap();
    assert_eq!(got_3a.shape(), &[1, 3, 2]);
    assert_eq!(got_3a.as_slice().unwrap(), &[1, 2, 5, 6, 9, 10]);

    let s3b = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 2,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 1,
                end: 3,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
        ],
    };
    let got_3b = nc3d.read_variable_slice::<i32>("cube", &s3b).unwrap();
    assert_eq!(got_3b.shape(), &[2, 2, 4]);
    assert_eq!(
        got_3b.as_slice().unwrap(),
        &[4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23]
    );
}

#[test]
fn hdf4_security_limits_enforced_for_chunks_and_ddhs() {
    // 1. Tight max_chunk_bytes rejects oversized SPECIAL_CHUNKED chunks with ResourceLimit
    let limits = SecurityLimits {
        max_chunk_bytes: 16, // chunk_sparse_f4 chunks are 2x4x4 = 32 bytes
        ..SecurityLimits::default()
    };
    let opts = NcOpenOptions::default().with_security_limits(limits);
    let chunked = NcFile::from_bytes_with_options(&gunzip(CHUNKED_GZ), opts).unwrap();
    let err = chunked
        .read_variable::<f32>("chunk_sparse_f4")
        .err()
        .expect("tight max_chunk_bytes must reject 32-byte chunk");
    assert!(
        err.is_resource_limit(),
        "expected resource limit, got {err:?}"
    );

    // 2. Tight max_visited_objects rejects non-cyclic DDH chain exceeding the limit
    let mut chain = Vec::new();
    chain.extend_from_slice(&[0x0E, 0x03, 0x13, 0x01]);
    // 5 linked empty DDH blocks at offsets 4, 10, 16, 22, 28
    for idx in 0..5u32 {
        let next = if idx < 4 { 4 + (idx + 1) * 6 } else { 0 };
        chain.extend_from_slice(&0u16.to_be_bytes());
        chain.extend_from_slice(&next.to_be_bytes());
    }
    let ddh_limits = SecurityLimits {
        max_visited_objects: 3,
        ..SecurityLimits::default()
    };
    let ddh_opts = NcOpenOptions::default().with_security_limits(ddh_limits);
    let ddh_err = NcFile::from_bytes_with_options(&chain, ddh_opts)
        .err()
        .expect("tight max_visited_objects must reject 5-block DDH chain");
    assert!(
        ddh_err.is_resource_limit(),
        "expected resource limit, got {ddh_err:?}"
    );
}

#[test]
fn hdf4_unwritten_chunk_dd_preserves_fill_value() {
    // 1-D i32[4] chunked with chunk_length=2; chunk [0] is written [10, 20],
    // chunk [1] points to an unwritten placeholder DD (offset=u32::MAX, len=0) -> fill -777.
    let mut dds: Vec<(u16, u16, u32, u32, Option<Vec<u8>>)> = Vec::with_capacity(8);
    dds.push((106, 1, 0, 0, Some(nt_be(24)))); // DFNT_INT32 BE
    dds.push((701, 1, 0, 0, Some(make_sdd(&[4], 1))));
    // Written chunk [0] (tag=61, ref=10)
    let mut c0 = Vec::new();
    c0.extend_from_slice(&10i32.to_be_bytes());
    c0.extend_from_slice(&20i32.to_be_bytes());
    dds.push((61, 10, 0, 0, Some(c0)));
    // Unwritten placeholder chunk [1] (tag=61, ref=11)
    dds.push((61, 11, u32::MAX, 0, None));

    // Chunk table Vdata (_HDF_CHK_TBL_): interlace=0, 2 entries, 10 bytes/entry ([u32 origin, u16 tag, u16 ref] -> 8 bytes)
    let mut vh = Vec::new();
    vh.extend_from_slice(&0u16.to_be_bytes()); // interlace = FULL_INTERLACE
    vh.extend_from_slice(&2u32.to_be_bytes()); // nentries = 2
    vh.extend_from_slice(&8u16.to_be_bytes()); // vsize = 8
    vh.extend_from_slice(&3u16.to_be_bytes()); // nfields = 3
                                               // field_types: [25 (u32), 23 (u16), 23 (u16)]
    for ft in [25u16, 23, 23] {
        vh.extend_from_slice(&ft.to_be_bytes());
    }
    // isize_bytes: [4, 2, 2]
    for sz in [4u16, 2, 2] {
        vh.extend_from_slice(&sz.to_be_bytes());
    }
    // offsets: [0, 4, 6]
    for off in [0u16, 4, 6] {
        vh.extend_from_slice(&off.to_be_bytes());
    }
    // orders: [1, 1, 1]
    for ord in [1u16, 1, 1] {
        vh.extend_from_slice(&ord.to_be_bytes());
    }
    for fname in ["origin", "chk_tag", "chk_ref"] {
        vh.extend_from_slice(&(fname.len() as u16).to_be_bytes());
        vh.extend_from_slice(fname.as_bytes());
    }
    let tbl_name = b"_HDF_CHK_TBL_";
    vh.extend_from_slice(&(tbl_name.len() as u16).to_be_bytes());
    vh.extend_from_slice(tbl_name);
    vh.extend_from_slice(&(tbl_name.len() as u16).to_be_bytes());
    vh.extend_from_slice(tbl_name);
    dds.push((1962, 5, 0, 0, Some(vh)));

    let mut vs = Vec::new();
    // entry 0: origin=0, tag=61, ref=10
    vs.extend_from_slice(&0u32.to_be_bytes());
    vs.extend_from_slice(&61u16.to_be_bytes());
    vs.extend_from_slice(&10u16.to_be_bytes());
    // entry 1: origin=1, tag=61, ref=11 (unwritten DD)
    vs.extend_from_slice(&1u32.to_be_bytes());
    vs.extend_from_slice(&61u16.to_be_bytes());
    vs.extend_from_slice(&11u16.to_be_bytes());
    dds.push((1963, 5, 0, 0, Some(vs)));

    // SPECIAL_CHUNKED header (tag=0x4000|702, ref=1)
    let mut sp_chk = Vec::new();
    sp_chk.extend_from_slice(&5u16.to_be_bytes()); // 0..2: SPECIAL_CHUNKED
    sp_chk.extend_from_slice(&0u8.to_be_bytes()); // 2..3: version=0
    sp_chk.extend_from_slice(&0u32.to_be_bytes()); // 3..7: header_len / misc
    sp_chk.extend_from_slice(&0u32.to_be_bytes()); // 7..11: flag (no comp)
    sp_chk.extend_from_slice(&16u32.to_be_bytes()); // 11..15: logical_len = 16
    sp_chk.extend_from_slice(&0u64.to_be_bytes()); // 15..23
    sp_chk.extend_from_slice(&0u16.to_be_bytes()); // 23..25
    sp_chk.extend_from_slice(&5u16.to_be_bytes()); // 25..27: chunk_table_ref = 5
    sp_chk.extend_from_slice(&0u32.to_be_bytes()); // bytes 27..31
    sp_chk.extend_from_slice(&1u32.to_be_bytes()); // ndims = 1
                                                   // dim record: [u32 flag, u32 dim_len, u32 chunk_len]
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&4u32.to_be_bytes());
    sp_chk.extend_from_slice(&2u32.to_be_bytes());
    // fill_val_len = 4, fill = -777i32
    sp_chk.extend_from_slice(&4u32.to_be_bytes());
    sp_chk.extend_from_slice(&(-777i32).to_be_bytes());
    dds.push((0x4000 | 702, 1, 0, 0, Some(sp_chk)));

    dds.push((704, 1, 0, 0, Some(b"sparse_unwritten\0x\0".to_vec())));
    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    dds.push((720, 1, 0, 0, Some(ndg)));

    let mut out = Vec::new();
    out.extend_from_slice(&[0x0E, 0x03, 0x13, 0x01]);
    out.extend_from_slice(&(dds.len() as u16).to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    let dd_start = out.len();
    out.resize(dd_start + dds.len() * 12, 0);
    for (i, (t, r, un_off, un_len, data_opt)) in dds.into_iter().enumerate() {
        let (off, len) = if let Some(data) = data_opt {
            let o = out.len() as u32;
            let l = data.len() as u32;
            out.extend_from_slice(&data);
            (o, l)
        } else {
            (un_off, un_len)
        };
        let slot = dd_start + i * 12;
        out[slot..slot + 2].copy_from_slice(&t.to_be_bytes());
        out[slot + 2..slot + 4].copy_from_slice(&r.to_be_bytes());
        out[slot + 4..slot + 8].copy_from_slice(&off.to_be_bytes());
        out[slot + 8..slot + 12].copy_from_slice(&len.to_be_bytes());
    }

    let nc = NcFile::from_bytes(&out).unwrap();
    let arr = nc.read_variable::<i32>("sparse_unwritten").unwrap();
    assert_eq!(arr.as_slice().unwrap(), &[10, 20, -777, -777]);
}

fn make_vgroup(name: &str, class: &str, members: &[(u16, u16)]) -> Vec<u8> {
    let mut out = Vec::new();
    let n = u16::try_from(members.len()).expect("vgroup member count");
    out.extend_from_slice(&n.to_be_bytes());
    for &(tag, _) in members {
        out.extend_from_slice(&tag.to_be_bytes());
    }
    for &(_, ref_id) in members {
        out.extend_from_slice(&ref_id.to_be_bytes());
    }
    let name_len = u16::try_from(name.len()).expect("vgroup name len");
    out.extend_from_slice(&name_len.to_be_bytes());
    out.extend_from_slice(name.as_bytes());
    let class_len = u16::try_from(class.len()).expect("vgroup class len");
    out.extend_from_slice(&class_len.to_be_bytes());
    out.extend_from_slice(class.as_bytes());
    out
}

fn f32_be_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}

fn make_dim_val_vdata(size: i32) -> (Vec<u8>, Vec<u8>) {
    let mut vh = Vec::new();
    vh.extend_from_slice(&0u16.to_be_bytes()); // interlace
    vh.extend_from_slice(&1u32.to_be_bytes()); // nentries
    vh.extend_from_slice(&4u16.to_be_bytes()); // vsize
    vh.extend_from_slice(&1u16.to_be_bytes()); // nfields
    vh.extend_from_slice(&24u16.to_be_bytes()); // DFNT_INT32
    vh.extend_from_slice(&4u16.to_be_bytes()); // isize
    vh.extend_from_slice(&0u16.to_be_bytes()); // offset
    vh.extend_from_slice(&1u16.to_be_bytes()); // order
    for s in ["Values", "DimVal", "DimVal0.1"] {
        vh.extend_from_slice(&(s.len() as u16).to_be_bytes());
        vh.extend_from_slice(s.as_bytes());
    }
    let vs = size.to_be_bytes().to_vec();
    (vh, vs)
}

#[test]
fn hdf4_cdf_root_preserves_sds_referenced_by_user_vgroups_and_duplicate_names() {
    let mut b = Hdf4SyntheticBuilder::new();
    b.add(106, 1, nt_be(5)); // DFNT_FLOAT32 BE

    // Dimensions (Dim0.0 with DimVal0.1 VH/VS)
    let (vh2, vs2) = make_dim_val_vdata(2);
    b.add(1962, 20, vh2);
    b.add(1963, 20, vs2);
    b.add(1965, 20, make_vgroup("dim_2", "Dim0.0", &[(1962, 20)]));

    let (vh3, vs3) = make_dim_val_vdata(3);
    b.add(1962, 21, vh3);
    b.add(1963, 21, vs3);
    b.add(1965, 21, make_vgroup("dim_3", "Dim0.0", &[(1962, 21)]));

    // SDS 1: toa_lw ([1.0, 2.0])
    b.add(701, 1, make_sdd(&[2], 1));
    b.add(702, 1, f32_be_bytes(&[1.0, 2.0]));
    let mut ndg1 = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1)] {
        ndg1.extend_from_slice(&t.to_be_bytes());
        ndg1.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 1, ndg1);
    b.add(
        1965,
        10,
        make_vgroup("toa_lw", "Var0.0", &[(1965, 20), (701, 1), (720, 1)]),
    );

    // SDS 2: flux 1 ([10.0, 20.0])
    b.add(701, 2, make_sdd(&[2], 1));
    b.add(702, 2, f32_be_bytes(&[10.0, 20.0]));
    let mut ndg2 = Vec::new();
    for (t, r) in [(701u16, 2u16), (106, 1), (702, 2)] {
        ndg2.extend_from_slice(&t.to_be_bytes());
        ndg2.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 2, ndg2);
    b.add(
        1965,
        11,
        make_vgroup("flux", "Var0.0", &[(1965, 20), (701, 2), (720, 2)]),
    );

    // SDS 3: flux 2 ([30.0, 40.0, 50.0]) - duplicate SDS name with different shape
    b.add(701, 3, make_sdd(&[3], 1));
    b.add(702, 3, f32_be_bytes(&[30.0, 40.0, 50.0]));
    let mut ndg3 = Vec::new();
    for (t, r) in [(701u16, 3u16), (106, 1), (702, 3)] {
        ndg3.extend_from_slice(&t.to_be_bytes());
        ndg3.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 3, ndg3);
    b.add(
        1965,
        12,
        make_vgroup("flux", "Var0.0", &[(1965, 21), (701, 3), (720, 3)]),
    );

    // CDF0.0 root containing all 3 Var0.0 SDSs
    b.add(
        1965,
        1,
        make_vgroup("CDF0.0", "CDF0.0", &[(1965, 10), (1965, 11), (1965, 12)]),
    );

    // User Vgroups:
    // - region_a -> total_sky -> toa_lw & flux 1 via DFTAG_NDG
    b.add(
        1965,
        31,
        make_vgroup("total_sky", "UserGroup", &[(720, 1), (720, 2)]),
    );
    b.add(
        1965,
        30,
        make_vgroup("region_a", "UserGroup", &[(1965, 31)]),
    );

    // - region_b -> total_sky -> flux 2 via DFTAG_NDG
    b.add(1965, 33, make_vgroup("total_sky", "UserGroup", &[(720, 3)]));
    b.add(
        1965,
        32,
        make_vgroup("region_b", "UserGroup", &[(1965, 33)]),
    );

    // - Duplicate top-level sibling Vgroup region_a referencing flux 2 (must be ignored)
    b.add(1965, 35, make_vgroup("total_sky", "UserGroup", &[(720, 3)]));
    b.add(
        1965,
        34,
        make_vgroup("region_a", "UserGroup", &[(1965, 35)]),
    );

    // - Direct-Var0.0 child Vgroup direct_cat referencing toa_lw via DFTAG_VG
    b.add(
        1965,
        36,
        make_vgroup("direct_cat", "UserGroup", &[(1965, 10)]),
    );

    let raw = b.build();
    let nc = NcFile::from_bytes(&raw).expect("open synthetic CDF0.0 + user Vgroups HDF4");

    // Root / exposes toa_lw and flux 1 (first-win), with declared root dimensions
    assert_eq!(
        nc.read_variable::<f32>("toa_lw")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.0]
    );
    assert_eq!(
        nc.read_variable::<f32>("flux").unwrap().as_slice().unwrap(),
        &[10.0, 20.0]
    );
    let root_dims: Vec<&str> = nc
        .root_group()
        .unwrap()
        .dimensions
        .iter()
        .map(|d| d.name.as_str())
        .collect();
    assert!(root_dims.contains(&"dim_2"));

    // User Vgroup paths
    assert_eq!(
        nc.read_variable::<f32>("region_a/total_sky/toa_lw")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.0]
    );
    assert_eq!(
        nc.read_variable::<f32>("region_a/total_sky/flux")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[10.0, 20.0]
    );
    assert_eq!(
        nc.read_variable::<f32>("region_b/total_sky/flux")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[30.0, 40.0, 50.0]
    );

    // Direct Var0.0 child Vgroup
    assert_eq!(
        nc.read_variable::<f32>("direct_cat/toa_lw")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.0]
    );
    let direct_cat = nc.group("direct_cat").unwrap();
    assert!(!direct_cat.dimensions.is_empty());
    assert_eq!(direct_cat.dimensions[0].name, "dim_2");
    assert_eq!(direct_cat.dimensions[0].size, 2);

    // All variable manifests succeed with consistent shapes
    let manifests = nc.all_variable_manifests().unwrap();
    let manifest_map: std::collections::HashMap<String, Vec<u64>> = manifests
        .into_iter()
        .map(|(path, m)| (path, m.dataset_shape))
        .collect();
    assert_eq!(manifest_map.get("toa_lw"), Some(&vec![2]));
    assert_eq!(manifest_map.get("flux"), Some(&vec![2]));
    assert_eq!(
        manifest_map.get("region_a/total_sky/toa_lw"),
        Some(&vec![2])
    );
    assert_eq!(manifest_map.get("region_a/total_sky/flux"), Some(&vec![2]));
    assert_eq!(manifest_map.get("region_b/total_sky/flux"), Some(&vec![3]));
    assert_eq!(manifest_map.get("direct_cat/toa_lw"), Some(&vec![2]));
}
