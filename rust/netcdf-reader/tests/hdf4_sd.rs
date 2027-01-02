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

struct SpyHdf4Storage {
    inner: netcdf_reader::BytesStorage,
    read_range_calls: std::sync::atomic::AtomicUsize,
    read_range_into_calls: std::sync::atomic::AtomicUsize,
    read_ranges_into_calls: std::sync::atomic::AtomicUsize,
    read_ranges_into_items: std::sync::atomic::AtomicUsize,
    all_ranges_sorted: std::sync::atomic::AtomicBool,
    per_call_latency: std::time::Duration,
}

impl SpyHdf4Storage {
    fn new(bytes: Vec<u8>) -> Self {
        Self::with_latency(bytes, std::time::Duration::ZERO)
    }

    fn with_latency(bytes: Vec<u8>, per_call_latency: std::time::Duration) -> Self {
        Self {
            inner: netcdf_reader::BytesStorage::new(bytes),
            read_range_calls: std::sync::atomic::AtomicUsize::new(0),
            read_range_into_calls: std::sync::atomic::AtomicUsize::new(0),
            read_ranges_into_calls: std::sync::atomic::AtomicUsize::new(0),
            read_ranges_into_items: std::sync::atomic::AtomicUsize::new(0),
            all_ranges_sorted: std::sync::atomic::AtomicBool::new(true),
            per_call_latency,
        }
    }

    fn reset(&self) {
        use std::sync::atomic::Ordering;
        self.read_range_calls.store(0, Ordering::Relaxed);
        self.read_range_into_calls.store(0, Ordering::Relaxed);
        self.read_ranges_into_calls.store(0, Ordering::Relaxed);
        self.read_ranges_into_items.store(0, Ordering::Relaxed);
        self.all_ranges_sorted.store(true, Ordering::Relaxed);
    }

    fn maybe_sleep(&self) {
        if !self.per_call_latency.is_zero() {
            std::thread::sleep(self.per_call_latency);
        }
    }
}

impl netcdf_reader::Storage for SpyHdf4Storage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(
        &self,
        offset: u64,
        len: usize,
    ) -> hdf5_reader::error::Result<netcdf_reader::StorageBuffer> {
        use std::sync::atomic::Ordering;
        self.maybe_sleep();
        self.read_range_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.read_range(offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> hdf5_reader::error::Result<()> {
        use std::sync::atomic::Ordering;
        self.maybe_sleep();
        self.read_range_into_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.read_range_into(offset, dst)
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> hdf5_reader::error::Result<()> {
        use std::sync::atomic::Ordering;
        self.maybe_sleep();
        self.read_ranges_into_calls.fetch_add(1, Ordering::Relaxed);
        self.read_ranges_into_items
            .fetch_add(ops.len(), Ordering::Relaxed);
        if !ops.windows(2).all(|w| w[0].0 <= w[1].0) {
            self.all_ranges_sorted.store(false, Ordering::Relaxed);
        }
        for (offset, dst) in ops.iter_mut() {
            self.inner.read_range_into(*offset, dst)?;
        }
        Ok(())
    }
}

/// Build a synthetic 1D chunked HDF4-SD file with `num_chunks` chunks of `chunk_len` `i32`s.
/// Chunks are emitted into the file in reverse logical order so offset sorting is exercised.
fn build_synthetic_chunked_i32_hdf4(
    var_name: &str,
    num_chunks: usize,
    chunk_len: usize,
    deflate_chunks: bool,
) -> Vec<u8> {
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    let total_elems = (num_chunks * chunk_len) as u32;
    let logical_bytes = total_elems * 4;
    let mut b = Hdf4SyntheticBuilder::new();
    b.add(106, 1, nt_be(24)); // DFNT_INT32 BE
    b.add(701, 1, make_sdd(&[total_elems], 1));

    // Emit chunks in reverse order so physical file offsets oppose logical chunk order.
    for idx in (0..num_chunks).rev() {
        let mut raw_chunk = Vec::with_capacity(chunk_len * 4);
        for j in 0..chunk_len {
            let val = (idx * chunk_len + j) as i32 * 7 - 100;
            raw_chunk.extend_from_slice(&val.to_be_bytes());
        }
        let chk_ref = (100 + idx) as u16;
        if deflate_chunks {
            let data_ref = (300 + idx) as u16;
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&raw_chunk).expect("deflate chunk");
            let comp_bytes = enc.finish().expect("finish deflate");
            b.add(40, data_ref, comp_bytes); // DFTAG_COMPRESSED

            let mut sp_comp = Vec::new();
            sp_comp.extend_from_slice(&3u16.to_be_bytes()); // SPECIAL_COMP
            sp_comp.extend_from_slice(&0u16.to_be_bytes()); // version
            sp_comp.extend_from_slice(&(raw_chunk.len() as u32).to_be_bytes()); // uncomp_len
            sp_comp.extend_from_slice(&data_ref.to_be_bytes()); // data_ref
            sp_comp.extend_from_slice(&0u16.to_be_bytes()); // model STDIO
            sp_comp.extend_from_slice(&4u16.to_be_bytes()); // COMP_CODE_DEFLATE
            sp_comp.extend_from_slice(&6u32.to_be_bytes()); // deflate level
            b.add(0x4000 | 61, chk_ref, sp_comp);
        } else {
            b.add(61, chk_ref, raw_chunk);
        }
    }

    // Chunk table Vdata (_HDF_CHK_TBL_)
    let mut vh = Vec::new();
    vh.extend_from_slice(&0u16.to_be_bytes()); // FULL_INTERLACE
    vh.extend_from_slice(&(num_chunks as u32).to_be_bytes());
    vh.extend_from_slice(&8u16.to_be_bytes()); // vsize
    vh.extend_from_slice(&3u16.to_be_bytes()); // nfields
    for ft in [25u16, 23, 23] {
        vh.extend_from_slice(&ft.to_be_bytes());
    }
    for sz in [4u16, 2, 2] {
        vh.extend_from_slice(&sz.to_be_bytes());
    }
    for off in [0u16, 4, 6] {
        vh.extend_from_slice(&off.to_be_bytes());
    }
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
    b.add(1962, 5, vh);

    let mut vs = Vec::new();
    for idx in 0..num_chunks {
        vs.extend_from_slice(&(idx as u32).to_be_bytes());
        vs.extend_from_slice(&61u16.to_be_bytes());
        vs.extend_from_slice(&((100 + idx) as u16).to_be_bytes());
    }
    b.add(1963, 5, vs);

    let mut sp_chk = Vec::new();
    sp_chk.extend_from_slice(&5u16.to_be_bytes()); // SPECIAL_CHUNKED
    sp_chk.extend_from_slice(&0u8.to_be_bytes());
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    let flag = if deflate_chunks { 3u32 } else { 0u32 };
    sp_chk.extend_from_slice(&flag.to_be_bytes());
    sp_chk.extend_from_slice(&logical_bytes.to_be_bytes());
    sp_chk.extend_from_slice(&0u64.to_be_bytes());
    sp_chk.extend_from_slice(&0u16.to_be_bytes());
    sp_chk.extend_from_slice(&5u16.to_be_bytes()); // chunk_table_ref
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&1u32.to_be_bytes()); // ndims = 1
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&total_elems.to_be_bytes());
    sp_chk.extend_from_slice(&(chunk_len as u32).to_be_bytes());
    sp_chk.extend_from_slice(&4u32.to_be_bytes());
    sp_chk.extend_from_slice(&(-999i32).to_be_bytes());
    b.add(0x4000 | 702, 1, sp_chk);

    let mut sdl = var_name.as_bytes().to_vec();
    sdl.extend_from_slice(b"\0x\0");
    b.add(704, 1, sdl);

    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 1, ndg);
    b.build()
}

#[test]
fn hdf4_chunked_plain_hyperslab_uses_read_ranges_into() {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    let raw = build_synthetic_chunked_i32_hdf4("plain_chunks", 6, 4, false);
    let spy = Arc::new(SpyHdf4Storage::new(raw));
    let hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        spy.clone(),
        NcOpenOptions::default(),
    )
    .expect("open synthetic plain chunked HDF4");

    // Warm the OnceLock chunk table so counts reflect only chunk payload I/O.
    let _ = hdf4.variable_manifest("plain_chunks").unwrap();
    spy.reset();

    let full = hdf4.read_variable::<i32>("plain_chunks").unwrap();
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_items.load(Ordering::Relaxed), 6);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert!(spy.all_ranges_sorted.load(Ordering::Relaxed));
    let expected: Vec<i32> = (0..24).map(|i| i * 7 - 100).collect();
    assert_eq!(full.as_slice().unwrap(), expected.as_slice());

    // Sub-slice intersecting 4 chunks -> 1 read_ranges_into call with 4 ranges.
    spy.reset();
    let sel = NcSliceInfo {
        selections: vec![NcSliceInfoElem::Slice {
            start: 4,
            end: 20,
            step: 1,
        }],
    };
    let sub = hdf4
        .read_variable_slice::<i32>("plain_chunks", &sel)
        .unwrap();
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_items.load(Ordering::Relaxed), 4);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert!(spy.all_ranges_sorted.load(Ordering::Relaxed));
    assert_eq!(sub.as_slice().unwrap(), &expected[4..20]);
}

#[test]
fn hdf4_chunked_special_comp_hyperslab_uses_two_pass_read_ranges_into() {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    // 1. Real HDF4 fixture with 3D DEFLATE SPECIAL_COMP chunks.
    let fixture = gunzip(CHUNKED_GZ);
    let baseline = NcFile::from_bytes(&fixture)
        .unwrap()
        .read_variable::<i32>("chunk_deflate_i4")
        .unwrap();

    let spy = Arc::new(SpyHdf4Storage::new(fixture));
    let hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        spy.clone(),
        NcOpenOptions::default(),
    )
    .expect("open chunked.hdf via SpyHdf4Storage");
    let _ = hdf4.variable_manifest("chunk_deflate_i4").unwrap();
    spy.reset();

    let actual = hdf4.read_variable::<i32>("chunk_deflate_i4").unwrap();
    assert_eq!(actual, baseline);
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 2);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert!(spy.all_ranges_sorted.load(Ordering::Relaxed));

    // 2. Synthetic 8-chunk DEFLATE dataset in reverse offset order.
    let syn_raw = build_synthetic_chunked_i32_hdf4("comp_chunks", 8, 4, true);
    let syn_spy = Arc::new(SpyHdf4Storage::new(syn_raw));
    let syn_hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        syn_spy.clone(),
        NcOpenOptions::default(),
    )
    .unwrap();
    let _ = syn_hdf4.variable_manifest("comp_chunks").unwrap();
    syn_spy.reset();

    let syn_vals = syn_hdf4.read_variable::<i32>("comp_chunks").unwrap();
    assert_eq!(syn_spy.read_ranges_into_calls.load(Ordering::Relaxed), 2);
    assert_eq!(syn_spy.read_ranges_into_items.load(Ordering::Relaxed), 16);
    assert_eq!(syn_spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert!(syn_spy.all_ranges_sorted.load(Ordering::Relaxed));
    let expected: Vec<i32> = (0..32).map(|i| i * 7 - 100).collect();
    assert_eq!(syn_vals.as_slice().unwrap(), expected.as_slice());
}

#[test]
fn hdf4_chunked_single_chunk_uses_direct_read_range() {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    // Single plain chunk slice -> direct read_range, 0 read_ranges_into.
    let plain_raw = build_synthetic_chunked_i32_hdf4("plain_single", 4, 4, false);
    let plain_spy = Arc::new(SpyHdf4Storage::new(plain_raw));
    let plain_hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        plain_spy.clone(),
        NcOpenOptions::default(),
    )
    .unwrap();
    let _ = plain_hdf4.variable_manifest("plain_single").unwrap();
    plain_spy.reset();

    let sel = NcSliceInfo {
        selections: vec![NcSliceInfoElem::Slice {
            start: 4,
            end: 8,
            step: 1,
        }],
    };
    let sub = plain_hdf4
        .read_variable_slice::<i32>("plain_single", &sel)
        .unwrap();
    assert_eq!(plain_spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(plain_spy.read_range_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        sub.as_slice().unwrap(),
        &[4 * 7 - 100, 5 * 7 - 100, 6 * 7 - 100, 7 * 7 - 100]
    );

    // Single SPECIAL_COMP chunk slice -> 2 direct read_range calls, 0 read_ranges_into.
    let comp_raw = build_synthetic_chunked_i32_hdf4("comp_single", 4, 4, true);
    let comp_spy = Arc::new(SpyHdf4Storage::new(comp_raw));
    let comp_hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        comp_spy.clone(),
        NcOpenOptions::default(),
    )
    .unwrap();
    let _ = comp_hdf4.variable_manifest("comp_single").unwrap();
    comp_spy.reset();

    let sub_comp = comp_hdf4
        .read_variable_slice::<i32>("comp_single", &sel)
        .unwrap();
    assert_eq!(comp_spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(comp_spy.read_range_calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        sub_comp.as_slice().unwrap(),
        &[4 * 7 - 100, 5 * 7 - 100, 6 * 7 - 100, 7 * 7 - 100]
    );
}

#[test]
fn hdf4_chunked_special_linked_fallback_reads_exact_values() {
    // 1-D i32[4] chunked with chunk_length=2:
    // - chunk [0] is SPECIAL_LINKED across two 4-byte DFTAG_LINKED blocks ([10, 20])
    // - chunk [1] is plain contiguous ([30, 40])
    let mut b = Hdf4SyntheticBuilder::new();
    b.add(106, 1, nt_be(24)); // DFNT_INT32 BE
    b.add(701, 1, make_sdd(&[4], 1));

    // Linked blocks for chunk [0]
    b.add(20, 50, 10i32.to_be_bytes().to_vec()); // DFTAG_LINKED block 1
    b.add(20, 51, 20i32.to_be_bytes().to_vec()); // DFTAG_LINKED block 2
    let mut link_tbl = Vec::new();
    link_tbl.extend_from_slice(&0u16.to_be_bytes()); // next_ref = 0
    link_tbl.extend_from_slice(&50u16.to_be_bytes());
    link_tbl.extend_from_slice(&51u16.to_be_bytes());
    b.add(20, 49, link_tbl);

    let mut sp_linked = Vec::new();
    sp_linked.extend_from_slice(&1u16.to_be_bytes()); // SPECIAL_LINKED
    sp_linked.extend_from_slice(&8u32.to_be_bytes()); // logical_len = 8
    sp_linked.extend_from_slice(&4u32.to_be_bytes()); // first_len
    sp_linked.extend_from_slice(&4u32.to_be_bytes()); // blk_len
    sp_linked.extend_from_slice(&49u16.to_be_bytes()); // link_ref = 49
    b.add(0x4000 | 61, 10, sp_linked);

    // Plain chunk [1]
    let mut c1 = Vec::new();
    c1.extend_from_slice(&30i32.to_be_bytes());
    c1.extend_from_slice(&40i32.to_be_bytes());
    b.add(61, 11, c1);

    let mut vh = Vec::new();
    vh.extend_from_slice(&0u16.to_be_bytes());
    vh.extend_from_slice(&2u32.to_be_bytes());
    vh.extend_from_slice(&8u16.to_be_bytes());
    vh.extend_from_slice(&3u16.to_be_bytes());
    for ft in [25u16, 23, 23] {
        vh.extend_from_slice(&ft.to_be_bytes());
    }
    for sz in [4u16, 2, 2] {
        vh.extend_from_slice(&sz.to_be_bytes());
    }
    for off in [0u16, 4, 6] {
        vh.extend_from_slice(&off.to_be_bytes());
    }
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
    b.add(1962, 5, vh);

    let mut vs = Vec::new();
    vs.extend_from_slice(&0u32.to_be_bytes());
    vs.extend_from_slice(&61u16.to_be_bytes());
    vs.extend_from_slice(&10u16.to_be_bytes());
    vs.extend_from_slice(&1u32.to_be_bytes());
    vs.extend_from_slice(&61u16.to_be_bytes());
    vs.extend_from_slice(&11u16.to_be_bytes());
    b.add(1963, 5, vs);

    let mut sp_chk = Vec::new();
    sp_chk.extend_from_slice(&5u16.to_be_bytes());
    sp_chk.extend_from_slice(&0u8.to_be_bytes());
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&16u32.to_be_bytes());
    sp_chk.extend_from_slice(&0u64.to_be_bytes());
    sp_chk.extend_from_slice(&0u16.to_be_bytes());
    sp_chk.extend_from_slice(&5u16.to_be_bytes());
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&1u32.to_be_bytes());
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&4u32.to_be_bytes());
    sp_chk.extend_from_slice(&2u32.to_be_bytes());
    sp_chk.extend_from_slice(&4u32.to_be_bytes());
    sp_chk.extend_from_slice(&(-999i32).to_be_bytes());
    b.add(0x4000 | 702, 1, sp_chk);

    b.add(704, 1, b"mixed_linked_chunk\0x\0".to_vec());
    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 1, ndg);

    let nc = NcFile::from_bytes(&b.build()).unwrap();
    let arr = nc.read_variable::<i32>("mixed_linked_chunk").unwrap();
    assert_eq!(arr.as_slice().unwrap(), &[10, 20, 30, 40]);
}

#[test]
fn hdf4_raw_chunks_uses_single_read_ranges_into_and_preserves_order() {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    let raw = build_synthetic_chunked_i32_hdf4("raw_chunks", 6, 4, false);
    let spy = Arc::new(SpyHdf4Storage::new(raw.clone()));
    let hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        spy.clone(),
        NcOpenOptions::default(),
    )
    .unwrap();
    let _ = hdf4.variable_manifest("raw_chunks").unwrap();
    spy.reset();

    // Request chunks out of both logical and physical offset order.
    let requested = vec![vec![5], vec![1], vec![4], vec![0]];
    let res = hdf4
        .read_raw_chunks("raw_chunks", Some(&requested), true)
        .unwrap();
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_items.load(Ordering::Relaxed), 4);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert!(spy.all_ranges_sorted.load(Ordering::Relaxed));

    let payloads = res.payloads.expect("payloads included");
    assert_eq!(payloads.len(), 4);
    for (req_coord, bytes) in requested.iter().zip(&payloads) {
        let idx = req_coord[0] as usize;
        let expected_vals: Vec<i32> = (0..4).map(|j| (idx * 4 + j) as i32 * 7 - 100).collect();
        let actual_vals: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(actual_vals, expected_vals);
    }

    // Up-front max_read_bytes validation rejects before issuing any storage I/O.
    let tight_spy = Arc::new(SpyHdf4Storage::new(raw));
    let tight_opts = NcOpenOptions::default().with_max_read_bytes(32); // 4 chunks * 16 bytes = 64 > 32
    let tight_hdf4 =
        netcdf_reader::hdf4::Hdf4File::from_storage_with_options(tight_spy.clone(), tight_opts)
            .unwrap();
    let _ = tight_hdf4.variable_manifest("raw_chunks").unwrap();
    tight_spy.reset();

    let err = tight_hdf4
        .read_raw_chunks("raw_chunks", Some(&requested), true)
        .err()
        .expect("exceeding max_read_bytes must fail");
    assert!(matches!(err, Error::InvalidData(_)));
    assert_eq!(tight_spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(tight_spy.read_range_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn hdf4_linked_variable_multi_span_uses_read_ranges_into() {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    // 1-D i32[6] stored as SPECIAL_LINKED across 3 disjoint DFTAG_LINKED blocks
    // emitted in reverse file-offset order.
    let mut b = Hdf4SyntheticBuilder::new();
    b.add(106, 1, nt_be(24)); // DFNT_INT32 BE
    b.add(701, 1, make_sdd(&[6], 1));

    let make_pair = |a: i32, c: i32| -> Vec<u8> {
        let mut v = Vec::with_capacity(8);
        v.extend_from_slice(&a.to_be_bytes());
        v.extend_from_slice(&c.to_be_bytes());
        v
    };
    b.add(20, 52, make_pair(50, 60)); // span 2 at lowest offset
    b.add(20, 51, make_pair(30, 40)); // span 1 at middle offset
    b.add(20, 50, make_pair(10, 20)); // span 0 at highest offset

    let mut link_tbl = Vec::new();
    link_tbl.extend_from_slice(&0u16.to_be_bytes()); // next_ref = 0
    link_tbl.extend_from_slice(&50u16.to_be_bytes());
    link_tbl.extend_from_slice(&51u16.to_be_bytes());
    link_tbl.extend_from_slice(&52u16.to_be_bytes());
    b.add(20, 49, link_tbl);

    let mut sp_linked = Vec::new();
    sp_linked.extend_from_slice(&1u16.to_be_bytes()); // SPECIAL_LINKED
    sp_linked.extend_from_slice(&24u32.to_be_bytes()); // logical_len = 24
    sp_linked.extend_from_slice(&8u32.to_be_bytes()); // first_len
    sp_linked.extend_from_slice(&8u32.to_be_bytes()); // blk_len
    sp_linked.extend_from_slice(&49u16.to_be_bytes()); // link_ref = 49
    b.add(0x4000 | 702, 1, sp_linked);

    b.add(704, 1, b"multi_span_linked\0x\0".to_vec());
    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 1, ndg);

    let raw = b.build();
    let spy = Arc::new(SpyHdf4Storage::new(raw));
    let hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        spy.clone(),
        NcOpenOptions::default(),
    )
    .unwrap();
    spy.reset();

    let actual = hdf4.read_variable::<i32>("multi_span_linked").unwrap();
    assert_eq!(actual.as_slice().unwrap(), &[10, 20, 30, 40, 50, 60]);
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_items.load(Ordering::Relaxed), 3);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);
    assert!(spy.all_ranges_sorted.load(Ordering::Relaxed));
}

#[test]
fn hdf4_remote_latency_chunk_read_round_trip_reduction() {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let latency = Duration::from_millis(2);
    let num_chunks = 16usize;

    // 1. Plain chunks: 16 serial read_range calls vs 1 read_ranges_into call.
    let plain_raw = build_synthetic_chunked_i32_hdf4("lat_plain", num_chunks, 8, false);
    let plain_spy = Arc::new(SpyHdf4Storage::with_latency(plain_raw, latency));
    let plain_hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        plain_spy.clone(),
        NcOpenOptions::default(),
    )
    .unwrap();
    let plain_manifest = plain_hdf4.variable_manifest("lat_plain").unwrap();
    plain_spy.reset();

    let t_serial_plain = Instant::now();
    for ch in &plain_manifest.chunks {
        let _ =
            netcdf_reader::Storage::read_range(plain_spy.as_ref(), ch.offset, ch.length as usize)
                .unwrap();
    }
    let serial_plain_elapsed = t_serial_plain.elapsed();
    let serial_plain_rpcs = plain_spy.read_range_calls.load(Ordering::Relaxed);

    plain_spy.reset();
    let t_batched_plain = Instant::now();
    let _ = plain_hdf4.read_variable::<i32>("lat_plain").unwrap();
    let batched_plain_elapsed = t_batched_plain.elapsed();
    let batched_plain_rpcs = plain_spy.read_ranges_into_calls.load(Ordering::Relaxed)
        + plain_spy.read_range_calls.load(Ordering::Relaxed);

    assert_eq!(serial_plain_rpcs, num_chunks);
    assert_eq!(batched_plain_rpcs, 1);
    assert!(
        batched_plain_elapsed * 4 < serial_plain_elapsed,
        "expected >=4x wall-clock speedup on plain chunks: batched={batched_plain_elapsed:?} vs serial={serial_plain_elapsed:?}"
    );

    // 2. SPECIAL_COMP chunks: 32 serial read_range calls vs 2 read_ranges_into calls.
    let comp_raw = build_synthetic_chunked_i32_hdf4("lat_comp", num_chunks, 8, true);
    let comp_spy = Arc::new(SpyHdf4Storage::with_latency(comp_raw, latency));
    let comp_hdf4 = netcdf_reader::hdf4::Hdf4File::from_storage_with_options(
        comp_spy.clone(),
        NcOpenOptions::default(),
    )
    .unwrap();
    let comp_manifest = comp_hdf4.variable_manifest("lat_comp").unwrap();
    comp_spy.reset();

    let t_serial_comp = Instant::now();
    for ch in &comp_manifest.chunks {
        // Simulate legacy 2-RPC per SPECIAL_COMP chunk (header + DFTAG_COMPRESSED payload).
        let _ =
            netcdf_reader::Storage::read_range(comp_spy.as_ref(), ch.offset, ch.length as usize)
                .unwrap();
        let _ = netcdf_reader::Storage::read_range(comp_spy.as_ref(), ch.offset, 1).unwrap();
    }
    let serial_comp_elapsed = t_serial_comp.elapsed();
    let serial_comp_rpcs = comp_spy.read_range_calls.load(Ordering::Relaxed);

    comp_spy.reset();
    let t_batched_comp = Instant::now();
    let _ = comp_hdf4.read_variable::<i32>("lat_comp").unwrap();
    let batched_comp_elapsed = t_batched_comp.elapsed();
    let batched_comp_rpcs = comp_spy.read_ranges_into_calls.load(Ordering::Relaxed)
        + comp_spy.read_range_calls.load(Ordering::Relaxed);

    assert_eq!(serial_comp_rpcs, num_chunks * 2);
    assert_eq!(batched_comp_rpcs, 2);
    assert!(
        batched_comp_elapsed * 4 < serial_comp_elapsed,
        "expected >=4x wall-clock speedup on SPECIAL_COMP chunks: batched={batched_comp_elapsed:?} vs serial={serial_comp_elapsed:?}"
    );
    eprintln!(
        "HDF4 remote-latency benchmark (K={num_chunks}, 2ms/RPC): plain serial={serial_plain_elapsed:?} ({serial_plain_rpcs} RPCs) vs batched={batched_plain_elapsed:?} ({batched_plain_rpcs} RPC); SPECIAL_COMP serial={serial_comp_elapsed:?} ({serial_comp_rpcs} RPCs) vs batched={batched_comp_elapsed:?} ({batched_comp_rpcs} RPCs)"
    );
}

fn build_chunked_hdf4_sds(
    name: &str,
    dfnt_code: u32,
    elem_size: usize,
    shape: &[u32],
    chunk_shape: &[u32],
    fill_bytes: &[u8],
    chunks: &[(Vec<u32>, Option<Vec<u8>>)],
) -> Vec<u8> {
    assert_eq!(shape.len(), chunk_shape.len());
    let ndims = shape.len();
    let mut dds: Vec<(u16, u16, u32, u32, Option<Vec<u8>>)> = Vec::new();
    dds.push((106, 1, 0, 0, Some(nt_be(dfnt_code))));
    dds.push((701, 1, 0, 0, Some(make_sdd(shape, 1))));

    let mut vs = Vec::new();
    for (idx, (origin, payload)) in chunks.iter().enumerate() {
        assert_eq!(origin.len(), ndims);
        let chk_ref = u16::try_from(10 + idx).expect("chunk ref fits u16");
        match payload {
            Some(bytes) => dds.push((61, chk_ref, 0, 0, Some(bytes.clone()))),
            None => dds.push((61, chk_ref, u32::MAX, 0, None)),
        }
        for &coord in origin {
            vs.extend_from_slice(&coord.to_be_bytes());
        }
        vs.extend_from_slice(&61u16.to_be_bytes());
        vs.extend_from_slice(&chk_ref.to_be_bytes());
    }

    let origin_bytes = u16::try_from(ndims * 4).expect("origin bytes");
    let vsize = origin_bytes + 4;
    let mut vh = Vec::new();
    vh.extend_from_slice(&0u16.to_be_bytes()); // FULL_INTERLACE
    vh.extend_from_slice(&(chunks.len() as u32).to_be_bytes());
    vh.extend_from_slice(&vsize.to_be_bytes());
    vh.extend_from_slice(&3u16.to_be_bytes()); // nfields
    for ft in [25u16, 23, 23] {
        vh.extend_from_slice(&ft.to_be_bytes());
    }
    for sz in [origin_bytes, 2, 2] {
        vh.extend_from_slice(&sz.to_be_bytes());
    }
    for off in [0u16, origin_bytes, origin_bytes + 2] {
        vh.extend_from_slice(&off.to_be_bytes());
    }
    for ord in [u16::try_from(ndims).expect("ndims"), 1, 1] {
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
    dds.push((1963, 5, 0, 0, Some(vs)));

    let logical_len: u32 = shape
        .iter()
        .copied()
        .product::<u32>()
        .checked_mul(elem_size as u32)
        .expect("logical_len fits u32");
    let mut sp_chk = Vec::new();
    sp_chk.extend_from_slice(&5u16.to_be_bytes()); // SPECIAL_CHUNKED
    sp_chk.extend_from_slice(&0u8.to_be_bytes()); // version=0
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&0u32.to_be_bytes()); // flag (no comp)
    sp_chk.extend_from_slice(&logical_len.to_be_bytes());
    sp_chk.extend_from_slice(&0u64.to_be_bytes());
    sp_chk.extend_from_slice(&0u16.to_be_bytes());
    sp_chk.extend_from_slice(&5u16.to_be_bytes()); // chunk_table_ref=5
    sp_chk.extend_from_slice(&0u32.to_be_bytes());
    sp_chk.extend_from_slice(&(ndims as u32).to_be_bytes());
    for (&dim_len, &chk_len) in shape.iter().zip(chunk_shape.iter()) {
        sp_chk.extend_from_slice(&0u32.to_be_bytes());
        sp_chk.extend_from_slice(&dim_len.to_be_bytes());
        sp_chk.extend_from_slice(&chk_len.to_be_bytes());
    }
    sp_chk.extend_from_slice(&(fill_bytes.len() as u32).to_be_bytes());
    sp_chk.extend_from_slice(fill_bytes);
    dds.push((0x4000 | 702, 1, 0, 0, Some(sp_chk)));

    let mut sdl = Vec::new();
    sdl.extend_from_slice(name.as_bytes());
    sdl.push(0);
    for d in 0..ndims {
        sdl.extend_from_slice(format!("d{d}").as_bytes());
        sdl.push(0);
    }
    dds.push((704, 1, 0, 0, Some(sdl)));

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
    out
}

fn build_deflate_hdf4_sds(name: &str, dfnt_code: u32, shape: &[u32], raw_bytes: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(raw_bytes).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");

    let mut b = Hdf4SyntheticBuilder::new();
    b.add(106, 1, nt_be(dfnt_code));
    b.add(701, 1, make_sdd(shape, 1));
    b.add(40, 2, compressed); // DFTAG_COMPRESSED ref=2

    let mut sp_comp = Vec::new();
    sp_comp.extend_from_slice(&3u16.to_be_bytes()); // SPECIAL_COMP
    sp_comp.extend_from_slice(&0u16.to_be_bytes()); // version
    sp_comp.extend_from_slice(&(raw_bytes.len() as u32).to_be_bytes()); // uncomp len
    sp_comp.extend_from_slice(&2u16.to_be_bytes()); // data ref
    sp_comp.extend_from_slice(&0u16.to_be_bytes()); // model STDIO
    sp_comp.extend_from_slice(&4u16.to_be_bytes()); // COMP_CODE_DEFLATE
    sp_comp.extend_from_slice(&1u32.to_be_bytes()); // deflate level
    b.add(0x4000 | 702, 1, sp_comp);

    let mut sdl = Vec::new();
    sdl.extend_from_slice(name.as_bytes());
    sdl.push(0);
    for d in 0..shape.len() {
        sdl.extend_from_slice(format!("d{d}").as_bytes());
        sdl.push(0);
    }
    b.add(704, 1, sdl);

    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    b.add(720, 1, ndg);
    b.build()
}

fn pack_chunks_from_flat(
    full_bytes: &[u8],
    shape: &[usize],
    chunk_shape: &[usize],
    elem_size: usize,
    unwritten_origin: Option<&[u32]>,
    missing_origin: Option<&[u32]>,
) -> Vec<(Vec<u32>, Option<Vec<u8>>)> {
    let ndim = shape.len();
    let grid: Vec<usize> = shape
        .iter()
        .zip(chunk_shape.iter())
        .map(|(&s, &c)| s.div_ceil(c))
        .collect();
    let total_chunks: usize = grid.iter().product();
    let mut full_strides = vec![1usize; ndim];
    for d in (0..ndim.saturating_sub(1)).rev() {
        full_strides[d] = full_strides[d + 1] * shape[d + 1];
    }
    let chunk_elems: usize = chunk_shape.iter().product();
    let mut out = Vec::new();

    for flat_c in 0..total_chunks {
        let mut origin = vec![0u32; ndim];
        let mut rem = flat_c;
        for d in (0..ndim).rev() {
            origin[d] = (rem % grid[d]) as u32;
            rem /= grid[d];
        }
        if missing_origin == Some(origin.as_slice()) {
            continue;
        }
        if unwritten_origin == Some(origin.as_slice()) {
            out.push((origin, None));
            continue;
        }
        let mut buf = vec![0u8; chunk_elems * elem_size];
        let mut coords = vec![0usize; ndim];
        for local_idx in 0..chunk_elems {
            let mut in_bounds = true;
            let mut full_elem = 0usize;
            for d in 0..ndim {
                let g = (origin[d] as usize) * chunk_shape[d] + coords[d];
                if g >= shape[d] {
                    in_bounds = false;
                    break;
                }
                full_elem += g * full_strides[d];
            }
            if in_bounds {
                let src_off = full_elem * elem_size;
                let dst_off = local_idx * elem_size;
                buf[dst_off..dst_off + elem_size]
                    .copy_from_slice(&full_bytes[src_off..src_off + elem_size]);
            }
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < chunk_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        out.push((origin, Some(buf)));
    }
    out
}

#[test]
fn hdf4_chunked_and_compressed_scatter_equivalence_1d_to_4d() {
    // 1D u8 (width 1): shape=[15], chunk=[4], partial boundary + unwritten chunk [2]
    {
        let shape = [15usize];
        let chunk_shape = [4usize];
        let fill: u8 = 0xAB;
        let full_src: Vec<u8> = (0..15u8)
            .map(|i| i.wrapping_mul(7).wrapping_add(3))
            .collect();
        let mut expected = full_src.clone();
        for v in &mut expected[8..12] {
            *v = fill;
        }
        let chunks = pack_chunks_from_flat(&full_src, &shape, &chunk_shape, 1, Some(&[2]), None);
        let raw_chunked = build_chunked_hdf4_sds(
            "arr1d",
            21, // DFNT_UINT8
            1,
            &[15],
            &[4],
            &[fill],
            &chunks,
        );
        let nc_chk = NcFile::from_bytes(&raw_chunked).unwrap();
        assert_eq!(
            nc_chk
                .read_variable::<u8>("arr1d")
                .unwrap()
                .as_slice()
                .unwrap(),
            expected.as_slice()
        );
        let raw_comp = build_deflate_hdf4_sds("arr1d", 21, &[15], &expected);
        let nc_cmp = NcFile::from_bytes(&raw_comp).unwrap();

        let slices = vec![
            NcSliceInfo {
                selections: vec![NcSliceInfoElem::Slice {
                    start: 2,
                    end: 14,
                    step: 1,
                }],
            },
            NcSliceInfo {
                selections: vec![NcSliceInfoElem::Slice {
                    start: 1,
                    end: 15,
                    step: 3,
                }],
            },
            NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(9)],
            },
            NcSliceInfo {
                selections: vec![NcSliceInfoElem::Index(14)],
            },
        ];
        for sel in &slices {
            let a = nc_chk.read_variable_slice::<u8>("arr1d", sel).unwrap();
            let b = nc_cmp.read_variable_slice::<u8>("arr1d", sel).unwrap();
            assert_eq!(a.shape(), b.shape());
            assert_eq!(a.as_slice().unwrap(), b.as_slice().unwrap());
        }
    }

    // 2D i16 (width 2): shape=[7, 11], chunk=[3, 4], partial boundary + unwritten chunk [1, 1]
    {
        let shape = [7usize, 11];
        let chunk_shape = [3usize, 4];
        let fill: i16 = -12345;
        let mut full_vals = vec![0i16; 7 * 11];
        let mut full_bytes = Vec::with_capacity(7 * 11 * 2);
        for (i, v) in full_vals.iter_mut().enumerate() {
            *v = (i as i16) * 17 - 500;
            full_bytes.extend_from_slice(&v.to_be_bytes());
        }
        let mut expected_bytes = full_bytes.clone();
        for r in 3..6 {
            for c in 4..8 {
                let off = (r * 11 + c) * 2;
                expected_bytes[off..off + 2].copy_from_slice(&fill.to_be_bytes());
            }
        }
        let chunks =
            pack_chunks_from_flat(&full_bytes, &shape, &chunk_shape, 2, Some(&[1, 1]), None);
        let raw_chunked = build_chunked_hdf4_sds(
            "arr2d",
            22, // DFNT_INT16
            2,
            &[7, 11],
            &[3, 4],
            &fill.to_be_bytes(),
            &chunks,
        );
        let nc_chk = NcFile::from_bytes(&raw_chunked).unwrap();
        let raw_comp = build_deflate_hdf4_sds("arr2d", 22, &[7, 11], &expected_bytes);
        let nc_cmp = NcFile::from_bytes(&raw_comp).unwrap();

        assert_eq!(
            nc_chk.read_variable::<i16>("arr2d").unwrap(),
            nc_cmp.read_variable::<i16>("arr2d").unwrap()
        );
        let slices = vec![
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 6,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 2,
                        end: 10,
                        step: 1,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 7,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 11,
                        step: 3,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(4),
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 10,
                        step: 2,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 7,
                        step: 2,
                    },
                    NcSliceInfoElem::Index(5),
                ],
            },
        ];
        for sel in &slices {
            assert_eq!(
                nc_chk.read_variable_slice::<i16>("arr2d", sel).unwrap(),
                nc_cmp.read_variable_slice::<i16>("arr2d", sel).unwrap()
            );
        }
    }

    // 3D f32 (width 4): shape=[5, 6, 7], chunk=[2, 3, 4], partial boundary + unwritten chunk [1, 0, 1]
    {
        let shape = [5usize, 6, 7];
        let chunk_shape = [2usize, 3, 4];
        let fill: f32 = -999.25;
        let mut full_bytes = Vec::with_capacity(5 * 6 * 7 * 4);
        for i in 0..(5 * 6 * 7) {
            let v = (i as f32) * 0.5 - 30.0;
            full_bytes.extend_from_slice(&v.to_be_bytes());
        }
        let mut expected_bytes = full_bytes.clone();
        for z in 2..4 {
            for y in 0..3 {
                for x in 4..7 {
                    let off = ((z * 6 + y) * 7 + x) * 4;
                    expected_bytes[off..off + 4].copy_from_slice(&fill.to_be_bytes());
                }
            }
        }
        let chunks =
            pack_chunks_from_flat(&full_bytes, &shape, &chunk_shape, 4, Some(&[1, 0, 1]), None);
        let raw_chunked = build_chunked_hdf4_sds(
            "arr3d",
            5, // DFNT_FLOAT32
            4,
            &[5, 6, 7],
            &[2, 3, 4],
            &fill.to_be_bytes(),
            &chunks,
        );
        let nc_chk = NcFile::from_bytes(&raw_chunked).unwrap();
        let raw_comp = build_deflate_hdf4_sds("arr3d", 5, &[5, 6, 7], &expected_bytes);
        let nc_cmp = NcFile::from_bytes(&raw_comp).unwrap();

        assert_eq!(
            nc_chk.read_variable::<f32>("arr3d").unwrap(),
            nc_cmp.read_variable::<f32>("arr3d").unwrap()
        );
        let slices = vec![
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 5,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 6,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 2,
                        end: 7,
                        step: 1,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 5,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 6,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 7,
                        step: 3,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 5,
                        step: 1,
                    },
                    NcSliceInfoElem::Index(2),
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 7,
                        step: 2,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(3),
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 6,
                        step: 2,
                    },
                    NcSliceInfoElem::Index(5),
                ],
            },
        ];
        for sel in &slices {
            assert_eq!(
                nc_chk.read_variable_slice::<f32>("arr3d", sel).unwrap(),
                nc_cmp.read_variable_slice::<f32>("arr3d", sel).unwrap()
            );
        }
    }

    // 4D f64 (width 8): shape=[3, 4, 5, 6], chunk=[2, 2, 3, 4], partial boundary + missing sparse chunk [0, 1, 1, 0]
    {
        let shape = [3usize, 4, 5, 6];
        let chunk_shape = [2usize, 2, 3, 4];
        let fill: f64 = -7777.125;
        let mut full_bytes = Vec::with_capacity(3 * 4 * 5 * 6 * 8);
        for i in 0..(3 * 4 * 5 * 6) {
            let v = (i as f64) * 0.25 - 100.0;
            full_bytes.extend_from_slice(&v.to_be_bytes());
        }
        let mut expected_bytes = full_bytes.clone();
        for t in 0..2 {
            for z in 2..4 {
                for y in 3..5 {
                    for x in 0..4 {
                        let off = (((t * 4 + z) * 5 + y) * 6 + x) * 8;
                        expected_bytes[off..off + 8].copy_from_slice(&fill.to_be_bytes());
                    }
                }
            }
        }
        let chunks = pack_chunks_from_flat(
            &full_bytes,
            &shape,
            &chunk_shape,
            8,
            None,
            Some(&[0, 1, 1, 0]),
        );
        let raw_chunked = build_chunked_hdf4_sds(
            "arr4d",
            6, // DFNT_FLOAT64
            8,
            &[3, 4, 5, 6],
            &[2, 2, 3, 4],
            &fill.to_be_bytes(),
            &chunks,
        );
        let nc_chk = NcFile::from_bytes(&raw_chunked).unwrap();
        let raw_comp = build_deflate_hdf4_sds("arr4d", 6, &[3, 4, 5, 6], &expected_bytes);
        let nc_cmp = NcFile::from_bytes(&raw_comp).unwrap();

        assert_eq!(
            nc_chk.read_variable::<f64>("arr4d").unwrap(),
            nc_cmp.read_variable::<f64>("arr4d").unwrap()
        );
        let slices = vec![
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 3,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 4,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 5,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 2,
                        end: 6,
                        step: 1,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 3,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 4,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 5,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 6,
                        step: 3,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(1),
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 4,
                        step: 2,
                    },
                    NcSliceInfoElem::Index(3),
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 6,
                        step: 2,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 3,
                        step: 1,
                    },
                    NcSliceInfoElem::Index(2),
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 5,
                        step: 1,
                    },
                    NcSliceInfoElem::Index(4),
                ],
            },
        ];
        for sel in &slices {
            assert_eq!(
                nc_chk.read_variable_slice::<f64>("arr4d", sel).unwrap(),
                nc_cmp.read_variable_slice::<f64>("arr4d", sel).unwrap()
            );
        }
    }
}

#[test]
fn hdf4_strided_block_scatter_timing() {
    use std::time::Instant;

    // 4 MiB 3D f32 array: [32, 64, 512] = 1,048,576 elements, chunks [8, 16, 128] (64 chunks)
    let shape = [32usize, 64, 512];
    let chunk_shape = [8usize, 16, 128];
    let total_elems: usize = shape.iter().product();
    let mut full_bytes = Vec::with_capacity(total_elems * 4);
    for i in 0..total_elems {
        let v = (i as u32).wrapping_mul(2654435761) as f32;
        full_bytes.extend_from_slice(&v.to_be_bytes());
    }
    let chunks = pack_chunks_from_flat(&full_bytes, &shape, &chunk_shape, 4, None, None);
    let raw_chunked = build_chunked_hdf4_sds(
        "big_chunked",
        5,
        4,
        &[32, 64, 512],
        &[8, 16, 128],
        &0.0f32.to_be_bytes(),
        &chunks,
    );
    let raw_comp = build_deflate_hdf4_sds("big_comp", 5, &[32, 64, 512], &full_bytes);

    let nc_chk = NcFile::from_bytes(&raw_chunked).unwrap();
    let nc_cmp = NcFile::from_bytes(&raw_comp).unwrap();

    let sel_strided = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 32,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 64,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 1,
                end: 512,
                step: 2,
            },
        ],
    };

    let iters: usize = std::env::var("HDF4_BENCH_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    // Warmup
    let full_arr = nc_chk.read_variable::<f32>("big_chunked").unwrap();
    let chk_sub = nc_chk
        .read_variable_slice::<f32>("big_chunked", &sel_strided)
        .unwrap();
    let cmp_sub = nc_cmp
        .read_variable_slice::<f32>("big_comp", &sel_strided)
        .unwrap();
    assert_eq!(full_arr.len(), total_elems);
    assert_eq!(chk_sub, cmp_sub);

    let t0 = Instant::now();
    for _ in 0..iters {
        let a = nc_chk.read_variable::<f32>("big_chunked").unwrap();
        std::hint::black_box(a);
    }
    let chunked_full_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        let a = nc_chk
            .read_variable_slice::<f32>("big_chunked", &sel_strided)
            .unwrap();
        std::hint::black_box(a);
    }
    let chunked_strided_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    let t2 = Instant::now();
    for _ in 0..iters {
        let a = nc_cmp
            .read_variable_slice::<f32>("big_comp", &sel_strided)
            .unwrap();
        std::hint::black_box(a);
    }
    let comp_strided_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    eprintln!(
        "HDF4_TIMING (iters={iters}): chunked_full={chunked_full_ms:.3}ms chunked_strided={chunked_strided_ms:.3}ms comp_strided={comp_strided_ms:.3}ms"
    );
}
