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
    let mut limits = SecurityLimits::default();
    limits.max_visited_objects = 16;
    let opts = NcOpenOptions::default().with_security_limits(limits);
    let cyc_err = NcFile::from_bytes_with_options(&cyclic, opts)
        .err()
        .expect("cyclic DDH must fail");
    assert!(matches!(cyc_err, Error::InvalidData(_)), "{cyc_err:?}");
}
