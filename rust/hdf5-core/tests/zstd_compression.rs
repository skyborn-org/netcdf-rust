use hdf5_core::bitshuffle::{
    compress_filter as bitshuffle_compress, decompress_filter as bitshuffle_decompress,
};
use hdf5_core::blosc::{
    compress as blosc_compress, decompress as blosc_decompress, BloscCname, BloscCodecs,
    BloscShuffle,
};
use hdf5_core::codec::FloatElemKind;
use hdf5_core::shuffle::shuffle_into;
use hdf5_core::sz3::{compress as sz3_compress, decompress as sz3_decompress, Sz3Config};
use hdf5_core::zstd::{compress_with_level, decompress};

fn smooth_f32_grid_64x64() -> Vec<u8> {
    let mut raw = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64 {
        for x in 0..64 {
            let v = ((x * 4 + y) % 256) as f32 * 0.25 + 273.15;
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    raw
}

#[test]
fn sz3_bitshuffle_blosc_and_shuffle_zstd_achieve_real_compression() {
    let f32_bytes = smooth_f32_grid_64x64();

    // 1. Byte-shuffled smooth 64x64 f32 with Zstd
    let mut shuffled = vec![0u8; f32_bytes.len()];
    shuffle_into(&f32_bytes, 4, &mut shuffled);
    let comp_shuffled = compress_with_level(&shuffled, 3, true).unwrap();
    assert!(
        comp_shuffled.len() * 2 < shuffled.len(),
        "shuffled f32 Zstd ratio too high: {} / {}",
        comp_shuffled.len(),
        shuffled.len()
    );
    assert_eq!(
        decompress(&comp_shuffled, shuffled.len()).unwrap(),
        shuffled
    );

    // 2. Bitshuffle + Zstd
    let bshuf_cd = [0u32, 0, 4, 0, 3];
    let comp_bshuf = bitshuffle_compress(&f32_bytes, &bshuf_cd, 4, None).unwrap();
    assert!(
        comp_bshuf.len() * 2 < f32_bytes.len(),
        "bitshuffle+zstd ratio too high: {} / {}",
        comp_bshuf.len(),
        f32_bytes.len()
    );
    assert_eq!(
        bitshuffle_decompress(&comp_bshuf, &bshuf_cd, 4, f32_bytes.len(), None).unwrap(),
        f32_bytes
    );

    // 3. Blosc + Zstd
    let codecs = BloscCodecs::default();
    let comp_blosc = blosc_compress(
        &f32_bytes,
        BloscCname::Zstd,
        5,
        BloscShuffle::Shuffle,
        4,
        0,
        &codecs,
    )
    .unwrap();
    assert!(
        comp_blosc.len() * 2 < f32_bytes.len(),
        "blosc+zstd ratio too high: {} / {}",
        comp_blosc.len(),
        f32_bytes.len()
    );
    assert_eq!(
        blosc_decompress(&comp_blosc, f32_bytes.len(), &codecs).unwrap(),
        f32_bytes
    );

    // 4. SZ3 (quantized bins_zstd) + lossless fallback
    let sz3_cfg = Sz3Config {
        abs_bound: 1e-2,
        ..Sz3Config::default()
    };
    let comp_sz3 = sz3_compress(&f32_bytes, &sz3_cfg, FloatElemKind::F32, &[64, 64]).unwrap();
    assert!(
        comp_sz3.len() * 2 < f32_bytes.len(),
        "sz3 bins_zstd ratio too high: {} / {}",
        comp_sz3.len(),
        f32_bytes.len()
    );
    let dec_sz3 = sz3_decompress(&comp_sz3, f32_bytes.len()).unwrap();
    assert_eq!(dec_sz3.len(), f32_bytes.len());
}
