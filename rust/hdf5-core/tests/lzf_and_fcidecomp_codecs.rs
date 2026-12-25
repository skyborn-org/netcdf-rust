use hdf5_core::jpegls::{decode_jpegls, decompress_fcidecomp, InterleaveMode};
use hdf5_core::lzf::{
    compress as lzf_compress, decompress as lzf_decompress,
    decompress_filter as lzf_decompress_filter, normalize_cd_values, H5PY_FILTER_LZF_VERSION,
    LZF_VERSION,
};

#[test]
fn lzf_roundtrip_edge_lengths_and_overlapping_matches() {
    for len in [1usize, 2, 3, 4, 5, 31, 32, 33, 264, 265, 8192, 16384] {
        let constant = vec![0xA5u8; len];
        let enc = lzf_compress(&constant);
        assert_eq!(lzf_decompress(&enc, len).unwrap(), constant);

        let periodic: Vec<u8> = (0..len).map(|i| ((i % 7) * 29) as u8).collect();
        let enc_p = lzf_compress(&periodic);
        assert_eq!(lzf_decompress(&enc_p, len).unwrap(), periodic);

        // High-entropy incompressible pattern exercises literal-run chunking.
        let mut state: u32 = 0x1234_5678 ^ (len as u32);
        let pseudo_random: Vec<u8> = (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        let enc_r = lzf_compress(&pseudo_random);
        assert_eq!(lzf_decompress(&enc_r, len).unwrap(), pseudo_random);
    }
}

#[test]
fn lzf_decompresses_golden_liblzf_stream_and_respects_cd_values() {
    // Golden liblzf stream for b"AAAABBBBAAAABBBB":
    // 0x07 (8 literals): b"AAAABBBB", then backref len=8 (len_code=6 => 0xC0) at dist=8 (off=7 => 0x07).
    let golden = [
        0x07u8, b'A', b'A', b'A', b'A', b'B', b'B', b'B', b'B', 0xC0, 0x07,
    ];
    let cd = normalize_cd_values(&[], 16).unwrap();
    assert_eq!(cd, vec![H5PY_FILTER_LZF_VERSION, LZF_VERSION, 16]);
    assert_eq!(
        lzf_decompress_filter(&golden, &cd, 16).unwrap(),
        b"AAAABBBBAAAABBBB"
    );
    assert!(lzf_decompress_filter(&golden, &cd, 15).is_err());

    // Overlapping RLE backref: literal b'X' (0x00, b'X') + backref len=5 (len_code=3 => 0x60) at dist=1 (off=0 => 0x00)
    let rle_golden = [0x00u8, b'X', 0x60, 0x00];
    assert_eq!(lzf_decompress(&rle_golden, 6).unwrap(), b"XXXXXX");
}

#[test]
fn jpegls_decodes_golden_bitstream_and_validates_fcidecomp_params() {
    // Minimal 4x4 8-bit constant-zero JPEG-LS stream (SOI + SOF55 + SOS + 2-byte scan + EOI).
    // Row 0 (J=0..3): '1111'; Row 1 (J=4..5): '11'; Row 2 (J=6..7): '11'; Row 3 (J=8): '1'.
    // 9 '1'-bits with JPEG-LS 0xFF bit-stuffing => [0xFF, 0x40].
    let golden_zero_4x4 = [
        0xFF, 0xD8, // SOI
        0xFF, 0xF7, 0x00, 0x0B, 8, 0x00, 0x04, 0x00, 0x04, 1, 1, 0x11,
        0, // SOF55: 8-bit 4x4x1
        0xFF, 0xDA, 0x00, 0x08, 1, 1, 0, 0, 0, 0, // SOS: comp 1, NEAR=0, ILV=0
        0xFF, 0x40, // 9 EOL run bits '11111111' + stuffed 0 + '1' + zero padding
        0xFF, 0xD9, // EOI
    ];

    let (info, decoded) = decode_jpegls(&golden_zero_4x4, 16).unwrap();
    assert_eq!(info.width, 4);
    assert_eq!(info.height, 4);
    assert_eq!(info.bits_per_sample, 8);
    assert_eq!(info.components, 1);
    assert_eq!(info.interleave, InterleaveMode::None);
    assert_eq!(decoded, vec![0u8; 16]);

    let cd_valid = [1u32, 1, 4, 4, 8, 1, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(
        decompress_fcidecomp(&golden_zero_4x4, &cd_valid, 1, 16).unwrap(),
        vec![0u8; 16]
    );

    // Mismatched dimensions in cd_values must fail cleanly.
    let cd_mismatch = [1u32, 1, 8, 4, 8, 1, 0, 0, 0, 0, 0, 0, 0];
    assert!(decompress_fcidecomp(&golden_zero_4x4, &cd_mismatch, 1, 32).is_err());

    // Output limit smaller than frame size must fail cleanly.
    assert!(decompress_fcidecomp(&golden_zero_4x4, &cd_valid, 1, 15).is_err());
}
