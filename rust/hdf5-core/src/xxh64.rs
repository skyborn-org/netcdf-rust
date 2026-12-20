//! Pure-Rust XXH64 checksum used by RFC 8878 Zstandard content checksums.

const XXH_P1: u64 = 0x9e37_79b1_85eb_ca87;
const XXH_P2: u64 = 0xc2b2_ae3d_27d4_eb4f;
const XXH_P3: u64 = 0x1656_67b1_9e37_79f9;
const XXH_P4: u64 = 0x85eb_ca77_c2b2_ae63;
const XXH_P5: u64 = 0x27d4_eb2f_1656_67c5;

#[inline]
fn xxh_round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(XXH_P2))
        .rotate_left(31)
        .wrapping_mul(XXH_P1)
}

#[inline]
fn xxh_merge_round(acc: u64, val: u64) -> u64 {
    let mixed = xxh_round(0, val);
    (acc ^ mixed).wrapping_mul(XXH_P1).wrapping_add(XXH_P4)
}

#[inline]
fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

#[inline]
fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Compute XXH64 hash with the given seed (used with seed 0 for RFC 8878 Zstd checksums).
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    let len = data.len();
    let mut h: u64;
    let mut offset = 0usize;

    if len >= 32 {
        let mut v1 = seed.wrapping_add(XXH_P1).wrapping_add(XXH_P2);
        let mut v2 = seed.wrapping_add(XXH_P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(XXH_P1);
        while offset + 32 <= len {
            v1 = xxh_round(v1, read_u64_le(&data[offset..]));
            v2 = xxh_round(v2, read_u64_le(&data[offset + 8..]));
            v3 = xxh_round(v3, read_u64_le(&data[offset + 16..]));
            v4 = xxh_round(v4, read_u64_le(&data[offset + 24..]));
            offset += 32;
        }
        h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = xxh_merge_round(h, v1);
        h = xxh_merge_round(h, v2);
        h = xxh_merge_round(h, v3);
        h = xxh_merge_round(h, v4);
    } else {
        h = seed.wrapping_add(XXH_P5);
    }

    h = h.wrapping_add(len as u64);

    while offset + 8 <= len {
        let k1 = xxh_round(0, read_u64_le(&data[offset..]));
        h ^= k1;
        h = h.rotate_left(27).wrapping_mul(XXH_P1).wrapping_add(XXH_P4);
        offset += 8;
    }

    while offset + 4 <= len {
        h ^= u64::from(read_u32_le(&data[offset..])).wrapping_mul(XXH_P1);
        h = h.rotate_left(23).wrapping_mul(XXH_P2).wrapping_add(XXH_P3);
        offset += 4;
    }

    while offset < len {
        h ^= u64::from(data[offset]).wrapping_mul(XXH_P5);
        h = h.rotate_left(11).wrapping_mul(XXH_P1);
        offset += 1;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(XXH_P2);
    h ^= h >> 29;
    h = h.wrapping_mul(XXH_P3);
    h ^= h >> 32;
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh64_matches_reference_vectors() {
        assert_eq!(xxh64(b"", 0), 0xef46_db37_51d8_e999);
        assert_eq!(xxh64(b"hello", 0), 0x26c7_827d_889f_6da3);
    }
}
