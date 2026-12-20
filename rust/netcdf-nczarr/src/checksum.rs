//! Pure-Rust checksum primitives: CRC32C (Castagnoli), CRC32 (IEEE), Fletcher-32, and XXH64.

const CRC32C_POLY: u32 = 0x82f6_3b78;
const CRC32_IEEE_POLY: u32 = 0xedb8_8320;

const fn build_crc_table(poly: u32) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ poly;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC32C_TABLE: [u32; 256] = build_crc_table(CRC32C_POLY);
static CRC32_IEEE_TABLE: [u32; 256] = build_crc_table(CRC32_IEEE_POLY);

fn compute_crc32(table: &[u32; 256], init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xff) as usize;
        crc = (crc >> 8) ^ table[idx];
    }
    !crc
}

/// Compute CRC32C (Castagnoli) checksum as used by the Zarr v3 `crc32c` codec.
pub fn crc32c(data: &[u8]) -> u32 {
    compute_crc32(&CRC32C_TABLE, 0, data)
}

/// Compute CRC32 (IEEE 802.3) checksum as used by ZIP archive entries.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    compute_crc32(&CRC32_IEEE_TABLE, 0, data)
}

/// Incrementally update a CRC32 (IEEE 802.3) checksum.
pub fn crc32_ieee_update(crc: u32, data: &[u8]) -> u32 {
    compute_crc32(&CRC32_IEEE_TABLE, crc, data)
}

/// Compute Fletcher-32 checksum matching HDF5 / numcodecs byte layout.
pub fn fletcher32(data: &[u8]) -> u32 {
    let mut sum1: u32 = 0;
    let mut sum2: u32 = 0;
    let mut chunks = data.chunks_exact(2);
    for pair in &mut chunks {
        let word = u32::from(u16::from_be_bytes([pair[0], pair[1]]));
        sum1 = (sum1 + word) % 65_535;
        sum2 = (sum2 + sum1) % 65_535;
    }
    if let Some(&last) = chunks.remainder().first() {
        let word = u32::from(u16::from_be_bytes([last, 0]));
        sum1 = (sum1 + word) % 65_535;
        sum2 = (sum2 + sum1) % 65_535;
    }
    (sum2 << 16) | sum1
}

const XXH_P1: u64 = 0x9e37_79b1_85eb_ca87;
const XXH_P2: u64 = 0xc2b2_ae3d_27d4_eb4f;
const XXH_P3: u64 = 0x1656_67b1_9e37_79f9;
const XXH_P4: u64 = 0x85eb_ca77_c2b2_ae63;
const XXH_P5: u64 = 0x27d4_eb2f_1656_67c5;

fn xxh_round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(XXH_P2))
        .rotate_left(31)
        .wrapping_mul(XXH_P1)
}

fn xxh_merge_round(acc: u64, val: u64) -> u64 {
    let mixed = xxh_round(0, val);
    (acc ^ mixed).wrapping_mul(XXH_P1).wrapping_add(XXH_P4)
}

fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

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
