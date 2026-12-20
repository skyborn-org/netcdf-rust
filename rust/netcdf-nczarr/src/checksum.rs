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

pub use hdf5_core::xxh64;
