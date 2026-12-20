//! Pure-Rust SZIP / CCSDS 121.0-B (HDF5 filter ID 4) chunk encoder.
//!
//! Matches the framing expected by `libaec` and `hdf5-reader::filters::szip`:
//! - `orig_size: u32 LE`
//! - MSB-first CCSDS extended-Rice bit stream (byte-plane interleaved for 32/64-bit pixels).

use hdf5_core::codec::MsbBitWriter;

use crate::{Error, Result};

const OPTION_MSB: u32 = 16;
const OPTION_NEAREST_NEIGHBOR: u32 = 32;
const MAX_PIXELS_PER_BLOCK: usize = 32;
const MAX_BLOCKS_PER_SCANLINE: usize = 4096;

#[derive(Clone, Copy)]
struct SzipParams {
    msb: bool,
    preprocessed: bool,
    pixels_per_block: usize,
    bits_per_pixel: u32,
    pixels_per_scanline: usize,
}

impl SzipParams {
    fn parse(client_data: &[u32]) -> Result<Self> {
        let &[options, pixels_per_block, bits_per_pixel, pixels_per_scanline] = client_data else {
            return Err(Error::InvalidDefinition(format!(
                "SZIP filter requires 4 client data values, got {}",
                client_data.len()
            )));
        };
        let ppb = pixels_per_block as usize;
        let pps = pixels_per_scanline as usize;
        if !(1..=MAX_PIXELS_PER_BLOCK).contains(&ppb)
            || pps == 0
            || pps.div_ceil(ppb) > MAX_BLOCKS_PER_SCANLINE
        {
            return Err(Error::InvalidDefinition(format!(
                "invalid SZIP sizes: {ppb} pixels per block, {pps} per scanline"
            )));
        }
        if !matches!(bits_per_pixel, 1..=32 | 64) {
            return Err(Error::InvalidDefinition(format!(
                "unsupported SZIP bits_per_pixel {bits_per_pixel}"
            )));
        }
        Ok(Self {
            msb: (options & OPTION_MSB) != 0,
            preprocessed: (options & OPTION_NEAREST_NEIGHBOR) != 0,
            pixels_per_block: ppb,
            bits_per_pixel,
            pixels_per_scanline: pps,
        })
    }

    fn is_interleaved(&self) -> bool {
        matches!(self.bits_per_pixel, 32 | 64)
    }

    fn sample_bits(&self) -> u32 {
        if self.is_interleaved() {
            8
        } else {
            self.bits_per_pixel
        }
    }

    fn sample_bytes(&self) -> usize {
        match self.sample_bits() {
            1..=8 => 1,
            9..=16 => 2,
            _ => 4,
        }
    }

    fn pixel_bytes(&self) -> usize {
        if self.is_interleaved() {
            (self.bits_per_pixel / 8) as usize
        } else {
            self.sample_bytes()
        }
    }

    fn blocks_per_rsi(&self) -> usize {
        self.pixels_per_scanline.div_ceil(self.pixels_per_block)
    }
}

/// Validate SZIP filter `client_data`.
pub(crate) fn validate_params(client_data: &[u32]) -> Result<()> {
    let _ = SzipParams::parse(client_data)?;
    Ok(())
}

/// Encode raw chunk bytes with CCSDS 121.0-B SZIP coding.
pub(crate) fn compress(input: &[u8], client_data: &[u32]) -> Result<Vec<u8>> {
    let params = SzipParams::parse(client_data)?;
    let orig_len = u32::try_from(input.len())
        .map_err(|_| Error::InvalidDefinition("SZIP chunk exceeds u32 length".into()))?;
    let pixel_bytes = params.pixel_bytes();
    if input.len() % pixel_bytes != 0 {
        return Err(Error::InvalidDefinition(format!(
            "SZIP chunk length {} is not divisible by {pixel_bytes}-byte pixels",
            input.len()
        )));
    }

    let planes = if params.is_interleaved() {
        interleave_planes(input, pixel_bytes)
    } else {
        input.to_vec()
    };

    let sample_bits = params.sample_bits();
    let sample_bytes = params.sample_bytes();
    let sample_max = u32::MAX >> 32u32.saturating_sub(sample_bits);
    let id_bits: u32 = match sample_bits {
        1..=8 => 3,
        9..=16 => 4,
        _ => 5,
    };
    let uncompressed_id = (1u32 << id_bits) - 1;
    let rsi_samples = params.blocks_per_rsi() * params.pixels_per_block;
    let line_bytes = (params.pixels_per_scanline * sample_bytes).max(1);

    let mut writer = MsbBitWriter::new();
    let mut segment = vec![0u32; rsi_samples];
    for line in planes.chunks(line_bytes) {
        segment.fill(0);
        for (slot, chunk) in segment.iter_mut().zip(line.chunks(sample_bytes)) {
            let mut buf = [0u8; 4];
            if params.msb {
                let start = 4 - chunk.len();
                buf[start..].copy_from_slice(chunk);
                *slot = u32::from_be_bytes(buf) & sample_max;
            } else {
                buf[..chunk.len()].copy_from_slice(chunk);
                *slot = u32::from_le_bytes(buf) & sample_max;
            }
        }
        let encoded = if params.preprocessed {
            map_prediction(&segment[..rsi_samples], sample_max)
        } else {
            segment[..rsi_samples].to_vec()
        };

        let mut first_block = true;
        for block in encoded.chunks(params.pixels_per_block) {
            let ref_sample = if first_block && params.preprocessed {
                Some(block[0])
            } else {
                None
            };
            let coded_samples = if ref_sample.is_some() {
                &block[1..]
            } else {
                block
            };

            // Select the lowest-cost coding mode: split-sample (k = 0..sample_bits) or raw.
            let raw_cost = (block.len() as u64) * u64::from(sample_bits);
            let mut best_k: Option<u32> = None;
            let mut best_cost = raw_cost;
            let max_k = (uncompressed_id.saturating_sub(1)).min(sample_bits);
            for k in 0..max_k {
                let mut cost = u64::from(if ref_sample.is_some() { sample_bits } else { 0 });
                for &s in coded_samples {
                    let q = s >> k;
                    cost = cost.saturating_add(u64::from(q) + 1 + u64::from(k));
                    if cost >= best_cost {
                        break;
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_k = Some(k);
                }
            }

            match best_k {
                Some(k) => {
                    writer.write_bits_u32(k + 1, id_bits);
                    if let Some(r) = ref_sample {
                        writer.write_bits_u32(r, sample_bits);
                    }
                    for &s in coded_samples {
                        let q = s >> k;
                        for _ in 0..q {
                            writer.write_bit(false);
                        }
                        writer.write_bit(true);
                    }
                    if k > 0 {
                        let mask = (1u32 << k) - 1;
                        for &s in coded_samples {
                            writer.write_bits_u32(s & mask, k);
                        }
                    }
                }
                None => {
                    writer.write_bits_u32(uncompressed_id, id_bits);
                    for &s in block {
                        writer.write_bits_u32(s, sample_bits);
                    }
                }
            }
            first_block = false;
        }
    }

    let body = writer.finish();
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&orig_len.to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Forward nearest-neighbour prediction mapping (exact inverse of `szip::undo_prediction`).
fn map_prediction(samples: &[u32], sample_max: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(samples.len());
    let Some(&first) = samples.first() else {
        return out;
    };
    let midpoint = (sample_max / 2).saturating_add(1);
    out.push(first);
    let mut prev = first;
    for &sample in &samples[1..] {
        let mapped = if prev < midpoint {
            if sample >= prev {
                let d = sample - prev;
                if d <= prev {
                    d * 2
                } else {
                    sample
                }
            } else {
                (prev - sample) * 2 - 1
            }
        } else {
            let room = sample_max - prev;
            if sample <= prev {
                let d = prev - sample;
                if d == 0 {
                    0
                } else if d <= room {
                    d * 2 - 1
                } else {
                    sample_max - sample
                }
            } else {
                (sample - prev) * 2
            }
        };
        out.push(mapped);
        prev = sample;
    }
    out
}

fn interleave_planes(input: &[u8], pixel_bytes: usize) -> Vec<u8> {
    let pixels = input.len() / pixel_bytes;
    let mut planes = vec![0u8; input.len()];
    for (p, chunk) in input.chunks_exact(pixel_bytes).enumerate() {
        for (b, &val) in chunk.iter().enumerate() {
            planes[b * pixels + p] = val;
        }
    }
    planes
}
