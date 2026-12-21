//! Pure-Rust RFC 8878 Zstandard frame decoder and spec-compliant frame encoder.
//!
//! Decoder supports raw, RLE, and compressed blocks (predefined, RLE, FSE-compressed,
//! and repeat sequence tables; raw, RLE, 1-stream/4-stream Huffman, and treeless
//! literals; repeat offsets; skippable frames; and optional XXH64 checksum validation).
//! Dictionaries are rejected with a typed error.

use crate::codec::{
    read_u16_le, read_u32_le, read_u64_le, slice_checked as slice_range, CodecError,
    CodecResult as Result,
};
use crate::xxh64::xxh64;
use std::sync::OnceLock;

const ZSTD_MAGIC: u32 = 0xfd2f_b528;
const SKIPPABLE_MAGIC_BASE: u32 = 0x184d_2a50;
const SKIPPABLE_MAGIC_MASK: u32 = 0xffff_fff0;
const MAX_BLOCK_SIZE: usize = 128 * 1024;
const MAX_WINDOW_LOG: u32 = 27; // 128 MiB cap against decompression bombs
const MAX_FSE_ACCURACY_LOG: u32 = 9;
const MAX_HUF_MAX_BITS: u32 = 11;

const LL_DEFAULT_LOG: u32 = 6;
const LL_DEFAULT_NORM: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];

const ML_DEFAULT_LOG: u32 = 6;
const ML_DEFAULT_NORM: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

const OF_DEFAULT_LOG: u32 = 5;
const OF_DEFAULT_NORM: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

const LL_BASE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];
const LL_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];

const ML_BASE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];
const ML_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

/// Forward LSB-first bitstream reader for FSE table headers.
struct ForwardBits<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> ForwardBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, count: u32) -> Result<u32> {
        if count == 0 {
            return Ok(0);
        }
        let mut out = 0u32;
        for i in 0..count {
            let byte_idx = self.bit_pos / 8;
            let bit_idx = self.bit_pos % 8;
            let byte = *self.data.get(byte_idx).ok_or_else(|| {
                CodecError::Invalid("truncated Zstd FSE header bitstream".to_string())
            })?;
            if (byte >> bit_idx) & 1 != 0 {
                out |= 1u32 << i;
            }
            self.bit_pos += 1;
        }
        Ok(out)
    }

    fn peek_bits_padded(&self, count: u32) -> u32 {
        let mut out = 0u32;
        for i in 0..count {
            let pos = self.bit_pos + i as usize;
            if let Some(&byte) = self.data.get(pos / 8) {
                if (byte >> (pos % 8)) & 1 != 0 {
                    out |= 1u32 << i;
                }
            }
        }
        out
    }

    fn bytes_consumed(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }
}

/// Backward bitstream reader (RFC 8878 §4.1.1 / §4.2.1).
struct BackwardBits<'a> {
    data: &'a [u8],
    bits_remaining: usize,
}

impl<'a> BackwardBits<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        let last = *data
            .last()
            .ok_or_else(|| CodecError::Invalid("empty Zstd backward bitstream".to_string()))?;
        if last == 0 {
            return Err(CodecError::Invalid(
                "Zstd backward bitstream missing sentinel bit".to_string(),
            ));
        }
        let highest = 7usize - (last.leading_zeros() as usize);
        let bits_remaining = (data.len() - 1)
            .checked_mul(8)
            .and_then(|b| b.checked_add(highest))
            .ok_or_else(|| CodecError::Invalid("Zstd bitstream size overflow".to_string()))?;
        Ok(Self {
            data,
            bits_remaining,
        })
    }

    fn extract_range(&self, start_bit: usize, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        let start_byte = start_bit / 8;
        let bit_in_byte = start_bit % 8;
        let end_bit = start_bit + (count as usize) - 1;
        let end_byte = end_bit / 8;
        let mut acc = 0u64;
        for (shift_idx, byte_idx) in (start_byte..=end_byte).enumerate() {
            let b = self.data.get(byte_idx).copied().unwrap_or(0);
            acc |= u64::from(b) << (shift_idx * 8);
        }
        let mask = if count >= 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << count) - 1
        };
        ((acc >> bit_in_byte) & mask) as u32
    }

    fn read_bits_strict(&mut self, count: u32) -> Result<u32> {
        let n = count as usize;
        if self.bits_remaining < n {
            return Err(CodecError::Invalid(
                "Zstd backward bitstream exhausted unexpectedly".to_string(),
            ));
        }
        self.bits_remaining -= n;
        Ok(self.extract_range(self.bits_remaining, count))
    }

    /// Read `count` bits, zero-padding on the right if fewer remain; returns `(value, overflow)`.
    fn read_bits_padded(&mut self, count: u32) -> (u32, bool) {
        let n = count as usize;
        if n == 0 {
            return (0, false);
        }
        if self.bits_remaining >= n {
            self.bits_remaining -= n;
            (self.extract_range(self.bits_remaining, count), false)
        } else {
            let avail = self.bits_remaining;
            let val = if avail == 0 {
                0
            } else {
                self.extract_range(0, avail as u32) << (n - avail)
            };
            self.bits_remaining = 0;
            (val, true)
        }
    }

    fn peek_bits_padded(&self, count: u32) -> u32 {
        let n = count as usize;
        if n == 0 {
            return 0;
        }
        if self.bits_remaining >= n {
            self.extract_range(self.bits_remaining - n, count)
        } else if self.bits_remaining == 0 {
            0
        } else {
            self.extract_range(0, self.bits_remaining as u32) << (n - self.bits_remaining)
        }
    }

    fn consume(&mut self, count: u32) -> Result<()> {
        let n = count as usize;
        if self.bits_remaining < n {
            return Err(CodecError::Invalid(
                "Zstd Huffman stream consumed past sentinel start".to_string(),
            ));
        }
        self.bits_remaining -= n;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct FseEntry {
    symbol: u8,
    num_bits: u8,
    baseline: u16,
}

#[derive(Clone)]
struct FseTable {
    accuracy_log: u32,
    entries: Vec<FseEntry>,
}

impl FseTable {
    fn from_rle(symbol: u8) -> Self {
        Self {
            accuracy_log: 0,
            entries: vec![FseEntry {
                symbol,
                num_bits: 0,
                baseline: 0,
            }],
        }
    }

    fn build(norm: &[i16], accuracy_log: u32) -> Result<Self> {
        if accuracy_log > MAX_FSE_ACCURACY_LOG {
            return Err(CodecError::Invalid(format!(
                "Zstd FSE accuracy_log {accuracy_log} exceeds maximum {MAX_FSE_ACCURACY_LOG}"
            )));
        }
        let table_size = 1usize << accuracy_log;
        let table_mask = table_size - 1;
        let step = (table_size >> 1) + (table_size >> 3) + 3;
        let mut symbols = vec![0u8; table_size];
        let mut symbol_next = vec![0u32; norm.len()];
        let mut high_threshold = table_size;

        for (sym, &prob) in norm.iter().enumerate() {
            let sym_u8 = u8::try_from(sym)
                .map_err(|_| CodecError::Invalid("Zstd FSE symbol exceeds u8".to_string()))?;
            if prob == -1 {
                if high_threshold == 0 {
                    return Err(CodecError::Invalid(
                        "Zstd FSE table overflow (-1 prob)".to_string(),
                    ));
                }
                high_threshold -= 1;
                symbols[high_threshold] = sym_u8;
                symbol_next[sym] = 1;
            } else if prob > 0 {
                symbol_next[sym] = prob as u32;
            }
        }

        let mut position = 0usize;
        for (sym, &prob) in norm.iter().enumerate() {
            if prob <= 0 {
                continue;
            }
            let sym_u8 = u8::try_from(sym)
                .map_err(|_| CodecError::Invalid("Zstd FSE symbol exceeds u8".to_string()))?;
            for _ in 0..(prob as usize) {
                if high_threshold == 0 {
                    return Err(CodecError::Invalid(
                        "Zstd FSE table has no spread slots".to_string(),
                    ));
                }
                symbols[position] = sym_u8;
                loop {
                    position = (position + step) & table_mask;
                    if position < high_threshold {
                        break;
                    }
                }
            }
        }
        if position != 0 {
            return Err(CodecError::Invalid(
                "Zstd FSE normalized probabilities do not sum to table size".to_string(),
            ));
        }

        let mut entries = Vec::with_capacity(table_size);
        for sym in symbols {
            let idx = sym as usize;
            let next_state = symbol_next[idx];
            symbol_next[idx] = next_state + 1;
            let num_bits = accuracy_log - (31 - next_state.leading_zeros());
            let baseline = (next_state << num_bits) - (table_size as u32);
            entries.push(FseEntry {
                symbol: sym,
                num_bits: num_bits as u8,
                baseline: u16::try_from(baseline)
                    .map_err(|_| CodecError::Invalid("Zstd FSE baseline overflow".to_string()))?,
            });
        }
        Ok(Self {
            accuracy_log,
            entries,
        })
    }

    fn decode_header(data: &[u8], max_symbol: usize, max_log: u32) -> Result<(Self, usize)> {
        let mut reader = ForwardBits::new(data);
        let accuracy_log = reader.read_bits(4)? + 5;
        if accuracy_log > max_log {
            return Err(CodecError::Invalid(format!(
                "Zstd FSE table accuracy log {accuracy_log} exceeds {max_log}"
            )));
        }
        let mut remaining: i32 = (1i32 << accuracy_log) + 1;
        let mut threshold: i32 = 1i32 << accuracy_log;
        let mut bit_count: u32 = accuracy_log + 1;
        let mut norm = vec![0i16; max_symbol + 1];
        let mut symbol = 0usize;
        let mut previous_is_zero = false;

        while remaining > 1 && symbol <= max_symbol {
            if previous_is_zero {
                let mut n0 = symbol;
                loop {
                    let repeat = reader.read_bits(2)?;
                    n0 += repeat as usize;
                    if repeat != 3 {
                        break;
                    }
                }
                if n0 > max_symbol + 1 {
                    return Err(CodecError::Invalid(
                        "Zstd FSE zero-repeat run exceeds max symbol".to_string(),
                    ));
                }
                symbol = n0;
                if symbol > max_symbol {
                    break;
                }
            }

            let max = (2 * threshold - 1) - remaining;
            let peek = reader.peek_bits_padded(bit_count);
            let low_mask = (1u32 << (bit_count - 1)) - 1;
            let mut count = (peek & low_mask) as i32;
            if count < max {
                reader.bit_pos += (bit_count - 1) as usize;
            } else {
                reader.bit_pos += bit_count as usize;
                let mut val = peek as i32;
                if val >= threshold {
                    val -= max;
                }
                count = val;
            }
            if reader.bit_pos > data.len() * 8 {
                return Err(CodecError::Invalid(
                    "truncated Zstd FSE table header".to_string(),
                ));
            }
            count -= 1;
            remaining -= if count == -1 { 1 } else { count };
            norm[symbol] = i16::try_from(count)
                .map_err(|_| CodecError::Invalid("Zstd FSE probability overflow".to_string()))?;
            symbol += 1;
            previous_is_zero = count == 0;

            while remaining < threshold && bit_count > 1 {
                if remaining <= 1 {
                    break;
                }
                bit_count -= 1;
                threshold >>= 1;
            }
        }

        if remaining != 1 {
            return Err(CodecError::Invalid(format!(
                "corrupt Zstd FSE probability sum (remaining={remaining})"
            )));
        }
        let consumed = reader.bytes_consumed();
        if consumed > data.len() {
            return Err(CodecError::Invalid(
                "Zstd FSE header overran input".to_string(),
            ));
        }
        let table = Self::build(&norm[..symbol], accuracy_log)?;
        Ok((table, consumed))
    }
}

#[derive(Clone, Copy)]
struct HufEntry {
    symbol: u8,
    num_bits: u8,
}

#[derive(Clone)]
struct HufTable {
    max_bits: u32,
    entries: Vec<HufEntry>,
}

impl HufTable {
    fn from_weights(weights: &[u8]) -> Result<Self> {
        if weights.is_empty() || weights.len() > 256 {
            return Err(CodecError::Invalid(
                "invalid Zstd Huffman weight count".to_string(),
            ));
        }
        let mut weight_sum = 0u32;
        for &w in weights {
            if w > MAX_HUF_MAX_BITS as u8 {
                return Err(CodecError::Invalid(format!(
                    "Zstd Huffman weight {w} exceeds max {MAX_HUF_MAX_BITS}"
                )));
            }
            if w > 0 {
                weight_sum += 1u32 << (w - 1);
            }
        }
        if weight_sum == 0 {
            return Err(CodecError::Invalid("empty Zstd Huffman tree".to_string()));
        }
        let max_bits = 32 - weight_sum.leading_zeros();
        if max_bits > MAX_HUF_MAX_BITS {
            return Err(CodecError::Invalid(
                "Zstd Huffman tree depth exceeds maximum".to_string(),
            ));
        }
        let total = 1u32 << max_bits;
        let left_over = total - weight_sum;
        if left_over == 0 || !left_over.is_power_of_two() {
            return Err(CodecError::Invalid(
                "invalid Zstd Huffman leftover weight".to_string(),
            ));
        }
        let last_weight = (left_over.trailing_zeros() + 1) as u8;
        let mut all_weights = weights.to_vec();
        all_weights.push(last_weight);
        if all_weights.len() > 256 {
            return Err(CodecError::Invalid(
                "Zstd Huffman symbol count exceeds 256".to_string(),
            ));
        }

        let mut rank_counts = [0u32; 16];
        for &w in &all_weights {
            rank_counts[w as usize] += 1;
        }
        let mut rank_start = [0usize; 16];
        let mut cur = 0usize;
        for w in 1..=(max_bits as usize) {
            rank_start[w] = cur;
            cur += (rank_counts[w] as usize) * (1usize << (w - 1));
        }
        let table_size = 1usize << max_bits;
        if cur != table_size {
            return Err(CodecError::Invalid(
                "Zstd Huffman rank widths do not fill table".to_string(),
            ));
        }

        let mut entries = vec![
            HufEntry {
                symbol: 0,
                num_bits: 0,
            };
            table_size
        ];
        for (sym, &w) in all_weights.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let w_usize = w as usize;
            let len = 1usize << (w_usize - 1);
            let num_bits = (max_bits - u32::from(w) + 1) as u8;
            let start = rank_start[w_usize];
            for slot in &mut entries[start..start + len] {
                *slot = HufEntry {
                    symbol: sym as u8,
                    num_bits,
                };
            }
            rank_start[w_usize] += len;
        }
        Ok(Self { max_bits, entries })
    }

    fn decode_description(data: &[u8]) -> Result<(Self, usize)> {
        let header = *data
            .first()
            .ok_or_else(|| CodecError::Invalid("truncated Zstd Huffman header".to_string()))?;
        if header >= 128 {
            let num_weights = usize::from(header - 127);
            let num_bytes = num_weights.div_ceil(2);
            let payload = slice_range(data, 1, num_bytes, "Zstd direct Huffman weights")?;
            let mut weights = Vec::with_capacity(num_weights);
            for i in 0..num_weights {
                let byte = payload[i / 2];
                let w = if i % 2 == 0 { byte >> 4 } else { byte & 0x0f };
                weights.push(w);
            }
            Ok((Self::from_weights(&weights)?, 1 + num_bytes))
        } else {
            let comp_size = usize::from(header);
            let payload = slice_range(data, 1, comp_size, "Zstd FSE Huffman weights")?;
            let (fse, consumed) = FseTable::decode_header(payload, 255, 6)?;
            let stream = &payload[consumed..];
            let mut br = BackwardBits::new(stream)?;
            let mut weights = Vec::with_capacity(255);
            let mut state1 = br.read_bits_strict(fse.accuracy_log)? as usize;
            let mut state2 = br.read_bits_strict(fse.accuracy_log)? as usize;
            loop {
                let e1 = *fse.entries.get(state1).ok_or_else(|| {
                    CodecError::Invalid("Zstd HUF FSE state1 out of range".to_string())
                })?;
                weights.push(e1.symbol);
                let (extra1, over1) = br.read_bits_padded(u32::from(e1.num_bits));
                if over1 {
                    let e2 = *fse.entries.get(state2).ok_or_else(|| {
                        CodecError::Invalid("Zstd HUF FSE state2 out of range".to_string())
                    })?;
                    weights.push(e2.symbol);
                    break;
                }
                state1 = usize::from(e1.baseline) + (extra1 as usize);

                let e2 = *fse.entries.get(state2).ok_or_else(|| {
                    CodecError::Invalid("Zstd HUF FSE state2 out of range".to_string())
                })?;
                weights.push(e2.symbol);
                let (extra2, over2) = br.read_bits_padded(u32::from(e2.num_bits));
                if over2 {
                    let e1_tail = *fse.entries.get(state1).ok_or_else(|| {
                        CodecError::Invalid("Zstd HUF FSE state1 out of range".to_string())
                    })?;
                    weights.push(e1_tail.symbol);
                    break;
                }
                state2 = usize::from(e2.baseline) + (extra2 as usize);
                if weights.len() > 255 {
                    return Err(CodecError::Invalid(
                        "Zstd Huffman FSE weights exceeded 255 symbols".to_string(),
                    ));
                }
            }
            if weights.len() > 255 {
                return Err(CodecError::Invalid(
                    "Zstd Huffman FSE weights exceeded 255 symbols".to_string(),
                ));
            }
            Ok((Self::from_weights(&weights)?, 1 + comp_size))
        }
    }

    fn decode_stream(&self, stream: &[u8], out: &mut [u8]) -> Result<()> {
        let mut br = BackwardBits::new(stream)?;
        for slot in out.iter_mut() {
            let idx = br.peek_bits_padded(self.max_bits) as usize;
            let entry = *self.entries.get(idx).ok_or_else(|| {
                CodecError::Invalid("Zstd Huffman lookup out of bounds".to_string())
            })?;
            if entry.num_bits == 0 {
                return Err(CodecError::Invalid(
                    "invalid zero-length Huffman code".to_string(),
                ));
            }
            br.consume(u32::from(entry.num_bits))?;
            *slot = entry.symbol;
        }
        if br.bits_remaining != 0 {
            return Err(CodecError::Invalid(
                "Zstd Huffman stream has unconsumed trailing bits".to_string(),
            ));
        }
        Ok(())
    }
}

struct FrameDecoderState {
    huf_table: Option<HufTable>,
    ll_table: Option<FseTable>,
    of_table: Option<FseTable>,
    ml_table: Option<FseTable>,
    rep: [usize; 3],
}

impl FrameDecoderState {
    fn new() -> Self {
        Self {
            huf_table: None,
            ll_table: None,
            of_table: None,
            ml_table: None,
            rep: [1, 4, 8],
        }
    }
}

/// Decompress one or more concatenated RFC 8878 Zstandard frames (skipping skippable frames).
pub fn decompress(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    let mut pos = 0usize;
    let mut output = Vec::new();
    while pos < input.len() {
        let magic = read_u32_le(input, pos, "Zstd frame magic")?;
        if (magic & SKIPPABLE_MAGIC_MASK) == SKIPPABLE_MAGIC_BASE {
            let skip_len = read_u32_le(input, pos + 4, "Zstd skippable frame size")? as usize;
            pos = pos
                .checked_add(8)
                .and_then(|p| p.checked_add(skip_len))
                .ok_or_else(|| CodecError::Invalid("Zstd skippable frame overflow".to_string()))?;
            if pos > input.len() {
                return Err(CodecError::Invalid(
                    "truncated Zstd skippable frame".to_string(),
                ));
            }
            continue;
        }
        if magic != ZSTD_MAGIC {
            return Err(CodecError::Invalid(format!(
                "invalid Zstd frame magic 0x{magic:08x}"
            )));
        }
        pos += 4;
        let frame_start = output.len();
        pos = decode_frame(input, pos, &mut output, max_output_bytes)?;
        let _ = frame_start;
    }
    Ok(output)
}

fn decode_frame(
    input: &[u8],
    mut pos: usize,
    output: &mut Vec<u8>,
    max_output_bytes: usize,
) -> Result<usize> {
    let frame_start = output.len();
    let fhd = *input
        .get(pos)
        .ok_or_else(|| CodecError::Invalid("truncated Zstd frame header descriptor".to_string()))?;
    pos += 1;
    let fcs_flag = fhd >> 6;
    let single_segment = (fhd & 0x20) != 0;
    if (fhd & 0x08) != 0 {
        return Err(CodecError::Invalid(
            "Zstd frame header reserved bit is set".to_string(),
        ));
    }
    let has_checksum = (fhd & 0x04) != 0;
    let dict_flag = fhd & 0x03;
    if dict_flag != 0 {
        return Err(CodecError::Unsupported(
            "Zstd frames using external dictionaries are not supported".to_string(),
        ));
    }

    let window_size = if !single_segment {
        let wd = *input
            .get(pos)
            .ok_or_else(|| CodecError::Invalid("truncated Zstd window descriptor".to_string()))?;
        pos += 1;
        let exponent = u32::from(wd >> 3);
        if 10 + exponent > MAX_WINDOW_LOG {
            return Err(CodecError::Invalid(
                "Zstd frame window size exceeds safety limit".to_string(),
            ));
        }
        let mantissa = u64::from(wd & 7);
        let base = 1u64 << (10 + exponent);
        base + (base / 8) * mantissa
    } else {
        0
    };

    let fcs: Option<u64> = match fcs_flag {
        0 if single_segment => {
            let b = *input
                .get(pos)
                .ok_or_else(|| CodecError::Invalid("truncated Zstd 1-byte FCS".to_string()))?;
            pos += 1;
            Some(u64::from(b))
        }
        0 => None,
        1 => {
            let v = read_u16_le(input, pos, "Zstd 2-byte FCS")?;
            pos += 2;
            Some(u64::from(v) + 256)
        }
        2 => {
            let v = read_u32_le(input, pos, "Zstd 4-byte FCS")?;
            pos += 4;
            Some(u64::from(v))
        }
        _ => {
            let v = read_u64_le(input, pos, "Zstd 8-byte FCS")?;
            pos += 8;
            Some(v)
        }
    };

    if let Some(expected) = fcs {
        let exp_usize = usize::try_from(expected).map_err(|_| {
            CodecError::Invalid("Zstd frame content size exceeds usize".to_string())
        })?;
        let projected = output
            .len()
            .checked_add(exp_usize)
            .ok_or_else(|| CodecError::Invalid("Zstd decompressed size overflow".to_string()))?;
        if projected > max_output_bytes {
            return Err(CodecError::Invalid(format!(
                "Zstd frame content size {projected} exceeds max_chunk_bytes {max_output_bytes}"
            )));
        }
        let reserve_cap = exp_usize
            .min(input.len().saturating_sub(pos).saturating_mul(16))
            .min(max_output_bytes);
        output.reserve(reserve_cap);
    }

    let _ = window_size;
    let mut state = FrameDecoderState::new();
    let mut literals_buf = Vec::new();
    loop {
        let hdr_bytes = slice_range(input, pos, 3, "Zstd block header")?;
        pos += 3;
        let hdr = u32::from(hdr_bytes[0])
            | (u32::from(hdr_bytes[1]) << 8)
            | (u32::from(hdr_bytes[2]) << 16);
        let last_block = (hdr & 1) != 0;
        let block_type = (hdr >> 1) & 3;
        let block_size = (hdr >> 3) as usize;

        match block_type {
            0 => {
                if block_size > MAX_BLOCK_SIZE {
                    return Err(CodecError::Invalid(
                        "Zstd raw block exceeds 128 KiB".to_string(),
                    ));
                }
                let raw = slice_range(input, pos, block_size, "Zstd raw block")?;
                pos += block_size;
                ensure_capacity(output.len(), raw.len(), max_output_bytes)?;
                output.extend_from_slice(raw);
            }
            1 => {
                if block_size > MAX_BLOCK_SIZE {
                    return Err(CodecError::Invalid(
                        "Zstd RLE block exceeds 128 KiB".to_string(),
                    ));
                }
                let byte = *input
                    .get(pos)
                    .ok_or_else(|| CodecError::Invalid("truncated Zstd RLE block".to_string()))?;
                pos += 1;
                ensure_capacity(output.len(), block_size, max_output_bytes)?;
                output.resize(output.len() + block_size, byte);
            }
            2 => {
                if block_size > MAX_BLOCK_SIZE {
                    return Err(CodecError::Invalid(
                        "Zstd compressed block exceeds 128 KiB".to_string(),
                    ));
                }
                let block = slice_range(input, pos, block_size, "Zstd compressed block")?;
                pos += block_size;
                decode_compressed_block(
                    block,
                    frame_start,
                    &mut state,
                    &mut literals_buf,
                    output,
                    max_output_bytes,
                )?;
            }
            _ => {
                return Err(CodecError::Invalid(
                    "reserved Zstd block type encountered".to_string(),
                ));
            }
        }
        if last_block {
            break;
        }
    }

    let frame_bytes = &output[frame_start..];
    if let Some(expected) = fcs {
        if frame_bytes.len() as u64 != expected {
            return Err(CodecError::Invalid(format!(
                "Zstd frame content size mismatch: expected {expected}, got {}",
                frame_bytes.len()
            )));
        }
    }
    if has_checksum {
        let expected = read_u32_le(input, pos, "Zstd content checksum")?;
        pos += 4;
        let actual = xxh64(frame_bytes, 0) as u32;
        if actual != expected {
            return Err(CodecError::ChecksumMismatch { expected, actual });
        }
    }
    Ok(pos)
}

fn ensure_capacity(current: usize, add: usize, max_bytes: usize) -> Result<()> {
    let next = current
        .checked_add(add)
        .ok_or_else(|| CodecError::Invalid("Zstd output length overflow".to_string()))?;
    if next > max_bytes {
        return Err(CodecError::Invalid(format!(
            "decompressed Zstd chunk ({next} bytes) exceeds max_chunk_bytes ({max_bytes})"
        )));
    }
    Ok(())
}

fn decode_literals(
    block: &[u8],
    state: &mut FrameDecoderState,
    literals_buf: &mut Vec<u8>,
) -> Result<usize> {
    let b0 = *block
        .first()
        .ok_or_else(|| CodecError::Invalid("empty Zstd compressed block".to_string()))?;
    let lit_type = b0 & 3;
    let size_format = (b0 >> 2) & 3;
    literals_buf.clear();

    match lit_type {
        0 | 1 => {
            let (hdr_len, regen_size) = match size_format {
                0 | 2 => (1usize, usize::from(b0 >> 3)),
                1 => {
                    let b = slice_range(block, 0, 2, "Zstd literals header")?;
                    (2usize, (usize::from(b[0]) >> 4) | (usize::from(b[1]) << 4))
                }
                _ => {
                    let b = slice_range(block, 0, 3, "Zstd literals header")?;
                    (
                        3usize,
                        (usize::from(b[0]) >> 4)
                            | (usize::from(b[1]) << 4)
                            | (usize::from(b[2]) << 12),
                    )
                }
            };
            if regen_size > MAX_BLOCK_SIZE {
                return Err(CodecError::Invalid(
                    "Zstd literals exceed block limit".to_string(),
                ));
            }
            if lit_type == 0 {
                let raw = slice_range(block, hdr_len, regen_size, "Zstd raw literals")?;
                literals_buf.extend_from_slice(raw);
                Ok(hdr_len + regen_size)
            } else {
                let val = *block
                    .get(hdr_len)
                    .ok_or_else(|| CodecError::Invalid("truncated Zstd RLE literal".to_string()))?;
                literals_buf.resize(regen_size, val);
                Ok(hdr_len + 1)
            }
        }
        2 | 3 => {
            let (hdr_len, streams, regen_size, comp_size) = match size_format {
                0 => {
                    let b = slice_range(block, 0, 3, "Zstd Huffman literals header")?;
                    let v = u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16);
                    (
                        3usize,
                        1usize,
                        ((v >> 4) & 0x3ff) as usize,
                        ((v >> 14) & 0x3ff) as usize,
                    )
                }
                1 => {
                    let b = slice_range(block, 0, 3, "Zstd Huffman literals header")?;
                    let v = u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16);
                    (
                        3usize,
                        4usize,
                        ((v >> 4) & 0x3ff) as usize,
                        ((v >> 14) & 0x3ff) as usize,
                    )
                }
                2 => {
                    let b = slice_range(block, 0, 4, "Zstd Huffman literals header")?;
                    let v = u32::from(b[0])
                        | (u32::from(b[1]) << 8)
                        | (u32::from(b[2]) << 16)
                        | (u32::from(b[3]) << 24);
                    (
                        4usize,
                        4usize,
                        ((v >> 4) & 0x3fff) as usize,
                        ((v >> 18) & 0x3fff) as usize,
                    )
                }
                _ => {
                    let b = slice_range(block, 0, 5, "Zstd Huffman literals header")?;
                    let v = u64::from(b[0])
                        | (u64::from(b[1]) << 8)
                        | (u64::from(b[2]) << 16)
                        | (u64::from(b[3]) << 24)
                        | (u64::from(b[4]) << 32);
                    (
                        5usize,
                        4usize,
                        ((v >> 4) & 0x3ffff) as usize,
                        ((v >> 22) & 0x3ffff) as usize,
                    )
                }
            };
            if regen_size > MAX_BLOCK_SIZE {
                return Err(CodecError::Invalid(
                    "Zstd literals exceed block limit".to_string(),
                ));
            }
            let payload = slice_range(block, hdr_len, comp_size, "Zstd Huffman literals")?;
            let stream_data = if lit_type == 2 {
                let (table, tree_bytes) = HufTable::decode_description(payload)?;
                state.huf_table = Some(table);
                &payload[tree_bytes..]
            } else {
                payload
            };
            let table = state.huf_table.as_ref().ok_or_else(|| {
                CodecError::Invalid(
                    "Zstd treeless literals without prior Huffman table".to_string(),
                )
            })?;
            literals_buf.resize(regen_size, 0);
            if streams == 1 {
                table.decode_stream(stream_data, literals_buf)?;
            } else {
                if stream_data.len() < 6 {
                    return Err(CodecError::Invalid(
                        "truncated Zstd 4-stream Huffman jump table".to_string(),
                    ));
                }
                let s1 = usize::from(read_u16_le(stream_data, 0, "Zstd HUF jump1")?);
                let s2 = usize::from(read_u16_le(stream_data, 2, "Zstd HUF jump2")?);
                let s3 = usize::from(read_u16_le(stream_data, 4, "Zstd HUF jump3")?);
                let body = &stream_data[6..];
                let o1 = s1;
                let o2 = o1
                    .checked_add(s2)
                    .ok_or_else(|| CodecError::Invalid("Zstd HUF stream overflow".to_string()))?;
                let o3 = o2
                    .checked_add(s3)
                    .ok_or_else(|| CodecError::Invalid("Zstd HUF stream overflow".to_string()))?;
                if o3 > body.len() {
                    return Err(CodecError::Invalid(
                        "Zstd 4-stream Huffman jump offsets exceed payload".to_string(),
                    ));
                }
                let part_len = regen_size.div_ceil(4);
                let tail_start = part_len.checked_mul(3).ok_or_else(|| {
                    CodecError::Invalid("Zstd HUF partition overflow".to_string())
                })?;
                if tail_start > regen_size {
                    return Err(CodecError::Invalid(
                        "Zstd 4-stream literals too small for jump table".to_string(),
                    ));
                }
                table.decode_stream(&body[..o1], &mut literals_buf[..part_len])?;
                table.decode_stream(&body[o1..o2], &mut literals_buf[part_len..part_len * 2])?;
                table.decode_stream(&body[o2..o3], &mut literals_buf[part_len * 2..tail_start])?;
                table.decode_stream(&body[o3..], &mut literals_buf[tail_start..])?;
            }
            Ok(hdr_len + comp_size)
        }
        other => Err(CodecError::Invalid(format!(
            "unsupported Zstd literals block type {other}"
        ))),
    }
}

fn select_seq_table(
    mode: u8,
    input: &[u8],
    pos: &mut usize,
    max_symbol: usize,
    default_norm: &[i16],
    default_log: u32,
    prev: &mut Option<FseTable>,
) -> Result<FseTable> {
    match mode {
        0 => {
            let table = FseTable::build(default_norm, default_log)?;
            *prev = Some(table.clone());
            Ok(table)
        }
        1 => {
            let sym = *input.get(*pos).ok_or_else(|| {
                CodecError::Invalid("truncated Zstd RLE sequence symbol".to_string())
            })?;
            if usize::from(sym) > max_symbol {
                return Err(CodecError::Invalid(
                    "Zstd RLE sequence symbol out of range".to_string(),
                ));
            }
            *pos += 1;
            let table = FseTable::from_rle(sym);
            *prev = Some(table.clone());
            Ok(table)
        }
        2 => {
            let (table, consumed) =
                FseTable::decode_header(&input[*pos..], max_symbol, MAX_FSE_ACCURACY_LOG)?;
            *pos += consumed;
            *prev = Some(table.clone());
            Ok(table)
        }
        _ => prev.clone().ok_or_else(|| {
            CodecError::Invalid("Zstd repeat sequence mode without prior table".to_string())
        }),
    }
}

fn decode_compressed_block(
    block: &[u8],
    frame_start: usize,
    state: &mut FrameDecoderState,
    literals_buf: &mut Vec<u8>,
    output: &mut Vec<u8>,
    max_output_bytes: usize,
) -> Result<()> {
    let mut pos = decode_literals(block, state, literals_buf)?;
    let seq_data = &block[pos..];
    if seq_data.is_empty() {
        return Err(CodecError::Invalid(
            "missing Zstd sequence count byte in compressed block".to_string(),
        ));
    }
    let b0 = seq_data[0];
    let (num_sequences, mut seq_pos) = if b0 == 0 {
        (0usize, 1usize)
    } else if b0 < 128 {
        (usize::from(b0), 1usize)
    } else if b0 < 255 {
        let b1 = *seq_data.get(1).ok_or_else(|| {
            CodecError::Invalid("truncated Zstd 2-byte sequence count".to_string())
        })?;
        (((usize::from(b0 - 128)) << 8) + usize::from(b1), 2usize)
    } else {
        let b1 = *seq_data.get(1).ok_or_else(|| {
            CodecError::Invalid("truncated Zstd 3-byte sequence count".to_string())
        })?;
        let b2 = *seq_data.get(2).ok_or_else(|| {
            CodecError::Invalid("truncated Zstd 3-byte sequence count".to_string())
        })?;
        (usize::from(b1) + (usize::from(b2) << 8) + 0x7f00, 3usize)
    };

    if num_sequences == 0 {
        ensure_capacity(output.len(), literals_buf.len(), max_output_bytes)?;
        output.extend_from_slice(literals_buf);
        return Ok(());
    }

    let modes = *seq_data.get(seq_pos).ok_or_else(|| {
        CodecError::Invalid("missing Zstd sequence compression modes".to_string())
    })?;
    seq_pos += 1;
    if (modes & 0x03) != 0 {
        return Err(CodecError::Invalid(
            "reserved bits set in Zstd sequence compression modes".to_string(),
        ));
    }
    let ll_mode = modes >> 6;
    let of_mode = (modes >> 4) & 3;
    let ml_mode = (modes >> 2) & 3;

    let ll_table = select_seq_table(
        ll_mode,
        seq_data,
        &mut seq_pos,
        35,
        &LL_DEFAULT_NORM,
        LL_DEFAULT_LOG,
        &mut state.ll_table,
    )?;
    let of_table = select_seq_table(
        of_mode,
        seq_data,
        &mut seq_pos,
        31,
        &OF_DEFAULT_NORM,
        OF_DEFAULT_LOG,
        &mut state.of_table,
    )?;
    let ml_table = select_seq_table(
        ml_mode,
        seq_data,
        &mut seq_pos,
        52,
        &ML_DEFAULT_NORM,
        ML_DEFAULT_LOG,
        &mut state.ml_table,
    )?;

    let _ = pos;
    pos = seq_pos;
    let mut br = BackwardBits::new(&seq_data[pos..])?;
    let mut ll_state = br.read_bits_strict(ll_table.accuracy_log)? as usize;
    let mut of_state = br.read_bits_strict(of_table.accuracy_log)? as usize;
    let mut ml_state = br.read_bits_strict(ml_table.accuracy_log)? as usize;

    let mut lit_cursor = 0usize;
    let mut produced_in_block = 0usize;

    for seq_idx in 0..num_sequences {
        let ll_e = *ll_table
            .entries
            .get(ll_state)
            .ok_or_else(|| CodecError::Invalid("Zstd LL state out of range".to_string()))?;
        let of_e = *of_table
            .entries
            .get(of_state)
            .ok_or_else(|| CodecError::Invalid("Zstd OF state out of range".to_string()))?;
        let ml_e = *ml_table
            .entries
            .get(ml_state)
            .ok_or_else(|| CodecError::Invalid("Zstd ML state out of range".to_string()))?;

        let of_code = of_e.symbol;
        let ml_code = ml_e.symbol as usize;
        let ll_code = ll_e.symbol as usize;
        if ml_code >= ML_BASE.len() || ll_code >= LL_BASE.len() {
            return Err(CodecError::Invalid(
                "Zstd sequence symbol out of range".to_string(),
            ));
        }

        let of_extra = br.read_bits_strict(u32::from(of_code))?;
        let of_bits = usize::from(of_code);
        if of_bits >= usize::BITS as usize {
            return Err(CodecError::Invalid(format!(
                "Zstd offset code {of_code} exceeds platform address width"
            )));
        }
        let of_extra_usize = usize::try_from(of_extra)
            .map_err(|_| CodecError::Invalid("Zstd offset extra bits exceed usize".to_string()))?;
        let of_value = (1usize << of_bits)
            .checked_add(of_extra_usize)
            .ok_or_else(|| CodecError::Invalid("Zstd offset value overflow".to_string()))?;
        let ml_extra = br.read_bits_strict(u32::from(ML_BITS[ml_code]))?;
        let ml_len = (ML_BASE[ml_code] as usize) + (ml_extra as usize);
        let ll_extra = br.read_bits_strict(u32::from(LL_BITS[ll_code]))?;
        let ll_len = (LL_BASE[ll_code] as usize) + (ll_extra as usize);

        if seq_idx + 1 < num_sequences {
            let ll_b = br.read_bits_strict(u32::from(ll_e.num_bits))?;
            ll_state = usize::from(ll_e.baseline) + (ll_b as usize);
            let ml_b = br.read_bits_strict(u32::from(ml_e.num_bits))?;
            ml_state = usize::from(ml_e.baseline) + (ml_b as usize);
            let of_b = br.read_bits_strict(u32::from(of_e.num_bits))?;
            of_state = usize::from(of_e.baseline) + (of_b as usize);
        }

        let actual_offset = if of_value > 3 {
            let off = of_value - 3;
            state.rep[2] = state.rep[1];
            state.rep[1] = state.rep[0];
            state.rep[0] = off;
            off
        } else if ll_len > 0 {
            match of_value {
                1 => state.rep[0],
                2 => {
                    let off = state.rep[1];
                    state.rep.swap(1, 0);
                    off
                }
                _ => {
                    let off = state.rep[2];
                    state.rep[2] = state.rep[1];
                    state.rep[1] = state.rep[0];
                    state.rep[0] = off;
                    off
                }
            }
        } else {
            match of_value {
                1 => {
                    let off = state.rep[1];
                    state.rep.swap(1, 0);
                    off
                }
                2 => {
                    let off = state.rep[2];
                    state.rep[2] = state.rep[1];
                    state.rep[1] = state.rep[0];
                    state.rep[0] = off;
                    off
                }
                _ => {
                    let off = state.rep[0]
                        .checked_sub(1)
                        .filter(|&v| v > 0)
                        .ok_or_else(|| {
                            CodecError::Invalid("Zstd zero repeat offset".to_string())
                        })?;
                    state.rep[2] = state.rep[1];
                    state.rep[1] = state.rep[0];
                    state.rep[0] = off;
                    off
                }
            }
        };

        let lit_end = lit_cursor
            .checked_add(ll_len)
            .ok_or_else(|| CodecError::Invalid("Zstd literal cursor overflow".to_string()))?;
        let lit_slice = literals_buf.get(lit_cursor..lit_end).ok_or_else(|| {
            CodecError::Invalid("Zstd sequence consumed past literals".to_string())
        })?;
        let step_out = ll_len
            .checked_add(ml_len)
            .ok_or_else(|| CodecError::Invalid("Zstd block output overflow".to_string()))?;
        produced_in_block = produced_in_block
            .checked_add(step_out)
            .ok_or_else(|| CodecError::Invalid("Zstd block output overflow".to_string()))?;
        if produced_in_block > MAX_BLOCK_SIZE {
            return Err(CodecError::Invalid(
                "Zstd compressed block output exceeds 128 KiB".to_string(),
            ));
        }
        ensure_capacity(output.len(), step_out, max_output_bytes)?;
        output.extend_from_slice(lit_slice);
        lit_cursor = lit_end;

        let available = output.len() - frame_start;
        if actual_offset == 0 || actual_offset > available {
            return Err(CodecError::Invalid(format!(
                "Zstd match offset {actual_offset} exceeds available history {available}"
            )));
        }
        for _ in 0..ml_len {
            let src_idx = output.len() - actual_offset;
            let byte = output[src_idx];
            output.push(byte);
        }
    }

    if br.bits_remaining != 0 {
        return Err(CodecError::Invalid(
            "Zstd sequence stream has unconsumed trailing bits".to_string(),
        ));
    }

    let tail = &literals_buf[lit_cursor..];
    produced_in_block = produced_in_block
        .checked_add(tail.len())
        .ok_or_else(|| CodecError::Invalid("Zstd block tail overflow".to_string()))?;
    if produced_in_block > MAX_BLOCK_SIZE {
        return Err(CodecError::Invalid(
            "Zstd compressed block output exceeds 128 KiB".to_string(),
        ));
    }
    ensure_capacity(output.len(), tail.len(), max_output_bytes)?;
    output.extend_from_slice(tail);
    Ok(())
}

struct ForwardBitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl ForwardBitWriter {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: u32) {
        if count == 0 {
            return;
        }
        let mask = if count >= 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << count) - 1
        };
        self.acc |= (u64::from(val) & mask) << self.bits;
        self.bits += count;
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish_forward(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push((self.acc & 0xff) as u8);
        }
        self.buf
    }

    fn finish_backward(mut self) -> Vec<u8> {
        self.write_bits(1, 1);
        if self.bits > 0 {
            self.buf.push((self.acc & 0xff) as u8);
        }
        self.buf
    }
}

struct FseEncTable {
    accuracy_log: u32,
    table_size: usize,
    first_state: Vec<u16>,
    nonzero_bit_state: Vec<u16>,
    state_map: Vec<u16>,
    entries: Vec<FseEntry>,
}

impl FseEncTable {
    fn from_rle(symbol: u8) -> Self {
        Self {
            accuracy_log: 0,
            table_size: 1,
            first_state: vec![0],
            nonzero_bit_state: vec![0],
            state_map: vec![0],
            entries: vec![FseEntry {
                symbol,
                num_bits: 0,
                baseline: 0,
            }],
        }
    }

    fn from_table(table: FseTable, max_sym: usize) -> Result<Self> {
        let table_size = 1usize << table.accuracy_log;
        let mut first_state = vec![u16::MAX; max_sym + 1];
        let mut nonzero_bit_state = vec![u16::MAX; max_sym + 1];
        let mut state_map = vec![u16::MAX; (max_sym + 1) * table_size];
        for (src_idx, e) in table.entries.iter().enumerate() {
            let sym = usize::from(e.symbol);
            if sym > max_sym {
                return Err(CodecError::Invalid(
                    "Zstd FSE encoder symbol out of range".to_string(),
                ));
            }
            let src_u16 = u16::try_from(src_idx)
                .map_err(|_| CodecError::Invalid("Zstd FSE state exceeds u16".to_string()))?;
            if first_state[sym] == u16::MAX {
                first_state[sym] = src_u16;
            }
            if e.num_bits > 0 && nonzero_bit_state[sym] == u16::MAX {
                nonzero_bit_state[sym] = src_u16;
            }
            let span = 1usize << e.num_bits;
            let base = usize::from(e.baseline);
            let row = sym * table_size;
            for next in base..(base + span) {
                let slot = state_map.get_mut(row + next).ok_or_else(|| {
                    CodecError::Invalid("Zstd FSE encoder table out of range".to_string())
                })?;
                *slot = src_u16;
            }
        }
        Ok(Self {
            accuracy_log: table.accuracy_log,
            table_size,
            first_state,
            nonzero_bit_state,
            state_map,
            entries: table.entries,
        })
    }

    #[inline]
    fn first_state_of(&self, sym: u8) -> Result<usize> {
        if self.accuracy_log == 0 {
            return Ok(0);
        }
        let s = self
            .first_state
            .get(usize::from(sym))
            .copied()
            .filter(|&v| v != u16::MAX)
            .ok_or_else(|| CodecError::Invalid(format!("Zstd FSE missing symbol {sym}")))?;
        Ok(usize::from(s))
    }

    #[inline]
    fn nonzero_bit_state_of(&self, sym: u8) -> Result<usize> {
        if self.accuracy_log == 0 {
            return Ok(0);
        }
        let s = self
            .nonzero_bit_state
            .get(usize::from(sym))
            .copied()
            .filter(|&v| v != u16::MAX)
            .ok_or_else(|| {
                CodecError::Invalid(format!("Zstd FSE symbol {sym} has no nonzero-bit state"))
            })?;
        Ok(usize::from(s))
    }

    #[inline]
    fn prev_state(&self, sym: u8, next_state: usize) -> Result<(usize, u32, u32)> {
        if self.accuracy_log == 0 {
            return Ok((0, 0, 0));
        }
        let idx = usize::from(sym) * self.table_size + next_state;
        let src = self
            .state_map
            .get(idx)
            .copied()
            .filter(|&v| v != u16::MAX)
            .ok_or_else(|| {
                CodecError::Invalid(format!(
                    "Zstd FSE invalid transition sym={sym} next={next_state}"
                ))
            })?;
        let src_usize = usize::from(src);
        let e = self
            .entries
            .get(src_usize)
            .ok_or_else(|| CodecError::Invalid("Zstd FSE entry out of range".to_string()))?;
        let b = u32::try_from(next_state - usize::from(e.baseline))
            .map_err(|_| CodecError::Invalid("Zstd FSE extra bits overflow".to_string()))?;
        Ok((src_usize, u32::from(e.num_bits), b))
    }
}

struct PredefinedSeqTables {
    ll: FseEncTable,
    of: FseEncTable,
    ml: FseEncTable,
}

fn predefined_seq_tables() -> Result<&'static PredefinedSeqTables> {
    static CACHE: OnceLock<Option<PredefinedSeqTables>> = OnceLock::new();
    let opt = CACHE.get_or_init(|| {
        let ll =
            FseEncTable::from_table(FseTable::build(&LL_DEFAULT_NORM, LL_DEFAULT_LOG).ok()?, 35)
                .ok()?;
        let of =
            FseEncTable::from_table(FseTable::build(&OF_DEFAULT_NORM, OF_DEFAULT_LOG).ok()?, 28)
                .ok()?;
        let ml =
            FseEncTable::from_table(FseTable::build(&ML_DEFAULT_NORM, ML_DEFAULT_LOG).ok()?, 52)
                .ok()?;
        Some(PredefinedSeqTables { ll, of, ml })
    });
    opt.as_ref().ok_or_else(|| {
        CodecError::Invalid("failed to initialize predefined Zstd FSE tables".to_string())
    })
}

fn encode_fse_header(norm: &[i16], accuracy_log: u32) -> Vec<u8> {
    let mut bw = ForwardBitWriter::new(32);
    bw.write_bits(accuracy_log - 5, 4);
    let mut remaining: i32 = (1i32 << accuracy_log) + 1;
    let mut threshold: i32 = 1i32 << accuracy_log;
    let mut bit_count: u32 = accuracy_log + 1;
    let mut symbol = 0usize;
    let mut previous_is_zero = false;

    while remaining > 1 && symbol < norm.len() {
        if previous_is_zero {
            let mut zeros = 0usize;
            while symbol + zeros < norm.len() && norm[symbol + zeros] == 0 {
                zeros += 1;
            }
            symbol += zeros;
            while zeros >= 3 {
                bw.write_bits(3, 2);
                zeros -= 3;
            }
            bw.write_bits(zeros as u32, 2);
            if symbol >= norm.len() {
                break;
            }
        }
        let count = i32::from(norm[symbol]);
        let val_to_write = count + 1;
        let max = (2 * threshold - 1) - remaining;
        if val_to_write < max {
            bw.write_bits(val_to_write as u32, bit_count - 1);
        } else if val_to_write < threshold {
            bw.write_bits(val_to_write as u32, bit_count);
        } else {
            bw.write_bits((val_to_write + max) as u32, bit_count);
        }
        remaining -= if count == -1 { 1 } else { count };
        symbol += 1;
        previous_is_zero = count == 0;
        while remaining < threshold && bit_count > 1 {
            if remaining <= 1 {
                break;
            }
            bit_count -= 1;
            threshold >>= 1;
        }
    }
    bw.finish_forward()
}

fn encode_huf_weights_fse(weights: &[u8]) -> Result<Option<Vec<u8>>> {
    if weights.len() < 2 || weights.len() > 255 {
        return Ok(None);
    }
    let mut counts = [0u32; 16];
    let mut max_w = 0usize;
    for &w in weights {
        let wi = usize::from(w);
        if wi > MAX_HUF_MAX_BITS as usize {
            return Ok(None);
        }
        counts[wi] += 1;
        if wi > max_w {
            max_w = wi;
        }
    }
    let active: Vec<usize> = (0..=max_w).filter(|&s| counts[s] > 0).collect();
    if active.len() < 2 {
        return Ok(None);
    }
    let accuracy_log = 5u32;
    let table_size = 1usize << accuracy_log;
    let mut norm = vec![0i16; max_w + 1];
    let mut allocated = active.len();
    for &s in &active {
        norm[s] = 1;
    }
    let rem = table_size - allocated;
    let total_w = weights.len() as u64;
    for &s in &active {
        let add = ((u64::from(counts[s]) * (rem as u64)) / total_w) as usize;
        norm[s] += add as i16;
        allocated += add;
    }
    while allocated < table_size {
        let mut best_s = active[0];
        let mut best_diff = i128::MIN;
        for &s in &active {
            let target = i128::from(counts[s]) * (table_size as i128);
            let cur = i128::from(norm[s]) * i128::from(total_w);
            let diff = target - cur;
            if diff > best_diff {
                best_diff = diff;
                best_s = s;
            }
        }
        norm[best_s] += 1;
        allocated += 1;
    }

    let hdr = encode_fse_header(&norm, accuracy_log);
    let table = FseTable::build(&norm, accuracy_log)?;
    let enc = FseEncTable::from_table(table, max_w)?;

    let mut bw = ForwardBitWriter::new(weights.len());
    let n = weights.len();
    let (mut state1, mut state2, pairs) = if n % 2 == 0 {
        (
            enc.nonzero_bit_state_of(weights[n - 2])?,
            enc.first_state_of(weights[n - 1])?,
            n / 2,
        )
    } else {
        let s1 = enc.first_state_of(weights[n - 1])?;
        let s2 = enc.nonzero_bit_state_of(weights[n - 2])?;
        let (ns1, nb1, b1) = enc.prev_state(weights[n - 3], s1)?;
        bw.write_bits(b1, nb1);
        (ns1, s2, (n - 1) / 2)
    };
    for j in (0..(pairs - 1)).rev() {
        let (ns2, nb2, b2) = enc.prev_state(weights[2 * j + 1], state2)?;
        bw.write_bits(b2, nb2);
        state2 = ns2;
        let (ns1, nb1, b1) = enc.prev_state(weights[2 * j], state1)?;
        bw.write_bits(b1, nb1);
        state1 = ns1;
    }
    bw.write_bits(state2 as u32, accuracy_log);
    bw.write_bits(state1 as u32, accuracy_log);
    let stream = bw.finish_backward();
    let comp_size = hdr.len() + stream.len();
    if comp_size >= 128 {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(1 + comp_size);
    out.push(comp_size as u8);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&stream);
    Ok(Some(out))
}

fn merge_sorted_items(
    singletons: &[(u64, u16)],
    packages: &[(u64, u16)],
    merged: &mut Vec<(u64, u16)>,
) {
    merged.clear();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < singletons.len() && j < packages.len() {
        if singletons[i].0 <= packages[j].0 {
            merged.push(singletons[i]);
            i += 1;
        } else {
            merged.push(packages[j]);
            j += 1;
        }
    }
    merged.extend_from_slice(&singletons[i..]);
    merged.extend_from_slice(&packages[j..]);
}

fn build_huf_code_lengths(counts: &[u32; 256]) -> Result<Option<(u32, u8, [u8; 256])>> {
    let mut active: Vec<(u8, u64)> = counts
        .iter()
        .enumerate()
        .filter_map(|(sym, &cnt)| (cnt > 0).then_some((sym as u8, u64::from(cnt))))
        .collect();
    let n = active.len();
    if n <= 1 {
        return Ok(None);
    }
    active.sort_unstable_by_key(|&(sym, freq)| (freq, sym));
    let singletons: Vec<(u64, u16)> = active
        .iter()
        .enumerate()
        .map(|(idx, &(_, freq))| (freq, idx as u16))
        .collect();

    let mut arena: Vec<(u16, u16)> = Vec::new();
    let mut packages: Vec<(u64, u16)> = Vec::new();
    let mut merged: Vec<(u64, u16)> = Vec::with_capacity(n * 2);

    for _ in 0..(MAX_HUF_MAX_BITS - 1) {
        merge_sorted_items(&singletons, &packages, &mut merged);
        packages.clear();
        for pair in merged.chunks_exact(2) {
            let pkg_id = u16::try_from(n + arena.len())
                .map_err(|_| CodecError::Invalid("Huffman package-merge overflow".to_string()))?;
            arena.push((pair[0].1, pair[1].1));
            packages.push((pair[0].0.saturating_add(pair[1].0), pkg_id));
        }
    }
    merge_sorted_items(&singletons, &packages, &mut merged);

    let take_count = 2 * n - 2;
    let mut lens = [0u8; 256];
    let mut stack: Vec<u16> = Vec::with_capacity(64);
    for &(_, id) in merged.iter().take(take_count) {
        stack.push(id);
        while let Some(node) = stack.pop() {
            let idx = usize::from(node);
            if idx < n {
                let sym = usize::from(active[idx].0);
                lens[sym] = lens[sym].saturating_add(1);
            } else {
                let (left, right) = *arena.get(idx - n).ok_or_else(|| {
                    CodecError::Invalid("Huffman package-merge arena out of bounds".to_string())
                })?;
                stack.push(left);
                stack.push(right);
            }
        }
    }

    let mut max_bits = 0u32;
    let mut max_sym = 0u8;
    for (sym, &len) in lens.iter().enumerate() {
        if len > 0 {
            max_bits = max_bits.max(u32::from(len));
            max_sym = sym as u8;
        }
    }
    if max_bits == 0 || max_bits > MAX_HUF_MAX_BITS {
        return Err(CodecError::Invalid(
            "invalid Zstd Huffman code length computed".to_string(),
        ));
    }
    Ok(Some((max_bits, max_sym, lens)))
}

fn encode_huf_1stream(slice: &[u8], codes: &[(u32, u8); 256]) -> Vec<u8> {
    let mut bw = ForwardBitWriter::new(slice.len());
    for &b in slice.iter().rev() {
        let (code, nb) = codes[usize::from(b)];
        bw.write_bits(code, u32::from(nb));
    }
    bw.finish_backward()
}

fn encode_huf_literals(literals: &[u8], raw_section_len: usize) -> Result<Option<Vec<u8>>> {
    if literals.len() < 16 {
        return Ok(None);
    }
    let mut counts = [0u32; 256];
    for &b in literals {
        counts[usize::from(b)] += 1;
    }
    let Some((max_bits, max_sym, lens)) = build_huf_code_lengths(&counts)? else {
        return Ok(None);
    };

    let max_sym_usize = usize::from(max_sym);
    let mut weights = vec![0u8; max_sym_usize + 1];
    let mut rank_counts = [0usize; 16];
    for sym in 0..=max_sym_usize {
        if lens[sym] > 0 {
            let w = (max_bits as u8) + 1 - lens[sym];
            weights[sym] = w;
            rank_counts[usize::from(w)] += 1;
        }
    }

    let mut rank_start = [0usize; 16];
    let mut cur = 0usize;
    for w in 1..=(max_bits as usize) {
        rank_start[w] = cur >> (w - 1);
        cur += rank_counts[w] << (w - 1);
    }

    let mut codes = [(0u32, 0u8); 256];
    for (sym, &w) in weights.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let wu = usize::from(w);
        let code = rank_start[wu] as u32;
        rank_start[wu] += 1;
        codes[sym] = (code, (max_bits as u8) + 1 - w);
    }

    let omitted_weights = &weights[..max_sym_usize];
    let mut tree_desc: Option<Vec<u8>> = None;
    if max_sym_usize <= 128 {
        let mut direct = Vec::with_capacity(1 + max_sym_usize.div_ceil(2));
        direct.push((127 + max_sym_usize) as u8);
        for i in (0..max_sym_usize).step_by(2) {
            let hi = omitted_weights[i];
            let lo = omitted_weights.get(i + 1).copied().unwrap_or(0);
            direct.push((hi << 4) | lo);
        }
        tree_desc = Some(direct);
    }
    if max_sym_usize > 128 || max_sym_usize > 16 {
        if let Some(fse_desc) = encode_huf_weights_fse(omitted_weights)? {
            let replace = tree_desc
                .as_ref()
                .is_none_or(|cur_desc| fse_desc.len() < cur_desc.len());
            if replace {
                tree_desc = Some(fse_desc);
            }
        }
    }
    let Some(tree_desc) = tree_desc else {
        return Ok(None);
    };

    let regen = literals.len();
    if regen < 1024 {
        let stream = encode_huf_1stream(literals, &codes);
        let comp_size = tree_desc.len() + stream.len();
        if comp_size >= 1024 || 3 + comp_size >= raw_section_len {
            return Ok(None);
        }
        let hdr = 2u32 | ((regen as u32) << 4) | ((comp_size as u32) << 14);
        let mut out = Vec::with_capacity(3 + comp_size);
        out.extend_from_slice(&hdr.to_le_bytes()[..3]);
        out.extend_from_slice(&tree_desc);
        out.extend_from_slice(&stream);
        return Ok(Some(out));
    }

    let part_len = regen.div_ceil(4);
    let tail_start = part_len * 3;
    let s0 = encode_huf_1stream(&literals[..part_len], &codes);
    let s1 = encode_huf_1stream(&literals[part_len..part_len * 2], &codes);
    let s2 = encode_huf_1stream(&literals[part_len * 2..tail_start], &codes);
    let s3 = encode_huf_1stream(&literals[tail_start..], &codes);
    let (Ok(l0), Ok(l1), Ok(l2)) = (
        u16::try_from(s0.len()),
        u16::try_from(s1.len()),
        u16::try_from(s2.len()),
    ) else {
        return Ok(None);
    };
    let comp_size = tree_desc.len() + 6 + s0.len() + s1.len() + s2.len() + s3.len();
    let hdr_len = if regen < 16384 && comp_size < 16384 {
        4usize
    } else {
        5usize
    };
    if hdr_len + comp_size >= raw_section_len {
        return Ok(None);
    }

    let mut out = Vec::with_capacity(hdr_len + comp_size);
    if hdr_len == 4 {
        let hdr = 2u32 | (2u32 << 2) | ((regen as u32) << 4) | ((comp_size as u32) << 18);
        out.extend_from_slice(&hdr.to_le_bytes());
    } else {
        let hdr = 2u64 | (3u64 << 2) | ((regen as u64) << 4) | ((comp_size as u64) << 22);
        out.extend_from_slice(&hdr.to_le_bytes()[..5]);
    }
    out.extend_from_slice(&tree_desc);
    out.extend_from_slice(&l0.to_le_bytes());
    out.extend_from_slice(&l1.to_le_bytes());
    out.extend_from_slice(&l2.to_le_bytes());
    out.extend_from_slice(&s0);
    out.extend_from_slice(&s1);
    out.extend_from_slice(&s2);
    out.extend_from_slice(&s3);
    Ok(Some(out))
}

fn push_raw_or_rle_lit_header(out: &mut Vec<u8>, lit_type: u8, regen: usize) {
    let lt = u32::from(lit_type);
    if regen < 32 {
        out.push(((regen as u8) << 3) | lit_type);
    } else if regen < 4096 {
        let v = ((regen as u16) << 4) | (1u16 << 2) | u16::from(lit_type);
        out.extend_from_slice(&v.to_le_bytes());
    } else {
        let v = ((regen as u32) << 4) | (3u32 << 2) | lt;
        out.extend_from_slice(&v.to_le_bytes()[..3]);
    }
}

fn encode_literals_section(literals: &[u8]) -> Result<Vec<u8>> {
    if literals.is_empty() {
        return Ok(vec![0x00]);
    }
    let first = literals[0];
    if literals.len() > 1 && literals.iter().all(|&b| b == first) {
        let mut out = Vec::with_capacity(4);
        push_raw_or_rle_lit_header(&mut out, 1, literals.len());
        out.push(first);
        return Ok(out);
    }

    let raw_hdr_len = if literals.len() < 32 {
        1usize
    } else if literals.len() < 4096 {
        2usize
    } else {
        3usize
    };
    let raw_total = raw_hdr_len + literals.len();
    if let Some(huf) = encode_huf_literals(literals, raw_total)? {
        return Ok(huf);
    }
    let mut out = Vec::with_capacity(raw_total);
    push_raw_or_rle_lit_header(&mut out, 0, literals.len());
    out.extend_from_slice(literals);
    Ok(out)
}

struct Sequence {
    ll: usize,
    ml: usize,
    of_val: usize,
}

#[derive(Clone, Copy)]
struct EncodedSeq {
    ll_code: u8,
    ll_extra: u32,
    ll_bits: u32,
    of_code: u8,
    of_extra: u32,
    of_bits: u32,
    ml_code: u8,
    ml_extra: u32,
    ml_bits: u32,
}

fn encode_ll(ll: usize) -> (u8, u32, u32) {
    if ll < 16 {
        return (ll as u8, 0, 0);
    }
    let idx = match LL_BASE.binary_search(&(ll as u32)) {
        Ok(i) => i,
        Err(i) => i - 1,
    };
    let extra = (ll as u32) - LL_BASE[idx];
    (idx as u8, extra, u32::from(LL_BITS[idx]))
}

fn encode_ml(ml: usize) -> (u8, u32, u32) {
    if ml <= 34 {
        return ((ml - 3) as u8, 0, 0);
    }
    let idx = match ML_BASE.binary_search(&(ml as u32)) {
        Ok(i) => i,
        Err(i) => i - 1,
    };
    let extra = (ml as u32) - ML_BASE[idx];
    (idx as u8, extra, u32::from(ML_BITS[idx]))
}

#[inline]
fn encode_offset_with_rep(actual_offset: usize, ll: usize, rep: &mut [usize; 3]) -> usize {
    if ll > 0 {
        if actual_offset == rep[0] {
            1
        } else if actual_offset == rep[1] {
            rep.swap(0, 1);
            2
        } else if actual_offset == rep[2] {
            rep.rotate_right(1);
            3
        } else {
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = actual_offset;
            actual_offset + 3
        }
    } else if actual_offset == rep[1] {
        rep.swap(0, 1);
        1
    } else if actual_offset == rep[2] {
        rep.rotate_right(1);
        2
    } else if rep[0] > 1 && actual_offset == rep[0] - 1 {
        let off = rep[0] - 1;
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = off;
        3
    } else {
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = actual_offset;
        actual_offset + 3
    }
}

fn encode_sequences_section(sequences: &[Sequence], out: &mut Vec<u8>) -> Result<()> {
    let count = sequences.len();
    if count == 0 {
        out.push(0);
        return Ok(());
    }
    if count < 128 {
        out.push(count as u8);
    } else if count < 0x7f00 {
        out.push((128 + (count >> 8)) as u8);
        out.push((count & 0xff) as u8);
    } else {
        let v = count - 0x7f00;
        out.push(255);
        out.push((v & 0xff) as u8);
        out.push((v >> 8) as u8);
    }

    let mut enc = Vec::with_capacity(count);
    for seq in sequences {
        let (ll_code, ll_extra, ll_bits) = encode_ll(seq.ll);
        let (ml_code, ml_extra, ml_bits) = encode_ml(seq.ml);
        let of_code = (usize::BITS - 1 - seq.of_val.leading_zeros()) as u8;
        let of_extra = (seq.of_val - (1usize << of_code)) as u32;
        enc.push(EncodedSeq {
            ll_code,
            ll_extra,
            ll_bits,
            of_code,
            of_extra,
            of_bits: u32::from(of_code),
            ml_code,
            ml_extra,
            ml_bits,
        });
    }

    let ll0 = enc[0].ll_code;
    let of0 = enc[0].of_code;
    let ml0 = enc[0].ml_code;
    let ll_rle = count >= 2 && enc.iter().all(|s| s.ll_code == ll0);
    let of_rle = count >= 2 && enc.iter().all(|s| s.of_code == of0);
    let ml_rle = count >= 2 && enc.iter().all(|s| s.ml_code == ml0);

    let ll_mode = u8::from(ll_rle);
    let of_mode = u8::from(of_rle);
    let ml_mode = u8::from(ml_rle);
    out.push((ll_mode << 6) | (of_mode << 4) | (ml_mode << 2));
    if ll_rle {
        out.push(ll0);
    }
    if of_rle {
        out.push(of0);
    }
    if ml_rle {
        out.push(ml0);
    }

    let predef = predefined_seq_tables()?;
    let ll_rle_tab = ll_rle.then(|| FseEncTable::from_rle(ll0));
    let of_rle_tab = of_rle.then(|| FseEncTable::from_rle(of0));
    let ml_rle_tab = ml_rle.then(|| FseEncTable::from_rle(ml0));
    let ll_tab = ll_rle_tab.as_ref().unwrap_or(&predef.ll);
    let of_tab = of_rle_tab.as_ref().unwrap_or(&predef.of);
    let ml_tab = ml_rle_tab.as_ref().unwrap_or(&predef.ml);

    let last = &enc[count - 1];
    let mut ll_state = ll_tab.first_state_of(last.ll_code)?;
    let mut of_state = of_tab.first_state_of(last.of_code)?;
    let mut ml_state = ml_tab.first_state_of(last.ml_code)?;

    let mut bw = ForwardBitWriter::new(count * 4 + 8);
    bw.write_bits(last.ll_extra, last.ll_bits);
    bw.write_bits(last.ml_extra, last.ml_bits);
    bw.write_bits(last.of_extra, last.of_bits);

    for seq in enc[..count - 1].iter().rev() {
        let (n_ll, ll_nb, ll_b) = ll_tab.prev_state(seq.ll_code, ll_state)?;
        let (n_ml, ml_nb, ml_b) = ml_tab.prev_state(seq.ml_code, ml_state)?;
        let (n_of, of_nb, of_b) = of_tab.prev_state(seq.of_code, of_state)?;
        ll_state = n_ll;
        ml_state = n_ml;
        of_state = n_of;
        bw.write_bits(of_b, of_nb);
        bw.write_bits(ml_b, ml_nb);
        bw.write_bits(ll_b, ll_nb);
        bw.write_bits(seq.ll_extra, seq.ll_bits);
        bw.write_bits(seq.ml_extra, seq.ml_bits);
        bw.write_bits(seq.of_extra, seq.of_bits);
    }

    bw.write_bits(ml_state as u32, ml_tab.accuracy_log);
    bw.write_bits(of_state as u32, of_tab.accuracy_log);
    bw.write_bits(ll_state as u32, ll_tab.accuracy_log);
    let stream = bw.finish_backward();
    out.extend_from_slice(&stream);
    Ok(())
}

const HASH_BITS: u32 = 15;
const HASH_SIZE: usize = 1usize << HASH_BITS;

#[inline]
fn hash4(data: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    ((v.wrapping_mul(0x9E37_79B1)) >> (32 - HASH_BITS)) as usize
}

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= limit {
        let va = u64::from_le_bytes([
            a[i],
            a[i + 1],
            a[i + 2],
            a[i + 3],
            a[i + 4],
            a[i + 5],
            a[i + 6],
            a[i + 7],
        ]);
        let vb = u64::from_le_bytes([
            b[i],
            b[i + 1],
            b[i + 2],
            b[i + 3],
            b[i + 4],
            b[i + 5],
            b[i + 6],
            b[i + 7],
        ]);
        let diff = va ^ vb;
        if diff != 0 {
            return i + (diff.trailing_zeros() as usize) / 8;
        }
        i += 8;
    }
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

#[derive(Clone, Copy)]
struct Match {
    offset: usize,
    len: usize,
    score: i64,
    is_rep: bool,
}

fn find_best_match(
    chunk: &[u8],
    pos: usize,
    lit_len: usize,
    rep: &[usize; 3],
    head: &[u32],
    prev: &[u32],
    chain_depth: usize,
) -> Option<Match> {
    if pos + 3 > chunk.len() {
        return None;
    }
    let mut best: Option<Match> = None;

    let rep_cands = if lit_len > 0 {
        [rep[0], rep[1], rep[2]]
    } else {
        [rep[1], rep[2], rep[0].saturating_sub(1)]
    };
    for r in rep_cands {
        if r == 0 || r > pos {
            continue;
        }
        let src = pos - r;
        if chunk[src..src + 3] == chunk[pos..pos + 3] {
            let ml = 3 + common_prefix_len(&chunk[src + 3..], &chunk[pos + 3..]);
            let score = (ml as i64) * 8 + 12;
            let replace = best.is_none_or(|b| score > b.score || (score == b.score && ml > b.len));
            if replace {
                best = Some(Match {
                    offset: r,
                    len: ml,
                    score,
                    is_rep: true,
                });
            }
        }
    }

    if pos + 4 <= chunk.len() {
        let mut cand = head[hash4(chunk, pos)];
        let mut steps = 0usize;
        while cand != u32::MAX && steps < chain_depth {
            let c = cand as usize;
            if c < pos {
                if chunk[c..c + 4] == chunk[pos..pos + 4] {
                    let ml = 4 + common_prefix_len(&chunk[c + 4..], &chunk[pos + 4..]);
                    let off = pos - c;
                    let of_bits = i64::from(usize::BITS - (off + 3).leading_zeros());
                    let score = (ml as i64) * 8 - of_bits;
                    let replace =
                        best.is_none_or(|b| score > b.score || (score == b.score && ml > b.len));
                    if replace {
                        best = Some(Match {
                            offset: off,
                            len: ml,
                            score,
                            is_rep: false,
                        });
                    }
                    if ml >= 128 {
                        break;
                    }
                }
                cand = if chain_depth > 1 { prev[c] } else { u32::MAX };
                steps += 1;
            } else {
                break;
            }
        }
    }
    best
}

#[inline]
fn insert_hash(chunk: &[u8], pos: usize, head: &mut [u32], prev: &mut [u32], use_chain: bool) {
    if pos + 4 <= chunk.len() {
        let h = hash4(chunk, pos);
        if use_chain {
            prev[pos] = head[h];
        }
        head[h] = pos as u32;
    }
}

fn find_sequences(chunk: &[u8], eff_level: i32, rep: &mut [usize; 3]) -> (Vec<u8>, Vec<Sequence>) {
    let mut literals = Vec::with_capacity(chunk.len());
    let mut sequences = Vec::new();
    if chunk.len() < 4 {
        literals.extend_from_slice(chunk);
        return (literals, sequences);
    }

    let step = if eff_level < 0 { 2usize } else { 1usize };
    let chain_depth = match eff_level {
        ..=1 => 1usize,
        2 => 4,
        3 => 8,
        4 => 16,
        5..=6 => 32,
        7..=9 => 64,
        _ => 128,
    };
    let use_chain = chain_depth > 1;
    let use_lazy = eff_level >= 2;

    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut prev = if use_chain {
        vec![u32::MAX; chunk.len()]
    } else {
        Vec::new()
    };

    let mut anchor = 0usize;
    let mut pos = 0usize;

    while pos + 3 <= chunk.len() {
        let lit_len = pos - anchor;
        let cur = find_best_match(chunk, pos, lit_len, rep, &head, &prev, chain_depth);
        insert_hash(chunk, pos, &mut head, &mut prev, use_chain);

        let Some(mut chosen) = cur else {
            pos += step;
            continue;
        };

        if use_lazy && chosen.len < 64 && pos + 4 <= chunk.len() {
            let next_pos = pos + 1;
            if let Some(next_m) =
                find_best_match(chunk, next_pos, lit_len + 1, rep, &head, &prev, chain_depth)
            {
                let better = next_m.score >= chosen.score + 12
                    || (next_m.is_rep && !chosen.is_rep && next_m.len >= chosen.len);
                if better {
                    insert_hash(chunk, next_pos, &mut head, &mut prev, use_chain);
                    pos = next_pos;
                    chosen = next_m;
                }
            }
        }

        let ll = pos - anchor;
        literals.extend_from_slice(&chunk[anchor..pos]);
        let of_val = encode_offset_with_rep(chosen.offset, ll, rep);
        sequences.push(Sequence {
            ll,
            ml: chosen.len,
            of_val,
        });

        let end = pos + chosen.len;
        let insert_limit = if use_chain {
            end.min(pos + 64)
        } else {
            (pos + 2).min(end)
        };
        for p in (pos + 1)..insert_limit {
            insert_hash(chunk, p, &mut head, &mut prev, use_chain);
        }
        anchor = end;
        pos = end;
    }

    literals.extend_from_slice(&chunk[anchor..]);
    (literals, sequences)
}

fn compress_block(chunk: &[u8], eff_level: i32, rep: &mut [usize; 3]) -> Result<Option<Vec<u8>>> {
    let (literals, sequences) = find_sequences(chunk, eff_level, rep);
    let mut block = encode_literals_section(&literals)?;
    encode_sequences_section(&sequences, &mut block)?;
    if block.len() < chunk.len() && block.len() <= MAX_BLOCK_SIZE {
        Ok(Some(block))
    } else {
        Ok(None)
    }
}

/// Encode bytes into a valid RFC 8878 Zstandard frame at the default compression level (3)
/// with optional XXH64 content checksum. Readable by `libzstd`, `numcodecs`, and `zarr-python`.
pub fn compress(input: &[u8], checksum: bool) -> Result<Vec<u8>> {
    compress_with_level(input, 3, checksum)
}

/// Encode bytes into a valid RFC 8878 Zstandard frame with the requested compression level
/// and optional XXH64 content checksum. Readable by `libzstd`, `numcodecs`, and `zarr-python`.
pub fn compress_with_level(input: &[u8], level: i32, checksum: bool) -> Result<Vec<u8>> {
    let eff_level = if level == 0 { 3 } else { level };
    let mut out = Vec::with_capacity(input.len().min(MAX_BLOCK_SIZE) + 24);
    out.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
    let single_segment_flag = 0x20u8;
    let checksum_flag = if checksum { 0x04u8 } else { 0u8 };
    let (fcs_flag, fcs_bytes) = if input.len() < 256 {
        (0u8, 1usize)
    } else if u16::try_from(input.len() - 256).is_ok() {
        (1u8, 2usize)
    } else if u32::try_from(input.len()).is_ok() {
        (2u8, 4usize)
    } else {
        (3u8, 8usize)
    };
    let fhd = (fcs_flag << 6) | single_segment_flag | checksum_flag;
    out.push(fhd);
    match fcs_bytes {
        1 => out.push(input.len() as u8),
        2 => out.extend_from_slice(&((input.len() - 256) as u16).to_le_bytes()),
        4 => out.extend_from_slice(&(input.len() as u32).to_le_bytes()),
        _ => out.extend_from_slice(&(input.len() as u64).to_le_bytes()),
    }

    if input.is_empty() {
        let hdr = 1u32;
        out.extend_from_slice(&hdr.to_le_bytes()[..3]);
    } else {
        let mut frame_rep = [1usize, 4, 8];
        let mut offset = 0usize;
        while offset < input.len() {
            let chunk_len = (input.len() - offset).min(MAX_BLOCK_SIZE);
            let chunk = &input[offset..offset + chunk_len];
            let last = u32::from(offset + chunk_len == input.len());
            let first = chunk[0];
            if chunk.len() > 1 && chunk.iter().all(|&b| b == first) {
                let hdr = last | (1u32 << 1) | ((chunk_len as u32) << 3);
                out.extend_from_slice(&hdr.to_le_bytes()[..3]);
                out.push(first);
            } else {
                let mut block_rep = frame_rep;
                if let Some(compressed) = compress_block(chunk, eff_level, &mut block_rep)? {
                    let hdr = last | (2u32 << 1) | ((compressed.len() as u32) << 3);
                    out.extend_from_slice(&hdr.to_le_bytes()[..3]);
                    out.extend_from_slice(&compressed);
                    frame_rep = block_rep;
                } else {
                    let hdr = last | ((chunk_len as u32) << 3);
                    out.extend_from_slice(&hdr.to_le_bytes()[..3]);
                    out.extend_from_slice(chunk);
                }
            }
            offset += chunk_len;
        }
    }

    if checksum {
        let digest = xxh64(input, 0) as u32;
        out.extend_from_slice(&digest.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            out.push((state >> 24) as u8);
        }
        out
    }

    #[test]
    fn rejects_truncated_sequence_fse_update_bits() {
        let frame: [u8; 22] = [
            0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x0a, 0x20, 0x00, 0x00, b'A', b'B', b'C', b'D', 0x35,
            0x00, 0x00, 0x00, 0x02, 0x14, 0x00, 0x00, 0x40,
        ];
        let err = decompress(&frame, 64).unwrap_err();
        assert!(matches!(err, CodecError::Invalid(_)), "{err:?}");
    }

    #[test]
    fn rejects_trailing_unconsumed_sequence_bits() {
        // Exact 6-bit sequence stream succeeds; 7-bit stream leaves 1 trailing bit and must fail.
        let valid: [u8; 22] = [
            0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x07, 0x20, 0x00, 0x00, b'A', b'B', b'C', b'D', 0x35,
            0x00, 0x00, 0x00, 0x01, 0x14, 0x00, 0x00, 0x40,
        ];
        assert_eq!(decompress(&valid, 64).unwrap(), b"ABCDABC");

        let mut trailing = valid;
        trailing[21] = 0x80;
        let err = decompress(&trailing, 64).unwrap_err();
        assert!(matches!(err, CodecError::Invalid(_)), "{err:?}");
    }

    #[test]
    fn roundtrip_edge_and_scientific_payloads_with_levels_and_checksums() {
        let tiny_cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![42],
            vec![7, 7, 7],
            b"hello world".to_vec(),
            (0..15u8).collect(),
            vec![0x5a; 4096],
        ];
        for payload in &tiny_cases {
            for &checksum in &[false, true] {
                for &level in &[-1, 0, 1, 3, 6, 9] {
                    let enc = compress_with_level(payload, level, checksum).unwrap();
                    let dec = decompress(&enc, payload.len().max(16)).unwrap();
                    assert_eq!(&dec, payload);
                }
            }
        }

        // Periodic text/pattern (> 1024 B literals + matches + repeat offsets)
        let periodic: Vec<u8> = b"temperature_2m=288.15;pressure=101325;"
            .iter()
            .copied()
            .cycle()
            .take(8192)
            .collect();
        let comp_periodic = compress(&periodic, true).unwrap();
        assert!(comp_periodic.len() * 5 < periodic.len());
        assert_eq!(
            decompress(&comp_periodic, periodic.len()).unwrap(),
            periodic
        );

        // Smooth/periodic 64x64 f32 (both raw and byte-shuffled < 0.50x ratio)
        let mut f32_bytes = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64 {
            for x in 0..64 {
                let v = ((x * 4 + y) % 256) as f32 * 0.25 + 273.15;
                f32_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let comp_f32_raw = compress_with_level(&f32_bytes, 3, true).unwrap();
        assert!(
            comp_f32_raw.len() * 2 < f32_bytes.len(),
            "expected < 0.50x ratio on smooth/periodic f32, got {} / {}",
            comp_f32_raw.len(),
            f32_bytes.len()
        );
        assert_eq!(
            decompress(&comp_f32_raw, f32_bytes.len()).unwrap(),
            f32_bytes
        );

        let mut shuffled = vec![0u8; f32_bytes.len()];
        crate::shuffle::shuffle_into(&f32_bytes, 4, &mut shuffled);
        let comp_shuffled = compress_with_level(&shuffled, 3, true).unwrap();
        assert!(
            comp_shuffled.len() * 2 < shuffled.len(),
            "expected < 0.50x ratio on shuffled f32, got {} / {}",
            comp_shuffled.len(),
            shuffled.len()
        );
        assert_eq!(
            decompress(&comp_shuffled, shuffled.len()).unwrap(),
            shuffled
        );

        // Continuous trig 64x64 f32 with byte shuffle (matches libzstd ~0.68x)
        let mut trig_bytes = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64 {
            for x in 0..64 {
                let v = (f32::sin(x as f32 * 0.1) * f32::cos(y as f32 * 0.1) * 100.0) + 273.15;
                trig_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut trig_shuffled = vec![0u8; trig_bytes.len()];
        crate::shuffle::shuffle_into(&trig_bytes, 4, &mut trig_shuffled);
        let comp_trig = compress_with_level(&trig_shuffled, 3, true).unwrap();
        assert!(
            comp_trig.len() * 4 < trig_shuffled.len() * 3,
            "expected < 0.75x on shuffled trig f32, got {} / {}",
            comp_trig.len(),
            trig_shuffled.len()
        );
        assert_eq!(
            decompress(&comp_trig, trig_shuffled.len()).unwrap(),
            trig_shuffled
        );

        // High-byte-value Huffman weights (> 128) via skewed distribution over 0..=255
        let mut skewed = Vec::with_capacity(4096);
        for i in 0..4096usize {
            if i % 5 == 0 {
                skewed.push((128 + (i % 128)) as u8);
            } else {
                skewed.push((200 + (i % 4)) as u8);
            }
        }
        let comp_skewed = compress_with_level(&skewed, 6, true).unwrap();
        assert!(comp_skewed.len() < skewed.len());
        assert_eq!(decompress(&comp_skewed, skewed.len()).unwrap(), skewed);

        // Incompressible random payload: bounded <= raw + 16 B
        let random = pseudo_random(32 * 1024, 0x1234_5678_9abc_def0);
        for &checksum in &[false, true] {
            let comp_rand = compress(&random, checksum).unwrap();
            assert!(
                comp_rand.len() <= random.len() + 16,
                "incompressible overhead too high: {} vs {}",
                comp_rand.len(),
                random.len()
            );
            assert_eq!(decompress(&comp_rand, random.len()).unwrap(), random);
        }

        // Multi-block (> 256 KiB) mixed periodic + random payload across 3 blocks
        let mut multi = Vec::with_capacity(300 * 1024);
        multi.extend(
            b"lat=12.5,lon=110.25,sst=29.8;"
                .iter()
                .copied()
                .cycle()
                .take(140 * 1024),
        );
        multi.extend(pseudo_random(80 * 1024, 0xdead_beef_cafe_babe));
        multi.resize(300 * 1024, 0x3f);
        for &checksum in &[false, true] {
            let comp_multi = compress_with_level(&multi, 3, checksum).unwrap();
            assert!(comp_multi.len() < multi.len());
            assert_eq!(decompress(&comp_multi, multi.len()).unwrap(), multi);
        }
    }
}
