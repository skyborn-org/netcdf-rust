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

/// Encode bytes into a valid RFC 8878 Zstandard frame using raw/RLE blocks
/// and optional XXH64 content checksum. Readable by `libzstd`, `numcodecs`, and `zarr-python`.
pub fn compress(input: &[u8], checksum: bool) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() + 24);
    out.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
    let single_segment_flag = 0x20u8;
    let checksum_flag = if checksum { 0x04u8 } else { 0u8 };
    let (fcs_flag, fcs_bytes) = if input.len() < 256 {
        (0u8, 1usize)
    } else if input.len() <= u16::MAX as usize + 256 {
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
        // Empty last raw block
        let hdr = 1u32;
        out.extend_from_slice(&hdr.to_le_bytes()[..3]);
    } else {
        let mut offset = 0usize;
        while offset < input.len() {
            let chunk_len = (input.len() - offset).min(MAX_BLOCK_SIZE);
            let chunk = &input[offset..offset + chunk_len];
            let last = u32::from(offset + chunk_len == input.len());
            let first = chunk[0];
            if chunk.len() > 4 && chunk.iter().all(|&b| b == first) {
                let hdr = last | (1u32 << 1) | ((chunk_len as u32) << 3);
                out.extend_from_slice(&hdr.to_le_bytes()[..3]);
                out.push(first);
            } else {
                let hdr = last | ((chunk_len as u32) << 3);
                out.extend_from_slice(&hdr.to_le_bytes()[..3]);
                out.extend_from_slice(chunk);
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
}
