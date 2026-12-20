//! Pure-Rust BZip2 (HDF5 filter ID 307) decoder and encoder.
//!
//! Implements the complete BZip2 stream format (`BZh[1-9]`, block magic
//! `0x314159265359`, CRC32, BWT, MTF, `RUNA`/`RUNB` zero-run coding, multi-group
//! canonical Huffman coding, RLE1, and stream trailer `0x177245385090` with
//! combined CRC32). Zero `unsafe` and zero external dependencies.

use crate::codec::{CodecError, CodecResult, MsbBitReader, MsbBitWriter};

const BZ_BLOCK_MAGIC: u64 = 0x3141_5926_5359;
const BZ_STREAM_END_MAGIC: u64 = 0x1772_4538_5090;
const BZ_GROUP_SIZE: usize = 50;
const BZ_MAX_ALPHA_SIZE: usize = 258;
const BZ_MAX_CODE_LEN_DECODE: u8 = 20;
const BZ_MAX_CODE_LEN_ENCODE: u8 = 17;
const BZ_RUNA: u16 = 0;
const BZ_RUNB: u16 = 1;
const BZ_MAX_GROUPS: usize = 6;
const BZ_BLOCK_UNIT: usize = 100_000;

/// Non-reflected MSB-first CRC32 lookup table (polynomial `0x04c11db7`).
const fn build_bz2_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04c1_1db7;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static BZ2_CRC_TABLE: [u32; 256] = build_bz2_crc_table();

#[inline]
fn crc_update(crc: u32, byte: u8) -> u32 {
    let idx = (((crc >> 24) as u8) ^ byte) as usize;
    (crc << 8) ^ BZ2_CRC_TABLE[idx]
}

struct HuffDecodeTable {
    min_len: u8,
    max_len: u8,
    limit: [i32; 22],
    base: [i32; 22],
    perm: Vec<u16>,
}

impl HuffDecodeTable {
    fn from_lengths(lengths: &[u8]) -> CodecResult<Self> {
        let mut min_len = BZ_MAX_CODE_LEN_DECODE;
        let mut max_len = 0u8;
        for &len in lengths {
            if len == 0 || len > BZ_MAX_CODE_LEN_DECODE {
                return Err(CodecError::Invalid(format!(
                    "bzip2: invalid Huffman code length {len}"
                )));
            }
            min_len = min_len.min(len);
            max_len = max_len.max(len);
        }

        let mut perm = Vec::with_capacity(lengths.len());
        for len in min_len..=max_len {
            for (sym, &l) in lengths.iter().enumerate() {
                if l == len {
                    perm.push(sym as u16);
                }
            }
        }

        let mut base = [0i32; 22];
        let mut limit = [0i32; 22];
        let mut count = [0i32; 22];
        for &len in lengths {
            count[usize::from(len) + 1] += 1;
        }
        for i in 1..22 {
            count[i] += count[i - 1];
        }
        let mut vec_val = 0i32;
        for i in usize::from(min_len)..=usize::from(max_len) {
            vec_val += count[i + 1] - count[i];
            limit[i] = vec_val - 1;
            vec_val <<= 1;
        }
        for i in (usize::from(min_len) + 1)..=usize::from(max_len) {
            base[i] = ((limit[i - 1] + 1) << 1) - count[i];
        }

        Ok(Self {
            min_len,
            max_len,
            limit,
            base,
            perm,
        })
    }

    fn decode(&self, reader: &mut MsbBitReader<'_>) -> CodecResult<u16> {
        let mut zn = usize::from(self.min_len);
        let mut zvec = reader.read_bits_u32(self.min_len as u32, "bzip2 huffman")? as i32;
        while zvec > self.limit[zn] {
            zn += 1;
            if zn > usize::from(self.max_len) {
                return Err(CodecError::Invalid(
                    "bzip2: Huffman code exceeds table max length".into(),
                ));
            }
            let bit = reader.read_bits_u8(1, "bzip2 huffman")? as i32;
            zvec = (zvec << 1) | bit;
        }
        let idx = zvec - self.base[zn];
        let perm_idx = usize::try_from(idx)
            .map_err(|_| CodecError::Invalid("bzip2: Huffman index underflow".into()))?;
        self.perm
            .get(perm_idx)
            .copied()
            .ok_or_else(|| CodecError::Invalid("bzip2: Huffman index out of range".into()))
    }
}

fn read_u48(reader: &mut MsbBitReader<'_>) -> CodecResult<u64> {
    let hi = u64::from(reader.read_bits_u32(24, "bzip2 magic")?);
    let lo = u64::from(reader.read_bits_u32(24, "bzip2 magic")?);
    Ok((hi << 24) | lo)
}

/// Decompress one BZip2 stream (including concatenated streams), enforcing
/// `max_output_len` dynamically during RLE1 expansion.
pub fn decompress(input: &[u8], max_output_len: usize) -> CodecResult<Vec<u8>> {
    if input.len() < 10 {
        return Err(CodecError::Invalid(
            "bzip2: input too short for header".into(),
        ));
    }
    let mut reader = MsbBitReader::new(input);
    let mut out = Vec::new();
    let b0 = reader.read_bits_u8(8, "bzip2 magic")?;
    let b1 = reader.read_bits_u8(8, "bzip2 magic")?;
    let b2 = reader.read_bits_u8(8, "bzip2 magic")?;
    let level_byte = reader.read_bits_u8(8, "bzip2 block size")?;
    if [b0, b1, b2] != *b"BZh" || !(b'1'..=b'9').contains(&level_byte) {
        return Err(CodecError::Invalid(
            "bzip2: invalid BZh stream header".into(),
        ));
    }
    let max_block_bytes = usize::from(level_byte - b'0') * BZ_BLOCK_UNIT;
    let mut combined_crc = 0u32;

    loop {
        let magic = read_u48(&mut reader)?;
        if magic == BZ_STREAM_END_MAGIC {
            let expected_combined = reader.read_bits_u32(32, "bzip2 stream CRC")?;
            if combined_crc != expected_combined {
                return Err(CodecError::ChecksumMismatch {
                    expected: expected_combined,
                    actual: combined_crc,
                });
            }
            return Ok(out);
        }
        if magic != BZ_BLOCK_MAGIC {
            return Err(CodecError::Invalid(format!(
                "bzip2: unexpected block magic {magic:#014x}"
            )));
        }
        let block_crc = decode_block(&mut reader, max_block_bytes, max_output_len, &mut out)?;
        combined_crc = combined_crc.rotate_left(1) ^ block_crc;
    }
}

fn decode_block(
    reader: &mut MsbBitReader<'_>,
    max_block_bytes: usize,
    max_output_len: usize,
    out: &mut Vec<u8>,
) -> CodecResult<u32> {
    let expected_crc = reader.read_bits_u32(32, "bzip2 block CRC")?;
    let randomized = reader.read_bits_u8(1, "bzip2 randomized")?;
    if randomized != 0 {
        return Err(CodecError::Unsupported(
            "bzip2: legacy randomized blocks are not supported".into(),
        ));
    }
    let orig_ptr = reader.read_bits_u32(24, "bzip2 orig_ptr")? as usize;

    let in_use_16 = reader.read_bits_u32(16, "bzip2 in_use_16")? as u16;
    let mut seq_to_unseq = [0u8; 256];
    let mut n_in_use = 0usize;
    for i in 0..16u16 {
        if (in_use_16 & (1u16 << (15 - i))) != 0 {
            let mask = reader.read_bits_u32(16, "bzip2 in_use")? as u16;
            for j in 0..16u16 {
                if (mask & (1u16 << (15 - j))) != 0 {
                    seq_to_unseq[n_in_use] = (i * 16 + j) as u8;
                    n_in_use += 1;
                }
            }
        }
    }
    if n_in_use == 0 {
        return Err(CodecError::Invalid("bzip2: empty symbol map".into()));
    }
    let eob = (n_in_use + 1) as u16;
    let alpha_size = n_in_use + 2;

    let n_groups = reader.read_bits_u8(3, "bzip2 n_groups")? as usize;
    if !(2..=BZ_MAX_GROUPS).contains(&n_groups) {
        return Err(CodecError::Invalid(format!(
            "bzip2: invalid Huffman group count {n_groups}"
        )));
    }
    let n_selectors = reader.read_bits_u32(15, "bzip2 n_selectors")? as usize;
    if n_selectors == 0 {
        return Err(CodecError::Invalid("bzip2: zero selectors".into()));
    }
    let mut selector_mtf = vec![0u8; n_selectors];
    for sel in &mut selector_mtf {
        let mut idx = 0u8;
        while reader.read_bits_u8(1, "bzip2 selector")? != 0 {
            idx += 1;
            if usize::from(idx) >= n_groups {
                return Err(CodecError::Invalid("bzip2: selector out of range".into()));
            }
        }
        *sel = idx;
    }
    let mut pos = [0u8, 1, 2, 3, 4, 5];
    let mut selectors = vec![0u8; n_selectors];
    for (dst, mtf_idx) in selectors.iter_mut().zip(selector_mtf.iter()) {
        let v = usize::from(*mtf_idx);
        let chosen = pos[v];
        for j in (1..=v).rev() {
            pos[j] = pos[j - 1];
        }
        pos[0] = chosen;
        *dst = chosen;
    }

    let mut tables = Vec::with_capacity(n_groups);
    for _ in 0..n_groups {
        let mut curr = reader.read_bits_u8(5, "bzip2 huff init len")? as i32;
        let mut lengths = vec![0u8; alpha_size];
        for len_slot in &mut lengths {
            loop {
                if !(1..=i32::from(BZ_MAX_CODE_LEN_DECODE)).contains(&curr) {
                    return Err(CodecError::Invalid(
                        "bzip2: Huffman code length delta out of range".into(),
                    ));
                }
                if reader.read_bits_u8(1, "bzip2 huff delta")? == 0 {
                    break;
                }
                if reader.read_bits_u8(1, "bzip2 huff sign")? == 0 {
                    curr += 1;
                } else {
                    curr -= 1;
                }
            }
            *len_slot = curr as u8;
        }
        tables.push(HuffDecodeTable::from_lengths(&lengths)?);
    }

    let mut mtf: Vec<u8> = (0..n_in_use).map(|i| i as u8).collect();
    let mut unzftab = [0usize; 256];
    let mut tt = Vec::new();
    let mut group_no = 0usize;
    let mut group_pos = BZ_GROUP_SIZE;
    let mut current_table = usize::from(selectors[0]);

    let mut next_sym = |r: &mut MsbBitReader<'_>| -> CodecResult<u16> {
        if group_pos == 0 {
            group_no += 1;
            if group_no >= selectors.len() {
                return Err(CodecError::Invalid("bzip2: selector list exhausted".into()));
            }
            current_table = usize::from(selectors[group_no]);
            group_pos = BZ_GROUP_SIZE;
        }
        group_pos -= 1;
        tables[current_table].decode(r)
    };

    let mut sym = next_sym(reader)?;
    while sym != eob {
        if sym == BZ_RUNA || sym == BZ_RUNB {
            let mut run = 0usize;
            let mut shift = 0u32;
            while sym == BZ_RUNA || sym == BZ_RUNB {
                let weight = 1usize
                    .checked_shl(shift)
                    .ok_or_else(|| CodecError::Invalid("bzip2: zero-run overflow".into()))?;
                let term = if sym == BZ_RUNA {
                    weight
                } else {
                    weight
                        .checked_mul(2)
                        .ok_or_else(|| CodecError::Invalid("bzip2: zero-run overflow".into()))?
                };
                run = run
                    .checked_add(term)
                    .ok_or_else(|| CodecError::Invalid("bzip2: zero-run overflow".into()))?;
                shift += 1;
                sym = next_sym(reader)?;
            }
            if tt.len().saturating_add(run) > max_block_bytes {
                return Err(CodecError::Invalid(
                    "bzip2: decoded block exceeds declared block size".into(),
                ));
            }
            let ch = seq_to_unseq[usize::from(mtf[0])];
            unzftab[usize::from(ch)] += run;
            tt.resize(tt.len() + run, ch);
        } else {
            let mtf_idx = usize::from(sym - 1);
            if mtf_idx >= n_in_use {
                return Err(CodecError::Invalid("bzip2: MTF index out of bounds".into()));
            }
            let val = mtf[mtf_idx];
            mtf.copy_within(0..mtf_idx, 1);
            mtf[0] = val;
            let ch = seq_to_unseq[usize::from(val)];
            if tt.len() >= max_block_bytes {
                return Err(CodecError::Invalid(
                    "bzip2: decoded block exceeds declared block size".into(),
                ));
            }
            unzftab[usize::from(ch)] += 1;
            tt.push(ch);
            sym = next_sym(reader)?;
        }
    }

    let nblock = tt.len();
    if nblock == 0 {
        if orig_ptr != 0 {
            return Err(CodecError::Invalid(
                "bzip2: nonzero orig_ptr in empty block".into(),
            ));
        }
        let actual_crc = !0xffff_ffffu32;
        if actual_crc != expected_crc {
            return Err(CodecError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        return Ok(actual_crc);
    }
    if orig_ptr >= nblock {
        return Err(CodecError::Invalid("bzip2: orig_ptr out of bounds".into()));
    }

    // Build LF mapping table from sorted first column cumulative frequencies.
    let mut cftab = [0usize; 257];
    for i in 1..=256 {
        cftab[i] = cftab[i - 1] + unzftab[i - 1];
    }
    let mut lf = vec![0u32; nblock];
    for (i, &ch) in tt.iter().enumerate() {
        let pos = cftab[usize::from(ch)];
        lf[pos] = i as u32;
        cftab[usize::from(ch)] += 1;
    }

    // Inverse BWT + RLE1 expansion + CRC32 computation in one pass.
    let mut t_pos = lf[orig_ptr] as usize;
    let mut crc = 0xffff_ffffu32;
    let mut last_byte = 0u8;
    let mut run_len = 0usize;
    let mut i = 0usize;
    while i < nblock {
        let byte = tt[t_pos];
        t_pos = lf[t_pos] as usize;
        i += 1;

        if run_len == 4 {
            let extra = usize::from(byte);
            if out.len().saturating_add(extra) > max_output_len {
                return Err(CodecError::Invalid(format!(
                    "bzip2: decoded output exceeds limit {max_output_len}"
                )));
            }
            for _ in 0..extra {
                out.push(last_byte);
                crc = crc_update(crc, last_byte);
            }
            run_len = 0;
        } else {
            if out.len() >= max_output_len {
                return Err(CodecError::Invalid(format!(
                    "bzip2: decoded output exceeds limit {max_output_len}"
                )));
            }
            out.push(byte);
            crc = crc_update(crc, byte);
            if run_len > 0 && byte == last_byte {
                run_len += 1;
            } else {
                last_byte = byte;
                run_len = 1;
            }
        }
    }

    let actual_crc = !crc;
    if actual_crc != expected_crc {
        return Err(CodecError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }
    Ok(actual_crc)
}

/// Compress bytes into a standard BZip2 stream (`BZh[block_size_100k]`),
/// readable by `libbz2` / `H5Z-bzip2`.
pub fn compress(input: &[u8], block_size_100k: u32) -> CodecResult<Vec<u8>> {
    let level = block_size_100k.clamp(1, 9);
    let max_block_bytes = usize::try_from(level)
        .unwrap_or(9)
        .saturating_mul(BZ_BLOCK_UNIT);

    let mut writer = MsbBitWriter::new();
    writer.write_bits_u8(b'B', 8);
    writer.write_bits_u8(b'Z', 8);
    writer.write_bits_u8(b'h', 8);
    writer.write_bits_u8(b'0' + level as u8, 8);

    let mut combined_crc = 0u32;
    let mut rle = Vec::new();
    let mut cursor = 0usize;
    while cursor < input.len() {
        rle.clear();
        let mut block_crc = 0xffff_ffffu32;
        while cursor < input.len() && rle.len() + 5 <= max_block_bytes {
            let byte = input[cursor];
            let mut run = 1usize;
            while cursor + run < input.len() && input[cursor + run] == byte && run < 259 {
                run += 1;
            }
            for _ in 0..run {
                block_crc = crc_update(block_crc, byte);
            }
            if run <= 3 {
                for _ in 0..run {
                    rle.push(byte);
                }
            } else {
                rle.extend_from_slice(&[byte, byte, byte, byte, (run - 4) as u8]);
            }
            cursor += run;
        }
        let crc = !block_crc;
        encode_block(&mut writer, &rle, crc)?;
        combined_crc = combined_crc.rotate_left(1) ^ crc;
    }

    writer.write_bits_u32((BZ_STREAM_END_MAGIC >> 24) as u32, 24);
    writer.write_bits_u32((BZ_STREAM_END_MAGIC & 0x00ff_ffff) as u32, 24);
    writer.write_bits_u32(combined_crc, 32);
    Ok(writer.finish())
}

fn encode_block(writer: &mut MsbBitWriter, rle: &[u8], block_crc: u32) -> CodecResult<()> {
    let n = rle.len();
    let (orig_ptr, bwt_last) = burrows_wheeler_transform(rle);

    let mut in_use = [false; 256];
    for &b in &bwt_last {
        in_use[usize::from(b)] = true;
    }
    let mut unseq_to_seq = [0u8; 256];
    let mut n_in_use = 0usize;
    for (byte, &used) in in_use.iter().enumerate() {
        if used {
            unseq_to_seq[byte] = n_in_use as u8;
            n_in_use += 1;
        }
    }
    let eob = (n_in_use + 1) as u16;
    let alpha_size = n_in_use + 2;

    // MTF + RUNA/RUNB encoding.
    let mut mtf: Vec<u8> = (0..n_in_use).map(|i| i as u8).collect();
    let mut symbols: Vec<u16> = Vec::with_capacity(n + 1);
    let mut zero_run = 0usize;
    let flush_zero_run = |run: &mut usize, syms: &mut Vec<u16>| {
        let mut r = *run;
        while r > 0 {
            r -= 1;
            if (r & 1) == 0 {
                syms.push(BZ_RUNA);
            } else {
                syms.push(BZ_RUNB);
            }
            r >>= 1;
        }
        *run = 0;
    };

    for &raw in &bwt_last {
        let seq = unseq_to_seq[usize::from(raw)];
        if mtf[0] == seq {
            zero_run += 1;
        } else {
            flush_zero_run(&mut zero_run, &mut symbols);
            let pos = mtf
                .iter()
                .position(|&x| x == seq)
                .ok_or_else(|| CodecError::Invalid("bzip2: MTF internal error".into()))?;
            mtf.copy_within(0..pos, 1);
            mtf[0] = seq;
            symbols.push((pos + 1) as u16);
        }
    }
    flush_zero_run(&mut zero_run, &mut symbols);
    symbols.push(eob);

    // Compute canonical Huffman lengths for 2 groups (BZip2 requires 2..=6 groups).
    let mut freqs = [0u32; BZ_MAX_ALPHA_SIZE];
    for &s in &symbols {
        freqs[usize::from(s)] += 1;
    }
    let lengths = build_huffman_lengths(&freqs[..alpha_size], BZ_MAX_CODE_LEN_ENCODE);
    let codes = canonical_codes(&lengths);

    writer.write_bits_u32((BZ_BLOCK_MAGIC >> 24) as u32, 24);
    writer.write_bits_u32((BZ_BLOCK_MAGIC & 0x00ff_ffff) as u32, 24);
    writer.write_bits_u32(block_crc, 32);
    writer.write_bit(false); // not randomized
    writer.write_bits_u32(orig_ptr as u32, 24);

    let mut in_use_16 = 0u16;
    for i in 0..16usize {
        if in_use[i * 16..(i + 1) * 16].iter().any(|&u| u) {
            in_use_16 |= 1u16 << (15 - i);
        }
    }
    writer.write_bits_u32(u32::from(in_use_16), 16);
    for i in 0..16usize {
        if (in_use_16 & (1u16 << (15 - i))) != 0 {
            let mut mask = 0u16;
            for j in 0..16usize {
                if in_use[i * 16 + j] {
                    mask |= 1u16 << (15 - j);
                }
            }
            writer.write_bits_u32(u32::from(mask), 16);
        }
    }

    let n_groups = 2u32;
    let n_selectors = symbols.len().div_ceil(BZ_GROUP_SIZE);
    writer.write_bits_u32(n_groups, 3);
    writer.write_bits_u32(n_selectors as u32, 15);
    // All selectors pick group 0 (MTF index 0 -> single 0 bit).
    for _ in 0..n_selectors {
        writer.write_bit(false);
    }

    // Write identical Huffman table for both groups (valid per spec).
    for _ in 0..n_groups {
        let mut curr = i32::from(lengths[0]);
        writer.write_bits_u32(curr as u32, 5);
        for &target in &lengths {
            let t = i32::from(target);
            while curr != t {
                writer.write_bit(true);
                if curr < t {
                    writer.write_bit(false);
                    curr += 1;
                } else {
                    writer.write_bit(true);
                    curr -= 1;
                }
            }
            writer.write_bit(false);
        }
    }

    for &s in &symbols {
        let (code, len) = codes[usize::from(s)];
        writer.write_bits_u32(code, u32::from(len));
    }
    Ok(())
}

/// Prefix-doubling cyclic Burrows-Wheeler Transform in `O(n log n)` via `u32` counting sort.
fn burrows_wheeler_transform(input: &[u8]) -> (usize, Vec<u8>) {
    let n = input.len();
    if n <= 1 {
        return (0, input.to_vec());
    }
    let n_u32 = n as u32;
    let mut counts = vec![0u32; n.max(256)];
    let mut sa = vec![0u32; n];
    let mut order = vec![0u32; n];
    let mut rank = vec![0u32; n];
    let mut tmp = vec![0u32; n];

    // Initial 1-byte counting sort and dense equivalence classes.
    for &b in input {
        counts[usize::from(b)] += 1;
    }
    for i in 1..256 {
        counts[i] += counts[i - 1];
    }
    for (i, &b) in input.iter().enumerate().rev() {
        let idx = usize::from(b);
        counts[idx] -= 1;
        sa[counts[idx] as usize] = i as u32;
    }
    let mut max_rank = 0u32;
    let mut prev_b = input[sa[0] as usize];
    rank[sa[0] as usize] = 0;
    for &s in &sa[1..] {
        let b = input[s as usize];
        if b != prev_b {
            max_rank += 1;
            prev_b = b;
        }
        rank[s as usize] = max_rank;
    }

    let mut k = 1usize;
    while k < n && (max_rank as usize) + 1 < n {
        // Shifts ordered by their second half `(idx + k) mod n`.
        let k_u32 = k as u32;
        for (dst, &idx) in order.iter_mut().zip(sa.iter()) {
            *dst = if idx >= k_u32 {
                idx - k_u32
            } else {
                idx + n_u32 - k_u32
            };
        }
        // Stable counting sort on first half `rank[p]`.
        let hist = &mut counts[..=(max_rank as usize)];
        hist.fill(0);
        for &p in &order {
            hist[rank[p as usize] as usize] += 1;
        }
        let mut sum = 0u32;
        for slot in hist.iter_mut() {
            let c = *slot;
            *slot = sum;
            sum += c;
        }
        for &p in &order {
            let r = rank[p as usize] as usize;
            let dst = hist[r] as usize;
            hist[r] = (dst + 1) as u32;
            sa[dst] = p;
        }
        // Recompute dense ranks caching previous pair (halves random rank lookups).
        let first = sa[0] as usize;
        let first_k = if first + k >= n {
            first + k - n
        } else {
            first + k
        };
        let mut prev_r1 = rank[first];
        let mut prev_r2 = rank[first_k];
        tmp[first] = 0;
        let mut classes = 0u32;
        for &s in &sa[1..] {
            let curr = s as usize;
            let curr_k = if curr + k >= n {
                curr + k - n
            } else {
                curr + k
            };
            let r1 = rank[curr];
            let r2 = rank[curr_k];
            if r1 != prev_r1 || r2 != prev_r2 {
                classes += 1;
                prev_r1 = r1;
                prev_r2 = r2;
            }
            tmp[curr] = classes;
        }
        std::mem::swap(&mut rank, &mut tmp);
        max_rank = classes;
        k <<= 1;
    }

    let mut orig_ptr = 0usize;
    let mut last = Vec::with_capacity(n);
    for (i, &s) in sa.iter().enumerate() {
        let idx = s as usize;
        if idx == 0 {
            orig_ptr = i;
            last.push(input[n - 1]);
        } else {
            last.push(input[idx - 1]);
        }
    }
    (orig_ptr, last)
}

/// Build length-limited Huffman code lengths (max `max_len` bits) matching `libbz2`.
fn build_huffman_lengths(freqs: &[u32], max_len: u8) -> Vec<u8> {
    let alpha = freqs.len();
    let mut weights: Vec<u64> = freqs.iter().map(|&f| u64::from(f.max(1))).collect();
    loop {
        let mut nodes: Vec<(u64, Option<usize>, Option<usize>)> =
            weights.iter().map(|&w| (w, None, None)).collect();
        let mut active: Vec<usize> = (0..alpha).collect();
        while active.len() > 1 {
            active.sort_unstable_by(|&a, &b| nodes[b].0.cmp(&nodes[a].0));
            let (Some(lo), Some(hi)) = (active.pop(), active.pop()) else {
                break;
            };
            let parent = nodes.len();
            nodes.push((nodes[lo].0 + nodes[hi].0, Some(lo), Some(hi)));
            active.push(parent);
        }
        let mut lengths = vec![0u8; alpha];
        if let Some(&root) = active.first() {
            let mut stack = vec![(root, 0u8)];
            while let Some((node_idx, depth)) = stack.pop() {
                let (_, left, right) = nodes[node_idx];
                match (left, right) {
                    (Some(l), Some(r)) => {
                        stack.push((l, depth.saturating_add(1)));
                        stack.push((r, depth.saturating_add(1)));
                    }
                    _ => {
                        lengths[node_idx] = depth.max(1);
                    }
                }
            }
        }
        if lengths.iter().all(|&l| l <= max_len) {
            return lengths;
        }
        for w in &mut weights {
            *w = 1 + (*w >> 1);
        }
    }
}

fn canonical_codes(lengths: &[u8]) -> Vec<(u32, u8)> {
    let min_len = lengths.iter().copied().min().unwrap_or(1);
    let max_len = lengths.iter().copied().max().unwrap_or(1);
    let mut codes = vec![(0u32, 0u8); lengths.len()];
    let mut code = 0u32;
    for len in min_len..=max_len {
        for (sym, &l) in lengths.iter().enumerate() {
            if l == len {
                codes[sym] = (code, len);
                code += 1;
            }
        }
        code <<= 1;
    }
    codes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bzip2_round_trips_empty_repetitive_and_binary_inputs() {
        let cases: Vec<Vec<u8>> = vec![
            Vec::new(),
            vec![42u8; 1000],
            b"the quick brown fox jumps over the lazy dog 1234567890".repeat(20),
            (0..2048u32)
                .flat_map(|i| i.wrapping_mul(2654435761).to_le_bytes())
                .collect(),
        ];
        for case in cases {
            let compressed = compress(&case, 1).unwrap();
            assert_eq!(decompress(&compressed, case.len()).unwrap(), case);
        }
    }

    #[test]
    fn bzip2_rejects_bad_magic_and_enforces_limit() {
        assert!(decompress(b"not bzip2 data at all", 1024).is_err());
        let data = vec![7u8; 500];
        let compressed = compress(&data, 1).unwrap();
        let err = decompress(&compressed, 100).unwrap_err();
        assert!(err.to_string().contains("exceeds limit"), "{err}");
    }
}
