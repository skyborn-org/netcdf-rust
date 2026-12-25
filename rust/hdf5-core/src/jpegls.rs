#![forbid(unsafe_code)]

//! Pure-Rust ISO/IEC 14495-1 (ITU-T T.87) JPEG-LS decoder and `FILTER_FCIDECOMP` adapter.
//!
//! Supports lossless (`NEAR = 0`) and near-lossless (`NEAR > 0`) scans, 2–16 bit
//! sample precision (outputting 1-byte `u8` or 2-byte little-endian `u16`),
//! `ILV_NONE` (planar), `ILV_LINE`, and `ILV_SAMPLE` interleaving, `LSE` preset
//! coding parameters, `DRI`/`RSTm` restarts, `POINT` shift, and CharLS `APP8`
//! (`mrfx`) HP1/HP2/HP3 inverse color transforms. Zero `unsafe` code.

use crate::codec::{try_zeroed_vec, CodecError, CodecResult};

const MARKER_PREFIX: u8 = 0xFF;
const MARKER_SOI: u8 = 0xD8;
const MARKER_EOI: u8 = 0xD9;
const MARKER_SOS: u8 = 0xDA;
const MARKER_DRI: u8 = 0xDD;
const MARKER_RST0: u8 = 0xD0;
const MARKER_SOF55: u8 = 0xF7;
const MARKER_LSE: u8 = 0xF8;
const MARKER_APP0: u8 = 0xE0;
const MARKER_APP8: u8 = 0xE8;
const MARKER_APP15: u8 = 0xEF;
const MARKER_COM: u8 = 0xFE;

const DEFAULT_RESET: i32 = 64;
const BASIC_T1: i32 = 3;
const BASIC_T2: i32 = 7;
const BASIC_T3: i32 = 21;
const FCIDECOMP_MIN_PIXELS: usize = 16;
const FCIDECOMP_MAX_COMPONENTS: u32 = 4;
const FCIDECOMP_USER_NPARAMS: usize = 9;
const FCIDECOMP_FULL_NPARAMS: usize = 13;

/// Run-length step table `J[0..32]` from ISO/IEC 14495-1 Table A.1.
const J_TABLE: [u8; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];

/// JPEG-LS interleave mode from `SOS` marker (`0=None`, `1=Line`, `2=Sample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterleaveMode {
    None = 0,
    Line = 1,
    Sample = 2,
}

impl InterleaveMode {
    fn from_u8(v: u8) -> CodecResult<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Line),
            2 => Ok(Self::Sample),
            other => Err(CodecError::Invalid(format!(
                "jpegls: invalid interleave mode {other}"
            ))),
        }
    }
}

/// Optional CharLS `APP8` (`mrfx`) reversible color transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorTransform {
    None = 0,
    Hp1 = 1,
    Hp2 = 2,
    Hp3 = 3,
}

impl ColorTransform {
    fn from_u8(v: u8) -> CodecResult<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Hp1),
            2 => Ok(Self::Hp2),
            3 => Ok(Self::Hp3),
            other => Err(CodecError::Unsupported(format!(
                "jpegls: unsupported color transform {other}"
            ))),
        }
    }
}

/// Decoded JPEG-LS frame metadata extracted from bitstream markers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JlsFrameInfo {
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: u8,
    pub components: u8,
    pub interleave: InterleaveMode,
    pub near: u8,
    pub color_transform: ColorTransform,
}

#[derive(Debug, Clone, Copy)]
struct PresetParams {
    maxval: i32,
    t1: i32,
    t2: i32,
    t3: i32,
    reset: i32,
}

impl Default for PresetParams {
    fn default() -> Self {
        Self {
            maxval: 0,
            t1: 0,
            t2: 0,
            t3: 0,
            reset: 0,
        }
    }
}

#[inline]
fn clamp_t87(val: i32, min_val: i32, max_val: i32) -> i32 {
    if val > max_val || val < min_val {
        min_val
    } else {
        val
    }
}

#[inline]
fn ceil_log2_u32(v: u32) -> i32 {
    if v <= 1 {
        0
    } else {
        (32 - (v - 1).leading_zeros()) as i32
    }
}

fn resolve_coding_params(
    bits_per_sample: u8,
    near: i32,
    preset: PresetParams,
) -> CodecResult<(i32, i32, i32, i32, i32, i32, i32, i32)> {
    let default_maxval = (1i32 << bits_per_sample) - 1;
    let maxval = if preset.maxval == 0 {
        default_maxval
    } else {
        preset.maxval
    };
    if maxval < 1 || maxval > default_maxval {
        return Err(CodecError::Invalid(format!(
            "jpegls: invalid MAXVAL {maxval} for {bits_per_sample}-bit samples"
        )));
    }
    let max_near = (maxval / 2).min(255);
    if near < 0 || near > max_near {
        return Err(CodecError::Invalid(format!(
            "jpegls: NEAR {near} exceeds valid range 0..={max_near}"
        )));
    }

    let (def_t1, def_t2, def_t3) = if maxval >= 128 {
        let factor = (maxval.min(4095) + 128) / 256;
        let t1 = clamp_t87(factor * (BASIC_T1 - 2) + 2 + 3 * near, near + 1, maxval);
        let t2 = clamp_t87(factor * (BASIC_T2 - 3) + 3 + 5 * near, t1, maxval);
        let t3 = clamp_t87(factor * (BASIC_T3 - 4) + 4 + 7 * near, t2, maxval);
        (t1, t2, t3)
    } else {
        let factor = 256 / (maxval + 1);
        let t1 = clamp_t87((BASIC_T1 / factor + 3 * near).max(2), near + 1, maxval);
        let t2 = clamp_t87((BASIC_T2 / factor + 5 * near).max(3), t1, maxval);
        let t3 = clamp_t87((BASIC_T3 / factor + 7 * near).max(4), t2, maxval);
        (t1, t2, t3)
    };

    let t1 = if preset.t1 == 0 { def_t1 } else { preset.t1 };
    let t2 = if preset.t2 == 0 { def_t2 } else { preset.t2 };
    let t3 = if preset.t3 == 0 { def_t3 } else { preset.t3 };
    let reset = if preset.reset == 0 {
        DEFAULT_RESET
    } else {
        preset.reset
    };

    if t1 < near + 1 || t1 > maxval || t2 < t1 || t2 > maxval || t3 < t2 || t3 > maxval {
        return Err(CodecError::Invalid(format!(
            "jpegls: invalid thresholds T=({t1},{t2},{t3}) for MAXVAL={maxval}, NEAR={near}"
        )));
    }
    if reset < 3 || reset > maxval.max(255) {
        return Err(CodecError::Invalid(format!(
            "jpegls: invalid RESET value {reset}"
        )));
    }

    let range = if near == 0 {
        maxval + 1
    } else {
        (maxval + 2 * near) / (2 * near + 1) + 1
    };
    let bpp = ceil_log2_u32((maxval + 1) as u32).max(2);
    let qbpp = ceil_log2_u32(range as u32).max(1);
    let limit = 2 * (bpp + bpp.max(8));

    Ok((maxval, range, t1, t2, t3, reset, qbpp, limit))
}

#[derive(Clone, Copy)]
struct JlsContext {
    a: i64,
    b: i64,
    c: i16,
    n: i32,
}

impl JlsContext {
    fn new(a_init: i32) -> Self {
        Self {
            a: i64::from(a_init),
            b: 0,
            c: 0,
            n: 1,
        }
    }

    #[inline]
    fn golomb_k(self) -> i32 {
        let n_test = u64::from(self.n.max(1) as u32);
        let a_test = u64::try_from(self.a.max(0)).unwrap_or(u64::MAX);
        let mut k = 0i32;
        while k < 31 && (n_test << k) < a_test {
            k += 1;
        }
        k
    }

    #[inline]
    fn error_correction(self, k: i32, near: i32) -> i32 {
        if k != 0 || near != 0 {
            return 0;
        }
        if 2 * self.b + i64::from(self.n) - 1 < 0 {
            -1
        } else {
            0
        }
    }

    #[inline]
    fn update(&mut self, err_val: i32, near: i32, reset: i32) {
        let mut a = self.a + i64::from(err_val.abs());
        let mut b = self.b + i64::from(err_val) * i64::from(2 * near + 1);
        let mut n = self.n;

        if n == reset {
            a >>= 1;
            b >>= 1;
            n >>= 1;
        }

        self.a = a;
        n += 1;
        self.n = n;
        let n64 = i64::from(n);

        if b + n64 <= 0 {
            b += n64;
            if b <= -n64 {
                b = -n64 + 1;
            }
            if self.c > -128 {
                self.c -= 1;
            }
        } else if b > 0 {
            b -= n64;
            if b > 0 {
                b = 0;
            }
            if self.c < 127 {
                self.c += 1;
            }
        }
        self.b = b;
    }
}

#[derive(Clone, Copy)]
struct RunContext {
    a: i64,
    ri_type: i32,
    reset: i32,
    n: i32,
    nn: i32,
}

impl RunContext {
    fn new(a_init: i32, ri_type: i32, reset: i32) -> Self {
        Self {
            a: i64::from(a_init),
            ri_type,
            reset,
            n: 1,
            nn: 0,
        }
    }

    #[inline]
    fn golomb_k(self) -> i32 {
        let temp = self
            .a
            .saturating_add(i64::from((self.n >> 1) * self.ri_type));
        let temp_u64 = u64::try_from(temp.max(0)).unwrap_or(u64::MAX);
        let mut n_test = u64::from(self.n.max(1) as u32);
        let mut k = 0i32;
        while k < 31 && n_test < temp_u64 {
            n_test <<= 1;
            k += 1;
        }
        k
    }

    #[inline]
    fn decode_err(self, temp: i32, k: i32) -> i32 {
        let map = (temp & 1) != 0;
        let err_abs = (temp + i32::from(map)) / 2;
        if (k != 0 || (2 * self.nn >= self.n)) == map {
            -err_abs
        } else {
            err_abs
        }
    }

    #[inline]
    fn update(&mut self, err_val: i32, em_err_val: i32) {
        if err_val < 0 {
            self.nn += 1;
        }
        self.a += i64::from((em_err_val + 1 - self.ri_type) >> 1);
        if self.n == self.reset {
            self.a >>= 1;
            self.n >>= 1;
            self.nn >>= 1;
        }
        self.n += 1;
    }
}

struct JlsBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    valid: u32,
}

impl<'a> JlsBitReader<'a> {
    fn new(data: &'a [u8], start_pos: usize) -> Self {
        Self {
            data,
            pos: start_pos,
            acc: 0,
            valid: 0,
        }
    }

    fn refill(&mut self) {
        while self.valid <= 49 && self.pos < self.data.len() {
            let b = self.data[self.pos];
            if b == MARKER_PREFIX {
                let Some(&next) = self.data.get(self.pos + 1) else {
                    break;
                };
                if (next & 0x80) != 0 {
                    break;
                }
                self.acc |= u64::from(b) << (56 - self.valid);
                self.valid += 8;
                self.acc |= u64::from(next & 0x7F) << (57 - self.valid);
                self.valid += 7;
                self.pos += 2;
            } else {
                self.acc |= u64::from(b) << (56 - self.valid);
                self.valid += 8;
                self.pos += 1;
            }
        }
    }

    #[inline]
    fn read_bit(&mut self) -> CodecResult<u32> {
        if self.valid == 0 {
            self.refill();
            if self.valid == 0 {
                return Err(CodecError::Invalid(
                    "jpegls: unexpected end of scan bitstream".into(),
                ));
            }
        }
        let bit = ((self.acc >> 63) & 1) as u32;
        self.acc <<= 1;
        self.valid -= 1;
        Ok(bit)
    }

    #[inline]
    fn read_bits(&mut self, count: u32) -> CodecResult<i32> {
        if count == 0 {
            return Ok(0);
        }
        if count > 32 {
            return Err(CodecError::Invalid(format!(
                "jpegls: bit read width {count} exceeds 32"
            )));
        }
        if self.valid < count {
            self.refill();
            if self.valid < count {
                return Err(CodecError::Invalid(
                    "jpegls: truncated scan bitstream".into(),
                ));
            }
        }
        let val = (self.acc >> (64 - count)) as i32;
        self.acc <<= count;
        self.valid -= count;
        Ok(val)
    }

    #[inline]
    fn read_high_bits(&mut self, max_zeros: i32) -> CodecResult<i32> {
        let mut zeros = 0i32;
        loop {
            if self.valid == 0 {
                self.refill();
                if self.valid == 0 {
                    return Err(CodecError::Invalid(
                        "jpegls: unexpected end of Golomb prefix".into(),
                    ));
                }
            }
            let lz = self.acc.leading_zeros().min(self.valid);
            zeros = zeros
                .checked_add(lz as i32)
                .ok_or_else(|| CodecError::Invalid("jpegls: Golomb zero count overflow".into()))?;
            if zeros > max_zeros {
                return Err(CodecError::Invalid(
                    "jpegls: Golomb unary prefix exceeds LIMIT".into(),
                ));
            }
            if lz < self.valid {
                self.acc <<= lz;
                self.acc <<= 1;
                self.valid -= lz + 1;
                return Ok(zeros);
            }
            self.acc = 0;
            self.valid = 0;
        }
    }

    #[inline]
    fn decode_value(&mut self, k: i32, limit: i32, qbpp: i32, max_mapped: i32) -> CodecResult<i32> {
        let escape_zeros = limit - qbpp - 1;
        let high_bits = self.read_high_bits(escape_zeros)?;
        let val_u64 = if high_bits >= escape_zeros {
            u64::from(self.read_bits(qbpp as u32)? as u32) + 1
        } else if k == 0 {
            u64::from(high_bits as u32)
        } else {
            let k_u32 = u32::try_from(k)
                .map_err(|_| CodecError::Invalid("jpegls: negative Golomb shift".into()))?;
            let shifted = u64::from(high_bits as u32)
                .checked_shl(k_u32)
                .ok_or_else(|| CodecError::Invalid("jpegls: Golomb value overflow".into()))?;
            shifted | u64::from(self.read_bits(k_u32)? as u32)
        };
        let max_u64 = u64::try_from(max_mapped).unwrap_or(0);
        if val_u64 > max_u64 {
            return Err(CodecError::Invalid(format!(
                "jpegls: decoded Golomb value {val_u64} exceeds RANGE bound {max_mapped}"
            )));
        }
        Ok(val_u64 as i32)
    }

    fn finish_scan(&mut self) -> CodecResult<usize> {
        if self.valid >= 8 && self.acc != 0 {
            return Err(CodecError::Invalid(
                "jpegls: trailing non-zero bits in scan data".into(),
            ));
        }
        if self.valid > 0 && self.acc != 0 {
            return Err(CodecError::Invalid(
                "jpegls: trailing non-zero pad bits in scan data".into(),
            ));
        }
        self.acc = 0;
        self.valid = 0;
        Ok(self.pos)
    }

    fn align_for_restart(&mut self, expected_rst: u8) -> CodecResult<()> {
        if self.acc != 0 {
            return Err(CodecError::Invalid(
                "jpegls: trailing non-zero bits before restart marker".into(),
            ));
        }
        self.acc = 0;
        self.valid = 0;
        while self.pos < self.data.len() && self.data[self.pos] == MARKER_PREFIX {
            let next = *self
                .data
                .get(self.pos + 1)
                .ok_or_else(|| CodecError::Invalid("jpegls: truncated restart marker".into()))?;
            if next == MARKER_PREFIX {
                self.pos += 1;
                continue;
            }
            if next == expected_rst {
                self.pos += 2;
                return Ok(());
            }
            return Err(CodecError::Invalid(format!(
                "jpegls: expected restart marker 0x{expected_rst:02X}, got 0x{next:02X}"
            )));
        }
        Err(CodecError::Invalid("jpegls: missing restart marker".into()))
    }
}

struct ScanDecoder {
    maxval: i32,
    range: i32,
    near: i32,
    t1: i32,
    t2: i32,
    t3: i32,
    reset: i32,
    qbpp: i32,
    limit: i32,
    contexts: Vec<JlsContext>,
    run_contexts: [RunContext; 2],
    run_index: usize,
}

impl ScanDecoder {
    fn new(bits_per_sample: u8, near: i32, preset: PresetParams) -> CodecResult<Self> {
        let (maxval, range, t1, t2, t3, reset, qbpp, limit) =
            resolve_coding_params(bits_per_sample, near, preset)?;
        let a_init = ((range + 32) / 64).max(2);
        Ok(Self {
            maxval,
            range,
            near,
            t1,
            t2,
            t3,
            reset,
            qbpp,
            limit,
            contexts: vec![JlsContext::new(a_init); 365],
            run_contexts: [
                RunContext::new(a_init, 0, reset),
                RunContext::new(a_init, 1, reset),
            ],
            run_index: 0,
        })
    }

    fn reset_state(&mut self) {
        let a_init = ((self.range + 32) / 64).max(2);
        self.contexts.fill(JlsContext::new(a_init));
        self.run_contexts = [
            RunContext::new(a_init, 0, self.reset),
            RunContext::new(a_init, 1, self.reset),
        ];
        self.run_index = 0;
    }

    #[inline]
    fn quantize_grad(&self, d: i32) -> i32 {
        if d <= -self.t3 {
            -4
        } else if d <= -self.t2 {
            -3
        } else if d <= -self.t1 {
            -2
        } else if d < -self.near {
            -1
        } else if d <= self.near {
            0
        } else if d < self.t1 {
            1
        } else if d < self.t2 {
            2
        } else if d < self.t3 {
            3
        } else {
            4
        }
    }

    #[inline]
    fn med_predict(ra: i32, rb: i32, rc: i32) -> i32 {
        if rc >= ra.max(rb) {
            ra.min(rb)
        } else if rc <= ra.min(rb) {
            ra.max(rb)
        } else {
            ra + rb - rc
        }
    }

    #[inline]
    fn reconstruct(&self, px: i32, err_val: i32) -> i32 {
        let step = i64::from(2 * self.near + 1);
        let mut rx = i64::from(px) + i64::from(err_val) * step;
        let mod_step = i64::from(self.range) * step;
        let near64 = i64::from(self.near);
        let maxval64 = i64::from(self.maxval);
        if rx < -near64 {
            rx += mod_step;
        } else if rx > maxval64 + near64 {
            rx -= mod_step;
        }
        (rx.clamp(0, maxval64)) as i32
    }

    #[inline]
    fn context_index_and_sign(&self, ra: i32, rb: i32, rc: i32, rd: i32) -> (usize, i32) {
        let mut q1 = self.quantize_grad(rd - rb);
        let mut q2 = self.quantize_grad(rb - rc);
        let mut q3 = self.quantize_grad(rc - ra);
        let sign = if q1 < 0 || (q1 == 0 && q2 < 0) || (q1 == 0 && q2 == 0 && q3 < 0) {
            q1 = -q1;
            q2 = -q2;
            q3 = -q3;
            -1
        } else {
            1
        };
        let q = ((q1 * 9 + q2) * 9 + q3) as usize;
        (q, sign)
    }

    fn decode_regular(
        &mut self,
        reader: &mut JlsBitReader<'_>,
        q: usize,
        sign: i32,
        pred: i32,
    ) -> CodecResult<i32> {
        let ctx = self.contexts[q];
        let k = ctx.golomb_k();
        let px = (pred + sign * i32::from(ctx.c)).clamp(0, self.maxval);
        let mapped = reader.decode_value(k, self.limit, self.qbpp, self.range)?;
        let raw_err = if (mapped & 1) == 0 {
            mapped >> 1
        } else {
            -((mapped >> 1) + 1)
        };
        let err_val = raw_err ^ ctx.error_correction(k, self.near);
        self.contexts[q].update(err_val, self.near, self.reset);
        Ok(self.reconstruct(px, err_val * sign))
    }

    fn decode_ri_sample(
        &mut self,
        reader: &mut JlsBitReader<'_>,
        ra: i32,
        rb: i32,
        ri_type: usize,
    ) -> CodecResult<i32> {
        let ctx = self.run_contexts[ri_type];
        let k = ctx.golomb_k();
        let ri_limit = self.limit - i32::from(J_TABLE[self.run_index]) - 1;
        if ri_limit <= self.qbpp {
            return Err(CodecError::Invalid(
                "jpegls: invalid run-interruption LIMIT".into(),
            ));
        }
        let max_em = self.range.saturating_sub(ctx.ri_type);
        let em_err_val = reader.decode_value(k, ri_limit, self.qbpp, max_em)?;
        let err_val = ctx.decode_err(em_err_val + ctx.ri_type, k);
        self.run_contexts[ri_type].update(err_val, em_err_val);

        if ri_type == 1 {
            Ok(self.reconstruct(ra, err_val))
        } else {
            let sign = if rb >= ra { 1 } else { -1 };
            Ok(self.reconstruct(rb, err_val * sign))
        }
    }

    fn decode_run_count(
        &mut self,
        reader: &mut JlsBitReader<'_>,
        rem: usize,
    ) -> CodecResult<usize> {
        let mut count = 0usize;
        while reader.read_bit()? != 0 {
            let step = 1usize << J_TABLE[self.run_index];
            let take = step.min(rem - count);
            count += take;
            if take == step && self.run_index < 31 {
                self.run_index += 1;
            }
            if count == rem {
                return Ok(count);
            }
        }
        let j_bits = u32::from(J_TABLE[self.run_index]);
        if j_bits > 0 {
            let extra = reader.read_bits(j_bits)? as usize;
            count += extra;
        }
        if count >= rem {
            return Err(CodecError::Invalid(
                "jpegls: incomplete run exceeds scanline width".into(),
            ));
        }
        Ok(count)
    }

    fn decode_line_single(
        &mut self,
        reader: &mut JlsBitReader<'_>,
        prev: &[i32],
        curr: &mut [i32],
        width: usize,
    ) -> CodecResult<()> {
        let mut x = 0usize;
        while x < width {
            let ra = curr[x];
            let rc = prev[x];
            let rb = prev[x + 1];
            let rd = prev[x + 2];
            let (q, sign) = self.context_index_and_sign(ra, rb, rc, rd);
            if q != 0 {
                let pred = Self::med_predict(ra, rb, rc);
                curr[x + 1] = self.decode_regular(reader, q, sign, pred)?;
                x += 1;
            } else {
                let run_len = self.decode_run_count(reader, width - x)?;
                for i in 0..run_len {
                    curr[x + 1 + i] = ra;
                }
                x += run_len;
                if x < width {
                    let rb_ri = prev[x + 1];
                    let ri_type = usize::from((ra - rb_ri).abs() <= self.near);
                    curr[x + 1] = self.decode_ri_sample(reader, ra, rb_ri, ri_type)?;
                    if self.run_index > 0 {
                        self.run_index -= 1;
                    }
                    x += 1;
                }
            }
        }
        Ok(())
    }

    fn decode_line_sample_interleaved(
        &mut self,
        reader: &mut JlsBitReader<'_>,
        prev: &[i32],
        curr: &mut [i32],
        width: usize,
        comps: usize,
    ) -> CodecResult<()> {
        let mut x = 0usize;
        while x < width {
            let mut all_zero = true;
            let mut qs = [0usize; 4];
            let mut signs = [1i32; 4];
            for c in 0..comps {
                let ra = curr[x * comps + c];
                let rc = prev[x * comps + c];
                let rb = prev[(x + 1) * comps + c];
                let rd = prev[(x + 2) * comps + c];
                let (q, sign) = self.context_index_and_sign(ra, rb, rc, rd);
                qs[c] = q;
                signs[c] = sign;
                if q != 0 {
                    all_zero = false;
                }
            }
            if !all_zero {
                for c in 0..comps {
                    let ra = curr[x * comps + c];
                    let rc = prev[x * comps + c];
                    let rb = prev[(x + 1) * comps + c];
                    let pred = Self::med_predict(ra, rb, rc);
                    curr[(x + 1) * comps + c] =
                        self.decode_regular(reader, qs[c], signs[c], pred)?;
                }
                x += 1;
            } else {
                let run_len = self.decode_run_count(reader, width - x)?;
                for i in 0..run_len {
                    for c in 0..comps {
                        curr[(x + 1 + i) * comps + c] = curr[x * comps + c];
                    }
                }
                x += run_len;
                if x < width {
                    for c in 0..comps {
                        let ra = curr[x * comps + c];
                        let rb_ri = prev[(x + 1) * comps + c];
                        curr[(x + 1) * comps + c] = self.decode_ri_sample(reader, ra, rb_ri, 0)?;
                    }
                    if self.run_index > 0 {
                        self.run_index -= 1;
                    }
                    x += 1;
                }
            }
        }
        Ok(())
    }
}

fn read_u16_be(data: &[u8], pos: usize, ctx: &str) -> CodecResult<u16> {
    let bytes = data
        .get(pos..pos + 2)
        .ok_or_else(|| CodecError::Invalid(format!("{ctx}: truncated marker field")))?;
    Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
}

fn read_next_marker(data: &[u8], pos: &mut usize) -> CodecResult<u8> {
    while *pos < data.len() && data[*pos] != MARKER_PREFIX {
        *pos += 1;
    }
    while *pos < data.len() && data[*pos] == MARKER_PREFIX {
        *pos += 1;
    }
    let code = *data
        .get(*pos)
        .ok_or_else(|| CodecError::Invalid("jpegls: truncated marker".into()))?;
    *pos += 1;
    Ok(code)
}

fn read_segment<'a>(data: &'a [u8], pos: &mut usize, ctx: &str) -> CodecResult<&'a [u8]> {
    let len = usize::from(read_u16_be(data, *pos, ctx)?);
    if len < 2 {
        return Err(CodecError::Invalid(format!(
            "{ctx}: invalid marker segment length {len}"
        )));
    }
    let start = *pos + 2;
    let end = start
        .checked_add(len - 2)
        .ok_or_else(|| CodecError::Invalid(format!("{ctx}: segment length overflow")))?;
    let seg = data
        .get(start..end)
        .ok_or_else(|| CodecError::Invalid(format!("{ctx}: truncated marker segment")))?;
    *pos = end;
    Ok(seg)
}

fn apply_inverse_color_transform(
    samples: &mut [i32],
    comps: usize,
    bits_per_sample: u8,
    transform: ColorTransform,
) {
    if transform == ColorTransform::None || (comps != 3 && comps != 4) {
        return;
    }
    let shift = if bits_per_sample <= 8 {
        8usize.saturating_sub(usize::from(bits_per_sample))
    } else {
        16usize.saturating_sub(usize::from(bits_per_sample))
    };
    let range: i32 = if bits_per_sample <= 8 { 256 } else { 65536 };
    let mask = range - 1;

    for px in samples.chunks_exact_mut(comps) {
        let v1 = px[0] << shift;
        let v2 = px[1] << shift;
        let v3 = px[2] << shift;
        let (r, g, b) = match transform {
            ColorTransform::None => (v1, v2, v3),
            ColorTransform::Hp1 => (
                (v1 + v2 - range / 2) & mask,
                v2 & mask,
                (v3 + v2 - range / 2) & mask,
            ),
            ColorTransform::Hp2 => {
                let r = (v1 + v2 - range / 2) & mask;
                let g = v2 & mask;
                let b = (v3 + ((r + g) >> 1) - range / 2) & mask;
                (r, g, b)
            }
            ColorTransform::Hp3 => {
                let g = (v1 - ((v3 + v2) >> 2) + range / 4) & mask;
                let r = (v3 + g - range / 2) & mask;
                let b = (v2 + g - range / 2) & mask;
                (r, g, b)
            }
        };
        px[0] = r >> shift;
        px[1] = g >> shift;
        px[2] = b >> shift;
    }
}

fn write_samples_to_output(
    src: &[i32],
    dst: &mut [u8],
    bytes_per_sample: usize,
    point_transform: u8,
) {
    if bytes_per_sample == 1 {
        for (out_b, &val) in dst.iter_mut().zip(src.iter()) {
            *out_b = (val << point_transform) as u8;
        }
    } else {
        for (chunk, &val) in dst.chunks_exact_mut(2).zip(src.iter()) {
            let shifted = ((val << point_transform) as u16).to_le_bytes();
            chunk[0] = shifted[0];
            chunk[1] = shifted[1];
        }
    }
}

/// Decode an ISO/IEC 14495-1 JPEG-LS bitstream while strictly enforcing `max_output_len`.
pub fn decode_jpegls(data: &[u8], max_output_len: usize) -> CodecResult<(JlsFrameInfo, Vec<u8>)> {
    if data.len() < 4 || data[0] != MARKER_PREFIX || data[1] != MARKER_SOI {
        return Err(CodecError::Invalid("jpegls: missing SOI marker".into()));
    }

    let mut pos = 2usize;
    let mut sof_parsed = false;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bits_per_sample = 0u8;
    let mut components = 0usize;
    let mut comp_ids: Vec<u8> = Vec::new();
    let mut preset = PresetParams::default();
    let mut color_transform = ColorTransform::None;
    let mut restart_interval = 0usize;

    let mut output: Vec<u8> = Vec::new();
    let mut decoded_mask: Vec<bool> = Vec::new();
    let mut first_ilv = InterleaveMode::None;
    let mut first_near = 0u8;
    let mut saw_scan = false;

    loop {
        if pos >= data.len() {
            return Err(CodecError::Invalid(
                "jpegls: unexpected end before EOI".into(),
            ));
        }
        let marker = read_next_marker(data, &mut pos)?;
        match marker {
            MARKER_EOI => {
                if !saw_scan || decoded_mask.len() != components || !decoded_mask.iter().all(|&d| d)
                {
                    return Err(CodecError::Invalid(
                        "jpegls: EOI reached before all components were decoded".into(),
                    ));
                }
                break;
            }
            MARKER_SOF55 => {
                if sof_parsed {
                    return Err(CodecError::Invalid("jpegls: duplicate SOF55 marker".into()));
                }
                let seg = read_segment(data, &mut pos, "jpegls SOF55")?;
                if seg.len() < 6 {
                    return Err(CodecError::Invalid("jpegls: truncated SOF55 header".into()));
                }
                bits_per_sample = seg[0];
                if !(2..=16).contains(&bits_per_sample) {
                    return Err(CodecError::Invalid(format!(
                        "jpegls: bits_per_sample {bits_per_sample} outside 2..=16"
                    )));
                }
                height = usize::from(u16::from_be_bytes([seg[1], seg[2]]));
                width = usize::from(u16::from_be_bytes([seg[3], seg[4]]));
                components = usize::from(seg[5]);
                if width == 0 || height == 0 || components == 0 {
                    return Err(CodecError::Invalid(
                        "jpegls: SOF55 dimensions and component count must be >= 1".into(),
                    ));
                }
                if seg.len() != 6 + components * 3 {
                    return Err(CodecError::Invalid(
                        "jpegls: SOF55 segment length does not match component count".into(),
                    ));
                }
                comp_ids.reserve(components);
                for c in 0..components {
                    let cid = seg[6 + c * 3];
                    let sampling = seg[6 + c * 3 + 1];
                    if sampling != 0x11 {
                        return Err(CodecError::Unsupported(format!(
                            "jpegls: subsampled component sampling 0x{sampling:02x} is unsupported"
                        )));
                    }
                    comp_ids.push(cid);
                }

                let bytes_per_sample = if bits_per_sample <= 8 { 1usize } else { 2usize };
                let total_bytes = width
                    .checked_mul(height)
                    .and_then(|v| v.checked_mul(components))
                    .and_then(|v| v.checked_mul(bytes_per_sample))
                    .ok_or_else(|| {
                        CodecError::Invalid("jpegls: decoded byte size overflow".into())
                    })?;
                if total_bytes > max_output_len {
                    return Err(CodecError::Invalid(format!(
                        "jpegls: decoded output {total_bytes} bytes exceeds limit {max_output_len}"
                    )));
                }
                output = try_zeroed_vec(total_bytes, "jpegls decode")?;
                decoded_mask = vec![false; components];
                sof_parsed = true;
            }
            MARKER_LSE => {
                let seg = read_segment(data, &mut pos, "jpegls LSE")?;
                let id = *seg
                    .first()
                    .ok_or_else(|| CodecError::Invalid("jpegls: empty LSE marker".into()))?;
                match id {
                    1 => {
                        if seg.len() != 11 {
                            return Err(CodecError::Invalid(
                                "jpegls: LSE type 1 must have 11-byte payload".into(),
                            ));
                        }
                        preset.maxval = i32::from(u16::from_be_bytes([seg[1], seg[2]]));
                        preset.t1 = i32::from(u16::from_be_bytes([seg[3], seg[4]]));
                        preset.t2 = i32::from(u16::from_be_bytes([seg[5], seg[6]]));
                        preset.t3 = i32::from(u16::from_be_bytes([seg[7], seg[8]]));
                        preset.reset = i32::from(u16::from_be_bytes([seg[9], seg[10]]));
                    }
                    other => {
                        return Err(CodecError::Unsupported(format!(
                            "jpegls: LSE extension id {other} is unsupported"
                        )));
                    }
                }
            }
            MARKER_DRI => {
                let seg = read_segment(data, &mut pos, "jpegls DRI")?;
                restart_interval = match seg.len() {
                    2 => usize::from(u16::from_be_bytes([seg[0], seg[1]])),
                    4 => usize::try_from(u32::from_be_bytes([seg[0], seg[1], seg[2], seg[3]]))
                        .map_err(|_| CodecError::Invalid("jpegls: DRI overflow".into()))?,
                    _ => {
                        return Err(CodecError::Invalid(
                            "jpegls: invalid DRI segment length".into(),
                        ));
                    }
                };
            }
            MARKER_APP8 => {
                let seg = read_segment(data, &mut pos, "jpegls APP8")?;
                if seg.len() == 5 && &seg[..4] == b"mrfx" {
                    color_transform = ColorTransform::from_u8(seg[4])?;
                }
            }
            MARKER_APP0..=MARKER_APP15 | MARKER_COM => {
                let _ = read_segment(data, &mut pos, "jpegls metadata")?;
            }
            MARKER_SOS => {
                if !sof_parsed {
                    return Err(CodecError::Invalid(
                        "jpegls: SOS appeared before SOF55".into(),
                    ));
                }
                let seg = read_segment(data, &mut pos, "jpegls SOS")?;
                if seg.is_empty() {
                    return Err(CodecError::Invalid("jpegls: empty SOS header".into()));
                }
                let ns = usize::from(seg[0]);
                if ns == 0 || seg.len() != 1 + ns * 2 + 3 {
                    return Err(CodecError::Invalid(
                        "jpegls: invalid SOS header length".into(),
                    ));
                }
                let mut scan_comp_indices = Vec::with_capacity(ns);
                for s in 0..ns {
                    let cid = seg[1 + s * 2];
                    let tm = seg[1 + s * 2 + 1];
                    if tm != 0 {
                        return Err(CodecError::Unsupported(
                            "jpegls: mapping tables (Tm != 0) are unsupported".into(),
                        ));
                    }
                    let c_idx = comp_ids.iter().position(|&id| id == cid).ok_or_else(|| {
                        CodecError::Invalid(format!("jpegls: unknown scan component id {cid}"))
                    })?;
                    if scan_comp_indices.contains(&c_idx) || decoded_mask[c_idx] {
                        return Err(CodecError::Invalid(format!(
                            "jpegls: duplicate component id {cid} in scans"
                        )));
                    }
                    scan_comp_indices.push(c_idx);
                }
                let near = seg[1 + ns * 2];
                let ilv = InterleaveMode::from_u8(seg[1 + ns * 2 + 1])?;
                let point_transform = seg[1 + ns * 2 + 2] & 0x0F;
                if point_transform >= bits_per_sample {
                    return Err(CodecError::Invalid(
                        "jpegls: point transform exceeds sample bit depth".into(),
                    ));
                }
                if ilv == InterleaveMode::None && ns != 1 {
                    return Err(CodecError::Invalid(
                        "jpegls: ILV_NONE scan must contain exactly 1 component".into(),
                    ));
                }
                if ilv != InterleaveMode::None && (ns != components || components > 4) {
                    return Err(CodecError::Invalid(
                        "jpegls: interleaved scan must include all components (max 4)".into(),
                    ));
                }
                if !saw_scan {
                    first_ilv = ilv;
                    first_near = near;
                    saw_scan = true;
                } else if ilv != first_ilv {
                    return Err(CodecError::Invalid(
                        "jpegls: mixed interleave modes across scans are unsupported".into(),
                    ));
                }

                let bytes_per_sample = if bits_per_sample <= 8 { 1usize } else { 2usize };
                let effective_bpp = bits_per_sample - point_transform;
                let mut decoder = ScanDecoder::new(effective_bpp, i32::from(near), preset)?;
                let mut reader = JlsBitReader::new(data, pos);

                match ilv {
                    InterleaveMode::None => {
                        let c_idx = scan_comp_indices[0];
                        let stride = width + 4;
                        let mut line_buf = vec![0i32; 2 * stride];
                        let plane_bytes = width * height * bytes_per_sample;
                        let plane_offset = c_idx * plane_bytes;
                        let mut rst_counter = 0usize;

                        for y in 0..height {
                            if restart_interval > 0 && y > 0 && (y % restart_interval) == 0 {
                                let rst = MARKER_RST0 + ((rst_counter % 8) as u8);
                                reader.align_for_restart(rst)?;
                                rst_counter += 1;
                                decoder.reset_state();
                                line_buf.fill(0);
                            }
                            let (prev_off, curr_off) = if (y & 1) == 0 {
                                (0, stride)
                            } else {
                                (stride, 0)
                            };
                            // prev_slice has offset +1 compared to C (`prev[0]` is `x = -1`).
                            line_buf[prev_off + width + 1] = line_buf[prev_off + width];
                            line_buf[curr_off] = line_buf[prev_off + 1];

                            let (first, second) = line_buf.split_at_mut(stride);
                            let (prev_slice, curr_slice) = if (y & 1) == 0 {
                                (&*first, second)
                            } else {
                                (&*second, first)
                            };
                            decoder.decode_line_single(
                                &mut reader,
                                prev_slice,
                                curr_slice,
                                width,
                            )?;
                            let dst_start = plane_offset + y * width * bytes_per_sample;
                            let dst_end = dst_start + width * bytes_per_sample;
                            write_samples_to_output(
                                &curr_slice[1..1 + width],
                                &mut output[dst_start..dst_end],
                                bytes_per_sample,
                                point_transform,
                            );
                        }
                        decoded_mask[c_idx] = true;
                    }
                    InterleaveMode::Line => {
                        let comp_stride = width + 4;
                        let half = components * comp_stride;
                        let mut line_buf = vec![0i32; 2 * half];
                        let mut run_indices = vec![0usize; components];
                        let mut row_interleaved = if components == 3 || components == 4 {
                            vec![0i32; width * components]
                        } else {
                            Vec::new()
                        };
                        let mut rst_counter = 0usize;

                        for y in 0..height {
                            if restart_interval > 0 && y > 0 && (y % restart_interval) == 0 {
                                let rst = MARKER_RST0 + ((rst_counter % 8) as u8);
                                reader.align_for_restart(rst)?;
                                rst_counter += 1;
                                decoder.reset_state();
                                line_buf.fill(0);
                                run_indices.fill(0);
                            }
                            let (prev_all_off, curr_all_off) =
                                if (y & 1) == 0 { (0, half) } else { (half, 0) };
                            for c in 0..components {
                                let p_base = prev_all_off + c * comp_stride;
                                let c_base = curr_all_off + c * comp_stride;
                                line_buf[p_base + width + 1] = line_buf[p_base + width];
                                line_buf[c_base] = line_buf[p_base + 1];
                            }
                            let (first, second) = line_buf.split_at_mut(half);
                            let (prev_all, curr_all) = if (y & 1) == 0 {
                                (&*first, second)
                            } else {
                                (&*second, first)
                            };
                            for c in 0..components {
                                decoder.run_index = run_indices[c];
                                let p_base = c * comp_stride;
                                let prev_c = &prev_all[p_base..p_base + comp_stride];
                                let curr_c = &mut curr_all[p_base..p_base + comp_stride];
                                decoder.decode_line_single(&mut reader, prev_c, curr_c, width)?;
                                run_indices[c] = decoder.run_index;
                            }
                            // Match CharLS ILV_LINE output layout: pixel-interleaved for 3/4 comps,
                            // line-interleaved `[H, C, W]` otherwise.
                            if components == 3 || components == 4 {
                                for x in 0..width {
                                    for c in 0..components {
                                        row_interleaved[x * components + c] =
                                            curr_all[c * comp_stride + 1 + x];
                                    }
                                }
                                apply_inverse_color_transform(
                                    &mut row_interleaved,
                                    components,
                                    bits_per_sample,
                                    color_transform,
                                );
                                let dst_start = y * width * components * bytes_per_sample;
                                let dst_end = dst_start + width * components * bytes_per_sample;
                                write_samples_to_output(
                                    &row_interleaved,
                                    &mut output[dst_start..dst_end],
                                    bytes_per_sample,
                                    point_transform,
                                );
                            } else {
                                for c in 0..components {
                                    let p_base = c * comp_stride;
                                    let dst_start = (y * components + c) * width * bytes_per_sample;
                                    let dst_end = dst_start + width * bytes_per_sample;
                                    write_samples_to_output(
                                        &curr_all[p_base + 1..p_base + 1 + width],
                                        &mut output[dst_start..dst_end],
                                        bytes_per_sample,
                                        point_transform,
                                    );
                                }
                            }
                        }
                        decoded_mask.fill(true);
                    }
                    InterleaveMode::Sample => {
                        let stride = (width + 4) * components;
                        let mut line_buf = vec![0i32; 2 * stride];
                        let mut row_out = if color_transform != ColorTransform::None {
                            vec![0i32; width * components]
                        } else {
                            Vec::new()
                        };
                        let mut rst_counter = 0usize;

                        for y in 0..height {
                            if restart_interval > 0 && y > 0 && (y % restart_interval) == 0 {
                                let rst = MARKER_RST0 + ((rst_counter % 8) as u8);
                                reader.align_for_restart(rst)?;
                                rst_counter += 1;
                                decoder.reset_state();
                                line_buf.fill(0);
                            }
                            let (prev_off, curr_off) = if (y & 1) == 0 {
                                (0, stride)
                            } else {
                                (stride, 0)
                            };
                            for c in 0..components {
                                line_buf[prev_off + (width + 1) * components + c] =
                                    line_buf[prev_off + width * components + c];
                                line_buf[curr_off + c] = line_buf[prev_off + components + c];
                            }
                            let (first, second) = line_buf.split_at_mut(stride);
                            let (prev_slice, curr_slice) = if (y & 1) == 0 {
                                (&*first, second)
                            } else {
                                (&*second, first)
                            };
                            decoder.decode_line_sample_interleaved(
                                &mut reader,
                                prev_slice,
                                curr_slice,
                                width,
                                components,
                            )?;
                            let dst_start = y * width * components * bytes_per_sample;
                            let dst_end = dst_start + width * components * bytes_per_sample;
                            if color_transform != ColorTransform::None {
                                row_out.copy_from_slice(
                                    &curr_slice[components..components + width * components],
                                );
                                apply_inverse_color_transform(
                                    &mut row_out,
                                    components,
                                    bits_per_sample,
                                    color_transform,
                                );
                                write_samples_to_output(
                                    &row_out,
                                    &mut output[dst_start..dst_end],
                                    bytes_per_sample,
                                    point_transform,
                                );
                            } else {
                                write_samples_to_output(
                                    &curr_slice[components..components + width * components],
                                    &mut output[dst_start..dst_end],
                                    bytes_per_sample,
                                    point_transform,
                                );
                            }
                        }
                        decoded_mask.fill(true);
                    }
                }

                pos = reader.finish_scan()?;
            }
            other => {
                return Err(CodecError::Unsupported(format!(
                    "jpegls: unsupported marker 0xFF{other:02X}"
                )));
            }
        }
    }

    Ok((
        JlsFrameInfo {
            width: width as u32,
            height: height as u32,
            bits_per_sample,
            components: components as u8,
            interleave: first_ilv,
            near: first_near,
            color_transform,
        },
        output,
    ))
}

fn validate_fcidecomp_cd_values_pre(client_data: &[u32], max_output_len: usize) -> CodecResult<()> {
    match client_data.len() {
        0 => Ok(()),
        FCIDECOMP_USER_NPARAMS => {
            let bpp = client_data[0];
            let comps = client_data[1];
            let ilv = client_data[2];
            if bpp != 0 && !(2..=16).contains(&bpp) {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: cd_values bit_per_sample {bpp} outside 2..=16"
                )));
            }
            if comps != 0 && comps > FCIDECOMP_MAX_COMPONENTS {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: cd_values components {comps} outside 1..={FCIDECOMP_MAX_COMPONENTS}"
                )));
            }
            if ilv > 2 {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: invalid interleave mode {ilv}"
                )));
            }
            Ok(())
        }
        FCIDECOMP_FULL_NPARAMS => {
            let data_bytes = client_data[0];
            let comps = client_data[1];
            let lines = client_data[2];
            let samples = client_data[3];
            let bpp = client_data[4];
            let param_comps = client_data[5];
            let ilv = client_data[6];

            if data_bytes != 1 && data_bytes != 2 {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: cd_values[0] dataBytes must be 1 or 2, got {data_bytes}"
                )));
            }
            if !(1..=FCIDECOMP_MAX_COMPONENTS).contains(&comps) || lines == 0 || samples == 0 {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: invalid cd_values dimensions [{comps}, {lines}, {samples}]"
                )));
            }
            let pixels = usize::try_from(lines)
                .ok()
                .and_then(|l| usize::try_from(samples).ok().and_then(|s| l.checked_mul(s)))
                .ok_or_else(|| CodecError::Invalid("fcidecomp: pixel count overflow".into()))?;
            if pixels < FCIDECOMP_MIN_PIXELS {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: pixel count {pixels} below minimum {FCIDECOMP_MIN_PIXELS}"
                )));
            }
            let declared_bytes = pixels
                .checked_mul(usize::try_from(comps).unwrap_or(usize::MAX))
                .and_then(|p| p.checked_mul(usize::try_from(data_bytes).unwrap_or(usize::MAX)))
                .ok_or_else(|| CodecError::Invalid("fcidecomp: byte count overflow".into()))?;
            if declared_bytes > max_output_len {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: declared chunk size {declared_bytes} bytes exceeds limit {max_output_len}"
                )));
            }
            if bpp != 0 && !(2..=16).contains(&bpp) {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: cd_values bit_per_sample {bpp} outside 2..=16"
                )));
            }
            if param_comps != 0 && param_comps != comps {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: cd_values component mismatch ({param_comps} != {comps})"
                )));
            }
            if ilv > 2 {
                return Err(CodecError::Invalid(format!(
                    "fcidecomp: invalid interleave mode {ilv}"
                )));
            }
            Ok(())
        }
        other => Err(CodecError::Invalid(format!(
            "fcidecomp: expected 0, 9, or 13 cd_values, got {other}"
        ))),
    }
}

fn validate_fcidecomp_post(
    info: &JlsFrameInfo,
    client_data: &[u32],
    element_size: usize,
) -> CodecResult<()> {
    let stream_bytes_per_sample = if info.bits_per_sample <= 8 { 1 } else { 2 };
    if client_data.len() == FCIDECOMP_FULL_NPARAMS {
        if usize::try_from(client_data[0]).ok() != Some(stream_bytes_per_sample) {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values dataBytes {} does not match bitstream sample width {stream_bytes_per_sample}",
                client_data[0]
            )));
        }
        if element_size != 0 && element_size != stream_bytes_per_sample {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: dataset element size {element_size} does not match bitstream sample width {stream_bytes_per_sample}"
            )));
        }
        if client_data[1] != u32::from(info.components)
            || client_data[2] != info.height
            || client_data[3] != info.width
        {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values dims [{}, {}, {}] do not match JPEG-LS frame [{}, {}, {}]",
                client_data[1],
                client_data[2],
                client_data[3],
                info.components,
                info.height,
                info.width
            )));
        }
        if client_data[4] != 0 && client_data[4] != u32::from(info.bits_per_sample) {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values bit_per_sample {} does not match bitstream {}",
                client_data[4], info.bits_per_sample
            )));
        }
        if client_data[6] != (info.interleave as u32) {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values interleave {} does not match bitstream {}",
                client_data[6], info.interleave as u32
            )));
        }
        if client_data[7] != u32::from(info.near) {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values near {} does not match bitstream {}",
                client_data[7], info.near
            )));
        }
    } else if client_data.len() == FCIDECOMP_USER_NPARAMS {
        if client_data[0] != 0 && client_data[0] != u32::from(info.bits_per_sample) {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values bit_per_sample {} does not match bitstream {}",
                client_data[0], info.bits_per_sample
            )));
        }
        if client_data[1] != 0 && client_data[1] != u32::from(info.components) {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values components {} does not match bitstream {}",
                client_data[1], info.components
            )));
        }
        if client_data[2] != (info.interleave as u32) {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values interleave {} does not match bitstream {}",
                client_data[2], info.interleave as u32
            )));
        }
        if client_data[3] != u32::from(info.near) {
            return Err(CodecError::Invalid(format!(
                "fcidecomp: cd_values near {} does not match bitstream {}",
                client_data[3], info.near
            )));
        }
    }
    Ok(())
}

/// Decompress an HDF5 `FILTER_FCIDECOMP` chunk, validating `cd_values` against
/// `max_output_len` before allocating and verifying decoded frame metadata.
pub fn decompress_fcidecomp(
    data: &[u8],
    client_data: &[u32],
    element_size: usize,
    max_output_len: usize,
) -> CodecResult<Vec<u8>> {
    validate_fcidecomp_cd_values_pre(client_data, max_output_len)?;
    let (info, decoded) = decode_jpegls(data, max_output_len)?;
    validate_fcidecomp_post(&info, client_data, element_size)?;
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct JlsBitWriter {
        out: Vec<u8>,
        acc: u32,
        bits_used: u32,
    }

    impl JlsBitWriter {
        fn new() -> Self {
            Self {
                out: Vec::new(),
                acc: 0,
                bits_used: 0,
            }
        }

        fn write_bits(&mut self, value: u32, count: u32) {
            for shift in (0..count).rev() {
                let bit = (value >> shift) & 1;
                self.acc = (self.acc << 1) | bit;
                self.bits_used += 1;
                if self.bits_used == 8 {
                    let byte = self.acc as u8;
                    self.out.push(byte);
                    self.acc = 0;
                    if byte == 0xFF {
                        // JPEG-LS bit-stuffing: emit a 0 bit as the MSB of the next byte.
                        self.bits_used = 1;
                    } else {
                        self.bits_used = 0;
                    }
                }
            }
        }

        fn encode_mapped(&mut self, k: i32, mapped: i32, limit: i32, qbpp: i32) {
            let high = mapped >> k;
            let esc = limit - qbpp - 1;
            if high < esc {
                for _ in 0..high {
                    self.write_bits(0, 1);
                }
                self.write_bits(1, 1);
                if k > 0 {
                    self.write_bits((mapped & ((1 << k) - 1)) as u32, k as u32);
                }
            } else {
                for _ in 0..esc {
                    self.write_bits(0, 1);
                }
                self.write_bits(1, 1);
                self.write_bits(((mapped - 1) & ((1 << qbpp) - 1)) as u32, qbpp as u32);
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bits_used > 0 {
                let byte = (self.acc << (8 - self.bits_used)) as u8;
                self.out.push(byte);
            }
            self.out
        }
    }

    fn modulo_range(mut e: i32, range: i32) -> i32 {
        if e < 0 {
            e += range;
        }
        if e >= (range + 1) / 2 {
            e -= range;
        }
        e
    }

    /// Minimal lossless ISO 14495-1 encoder for roundtrip verification in tests.
    fn encode_lossless_jpegls(
        width: u16,
        height: u16,
        bits_per_sample: u8,
        planes: &[&[i32]],
        ilv: InterleaveMode,
        preset: PresetParams,
    ) -> Vec<u8> {
        let comps = planes.len() as u8;
        let mut out = vec![0xFF, MARKER_SOI];
        // SOF55
        let sof_len = (8 + 3 * usize::from(comps)) as u16;
        out.extend_from_slice(&[0xFF, MARKER_SOF55]);
        out.extend_from_slice(&sof_len.to_be_bytes());
        out.push(bits_per_sample);
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.push(comps);
        for c in 1..=comps {
            out.extend_from_slice(&[c, 0x11, 0]);
        }

        if preset.maxval != 0 || preset.t1 != 0 || preset.reset != 0 {
            out.extend_from_slice(&[0xFF, MARKER_LSE]);
            out.extend_from_slice(&13u16.to_be_bytes());
            out.push(1);
            out.extend_from_slice(&(preset.maxval as u16).to_be_bytes());
            out.extend_from_slice(&(preset.t1 as u16).to_be_bytes());
            out.extend_from_slice(&(preset.t2 as u16).to_be_bytes());
            out.extend_from_slice(&(preset.t3 as u16).to_be_bytes());
            out.extend_from_slice(&(preset.reset as u16).to_be_bytes());
        }

        let w = usize::from(width);
        let h = usize::from(height);
        let encode_plane_set = |out: &mut Vec<u8>, scan_comps: &[usize]| {
            let ns = scan_comps.len() as u8;
            let sos_len = (6 + 2 * usize::from(ns)) as u16;
            out.extend_from_slice(&[0xFF, MARKER_SOS]);
            out.extend_from_slice(&sos_len.to_be_bytes());
            out.push(ns);
            for &c in scan_comps {
                out.push((c + 1) as u8);
                out.push(0);
            }
            out.push(0); // NEAR = 0
            out.push(ilv as u8);
            out.push(0); // POINT = 0

            let mut state = ScanDecoder::new(bits_per_sample, 0, preset).unwrap();
            let mut bw = JlsBitWriter::new();
            let stride = w + 4;
            let mut prev_all = vec![0i32; scan_comps.len() * stride];
            let mut curr_all = vec![0i32; scan_comps.len() * stride];
            let mut run_indices = vec![0usize; scan_comps.len()];

            for y in 0..h {
                if ilv == InterleaveMode::Sample {
                    for sc_idx in 0..scan_comps.len() {
                        let base = sc_idx * stride;
                        prev_all[base + w + 1] = prev_all[base + w];
                        curr_all[base] = prev_all[base + 1];
                    }
                    let mut x = 0usize;
                    while x < w {
                        let mut all_zero = true;
                        let mut qs = [0usize; 4];
                        let mut signs = [1i32; 4];
                        for sc_idx in 0..scan_comps.len() {
                            let base = sc_idx * stride;
                            let ra = curr_all[base + x];
                            let rc = prev_all[base + x];
                            let rb = prev_all[base + x + 1];
                            let rd = prev_all[base + x + 2];
                            let (q, sign) = state.context_index_and_sign(ra, rb, rc, rd);
                            qs[sc_idx] = q;
                            signs[sc_idx] = sign;
                            if q != 0 {
                                all_zero = false;
                            }
                        }
                        if !all_zero {
                            for (sc_idx, &c) in scan_comps.iter().enumerate() {
                                let base = sc_idx * stride;
                                let ra = curr_all[base + x];
                                let rc = prev_all[base + x];
                                let rb = prev_all[base + x + 1];
                                let sample = planes[c][y * w + x];
                                curr_all[base + x + 1] = sample;
                                let ctx = state.contexts[qs[sc_idx]];
                                let k = ctx.golomb_k();
                                let px = (ScanDecoder::med_predict(ra, rb, rc)
                                    + signs[sc_idx] * i32::from(ctx.c))
                                .clamp(0, state.maxval);
                                let err = modulo_range((sample - px) * signs[sc_idx], state.range);
                                let merr_in = err ^ ctx.error_correction(k, 0);
                                let mapped = if merr_in >= 0 {
                                    2 * merr_in
                                } else {
                                    -2 * merr_in - 1
                                };
                                bw.encode_mapped(k, mapped, state.limit, state.qbpp);
                                state.contexts[qs[sc_idx]].update(err, 0, state.reset);
                            }
                            x += 1;
                        } else {
                            let mut run_len = 0usize;
                            while x + run_len < w
                                && scan_comps.iter().enumerate().all(|(sc_idx, &c)| {
                                    let base = sc_idx * stride;
                                    planes[c][y * w + x + run_len] == curr_all[base + x]
                                })
                            {
                                for sc_idx in 0..scan_comps.len() {
                                    let base = sc_idx * stride;
                                    curr_all[base + x + 1 + run_len] = curr_all[base + x];
                                }
                                run_len += 1;
                            }
                            let eol = x + run_len == w;
                            let mut rem_run = run_len;
                            while rem_run >= (1usize << J_TABLE[state.run_index]) {
                                bw.write_bits(1, 1);
                                rem_run -= 1usize << J_TABLE[state.run_index];
                                if state.run_index < 31 {
                                    state.run_index += 1;
                                }
                            }
                            if eol {
                                if rem_run > 0 {
                                    bw.write_bits(1, 1);
                                }
                            } else {
                                bw.write_bits(0, 1);
                                let jb = u32::from(J_TABLE[state.run_index]);
                                if jb > 0 {
                                    bw.write_bits(rem_run as u32, jb);
                                }
                                let ri_x = x + run_len;
                                for (sc_idx, &c) in scan_comps.iter().enumerate() {
                                    let base = sc_idx * stride;
                                    let ra = curr_all[base + ri_x];
                                    let rb_ri = prev_all[base + ri_x + 1];
                                    let sample = planes[c][y * w + ri_x];
                                    curr_all[base + ri_x + 1] = sample;
                                    let rctx = state.run_contexts[0];
                                    let k = rctx.golomb_k();
                                    let sign = if rb_ri >= ra { 1 } else { -1 };
                                    let err = modulo_range((sample - rb_ri) * sign, state.range);
                                    let map = (k == 0 && err > 0 && 2 * rctx.nn < rctx.n)
                                        || (err < 0 && (k != 0 || 2 * rctx.nn >= rctx.n));
                                    let em_err = 2 * err.abs() - i32::from(map);
                                    bw.encode_mapped(
                                        k,
                                        em_err,
                                        state.limit - i32::from(J_TABLE[state.run_index]) - 1,
                                        state.qbpp,
                                    );
                                    state.run_contexts[0].update(err, em_err);
                                }
                                if state.run_index > 0 {
                                    state.run_index -= 1;
                                }
                                x += run_len + 1;
                                continue;
                            }
                            x += run_len;
                        }
                    }
                    std::mem::swap(&mut prev_all, &mut curr_all);
                    continue;
                }
                for (sc_idx, &c) in scan_comps.iter().enumerate() {
                    let base = sc_idx * stride;
                    prev_all[base + w + 1] = prev_all[base + w];
                    curr_all[base] = prev_all[base + 1];
                    state.run_index = run_indices[sc_idx];
                    let mut x = 0usize;
                    while x < w {
                        let ra = curr_all[base + x];
                        let rc = prev_all[base + x];
                        let rb = prev_all[base + x + 1];
                        let rd = prev_all[base + x + 2];
                        let (q, sign) = state.context_index_and_sign(ra, rb, rc, rd);
                        if q != 0 {
                            let sample = planes[c][y * w + x];
                            curr_all[base + x + 1] = sample;
                            let ctx = state.contexts[q];
                            let k = ctx.golomb_k();
                            let px = (ScanDecoder::med_predict(ra, rb, rc)
                                + sign * i32::from(ctx.c))
                            .clamp(0, state.maxval);
                            let err = modulo_range((sample - px) * sign, state.range);
                            let merr_in = err ^ ctx.error_correction(k, 0);
                            let mapped = if merr_in >= 0 {
                                2 * merr_in
                            } else {
                                -2 * merr_in - 1
                            };
                            bw.encode_mapped(k, mapped, state.limit, state.qbpp);
                            state.contexts[q].update(err, 0, state.reset);
                            x += 1;
                        } else {
                            let mut run_len = 0usize;
                            while x + run_len < w && planes[c][y * w + x + run_len] == ra {
                                curr_all[base + x + 1 + run_len] = ra;
                                run_len += 1;
                            }
                            let eol = x + run_len == w;
                            let mut rem_run = run_len;
                            while rem_run >= (1usize << J_TABLE[state.run_index]) {
                                bw.write_bits(1, 1);
                                rem_run -= 1usize << J_TABLE[state.run_index];
                                if state.run_index < 31 {
                                    state.run_index += 1;
                                }
                            }
                            if eol {
                                if rem_run > 0 {
                                    bw.write_bits(1, 1);
                                }
                            } else {
                                bw.write_bits(0, 1);
                                let jb = u32::from(J_TABLE[state.run_index]);
                                if jb > 0 {
                                    bw.write_bits(rem_run as u32, jb);
                                }
                                let ri_x = x + run_len;
                                let sample = planes[c][y * w + ri_x];
                                curr_all[base + ri_x + 1] = sample;
                                let rb_ri = prev_all[base + ri_x + 1];
                                let ri_type = usize::from(ra == rb_ri);
                                let rctx = state.run_contexts[ri_type];
                                let k = rctx.golomb_k();
                                let sign = if ri_type == 1 || rb_ri >= ra { 1 } else { -1 };
                                let px = if ri_type == 1 { ra } else { rb_ri };
                                let err = modulo_range((sample - px) * sign, state.range);
                                let map = (k == 0 && err > 0 && 2 * rctx.nn < rctx.n)
                                    || (err < 0 && (k != 0 || 2 * rctx.nn >= rctx.n));
                                let em_err = 2 * err.abs() - rctx.ri_type - i32::from(map);
                                bw.encode_mapped(
                                    k,
                                    em_err,
                                    state.limit - i32::from(J_TABLE[state.run_index]) - 1,
                                    state.qbpp,
                                );
                                state.run_contexts[ri_type].update(err, em_err);
                                if state.run_index > 0 {
                                    state.run_index -= 1;
                                }
                                x += run_len + 1;
                                continue;
                            }
                            x += run_len;
                        }
                    }
                    run_indices[sc_idx] = state.run_index;
                }
                std::mem::swap(&mut prev_all, &mut curr_all);
            }
            out.extend_from_slice(&bw.finish());
        };

        if ilv == InterleaveMode::None {
            for c in 0..planes.len() {
                encode_plane_set(&mut out, &[c]);
            }
        } else {
            let all: Vec<usize> = (0..planes.len()).collect();
            encode_plane_set(&mut out, &all);
        }
        out.extend_from_slice(&[0xFF, MARKER_EOI]);
        out
    }

    #[test]
    fn roundtrip_8bit_and_12bit_and_16bit_lossless_jpegls() {
        // 8-bit single-component image with runs, gradients, and 0xFF-heavy byte patterns
        let w = 17u16;
        let h = 13u16;
        let mut p8 = Vec::with_capacity(usize::from(w) * usize::from(h));
        for y in 0..h {
            for x in 0..w {
                if y == 3 || (x > 4 && x < 12 && y == 7) {
                    p8.push(255);
                } else {
                    p8.push(i32::from((x * 19 + y * 31) % 256));
                }
            }
        }
        let jls8 = encode_lossless_jpegls(
            w,
            h,
            8,
            &[&p8],
            InterleaveMode::None,
            PresetParams::default(),
        );
        let (info8, dec8) = decode_jpegls(&jls8, p8.len()).unwrap();
        assert_eq!(info8.width, 17);
        assert_eq!(info8.height, 13);
        assert_eq!(info8.bits_per_sample, 8);
        assert_eq!(dec8, p8.iter().map(|&v| v as u8).collect::<Vec<u8>>());

        // 12-bit FCI-like radiance tile (16-bit LE output)
        let p12: Vec<i32> = (0..(usize::from(w) * usize::from(h)))
            .map(|i| ((i * 137 + (i / 17) * 53) & 0x0FFF) as i32)
            .collect();
        let jls12 = encode_lossless_jpegls(
            w,
            h,
            12,
            &[&p12],
            InterleaveMode::None,
            PresetParams::default(),
        );
        let cd12 = [2, 1, u32::from(h), u32::from(w), 12, 1, 0, 0, 0, 0, 0, 0, 0];
        let dec12 = decompress_fcidecomp(&jls12, &cd12, 2, p12.len() * 2).unwrap();
        let exp12: Vec<u8> = p12.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect();
        assert_eq!(dec12, exp12);

        // 16-bit full-range with custom LSE thresholds
        let p16: Vec<i32> = (0..(usize::from(w) * usize::from(h)))
            .map(|i| ((i * 997) & 0xFFFF) as i32)
            .collect();
        let jls16 = encode_lossless_jpegls(
            w,
            h,
            16,
            &[&p16],
            InterleaveMode::None,
            PresetParams {
                maxval: 65535,
                t1: 18,
                t2: 67,
                t3: 276,
                reset: 64,
            },
        );
        let cd16 = [
            2,
            1,
            u32::from(h),
            u32::from(w),
            16,
            1,
            0,
            0,
            65535,
            18,
            67,
            276,
            64,
        ];
        let dec16 = decompress_fcidecomp(&jls16, &cd16, 2, p16.len() * 2).unwrap();
        let exp16: Vec<u8> = p16.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect();
        assert_eq!(dec16, exp16);
    }

    #[test]
    fn roundtrip_multi_component_planar_and_line_interleaved() {
        let w = 8u16;
        let h = 6u16;
        let n = usize::from(w) * usize::from(h);
        let c0: Vec<i32> = (0..n).map(|i| ((i * 11) % 256) as i32).collect();
        let c1: Vec<i32> = (0..n).map(|i| ((i * 23 + 7) % 256) as i32).collect();
        let c2: Vec<i32> = (0..n).map(|i| ((i * 41 + 99) % 256) as i32).collect();

        // Planar ILV_NONE (3 components -> [C, H, W])
        let jls_planar = encode_lossless_jpegls(
            w,
            h,
            8,
            &[&c0, &c1, &c2],
            InterleaveMode::None,
            PresetParams::default(),
        );
        let cd_planar = [1, 3, u32::from(h), u32::from(w), 8, 3, 0, 0, 0, 0, 0, 0, 0];
        let dec_planar = decompress_fcidecomp(&jls_planar, &cd_planar, 1, n * 3).unwrap();
        let exp_planar: Vec<u8> = c0
            .iter()
            .chain(c1.iter())
            .chain(c2.iter())
            .map(|&v| v as u8)
            .collect();
        assert_eq!(dec_planar, exp_planar);

        // ILV_LINE (3 components -> CharLS outputs [H, W, C])
        let jls_line = encode_lossless_jpegls(
            w,
            h,
            8,
            &[&c0, &c1, &c2],
            InterleaveMode::Line,
            PresetParams::default(),
        );
        let cd_line = [1, 3, u32::from(h), u32::from(w), 8, 3, 1, 0, 0, 0, 0, 0, 0];
        let dec_line = decompress_fcidecomp(&jls_line, &cd_line, 1, n * 3).unwrap();
        let mut exp_interleaved = Vec::with_capacity(n * 3);
        for i in 0..n {
            exp_interleaved.push(c0[i] as u8);
            exp_interleaved.push(c1[i] as u8);
            exp_interleaved.push(c2[i] as u8);
        }
        assert_eq!(dec_line, exp_interleaved);
    }

    #[test]
    fn rejects_invalid_cd_values_and_oversized_headers() {
        // Huge SOF55 dimensions must be rejected before allocation.
        let bomb = [
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF55,
            0x00,
            0x0B,
            16,
            0xFF,
            0xFF,
            0xFF,
            0xFF,
            1,
            1,
            0x11,
            0,
            0xFF,
            MARKER_EOI,
        ];
        assert!(decode_jpegls(&bomb, 4096).is_err());

        // Huge cd_values dims rejected before reading bitstream.
        let bad_cd = [2, 1, 4096, 4096, 16, 1, 0, 0, 0, 0, 0, 0, 0];
        assert!(decompress_fcidecomp(&bomb, &bad_cd, 2, 4096).is_err());

        // Wrong cd_values length
        assert!(decompress_fcidecomp(&bomb, &[1, 2, 3], 1, 4096).is_err());
    }

    #[test]
    fn decodes_sample_interleaved_with_app8_color_transform() {
        // 4x4 8-bit 3-component image with ILV_SAMPLE and HP1 color transform.
        let w = 4u16;
        let h = 4u16;
        let n = usize::from(w) * usize::from(h);
        let r: Vec<i32> = (0..n).map(|i| ((i * 17) % 256) as i32).collect();
        let g: Vec<i32> = (0..n).map(|i| ((i * 31 + 50) % 256) as i32).collect();
        let b: Vec<i32> = (0..n).map(|i| ((i * 43 + 120) % 256) as i32).collect();

        // Forward HP1 transform: v1 = (R - G + 128) & 255, v2 = G, v3 = (B - G + 128) & 255.
        let v1: Vec<i32> = r
            .iter()
            .zip(g.iter())
            .map(|(&rv, &gv)| (rv - gv + 128) & 0xFF)
            .collect();
        let v3: Vec<i32> = b
            .iter()
            .zip(g.iter())
            .map(|(&bv, &gv)| (bv - gv + 128) & 0xFF)
            .collect();

        let mut jls = encode_lossless_jpegls(
            w,
            h,
            8,
            &[&v1, &g, &v3],
            InterleaveMode::Sample,
            PresetParams::default(),
        );
        // Splice APP8 "mrfx\x01" (HP1) right after SOI.
        let app8 = [0xFFu8, MARKER_APP8, 0x00, 0x07, b'm', b'r', b'f', b'x', 1];
        jls.splice(2..2, app8);

        let (info, decoded) = decode_jpegls(&jls, n * 3).unwrap();
        assert_eq!(info.interleave, InterleaveMode::Sample);
        assert_eq!(info.color_transform, ColorTransform::Hp1);
        let mut expected = Vec::with_capacity(n * 3);
        for i in 0..n {
            expected.push(r[i] as u8);
            expected.push(g[i] as u8);
            expected.push(b[i] as u8);
        }
        assert_eq!(decoded, expected);
    }

    #[test]
    fn context_update_handles_reset_above_i16_max_without_wrapping() {
        let mut ctx = JlsContext::new(2);
        for _ in 0..40_000 {
            ctx.update(1, 0, 65535);
        }
        assert!(ctx.n > 32_768 && ctx.n <= 65535, "n wrapped: {}", ctx.n);
        assert!(ctx.golomb_k() < 31);
    }

    #[test]
    fn rejects_adversarial_golomb_overflow_duplicate_scans_and_handles_near_and_restart() {
        // 1. Adversarial 16-bit NEAR=255 huge Golomb prefix must return Err cleanly (no panic).
        let mut adv = vec![
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF55,
            0x00,
            0x0B,
            16,
            0x00,
            0x04,
            0x00,
            0x04,
            1,
            1,
            0x11,
            0,
            0xFF,
            MARKER_LSE,
            0x00,
            0x0D,
            1,
            0xFF,
            0xFF,
            0,
            1,
            0,
            2,
            0,
            3,
            0xFF,
            0xFF,
            0xFF,
            MARKER_SOS,
            0x00,
            0x08,
            1,
            1,
            0,
            255,
            0,
            0,
        ];
        // Repeated escape prefixes '0'*29 + '1' + 16-bit 0xFFFF (> RANGE)
        for _ in 0..8 {
            adv.extend_from_slice(&[0x00, 0x00, 0x00, 0x07, 0xFF, 0x00, 0xFF, 0x00]);
        }
        adv.extend_from_slice(&[0xFF, MARKER_EOI]);
        assert!(decode_jpegls(&adv, 32).is_err());

        // 2. Duplicate component scan (omitting component 2) must fail at EOI.
        let mut dup_scan = vec![
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF55,
            0x00,
            0x0E,
            8,
            0x00,
            0x04,
            0x00,
            0x04,
            2,
            1,
            0x11,
            0,
            2,
            0x11,
            0,
            0xFF,
            MARKER_SOS,
            0x00,
            0x08,
            1,
            1,
            0,
            0,
            0,
            0,
            0xFF,
            0x40,
            0xFF,
            MARKER_SOS,
            0x00,
            0x08,
            1,
            1,
            0,
            0,
            0,
            0,
            0xFF,
            0x40,
            0xFF,
            MARKER_EOI,
        ];
        assert!(decode_jpegls(&dup_scan, 32).is_err());
        dup_scan.clear();

        // 3. DRI=2 + RST0 marker with padded 0xFF 0x00 before RST0 on 4x4 constant-zero.
        // Rows 0..2: J[0..3]=0 (4 bits), J[4..5]=1 (2 bits) -> 6 '1' bits => 0xFC (zero-padded).
        // After RST0: state resets -> Rows 2..4 identical -> 0xFC.
        let dri_stream = [
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF55,
            0x00,
            0x0B,
            8,
            0x00,
            0x04,
            0x00,
            0x04,
            1,
            1,
            0x11,
            0,
            0xFF,
            MARKER_DRI,
            0x00,
            0x04,
            0x00,
            0x02,
            0xFF,
            MARKER_SOS,
            0x00,
            0x08,
            1,
            1,
            0,
            0,
            0,
            0,
            0xFC,
            0xFF,
            MARKER_RST0,
            0xFC,
            0xFF,
            MARKER_EOI,
        ];
        let (_, dri_out) = decode_jpegls(&dri_stream, 16).unwrap();
        assert_eq!(dri_out, vec![0u8; 16]);

        // 3b. DRI=2 with 8 '1'-bits (0xFF + stuffed 0x00) immediately before RST0 on 8x4 zeros.
        // Row 0 (8 px): J[0..3]=0 (4 bits) + J[4..5]=1 (2 bits, step 2+2=4) => 6 '1'-bits.
        // Row 1 (8 px): J[6..7]=1 (2 bits, step 2+2=4) + J[8]=2 (1 bit, step 4) => 3 '1'-bits -> 9 bits = 0xFF, 0x40.
        // For 6x4 zeros with DRI=2: Row 0 = 4 + 1 = 5 bits; Row 1 = 1 + 1 + 1 = 3 bits => exact 8 '1'-bits = [0xFF, 0x00] before RST0!
        let dri_stuffed = [
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF55,
            0x00,
            0x0B,
            8,
            0x00,
            0x04,
            0x00,
            0x06,
            1,
            1,
            0x11,
            0,
            0xFF,
            MARKER_DRI,
            0x00,
            0x04,
            0x00,
            0x02,
            0xFF,
            MARKER_SOS,
            0x00,
            0x08,
            1,
            1,
            0,
            0,
            0,
            0,
            0xFF,
            0x00,
            0xFF,
            MARKER_RST0,
            0xFF,
            0x00,
            0xFF,
            MARKER_EOI,
        ];
        let (_, dri_stuffed_out) = decode_jpegls(&dri_stuffed, 24).unwrap();
        assert_eq!(dri_stuffed_out, vec![0u8; 24]);

        // 4. Near-lossless NEAR=2: single scanline [10, 10, 10, 10] with LSE defaults & SOS NEAR=2.
        // At x=0: Ra=0, Rb=0, Rc=0, Rd=0 -> run mode; run=0 -> bit '0', RI sample=10 (diff=10, quantized=(10+2)/5=2, mapped=4 -> '00001').
        // At x=1..4: Ra=10, Rb=0, Rc=0, Rd=0 -> D3=0-10=-10 -> Q=(0,0,-2) -> sign=-1, pred=0, err=(10-0)*(-1)=-10 -> q=-2, mapped=3 -> '0001'.
        // Verify a valid NEAR=2 decode path enforces quantized step (2*NEAR+1)=5 and reconstructs within NEAR.
        let near_val = 2i32;
        let mut bw = JlsBitWriter::new();
        let mut dec = ScanDecoder::new(8, near_val, PresetParams::default()).unwrap();
        let prev = [0i32; 8];
        let mut curr = [0i32; 8];
        let input_row = [10i32, 10, 10, 10];
        // x=0 enters run mode (0,0,0), run_len=0 -> bit 0, RI sample=10
        bw.write_bits(0, 1);
        let q_ri = (input_row[0] + near_val) / (2 * near_val + 1);
        let rx0 = dec.reconstruct(0, q_ri);
        curr[1] = rx0;
        let em0 = 2 * q_ri - 1;
        let k0 = dec.run_contexts[1].golomb_k();
        bw.encode_mapped(k0, em0, dec.limit - 1, dec.qbpp);
        dec.run_contexts[1].update(q_ri, em0);
        // x=1..4: D1=0, D2=0, D3=-rx0 -> non-zero context, regular encode
        for x in 1..4usize {
            let ra = curr[x];
            let rc = prev[x];
            let rb = prev[x + 1];
            let rd = prev[x + 2];
            let (q, sign) = dec.context_index_and_sign(ra, rb, rc, rd);
            let ctx = dec.contexts[q];
            let k = ctx.golomb_k();
            let px = (ScanDecoder::med_predict(ra, rb, rc) + sign * i32::from(ctx.c))
                .clamp(0, dec.maxval);
            let raw_diff = (input_row[x] - px) * sign;
            let q_err = if raw_diff > 0 {
                (raw_diff + near_val) / (2 * near_val + 1)
            } else {
                -(near_val - raw_diff) / (2 * near_val + 1)
            };
            let err = modulo_range(q_err, dec.range);
            let mapped = if err >= 0 { 2 * err } else { -2 * err - 1 };
            bw.encode_mapped(k, mapped, dec.limit, dec.qbpp);
            dec.contexts[q].update(err, near_val, dec.reset);
            curr[x + 1] = dec.reconstruct(px, err * sign);
        }
        let mut near_stream = vec![
            0xFF,
            MARKER_SOI,
            0xFF,
            MARKER_SOF55,
            0x00,
            0x0B,
            8,
            0x00,
            0x01,
            0x00,
            0x04,
            1,
            1,
            0x11,
            0,
            0xFF,
            MARKER_SOS,
            0x00,
            0x08,
            1,
            1,
            0,
            near_val as u8,
            0,
            0,
        ];
        near_stream.extend_from_slice(&bw.finish());
        near_stream.extend_from_slice(&[0xFF, MARKER_EOI]);
        let (info_near, out_near) = decode_jpegls(&near_stream, 4).unwrap();
        assert_eq!(info_near.near, 2);
        for (&got, &orig) in out_near.iter().zip(input_row.iter()) {
            assert!(
                (i32::from(got) - orig).abs() <= near_val,
                "got={got}, orig={orig}"
            );
        }
    }
}
