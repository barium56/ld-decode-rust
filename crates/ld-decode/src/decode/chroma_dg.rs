//! Port of ld-decode 8.0's write-time chroma differential-gain/phase
//! correction (`apply_chroma_dg_correction_output` / `_correct_chroma_vs_luma`
//! and the `dsp.py` combination passes).

use rustfft::num_complex::Complex32;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::ffi_ducc;
use crate::spec::numpy_cos;

const CHROMA_DG_ANCHOR_IRE: f64 = 50.0;
const CHROMA_DG_GUARD: usize = 2048;

#[derive(Clone)]
struct Band {
    window: Vec<f32>,
    lo: usize,
    hi: usize,
}

#[derive(Clone)]
struct Windows {
    band: Band,
    low: Band,
}

fn next_fast_len(mut n: usize) -> usize {
    loop {
        let mut x = n;
        for p in [2usize, 3, 5, 7, 11] {
            while x % p == 0 {
                x /= p;
            }
        }
        if x == 1 {
            return n;
        }
        n += 1;
    }
}

fn plan(length: usize) -> (usize, usize) {
    let guard = CHROMA_DG_GUARD.min(length / 2);
    (next_fast_len(length + 2 * guard), guard)
}

fn raised(freqs: &[f64], low: f64, high: f64, transition: f64) -> Vec<f64> {
    let mut w = vec![0.0f64; freqs.len()];
    for (i, &f) in freqs.iter().enumerate() {
        if f >= low && f <= high {
            w[i] = 1.0;
        }
    }
    for (edge, sign) in [(low, -1.0f64), (high, 1.0f64)] {
        for (i, &f) in freqs.iter().enumerate() {
            let t = (f - edge) * sign;
            if t > 0.0 && t < transition {
                w[i] = 0.5 * (1.0 + numpy_cos(std::f64::consts::PI * t / transition));
            }
        }
    }
    w
}

fn windows(padded_len: usize, fs_mhz: f64) -> Windows {
    static CACHE: OnceLock<Mutex<HashMap<(usize, u64), Windows>>> = OnceLock::new();
    let key = (padded_len, (fs_mhz * 1e6).round() as u64);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(w) = cache.lock().unwrap().get(&key) {
        return w.clone();
    }
    let val = 1.0 / (padded_len as f64 * (1.0 / fs_mhz));
    let freqs: Vec<f64> = (0..padded_len / 2 + 1)
        .map(|k| k as f64 * val)
        .collect();
    let fsc = fs_mhz / 4.0;
    let band_w = raised(&freqs, fsc - 1.1, fsc + 1.1, 0.3);
    let low_w = raised(&freqs, -1.0, 1.0, 0.4);
    let make = |w: Vec<f64>| {
        let mut lo = 0usize;
        let mut hi = 0usize;
        let mut found = false;
        for (i, &v) in w.iter().enumerate() {
            if v != 0.0 {
                if !found {
                    lo = i;
                    found = true;
                }
                hi = i + 1;
            }
        }
        let window: Vec<f32> = w.into_iter().map(|v| v as f32).collect();
        Band { window, lo, hi }
    };
    let w = Windows {
        band: make(band_w),
        low: make(low_w),
    };
    cache.lock().unwrap().insert(key, w.clone());
    w
}

/// Inverse-transform several selected bands as one batched multi-row c2r
/// call. Rows are independent, so each band keeps the same arithmetic as a
/// separate transform; batching lets ducc vectorize across rows.
fn select_bands(
    spectrum: &[Complex32],
    bands: &[(&Band, bool)],
    padded_len: usize,
) -> Vec<f32> {
    let k = bands.len();
    let stride = spectrum.len();
    let mut selected = vec![Complex32::new(0.0, 0.0); k * stride];
    for (row, (band, quadrature)) in bands.iter().enumerate() {
        let base = row * stride;
        for i in band.lo..band.hi {
            let v = spectrum[i];
            let w = band.window[i];
            let re = v.re * w;
            let im = v.im * w;
            selected[base + i] = if *quadrature {
                Complex32::new(im, -re)
            } else {
                Complex32::new(re, im)
            };
        }
    }
    let mut out = vec![0.0f32; k * padded_len];
    if k == 1 {
        ffi_ducc::irfft_f32_batch_rows_strided(1, padded_len, &selected, stride, &mut out);
        return out;
    }
    // The selected bands are independent transforms; run them concurrently.
    // ducc's per-call state and force_simul_batch flag are thread-local, so
    // separate calls produce the same rows as sequential calls.
    let mut out_rows = out.chunks_mut(padded_len);
    std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(k);
        for (row, _) in bands.iter().enumerate() {
            let sel_row = &selected[row * stride..(row + 1) * stride];
            let out_row = out_rows.next().unwrap();
            handles.push(sc.spawn(move || {
                ffi_ducc::irfft_f32_batch_rows_strided(
                    1,
                    padded_len,
                    sel_row,
                    stride,
                    out_row,
                );
            }));
        }
        for h in handles {
            h.join().expect("chroma DG inverse FFT panicked");
        }
    });
    out
}

fn equalise_chroma_gain(
    ire: &[f64],
    luma: &[f32],
    chroma: &[f32],
    slope: f64,
    anchor: f64,
) -> Vec<f64> {
    // Match Numba's fastmath contraction (numba 0.68 emits FMA for
    // slope*level+1, the numerator, and ire + diff*chroma).
    let numerator = slope.mul_add(anchor, 1.0);
    let n = ire.len();
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut level = luma[i] as f64;
        if level < 0.0 {
            level = 0.0;
        }
        let gain = numerator / level.mul_add(slope, 1.0);
        out[i] = (chroma[i] as f64).mul_add(gain + (-1.0), ire[i]);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn equalise_chroma_gain_phase_avx2(
    ire: &[f64],
    level: &[f64],
    cos_rotation: &[f32],
    sin_rotation: &[f32],
    chroma: &[f32],
    quadrature: &[f32],
    slope: f64,
    anchor: f64,
    out: &mut [f64],
) -> usize {
    use std::arch::x86_64::*;
    let numerator = slope.mul_add(anchor, 1.0);
    let n = ire.len();
    let vnum = _mm256_set1_pd(numerator);
    let vslope = _mm256_set1_pd(slope);
    let vone = _mm256_set1_pd(1.0);
    let vneg1 = _mm256_set1_pd(-1.0);
    let signmask = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MIN));
    let mut i = 0usize;
    while i + 4 <= n {
        let lvl = _mm256_loadu_pd(level.as_ptr().add(i));
        let denom = _mm256_fmadd_pd(lvl, vslope, vone);
        let gain = _mm256_div_pd(vnum, denom);
        let cosv = _mm256_cvtps_pd(_mm_loadu_ps(cos_rotation.as_ptr().add(i)));
        let sinv = _mm256_cvtps_pd(_mm_loadu_ps(sin_rotation.as_ptr().add(i)));
        let term = _mm256_fmadd_pd(gain, cosv, vneg1);
        let ch = _mm256_cvtps_pd(_mm_loadu_ps(chroma.as_ptr().add(i)));
        let irev = _mm256_loadu_pd(ire.as_ptr().add(i));
        let partial = _mm256_fmadd_pd(ch, term, irev);
        let quad = _mm256_cvtps_pd(_mm_loadu_ps(quadrature.as_ptr().add(i)));
        let negq = _mm256_xor_pd(quad, signmask);
        let gsin = _mm256_mul_pd(gain, sinv);
        let res = _mm256_fmadd_pd(negq, gsin, partial);
        _mm256_storeu_pd(out.as_mut_ptr().add(i), res);
        i += 4;
    }
    i
}

fn equalise_chroma_gain_phase(
    ire: &[f64],
    level: &[f64],
    cos_rotation: &[f32],
    sin_rotation: &[f32],
    chroma: &[f32],
    quadrature: &[f32],
    slope: f64,
    anchor: f64,
) -> Vec<f64> {
    // Match Numba fastmath's fused operations: the numerator, the
    // denominator, gain*cos-1, chroma*term+ire and partial-quad*gain*sin.
    let numerator = slope.mul_add(anchor, 1.0);
    let n = ire.len();
    let mut out = vec![0.0f64; n];
    let mut start = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            start = unsafe {
                equalise_chroma_gain_phase_avx2(
                    ire,
                    level,
                    cos_rotation,
                    sin_rotation,
                    chroma,
                    quadrature,
                    slope,
                    anchor,
                    &mut out,
                )
            };
        }
    }
    for i in start..n {
        let gain = numerator / level[i].mul_add(slope, 1.0);
        let term = gain.mul_add(cos_rotation[i] as f64, -1.0);
        let partial = (chroma[i] as f64).mul_add(term, ire[i]);
        let gsin = gain * sin_rotation[i] as f64;
        out[i] = (-(quadrature[i] as f64)).mul_add(gsin, partial);
    }
    out
}

/// NumPy 2.5's float32 sin/cos vector loop (numpy_trig.dispatch.cpp): a
/// Cody-Waite reduction to [-pi/4, pi/4] followed by its Sine/Cosine
/// polynomial evaluated with fused multiply-adds. NumPy calls this for both
/// arrays and scalars on FMA3 CPUs, so the f32 trig results differ from a
/// rounded f64 libm result by one ulp in places. Reproducing the same
/// operation order keeps the phase correction bit-identical to 8.0.
const TWO_OVER_PI: f32 = f32::from_bits(0x3f22f983);
const CODY_C1: f32 = f32::from_bits(0xbfc90fd8);
const CODY_C2: f32 = f32::from_bits(0xb4a8885a);
const CODY_C3: f32 = f32::from_bits(0xa7c234c4);
const RINT_MAGIC: f32 = f32::from_bits(0x4b400000);
const COS_INVF8: f32 = f32::from_bits(0x37cc730b);
const COS_INVF6: f32 = f32::from_bits(0xbab6036e);
const COS_INVF4: f32 = f32::from_bits(0x3d2aaa9e);
const COS_INVF2: f32 = f32::from_bits(0xbf000000);
const COS_INVF0: f32 = f32::from_bits(0x3f800000);
const SIN_INVF9: f32 = f32::from_bits(0x363e9dde);
const SIN_INVF7: f32 = f32::from_bits(0xb95035dd);
const SIN_INVF5: f32 = f32::from_bits(0x3c0888cd);
const SIN_INVF3: f32 = f32::from_bits(0xbe2aaaab);

#[inline]
fn numpy_trig_f32_lane(x: f32, want_cos: bool) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let max_cody = if want_cos { 71476.0625f32 } else { 117435.992f32 };
    if x.abs() > max_cody {
        return if want_cos { x.cos() } else { x.sin() };
    }
    let quadrant = x * TWO_OVER_PI;
    let q = (quadrant + RINT_MAGIC) - RINT_MAGIC;
    // Cody-Waite range reduction with fused multiply-adds.
    let mut r = q.mul_add(CODY_C1, x);
    r = q.mul_add(CODY_C2, r);
    r = q.mul_add(CODY_C3, r);
    let x2 = r * r;
    let cosv = COS_INVF8
        .mul_add(x2, COS_INVF6)
        .mul_add(x2, COS_INVF4)
        .mul_add(x2, COS_INVF2)
        .mul_add(x2, COS_INVF0);
    let mut sinv = SIN_INVF9.mul_add(x2, SIN_INVF7);
    sinv = sinv.mul_add(x2, SIN_INVF5);
    sinv = sinv.mul_add(x2, SIN_INVF3);
    sinv = sinv.mul_add(x2, 0.0);
    sinv = sinv.mul_add(r, r);
    let mut iq = q as i32;
    if want_cos {
        iq += 1;
    }
    let mut val = if (iq & 1) == 0 { sinv } else { cosv };
    if (iq & 2) == 2 {
        val = 0.0 - val;
    }
    val
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn numpy_trig_f32_fma(input: &[f32], want_cos: bool, out: &mut [f32]) {
    // Each lane is independent, so a scalar loop is bit-identical to the
    // vector loop. Keeping the loop inside a target-feature function lets
    // mul_add lower to the FMA instruction instead of a library call.
    for i in 0..input.len() {
        out[i] = numpy_trig_f32_lane(input[i], want_cos);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn numpy_trig_f32_avx2(input: &[f32], want_cos: bool, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = input.len();
    let two_over_pi = _mm256_set1_ps(TWO_OVER_PI);
    let magic = _mm256_set1_ps(RINT_MAGIC);
    let c1 = _mm256_set1_ps(CODY_C1);
    let c2 = _mm256_set1_ps(CODY_C2);
    let c3 = _mm256_set1_ps(CODY_C3);
    let c8 = _mm256_set1_ps(COS_INVF8);
    let c6 = _mm256_set1_ps(COS_INVF6);
    let c4 = _mm256_set1_ps(COS_INVF4);
    let c2p = _mm256_set1_ps(COS_INVF2);
    let c0 = _mm256_set1_ps(COS_INVF0);
    let s9 = _mm256_set1_ps(SIN_INVF9);
    let s7 = _mm256_set1_ps(SIN_INVF7);
    let s5 = _mm256_set1_ps(SIN_INVF5);
    let s3 = _mm256_set1_ps(SIN_INVF3);
    let zero = _mm256_setzero_ps();
    let max_cody = _mm256_set1_ps(if want_cos { 71476.0625f32 } else { 117435.992f32 });
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let one_i = _mm256_set1_epi32(1);
    let two_i = _mm256_set1_epi32(2);
    let zero_i = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(input.as_ptr().add(i));
        let quadrant = _mm256_mul_ps(x, two_over_pi);
        let q = _mm256_sub_ps(_mm256_add_ps(quadrant, magic), magic);
        let mut r = _mm256_fmadd_ps(q, c1, x);
        r = _mm256_fmadd_ps(q, c2, r);
        r = _mm256_fmadd_ps(q, c3, r);
        let x2 = _mm256_mul_ps(r, r);
        let cosv = _mm256_fmadd_ps(
            _mm256_fmadd_ps(
                _mm256_fmadd_ps(_mm256_fmadd_ps(c8, x2, c6), x2, c4),
                x2,
                c2p,
            ),
            x2,
            c0,
        );
        let mut sinv = _mm256_fmadd_ps(s9, x2, s7);
        sinv = _mm256_fmadd_ps(sinv, x2, s5);
        sinv = _mm256_fmadd_ps(sinv, x2, s3);
        sinv = _mm256_fmadd_ps(sinv, x2, zero);
        sinv = _mm256_fmadd_ps(sinv, r, r);
        let mut iq = _mm256_cvttps_epi32(q);
        if want_cos {
            iq = _mm256_add_epi32(iq, one_i);
        }
        let even = _mm256_cmpeq_epi32(_mm256_and_si256(iq, one_i), zero_i);
        let mut val = _mm256_blendv_ps(cosv, sinv, _mm256_castsi256_ps(even));
        let negate = _mm256_cmpeq_epi32(_mm256_and_si256(iq, two_i), two_i);
        let neg = _mm256_sub_ps(zero, val);
        val = _mm256_blendv_ps(val, neg, _mm256_castsi256_ps(negate));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), val);
        let absx = _mm256_and_ps(x, abs_mask);
        let special = _mm256_or_ps(
            _mm256_cmp_ps(x, x, _CMP_UNORD_Q),
            _mm256_cmp_ps(absx, max_cody, _CMP_GT_OQ),
        );
        let spm = _mm256_movemask_ps(special);
        if spm != 0 {
            for lane in 0..8 {
                if spm & (1 << lane) != 0 {
                    out[i + lane] = numpy_trig_f32_lane(input[i + lane], want_cos);
                }
            }
        }
        i += 8;
    }
    for j in i..n {
        out[j] = numpy_trig_f32_lane(input[j], want_cos);
    }
}

fn numpy_trig_f32(input: &[f32], want_cos: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { numpy_trig_f32_avx2(input, want_cos, &mut out) };
            return out;
        }
        if std::arch::is_x86_feature_detected!("fma") {
            unsafe { numpy_trig_f32_fma(input, want_cos, &mut out) };
            return out;
        }
    }
    for i in 0..input.len() {
        out[i] = numpy_trig_f32_lane(input[i], want_cos);
    }
    out
}

fn scale_luma_above_blanking(out: &mut [f64], ire: &[f64], chroma: &[f32], gain: f64) {
    let g = gain - 1.0;
    for i in 0..ire.len() {
        let level = ire[i] - chroma[i] as f64;
        if level > 0.0 {
            out[i] += g * level;
        }
    }
}

pub(crate) fn correct_chroma_vs_luma(
    ire: &[f64],
    fs_mhz: f64,
    slope: f64,
    phase: f64,
    luma_gain: f64,
) -> Vec<f64> {
    let n = ire.len();
    let (padded_len, guard) = plan(n);
    let wins = windows(padded_len, fs_mhz);
    let field = guard..guard + n;

    let mut padded = vec![0.0f32; padded_len];
    for i in 0..guard {
        padded[i] = ire[n - guard + i] as f32;
    }
    for i in 0..n {
        padded[guard + i] = ire[i] as f32;
    }
    let tail = padded_len - n - guard;
    let mut wrap = 0usize;
    for i in 0..tail {
        padded[guard + n + i] = ire[wrap] as f32;
        wrap += 1;
        if wrap == n {
            wrap = 0;
        }
    }

    let spectrum = ffi_ducc::rfft_f32(&padded);
    let need_quad = phase != 0.0;
    let bands: Vec<(&Band, bool)> = if need_quad {
        vec![(&wins.low, false), (&wins.band, false), (&wins.band, true)]
    } else {
        vec![(&wins.low, false), (&wins.band, false)]
    };
    let transformed = select_bands(&spectrum, &bands, padded_len);
    let luma = &transformed[field.start..field.end];
    let chroma = &transformed[padded_len + field.start..padded_len + field.end];

    let mut out = if !need_quad {
        equalise_chroma_gain(ire, luma, chroma, slope, CHROMA_DG_ANCHOR_IRE)
    } else {
        let quadrature = &transformed[2 * padded_len + field.start..2 * padded_len + field.end];
        let factor = (-phase.to_radians()) as f32;
        let level_f32: Vec<f32> = luma.iter().map(|&v| v.max(0.0)).collect();
        let rotation: Vec<f32> = level_f32.iter().map(|&v| v * factor).collect();
        let cos_rot = numpy_trig_f32(&rotation, true);
        let sin_rot = numpy_trig_f32(&rotation, false);
        let level: Vec<f64> = level_f32.iter().map(|&v| v as f64).collect();
        equalise_chroma_gain_phase(
            ire,
            &level,
            &cos_rot,
            &sin_rot,
            chroma,
            quadrature,
            slope,
            CHROMA_DG_ANCHOR_IRE,
        )
    };
    if luma_gain != 1.0 {
        scale_luma_above_blanking(&mut out, ire, chroma, luma_gain);
    }
    out
}

/// Deferred TBC output chroma-DG correction parameters (captured on the
/// decode thread, applied on the writer thread before encoding).
#[derive(Clone, Copy)]
pub struct ChromaDgOutput {
    pub out_scale: f64,
    pub vsync_ire: f64,
    pub output_zero: f64,
    pub outfreq: f64,
    pub slope: f64,
    pub phase: f64,
    pub luma_gain: f64,
}

impl ChromaDgOutput {
    pub fn apply(&self, picture: &[u16]) -> Vec<u16> {
        apply_output_picture(
            picture,
            self.out_scale,
            self.vsync_ire,
            self.output_zero,
            self.outfreq,
            self.slope,
            self.phase,
            self.luma_gain,
        )
    }
}

/// Port of `apply_chroma_dg_correction_output`: correct a field's output-unit
/// (`uint16` TBC) picture under the decoder's current chroma DG estimate.
pub(crate) fn apply_output_picture(
    picture: &[u16],
    out_scale: f64,
    vsync_ire: f64,
    output_zero: f64,
    fs_mhz: f64,
    slope: f64,
    phase: f64,
    luma_gain: f64,
) -> Vec<u16> {
    let ire: Vec<f64> = picture
        .iter()
        .map(|&p| ((p as f64 - output_zero) / out_scale) + vsync_ire)
        .collect();
    let corrected = correct_chroma_vs_luma(&ire, fs_mhz, slope, phase, luma_gain);
    corrected
        .into_iter()
        .map(|v| (((v - vsync_ire) * out_scale + output_zero + 0.5).clamp(0.0, 65535.0)) as u16)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::numpy_trig_f32;

    #[test]
    fn float32_trig_matches_numpy_2_5() {
        // Values and bit patterns from NumPy 2.5.3 np.cos/np.sin on float32.
        const INPUTS: [u32; 16] = [
            0x00000000, 0x322bcc77, 0x3a64c388, 0x3c2c0831, 0x3d567750, 0x3dcccccd,
            0x3e99999a, 0x3f000000, 0x3f490fdb, 0x3f800000, 0x3f9e0419, 0xbe99999a,
            0xbf490fdb, 0xbf8ccccd, 0x40000000, 0x40400000,
        ];
        const COS: [u32; 16] = [
            0x3f800000, 0x3f800000, 0x3f7ffffa, 0x3f7ffc63, 0x3f7fa62f, 0x3f7eb898,
            0x3f7490ef, 0x3f60a940, 0x3f3504f3, 0x3f0a5140, 0x3ea8f4dc, 0x3f7490ef,
            0x3f3504f3, 0x3ee83dc0, 0xbed51132, 0xbf7d7026,
        ];
        const SIN: [u32; 16] = [
            0x00000000, 0x322bcc77, 0x3a64c386, 0x3c2c0762, 0x3d565e3b, 0x3dcc7577,
            0x3e974e6d, 0x3ef57744, 0x3f3504f3, 0x3f576aa5, 0x3f71a8e4, 0xbe974e6d,
            0xbf3504f3, 0xbf64262a, 0x3f68c7b7, 0x3e1081c3,
        ];
        let input: Vec<f32> = INPUTS.iter().map(|&b| f32::from_bits(b)).collect();
        let cos = numpy_trig_f32(&input, true);
        let sin = numpy_trig_f32(&input, false);
        for i in 0..input.len() {
            assert_eq!(cos[i].to_bits(), COS[i], "cos[{i}]");
            assert_eq!(sin[i].to_bits(), SIN[i], "sin[{i}]");
        }
    }

}
