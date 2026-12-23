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

fn select_band(
    spectrum: &[Complex32],
    band: &Band,
    padded_len: usize,
    quadrature: bool,
) -> Vec<f32> {
    let mut selected = vec![Complex32::new(0.0, 0.0); spectrum.len()];
    for i in band.lo..band.hi {
        let v = spectrum[i];
        let w = band.window[i];
        let re = v.re * w;
        let im = v.im * w;
        selected[i] = if quadrature {
            Complex32::new(im, -re)
        } else {
            Complex32::new(re, im)
        };
    }
    let mut out = vec![0.0f32; padded_len];
    ffi_ducc::irfft_f32_batch_rows_strided(1, padded_len, &selected, spectrum.len(), &mut out);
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
    for i in 0..n {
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

fn numpy_trig_f32(input: &[f32], want_cos: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    #[cfg(target_arch = "x86_64")]
    {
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

    let ire_f32: Vec<f32> = ire.iter().map(|&v| v as f32).collect();
    let mut padded = vec![0.0f32; padded_len];
    padded[..guard].copy_from_slice(&ire_f32[n - guard..]);
    padded[guard..guard + n].copy_from_slice(&ire_f32);
    let tail = padded_len - n - guard;
    for i in 0..tail {
        padded[guard + n + i] = ire_f32[i % n];
    }

    let spectrum = ffi_ducc::rfft_f32(&padded);
    let low_full = select_band(&spectrum, &wins.low, padded_len, false);
    let chroma_full = select_band(&spectrum, &wins.band, padded_len, false);
    let luma = &low_full[field.clone()];
    let chroma = &chroma_full[field.clone()];

    let mut out = if phase == 0.0 {
        equalise_chroma_gain(ire, luma, chroma, slope, CHROMA_DG_ANCHOR_IRE)
    } else {
        let quad_full = select_band(&spectrum, &wins.band, padded_len, true);
        let quadrature = &quad_full[field];
        let factor = (-phase.to_radians()) as f32;
        let level_f32: Vec<f32> = luma.iter().map(|&v| (v.max(0.0)) as f32).collect();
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
