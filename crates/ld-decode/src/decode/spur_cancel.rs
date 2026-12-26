//! Ports of the two per-block spectral cancellers from `lddecode/rfdecode.py`:
//!
//! * LD-V4300D HF spur canceller: `apply_v4300d` / `v4300d_coherent_subtract`,
//!   `_v4300d_refine_subtract`, `_v4300d_dirichlet*` and the `V4300D_*`
//!   constants (PAL only).
//! * NTSC analog audio-carrier canceller: `RFDecode.audio_carrier_cancel`,
//!   plus the `lddecode/dsp.py` helpers `band_baseband`, `band_subtract`,
//!   `unit_phasor`, `coherent_line_estimate` and `_line_sums`.
//!
//! All arithmetic follows the reference expression order. NumPy's SIMD
//! kernels have two distinct complex-vector behaviours that matter here:
//! element-wise complex array multiplication (and complex-scalar times complex
//! array) uses the AVX2 `fmaddsub` form (`spec::np_cmul`), while scalar
//! complex products inside numba kernels (`_line_sums`) and CPython's
//! `complex` arithmetic use a plain four-product formula with no FMA. NumPy's
//! `complex128 array / float64 array` divides by a reciprocal and multiplies
//! (`inv = 1/d; re*inv, im*inv`), while real arrays divide directly.
//!
//! The V4300D tone-amplitude projection in the reference uses OpenBLAS
//! (`E.conj() @ Xw` and `np.dot`); the Rust port evaluates the same dot
//! product with FMA-rounded complex products and pairwise summation. That can
//! differ from OpenBLAS in the last few bits of the projected amplitude (the
//! grid argmax and parabolic frequency refinement are insensitive to it).

#![allow(dead_code)]

use rustfft::num_complex::{Complex32, Complex64};

use crate::decode::demodblock::DemodSpecRef;
use crate::decode::pairwise_sum_f64;
use crate::ffi_ducc;
use crate::spec::{np_abs, np_cmul, numpy_cos, numpy_sin};

const PI: f64 = std::f64::consts::PI;

// LD-V4300D spur constants (RFDecode class attributes).
const V4300D_CLOCK_HZ: f64 = 8.4672e6;
const V4300D_SATELLITE_HZ: f64 = 88.2e3;
const V4300D_SATELLITE_KS: [i64; 3] = [-1, 1, 2];
const V4300D_ANCHOR_TOL_HZ: f64 = 3e3;
const V4300D_WINDOW_MHZ: (f64, f64) = (8.36, 8.66);
const V4300D_MAIN_MIN_MED: f64 = 5.0;
const V4300D_MAIN_MIN_COMB: f64 = 3.0;
const V4300D_SAT_MIN_MED: f64 = 3.0;
const V4300D_SAT_MIN_COMB: f64 = 2.0;
const V4300D_MIN_CARRIER: f64 = 40.0;
const V4300D_CARRIER_MHZ: (f64, f64) = (6.6, 8.0);
/// `SysParams_PAL["line_period"]` (us). `apply_v4300d` only runs on PAL.
const V4300D_LINE_PERIOD_US: f64 = 64.0;
const V4300D_FIT_BINS: i64 = 64;
const V4300D_CUT_BINS: i64 = 2048;
const V4300D_MAXLINES: usize = 10;

// Audio carrier canceller constants.
const AUDIO_CANCEL_HALFBAND_HZ: f64 = 250e3;
const AUDIO_CANCEL_MIN_SNR: f64 = 5.0;
const AUDIO_CANCEL_SLICE: usize = 2048;
const AUDIO_CANCEL_LEVEL_HZ: f64 = 500e3;
const CONTROL_OFFSETS_HZ: [f64; 2] = [37e3, -53e3];

// ---------------------------------------------------------------------------
// Small Python/NumPy semantic helpers
// ---------------------------------------------------------------------------

/// Python slice `[start:stop]` (step 1) bounds for a sequence of length `len`.
fn py_slice(len: usize, start: i64, stop: i64) -> (usize, usize) {
    let l = len as i64;
    let norm = |v: i64| -> i64 {
        let w = if v < 0 { v + l } else { v };
        w.clamp(0, l)
    };
    let s = norm(start);
    let e = norm(stop);
    if e < s {
        (s as usize, s as usize)
    } else {
        (s as usize, e as usize)
    }
}

/// CPython `complex` multiply: plain four-product, no FMA (same as numba's
/// complex multiply, and distinct from NumPy's SIMD `fmaddsub` multiply).
#[inline]
fn cmul_plain(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re,
    )
}

#[inline]
fn cadd(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re + b.re, a.im + b.im)
}

/// NumPy `np.maximum(a, b)` for two scalars (NaN propagates).
#[inline]
fn np_maximum_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// `np.max` over a slice of real values (NaNs propagate like NumPy).
fn slice_max(v: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        if x > m {
            m = x;
        }
    }
    m
}

/// `np.argmax`: first index of the maximum value.
fn argmax(v: &[f64]) -> usize {
    let mut best = f64::NEG_INFINITY;
    let mut idx = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > best {
            best = x;
            idx = i;
        }
    }
    idx
}

/// `np.median` on a 1-D float64 array (NaN sorts last, as in NumPy).
fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| {
        if a.is_nan() && b.is_nan() {
            std::cmp::Ordering::Equal
        } else if a.is_nan() {
            std::cmp::Ordering::Greater
        } else if b.is_nan() {
            std::cmp::Ordering::Less
        } else {
            a.partial_cmp(b).unwrap()
        }
    });
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        // np.median even case: np.mean of the two middle values.
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// Python `abs(complex)` (CPython's `_Py_c_abs`): on the normal range this is
/// `sqrt(x*x + y*y)` with `x = max(|re|,|im|)`, which is NOT the scaled-FMA
/// formula `np.abs` uses for arrays (nor Python's `math.hypot`).
fn python_cabs(z: Complex64) -> f64 {
    let mut x = z.re.abs();
    let mut y = z.im.abs();
    if x < y {
        std::mem::swap(&mut x, &mut y);
    }
    if x == 0.0 {
        return 0.0;
    }
    // Overflow guard only; the normal path is the plain two-square formula.
    if x > 1e150 || (x < 1e-150 && y < 1e-150) {
        return x.hypot(y);
    }
    (x * x + y * y).sqrt()
}

/// Complex128 dot product of two complex128 vectors (sum of `a[i]*b[i]`).
///
/// The reference calls OpenBLAS (`np.dot` / `@`); the exact SIMD kernel's
/// accumulation order is not reproducible here, so this uses FMA-rounded
/// complex products with pairwise summation, which keeps the result within a
/// few ulps of the reference (see the module note).
fn dot_c128(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    let n = a.len().min(b.len());
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    for i in 0..n {
        let p = np_cmul(a[i], b[i]);
        re.push(p.re);
        im.push(p.im);
    }
    Complex64::new(pairwise_sum_f64(&re), pairwise_sum_f64(&im))
}

/// `sum(|x|^2)` over a complex128 slice with NumPy's `np.abs`.
fn sqsum_abs(x: &[Complex64]) -> Vec<f64> {
    x.iter().map(|&z| np_abs(z)).collect()
}

// ---------------------------------------------------------------------------
// LD-V4300D HF spur canceller
// ---------------------------------------------------------------------------

pub(crate) struct V4300d {
    blocklen: usize,
    /// Input sample rate in MHz (`RFDecode.freq`).
    freq_mhz: f64,
    /// Input sample rate in Hz (`RFDecode.freq_hz`).
    freq_hz: f64,
    /// Cached `_v4300d_dirichlet_run` step table for the standard run length
    /// (2*cut_bins+1). Other lengths compute the table on the fly.
    steps_full: Vec<Complex64>,
}

impl V4300d {
    /// `spec` supplies `blocklen`, `freq` and `freq_hz`; the PAL-only
    /// `apply_v4300d` guard and the PAL line period are handled here.
    pub(crate) fn new(spec: &DemodSpecRef) -> Self {
        Self::from_params(spec.blocklen, spec.freq, spec.freq_hz)
    }

    fn from_params(blocklen: usize, freq_mhz: f64, freq_hz: f64) -> Self {
        let count = (2 * V4300D_CUT_BINS + 1) as usize;
        Self {
            blocklen,
            freq_mhz,
            freq_hz,
            steps_full: Self::run_steps(blocklen, count),
        }
    }

    /// `np.where(i % 2, -1.0, 1.0) * np.exp(-1j*np.pi*(N-1)/N * i)`.
    fn run_steps(blocklen: usize, count: usize) -> Vec<Complex64> {
        let n = blocklen as f64;
        // `-1j * np.pi * (N - 1) / N` evaluated left to right on the imaginary
        // part, then `* i` (complex scalar times int array, componentwise).
        let base = ((-PI) * (n - 1.0)) / n;
        (0..count)
            .map(|i| {
                let theta = base * (i as f64);
                let c = numpy_cos(theta);
                let s = numpy_sin(theta);
                let sign = if i % 2 == 1 { -1.0 } else { 1.0 };
                Complex64::new(c * sign, s * sign)
            })
            .collect()
    }

    /// Port of `RFDecode._v4300d_dirichlet` (vectorised over `deltas`).
    fn dirichlet(&self, deltas: &[f64]) -> Vec<Complex64> {
        let n = self.blocklen as f64;
        deltas
            .iter()
            .map(|&d| {
                let num = numpy_sin(PI * d);
                let den = numpy_sin(PI * d / n);
                let mag = if den.abs() > 1e-12 { num / den } else { n };
                let theta = ((PI * d) * (n - 1.0)) / n;
                let c = numpy_cos(theta);
                let s = numpy_sin(theta);
                Complex64::new(c * mag, s * mag)
            })
            .collect()
    }

    /// Port of `RFDecode._v4300d_dirichlet_run(f0, count)`.
    fn dirichlet_run(&self, f0: f64, count: usize) -> Vec<Complex64> {
        let n = self.blocklen as f64;
        let owned;
        let steps: &[Complex64] = if count == self.steps_full.len() {
            &self.steps_full
        } else {
            owned = Self::run_steps(self.blocklen, count);
            &owned
        };
        // np.exp(1j*np.pi*f0*(N-1)/N): imaginary angle built in Python complex
        // arithmetic: ((pi*f0) * (N-1)) / N.
        let theta_s = ((PI * f0) * (n - 1.0)) / n;
        let exp_s = Complex64::new(numpy_cos(theta_s), numpy_sin(theta_s));
        let num_s = numpy_sin(PI * f0);
        (0..count)
            .map(|i| {
                let d = f0 - (i as f64);
                let den = numpy_sin((PI * d) / n);
                let mag = if den.abs() > 1e-12 {
                    num_s / den
                } else {
                    f64::NAN
                };
                if mag.is_finite() {
                    let p = np_cmul(exp_s, steps[i]);
                    Complex64::new(p.re * mag, p.im * mag)
                } else {
                    self.dirichlet(&[d])[0]
                }
            })
            .collect()
    }

    /// Port of `RFDecode._v4300d_refine_subtract` on the positive half
    /// spectrum (`len(x) != blocklen`, so there are no negative bins to mirror).
    fn refine_subtract(&self, x: &mut [Complex64], k: usize) -> f64 {
        let n_bl = self.blocklen;
        let n = n_bl as f64;
        let fpb = self.freq_hz / n;
        let k_i = k as i64;
        let m_vals: Vec<f64> = (k_i - V4300D_FIT_BINS..=k_i + V4300D_FIT_BINS)
            .map(|v| v as f64)
            .collect();
        let fit_lo = (k_i - V4300D_FIT_BINS) as usize;
        let fit_hi = (k_i + V4300D_FIT_BINS) as usize;
        let xw: Vec<Complex64> = x[fit_lo..=fit_hi].to_vec();

        // grid = k + np.linspace(-0.6, 0.6, 9)
        let mut lin = [0.0f64; 9];
        let step = (0.6 - (-0.6)) / 8.0;
        for (j, v) in lin.iter_mut().enumerate() {
            *v = (j as f64) * step + (-0.6);
        }
        lin[8] = 0.6;
        let grid: Vec<f64> = lin.iter().map(|&y| k as f64 + y).collect();

        // E = _v4300d_dirichlet(grid[:,None] - m[None,:])
        let mut num = [Complex64::new(0.0, 0.0); 9];
        let mut den = [0.0f64; 9];
        let mut mag = [0.0f64; 9];
        for i in 0..9 {
            let deltas: Vec<f64> = m_vals.iter().map(|&mj| grid[i] - mj).collect();
            let row = self.dirichlet(&deltas);
            let conj_row: Vec<Complex64> = row
                .iter()
                .map(|c| Complex64::new(c.re, -c.im))
                .collect();
            num[i] = dot_c128(&conj_row, &xw);
            let sq: Vec<f64> = row.iter().map(|c| c.re * c.re + c.im * c.im).collect();
            den[i] = pairwise_sum_f64(&sq);
            mag[i] = (num[i].re * num[i].re + num[i].im * num[i].im) / den[i];
        }
        let g = argmax(&mag);
        let mut frac = 0.0f64;
        if g > 0 && g < 8 {
            let d2 = (mag[g - 1] - (2.0 * mag[g])) + mag[g + 1];
            if d2 != 0.0 {
                let q = (0.5 * (mag[g - 1] - mag[g + 1])) / d2;
                frac = q.clamp(-1.0, 1.0);
            }
        }
        let fbin = grid[g] + frac * (grid[1] - grid[0]);

        let lo = k_i - V4300D_CUT_BINS;
        let hi = k_i + V4300D_CUT_BINS + 1;
        let ef: Vec<Complex64> = m_vals
            .iter()
            .map(|&mj| self.dirichlet(&[fbin - mj])[0])
            .collect();
        let ef_conj: Vec<Complex64> = ef
            .iter()
            .map(|c| Complex64::new(c.re, -c.im))
            .collect();
        let dot = dot_c128(&ef_conj, &xw);
        let sq_ef: Vec<f64> = ef.iter().map(|c| c.re * c.re + c.im * c.im).collect();
        let denom = pairwise_sum_f64(&sq_ef);
        // np.complex128 scalar / float: Smith's algorithm with a real
        // denominator is a reciprocal multiply (`inv = 1/d; re*inv, im*inv`).
        let inv_denom = 1.0 / denom;
        let c = Complex64::new(dot.re * inv_denom, dot.im * inv_denom);
        let run = self.dirichlet_run(fbin - lo as f64, (hi - lo) as usize);
        for j in 0..run.len() {
            // cut -= c * dirichlet_run(...): NumPy complex array multiply.
            let prod = np_cmul(c, run[j]);
            let idx = (lo + j as i64) as usize;
            x[idx] = Complex64::new(x[idx].re - prod.re, x[idx].im - prod.im);
        }
        fbin * fpb
    }

    fn subtract_line(
        &self,
        x: &mut Option<Vec<Complex64>>,
        input: &[Complex64],
        k: usize,
        lines: &mut Vec<f64>,
    ) {
        if x.is_none() {
            *x = Some(input.to_vec());
        }
        let f = self.refine_subtract(x.as_mut().unwrap(), k);
        lines.push(f);
    }

    /// Port of `RFDecode.v4300d_coherent_subtract` on the positive half
    /// spectrum. Returns `None` when no line is subtracted (the caller leaves
    /// the spectrum untouched), mirroring the reference returning the input
    /// object unchanged.
    pub(crate) fn apply(&self, half: &[Complex64]) -> Option<Vec<Complex64>> {
        let bl = self.blocklen;
        let freq = self.freq_mhz;
        let freq_hz = self.freq_hz;
        let fpb = freq_hz / bl as f64;

        let sl_s = (bl as f64 * (V4300D_WINDOW_MHZ.0 / freq)) as i64;
        let sl_e = (1.0 + bl as f64 * (V4300D_WINDOW_MHZ.1 / freq)) as i64;
        let (sl_s, sl_e) = py_slice(half.len(), sl_s, sl_e);

        let amp_sl = sqsum_abs(&half[sl_s..sl_e]);
        let med = median(&amp_sl);
        if med <= 0.0 {
            return None;
        }
        let car_s = (bl as f64 * (V4300D_CARRIER_MHZ.0 / freq)) as i64;
        let car_e = (bl as f64 * (V4300D_CARRIER_MHZ.1 / freq)) as i64;
        let (car_s, car_e) = py_slice(half.len(), car_s, car_e);
        let carrier_max = slice_max(&sqsum_abs(&half[car_s..car_e]));
        if carrier_max <= V4300D_MIN_CARRIER * med {
            return None;
        }

        let mut x: Option<Vec<Complex64>> = None;
        let mut lines: Vec<f64> = Vec::new();

        let tol = std::cmp::max(2i64, (V4300D_ANCHOR_TOL_HZ / fpb).round_ties_even() as i64);
        let nbtol = std::cmp::max(1i64, tol / 2);
        let fh_bins = ((1e6 / V4300D_LINE_PERIOD_US) / fpb).round_ties_even() as i64;
        let mut main_found = false;
        for ks in [0i64].into_iter().chain(V4300D_SATELLITE_KS) {
            if ks != 0 && !main_found {
                break;
            }
            let f0 = V4300D_CLOCK_HZ + (ks as f64) * V4300D_SATELLITE_HZ;
            let k0 = (f0 / fpb).round_ties_even() as i64;
            let (seg_s, seg_e) = py_slice(half.len(), k0 - tol, k0 + tol + 1);
            let seg = sqsum_abs(&half[seg_s..seg_e]);
            let idx = argmax(&seg);
            let kk = seg_s as i64 + idx as i64;
            let peak = seg[idx];
            let (l_s, l_e) = py_slice(
                half.len(),
                kk - fh_bins - nbtol,
                kk - fh_bins + nbtol + 1,
            );
            let nb1 = slice_max(&sqsum_abs(&half[l_s..l_e]));
            let (r_s, r_e) = py_slice(
                half.len(),
                kk + fh_bins - nbtol,
                kk + fh_bins + nbtol + 1,
            );
            let nb2 = slice_max(&sqsum_abs(&half[r_s..r_e]));
            let comb_nb = if nb1 >= nb2 { nb1 } else { nb2 };
            let (min_med, min_comb) = if ks == 0 {
                (V4300D_MAIN_MIN_MED, V4300D_MAIN_MIN_COMB)
            } else {
                (V4300D_SAT_MIN_MED, V4300D_SAT_MIN_COMB)
            };
            if peak > min_med * med && peak > min_comb * comb_nb {
                self.subtract_line(&mut x, half, kk as usize, &mut lines);
                if ks == 0 {
                    main_found = true;
                }
            }
        }

        while lines.len() < V4300D_MAXLINES {
            let cur: &[Complex64] = match x.as_deref() {
                Some(v) => v,
                None => half,
            };
            let sq_sl = sqsum_abs(&cur[sl_s..sl_e]);
            let med = median(&sq_sl);
            if med <= 0.0 {
                break;
            }
            let k = argmax(&sq_sl);
            let ratio = sq_sl[k] / med;
            let fpeak = ((k as i64 + sl_s as i64) as f64) * fpb;
            let near_known = lines.iter().any(|&f| (fpeak - f).abs() < 30e3);
            if !(ratio > 40.0 || (near_known && ratio > 5.0)) {
                break;
            }
            self.subtract_line(&mut x, half, sl_s + k, &mut lines);
        }
        x
    }
}

// ---------------------------------------------------------------------------
// NTSC analog audio-carrier canceller
// ---------------------------------------------------------------------------

pub(crate) struct AudioCarrierCancel {
    audio_lfreq: f64,
    audio_rfreq: f64,
    blocklen: usize,
    blockcut: usize,
    blockcut_end: usize,
    freq_hz: f64,
    ac3: bool,
    /// `SysParams["ire0"]` — the static system constant, not the calibrated
    /// `DecoderParams["ire0"]` (the reference expression reads `SP["ire0"]`).
    sys_ire0: f64,
    /// `SysParams["hz_ire"]` — likewise the static system constant.
    sys_hz_ire: f64,
}

impl AudioCarrierCancel {
    /// `ac3` mirrors `SysParams["AC3"]` (skips the right carrier).
    /// `sys_ire0` / `sys_hz_ire` must be the static system constants
    /// (`SysTable::ire0`, `SysTable::hz_ire`), not the live calibration levels.
    pub(crate) fn new(
        spec: &DemodSpecRef,
        ac3: bool,
        sys_ire0: f64,
        sys_hz_ire: f64,
    ) -> Self {
        let [audio_lfreq, audio_rfreq] = spec.filters.audio_carrier_freqs;
        Self::from_params(
            audio_lfreq,
            audio_rfreq,
            spec.blocklen,
            spec.blockcut,
            spec.blockcut_end,
            spec.freq_hz,
            ac3,
            sys_ire0,
            sys_hz_ire,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_params(
        audio_lfreq: f64,
        audio_rfreq: f64,
        blocklen: usize,
        blockcut: usize,
        blockcut_end: usize,
        freq_hz: f64,
        ac3: bool,
        sys_ire0: f64,
        sys_hz_ire: f64,
    ) -> Self {
        Self {
            audio_lfreq,
            audio_rfreq,
            blocklen,
            blockcut,
            blockcut_end,
            freq_hz,
            ac3,
            sys_ire0,
            sys_hz_ire,
        }
    }

    fn bandpower(indata_fft: &[Complex64], fpb: f64, f0: f64, width: f64) -> f64 {
        let lo = ((f0 - width) / fpb) as i64;
        let hi = ((f0 + width) / fpb) as i64 + 1;
        let (s, e) = py_slice(indata_fft.len(), lo, hi);
        let vals: Vec<f64> = indata_fft[s..e]
            .iter()
            .map(|&z| {
                let m = np_abs(z);
                m * m
            })
            .collect();
        if vals.is_empty() {
            return f64::NAN;
        }
        pairwise_sum_f64(&vals) / vals.len() as f64
    }

    fn select_carriers(&self, indata_fft: &[Complex64], fpb: f64) -> Vec<f64> {
        let hw = AUDIO_CANCEL_HALFBAND_HZ;
        let mut carriers = vec![self.audio_lfreq];
        if !self.ac3 {
            carriers.push(self.audio_rfreq);
        }
        let mid = (self.audio_lfreq + self.audio_rfreq) / 2.0;
        let mut kept = Vec::new();
        for fa in carriers {
            let sign = if fa < mid { -1.0 } else { 1.0 };
            let band = Self::bandpower(indata_fft, fpb, fa, hw);
            let flank = Self::bandpower(
                indata_fft,
                fpb,
                fa + sign * (hw + 150e3),
                75e3,
            );
            if band >= AUDIO_CANCEL_MIN_SNR * flank {
                kept.push(fa);
            }
        }
        kept
    }

    /// `low[:kl] = spectrum[:kl] * cos(0.5*pi*arange(kl)/kl)**2`, then
    /// `irfft(low, m) * (m/n)`, blanking-centre removal and Hz->IRE scaling.
    fn build_level(&self, spectrum: &[Complex32], centre: f64) -> Vec<f64> {
        let m = AUDIO_CANCEL_SLICE;
        let n = 2 * (spectrum.len() - 1);
        let fpb = self.freq_hz / self.blocklen as f64;
        let kl = (AUDIO_CANCEL_LEVEL_HZ / fpb) as i64;
        let kl_u = if kl < 0 { 0 } else { kl as usize };
        let mut low = vec![Complex64::new(0.0, 0.0); m / 2 + 1];
        let limit = kl_u.min(low.len()).min(spectrum.len());
        let a = 0.5 * PI;
        for j in 0..limit {
            // ndarray: (0.5*pi * arange(kl)) / kl
            let ang = (a * (j as f64)) / (kl_u as f64);
            let c = numpy_cos(ang);
            let w = c * c;
            let sp = spectrum[j];
            // complex64 * float64 -> complex128 component-wise (f64).
            low[j] = Complex64::new(f64::from(sp.re) * w, f64::from(sp.im) * w);
        }
        let ir = ffi_ducc::irfft(&low, m);
        let scale = (m as f64) / (n as f64);
        let denom = 100.0 * self.sys_hz_ire;
        ir.iter()
            .map(|&v| ((v * scale + centre) - self.sys_ire0) / denom)
            .collect()
    }

    /// `band_baseband(spectrum, lo, m, n)` where spectrum is the complex64
    /// rfft of the centred demod: `ifft_f32` and a float32 scale multiply.
    fn baseband_spectrum(
        &self,
        spectrum: &[Complex32],
        lo: i64,
        m: usize,
        n: usize,
    ) -> Vec<Complex32> {
        let (s, e) = py_slice(spectrum.len(), lo, lo + m as i64);
        let band: &[Complex32] = if s < e { &spectrum[s..e] } else { &[] };
        let z = ffi_ducc::ifft_f32(band);
        // Python: scipy.fft.ifft(complex64) * (2.0 * m / n); complex64 array
        // times a Python float is a float32 multiply cast to f32.
        let scale = ((2.0 * m as f64) / n as f64) as f32;
        z.iter()
            .map(|&c| Complex32::new(c.re * scale, c.im * scale))
            .collect()
    }

    /// `band_baseband(indata_fft, lo, m, bl, keep)` where indata_fft is the
    /// complex128 RF half spectrum.
    fn baseband_rf(
        &self,
        indata_fft: &[Complex64],
        lo: i64,
        m: usize,
        bl: usize,
        keep_start: i64,
        keep_stop: i64,
    ) -> Vec<Complex64> {
        let (s, e) = py_slice(indata_fft.len(), lo, lo + m as i64);
        let band: &[Complex64] = if s < e { &indata_fft[s..e] } else { &[] };
        let mut buf = vec![Complex64::new(0.0, 0.0); m];
        // Python `band[keep] = half[lo:lo+m][keep]`: both sides use slice
        // indices relative to the band length; copy the common run.
        let (dst_s, dst_e) = py_slice(m, keep_start, keep_stop);
        let (src_s, src_e) = py_slice(band.len(), keep_start, keep_stop);
        let cnt = (dst_e - dst_s).min(src_e - src_s);
        for i in 0..cnt {
            buf[dst_s + i] = band[src_s + i];
        }
        let z = ffi_ducc::ifft(&buf);
        // complex128 array * Python float: component-wise f64 multiply.
        let scale = (2.0 * m as f64) / bl as f64;
        z.iter()
            .map(|&c| Complex64::new(c.re * scale, c.im * scale))
            .collect()
    }

    fn baseband_phasor(&self, indata_fft: &[Complex64], lo: i64, m: usize, bl: usize, k: i64, hwb: i64) -> Vec<Complex64> {
        let raw = self.baseband_rf(indata_fft, lo, m, bl, k - hwb, k + hwb + 1);
        unit_phasor(&raw)
    }

    /// Port of `RFDecode.audio_carrier_cancel(indata_fft, spectrum, centre)`:
    /// mutates `spectrum` (complex64 rfft of the blanking-centred demod) in
    /// place. `centre` is `Filters["FVideo_rfft_centre"]`.
    pub(crate) fn apply(
        &self,
        indata_fft: &[Complex64],
        spectrum: &mut [Complex32],
        centre: f64,
    ) {
        if spectrum.is_empty() {
            return;
        }
        let bl = self.blocklen;
        let n = 2 * (spectrum.len() - 1);
        let fpb = self.freq_hz / bl as f64;
        let hw = AUDIO_CANCEL_HALFBAND_HZ;

        let carriers = self.select_carriers(indata_fft, fpb);
        if carriers.is_empty() {
            return;
        }
        let m = AUDIO_CANCEL_SLICE;
        let mid = (self.audio_lfreq + self.audio_rfreq) / 2.0;
        let lo = (mid / fpb).round_ties_even() as i64 - (m as i64) / 2;

        // fit = slice(-(-blockcut*m // bl), (bl - blockcut_end)*m // bl)
        let fit_start_i = -((-(self.blockcut as i64 * m as i64)).div_euclid(bl as i64));
        let fit_stop_i = ((bl - self.blockcut_end) as i64 * m as i64).div_euclid(bl as i64);
        let n_i = n as i64;
        let (fit_start, fit_stop) = {
            let norm = |v: i64| -> i64 {
                let w = if v < 0 { v + n_i } else { v };
                w.clamp(0, n_i)
            };
            let s = norm(fit_start_i) as usize;
            let e = norm(fit_stop_i) as usize;
            (s, e)
        };
        let fs = self.freq_hz * (m as f64) / (bl as f64);

        let level = self.build_level(spectrum, centre);
        let mut video = self.baseband_spectrum(spectrum, lo, m, n);
        let mut lines = vec![Complex64::new(0.0, 0.0); m];
        for fa in carriers {
            let k = (fa / fpb).round_ties_even() as i64 - lo;
            let hwb = (hw / fpb) as i64;
            let phasor = self.baseband_phasor(indata_fft, lo, m, bl, k, hwb);
            let (line, _gain) =
                coherent_line_estimate(&video, &phasor, &level, fit_start, fit_stop, fs);
            // video -= line: complex64 in-place subtract with a complex128
            // operand promotes to complex128, subtracts, then casts to f32.
            for i in 0..m {
                let vr = f64::from(video[i].re);
                let vi = f64::from(video[i].im);
                video[i] = Complex32::new((vr - line[i].re) as f32, (vi - line[i].im) as f32);
            }
            for i in 0..m {
                lines[i] = Complex64::new(lines[i].re + line[i].re, lines[i].im + line[i].im);
            }
        }
        band_subtract(spectrum, &lines, lo, n);
    }
}

/// Port of `dsp.unit_phasor`: `s / max(|s|, 1e-6*peak)`, zeros for all-zero
/// input. NumPy's complex128-array / float64-array divide is the reciprocal
/// multiply kernel (`inv = 1/d; re*inv, im*inv`).
fn unit_phasor(s: &[Complex64]) -> Vec<Complex64> {
    let mag: Vec<f64> = s.iter().map(|&z| np_abs(z)).collect();
    if mag.is_empty() {
        return Vec::new();
    }
    let peak = mag.iter().cloned().fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
    if peak == 0.0 {
        return vec![Complex64::new(0.0, 0.0); s.len()];
    }
    let floor = 1e-6 * peak;
    s.iter()
        .zip(mag.iter())
        .map(|(&z, &mg)| {
            let d = np_maximum_f64(mg, floor);
            let inv = 1.0 / d;
            Complex64::new(z.re * inv, z.im * inv)
        })
        .collect()
}

/// Port of `dsp.band_subtract`: in-place subtract from a complex64 rfft.
fn band_subtract(spectrum: &mut [Complex32], x: &[Complex64], lo: i64, n: usize) {
    let m = x.len();
    let xf = ffi_ducc::fft(x);
    // Python: scipy.fft.fft(x) * (n / (2.0 * m)); component-wise f64 multiply.
    let scale = n as f64 / (2.0 * m as f64);
    for j in 0..m {
        let idx = (lo + j as i64) as usize;
        let tr = xf[j].re * scale;
        let ti = xf[j].im * scale;
        let sv = spectrum[idx];
        // In-place -= of a complex128 operand into complex64: promote, subtract
        // in f64, cast back to f32.
        spectrum[idx] = Complex32::new(
            (f64::from(sv.re) - tr) as f32,
            (f64::from(sv.im) - ti) as f32,
        );
    }
}

/// Port of `dsp.coherent_line_estimate` with the default control offsets
/// `(37e3, -53e3)`. `signal` is complex64 (the video baseband), `phasor` is
/// complex128, `level` is float64; the fit spans `[start, stop)`.
fn coherent_line_estimate(
    signal: &[Complex32],
    phasor: &[Complex64],
    level: &[f64],
    start: usize,
    stop: usize,
    fs_hz: f64,
) -> (Vec<Complex64>, f64) {
    let n = signal.len();
    let mcount_i = stop as i64 - start as i64;
    let mcount = mcount_i as f64;

    // steps = np.exp(-2j * np.pi * offsets / fs_hz)
    // -2j * np.pi -> (0.0, -2*pi); complex array * offsets (component-wise);
    // complex128 array / float64 scalar -> reciprocal multiply.
    let inv_fs = 1.0 / fs_hz;
    let c_im0 = -2.0 * PI;
    let steps: Vec<Complex64> = CONTROL_OFFSETS_HZ
        .iter()
        .map(|&off| {
            let im0 = c_im0 * off;
            let im = im0 * inv_fs;
            // np.exp on a pure-imaginary complex128 value: exp(+/-0)=1.
            Complex64::new(numpy_cos(im), numpy_sin(im))
        })
        .collect();

    // _line_sums: numba complex128 plain four-product arithmetic.
    let k = steps.len();
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut b = vec![Complex64::new(0.0, 0.0); 2 * (k + 1)];
    let mut rot = vec![Complex64::new(1.0, 0.0); k];
    for j in start..stop {
        let sig = Complex64::new(f64::from(signal[j].re), f64::from(signal[j].im));
        let ph = phasor[j];
        let z = cmul_plain(sig, Complex64::new(ph.re, -ph.im));
        let lv = level[j];
        s1 += lv;
        s2 += lv * lv;
        b[0] = cadd(b[0], z);
        b[1] = cadd(b[1], Complex64::new(z.re * lv, z.im * lv));
        for i in 0..k {
            let zr = cmul_plain(z, rot[i]);
            b[2 + 2 * i] = cadd(b[2 + 2 * i], zr);
            b[3 + 2 * i] = cadd(b[3 + 2 * i], Complex64::new(zr.re * lv, zr.im * lv));
            rot[i] = cmul_plain(rot[i], steps[i]);
        }
    }
    let det = mcount * s2 - s1 * s1;
    if det <= 0.0 {
        return (vec![Complex64::new(0.0, 0.0); n], 0.0);
    }

    // solve(b0, b1): c0 = (s2*b0 - s1*b1)/det, c1 = (m*b1 - s1*b0)/det,
    // with NumPy complex128-scalar times float and component-wise divide.
    let solve = |b0: Complex64, b1: Complex64| -> ((Complex64, Complex64), f64) {
        let t0 = Complex64::new(s2 * b0.re, s2 * b0.im);
        let t1 = Complex64::new(s1 * b1.re, s1 * b1.im);
        let num0 = Complex64::new(t0.re - t1.re, t0.im - t1.im);
        // np.complex128 scalar / float uses reciprocal multiply (b.imag=0
        // simplifies Smith's algorithm to `(re*inv, im*inv)`, inv = 1/det).
        let inv_det = 1.0 / det;
        let c0 = Complex64::new(num0.re * inv_det, num0.im * inv_det);
        let u0 = Complex64::new(mcount * b1.re, mcount * b1.im);
        let u1 = Complex64::new(s1 * b0.re, s1 * b0.im);
        let num1 = Complex64::new(u0.re - u1.re, u0.im - u1.im);
        let c1 = Complex64::new(num1.re * inv_det, num1.im * inv_det);
        // power = 0.5 * (abs(c0)**2*m + 2*(c0*c1.conj()).real*s1
        //                + abs(c1)**2*s2) / m
        let a0 = python_cabs(c0);
        let term_a = a0.powf(2.0) * mcount;
        let prod = cmul_plain(c0, Complex64::new(c1.re, -c1.im));
        let term_b = (2.0 * prod.re) * s1;
        let a1 = python_cabs(c1);
        let term_c = a1.powf(2.0) * s2;
        let power = (0.5 * (term_a + term_b + term_c)) / mcount;
        ((c0, c1), power)
    };

    let ((c0, c1), power) = solve(b[0], b[1]);
    if power <= 0.0 {
        return (vec![Complex64::new(0.0, 0.0); n], 0.0);
    }
    // control = np.mean([solve(...)[1] for i in range(len(steps))])
    // np.mean over the list: pairwise sum of len k / k.
    let ctrl_vals: Vec<f64> = (0..k)
        .map(|i| solve(b[2 + 2 * i], b[3 + 2 * i]).1)
        .collect();
    let control = pairwise_sum_f64(&ctrl_vals) / k as f64;
    let g = 1.0 - control / power;
    let gain = if g > 0.0 { g } else { 0.0 };

    // gain * (c[0] + c[1] * level) * phasor
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lv = level[i];
        let t = Complex64::new(c0.re + c1.re * lv, c0.im + c1.im * lv);
        let scaled = Complex64::new(gain * t.re, gain * t.im);
        out.push(np_cmul(scaled, phasor[i]));
    }
    (out, gain)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;

    fn fnv_u64(mut h: u64, v: u64) -> u64 {
        h ^= v;
        h.wrapping_mul(FNV_PRIME)
    }
    fn fnv_u32_bytes(mut h: u64, v: u32) -> u64 {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        h
    }
    fn digest_f64(v: &[f64]) -> u64 {
        v.iter().fold(FNV_OFFSET, |h, &x| fnv_u64(h, x.to_bits()))
    }
    fn digest_c128(v: &[Complex64]) -> u64 {
        let mut h = FNV_OFFSET;
        for c in v {
            h = fnv_u64(h, c.re.to_bits());
            h = fnv_u64(h, c.im.to_bits());
        }
        h
    }
    fn digest_c64(v: &[Complex32]) -> u64 {
        let mut h = FNV_OFFSET;
        for c in v {
            h = fnv_u32_bytes(h, c.re.to_bits());
            h = fnv_u32_bytes(h, c.im.to_bits());
        }
        h
    }

    /// xorshift64* matching the generator used to produce the Python goldens.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed)
        }
        fn nxt(&mut self) -> f64 {
            let mut s = self.0;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            self.0 = s;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        }
    }

    fn v4300d_params() -> V4300d {
        V4300d::from_params(32768, 40.0, 40e6)
    }

    fn audio_params(ac3: bool) -> AudioCarrierCancel {
        let al = (1_000_000.0 * 315.0 / 88.0 / 227.5) * 146.25;
        let ar = (1_000_000.0 * 315.0 / 88.0 / 227.5) * 178.75;
        let audio_rfreq = if ac3 { 2_880_000.0 } else { ar };
        AudioCarrierCancel::from_params(
            al,
            audio_rfreq,
            32768,
            1024,
            32,
            40e6,
            ac3,
            8_100_000.0,
            1_700_000.0 / 140.0,
        )
    }

    #[test]
    fn v4300d_dirichlet_and_run_match_reference_bit_for_bit() {
        let d = v4300d_params();
        let deltas = [0.0, 0.37, -0.61, 1.25, 2048.0, 2047.4, -100.125];
        assert_eq!(digest_c128(&d.dirichlet(&deltas)), 18418562252790668944);
        // Reference: `_v4300d_dirichlet_run(2048.37 - 2048, 4097)`
        assert_eq!(
            digest_c128(&d.dirichlet_run(2048.37 - 2048.0, 4097)),
            1526408033426673425
        );
        // Reference: `_v4300d_dirichlet_run(2048.37 - 1024 + 2048, 17)`
        assert_eq!(
            digest_c128(&d.dirichlet_run((2048.37 - 1024.0) + 2048.0, 17)),
            17509773948031969837
        );
        // Run passing exactly through the removable singularity at i=f0.
        assert_eq!(
            digest_c128(&d.dirichlet_run(2048.0 - 2048.0, 4097)),
            13802941054489587693
        );
    }

    fn v4300d_test_input() -> Vec<Complex64> {
        let bl = 32768usize;
        let freq = 40.0f64;
        let freq_hz = 40e6f64;
        let nrf = bl / 2 + 1;
        let mut rng = Rng::new(0x123456789ABCDEF1);
        let mut half: Vec<Complex64> = (0..nrf)
            .map(|_| Complex64::new(rng.nxt(), rng.nxt()))
            .collect();
        let fpb = freq_hz / bl as f64;
        let c0 = (bl as f64 * (6.6 / freq)) as usize;
        let c1 = (bl as f64 * (8.0 / freq)) as usize;
        for v in &mut half[c0..c1] {
            v.re += 30.0;
        }
        let k0 = (8.4672e6 / fpb).round_ties_even() as usize;
        half[k0].re += 60.0;
        let k1 = ((8.4672e6 + 88.2e3) / fpb).round_ties_even() as usize;
        half[k1].re += 40.0;
        let k2 = (8.5e6 / fpb).round_ties_even() as usize;
        half[k2].re += 80.0;
        half
    }

    #[test]
    fn v4300d_apply_matches_reference_samples_and_inactive_cases() {
        let d = v4300d_params();
        let input = v4300d_test_input();
        let out = d.apply(&input).expect("synthetic spur block must be filtered");
        assert_eq!(out.len(), input.len());
        // Line bins are k0=6936, k1=7009, k2=6963 in the blocklen=32768,
        // 40 MHz reference golden (the three lines the reference subtracts).
        let fpb: f64 = 40e6 / 32768.0;
        let k0 = (8.4672e6 / fpb).round_ties_even() as usize;
        let k1 = ((8.4672e6 + 88.2e3) / fpb).round_ties_even() as usize;
        let k2 = (8.5e6 / fpb).round_ties_even() as usize;
        // Reference values (OpenBLAS projection in Python): the Rust pairwise
        // dot can differ in the last few bits, so compare within a tight
        // tolerance and check the lines were removed.
        let want = [
            (k0, -0.01709591401170767, 0.0017442155016848299),
            (k1, 0.0032585780851191693, 0.006821919183080857),
            (k2, -5.311547499786684e-05, -0.00046278055699068565),
        ];
        for &(k, wr, wi) in &want {
            assert!(
                (out[k].re - wr).abs() < 1e-9 && (out[k].im - wi).abs() < 1e-9,
                "bin {k}: got ({}, {}), want ({wr}, {wi})",
                out[k].re,
                out[k].im
            );
            assert!(
                (out[k].re * out[k].re + out[k].im * out[k].im).sqrt() < 0.05,
                "spur bin {k} was not removed"
            );
        }
        // A bin far outside the +-2048-bin subtraction footprint is untouched.
        assert_eq!(out[100].re.to_bits(), input[100].re.to_bits());
        assert_eq!(out[100].im.to_bits(), input[100].im.to_bits());
        // Stateless: a second call yields identical results.
        let out2 = d.apply(&input).unwrap();
        assert_eq!(digest_c128(&out), digest_c128(&out2));

        // Flat random spectrum: carrier gate fails -> unchanged (None).
        let mut rng = Rng::new(999);
        let flat: Vec<Complex64> = (0..input.len())
            .map(|_| Complex64::new(rng.nxt(), rng.nxt()))
            .collect();
        assert!(d.apply(&flat).is_none());
        // Dead (all-zero) region -> unchanged.
        let dead = vec![Complex64::new(0.0, 0.0); input.len()];
        assert!(d.apply(&dead).is_none());
    }

    fn audio_test_inputs() -> (Vec<Complex64>, Vec<Complex32>) {
        let al = (1_000_000.0 * 315.0 / 88.0 / 227.5) * 146.25;
        let ar = (1_000_000.0 * 315.0 / 88.0 / 227.5) * 178.75;
        let bl = 32768usize;
        let freq_hz = 40e6f64;
        let nrf = bl / 2 + 1;
        let nh = bl / 4 + 1;
        let mut rng = Rng::new(0xDEADBEEFCAFEBABE);
        let mut ind: Vec<Complex64> = (0..nrf)
            .map(|_| Complex64::new(rng.nxt(), rng.nxt()))
            .collect();
        let fpb = freq_hz / bl as f64;
        for fa in [al, ar] {
            let lo = ((fa - 250e3) / fpb) as usize;
            let hi = ((fa + 250e3) / fpb) as i64 + 1;
            for v in &mut ind[lo..hi as usize] {
                v.re += 2.0;
            }
        }
        let mut spec: Vec<Complex32> = (0..nh)
            .map(|_| Complex32::new(rng.nxt() as f32, rng.nxt() as f32))
            .collect();
        for i in 0..100 {
            spec[i] = Complex32::new(
                (((i % 7) as i64 - 3) as f64 * 1e5 + 0.5) as f32,
                (((i % 5) as i64 - 2) as f64 * 7e4 - 0.25) as f32,
            );
        }
        let mid = (al + ar) / 2.0;
        let m = 2048usize;
        let lo = (mid / fpb).round_ties_even() as i64 - (m as i64) / 2;
        let mut k_left = 0i64;
        let mut k_right = 0i64;
        for fa in [al, ar] {
            let k0 = (fa / fpb).round_ties_even() as i64 - lo;
            let band_lo = ((fa - 250e3) / fpb) as i64;
            let band_hi = ((fa + 250e3) / fpb) as i64 + 1;
            for v in &mut ind[band_lo as usize..band_hi as usize] {
                *v = Complex64::new(2.0, 0.0);
            }
            ind[(lo + k0) as usize] = Complex64::new(1.0e6, 0.0);
            if fa == al {
                k_left = k0;
            } else {
                k_right = k0;
            }
        }
        for v in &mut spec[lo as usize..(lo as usize + m)] {
            *v = Complex32::new(0.0, 0.0);
        }
        spec[(lo + k_left) as usize] = Complex32::new(0.5, 0.0);
        spec[(lo + k_right) as usize] = Complex32::new(0.25, 0.0);
        (ind, spec)
    }

    #[test]
    fn audio_carrier_cancel_matches_reference_bit_for_bit() {
        let (ind, spec) = audio_test_inputs();

        // NTSC: both carriers active.
        let ntsc = audio_params(false);
        let fpb: f64 = 40e6 / 32768.0;
        let m = 2048usize;
        let mid = (ntsc.audio_lfreq + ntsc.audio_rfreq) / 2.0;
        let lo = (mid / fpb).round_ties_even() as i64 - (m as i64) / 2;
        let n = 2 * (spec.len() - 1);
        let carriers = ntsc.select_carriers(&ind, fpb);
        assert_eq!(carriers.len(), 2);
        let level = ntsc.build_level(&spec, 8_100_000.0);
        assert_eq!(digest_f64(&level), 9216003524225984571);
        let video0 = ntsc.baseband_spectrum(&spec, lo, m, n);
        assert_eq!(digest_c64(&video0), 12516728377845862832);
        let k_left = (ntsc.audio_lfreq / fpb).round_ties_even() as i64 - lo;
        let k_right = (ntsc.audio_rfreq / fpb).round_ties_even() as i64 - lo;
        let hwb = (250e3 / fpb) as i64;
        let p_left = ntsc.baseband_phasor(&ind, lo, m, 32768, k_left, hwb);
        let p_right = ntsc.baseband_phasor(&ind, lo, m, 32768, k_right, hwb);
        assert_eq!(digest_c128(&p_left), 11172402830710904243);
        assert_eq!(digest_c128(&p_right), 7495429234479201072);
        let fs = 40e6 * m as f64 / 32768.0;
        let (line1, gain1) = coherent_line_estimate(&video0, &p_left, &level, 64, 2046, fs);
        assert_eq!(gain1.to_bits(), 0x3fefe976f4721d6c);
        assert_eq!(digest_c128(&line1), 13649558271891323947);
        // video -= line, then second carrier.
        let video1: Vec<Complex32> = video0
            .iter()
            .zip(line1.iter())
            .map(|(v, l)| {
                Complex32::new(
                    (f64::from(v.re) - l.re) as f32,
                    (f64::from(v.im) - l.im) as f32,
                )
            })
            .collect();
        assert_eq!(digest_c64(&video1), 7615609256257593975);
        let (line2, gain2) = coherent_line_estimate(&video1, &p_right, &level, 64, 2046, fs);
        assert_eq!(gain2.to_bits(), 0x3fefe971645ba049);
        assert_eq!(digest_c128(&line2), 17249580590571402201);

        let mut s_ntsc = spec.clone();
        ntsc.apply(&ind, &mut s_ntsc, 8_100_000.0);
        assert_eq!(digest_c64(&s_ntsc), 5133218864229744815);

        // AC3: right carrier (QPSK) skipped; mid/fit follow SP["audio_rfreq"].
        let ac3 = audio_params(true);
        let mut s_ac3 = spec.clone();
        let ac3_carriers = ac3.select_carriers(&ind, fpb);
        assert_eq!(ac3_carriers.len(), 1);
        ac3.apply(&ind, &mut s_ac3, 8_100_000.0);
        assert_eq!(digest_c64(&s_ac3), 18165826592487171195);

        // No carriers present -> spectrum untouched.
        let mut rng = Rng::new(999);
        let flat: Vec<Complex64> = (0..ind.len())
            .map(|_| Complex64::new(rng.nxt(), rng.nxt()))
            .collect();
        let mut s_flat = spec.clone();
        ntsc.apply(&flat, &mut s_flat, 8_100_000.0);
        assert_eq!(digest_c64(&s_flat), digest_c64(&spec));
    }

    #[test]
    fn coherent_line_estimate_matches_reference_bit_for_bit() {
        let m = 2048usize;
        let mut rng = Rng::new(0x0123456789ABCDEF);
        let mut raw = Vec::with_capacity(m);
        let mut level = Vec::with_capacity(m);
        for _ in 0..m {
            raw.push(Complex64::new(rng.nxt(), rng.nxt()));
            level.push(rng.nxt() * 0.3);
        }
        let phasor = unit_phasor(&raw);
        // The standalone golden normalized the same PRNG phasor with NumPy.
        assert_eq!(digest_c128(&phasor), 9500432750609162967);
        assert_eq!(digest_f64(&level), 10867055506082635494);
        let c0t = (0.35f64, -0.22f64);
        let c1t = (0.06f64, 0.045f64);
        let mut signal = Vec::with_capacity(m);
        for j in 0..m {
            let lev = level[j];
            let wr = c0t.0 + c1t.0 * lev;
            let wi = c0t.1 + c1t.1 * lev;
            let pr = phasor[j].re;
            let pi_ = phasor[j].im;
            let lr = wr * pr - wi * pi_;
            let li = wr * pi_ + wi * pr;
            let nr = rng.nxt() * 0.02;
            let ni = rng.nxt() * 0.02;
            signal.push(Complex32::new((lr + nr) as f32, (li + ni) as f32));
        }
        assert_eq!(digest_c64(&signal), 2116989671455100347);
        let (line, gain) = coherent_line_estimate(&signal, &phasor, &level, 64, 2046, 2_500_000.0);
        assert_eq!(gain.to_bits(), 0x3feff62cfd12dd2f);
        assert_eq!(digest_c128(&line), 14127248139443199345);
    }

    #[test]
    fn ffi_c2c_f32_matches_scipy() {
        // `ffi_ducc::fft_f32` / `ifft_f32` (c2c<float>) against
        // scipy.fft.fft / ifft on complex64 arrays (same PRNG input).
        for &(n, in_digest, fft_digest, ifft_digest) in &[
            (2048usize, 3969707645859657025u64, 8322487337258743155u64, 13108047483977425522u64),
            (16384, 5419268026832015050u64, 8399408957186885894u64, 6573747852172596080u64),
        ] {
            let mut rng = Rng::new(777);
            let x: Vec<Complex32> = (0..n)
                .map(|_| Complex32::new(rng.nxt() as f32, rng.nxt() as f32))
                .collect();
            assert_eq!(digest_c64(&x), in_digest, "input n={n}");
            let f = ffi_ducc::fft_f32(&x);
            assert_eq!(digest_c64(&f), fft_digest, "fft_f32 n={n}");
            let b = ffi_ducc::ifft_f32(&x);
            assert_eq!(digest_c64(&b), ifft_digest, "ifft_f32 n={n}");
        }
    }

    #[test]
    fn unit_phasor_matches_reference() {
        let mut rng = Rng::new(4242);
        let mut v: Vec<Complex64> = (0..256)
            .map(|_| Complex64::new(rng.nxt(), rng.nxt()))
            .collect();
        v[5] = Complex64::new(0.0, 0.0);
        let out = unit_phasor(&v);
        assert_eq!(digest_c128(&out), 1319759982191525557);
        let zeros = vec![Complex64::new(0.0, 0.0); 256];
        assert_eq!(digest_c128(&unit_phasor(&zeros)), 9052592289448545061);
    }
}
