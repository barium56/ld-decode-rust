//! PAL analog-audio image canceller (port of ld-decode 8.0
//! `RFDecode.pal_audio_image_cancel`, `RFDecode.image_band` and
//! `filters.image_cancel_moments` / `image_cancel_project` /
//! `image_cancel_line`).
//!
//! The pits carry the video FM carrier `fv` and the audio carriers `fa`
//! summed and hard-limited, so the RF also holds products at `2*fv - fa`.
//! Each is the mirror image of `fa` about the carrier and demodulates as a
//! line at `fv - fa` (5.7-7.2 MHz) in and just above the luminance band.
//! The line is fitted as `Re(w(level) * p)`, `p = exp(j(phi_v - phi_a))`, `w`
//! a cubic polynomial in the video level, by least squares on the demod's
//! analytic signal in the band it can fall in, with a Wiener-style gain from
//! two off-frequency control fits. The beat is carried beside `demod` (as
//! `demod_image`, written to the video record array) and only the written
//! picture is cleaned (`Field.downscale` / `Field.downscale_cvbs` via
//! `image_cleaned_demod`).
//!
//! Numerics follow the reference's compiled form:
//! - `image_cancel_moments` is plain f64 (not fastmath): sequential sums.
//! - `image_cancel_project` is numba fastmath: the phase normalisation uses
//!   the hardware `rsqrtss` + one Newton step, the cubic projections compute
//!   their per-sample products in f32 (FMA contraction as emitted by LLVM),
//!   widen to f64 and accumulate in four interleaved lanes, reduced as
//!   `(lane0 + lane2) + (lane1 + lane3)`; the 0-3 tail samples are added
//!   sequentially to the reduced sums.
//! - `image_cancel_line` is numba fastmath: Horner's rule and the complex
//!   multiply are f64 FMAs, then the f32 stores round once.
//! - `np.linalg.pinv(G, rcond=1e-9)` on the 4x4 Hankel Gram matrix is
//!   replaced by a symmetric Jacobi eigendecomposition with the same
//!   singular-value cutoff: the matrices are symmetric (PSD), and the
//!   ~1e-15 relative difference from LAPACK's SVD does not change any f32
//!   output of the line pass.

use std::cell::RefCell;

use rustfft::num_complex::{Complex32, Complex64};

use crate::ffi_ducc;
use crate::spec::{np_abs, numpy_cos, numpy_sin};

use super::demodblock::{bandpower, DemodSpecRef};

/// Half-width of the RF band each PAL audio carrier's phase is taken from
/// (+-100 kHz deviation, +-150 kHz peak).
const IMAGE_CANCEL_HALFBAND_HZ: f64 = 150e3;
/// Band of the demodulated video the image lines are fitted in.
const IMAGE_CANCEL_BAND_HZ: (f64, f64) = (5.4e6, 7.5e6);
/// The level the image's coupling follows: demod low-passed to here.
const IMAGE_CANCEL_LEVEL_HZ: f64 = 500e3;
/// Polynomial order in that level.
const IMAGE_CANCEL_ORDER: usize = 3;
/// The band the image line is subtracted in: raised-cosine edges
/// 5.0-5.4 MHz and 7.5-7.9 MHz.
const IMAGE_BAND_HZ: (f64, f64, f64, f64) = (5.0e6, 5.4e6, 7.5e6, 7.9e6);
/// `pinv(G, rcond=1e-9)`.
const IMAGE_CANCEL_RCOND: f64 = 1e-9;

/// Geometry constants computed per `(L, fs, start, stop)` in the reference's
/// `_image_cancel_cache`.
struct GeomCache {
    key: (usize, u64, usize, usize),
    b0: usize,
    b1: usize,
    low: Vec<f64>,
    e1: Vec<Complex32>,
    e2: Vec<Complex32>,
}

/// PAL audio-image canceller state for one decoder geometry.
///
/// Create once per decoder (the per-geometry tables are cached) and call
/// [`Self::compute`] on each demodulated block, then [`Self::filter_image_channel`]
/// on the returned beat (`None` -> zeros) to get the `demod_image` channel.
pub(crate) struct PalImageCancel {
    active: bool,
    blocklen: usize,
    blockcut: usize,
    blockcut_end: usize,
    freq_hz: f64,
    freq_hz_demod: f64,
    audio_lfreq: f64,
    audio_rfreq: f64,
    ire0: f64,
    hz_ire: f64,
    cache: RefCell<Option<GeomCache>>,
    image_band_cache: RefCell<Option<(usize, Vec<f32>)>>,
}

impl PalImageCancel {
    /// `active` is the reference's `PALAudioImageCancel and analog_audio`
    /// (the option is PAL-only and the caller must also ensure PAL and that
    /// analog audio is enabled). `sys_ire0` / `sys_hz_ire` are the *system*
    /// constants `SysParams["ire0"]` / `SysParams["hz_ire"]` (PAL:
    /// 7_100_000 and 8000.0), NOT the calibrated `DecoderParams` values.
    pub(crate) fn new(
        spec: &DemodSpecRef,
        active: bool,
        sys_ire0: f64,
        sys_hz_ire: f64,
    ) -> Self {
        Self {
            active,
            blocklen: spec.blocklen,
            blockcut: spec.blockcut,
            blockcut_end: spec.blockcut_end,
            freq_hz: spec.freq_hz,
            freq_hz_demod: spec.freq_hz / 2.0,
            audio_lfreq: spec.filters.audio_carrier_freqs[0],
            audio_rfreq: spec.filters.audio_carrier_freqs[1],
            ire0: sys_ire0,
            hz_ire: sys_hz_ire,
            cache: RefCell::new(None),
            image_band_cache: RefCell::new(None),
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        active: bool,
        blocklen: usize,
        blockcut: usize,
        blockcut_end: usize,
        freq_hz: f64,
        freq_hz_demod: f64,
        audio_lfreq: f64,
        audio_rfreq: f64,
        ire0: f64,
        hz_ire: f64,
    ) -> Self {
        Self {
            active,
            blocklen,
            blockcut,
            blockcut_end,
            freq_hz,
            freq_hz_demod,
            audio_lfreq,
            audio_rfreq,
            ire0,
            hz_ire,
            cache: RefCell::new(None),
            image_band_cache: RefCell::new(None),
        }
    }

    /// True when the canceller is active for this spec.
    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// rfft-bin weights (`n / 2 + 1`) for an `n`-sample block on the demod
    /// lattice: 1 inside the image band, 0 outside, raised-cosine edges
    /// (f32, cached per `n`).
    pub(crate) fn image_band(&self, n: usize) -> Vec<f32> {
        if let Some((cached_n, band)) = self.image_band_cache.borrow().as_ref() {
            if *cached_n == n {
                return band.clone();
            }
        }
        let nfft = n / 2 + 1;
        let d = 1.0 / self.freq_hz_demod;
        let val = 1.0 / ((n as f64) * d);
        let (a, b, c, d_hz) = IMAGE_BAND_HZ;
        let mut band = Vec::with_capacity(nfft);
        for k in 0..nfft {
            let f = (k as f64) * val;
            let up = ((f - a) / (b - a)).clamp(0.0, 1.0);
            let dn = ((d_hz - f) / (d_hz - c)).clamp(0.0, 1.0);
            let w = (0.5 - 0.5 * numpy_cos(std::f64::consts::PI * up))
                * (0.5 - 0.5 * numpy_cos(std::f64::consts::PI * dn));
            band.push(w as f32);
        }
        *self.image_band_cache.borrow_mut() = Some((n, band.clone()));
        band
    }

    /// Exact port of `RFDecode.pal_audio_image_cancel(indata_fft, hilbert,
    /// demod)` as called from `demodblock`.
    ///
    /// `indata_fft` is the positive RF half spectrum (complex128, length
    /// `blocklen/2 + 1`); `hilbert` is the analytic signal on the demod
    /// lattice (length `L`, `blocklen/2` for the half-rate chain); `demod`
    /// is the *unclipped* discriminator output (f64, length `L`). Returns
    /// `None` when inactive or when the block carries neither carrier; else
    /// `Some(total)`, the beat on the demod lattice (f32, length `L`).
    pub(crate) fn compute(
        &self,
        indata_fft: &[Complex64],
        hilbert: &[Complex64],
        demod: &[f64],
    ) -> Option<Vec<f32>> {
        if !self.active {
            return None;
        }
        debug_assert_eq!(IMAGE_CANCEL_ORDER, 3);
        let bl = self.blocklen;
        let l = hilbert.len();
        debug_assert_eq!(demod.len(), l);
        debug_assert_eq!(indata_fft.len(), bl / 2 + 1);
        let fs = self.freq_hz * l as f64 / bl as f64;
        let fpb = self.freq_hz / bl as f64;
        let hw = IMAGE_CANCEL_HALFBAND_HZ;

        let bp = |f0: f64, width: f64| -> f64 {
            let lo = ((f0 - width) / fpb) as i64;
            let hi = ((f0 + width) / fpb) as i64 + 1;
            let n = indata_fft.len() as i64;
            let lo = lo.clamp(0, n) as usize;
            let hi = hi.clamp(0, n) as usize;
            if lo >= hi {
                f64::NAN
            } else {
                bandpower(&indata_fft[lo..hi])
            }
        };
        let mid = (self.audio_lfreq + self.audio_rfreq) / 2.0;
        let mut carriers: Vec<f64> = Vec::with_capacity(2);
        for fa in [self.audio_lfreq, self.audio_rfreq] {
            let side = if fa < mid { -1.0 } else { 1.0 };
            let flank = fa + side * (hw + 100e3);
            if bp(fa, 40e3) >= 5.0 * bp(flank, 50e3) {
                carriers.push(fa);
            }
        }
        if carriers.is_empty() {
            return None;
        }

        // start = -(-blockcut * L // bl), stop = (bl - blockcut_end) * L // bl
        let start = (self.blockcut * l).div_ceil(bl);
        let stop = (bl - self.blockcut_end) * l / bl;
        debug_assert!(start <= stop && stop <= l);
        let n = stop - start;

        let key = (l, fs.to_bits(), start, stop);
        let need_cache = match self.cache.borrow().as_ref() {
            Some(c) => c.key != key,
            None => true,
        };
        if need_cache {
            *self.cache.borrow_mut() = Some(self.build_cache(l, fs, start, stop, key));
        }
        let cache_ref = self.cache.borrow();
        let cache = cache_ref.as_ref().expect("geometry cache built above");

        // dspec = rfft(demod); sig = ifft of the doubled fit-band bins (f32);
        // level = normalized low-passed demod.
        let dspec = ffi_ducc::rfft(demod);
        let mut sb = vec![Complex32::new(0.0, 0.0); l];
        {
            let hi = cache.b1.min(dspec.len()).min(l);
            let lo = cache.b0.min(hi);
            for k in lo..hi {
                let v = dspec[k];
                sb[k] = Complex32::new((2.0 * v.re) as f32, (2.0 * v.im) as f32);
            }
        }
        let mut sig = ffi_ducc::ifft_f32(&sb);
        let mut level = {
            let mut prod = Vec::with_capacity(dspec.len());
            for k in 0..dspec.len() {
                let v = dspec[k];
                let lo = cache.low[k];
                prod.push(Complex64::new(v.re * lo, v.im * lo));
            }
            ffi_ducc::irfft(&prod, l)
        };
        for v in level.iter_mut() {
            *v -= self.ire0;
        }
        let level_scale = 100.0 * self.hz_ire;
        for v in level.iter_mut() {
            *v /= level_scale;
        }

        let (lo_lv, hi_lv) = percentile_1_99(&level[start..stop]);
        let mean = 0.5 * (lo_lv + hi_lv);
        let span = (0.5 * (hi_lv - lo_lv)).max(0.05);
        let mut x = Vec::with_capacity(l);
        for &v in &level {
            let clipped = v.clamp(lo_lv, hi_lv);
            x.push(((clipped - mean) / span) as f32);
        }

        // pv = unit_phasor(hilbert).astype(complex64, copy=False)
        let pv = unit_phasor_complex64(hilbert);

        let mut g: Option<[[f64; 4]; 4]> = None;
        let mut ginv: Option<[[f64; 4]; 4]> = None;
        let mut total = vec![0.0f32; l];

        for &fa in &carriers {
            let k0 = ((fa - hw) / fpb) as i64;
            let k1 = ((fa + hw) / fpb) as i64 + 1;
            let nrf = indata_fft.len() as i64;
            let lo = k0.clamp(0, nrf) as usize;
            let hi = k1.clamp(0, nrf) as usize;
            let mut ab = vec![Complex32::new(0.0, 0.0); l];
            if hi > lo {
                for k in lo..hi {
                    let v = indata_fft[k];
                    ab[k] = Complex32::new(v.re as f32, v.im as f32);
                }
            }
            let a = ffi_ducc::ifft_f32(&ab);
            let peak = a
                .iter()
                .map(|&z| np_abs_f32(z))
                .fold(0.0f32, |m, v| if v > m { v } else { m });
            let peak = peak as f64;
            if peak == 0.0 {
                continue;
            }
            let afloor = 1e-6 * peak;
            let (p, y) = image_cancel_project(
                &sig, &pv, &a, afloor, &x, start, stop, &cache.e1, &cache.e2,
            );
            if g.is_none() {
                let m = image_cancel_moments(&x, start, stop);
                let mut gg = [[0.0f64; 4]; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        gg[i][j] = m[i + j];
                    }
                }
                ginv = Some(pinv_sym4(&gg, IMAGE_CANCEL_RCOND));
                g = Some(gg);
            }
            let gg = g.as_ref().unwrap();
            let gi = ginv.as_ref().unwrap();
            let c = matvec4(gi, &y[0]);
            let pw = power(gg, &c, n);
            if pw <= 0.0 {
                continue;
            }
            let c1 = matvec4(gi, &y[1]);
            let c2 = matvec4(gi, &y[2]);
            let control = 0.5 * (power(gg, &c1, n) + power(gg, &c2, n));
            let gain = (1.0 - control / pw).max(0.0);
            let cg = [
                Complex64::new(c[0].re * gain, c[0].im * gain),
                Complex64::new(c[1].re * gain, c[1].im * gain),
                Complex64::new(c[2].re * gain, c[2].im * gain),
                Complex64::new(c[3].re * gain, c[3].im * gain),
            ];
            image_cancel_line(&mut sig, &mut total, &p, &x, &cg);
        }
        Some(total)
    }

    /// Filter the image beat the way `demodblock` does:
    /// `irfft(rfft(image) * FVideo_rfft32[0] * image_band(len(image)), n=blocklen)`
    /// (returns `blocklen` f32 samples; the caller cuts
    /// `[blockcut .. blocklen - blockcut_end]`).
    pub(crate) fn filter_image_channel(
        &self,
        image: &[f32],
        fvideo0: &[Complex32],
        blocklen: usize,
    ) -> Vec<f32> {
        let spec = ffi_ducc::rfft_f32(image);
        let band = self.image_band(image.len());
        debug_assert_eq!(spec.len(), fvideo0.len());
        debug_assert_eq!(spec.len(), band.len());
        let mut prod = Vec::with_capacity(spec.len());
        for k in 0..spec.len() {
            // numpy complex64 multiply (fmaf form) then complex64 * float32.
            let a = spec[k];
            let b = fvideo0[k];
            let re = a.re.mul_add(b.re, -(a.im * b.im));
            let im = a.re.mul_add(b.im, a.im * b.re);
            // complex64 * float32 promotes the weight to complex64 (w + 0i)
            // and uses the same fmaf complex multiply; this matters for the
            // sign of zero in the bands where the weight is 0.0.
            let w = band[k];
            let zero = 0.0f32;
            let re2 = re.mul_add(w, -(im * zero));
            let im2 = re.mul_add(zero, im * w);
            prod.push(Complex32::new(re2, im2));
        }
        irfft_1d_f32(&prod, blocklen)
    }

    fn build_cache(
        &self,
        l: usize,
        fs: f64,
        start: usize,
        stop: usize,
        key: (usize, u64, usize, usize),
    ) -> GeomCache {
        let nfft = l / 2 + 1;
        // np.fft.rfftfreq(L, 1.0 / fs): val = 1.0 / (L * d); f[k] = k * val
        let d = 1.0 / fs;
        let val = 1.0 / ((l as f64) * d);
        let (lo_hz, hi_hz) = IMAGE_CANCEL_BAND_HZ;
        let mut b0 = 0usize;
        let mut b1 = 0usize;
        let mut found = false;
        let mut low = Vec::with_capacity(nfft);
        for k in 0..nfft {
            let f = (k as f64) * val;
            if f >= lo_hz && f <= hi_hz {
                if !found {
                    b0 = k;
                    found = true;
                }
                b1 = k + 1;
            }
            low.push(if f < IMAGE_CANCEL_LEVEL_HZ { 1.0 } else { 0.0 });
        }
        let n = stop - start;
        let make_rot = |off: f64| -> Vec<Complex32> {
            // np.exp(-2j * np.pi * off / fs * t).astype(np.complex64):
            // the complex product's imaginary part is fma(ai, t, ar*0.0)
            // (ar = +0.0), and np.exp(0 + j*y) == cos(y) + j*sin(y).
            let base = ((-2.0 * std::f64::consts::PI) * off) / fs;
            let mut rot = Vec::with_capacity(n);
            for t in 0..n {
                let phase = base.mul_add(t as f64, 0.0);
                rot.push(Complex32::new(
                    numpy_cos(phase) as f32,
                    numpy_sin(phase) as f32,
                ));
            }
            rot
        };
        let e1 = make_rot(37e3);
        let e2 = make_rot(-53e3);
        GeomCache {
            key,
            b0,
            b1,
            low,
            e1,
            e2,
        }
    }
}

/// `scipy.fft.irfft(complex64, n)` for a power-of-two `n > 1000` (the
/// decoder's `blocklen`), matching scipy's one-dimensional ducc plan
/// bit-for-bit.
///
/// SciPy's 1-D `c2r` (`in.ndim() == 1`) asks ducc for
/// `rfftpass::make_pass(n, vectorize=true)`, which for even `n > 1000` with
/// `n % 8 == 0` is `rfftp_complexify`: the half spectrum is packed into an
/// `n`-float array, a pre-pass folds it into `n/2` complex values with the
/// `UnityRoots(n)` twiddles, and a single-precision **unnormalized** complex
/// inverse transform of length `n/2` follows, then a `1/n` float scaling.
/// The batched [`ffi_ducc::irfft_f32_batch_rows_strided`] entry takes the
/// 2-D ducc path (`vectorize=false` plan) and rounds differently, so the
/// 1-D path is reconstructed here from `ffi_ducc::ifft_f32` (the 1-D
/// `cfftpass` plan): `ifft_f32` scales by `2/n`, and an extra `0.5` gives
/// the `1/n` result exactly (both scales are powers of two).
fn irfft_1d_f32(half_spectrum: &[Complex32], n: usize) -> Vec<f32> {
    if n > 1000 && n % 8 == 0 {
        return c2r_complexify_f32(half_spectrum, n);
    }
    // Fallback for non-standard block lengths: the batched 2-D ducc c2r
    // (bit-exact for the video stack's multi-row scipy call, not for
    // scipy's 1-D plan).
    let padded_len = n / 2 + 1;
    let mut padded = vec![Complex32::new(0.0, 0.0); padded_len];
    let m = half_spectrum.len().min(padded_len);
    padded[..m].copy_from_slice(&half_spectrum[..m]);
    let mut out = vec![0.0f32; n];
    ffi_ducc::irfft_f32_batch_rows_strided(1, n, &padded, padded_len, &mut out);
    out
}

/// One `UnityRoots<float>` entry generator (`calc` in
/// `vendor/ducc0/math/unity_roots.h`, evaluated in f64 like `Thigh=double`).
fn unity_root_calc(mut x: usize, n: usize, ang: f64) -> (f64, f64) {
    x <<= 3;
    if x < 4 * n {
        if x < 2 * n {
            if x < n {
                let z = x as f64 * ang;
                (numpy_cos(z), numpy_sin(z))
            } else {
                let z = (2 * n - x) as f64 * ang;
                (numpy_sin(z), numpy_cos(z))
            }
        } else {
            x -= 2 * n;
            if x < n {
                let z = x as f64 * ang;
                (-numpy_sin(z), numpy_cos(z))
            } else {
                let z = (2 * n - x) as f64 * ang;
                (-numpy_cos(z), numpy_sin(z))
            }
        }
    } else {
        x = 8 * n - x;
        if x < 2 * n {
            if x < n {
                let z = x as f64 * ang;
                (numpy_cos(z), -numpy_sin(z))
            } else {
                let z = (2 * n - x) as f64 * ang;
                (numpy_sin(z), -numpy_cos(z))
            }
        } else {
            x -= 2 * n;
            if x < n {
                let z = x as f64 * ang;
                (-numpy_sin(z), -numpy_cos(z))
            } else {
                let z = (2 * n - x) as f64 * ang;
                (-numpy_cos(z), -numpy_sin(z))
            }
        }
    }
}

/// `UnityRoots<float>(n)[idx]` for `idx` in `0..=n/4` (`operator[]` with
/// `T=float`: the f64 products are rounded to f32 once).
fn unity_roots_prefix(n: usize) -> Vec<Complex32> {
    let pi: f64 = std::f64::consts::PI;
    let ang = 0.25 * pi / n as f64;
    let nval = (n + 2) / 2;
    let mut shift = 1usize;
    while (1usize << shift) * (1usize << shift) < nval {
        shift += 1;
    }
    let mask = (1usize << shift) - 1;
    let mut v1 = vec![(0.0f64, 0.0f64); mask + 1];
    v1[0] = (1.0, 0.0);
    for (i, slot) in v1.iter_mut().enumerate().skip(1) {
        *slot = unity_root_calc(i, n, ang);
    }
    let nv2 = (nval + mask) / (mask + 1);
    let mut v2 = vec![(0.0f64, 0.0f64); nv2];
    v2[0] = (1.0, 0.0);
    for (i, slot) in v2.iter_mut().enumerate().skip(1) {
        *slot = unity_root_calc(i * (mask + 1), n, ang);
    }
    let count = n / 4 + 1;
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let (i, sign) = if 2 * idx <= n { (idx, 1.0) } else { (n - idx, -1.0) };
        let x1 = v1[i & mask];
        let x2 = v2[i >> shift];
        let re = (x1.0 * x2.0 - x1.1 * x2.1) as f32;
        let im = (sign * (x1.0 * x2.1 + x1.1 * x2.0)) as f32;
        out.push(Complex32::new(re, im));
    }
    out
}

/// `rfftp_complexify<float>` backward pass for `n` (power of two, `n > 1000`):
/// scipy 1-D `irfft(complex64, n)` bit-for-bit. Input `half_spectrum` may be
/// shorter than `n/2+1` (scipy zero-pads before its plan).
fn c2r_complexify_f32(half_spectrum: &[Complex32], n: usize) -> Vec<f32> {
    debug_assert!(n % 8 == 0 && n > 1000);
    let pad = |i: usize| -> Complex32 {
        if i < half_spectrum.len() {
            half_spectrum[i]
        } else {
            Complex32::new(0.0, 0.0)
        }
    };
    // general_c2r's float layout: cc[0]=DC real, (re,im) pairs for bins
    // 1..n/2-1, cc[n-1]=Nyquist real.
    let mut cc = vec![0.0f32; n];
    cc[0] = pad(0).re;
    for i in 1..(n / 2) {
        let v = pad(i);
        cc[2 * i - 1] = v.re;
        cc[2 * i] = v.im;
    }
    cc[n - 1] = pad(n / 2).re;

    let roots = unity_roots_prefix(n);
    let mut cch = vec![Complex32::new(0.0, 0.0); n / 2];
    cch[0] = Complex32::new(cc[0] + cc[n - 1], cc[0] - cc[n - 1]);
    let mut i = 1usize;
    let mut xi = n / 2 - 1;
    while i <= xi {
        let t1 = Complex32::new(cc[2 * i - 1], cc[2 * i]);
        let t2 = Complex32::new(cc[2 * xi - 1], -cc[2 * xi]);
        let xe = Complex32::new(t1.re + t2.re, t1.im + t2.im);
        let d = Complex32::new(t1.re - t2.re, t1.im - t2.im);
        let r = roots[i];
        // C++ `Cmplx<float>` multiply: plain f32 ops (no FMA contraction on
        // the SSE2 build).
        let xo_re = d.re * r.re - d.im * r.im;
        let xo_im = d.re * r.im + d.im * r.re;
        // cch[i] = xe + (-xo.im, xo.re); cch[xi] = conj(xe) + (xo.im, xo.re).
        // In source order: when i == xi the second store overwrites.
        cch[i] = Complex32::new(xe.re - xo_im, xe.im + xo_re);
        cch[xi] = Complex32::new(xe.re + xo_im, -xe.im + xo_re);
        i += 1;
        xi -= 1;
    }
    // Unnormalized inverse length n/2 then /n = ifft_f32(cch) * 0.5.
    let res = ffi_ducc::ifft_f32(&cch);
    let mut out = Vec::with_capacity(n);
    for z in res {
        out.push(z.re * 0.5f32);
        out.push(z.im * 0.5f32);
    }
    out
}

/// `np.abs(complex64)`: numpy's scaled float32 hypot, empirically
/// `m * sqrtf(fmaf(q, q, 1.0f))` with `m = max(|re|, |im|)`, `s = min`,
/// `q = float32(double(s) / double(m))`.
fn np_abs_f32(z: Complex32) -> f32 {
    let ax = z.re.abs();
    let ay = z.im.abs();
    let (m, s) = if ax >= ay { (ax, ay) } else { (ay, ax) };
    if m == 0.0 {
        return 0.0;
    }
    if m.is_infinite() {
        return f32::INFINITY;
    }
    if m.is_nan() {
        return f32::NAN;
    }
    let q = ((s as f64) / (m as f64)) as f32;
    let t = q.mul_add(q, 1.0f32);
    m * t.sqrt()
}

/// `s / np.maximum(np.abs(s), 1e-6 * peak)` as complex64, with numpy's
/// complex128 / float64 division (reciprocal multiply) and f64 `np.abs`.
fn unit_phasor_complex64(s: &[Complex64]) -> Vec<Complex32> {
    let mags: Vec<f64> = s.iter().map(|&z| np_abs(z)).collect();
    let peak = mags.iter().fold(0.0f64, |m, &v| if v > m { v } else { m });
    if peak == 0.0 {
        return vec![Complex32::new(0.0, 0.0); s.len()];
    }
    let floor = 1e-6 * peak;
    let mut out = Vec::with_capacity(s.len());
    for (z, &mag) in s.iter().zip(&mags) {
        let den = if mag > floor { mag } else { floor };
        let inv = 1.0 / den;
        out.push(Complex32::new((z.re * inv) as f32, (z.im * inv) as f32));
    }
    out
}

/// `np.percentile(a, (1, 99))` (linear method, numpy 2.5):
/// `quantile = q / 100`, `virtual_index = (n - 1) * quantile`,
/// `gamma = virtual_index - floor(virtual_index)`, and the `_lerp` rule
/// (`a + (b - a) * t`, or `b - (b - a) * (1 - t)` when `t >= 0.5`).
fn percentile_1_99(values: &[f64]) -> (f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let quantile = |q: f64| -> f64 {
        if n == 0 {
            return f64::NAN;
        }
        let vi = (n - 1) as f64 * (q / 100.0);
        let (prev, next, gamma) = if vi >= (n - 1) as f64 {
            (n - 1, n - 1, 0.0)
        } else if vi < 0.0 {
            (0, 0, 0.0)
        } else {
            let prev = vi.floor();
            let prev_i = prev as usize;
            let next_i = (prev_i + 1).min(n - 1);
            (prev_i, next_i, vi - prev)
        };
        let a = sorted[prev];
        let b = sorted[next];
        let diff = b - a;
        let t = gamma;
        if t >= 0.5 {
            b - diff * (1.0 - t)
        } else {
            a + diff * t
        }
    };
    (quantile(1.0), quantile(99.0))
}

/// `image_cancel_moments` (not fastmath): sum(x**m) over the kept samples,
/// m = 0..6, sequential f64 additions.
fn image_cancel_moments(x: &[f32], start: usize, stop: usize) -> [f64; 7] {
    let mut m = [0.0f64; 7];
    for &xv in &x[start..stop] {
        // LLVM narrows the products to f32 before widening for the f64 sums
        // (verified against numba 0.68's compiled loop): x2 = f32(x*x),
        // x3 = f32(x2*x); the higher powers are f32 products too.
        let x2 = xv * xv;
        let x3 = x2 * xv;
        m[0] += 1.0;
        m[1] += xv as f64;
        m[2] += x2 as f64;
        m[3] += x3 as f64;
        m[4] += (x2 * x2) as f64;
        m[5] += (x2 * x3) as f64;
        m[6] += (x3 * x3) as f64;
    }
    m
}

/// Hardware `rsqrtss` (LLVM's fastmath expansion of `1.0 / sqrt(x)` in
/// `image_cancel_project`, followed by one Newton step). The non-x86 fallback
/// is correctly rounded (parity is only defined against the x86-64 reference).
#[inline]
fn rsqrt_approx(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            use std::arch::x86_64::{_mm_cvtss_f32, _mm_rsqrt_ss, _mm_set_ss};
            _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)))
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        1.0f32 / x.sqrt()
    }
}

/// Per-sample f32 product terms for `image_cancel_project`, exactly as the
/// numba-fastmath vectorised loop computes them (FMA contraction included):
/// returns `terms[group][re/im][x**0..x**3]`.
#[inline]
fn sample_terms(
    sig: Complex32,
    p: Complex32,
    x: f32,
    e1: Complex32,
    e2: Complex32,
) -> [[[f32; 4]; 2]; 3] {
    let sre = sig.re;
    let sim = sig.im;
    let pre = p.re;
    let pim = p.im;
    let zr = sim.mul_add(pim, pre * sre);
    let zi = sim.mul_add(pre, -(pim * sre));
    let x2 = x * x;
    let x3 = x * x2;
    let z1r = zr.mul_add(e1.re, -(zi * e1.im));
    let z1i = zr.mul_add(e1.im, zi * e1.re);
    let z2r = zr.mul_add(e2.re, -(zi * e2.im));
    let z2i = zr.mul_add(e2.im, zi * e2.re);
    [
        [
            [zr, x * zr, x2 * zr, x3 * zr],
            [zi, x * zi, x2 * zi, x3 * zi],
        ],
        [
            [z1r, x * z1r, x2 * z1r, x3 * z1r],
            [z1i, x * z1i, x2 * z1i, x3 * z1i],
        ],
        [
            [z2r, x * z2r, x2 * z2r, x3 * z2r],
            [z2i, x * z2i, x2 * z2i, x3 * z2i],
        ],
    ]
}

/// Port of numba-fastmath `filters.image_cancel_project`.
///
/// Returns `(p, y)`: `p` is the unit phase `pv * conj(a) / max(|a|, afloor)`
/// for all `L` samples (f32), `y[3][4]` the projections of `z`, `z*e1` and
/// `z*e2` onto `1, x, x**2, x**3` (complex f64).
#[allow(clippy::too_many_arguments)]
fn image_cancel_project(
    sig: &[Complex32],
    pv: &[Complex32],
    a: &[Complex32],
    afloor: f64,
    x: &[f32],
    start: usize,
    stop: usize,
    e1: &[Complex32],
    e2: &[Complex32],
) -> (Vec<Complex32>, [[Complex64; 4]; 3]) {
    let l = sig.len();
    debug_assert_eq!(pv.len(), l);
    debug_assert_eq!(a.len(), l);
    debug_assert_eq!(x.len(), l);
    debug_assert!(start <= stop && stop <= l);
    debug_assert_eq!(e1.len(), stop - start);
    debug_assert_eq!(e2.len(), stop - start);

    // fl2 = np.float32(afloor) * np.float32(afloor)
    let af = afloor as f32;
    let fl2 = af * af;

    // p[t] = pv[t] * conj(a[t]) / max(|a[t]|, afloor). LLVM's fastmath
    // expansion: 1/sqrt(s) = rsqrtss(s) refined by one Newton step in f32.
    let mut p = vec![Complex32::new(0.0, 0.0); l];
    for t in 0..l {
        let are = a[t].re;
        let aim = a[t].im;
        let s0 = are * are;
        let s1 = aim.mul_add(aim, s0);
        let s = if s1 >= fl2 { s1 } else { fl2 };
        if s == 0.0 {
            // The reference raises ZeroDivisionError here (only reachable
            // if peak rounded to zero, which the caller skips).
            continue;
        }
        let r = rsqrt_approx(s);
        let u = s * r;
        let v = u.mul_add(r, -3.0f32);
        let w = r * -0.5f32;
        let inv = w * v;
        let vre = pv[t].re;
        let vim = pv[t].im;
        let tr = are * vre;
        let pr = vim.mul_add(aim, tr);
        let ti = aim * vre;
        let pi = vim.mul_add(are, -ti);
        p[t] = Complex32::new(pr * inv, pi * inv);
    }

    // Projections: 4-lane f64 accumulation of f32 terms (LLVM's AVX2
    // vectorisation of the kept-sample loop), reduced lane-wise as
    // (lane0 + lane2) + (lane1 + lane3), then the 0-3 tail samples added
    // sequentially.
    let count = stop - start;
    let nvec = count & !3;
    let mut acc = [[[[0.0f64; 4]; 4]; 2]; 3];
    for group in 0..(nvec / 4) {
        let base = start + group * 4;
        for lane in 0..4 {
            let t = base + lane;
            let terms = sample_terms(sig[t], p[t], x[t], e1[t - start], e2[t - start]);
            for grp in 0..3 {
                for comp in 0..2 {
                    for pw in 0..4 {
                        acc[grp][comp][pw][lane] += terms[grp][comp][pw] as f64;
                    }
                }
            }
        }
    }
    let mut sums = [[[0.0f64; 4]; 2]; 3];
    for grp in 0..3 {
        for comp in 0..2 {
            for pw in 0..4 {
                let lanes = acc[grp][comp][pw];
                sums[grp][comp][pw] = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
            }
        }
    }
    for t in (start + nvec)..stop {
        let terms = sample_terms(sig[t], p[t], x[t], e1[t - start], e2[t - start]);
        for grp in 0..3 {
            for comp in 0..2 {
                for pw in 0..4 {
                    sums[grp][comp][pw] += terms[grp][comp][pw] as f64;
                }
            }
        }
    }
    let mut y = [[Complex64::new(0.0, 0.0); 4]; 3];
    for grp in 0..3 {
        for pw in 0..4 {
            y[grp][pw] = Complex64::new(sums[grp][0][pw], sums[grp][1][pw]);
        }
    }
    (p, y)
}

/// Port of numba-fastmath `filters.image_cancel_line`: Horner in f64 with
/// FMA at each step, complex multiply with one fused product each, f32
/// stores rounding once, and `total[t] += Re(line)` in f64 -> f32.
fn image_cancel_line(
    sig: &mut [Complex32],
    total: &mut [f32],
    p: &[Complex32],
    x: &[f32],
    cg: &[Complex64; 4],
) {
    let (c0r, c0i) = (cg[0].re, cg[0].im);
    let (c1r, c1i) = (cg[1].re, cg[1].im);
    let (c2r, c2i) = (cg[2].re, cg[2].im);
    let (c3r, c3i) = (cg[3].re, cg[3].im);
    for t in 0..sig.len() {
        let xt = x[t] as f64;
        let wr = c3r.mul_add(xt, c2r).mul_add(xt, c1r).mul_add(xt, c0r);
        let wi = c3i.mul_add(xt, c2i).mul_add(xt, c1i).mul_add(xt, c0i);
        let pre = p[t].re as f64;
        let pim = p[t].im as f64;
        let lr = wr.mul_add(pre, -(wi * pim));
        let li = wr.mul_add(pim, wi * pre);
        let sre = sig[t].re as f64;
        let sim = sig[t].im as f64;
        sig[t].re = (sre - lr) as f32;
        sig[t].im = (sim - li) as f32;
        total[t] = ((total[t] as f64) + lr) as f32;
    }
}

/// `np.linalg.pinv(G, rcond=1e-9)` for a symmetric 4x4 real matrix via cyclic
/// Jacobi eigendecomposition. For symmetric `G = V diag(lambda) V^T`, the
/// Moore-Penrose inverse is `sum_{|lambda| > cutoff} (1/lambda) v v^T`
/// with `cutoff = rcond * max |lambda|`.
fn pinv_sym4(g: &[[f64; 4]; 4], rcond: f64) -> [[f64; 4]; 4] {
    let mut a = *g;
    let mut v = [[0.0f64; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _sweep in 0..64 {
        let mut off = 0.0f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                off += a[p][q] * a[p][q];
            }
        }
        if off == 0.0 {
            break;
        }
        let diag = (0..4).map(|i| a[i][i].abs()).fold(0.0f64, f64::max);
        if off.sqrt() <= 1e-15 * diag.max(1e-300) {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq == 0.0 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..4 {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        let nkp = c * akp - s * akq;
                        let nkq = s * akp + c * akq;
                        a[k][p] = nkp;
                        a[p][k] = nkp;
                        a[k][q] = nkq;
                        a[q][k] = nkq;
                    }
                }
                for k in 0..4 {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let eig = [a[0][0], a[1][1], a[2][2], a[3][3]];
    let max_s = eig.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
    let cutoff = rcond * max_s;
    let mut out = [[0.0f64; 4]; 4];
    for k in 0..4 {
        let lam = eig[k];
        if lam.abs() > cutoff {
            let inv = 1.0 / lam;
            for i in 0..4 {
                for j in 0..4 {
                    out[i][j] += (v[i][k] * v[j][k]) * inv;
                }
            }
        }
    }
    out
}

/// `Ginv @ y` for real 4x4 `Ginv` and complex f64 4-vector `y`.
fn matvec4(g: &[[f64; 4]; 4], y: &[Complex64; 4]) -> [Complex64; 4] {
    let mut out = [Complex64::new(0.0, 0.0); 4];
    for i in 0..4 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for j in 0..4 {
            let gij = g[i][j];
            re += gij * y[j].re;
            im += gij * y[j].im;
        }
        out[i] = Complex64::new(re, im);
    }
    out
}

/// `power(c) = 0.5 * float(np.real(np.conj(c) @ (G @ c))) / n` — the fitted
/// line's mean power without forming it.
fn power(g: &[[f64; 4]; 4], c: &[Complex64; 4], n: usize) -> f64 {
    let mut gc = [Complex64::new(0.0, 0.0); 4];
    for i in 0..4 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for j in 0..4 {
            let gij = g[i][j];
            re += gij * c[j].re;
            im += gij * c[j].im;
        }
        gc[i] = Complex64::new(re, im);
    }
    let mut sum_re = 0.0f64;
    for i in 0..4 {
        // real part of conj(c[i]) * gc[i]
        sum_re += c[i].re * gc[i].re + c[i].im * gc[i].im;
    }
    0.5 * sum_re / (n as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic LCG shared with the reference oracle used to freeze the
    // goldens (numpy 2.5.5 / scipy 1.18.1 / numba 0.68.1 on Windows x64).
    struct Lcg(u32);
    impl Lcg {
        fn new(seed: u32) -> Self {
            Lcg(seed)
        }
        fn u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0
        }
        fn u01(&mut self) -> f64 {
            (self.u32() >> 8) as f64 * (1.0 / 16777216.0)
        }
        fn sym(&mut self) -> f64 {
            self.u01() * 2.0 - 1.0
        }
    }

    fn fnv_words(words: impl Iterator<Item = u32>) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for w in words {
            h = (h ^ w as u64).wrapping_mul(0x100000001b3);
        }
        h
    }
    fn fnv_words64(words: impl Iterator<Item = u64>) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for w in words {
            h = (h ^ w).wrapping_mul(0x100000001b3);
        }
        h
    }
    fn fnv_f32(v: &[f32]) -> u64 {
        fnv_words(v.iter().map(|x| x.to_bits()))
    }
    fn fnv_pair32(re: &[f32], im: &[f32]) -> u64 {
        fnv_words(re.iter().chain(im.iter()).map(|x| x.to_bits()))
    }
    fn lcg_c32(rng: &mut Lcg, n: usize) -> Vec<Complex32> {
        let re: Vec<f32> = (0..n).map(|_| rng.sym() as f32).collect();
        let im: Vec<f32> = (0..n).map(|_| rng.sym() as f32).collect();
        re.into_iter()
            .zip(im)
            .map(|(r, i)| Complex32::new(r, i))
            .collect()
    }
    fn check_f32(label: &str, got: &[f32], hash: u64, samples: &[(usize, u32)]) {
        assert_eq!(fnv_f32(got), hash, "{label}: full hash");
        for &(i, want) in samples {
            assert_eq!(
                got[i].to_bits(),
                want,
                "{label}[{i}]: {} vs bits {want:#010x}",
                got[i]
            );
        }
    }
    fn test_cancel(blocklen: usize, blockcut: usize, blockcut_end: usize) -> PalImageCancel {
        PalImageCancel::from_parts(
            true,
            blocklen,
            blockcut,
            blockcut_end,
            40e6,
            20e6,
            683593.75,
            1066406.25,
            7_100_000.0,
            8000.0,
        )
    }

    #[test]
    fn kernels_match_reference_numba_fastmath() {
        let mut rng = Lcg::new(0xDEADBEEF);
        let l = 32usize;
        let pv = lcg_c32(&mut rng, l);
        let a = lcg_c32(&mut rng, l);
        let sig0 = lcg_c32(&mut rng, l);
        let x: Vec<f32> = (0..l).map(|_| rng.sym() as f32).collect();

        // p does not depend on n.
        const P_HASH: u128 = 0x18f5115568e913077;
        const P_SAMPLE: [(usize, u32, u32); 3] =
            [(0, 3195756697, 3173421067), (17, 1057205755, 3129907804), (31, 1024382410, 3201384092)];
        // n = 12, 13, 14, 15 (start = 3): y hash, total hash, sig hash.
        const Y_HASH: [u64; 4] = [
            0xe9a62822a637b2ed,
            0x7ce89f8678a6630a,
            0x29415d854d2b28e6,
            0xc512f453d9638305,
        ];
        const TOTAL_HASH: [u64; 4] = [
            0x7c595d76d0d60cf8,
            0xc28c9f2d569bfa97,
            0x94ab6aa77a3ff963,
            0x8c1bc460ad3b5047,
        ];
        const SIG_HASH: [u64; 4] = [
            0x9f1a2096d6500581,
            0x45dc98f7a782c144,
            0x961154736150a76f,
            0x52c143038a6e48b3,
        ];
        // y[0][0], y[1][2], y[2][3] bit patterns (re, im) per n.
        const Y_SAMPLE: [[u64; 6]; 4] = [
            [0xc0004a2dd7800000, 0xbffe5c6b19f00000, 0xbfd8223d2af29fd0, 0xbfee5ad3e6b8fbec, 0x3fb6503818e6158e, 0x3ff5c8bdb79b231e],
            [0xbffd5be1b3000000, 0xc00020bfb3f80000, 0x3fc0bcbe9cc19160, 0xbfe85c955b5fdb18, 0x3fe0a61d770cb20f, 0xbfd81a99662429e0],
            [0xbffc13174b000000, 0xbfff10927df00000, 0x3fe3af770746082c, 0xbfe0bd42b0cf2110, 0x3fe58d6d0d0a6210, 0xbfa6e5bfa4a4d03c],
            [0xc001c5bdfd800000, 0xbffcf26525f00000, 0x3ff678221e10d71a, 0xbfb2f35b2bfd3ca0, 0xbfdfa2e4ea7691c8, 0xbff3e44272bed38c],
        ];
        const TOTAL_SAMPLE: [[u32; 4]; 4] = [
            [0xbe1e70ac, 0x3fcd7b73, 0x3f3429a6, 0xbe8a16df],
            [0xbd1ced02, 0x3fcf859d, 0x3ddf187f, 0x3dcebedd],
            [0xbe85d3cd, 0x3f9e6edb, 0x3f2e99a9, 0xbdeff1e3],
            [0xbd134735, 0x4008fd4b, 0x3eed1fd7, 0x3eac86a5],
        ];
        // sig samples at indices 0, 3, 17, 31 (re, im).
        const SIG_SAMPLE: [[(u32, u32); 4]; 4] = [
            [(1063679767, 3212429989), (3222463837, 1071148706), (3217961503, 1032640210), (1062760517, 1050348558)],
            [(1061726652, 3208900936), (3222530674, 1049620698), (3212971732, 3200925469), (1056119285, 1058665822)],
            [(1065411177, 3212141222), (3220618785, 1072689402), (3217779232, 1045144712), (1060201234, 1061358037)],
            [(1061687135, 3207836248), (3224708334, 1073265204), (3215942978, 3199221124), (1047823885, 1052217096)],
        ];
        const M_BITS: [[u64; 7]; 4] = [
            [0x4028000000000000, 0x400b2e93d0000000, 0x40130167b2eb3240, 0x4003bda3088b8cae, 0x400ea738d2a3e007, 0x4001cf457eda6400, 0x400ae578081a48c0],
            [0x402a000000000000, 0x400eb45f00000000, 0x4013c7f2b0eb3240, 0x40046c7c398b8cae, 0x400ef43678a3e007, 0x4001f12c395a6400, 0x400af46586fa48c0],
            [0x402c000000000000, 0x40081af1e0000000, 0x401680c3c0eb3240, 0x3fffddb64317195c, 0x401154479851f004, 0x3ffdc5bc0ab4c800, 0x400d79bb76fa48c0],
            [0x402e000000000000, 0x400c992940000000, 0x4017c3c318eb3240, 0x400159aa5b8b8cae, 0x4011ba296e51f004, 0x3ffeaa9d4eb4c800, 0x400dba014dfa48c0],
        ];

        for (idx, n) in [12usize, 13, 14, 15].into_iter().enumerate() {
            let start = 3usize;
            let stop = start + n;
            let e1 = lcg_c32(&mut rng, n);
            let e2 = lcg_c32(&mut rng, n);
            let cg: [Complex64; 4] = std::array::from_fn(|_| {
                let re = rng.sym();
                let im = rng.sym();
                Complex64::new(re, im)
            });
            let (p, y) = image_cancel_project(&sig0, &pv, &a, 0.25, &x, start, stop, &e1, &e2);
            let pre: Vec<f32> = p.iter().map(|z| z.re).collect();
            let pim: Vec<f32> = p.iter().map(|z| z.im).collect();
            let got_p = fnv_f32(&pre) as u128 ^ ((fnv_f32(&pim) as u128) << 1);
            assert_eq!(got_p, P_HASH, "n={n}: p hash");
            for &(i, re, im) in &P_SAMPLE {
                assert_eq!(
                    (p[i].re.to_bits(), p[i].im.to_bits()),
                    (re, im),
                    "n={n}: p[{i}]"
                );
            }
            let mut y_words = Vec::with_capacity(24);
            for grp in 0..3 {
                for pw in 0..4 {
                    y_words.push(y[grp][pw].re.to_bits());
                    y_words.push(y[grp][pw].im.to_bits());
                }
            }
            assert_eq!(fnv_words64(y_words.into_iter()), Y_HASH[idx], "n={n}: y hash");
            let ys = Y_SAMPLE[idx];
            let y_samples = [
                (y[0][0].re, ys[0], "y[0][0].re"),
                (y[0][0].im, ys[1], "y[0][0].im"),
                (y[1][2].re, ys[2], "y[1][2].re"),
                (y[1][2].im, ys[3], "y[1][2].im"),
                (y[2][3].re, ys[4], "y[2][3].re"),
                (y[2][3].im, ys[5], "y[2][3].im"),
            ];
            for &(v, want, name) in &y_samples {
                assert_eq!(v.to_bits(), want, "n={n}: {name}");
            }
            let mut sig = sig0.clone();
            let mut total = vec![0.0f32; l];
            image_cancel_line(&mut sig, &mut total, &p, &x, &cg);
            assert_eq!(fnv_f32(&total), TOTAL_HASH[idx], "n={n}: total hash");
            for (k, &want) in TOTAL_SAMPLE[idx].iter().enumerate() {
                let i = [0usize, 3, 17, 31][k];
                assert_eq!(total[i].to_bits(), want, "n={n}: total[{i}]");
            }
            let sre: Vec<f32> = sig.iter().map(|z| z.re).collect();
            let sim: Vec<f32> = sig.iter().map(|z| z.im).collect();
            assert_eq!(fnv_pair32(&sre, &sim), SIG_HASH[idx], "n={n}: sig hash");
            for (&i, &(re, im)) in [0usize, 3, 17, 31].iter().zip(SIG_SAMPLE[idx].iter()) {
                assert_eq!(
                    (sig[i].re.to_bits(), sig[i].im.to_bits()),
                    (re, im),
                    "n={n}: sig[{i}]"
                );
            }
            let m = image_cancel_moments(&x, start, stop);
            for i in 0..7 {
                assert_eq!(m[i].to_bits(), M_BITS[idx][i], "n={n}: M[{i}]");
            }
        }
    }

    #[test]
    fn image_band_matches_reference() {
        let cases: [(usize, u64, &[(usize, u32)]); 3] = [
            (64, 0xa6e5b317d2343a8e, &[(17, 0x3f62f202), (18, 0x3f800000), (24, 0x3f800000)]),
            (512, 0x8c7943b580972f92, &[(129, 0x3cbf422a), (133, 0x3ef693cd), (139, 0x3f800000), (197, 0x3f04b619)]),
            (
                16384,
                0xcb97a050678108e8,
                &[(4097, 0x37c0c3a5), (4259, 0x3efdf038), (4424, 0x3f800000), (5324, 0x3f800000), (6144, 0x3f800000), (6307, 0x3f0107e4)],
            ),
        ];
        for &(n, hash, samples) in &cases {
            let c = PalImageCancel::from_parts(true, 2 * n, 16, 16, 40e6, 20e6, 683593.75, 1066406.25, 7_100_000.0, 8000.0);
            let b = c.image_band(n);
            assert_eq!(b.len(), n / 2 + 1);
            check_f32(&format!("band_{n}"), &b, hash, samples);
        }
    }

    fn synth(
        bl: usize,
        seed: u32,
        bands: &[(usize, usize)],
        carrier_scale: f64,
    ) -> (Vec<Complex64>, Vec<Complex64>, Vec<f64>) {
        let l = bl / 2;
        let nrf = bl / 2 + 1;
        let mut rng = Lcg::new(seed);
        let mut indata = Vec::with_capacity(nrf);
        for k in 0..nrf {
            let re = rng.sym();
            let im = rng.sym();
            let strong = bands.iter().any(|&(lo, hi)| lo <= k && k < hi);
            let s = if strong { carrier_scale } else { 1.0 };
            indata.push(Complex64::new(re * s, im * s));
        }
        let mut hilb = Vec::with_capacity(l);
        for _ in 0..l {
            let re = rng.sym() * 1e5;
            let im = rng.sym() * 1e5;
            hilb.push(Complex64::new(re, im));
        }
        let mut demod = Vec::with_capacity(l);
        for _ in 0..l {
            demod.push(7_100_000.0 + rng.sym() * 1e6);
        }
        (indata, hilb, demod)
    }
    fn make_fv(seed: u32, n: usize) -> Vec<Complex32> {
        let mut rng = Lcg::new(seed);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let re = rng.sym() as f32;
            let im = rng.sym() as f32;
            out.push(Complex32::new(re, im));
        }
        out
    }

    #[test]
    fn compute_small_matches_reference() {
        // Both carrier bands present: only the left carrier passes the Wiener
        // gain, matching the reference.
        let (indata, hilb, demod) = synth(1024, 0x5EED0001, &[(13, 22), (23, 32)], 500.0);
        let c = test_cancel(1024, 32, 32);
        let res = c.compute(&indata, &hilb, &demod).expect("carriers present");
        assert_eq!(res.len(), 512);
        check_f32(
            "small_both",
            &res,
            0xc85475d608509b3d,
            &[
                (0, 3322195729),
                (1, 3318456778),
                (7, 3324650678),
                (16, 3322700989),
                (255, 3313871328),
                (511, 1168876107),
            ],
        );
        let fv = make_fv(0xF117E001, res.len() / 2 + 1);
        let filt = c.filter_image_channel(&res, &fv, 1024);
        assert_eq!(filt.len(), 1024);
        check_f32(
            "small_filt",
            &filt,
            0x6f81e716c76f0b3c,
            &[
                (0, 0xc4babe36),
                (1, 0xc46d2319),
                (100, 0x4415aab0),
                (512, 0xc35fdf60),
                (1023, 0xc396617c),
            ],
        );

        // Left carrier band only: same single surviving carrier, same result.
        let (indata, hilb, demod) = synth(1024, 0x5EED0001, &[(13, 22)], 500.0);
        let res = c.compute(&indata, &hilb, &demod).expect("left carrier present");
        assert_eq!(fnv_f32(&res), 0xc85475d608509b3d);

        // No carrier bands: None.
        let (indata, hilb, demod) = synth(1024, 0x5EED0001, &[], 500.0);
        assert!(c.compute(&indata, &hilb, &demod).is_none());

        // Inactive canceller: None regardless of carriers.
        let (indata, hilb, demod) = synth(1024, 0x5EED0001, &[(13, 22), (23, 32)], 500.0);
        let off = PalImageCancel::from_parts(false, 1024, 32, 32, 40e6, 20e6, 683593.75, 1066406.25, 7_100_000.0, 8000.0);
        assert!(!off.is_active());
        assert!(off.compute(&indata, &hilb, &demod).is_none());
    }

    #[test]
    fn compute_tail_matches_reference() {
        // Kept-sample counts 56, 55, 54, 53 (remainder 0, 3, 2, 1 mod 4).
        let cases: [(usize, u64, usize, &[(usize, u32)]); 4] = [
            (8, 0x4f406f701dbf0cc5, 56, &[(0, 0xc4db22b4), (1, 0xc5d33bfb), (31, 0x452e5d21), (63, 0xc5d114ca)]),
            (10, 0xb91ad935adb394b5, 55, &[(0, 0xc43947f1), (1, 0xc52b7860), (31, 0x44a51991), (63, 0xc529ca6a)]),
            (12, 0xb9b23f3a46fd0825, 54, &[(0, 0), (1, 0), (31, 0), (63, 0)]),
            (14, 0xb9b23f3a46fd0825, 53, &[(0, 0), (1, 0), (31, 0), (63, 0)]),
        ];
        for &(cut_end, hash, kept, samples) in &cases {
            let (indata, hilb, demod) = synth(128, 0x5EED0002, &[(1, 4)], 200.0);
            let c = test_cancel(128, 8, cut_end);
            let l = hilb.len();
            assert_eq!((128 - cut_end) * l / 128 - (8 * l).div_ceil(128), kept);
            let res = c.compute(&indata, &hilb, &demod).expect("right carrier present");
            check_f32(&format!("rem_cut{cut_end}"), &res, hash, samples);
        }
    }

    #[test]
    fn compute_full_matches_reference() {
        let (indata, hilb, demod) = synth(32768, 0xF0110001, &[(437, 683), (750, 997)], 200.0);
        let c = test_cancel(32768, 1024, 32);
        let res = c.compute(&indata, &hilb, &demod).expect("carriers present");
        assert_eq!(res.len(), 16384);
        check_f32(
            "full",
            &res,
            0x0e5433d98da73f7f,
            &[
                (0, 1136015069),
                (1, 3285708019),
                (512, 1132297094),
                (8000, 3297147101),
                (16383, 1143633198),
            ],
        );
        let fv = make_fv(0xF117E002, res.len() / 2 + 1);
        let filt = c.filter_image_channel(&res, &fv, 32768);
        assert_eq!(filt.len(), 32768);
        check_f32(
            "full_filt",
            &filt,
            0x6198ee2aba7daec8,
            &[
                (0, 0x43cd486f),
                (1, 0x439083d8),
                (1000, 0x426827f3),
                (16384, 0xc3d51bb9),
                (32767, 0x42d6c91d),
            ],
        );
    }
}
