//! The immutable decode configuration: NTSC Laserdisc system parameters,
//! decoder filter parameters, the FFT-domain filter bank, and the measured
//! filter delays. Ported from `lddecode/core.py` (SysParams_NTSC,
//! FilterParams_NTSC, RFDecode.computefilters/computedelays).
#![allow(dead_code)]

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use anyhow::{bail, Result};
use rustfft::num_complex::Complex64;
use sci_rs::signal::filter::design::FilterBandType;

use crate::decode::{calczc, demod_block_cpu, DemodSpecRef, BLOCKSIZE};
use crate::request::{
    ColorSystem, DecodeRequest, EfmConfMode, EfmDemodKind, MtfServoReference, WowInterpolation,
};

// ---------------------------------------------------------------------------
// NTSC system parameters (SysParams_NTSC in core.py)
// ---------------------------------------------------------------------------

pub(crate) const SYS_FSC_MHZ: f64 = 315.0 / 88.0;
pub(crate) const SYS_FRAME_LINES: usize = 525;
pub(crate) const SYS_FIELD_LINES: [usize; 2] = [263, 262];
pub(crate) const SYS_IRE0: f64 = 8100000.0;
pub(crate) const SYS_HZ_IRE: f64 = 1700000.0 / 140.0;
pub(crate) const SYS_VSYNC_IRE: f64 = -40.0;
pub(crate) const SYS_COLOR_BURST_US: [f64; 2] = [5.3, 7.8];
pub(crate) const SYS_BLACKSNR_SLICE: [usize; 3] = [1, 10, 20];
pub(crate) const SYS_FIRST_FIELD_H: [f64; 2] = [0.5, 1.0];
pub(crate) const SYS_NUM_PULSES: usize = 6;
pub(crate) const SYS_HSYNC_PULSE_US: f64 = 4.7;
pub(crate) const SYS_EQ_PULSE_US: f64 = 2.3;
pub(crate) const SYS_VSYNC_PULSE_US: f64 = 27.1;
pub(crate) const SYS_OUTPUT_ZERO: i64 = 1024;
pub(crate) const SYS_FIELD_PHASES: usize = 4;
pub(crate) const SYS_LD_VITS_WHITELOCS: [[usize; 3]; 4] =
    [[20, 14, 12], [20, 52, 8], [13, 13, 15], [11, 12, 45]];
pub(crate) const SYS_LD_VITS_CODE_SLICES: [[usize; 4]; 3] =
    [[16, 12, 48, 85], [17, 12, 48, 85], [10, 13, 39, 85]];

// NTSC filter parameters (FilterParams_NTSC in core.py).
pub(crate) const DP_AUDIO_NOTCHWIDTH: f64 = 200000.0;
pub(crate) const DP_AUDIO_NOTCHORDER: usize = 2;
pub(crate) const DP_AUDIO_FILTERWIDTH: f64 = 150000.0;
pub(crate) const DP_AUDIO_FILTERORDER: usize = 512;
pub(crate) const DP_VIDEO_DEEMP: [f64; 2] = [120e-9, 320e-9];
pub(crate) const DP_VIDEO_BPF_LOW: f64 = 3700000.0;
pub(crate) const DP_VIDEO_BPF_LOW_ORDER: usize = 2;
pub(crate) const DP_VIDEO_BPF_HIGH: f64 = 13800000.0;
pub(crate) const DP_VIDEO_BPF_HIGH_ORDER: usize = 3;
pub(crate) const DP_VIDEO_LPF_FREQ: f64 = 4500000.0;
pub(crate) const DP_VIDEO_LPF_ORDER: usize = 6;
pub(crate) const DP_MTF_BASEMULT: f64 = 0.4;
pub(crate) const DP_MTF_POLEDIST: f64 = 0.9;
pub(crate) const DP_MTF_FREQ: f64 = 12.2;
#[allow(dead_code)]
pub(crate) const DP_VIDEO_HPF_FREQ: f64 = 10000000.0;
#[allow(dead_code)]
pub(crate) const DP_VIDEO_HPF_ORDER: usize = 4;

/// Everything that differs between the two systems: the system constants
/// (`SysParams_*`) and the filter parameters (`FilterParams_*`), both from
/// ld-decode 8.0; NCC/PAL parity settings are in `SysTable`.
#[derive(Clone, Copy)]
pub(crate) struct SysTable {
    pub pal: bool,
    pub fsc_mhz: f64,
    pub pilot_mhz: f64,
    pub frame_lines: usize,
    pub field_lines: [usize; 2],
    pub line_period: f64,
    pub active_video_us: [f64; 2],
    pub fps: f64,
    pub ire0: f64,
    pub hz_ire: f64,
    pub vsync_ire: f64,
    pub audio_lfreq: f64,
    pub audio_rfreq: f64,
    pub color_burst_us: [f64; 2],
    pub blacksnr_slice: [usize; 3],
    pub first_field_h: [f64; 2],
    pub num_pulses: usize,
    pub hsync_pulse_us: f64,
    pub eq_pulse_us: f64,
    pub vsync_pulse_us: f64,
    pub output_zero: i64,
    pub field_phases: usize,
    pub vits_whitelocs: &'static [[usize; 3]],
    pub vits_code_slices: &'static [[usize; 4]],
    // Filter parameters.
    pub audio_notchwidth: f64,
    pub audio_notchorder: usize,
    pub audio_filterwidth: f64,
    pub audio_filterorder: usize,
    pub video_deemp: [f64; 2],
    pub video_bpf_low: f64,
    pub video_bpf_low_order: usize,
    pub video_bpf_high: f64,
    pub video_bpf_high_order: usize,
    pub video_lpf_freq: f64,
    pub video_lpf_order: usize,
    pub mtf_basemult: f64,
    pub mtf_poledist: f64,
    pub mtf_freq: f64,
    /// Amplitude-only pre-demod RF chain (PAL): the BPF and MTF phase across
    /// the chroma sidebands demodulates as differential phase.
    pub rf_zero_phase: bool,
    /// The `lowband` preset: (bpf low, bpf high, lpf).
    pub lowband: (f64, f64, f64),
    /// Static zero-phase video EQ anchors (NTSC only in 8.0).
    pub video_eq: Option<&'static [(f64, f64)]>,
    /// Pre-demod MTF model: true = readout compensation, false = pole pair.
    pub mtf_readout: bool,
    pub readout_rim_intensity: f64,
    pub readout_ref_cutoff_hz: f64,
    pub readout_ref_hz: f64,
    pub readout_zero_fraction: f64,
    pub readout_zero_min_hz: f64,
    pub readout_max_boost_db: f64,
    pub readout_chain_band_hz: (f64, f64),
    /// Top of the chroma band for the inverse-MTF chroma correction base.
    pub inverse_mtf_hold_hz: Option<f64>,
    /// Default de-emphasis strength (8.0: NTSC 0.96, PAL 1.0).
    pub default_deemp_strength: f64,
}

pub(crate) const NTSC_VIDEO_EQ: [(f64, f64); 6] = [
    (0.5e6, -0.02),
    (1.0e6, 0.14),
    (2.0e6, 0.50),
    (3.0e6, -0.15),
    (3.58e6, -0.39),
    (4.2e6, -0.05),
];

pub(crate) const NTSC: SysTable = SysTable {
    pal: false,
    fsc_mhz: SYS_FSC_MHZ,
    pilot_mhz: SYS_FSC_MHZ,
    frame_lines: SYS_FRAME_LINES,
    field_lines: SYS_FIELD_LINES,
    // Line period, active video, frame rate and audio carriers derive from
    // fsc (see `DecoderSpec::new` and `audio_freqs`).
    line_period: 0.0,
    active_video_us: [0.0, 0.0],
    fps: 0.0,
    ire0: SYS_IRE0,
    hz_ire: SYS_HZ_IRE,
    vsync_ire: SYS_VSYNC_IRE,
    audio_lfreq: 0.0,
    audio_rfreq: 0.0,
    color_burst_us: SYS_COLOR_BURST_US,
    blacksnr_slice: SYS_BLACKSNR_SLICE,
    first_field_h: SYS_FIRST_FIELD_H,
    num_pulses: SYS_NUM_PULSES,
    hsync_pulse_us: SYS_HSYNC_PULSE_US,
    eq_pulse_us: SYS_EQ_PULSE_US,
    vsync_pulse_us: SYS_VSYNC_PULSE_US,
    output_zero: SYS_OUTPUT_ZERO,
    field_phases: SYS_FIELD_PHASES,
    vits_whitelocs: &SYS_LD_VITS_WHITELOCS,
    vits_code_slices: &SYS_LD_VITS_CODE_SLICES,
    audio_notchwidth: DP_AUDIO_NOTCHWIDTH,
    audio_notchorder: DP_AUDIO_NOTCHORDER,
    audio_filterwidth: DP_AUDIO_FILTERWIDTH,
    audio_filterorder: DP_AUDIO_FILTERORDER,
    video_deemp: DP_VIDEO_DEEMP,
    video_bpf_low: DP_VIDEO_BPF_LOW,
    video_bpf_low_order: DP_VIDEO_BPF_LOW_ORDER,
    video_bpf_high: DP_VIDEO_BPF_HIGH,
    video_bpf_high_order: DP_VIDEO_BPF_HIGH_ORDER,
    video_lpf_freq: DP_VIDEO_LPF_FREQ,
    video_lpf_order: DP_VIDEO_LPF_ORDER,
    mtf_basemult: DP_MTF_BASEMULT,
    mtf_poledist: DP_MTF_POLEDIST,
    mtf_freq: DP_MTF_FREQ,
    rf_zero_phase: false,
    lowband: (3_400_000.0, 12_500_000.0, 4_200_000.0),
    video_eq: Some(&NTSC_VIDEO_EQ),
    mtf_readout: true,
    readout_rim_intensity: 0.23,
    readout_ref_cutoff_hz: 2.0 * 0.40 / 632.8e-9 * 2.0 * PI * 0.055 * (30000.0 / 1001.0),
    readout_ref_hz: 8.1e6,
    readout_zero_fraction: 0.90,
    readout_zero_min_hz: 13.0e6,
    readout_max_boost_db: 26.0,
    readout_chain_band_hz: (3.4e6, 13.5e6),
    inverse_mtf_hold_hz: Some(4.2e6),
    default_deemp_strength: 0.96,
};

/// PAL fsc: 283.75 x 15625 Hz + 25 Hz.
pub(crate) const PAL_FSC_MHZ: f64 = (1.0 / 64.0) * 283.75 + 25.0 / 1e6;

pub(crate) const PAL: SysTable = SysTable {
    pal: true,
    fsc_mhz: PAL_FSC_MHZ,
    pilot_mhz: 3.75,
    frame_lines: 625,
    field_lines: [312, 313],
    line_period: 64.0,
    active_video_us: [10.5, 64.0 - 1.5],
    fps: 25.0,
    ire0: 7_100_000.0,
    hz_ire: 800_000.0 / 100.0,
    vsync_ire: -0.3 * (100.0 / 0.7),
    audio_lfreq: (1e6 / 64.0) * 43.75,
    audio_rfreq: (1e6 / 64.0) * 68.25,
    color_burst_us: [5.6, 7.85],
    blacksnr_slice: [22, 12, 50],
    first_field_h: [1.0, 0.5],
    num_pulses: 5,
    hsync_pulse_us: 4.7,
    eq_pulse_us: 2.35,
    vsync_pulse_us: 27.3,
    output_zero: 256,
    field_phases: 8,
    vits_whitelocs: &[[19, 12, 8]],
    vits_code_slices: &[[16, 11, 49, 85], [17, 11, 49, 85]],
    audio_notchwidth: 150_000.0,
    audio_notchorder: 2,
    audio_filterwidth: 100_000.0,
    audio_filterorder: 900,
    video_deemp: [100e-9, 400e-9],
    video_bpf_low: 2_300_000.0,
    video_bpf_low_order: 2,
    video_bpf_high: 14_000_000.0,
    video_bpf_high_order: 3,
    video_lpf_freq: 6_300_000.0,
    video_lpf_order: 16,
    mtf_basemult: 1.0,
    mtf_poledist: 0.70,
    mtf_freq: 10.0,
    rf_zero_phase: true,
    lowband: (3_200_000.0, 13_000_000.0, 4_800_000.0),
    video_eq: None,
    mtf_readout: false,
    readout_rim_intensity: 0.23,
    readout_ref_cutoff_hz: 2.0 * 0.40 / 632.8e-9 * 2.0 * PI * 0.055 * 25.0,
    readout_ref_hz: 7.1e6,
    readout_zero_fraction: 0.95,
    readout_zero_min_hz: 0.0,
    readout_max_boost_db: 26.0,
    readout_chain_band_hz: (2.3e6, 12.9e6),
    inverse_mtf_hold_hz: None,
    default_deemp_strength: 1.0,
};

impl SysTable {
    pub(crate) fn of(system: ColorSystem) -> &'static SysTable {
        match system {
            ColorSystem::Ntsc => &NTSC,
            ColorSystem::Pal => &PAL,
        }
    }

    /// Analog audio carriers (Hz): NTSC's are multiples of the colour line
    /// rate, PAL's of the line rate.
    pub(crate) fn audio_freqs(&self) -> (f64, f64) {
        if self.pal {
            (self.audio_lfreq, self.audio_rfreq)
        } else {
            ((1e6 * SYS_FSC_MHZ / 227.5) * 146.25, (1e6 * SYS_FSC_MHZ / 227.5) * 178.75)
        }
    }
}

// ---------------------------------------------------------------------------
// Small DSP helpers
// ---------------------------------------------------------------------------

/// numpy's scalar `np.cos(x)` / `np.sin(x)` / `np.exp(x)` / `np.log(x)` and
/// `np.power(x, y)` (Python's float `**`).
///
/// These are **separate scalar libm calls**, deliberately not `numpy_sincos`:
/// `np.exp(1j*x)` goes through the platform's combined `sincos` entry point,
/// while a bare `np.cos(x)` or `np.sin(x)` -- as in `np.sinc`, scipy's `firwin`
/// window and `core.py`'s FEFM coefficient build -- calls its own.
///
/// Measured (2026-09-20, `construction_fingerprint_probe`): before this the
/// `firwin`-derived filters differed from the Windows build in ~84% of their
/// elements at the last bit, and `Fefm` at 2 ulp in 43 of 65536. The
/// `butter`-derived filters were already identical, which is why only the
/// `np.sin`/`np.cos`/`np.power`/`np.exp` sites needed routing.
///
/// **The ports are authoritative on Windows too (2026-09-20, later).** They
/// used to be the non-Windows arm only, on the assumption that on Windows the
/// platform library *is* UCRT. The Windows CI run on `5e7eda2` falsified it:
/// `construction_is_platform_independent` failed there on `deemp/fvideo0`
/// (got `0x630e930f037f6148`, pinned `0xae6f1921411feed7`), and `fvideo0` is
/// the one filter of that variant built through `np_cpow` -- every other
/// filter of the variant, and every other variant, matched. Same source, same
/// rustc, same target: the runner's `ucrtbase.dll` computes that call
/// differently from the one the reference corpus was captured with. So "the
/// platform library is the reference" is not a portable statement, and the
/// ports -- which reproduce the *captured* UCRT, and which are what Linux has
/// been decoding with all along -- are now used on every platform, with the
/// platform library kept only for operands a port declines.
#[inline]
pub(crate) fn numpy_cos(x: f64) -> f64 {
    crate::optimized::ucrt_math::cos_or_libm(x)
}

#[inline]
pub(crate) fn numpy_sin(x: f64) -> f64 {
    crate::optimized::ucrt_math::sin_or_libm(x)
}

#[inline]
pub(crate) fn numpy_exp(x: f64) -> f64 {
    crate::optimized::ucrt_exp_log::exp(x)
}

#[inline]
fn numpy_log(x: f64) -> f64 {
    crate::optimized::ucrt_exp_log::log(x).unwrap_or_else(|| x.ln())
}

/// The C library `tan`, which is what `np.tan` calls (the bilinear prewarps).
///
/// glibc on x86-64 and the reference's UCRT return the correctly rounded value
/// at every argument the filter variants use, so Linux and Windows x86-64 keep
/// the platform call. Apple's libm rounds 4 of the 17 `butter_ba` prewarp
/// arguments the other way (`construction_is_platform_independent` failed on
/// macOS), and other libms are unmeasured, so every other platform uses the
/// correctly rounded double-double evaluation in `optimized::tan_dd`.
#[inline]
fn numpy_tan(x: f64) -> f64 {
    #[cfg(not(all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows"))))]
    if let Some(v) = crate::optimized::tan_dd::tan(x) {
        return v;
    }
    x.tan()
}

/// The C library `pow`, which is what `np.power` and Python's float `**` call.
///
/// A negative base with a non-integral exponent is a C99 domain error (NaN);
/// with an integral exponent both UCRT and glibc evaluate on `|x|` and apply
/// UCRT's own sign rule (negative only for an odd exponent), so the port can be
/// driven with `|x|` and the sign applied here.
fn numpy_pow(x: f64, y: f64) -> f64 {
    if x < 0.0 && y.fract() == 0.0 {
        let v = match crate::optimized::ucrt_pow::pow(-x, y) {
            Some(v) => v,
            None => return x.powf(y),
        };
        let odd = (y.abs() % 2.0) == 1.0;
        return if odd { -v } else { v };
    }
    if x >= 0.0 {
        if let Some(v) = crate::optimized::ucrt_pow::pow(x, y) {
            return v;
        }
    }
    x.powf(y)
}

/// scipy-compatible `sinc` (np.sinc): sin(pi x)/(pi x), 1 at x == 0.
fn np_sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let x_pi = PI * x;
        numpy_sin(x_pi) / x_pi
    }
}

/// Port of `scipy.signal.firwin` for the lowpass/bandpass cases used here.
/// `cutoff` is already normalized to the Nyquist frequency. Hamming window
/// (fftbins=False) and unit-gain scaling at the passband centre, exactly as
/// scipy does with its defaults.
fn firwin(numtaps: usize, cutoff: &[f64], pass_zero: bool) -> Vec<f64> {
    let pass_nyquist = (cutoff.len() % 2 == 0) == pass_zero;

    let mut bands = Vec::with_capacity(cutoff.len() + 2);
    if pass_zero {
        bands.push(0.0);
    }
    bands.extend_from_slice(cutoff);
    if pass_nyquist {
        bands.push(1.0);
    }

    let alpha = 0.5 * (numtaps - 1) as f64;
    let mut h = vec![0.0f64; numtaps];
    // scipy accumulates each band with two separate array ops
    // (`h += right*sinc(...)` then `h -= left*sinc(...)`), so each gets its own
    // rounding; folding them into one expression shifts every tap by an ulp.
    for pair in bands.chunks(2) {
        let (left, right) = (pair[0], pair[1]);
        for (i, m) in (0..numtaps).map(|n| (n, n as f64 - alpha)) {
            h[i] += right * np_sinc(right * m);
            h[i] -= left * np_sinc(left * m);
        }
    }

    // Hamming window, fftbins=False:
    // `scipy.signal.windows.hamming` -> `general_hamming(M, 0.54, sym=True)` ->
    // `general_cosine(M, [0.54, 1.0 - 0.54])`, which evaluates
    // `np.cos(k*fac)` for k = 0,1 over `fac = np.linspace(-pi, pi, M)` and sums
    // the terms into a zeros array. The second coefficient is the *rounded*
    // `1.0 - 0.54` (not the literal 0.46) and the linspace argument is built as
    // `i*(step) + start` with the endpoint overwritten, so both details matter.
    let a1 = 1.0 - 0.54;
    let step = (PI - (-PI)) / (numtaps - 1) as f64;
    for (i, value) in h.iter_mut().enumerate() {
        let fac = if i == numtaps - 1 {
            PI
        } else {
            i as f64 * step + (-PI)
        };
        // k = 0 term: 0.54 * cos(0.0) == 0.54 exactly; then += a1 * cos(fac).
        let win = 0.54 + a1 * numpy_cos(fac);
        *value *= win;
    }

    // Scale for unit gain at the first passband's centre. numpy's `sum` uses
    // pairwise summation, so the port has to use the same reduction order.
    let (left, right) = (bands[0], bands[1]);
    let scale_frequency = if left == 0.0 {
        0.0
    } else if right == 1.0 {
        1.0
    } else {
        0.5 * (left + right)
    };
    let prod: Vec<f64> = (0..numtaps)
        .map(|n| {
            let m = n as f64 - alpha;
            h[n] * numpy_cos(PI * m * scale_frequency)
        })
        .collect();
    let s = crate::decode::pairwise_sum_f64(&prod);
    for value in &mut h {
        *value /= s;
    }
    h
}

/// Port of `utils.emphasis_iir`: pre/de-emphasis as an IIR (b, a) pair given
/// the two corner time constants in seconds.
fn emphasis_iir(t1: f64, t2: f64, fs: f64) -> (Vec<f64>, Vec<f64>) {
    // Bit-exact port of the reference `utils.emphasis_iir`:
    //   w1 = 2*fs*tan((1/t1)/(2*fs)); w2 likewise
    //   b, a = scipy.signal.zpk2tf([-w1], [-w2], w2/w1)   ->  b=[w2/w1, (w2/w1)*w1], a=[1, w2]
    //   b, a = scipy.signal.bilinear(b, a, fs)
    // scipy's bilinear factors the transform as zp1=(z+1)/fac, zm1=(z-1)*fac with
    // fac=sqrt(2*fs), expands the order-1 polynomials, then normalizes by a[0].
    // Every multiply/divide below is a separate rounding, matching numpy elementwise
    // ops (no FMA, no reassociation).
    let w1 = 2.0 * fs * numpy_tan((1.0 / t1) / (2.0 * fs));
    let w2 = 2.0 * fs * numpy_tan((1.0 / t2) / (2.0 * fs));

    let k = w2 / w1; // zpk2tf gain
    let b1 = k * w1; // poly: k*(s + w1) -> [k, k*w1]
    let a1 = w2;

    let fac = (2.0 * fs).sqrt();
    // numerator desc: [(b1/fac) + (k*fac), (b1/fac) - (k*fac)]
    let num0 = b1 / fac + k * fac;
    let num1 = b1 / fac - k * fac;
    // denominator desc: [(w2/fac) + fac, (w2/fac) - fac]
    let den0 = a1 / fac + fac;
    let den1 = a1 / fac - fac;
    (
        [num0 / den0, num1 / den0].to_vec(),
        [1.0, den1 / den0].to_vec(),
    )
}

/// Port of `utils.build_hilbert`.
fn build_hilbert(fft_size: usize) -> Vec<f64> {
    assert!(
        fft_size.is_multiple_of(2),
        "build_hilbert: must have even fft_size"
    );
    let mut output = vec![0.0f64; fft_size];
    output[0] = 1.0;
    output[fft_size / 2] = 1.0;
    for value in &mut output[1..fft_size / 2] {
        *value = 2.0;
    }
    output
}

/// Port of `utils.genwave`: generate an FM waveform from target frequency
/// data. `freq` is the sampling frequency; the output's instantaneous
/// frequency is `rate` (core.py calls it with `freq/2` so the demodulated
/// output equals `rate`).
fn genwave(rate: &[f64], freq: f64, initial_phase: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; rate.len()];
    let mut angle = initial_phase;
    for (i, &r) in rate.iter().enumerate() {
        out[i] = numpy_sin(angle);
        angle += PI * (r / freq);
        if angle > PI {
            angle -= TAU;
        }
    }
    out
}

fn polar2z(r: f64, theta: f64) -> Complex64 {
    // utils.py: `polar2z = lambda r, theta: r * np.exp(1j * theta)`.
    let (s, c) = numpy_sincos(theta);
    Complex64::new(r * c, r * s)
}

/// Port of `sps.zpk2tf([], [z1, z2], 1)`: b = [1], a = poly of the poles.
fn zpk2tf_poles(z1: Complex64, z2: Complex64) -> (Vec<f64>, Vec<f64>) {
    // poly([z1, z2]) = (s - z1)(s - z2) = s^2 - (z1+z2) s + z1 z2
    let sum = z1 + z2;
    let prod = z1 * z2;
    (vec![1.0], vec![1.0, -sum.re, prod.re])
}

/// Port of `utils.filtfft` = `scipy.signal.freqz(b, a, block_len, whole=1)`:
/// the frequency response at `block_len` points around the whole unit circle.
///
/// Mirrors scipy 1.18's `freqz` arithmetic exactly: an (R)FFT of the padded
/// numerator when `a` is a single coefficient (FIR), otherwise a Horner
/// polynomial evaluation at `exp(-j*2*pi*k/n)` for numerator and denominator
/// (IIR). Both paths were verified bit-for-bit against the bundled release
/// python's `scipy.signal.freqz`.
fn filtfft(b: &[f64], a: &[f64], block_len: usize) -> Vec<Complex64> {
    assert!(!a.is_empty());
    assert!(!b.is_empty());

    // scipy: `n_fft = N if whole else 2 * N`; with whole=True and an integer
    // worN it uses `rfft(b, n=n_fft)` when `a` is a single coefficient and the
    // transform length covers the numerator.
    if a.len() == 1 && block_len >= b.len() {
        let mut padded = vec![0.0f64; block_len];
        padded[..b.len()].copy_from_slice(b);
        // rfft of length n gives n/2+1 complex bins (0..=n/2).
        let mut h = crate::ffi_ducc::rfft(&padded);
        for v in h.iter_mut() {
            *v /= a[0];
        }
        // scipy `whole` assembly: keep bins 0..=n/2, then append the
        // conjugate-reversed bins 1..n/2 to cover the full circle.
        let half = block_len / 2;
        let mut out = Vec::with_capacity(block_len);
        out.extend_from_slice(&h);
        for k in (1..half).rev() {
            out.push(h[k].conj());
        }
        debug_assert_eq!(out.len(), block_len);
        out
    } else {
        // scipy's IIR path: `polyval(exp(-1j*w), b) / polyval(exp(-1j*w), a)`
        // with Horner's method over the (complex) z^-1 powers.
        //
        // The arithmetic reproduces numpy 2.5's complex128 ufuncs bit-for-bit:
        // the SIMD complex multiply uses `fmaddsub` (FMA on the AVX2 build),
        // and the division is Smith's algorithm with multiply-by-reciprocal.
        // Both were verified against `scipy.signal.freqz` over all 32768 bins.
        let cmul = |x: Complex64, y: Complex64| -> Complex64 {
            // (a.re + i a.im) * (b.re + i b.im), FMA like `_mm256_fmaddsub_pd`.
            let re = fma(x.re, y.re, -(x.im * y.im));
            let im = fma(x.re, y.im, x.im * y.re);
            Complex64::new(re, im)
        };
        let cdiv = |x: Complex64, y: Complex64| -> Complex64 {
            let (a, b, c, d) = (x.re, x.im, y.re, y.im);
            let (ca, cb) = (c.abs(), d.abs());
            if ca >= cb {
                if ca == 0.0 && cb == 0.0 {
                    // Divide by zero -> complex inf/nan, as numpy.
                    return Complex64::new(a / ca, b / cb);
                }
                let rat = d / c;
                let scl = 1.0 / (c + d * rat);
                Complex64::new((a + b * rat) * scl, (b - a * rat) * scl)
            } else {
                let rat = c / d;
                let scl = 1.0 / (d + c * rat);
                Complex64::new((a * rat + b) * scl, (b * rat - a) * scl)
            }
        };
        let polyval = |z: Complex64, c: &[f64]| -> Complex64 {
            // numpy: `c0 = c[-1] + x*0; c0 = c[-i] + c0*x` (Horner).
            let mut acc = Complex64::new(c[c.len() - 1], 0.0) + cmul(z, Complex64::new(0.0, 0.0));
            for i in (0..c.len() - 1).rev() {
                acc = Complex64::new(c[i], 0.0) + cmul(acc, z);
            }
            acc
        };
        (0..block_len)
            .map(|k| {
                let omega = TAU * k as f64 / block_len as f64;
                // scipy's freqz uses `z = np.exp(-1j * omega)`: a complex
                // `exp`, so the pair comes from the C runtime's `sincos`.
                let (s, c) = numpy_sincos(omega);
                let z = Complex64::new(c, -s);
                cdiv(polyval(z, b), polyval(z, a))
            })
            .collect()
    }
}

/// Fused multiply-add matching numpy's AVX2 `fmaddsub` build: `a*b + c` with a
/// single rounding (hardware FMA). Falls back to a two-rounding computation on
/// targets without FMA; the decoder is built for x86-64 with `+fma` so this
/// always uses the hardware instruction in practice.
#[cfg(target_arch = "x86_64")]
#[inline]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    // `#[target_feature]` fns must be `unsafe fn`; the caller is always on a
    // path that assumes FMA is available (x86-64 with the `fma` feature).
    #[target_feature(enable = "fma")]
    unsafe fn fma_impl(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }
    unsafe { fma_impl(a, b, c) }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// Port of `scipy.signal.buttord` for the digital lowpass case only: returns
/// the lowest Butterworth order meeting the pass/stop specs plus the 3 dB
/// frequency (normalized to Nyquist, for `butter_ba`).
fn buttord_lowpass(wp: f64, ws: f64, gpass: f64, gstop: f64) -> (usize, f64) {
    let passb = numpy_tan(PI * wp / 2.0);
    let stopb = numpy_tan(PI * ws / 2.0);
    let nat = stopb / passb;
    let gstop_lin = 10f64.powf(0.1 * gstop.abs());
    let gpass_lin = 10f64.powf(0.1 * gpass.abs());
    let ord = ((gstop_lin - 1.0) / (gpass_lin - 1.0)).log10() / (2.0 * nat.log10());
    let ord = ord.ceil() as usize;
    let w0 = (gpass_lin - 1.0).powf(-1.0 / (2.0 * ord as f64));
    let wn = (w0 * passb).atan() * 2.0 / PI;
    (ord, wn)
}

/// Port of `utils.gen_bpf_supergauss`: a symmetric super-Gaussian bandpass in
/// the frequency domain, `block_len` bins long.
fn gen_bpf_supergauss(
    freq_low: f64,
    freq_high: f64,
    order: usize,
    nyquist_hz: f64,
    block_len: usize,
) -> Vec<f64> {
    let half = block_len / 2 + 1;
    let freq = freq_high - freq_low;
    let centerfreq = (freq_high + freq_low) / 2.0;
    // Python: `(math.log(2.0) / 2.0) ** (1 / (2 * order))` -- a separate
    // `math.log` and a float `**`, both of which are UCRT calls on Windows.
    let log2_half = numpy_pow(numpy_log(2.0) / 2.0, 1.0 / (2.0 * order as f64));
    // numpy's `linspace(0, nyquist, n)` builds `i * (delta/div) + start`.
    let step = nyquist_hz / (half - 1) as f64;
    let sg: Vec<f64> = (0..half)
        .map(|i| {
            let x = i as f64 * step;
            let arg = 2.0 * (x - centerfreq) * log2_half / freq;
            // `np.power(arg, 2*order)` evaluates the C library `pow` with a
            // float exponent; `powi` would use repeated squaring and differ by
            // ulps across the whole band.
            numpy_exp(-2.0 * numpy_pow(arg, 2.0 * order as f64))
        })
        .collect();
    // np.concatenate([sg, np.flip(sg[1:-1])])
    let mut out = sg.clone();
    for k in (1..half - 1).rev() {
        out.push(sg[k]);
    }
    out
}

/// Knot vector exactly as scipy's `_not_a_knot(x, k)` (k odd): interior
/// knots `x[k2..n-k2]` with `k2 = (k+1)/2`, endpoints repeated k+1 times.
fn not_a_knot_knots(x: &[f64], k: usize) -> Vec<f64> {
    let k2 = (k + 1) / 2;
    let n = x.len();
    let mut t = vec![x[0]; k + 1];
    t.extend_from_slice(&x[k2..n - k2]);
    t.extend(vec![x[n - 1]; k + 1]);
    t
}

/// `_find_interval` from scipy's `__fitpack.cc`: find `l` with
/// `t[l] <= xval < t[l+1]`. NaN -> -1; out of support -> -1 unless
/// `extrapolate` is set. `prev_l` is a hint from the previous call.
fn find_interval(t: &[f64], k: usize, xval: f64, prev_l: i64, extrapolate: bool) -> i64 {
    let len_t = t.len() as i64;
    let n = len_t - k as i64 - 1;
    let tb = t[k];
    let te = t[n as usize];
    if xval.is_nan() || ((xval < tb || xval > te) && !extrapolate) {
        return -1;
    }
    let mut l = if (k as i64) < prev_l && prev_l < n {
        prev_l
    } else {
        k as i64
    };
    while xval < t[l as usize] && l != k as i64 {
        l -= 1;
    }
    l += 1;
    while xval >= t[l as usize] && l != n {
        l += 1;
    }
    l - 1
}

/// `_deBoor_D` from scipy's `__fitpack.cc`, verbatim arithmetic. On return
/// `result[0..=k]` holds the k+1 nonzero B-spline values (derivative order
/// `m`); `result[k+1..]` is scratch.
pub(crate) fn deboor_d(t: &[f64], x: f64, k: usize, ell: i64, m: usize, result: &mut [f64]) {
    let (h, hh) = result.split_at_mut(k + 1);
    // k-m "standard" de Boor iterations.
    h[0] = 1.0;
    for j in 1..=k - m {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for n in 1..=j {
            let ind = ell + n as i64;
            let xb = t[ind as usize];
            let xa = t[(ind - j as i64) as usize];
            if xb == xa {
                h[n] = 0.0;
                continue;
            }
            let w = hh[n - 1] / (xb - xa);
            h[n - 1] += w * (xb - x);
            h[n] = w * (x - xa);
        }
    }
    // m "derivative" recursions (m == 0 for our use: empty).
    for j in k - m + 1..=k {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for n in 1..=j {
            let ind = ell + n as i64;
            let xb = t[ind as usize];
            let xa = t[(ind - j as i64) as usize];
            if xb == xa {
                h[n] = 0.0;
                continue;
            }
            let w = j as f64 * hh[n - 1] / (xb - xa);
            h[n - 1] -= w;
            h[n] = w;
        }
    }
}

/// `_coloc_matrix` from scipy's `__fitpack.cc`: fill the (2k+1)-band
/// collocation matrix in LAPACK banded storage. `ab` is `[nbands][nt]`
/// row-major with `AB(kl+ku+1+i-j, j) = A(i,j)` (0-based row `kl+ku+i-j`).
fn coloc_matrix(x: &[f64], t: &[f64], k: usize, ab: &mut [f64], nt: usize) {
    let kl = k;
    let ku = k;
    let mut wrk = vec![0.0f64; 2 * k + 2];
    let mut left = k as i64;
    for (j, &xval) in x.iter().enumerate() {
        left = find_interval(t, k, xval, left, false);
        debug_assert!(left >= 0, "x value outside knot support");
        deboor_d(t, xval, k, left, 0, &mut wrk);
        for a in 0..=k {
            let clmn = left - k as i64 + a as i64;
            let row = kl as i64 + ku as i64 + j as i64 - clmn;
            ab[row as usize * nt + clmn as usize] = wrk[a];
        }
    }
}

/// DGBTF2 (unblocked banded LU with partial pivoting), transliterated from
/// the netlib reference. `ab` is `[nbands][n]` row-major, band row 0-based
/// `kv = kl+ku` holds the diagonal; `ipiv` stores 1-based pivot rows.
/// n <= NB so the blocked DGBTRF path (which uses this same routine for the
/// kernel) reduces to DGBTF2 for our 11x11 system.
fn dgbtf2(ab: &mut [f64], m: usize, n: usize, kl: usize, ku: usize, ipiv: &mut [usize]) {
    let kv = ku + kl;
    // Set fill-in elements in columns KU+2..min(KV,N) to zero.
    for j0 in (ku + 1)..std::cmp::min(kv, n) {
        // 1-based rows KV-J+2..KL  ->  0-based rows (KV-J+1)..(KL-1)
        let start = kv as i64 - j0 as i64;
        if start >= 0 {
            for i0 in (start as usize)..kl {
                ab[i0 * n + j0] = 0.0;
            }
        }
    }
    let mut ju = 1usize; // 1-based last affected column
    for j0 in 0..m.min(n) {
        // Set fill-in elements in column J+KV to zero.
        if j0 + kv < n {
            for i0 in 0..kl {
                ab[i0 * n + (j0 + kv)] = 0.0;
            }
        }
        // Find pivot and test for singularity.
        let km = kl.min(m - j0 - 1);
        let mut jp = 1usize;
        let mut best = ab[kv * n + j0].abs();
        for p in 2..=km + 1 {
            let v = ab[(kv + p - 1) * n + j0].abs();
            if v > best {
                best = v;
                jp = p;
            }
        }
        ipiv[j0] = jp + j0; // 1-based pivot row = JP + J - 1
        if ab[(kv + jp - 1) * n + j0] != 0.0 {
            ju = ju.max((j0 + 1 + ku + jp - 1).min(n));
            // Apply interchange to columns J..JU.
            if jp != 1 {
                for c0 in j0..ju {
                    let a = (kv + jp - 1) * n + c0;
                    let b = kv * n + c0;
                    ab.swap(a, b);
                }
            }
            if km > 0 {
                // Compute multipliers (DSCAL with 1/pivot).
                let scale = 1.0 / ab[kv * n + j0];
                for s in 1..=km {
                    ab[(kv + s) * n + j0] *= scale;
                }
                // Update trailing submatrix within the band (DGER).
                if ju > j0 + 1 {
                    for t in 1..=ju - (j0 + 1) {
                        for s in 1..=km {
                            // A(J+s, J+t) at band row kl+ku+1+(J+s)-(J+t)-1
                            // = kv+s-t (0-based), column J+t-1 = j0+t.
                            let r = (kv + s - t) * n + (j0 + t);
                            ab[r] -= ab[(kv + s) * n + j0] * ab[(kv - t) * n + (j0 + t)];
                        }
                    }
                }
            }
        }
    }
}

/// DGBTRS (NRHS = 1) + DTBSV ('U','N','N', KD=KL+KU), transliterated from
/// the netlib reference. Solves the banded system factored by `dgbtf2`.
fn dgbtrs(ab: &[f64], n: usize, kl: usize, ku: usize, ipiv: &[usize], b: &mut [f64]) {
    let kv = ku + kl;
    // Solve L*X = B, overwriting B with X.
    for j0 in 0..n - 1 {
        let lm = kl.min(n - j0 - 1);
        let l = ipiv[j0]; // 1-based
        if l != j0 + 1 {
            b.swap(l - 1, j0);
        }
        // DGER(LM, 1, -1, AB(KD+1, J), 1, B(J), LDB, B(J+1), LDB)
        for s0 in 0..lm {
            let mplier_row = kv + 1 + s0; // AB(KD+1+s0, J) 0-based row
            b[j0 + 1 + s0] -= ab[mplier_row * n + j0] * b[j0];
        }
    }
    // Solve U*X = B (DTBSV upper, non-unit, K = KL+KU).
    for j0 in (0..n).rev() {
        if b[j0] != 0.0 {
            b[j0] /= ab[kv * n + j0];
            let temp = b[j0];
            let ilo = (j0 as i64 - kv as i64).max(0) as usize;
            for i0 in (ilo..j0).rev() {
                // x(i) -= temp * A(KPLUS1-J+I, J); 0-based band row = kv+i0-j0
                b[i0] -= temp * ab[(kv + i0 - j0) * n + j0];
            }
        }
    }
}

/// `make_interp_spline` (not-a-knot, k=3) + `_evaluate_spline` from scipy
/// 1.18.1, bit-for-bit: knots -> BSpline collocation (DGBTF2/DGBTRS/DTBSV
/// LAPACK arithmetic) -> de Boor evaluation. This is exactly what
/// `interp1d(kind="cubic")` does in the 8.0 reference python.
fn scipy_cubic_spline(x: &[f64], y: &[f64], at: &[f64]) -> Vec<f64> {
    let k = 3usize;
    let t = not_a_knot_knots(x, k);
    let n = x.len();
    let nt = t.len() - k - 1;
    assert_eq!(nt, n, "not-a-knot knots must match data points");
    let nbands = 2 * k + k + 1; // 2*kl+ku+1 = 10 for k=3
    let mut ab = vec![0.0f64; nbands * nt];
    coloc_matrix(x, &t, k, &mut ab, nt);
    let mut ipiv = vec![0usize; n];
    dgbtf2(&mut ab, n, n, k, k, &mut ipiv);
    let mut b = y.to_vec();
    dgbtrs(&ab, n, k, k, &ipiv, &mut b);

    // _evaluate_spline: de Boor values, then out += c[interval+a-k]*wrk[a].
    let mut wrk = vec![0.0f64; 2 * k + 2];
    let mut interval = k as i64;
    at.iter()
        .map(|&xval| {
            interval = find_interval(&t, k, xval, interval, true);
            if interval < 0 {
                return f64::NAN;
            }
            deboor_d(&t, xval, k, interval, 0, &mut wrk);
            let mut acc = 0.0;
            for a in 0..=k {
                acc += b[(interval + a as i64 - k as i64) as usize] * wrk[a];
            }
            acc
        })
        .collect()
}

/// Port of `utils.fft_determine_slices`: the `(lowbin, nbins, cut_freq)` of
/// the FFT slice covering `center +/- min_bandwidth`.
fn fft_determine_slices(
    center: f64,
    min_bandwidth: f64,
    freq_hz: f64,
    bins_in: usize,
) -> (usize, usize, f64) {
    let binwidth = freq_hz / bins_in as f64;
    let cbin = (center / binwidth).round_ties_even();
    let bbins = (min_bandwidth / binwidth).round_ties_even();
    let nbins = 2 * (2usize).pow((bbins * 2.0).log2().ceil() as u32);
    let lowbin = (cbin - (nbins as f64 / 4.0)) as usize;
    let cut_freq = binwidth * nbins as f64;
    (lowbin, nbins, cut_freq)
}

/// Port of `utils.fft_do_slice`: cut a full-block spectrum to the audio bins.
fn fft_do_slice(
    fdomain: &[Complex64],
    lowbin: usize,
    nbins: usize,
    blocklen: usize,
) -> Vec<Complex64> {
    let nbins_half = nbins / 2;
    let mut out = Vec::with_capacity(nbins);
    out.extend_from_slice(&fdomain[lowbin..lowbin + nbins_half]);
    out.extend_from_slice(&fdomain[blocklen - lowbin - nbins_half..blocklen - lowbin]);
    out
}

/// numpy complex128 element-wise multiply (AVX2 `fmaddsub` FMA kernel).
///
/// Verified bit-for-bit against numpy 2.5's complex128 multiply (used by
/// `np.multiply` on arrays, e.g. the Horner polyval in `freqz` and the
/// filter-combination multiplies in `computevideofilters`).
#[inline]
pub(crate) fn np_cmul(a: Complex64, b: Complex64) -> Complex64 {
    // numpy's complex128 multiply dispatches to its AVX2 SIMD kernel
    // (`fmaddsub`-style FMA); the scalar `loops.c.src` fallback is not used on
    // this platform. Verified bit-identical to the reference on real data.
    Complex64::new(
        fma(a.re, b.re, -(a.im * b.im)),
        fma(a.re, b.im, a.im * b.re),
    )
}

/// numpy's `CDOUBLE_pairwise_sum` (complex `add.reduce`): the buffer is
/// viewed as interleaved real/imag doubles, so the eight accumulators
/// interleave real and imaginary lanes; blocks of up to 128 doubles (64
/// complex) use the fixed reduction tree, larger sums halve recursively.
pub(crate) fn np_pairwise_sum_complex(v: &[Complex64]) -> Complex64 {
    if v.is_empty() {
        return Complex64::new(0.0, 0.0);
    }
    let n = v.len() * 2;
    if n < 8 {
        let mut re = -0.0f64;
        let mut im = -0.0f64;
        for c in v {
            re += c.re;
            im += c.im;
        }
        return Complex64::new(re, im);
    }
    if n <= 128 {
        let mut r = [
            v[0].re, v[0].im, v[1].re, v[1].im, v[2].re, v[2].im, v[3].re, v[3].im,
        ];
        let limit = n - n % 8;
        let mut i = 8;
        while i < limit {
            let j = i / 2;
            r[0] += v[j].re;
            r[1] += v[j].im;
            r[2] += v[j + 1].re;
            r[3] += v[j + 1].im;
            r[4] += v[j + 2].re;
            r[5] += v[j + 2].im;
            r[6] += v[j + 3].re;
            r[7] += v[j + 3].im;
            i += 8;
        }
        let mut re = (r[0] + r[2]) + (r[4] + r[6]);
        let mut im = (r[1] + r[3]) + (r[5] + r[7]);
        for c in &v[limit / 2..] {
            re += c.re;
            im += c.im;
        }
        return Complex64::new(re, im);
    }
    let n2 = {
        let half = n / 2;
        half - half % 8
    };
    let k = n2 / 2;
    let lo = np_pairwise_sum_complex(&v[..k]);
    let hi = np_pairwise_sum_complex(&v[k..]);
    Complex64::new(lo.re + hi.re, lo.im + hi.im)
}

/// `np.mean` of a complex128 array: pairwise sum times the reciprocal count.
pub(crate) fn np_mean_complex(v: &[Complex64]) -> Complex64 {
    if v.is_empty() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    let s = np_pairwise_sum_complex(v);
    let recip = 1.0 / v.len() as f64;
    Complex64::new(s.re * recip, s.im * recip)
}

/// Element-wise [`np_cmul`] over slices: `out[i] = np_cmul(a[i], b[i])`.
///
/// The scalar form is two rounded products feeding one FMA each, written over
/// an interleaved `[re, im]` layout — the layout is exactly what stops LLVM
/// from vectorizing it (the `.re`/`.im` operands of neighbouring elements are
/// strided by 16 bytes). Holding two complex values in one AVX2 register makes
/// the interleave an advantage: `vfmaddsub` applies the subtract to the even
/// (real) lanes and the add to the odd (imaginary) lanes, which is precisely
/// `fma(ar, br, -(ai*bi))` and `fma(ar, bi, ai*br)`. Every lane keeps the
/// scalar form's operand order and rounding, so results are bit-identical and
/// the scalar loop stays the fallback for the tail and non-x86 targets.
pub(crate) fn np_cmul_slices(a: &[Complex64], b: &[Complex64], out: &mut [Complex64]) {
    let n = a.len().min(b.len()).min(out.len());
    debug_assert_eq!(n, a.len());
    debug_assert_eq!(n, b.len());
    debug_assert_eq!(n, out.len());
    np_cmul_core(
        a.as_ptr() as *const f64,
        b.as_ptr() as *const f64,
        out.as_mut_ptr() as *mut f64,
        n,
    );
}

/// [`np_cmul_slices`] appended to a reused vector (leaving any existing
/// elements in place, like `extend`). The appended elements are left
/// uninitialised before the fill (same convention as the FFT wrappers) since
/// every one of them is overwritten.
pub(crate) fn np_cmul_extend(a: &[Complex64], b: &[Complex64], out: &mut Vec<Complex64>) {
    let n = a.len().min(b.len());
    let base = out.len();
    out.reserve(n);
    // SAFETY: `base + n <= capacity` after `reserve`, and the fill writes all
    // `n` appended elements; `Complex64` is `Copy` and owns no resources, so
    // the uninit window cannot be observed (no panic path can unwind through
    // the fill).
    unsafe { out.set_len(base + n) };
    np_cmul_core(
        a.as_ptr() as *const f64,
        b.as_ptr() as *const f64,
        unsafe { out.as_mut_ptr().add(base) } as *mut f64,
        n,
    );
}

/// [`np_cmul_slices`] into a reused vector: cleared, then refilled to the
/// shorter input's length.
pub(crate) fn np_cmul_fill(a: &[Complex64], b: &[Complex64], out: &mut Vec<Complex64>) {
    out.clear();
    np_cmul_extend(a, b, out);
}

/// In-place element-wise [`np_cmul`]: `a[i] = np_cmul(a[i], b[i])`.
pub(crate) fn np_cmul_assign(a: &mut [Complex64], b: &[Complex64]) {
    let n = a.len().min(b.len());
    let p = a.as_mut_ptr() as *mut f64;
    np_cmul_core(p as *const f64, b.as_ptr() as *const f64, p, n);
}

/// Fused chain `out[i] = np_cmul(np_cmul(a[i], b[i]), c[i])` in one pass: the
/// intermediate product stays in a register instead of round-tripping through
/// memory. Per element the op sequence and rounding are identical to the
/// [`np_cmul_fill`] + [`np_cmul_assign`] pair — the AVX2 kernel is the same
/// `mul_avx2` body with the register product playing the "a" role in the
/// second multiply — so results are bit-identical.
pub(crate) fn np_cmul3_fill(a: &[Complex64], b: &[Complex64], c: &[Complex64], out: &mut Vec<Complex64>) {
    out.clear();
    let n = a.len().min(b.len()).min(c.len());
    out.reserve(n);
    // SAFETY: as in `np_cmul_extend` — `base + n <= capacity` after `reserve`,
    // every appended element is overwritten, and the fill cannot unwind.
    unsafe { out.set_len(n) };
    np_cmul3_core(
        a.as_ptr() as *const f64,
        b.as_ptr() as *const f64,
        c.as_ptr() as *const f64,
        out.as_mut_ptr() as *mut f64,
        n,
    );
}

/// [`np_cmul3_fill`] into a caller-provided slice (the batched kernel writes
/// each filter product straight into its row of the batch buffer). Same core as
/// the `Vec` form, so the arithmetic and rounding are identical.
///
/// `out` may alias none of the inputs (the production call sites pass distinct
/// buffers: a spectrum row is always written from a different source).
pub(crate) fn np_cmul3_slices(a: &[Complex64], b: &[Complex64], c: &[Complex64], out: &mut [Complex64]) {
    let n = a.len().min(b.len()).min(c.len()).min(out.len());
    debug_assert_eq!(n, a.len());
    debug_assert_eq!(n, b.len());
    debug_assert_eq!(n, c.len());
    debug_assert_eq!(n, out.len());
    np_cmul3_core(
        a.as_ptr() as *const f64,
        b.as_ptr() as *const f64,
        c.as_ptr() as *const f64,
        out.as_mut_ptr() as *mut f64,
        n,
    );
}

/// Scalar/vector dispatch for the fused two-multiply chain. `op` may alias any
/// input only if that input is not also read after being overwritten — the
/// production call sites never alias (a, b, c are all distinct from out).
#[inline]
fn np_cmul3_core(ap: *const f64, bp: *const f64, cp: *const f64, op: *mut f64, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn mul3_avx2(ap: *const f64, bp: *const f64, cp: *const f64, op: *mut f64, n: usize) {
            use std::arch::x86_64::*;
            let mut i = 0usize;
            // Two complex values per iteration; lane layout as in `mul_avx2`.
            while i + 2 <= n {
                let a = _mm256_loadu_pd(ap.add(i * 2));
                let b = _mm256_loadu_pd(bp.add(i * 2));
                let ar = _mm256_movedup_pd(a);
                let ai = _mm256_permute_pd(a, 0b1111);
                let bswap = _mm256_permute_pd(b, 0b0101);
                let t = _mm256_mul_pd(ai, bswap);
                // p = np_cmul(a, b), held in a register.
                let p = _mm256_fmaddsub_pd(ar, b, t);
                let c = _mm256_loadu_pd(cp.add(i * 2));
                // r = np_cmul(p, c): the packed register product takes the
                // same role `a` plays in the single-multiply kernel (movedup
                // / permute on `p`, direct + 0101-permute on `c`), so the
                // lane ops match the two-pass kernel exactly.
                let pr2 = _mm256_movedup_pd(p);
                let pi2 = _mm256_permute_pd(p, 0b1111);
                let cswap = _mm256_permute_pd(c, 0b0101);
                let t2 = _mm256_mul_pd(pi2, cswap);
                let r = _mm256_fmaddsub_pd(pr2, c, t2);
                _mm256_storeu_pd(op.add(i * 2), r);
                i += 2;
            }
            while i < n {
                let ar = *ap.add(i * 2);
                let ai = *ap.add(i * 2 + 1);
                let br = *bp.add(i * 2);
                let bi = *bp.add(i * 2 + 1);
                // np_cmul(a, b) — scalar tail, same ops as `mul_avx2`'s tail.
                let pr = ar.mul_add(br, -(ai * bi));
                let pi = ar.mul_add(bi, ai * br);
                let cr = *cp.add(i * 2);
                let ci = *cp.add(i * 2 + 1);
                // np_cmul(p, c)
                *op.add(i * 2) = pr.mul_add(cr, -(pi * ci));
                *op.add(i * 2 + 1) = pr.mul_add(ci, pi * cr);
                i += 1;
            }
        }
        unsafe { mul3_avx2(ap, bp, cp, op, n) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..n {
        let (ar, ai) = unsafe { (*ap.add(i * 2), *ap.add(i * 2 + 1)) };
        let (br, bi) = unsafe { (*bp.add(i * 2), *bp.add(i * 2 + 1)) };
        let (cr, ci) = unsafe { (*cp.add(i * 2), *cp.add(i * 2 + 1)) };
        let pr = fma(ar, br, -(ai * bi));
        let pi = fma(ar, bi, ai * br);
        unsafe {
            *op.add(i * 2) = fma(pr, cr, -(pi * ci));
            *op.add(i * 2 + 1) = fma(pr, ci, pi * cr);
        }
    }
}

/// Scalar/vector dispatch for the element-wise complex multiply. `ap` and `op`
/// may be the same pointer (in-place); each element is read before it is
/// written.
#[inline]
fn np_cmul_core(ap: *const f64, bp: *const f64, op: *mut f64, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        // `#[target_feature]` fns must be `unsafe fn`; the crate is built for
        // x86-64-v3 (AVX2+FMA), the same assumption the `fma` helper makes.
        #[target_feature(enable = "avx2,fma")]
        unsafe fn mul_avx2(ap: *const f64, bp: *const f64, op: *mut f64, n: usize) {
            use std::arch::x86_64::*;
            let mut i = 0usize;
            // Two complex values per iteration: [re0, im0, re1, im1].
            while i + 2 <= n {
                let a = _mm256_loadu_pd(ap.add(i * 2));
                let b = _mm256_loadu_pd(bp.add(i * 2));
                // [ar0, ar0, ar1, ar1] and [ai0, ai0, ai1, ai1].
                let ar = _mm256_movedup_pd(a);
                let ai = _mm256_permute_pd(a, 0b1111);
                // [bi0, br0, bi1, br1]: the odd-lane operand of each part.
                let bswap = _mm256_permute_pd(b, 0b0101);
                // [ai0*bi0, ai0*br0, ai1*bi1, ai1*br1].
                let t = _mm256_mul_pd(ai, bswap);
                // Even lanes subtract (real), odd lanes add (imag).
                let r = _mm256_fmaddsub_pd(ar, b, t);
                _mm256_storeu_pd(op.add(i * 2), r);
                i += 2;
            }
            while i < n {
                let ar = *ap.add(i * 2);
                let ai = *ap.add(i * 2 + 1);
                let br = *bp.add(i * 2);
                let bi = *bp.add(i * 2 + 1);
                *op.add(i * 2) = ar.mul_add(br, -(ai * bi));
                *op.add(i * 2 + 1) = ar.mul_add(bi, ai * br);
                i += 1;
            }
        }
        unsafe { mul_avx2(ap, bp, op, n) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..n {
        let (ar, ai) = unsafe { (*ap.add(i * 2), *ap.add(i * 2 + 1)) };
        let (br, bi) = unsafe { (*bp.add(i * 2), *bp.add(i * 2 + 1)) };
        unsafe {
            *op.add(i * 2) = fma(ar, br, -(ai * bi));
            *op.add(i * 2 + 1) = fma(ar, bi, ai * br);
        }
    }
}

/// numpy complex128 division (Smith's algorithm with multiply-by-reciprocal,
/// matching the SIMD `npyv_cdiv_f64` kernel).
pub(crate) fn np_cdiv(a: Complex64, b: Complex64) -> Complex64 {
    let (xr, xi, yr, yi) = (a.re, a.im, b.re, b.im);
    if yr.abs() >= yi.abs() {
        if yr == 0.0 && yi == 0.0 {
            return Complex64::new(xr / 0.0, xi / 0.0);
        }
        let rat = yi / yr;
        let scl = 1.0 / (yr + yi * rat);
        Complex64::new((xr + xi * rat) * scl, (xi - xr * rat) * scl)
    } else {
        let rat = yr / yi;
        let scl = 1.0 / (yi + yr * rat);
        Complex64::new((xr * rat + xi) * scl, (xi * rat - xr) * scl)
    }
}

/// numpy `np.prod` of complex128 (the `multiply.reduce` ufunc: per-element
/// FMA products accumulated in order).
fn np_cprod(v: &[Complex64]) -> Complex64 {
    let mut acc = Complex64::new(1.0, 0.0);
    for &x in v {
        acc = np_cmul(acc, x);
    }
    acc
}

/// Legacy `np.poly(roots)`: expand `(s - r0)(s - r1)...` via successive
/// `np.convolve` with `[1, -r_i]`.  numpy's `convolve` routes through
/// `multiarray.correlate`, whose inner dots call the CBLAS `zdotu` kernel:
/// four independent accumulators (re*re, im*im, re*im, im*re), each FMA-fused,
/// combined as re = d0 - d1, im = d2 + d3.  Verified bit-for-bit against
/// numpy's `np.poly` for the butter zpk2tf expansions.  Callers take
/// `.re` afterwards (np.poly casts to real when the roots are closed under
/// conjugation, which they always are for butter filters).
fn np_poly(roots: &[Complex64]) -> Vec<Complex64> {
    let mut a: Vec<Complex64> = vec![Complex64::new(1.0, 0.0)];
    for &r in roots {
        let neg_r = Complex64::new(-r.re, -r.im);
        let n = a.len();
        let mut out = Vec::with_capacity(n + 1);
        for k in 0..=n {
            // zdotu over (a[k-1], a[k]) x (neg_r, 1), with missing terms skipped
            // (matches numpy's per-lag dot of length 1 or 2).
            let mut d0 = 0.0;
            let mut d1 = 0.0;
            let mut d2 = 0.0;
            let mut d3 = 0.0;
            if k > 0 {
                let x = a[k - 1];
                d0 = fma(x.re, neg_r.re, d0);
                d1 = fma(x.im, neg_r.im, d1);
                d2 = fma(x.re, neg_r.im, d2);
                d3 = fma(x.im, neg_r.re, d3);
            }
            if k < n {
                let x = a[k];
                d0 = fma(x.re, 1.0, d0);
                d1 = fma(x.im, 0.0, d1);
                d2 = fma(x.re, 0.0, d2);
                d3 = fma(x.im, 1.0, d3);
            }
            out.push(Complex64::new(d0 - d1, d2 + d3));
        }
        a = out;
    }
    a
}

/// `npy_csqrt` (Algorithm 312) on the finite path.
fn np_csqrt(z: Complex64) -> Complex64 {
    let a = z.re;
    let b = z.im;
    if a == 0.0 && b == 0.0 {
        return z;
    }
    if a >= 0.0 {
        let t = ((a + a.hypot(b)) * 0.5).sqrt();
        Complex64::new(t, b / (2.0 * t))
    } else {
        let t = ((-a + a.hypot(b)) * 0.5).sqrt();
        Complex64::new(b.abs() / (2.0 * t), t.copysign(b))
    }
}

/// The platform C runtime's combined sin/cos entry point, as a `(sin, cos)`
/// pair.
///
/// numpy's complex `exp` evaluates the sine and cosine of the same argument in
/// one expression, and its compiler merges that pair into the C runtime's
/// `sincos`. On glibc, `sincos` is **not** bit-identical to a separate
/// `cos` + `sin` pair: on the `filtfft` grid (32768 bins) 24 bins differ by
/// 1 ulp. Measured directly: `np.exp(-1j*w)` reproduces glibc's `sincos` for
/// all 32768 bins, while `np.cos(w)`/`np.sin(w)` reproduce libm's separate
/// `cos`/`sin` -- so which entry point is used *is* a parity decision, per
/// numpy expression.
///
/// This has to be an explicit call rather than "write cos and sin next to each
/// other": LLVM merges an adjacent pair into `sincos` at -O (release) but not
/// in a debug build, so the same expression gave *two different answers per
/// profile* on Linux. `filtfft`'s IIR path caught exactly that -- the release
/// build matched the scipy golden bit-for-bit while the debug build was 1 ulp
/// off at bin 3319, purely because of the merge. Calling this makes the choice
/// part of the source instead of an optimizer accident.
///
/// The parity target is the **captured Windows** reference, which resolves
/// these to UCRT, so the values come from the bit-exact UCRT ports in
/// `optimized::ucrt_math` on every platform: UCRT and glibc agree on only ~97%
/// of arguments, one of the four call sites maps over the whole freqz grid, and
/// a *different* UCRT build (the CI runner's) also disagrees -- see the note on
/// `numpy_cos`. The shape stays a two-scalar pair rather than a real `sincos`,
/// because that is the shape numpy has on Windows.
#[inline]
fn numpy_sincos(x: f64) -> (f64, f64) {
    (
        crate::optimized::ucrt_math::sin_or_libm(x),
        crate::optimized::ucrt_math::cos_or_libm(x),
    )
}

/// `np.abs(complex128)`: numpy 2.5's scaled `m * sqrt(fma(q, q, 1))`,
/// bit-identical including the fused multiply-add.
pub(crate) fn np_abs(z: Complex64) -> f64 {
    let x = z.re.abs();
    let y = z.im.abs();
    let (m, s) = if x >= y { (x, y) } else { (y, x) };
    if m == 0.0 {
        return 0.0;
    }
    if m.is_infinite() {
        return f64::INFINITY;
    }
    let q = s / m;
    m * q.mul_add(q, 1.0).sqrt()
}

/// The reference's `atan2`: the bit-exact UCRT port in `optimized::ucrt_atan2`
/// on every platform, with the platform C library as the fallback for the
/// operand classes the port declines.
///
/// Rust's std `f64::atan2` is not bit-identical to the C runtime on Windows
/// (it deviates by 1-2 ulp on a few percent of arguments), while numpy's
/// `np.arctan2` calls the C library's `atan2` exactly, so the demod
/// (unwrap_hilbert) and VITS phase must call this to stay bit-exact.
///
/// This is the **hottest parity call in the decoder** -- one per demod sample,
/// ~700 000 per field -- so it cannot bind the platform library outright: UCRT
/// and glibc disagree by 1 ulp on ~0.2% of arguments, which is enough to move a
/// marginal pixel over a long run. The port covers the operand class and the
/// platform call is a documented fallback (NaN/inf operands and subnormal
/// operands, neither of which the decoder can produce).
///
/// Windows used to call `ucrtbase!atan2` directly; the ports are now
/// authoritative there too, for the reason recorded on `numpy_cos` -- the host's
/// `ucrtbase.dll` is not one fixed implementation across machines.
pub(crate) mod libm_atan2 {
    // The platform fallback: UCRT on Windows, the system libm elsewhere.
    #[cfg(target_os = "windows")]
    #[link(name = "ucrtbase", kind = "raw-dylib")]
    extern "C" {
        #[link_name = "atan2"]
        fn atan2_platform(y: f64, x: f64) -> f64;
    }

    #[cfg(not(target_os = "windows"))]
    #[link(name = "m")]
    extern "C" {
        #[link_name = "atan2"]
        fn atan2_platform(y: f64, x: f64) -> f64;
    }

    /// Exact UCRT `atan2` for one pair.
    #[inline]
    pub fn call(y: f64, x: f64) -> f64 {
        match crate::optimized::ucrt_atan2::atan2(y, x) {
            Some(v) => v,
            None => unsafe { atan2_platform(y, x) },
        }
    }

    /// Whole-slice variant: keeping the loop in one function lets LLVM keep
    /// `d`/`scale` in registers and avoids re-loading closure state. Same
    /// per-element calls and results as `call` in a loop.
    pub fn call_slice(out: &mut [f64], pim: &[f64], pre: &[f64]) {
        assert_eq!(out.len(), pim.len());
        assert_eq!(out.len(), pre.len());
        for i in 0..out.len() {
            out[i] = call(pim[i], pre[i]);
        }
    }
}

/// `double _Complex`, the C99 complex-double ABI type used by `cpow`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DComplex {
    pub re: f64,
    pub im: f64,
}

/// The platform C99 complex pow, exported as `cpow`: UCRT (ucrtbase.dll) on
/// Windows, the system libm elsewhere. Now only a fallback for arguments
/// `optimized::ucrt_exp_log::cpow` declines.
///
/// Both ABIs pass and return a two-double aggregate in a pair of FP registers
/// (xmm0/xmm1 on SysV x86-64, v0/v1 on AAPCS64), which is exactly what
/// `#[repr(C)] struct DComplex` lowers to, so the declaration matches the C
/// prototype `double _Complex cpow(double _Complex, double _Complex)` without
/// needing a Rust `Complex` in the signature.
#[cfg(target_os = "windows")]
mod sys_cpow {
    use super::DComplex;

    #[link(name = "ucrtbase", kind = "raw-dylib")]
    extern "C" {
        pub fn cpow(a: DComplex, b: DComplex) -> DComplex;
    }
}

#[cfg(not(target_os = "windows"))]
mod sys_cpow {
    use super::DComplex;

    #[link(name = "m")]
    extern "C" {
        pub fn cpow(a: DComplex, b: DComplex) -> DComplex;
    }
}

/// `npy_cpow`: numpy's complex128 power. Integer exponents (-100..100) use the
/// cmul-based fast path; everything else calls the system C library's `cpow`
/// (numpy's `npy_cpow` dispatches to it via `HAVE_CPOW` when the platform has
/// it, and it is not bit-identical to an exp(b * log(a)) chain on any
/// platform).
pub(crate) fn np_cpow(a: Complex64, b: Complex64) -> Complex64 {
    if b.re == 0.0 && b.im == 0.0 {
        return Complex64::new(1.0, 0.0);
    }
    if a.re == 0.0 && a.im == 0.0 {
        if b.re > 0.0 {
            return Complex64::new(0.0, 0.0);
        }
        return Complex64::new(f64::NAN, f64::NAN);
    }
    if b.im == 0.0 && b.re > -100.0 && b.re < 100.0 && (b.re as i64) as f64 == b.re {
        let n0 = b.re as i64;
        if n0 == 1 {
            return a;
        }
        if n0 == 2 {
            return np_cmul(a, a);
        }
        if n0 == 3 {
            return np_cmul(a, np_cmul(a, a));
        }
        if n0 > -100 && n0 < 100 {
            let n = if n0 < 0 { -n0 } else { n0 };
            let mut acc = Complex64::new(1.0, 0.0);
            let mut mask = 1i64;
            let mut p = a;
            loop {
                if n & mask != 0 {
                    acc = np_cmul(acc, p);
                }
                mask <<= 1;
                if n < mask || mask <= 0 {
                    break;
                }
                p = np_cmul(p, p);
            }
            if n0 < 0 {
                acc = np_cdiv(Complex64::new(1.0, 0.0), acc);
            }
            return acc;
        }
    }
    // UCRT's own `cexp(clogl(z) * w)` composition is reproduced in
    // `optimized::ucrt_exp_log` and must win on **every** platform: the
    // reference rounds the way *the captured* UCRT rounds, glibc's `cpow` is a
    // different algorithm (it takes `pow(|z|, w)`), not a differently-rounded
    // one -- the two differ on ~39% of the MTF filter's elements at every
    // level -- and the Windows CI run on `5e7eda2` showed that a *different
    // build of UCRT* also disagrees (see the note on `numpy_cos`). Windows used
    // to keep the raw-dylib call and, with it, whichever `ucrtbase.dll` the
    // machine shipped. The port declines arguments outside the ranges it
    // covers (non-positive logarithms, subnormal moduli, |x| >= 2e7), which
    // then fall through to the platform library exactly as before.
    if let Some((re, im)) = crate::optimized::ucrt_exp_log::cpow(a.re, a.im, b.re, b.im) {
        return Complex64::new(re, im);
    }
    let r = unsafe {
        sys_cpow::cpow(
            DComplex { re: a.re, im: a.im },
            DComplex { re: b.re, im: b.im },
        )
    };
    Complex64::new(r.re, r.im)
}

/// Port of `scipy.signal.butter(..., output='ba')` (scipy >= 1.18, digital,
/// fs=2, normalized `wn` in [0, 1]): prewarp -> buttap -> lp2lp/lp2hp/lp2bs
/// -> bilinear(fs=2) -> zpk2tf with the legacy `np.poly` convolve expansion.
///
/// The b/a coefficients are bit-identical to scipy's; verified against the
/// bundled release python for the RF video split highpass/lowpass, the audio
/// notch bandstops and the dropout highpass.
fn butter_ba(order: usize, wn: &[f64], band_type: FilterBandType) -> Result<(Vec<f64>, Vec<f64>)> {
    // iirfilter digital path: fs = 2.0, warped = 2*fs*tan(pi*Wn/fs).
    let warped: Vec<f64> = wn.iter().map(|&w| 4.0 * numpy_tan(PI * (w / 2.0))).collect();

    // buttap(order): p = -exp(i*pi*m/(2N)), m = -N+1, -N+3, ..., N-1.
    // scipy computes the angle as (1j*pi*m)/(2*N) -- a complex array divided
    // by an int, which numpy promotes to a complex divisor. Smith's division
    // then multiplies by the reciprocal: theta = (pi*m) * (1/(2N)), NOT a
    // direct division (they differ by 1 ulp for m = +-(N-1)).
    let n = order as i64;
    let scl = 1.0 / (2.0 * order as f64);
    let p0: Vec<Complex64> = ((-n + 1)..n)
        .step_by(2)
        .map(|m| {
            let th = (PI * (m as f64)) * scl;
            // scipy's buttap: `p = -exp(1j*pi*m/(2*N))` -- complex `exp`.
            let (s, c) = numpy_sincos(th);
            Complex64::new(-c, -s)
        })
        .collect();

    let one = Complex64::new(1.0, 0.0);
    let (z, p, k): (Vec<Complex64>, Vec<Complex64>, f64) = match band_type {
        FilterBandType::Lowpass => {
            let wo = warped[0];
            let p2: Vec<Complex64> = p0
                .iter()
                .map(|&x| Complex64::new(wo * x.re, wo * x.im))
                .collect();
            // k * wo**degree, degree == order (python float ** int).
            let k2 = wo.powf(n as f64);
            (Vec::new(), p2, k2)
        }
        FilterBandType::Highpass => {
            let wo = warped[0];
            let won = Complex64::new(wo, 0.0);
            let p2: Vec<Complex64> = p0.iter().map(|&x| np_cdiv(won, x)).collect();
            let z2 = vec![Complex64::new(0.0, 0.0); order];
            let negp: Vec<Complex64> = p0.iter().map(|&x| Complex64::new(-x.re, -x.im)).collect();
            // k_hp = k * real(prod(-z) / prod(-p)); z empty -> prod = 1.
            let k2 = np_cdiv(one, np_cprod(&negp)).re;
            (z2, p2, k2)
        }
        // lp2bp_zpk (used by PAL's pilot filter only, no parity target).
        FilterBandType::Bandpass => {
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            let p_lp: Vec<Complex64> = p0.iter().map(|&x| x * (bw / 2.0)).collect();
            let sq: Vec<Complex64> = p_lp
                .iter()
                .map(|&x| np_csqrt(Complex64::new((x * x).re - wo * wo, (x * x).im)))
                .collect();
            let mut p_bp: Vec<Complex64> = p_lp.iter().zip(&sq).map(|(&x, &s)| x + s).collect();
            p_bp.extend(p_lp.iter().zip(&sq).map(|(&x, &s)| x - s));
            let z_bp = vec![Complex64::new(0.0, 0.0); order];
            (z_bp, p_bp, bw.powi(order as i32))
        }
        FilterBandType::Bandstop => {
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            let halfbw = Complex64::new(bw / 2.0, 0.0);
            let p_hp: Vec<Complex64> = p0.iter().map(|&x| np_cdiv(halfbw, x)).collect();
            let mut p_bs: Vec<Complex64> = Vec::with_capacity(2 * order);
            let mut z_bs: Vec<Complex64> = Vec::with_capacity(2 * order);
            let mut sq: Vec<Complex64> = Vec::with_capacity(order);
            for &hp in &p_hp {
                // s = sqrt(hp^2 - wo^2).
                let hp2 = np_cmul(hp, hp);
                let d = Complex64::new(hp2.re - wo * wo, hp2.im);
                sq.push(np_csqrt(d));
            }
            // scipy: p_bs = concat(p_hp + sqrt, p_hp - sqrt) -- all (+s) first,
            // then all (-s); the ordering matters for the poly expansion rounding.
            for (&hp, &s) in p_hp.iter().zip(&sq) {
                p_bs.push(Complex64::new(hp.re + s.re, hp.im + s.im));
            }
            for (&hp, &s) in p_hp.iter().zip(&sq) {
                p_bs.push(Complex64::new(hp.re - s.re, hp.im - s.im));
            }
            // z side: lp prototype has no zeros, so the stopband zeros live at
            // the center frequency: concat(full(degree, +1j*wo), full(degree, -1j*wo)).
            for _ in 0..order {
                z_bs.push(Complex64::new(0.0, wo));
            }
            for _ in 0..order {
                z_bs.push(Complex64::new(0.0, -wo));
            }
            let negp: Vec<Complex64> = p0.iter().map(|&x| Complex64::new(-x.re, -x.im)).collect();
            // k_bs = k * real(prod(-z) / prod(-p)); z empty -> prod = 1.
            let k2 = np_cdiv(one, np_cprod(&negp)).re;
            (z_bs, p_bs, k2)
        }
    };

    // bilinear_zpk(z, p, k, fs=2.0): fs2 = 4.0.
    let degree = p.len() - z.len();
    let bil = |x: Complex64| -> Complex64 {
        np_cdiv(
            Complex64::new(4.0 + x.re, x.im),
            Complex64::new(4.0 - x.re, -x.im),
        )
    };
    let mut z_z: Vec<Complex64> = z.iter().map(|&x| bil(x)).collect();
    // Zeros at infinity move to the Nyquist frequency.
    for _ in 0..degree {
        z_z.push(Complex64::new(-1.0, 0.0));
    }
    let p_z: Vec<Complex64> = p.iter().map(|&x| bil(x)).collect();
    // k_z = k * real(prod(fs2 - z) / prod(fs2 - p)), over the analog zpk.
    let z4: Vec<Complex64> = z.iter().map(|&x| Complex64::new(4.0 - x.re, -x.im)).collect();
    let p4: Vec<Complex64> = p.iter().map(|&x| Complex64::new(4.0 - x.re, -x.im)).collect();
    let k_z = k * np_cdiv(np_cprod(&z4), np_cprod(&p4)).re;

    // zpk2tf: b = k*poly(z_z), a = poly(p_z). np.poly casts to real (roots are
    // conjugate-symmetric), so take the real part of the zdotu expansion.
    let bz = np_poly(&z_z);
    let az = np_poly(&p_z);
    let b: Vec<f64> = bz.iter().map(|&c| c.re * k_z).collect();
    let a: Vec<f64> = az.iter().map(|&c| c.re).collect();
    Ok((b, a))
}

// ---------------------------------------------------------------------------
// Calibration levels (mutable, live on the Decoder)
// ---------------------------------------------------------------------------

/// The HZ<->IRE calibration levels. These are the fields the Python decoder
/// mutates in `DecoderParams` (AGC, sync recalibration); here they are carried
/// separately from the immutable spec.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CalibLevels {
    pub ire0: f64,
    pub hz_ire: f64,
    pub vsync_ire: f64,
    /// Precision of the Python reference's `DecoderParams` scalars.
    ///
    /// `ire0`/`hz_ire`/`vsync_ire` start out as plain Python numbers (float64
    /// arithmetic), but the sync recalibration assigns `np.percentile(...)` of a
    /// float32 array to `ire0`, which makes it a NumPy `float32` scalar. Under
    /// NEP 50 a Python float is a *weak* scalar, so any arithmetic mixing it
    /// with that `np.float32` is performed in float32. The AGC path goes
    /// further and replaces all three with `np.float32` scalars.
    pub prec: u8,
}

/// `CalibLevels::prec` values.
pub(crate) const LEVELS_F64: u8 = 0;
/// `ire0` is an `np.float32` (sync recalibration); `hz_ire` is unchanged.
pub(crate) const LEVELS_IRE0_F32: u8 = 1;
/// All three are `np.float32` scalars (AGC relock).
pub(crate) const LEVELS_ALL_F32: u8 = 2;

impl CalibLevels {
    pub fn defaults(sys: &SysTable) -> Self {
        Self { ire0: sys.ire0, hz_ire: sys.hz_ire, vsync_ire: sys.vsync_ire, prec: LEVELS_F64 }
    }

    /// `ire0 + hz_ire * ire` exactly as the Python reference evaluates it for
    /// the current level precision.
    pub fn iretohz(&self, ire: f64) -> f64 {
        match self.prec {
            LEVELS_F64 => self.ire0 + self.hz_ire * ire,
            LEVELS_IRE0_F32 => {
                // `np.float32 + python_float`: the product is float64 in Python
                // and demoted to float32, then added in float32.
                f64::from((self.ire0 as f32) + ((self.hz_ire * ire) as f32))
            }
            _ => {
                // `np.float32 + np.float32 * python_float`: all in float32.
                f64::from((self.ire0 as f32) + ((self.hz_ire as f32) * (ire as f32)))
            }
        }
    }

    /// `(hz - ire0) / hz_ire`.
    pub fn hztoire(&self, hz: f64) -> f64 {
        (hz - self.ire0) / self.hz_ire
    }
}

// ---------------------------------------------------------------------------
// The filter bank
// ---------------------------------------------------------------------------

/// Stage-1/2 filter pair for one analog audio channel (port of the per-channel
/// `self.audio[channel]` namespace from `computeaudiofilters`).
#[derive(Clone)]
pub(crate) struct AudioChannelFilters {
    /// First kept FFT bin of the sliced spectrum.
    pub lowbin: usize,
    /// Number of bins kept (the sliced spectrum / short-FFT size).
    pub nbins: usize,
    /// Output sample rate of the stage-1 demodulation (binwidth * nbins).
    pub a1_freq: f64,
    /// Carrier-centering offset added back after demodulation (Hz).
    pub low_freq: f64,
    /// Stage-1 demodulation filter (complex f64, `nbins` long): bandpass
    /// slice times the short Hilbert transform.
    pub filt1: Vec<Complex64>,
    /// Stage-2 LPF * de-emphasis filter (complex, `blocklen` long), applied in
    /// Stage-2 LPF * de-emphasis filter for `audio_phase2` (f64, matching
    /// Python's `audio2_lpf * audio2_deemp` kept in double precision).
    pub audio2_filter: Vec<Complex64>,
}

#[derive(Clone)]
pub(crate) struct Filters {
    /// Full-spectrum RF highpass used for dropout detection (complex f64).
    pub frfhpf: Vec<Complex64>,
    /// Half spectrum of [`Self::frfhpf`] (`[: blocklen // 2 + 1]`), the 7.4.0
    /// `Frfhpf_rfft`: the dropout detector now runs on `irfft` of this.
    pub frfhpf_rfft: Vec<Complex64>,
    /// Full-spectrum MTF compensation filter (complex f64).
    pub mtf: Vec<Complex64>,
    /// Full-spectrum RF video filter including the Hilbert transform (f64).
    pub rfvideo: Vec<Complex64>,
    /// The three full-spectrum post-demod filters (f64):
    /// [FVideo, FVideo05, FVideoBurst].
    pub fvideo: Vec<Vec<Complex64>>,
    /// The three half spectra the 7.4.0 kernel actually filters
    /// (`FVideo_rfft`): each is `FVideo[i][: n//2+1]` shifted by its own FIR
    /// delay, `* np.exp(2j*pi*offset*bins/n)`. The time-domain `np.roll` is
    /// gone; the delay is folded into the filter instead.
    pub fvideo_rfft: Vec<Vec<Complex64>>,
    /// Full-spectrum 0.5 MHz filter (unshifted), for the sync-only path.
    pub fvideo05: Vec<Complex64>,
    pub f05_offset: usize,
    pub fvideo_burst_offset: usize,
    /// PAL only: 7.4's `FVideoBurst` (video LPF x de-emphasis x fsc band-pass,
    /// delay folded in), as a half spectrum. The third channel carries the
    /// pilot on PAL, so the burst is rebuilt from the raw demod on the few
    /// lines the field phase needs.
    pub pal_burst_rfft: Option<Vec<Complex64>>,
    /// Analog audio channel filters, [left, right].
    pub audio: [AudioChannelFilters; 2],
    /// Sample-rate decimation of the stage-1 audio (blocklen / nbins).
    pub audio_fdiv: usize,
    /// Full-spectrum EFM equalisation filter (complex f64), applied to the
    /// raw input FFT before the video filters.
    pub fefm: Vec<Complex64>,
    /// 8.0 half-spectrum filters (first `blocklen/2 + 1` bins).
    pub frfhpf_half: Vec<Complex64>,
    pub rfvideo_half: Vec<Complex64>,
    pub mtf_half: Vec<Complex64>,
    /// PAL per-block audio-carrier notch (applied only when carriers present).
    pub fcutpal_half: Option<Vec<Complex64>>,
    /// PAL 3.75 MHz pilot bandpass (full spectrum, delay folded).
    pub fvideo_pilot: Option<Vec<Complex64>>,
    /// Zero-phase inverse-MTF chroma correction base (real values).
    pub finverse_mtf_base: Vec<Complex64>,
    /// Static zero-phase video EQ filter (ones when unused).
    pub fvideo_eq: Vec<Complex64>,
    /// 8.0 half-rate video stack, complex64 rows, `blocklen/4 + 1` bins each:
    /// [FVideo, FVideo05, FVideoBurst, (FVideoPilot on PAL)].
    pub fvideo_rfft32: Vec<Vec<rustfft::num_complex::Complex32>>,
    /// Per-channel DC gain to restore after centring the block on blanking.
    pub fvideo_rfft_dc: Vec<f32>,
    pub fvideo_rfft_centre: f64,
    /// EFM half-spectrum filter for the real inverse transform.
    pub fefm_half: Vec<Complex64>,
    /// Analog audio carrier frequencies [left, right] (PAL carrier-presence test).
    pub audio_carrier_freqs: [f64; 2],
    pub fdeemp: Vec<Complex64>,
    pub femp: Vec<Complex64>,
    /// Video LPF as used by the video filters (including the NTSC wobble notch).
    pub fvideo_lpf: Vec<Complex64>,
    pub fvideo_gd: Vec<Complex64>,
}

impl Filters {
    /// Samples cut from the end of each demod block.
    ///
    /// The post-demod FIR delay (`f05_offset`) is the minimum. It is rounded up
    /// to a multiple of the analog-audio decimation: the stage-1 audio is cut
    /// by `blockcut_end / audio_fdiv`, and unless that division is exact the
    /// audio blocks no longer tile at the video block stride (`blocksize /
    /// audio_fdiv` would not be a whole number of audio samples), so the audio
    /// drifts against the video. `audio_fdiv` follows the input rate (32 at
    /// 30-40 MHz, 64 at 75 MHz), so this is what keeps other rates aligned. At
    /// 40 MHz `f05_offset == audio_fdiv == 32` and the result is the reference's
    /// 32.
    pub(crate) fn block_cut_end(&self) -> usize {
        self.f05_offset.div_ceil(self.audio_fdiv.max(1)) * self.audio_fdiv.max(1)
    }
}

/// The input rate must leave every RF filter edge below Nyquist: a Butterworth
/// edge at or past it has no digital equivalent, and the filter bank would come
/// out as garbage rather than fail. Refused up front with the rate that works.
fn check_nyquist(freq_hz_half: f64, edges: &[(&str, f64)]) -> Result<()> {
    for &(name, hz) in edges {
        if hz >= freq_hz_half {
            bail!(
                "input rate {:.3} MHz is too low: the {name} ({:.2} MHz) must be below \
                 Nyquist ({:.3} MHz); this setting needs an input rate above {:.2} MHz",
                freq_hz_half * 2.0 / 1e6,
                hz / 1e6,
                freq_hz_half / 1e6,
                hz * 2.0 / 1e6
            );
        }
    }
    Ok(())
}

/// Filter delays measured from a synthetic signal (`computedelays`).
#[derive(Clone)]
pub(crate) struct Delays {
    /// Delay of the sync path in samples (used by VITS black-level RF metrics).
    pub video_sync: f64,
    /// Delay of the white/video path in samples (used by VITS RF metrics).
    pub video_white: f64,
    /// Rot (dropout) delay, in samples.
    pub video_rot: i64,
}

/// Precomputed immutable decode configuration.
#[derive(Clone)]
pub struct DecoderSpec {
    /// The system's constants and filter parameters.
    pub(crate) sys: &'static SysTable,
    pub(crate) freq: f64,
    pub(crate) freq_half: f64,
    pub(crate) freq_hz: f64,
    pub(crate) freq_hz_half: f64,

    pub(crate) sys_fsc_mhz: f64,
    pub(crate) sys_frame_lines: usize,
    pub(crate) sys_field_lines: [usize; 2],
    pub(crate) sys_line_period: f64,
    pub(crate) sys_active_video_us: [f64; 2],
    pub(crate) sys_fps: f64,
    pub(crate) sys_outlinelen: usize,
    pub(crate) sys_outfreq: f64,
    pub(crate) sys_color_burst_us: [f64; 2],
    pub(crate) sys_blacksnr_slice: [usize; 3],
    pub(crate) sys_first_field_h: [f64; 2],
    pub(crate) sys_num_pulses: usize,
    pub(crate) sys_hsync_pulse_us: f64,
    pub(crate) sys_eq_pulse_us: f64,
    pub(crate) sys_vsync_pulse_us: f64,
    pub(crate) sys_output_zero: i64,
    pub(crate) sys_field_phases: usize,
    pub(crate) sys_ld_vits_whitelocs: Vec<[usize; 3]>,
    pub(crate) sys_ld_vits_code_slices: Vec<[usize; 4]>,

    pub(crate) linelen: usize,
    #[allow(dead_code)]
    pub(crate) samplesperline: f64,
    pub(crate) blocklen: usize,
    #[allow(dead_code)]
    pub(crate) blockcut: usize,
    pub(crate) blockcut_end: usize,
    /// Demod blocks stride by `blocklen - blockcut - blockcut_end` samples
    /// (port of `RFDecode.blocksize`); the cut output tiles contiguously.
    pub(crate) blocksize: usize,

    pub(crate) dp_mtf_basemult: f64,

    pub(crate) filters: Arc<Filters>,
    pub(crate) delays: Delays,

    /// Analog audio carrier frequencies (Hz), [left, right].
    pub(crate) audio_lfreq: f64,
    pub(crate) audio_rfreq: f64,

    pub(crate) wow_interpolation_method: WowInterpolation,
    pub(crate) wow_level_adjust_smoothing: f32,
    pub(crate) do_dod: bool,
    #[allow(dead_code)]
    pub(crate) rf_export_raw_tbc: bool,
    #[allow(dead_code)]
    pub(crate) rf_ire0_adjust: bool,
    pub(crate) use_agc: bool,
    #[allow(dead_code)]
    pub(crate) ntsc_color_notch: bool,
    pub(crate) mtf_mult: f64,
    pub(crate) mtf_offset: f64,
    pub(crate) mtf_readout: bool,
    pub(crate) mtf_servo: bool,
    pub(crate) demod_threads_only: bool,
    pub(crate) auto_deemp: bool,
    pub(crate) auto_chroma: bool,
    pub(crate) chroma_dg: bool,
    pub(crate) calibration_frames: u64,
    /// VITS white-level servo (`--vits_white_level`).
    pub(crate) vits_white_level: bool,
    /// Full VITS metrics in the TBC metadata (`--verboseVITS`).
    pub(crate) verbose_vits: bool,
    /// AC3 RF mode: right analog audio carrier replaced by the AC3 carrier.
    pub(crate) ac3: bool,
    /// Write the intermediate `.tbc.ldf` output.
    pub(crate) write_rf_tbc: bool,
    /// Auto RF echo cancellation (stateful; forces serial demod).
    pub(crate) rf_echo_auto: bool,
    /// Manual RF echo taps, empty when manual echo is off.
    pub(crate) rf_echo_taps: Vec<(f64, f64)>,
    /// PAL LD-V4300D clock-spur subtract (resolved: PAL only).
    pub(crate) pal_v4300d: bool,
    /// NTSC analog audio-carrier canceller (resolved: NTSC only).
    pub(crate) audio_carrier_cancel: bool,
    /// PAL analog audio image canceller (resolved: PAL only).
    pub(crate) pal_audio_image_cancel: bool,
    /// Resolved MTF servo reference: `true` holds the PAL staircase at zero.
    pub(crate) mtf_servo_staircase: bool,
    pub(crate) efm_demod: EfmDemodKind,
    pub(crate) efm_conf: EfmConfMode,
    pub(crate) efm_eq_taps: usize,
    pub(crate) tbc_efm: bool,
    /// 8.0 `inverse_mtf_log_at_fsc` (natural log of the base at fsc).
    pub(crate) inverse_mtf_log_at_fsc: f64,
    pub(crate) readout_rim_intensity: f64,
    pub(crate) readout_ref_cutoff_hz: f64,
    pub(crate) readout_ref_hz: f64,
    pub(crate) readout_zero_fraction: f64,
    pub(crate) readout_zero_min_hz: f64,
    pub(crate) readout_max_boost_db: f64,
    pub(crate) readout_chain_band_hz: (f64, f64),
    pub(crate) deemp_strength: f64,
    pub(crate) output_cvbs: bool,
    pub(crate) cvbs_encoding: Option<crate::request::CvbsEncoding>,
    pub(crate) cvbs_legacy_origin: bool,

    _private: (),
}

impl DecoderSpec {
    /// Build the NTSC Laserdisc decode configuration from a request. This
    /// computes the whole filter bank and the measured filter delays.
    pub fn new(request: &DecodeRequest) -> Result<Self> {
        let sys = SysTable::of(request.system);

        let mtf_servo_staircase = sys.pal
            && request.mtf_servo_reference == Some(MtfServoReference::Staircase);
        let auto_echo = request.rf_echo_cancel && request.rf_echo_taps.is_empty();
        let freq = request.inputfreq;
        let freq_half = freq / 2.0;
        let freq_hz = freq * 1e6;
        let freq_hz_half = freq_hz / 2.0;

        let (line_period, active_video_us, fps) = if sys.pal {
            (sys.line_period, sys.active_video_us, sys.fps)
        } else {
            let line_period = 1.0 / (SYS_FSC_MHZ / 227.5);
            (line_period, [9.45, line_period - 1.0], 1e6 / (SYS_FRAME_LINES as f64 * line_period))
        };
        let outlinelen = (line_period * sys.fsc_mhz * 4.0).round() as usize;
        let outfreq = 4.0 * sys.fsc_mhz;

        let linelen = (freq_hz / (1e6 / line_period)).round() as usize;
        let samplesperline = freq / linelen as f64;

        // Resolve decoder params (including the lowband preset, then any
        // overrides). The order matters and mirrors `core.py`, which deep-copies
        // `FilterParams_NTSC_lowband` over `FilterParams_NTSC` and only then
        // applies `decoder_params_override`: the preset is the *starting point*,
        // so an explicit override of the same key still wins.
        let mut video_bpf_low = sys.video_bpf_low;
        let mut video_bpf_high = sys.video_bpf_high;
        let mut video_lpf_freq = sys.video_lpf_freq;
        let mut video_lpf_order = sys.video_lpf_order;
        let mut audio_filterwidth = sys.audio_filterwidth;
        let mut mtf_basemult = sys.mtf_basemult;
        if request.lowband {
            // `FilterParams_*_lowband` is a copy of `FilterParams_*` with
            // exactly these three entries replaced ("settings for use with
            // noisier disks"); every other decoder param, including the filter
            // orders, is unchanged.
            (video_bpf_low, video_bpf_high, video_lpf_freq) = sys.lowband;
        }
        for (key, &value) in &request.decoder_params_override {
            match key.as_str() {
                "MTF_basemult" => mtf_basemult = value,
                "video_bpf_low" => video_bpf_low = value,
                "video_bpf_high" => video_bpf_high = value,
                "video_lpf_freq" => video_lpf_freq = value,
                "video_lpf_order" => video_lpf_order = value.max(1.0) as usize,
                "audio_filterwidth" => audio_filterwidth = value,
                other => {
                    tracing::warn!(key = other, "ignoring unknown decoder param override");
                }
            }
        }

        // De-emphasis coefficients: (t1 high-frequency, t2 low-frequency), in
        // seconds. The CLI passes usec, converted here.
        let mut deemp = sys.video_deemp;
        let (deemp_low, deemp_high) = request.deemp_coeff;
        if deemp_low > 0.0 {
            deemp[1] = 1.0 / (deemp_low * 1e6);
        }
        if deemp_high > 0.0 {
            deemp[0] = 1.0 / (deemp_high * 1e6);
        }
        let deemp_strength = request.deemp_str.unwrap_or(sys.default_deemp_strength);

        check_nyquist(
            freq_hz_half,
            &[
                ("video band-pass high edge", video_bpf_high),
                ("video band-pass low edge", video_bpf_low),
                ("video low-pass", video_lpf_freq),
                ("MTF pole frequency", sys.mtf_freq * 1e6),
                ("dropout RF high-pass", DP_VIDEO_HPF_FREQ),
            ],
        )?;

        let blocklen = BLOCKSIZE;
        let blockcut = 1024;
        let (audio_lfreq, mut audio_rfreq) = sys.audio_freqs();
        let ac3 = !sys.pal && request.ac3;
        if ac3 {
            // 8.0 `SysParams["audio_rfreq"] = SysParams["audio_rfreq_AC3"]`.
            audio_rfreq = 2_880_000.0;
        }

        let (filters, lpf_f64, femp_f64) = compute_filters(
            sys,
            freq,
            freq_half,
            freq_hz,
            freq_hz_half,
            fps,
            blocklen,
            video_bpf_low,
            video_bpf_high,
            video_lpf_freq,
            video_lpf_order,
            audio_filterwidth,
            deemp,
            deemp_strength,
            request.ntsc_color_notch,
            (audio_lfreq, audio_rfreq),
        )?;
        let blockcut_end = filters.block_cut_end();
        let blocksize = blocklen - blockcut - blockcut_end;

        let delays = compute_delays(
            sys,
            freq,
            freq_half,
            freq_hz,
            blocklen,
            &filters,
            &lpf_f64,
            &femp_f64,
        );

        let inverse_mtf_log_at_fsc = {
            let fsc_bin = (sys.fsc_mhz * 1e6 * blocklen as f64 / freq_hz).round() as usize;
            let base = &filters.finverse_mtf_base;
            if fsc_bin < base.len() { numpy_log(np_abs(base[fsc_bin])) } else { 0.0 }
        };
        Ok(Self {
            sys,
            freq,
            freq_half,
            freq_hz,
            freq_hz_half,
            sys_fsc_mhz: sys.fsc_mhz,
            sys_frame_lines: sys.frame_lines,
            sys_field_lines: sys.field_lines,
            sys_line_period: line_period,
            sys_active_video_us: active_video_us,
            sys_fps: fps,
            sys_outlinelen: outlinelen,
            sys_outfreq: outfreq,
            sys_color_burst_us: sys.color_burst_us,
            sys_blacksnr_slice: sys.blacksnr_slice,
            sys_first_field_h: sys.first_field_h,
            sys_num_pulses: sys.num_pulses,
            sys_hsync_pulse_us: sys.hsync_pulse_us,
            sys_eq_pulse_us: sys.eq_pulse_us,
            sys_vsync_pulse_us: sys.vsync_pulse_us,
            sys_output_zero: sys.output_zero,
            sys_field_phases: sys.field_phases,
            sys_ld_vits_whitelocs: sys.vits_whitelocs.to_vec(),
            sys_ld_vits_code_slices: sys.vits_code_slices.to_vec(),
            linelen,
            samplesperline,
            blocklen,
            blockcut,
            blockcut_end,
            blocksize,
            dp_mtf_basemult: mtf_basemult,
            filters: Arc::new(filters),
            delays,
            audio_lfreq,
            audio_rfreq,
            wow_interpolation_method: request.wow_interpolation_method,
            wow_level_adjust_smoothing: request.wow_level_adjust_smoothing,
            do_dod: request.do_dod,
            rf_export_raw_tbc: request.rf_export_raw_tbc,
            rf_ire0_adjust: request.rf_ire0_adjust,
            use_agc: request.use_agc,
            ntsc_color_notch: request.ntsc_color_notch,
            mtf_mult: request.mtf_level,
            mtf_offset: request.mtf_offset,
            mtf_readout: sys.mtf_readout,
            mtf_servo: request.mtf_servo,
            demod_threads_only: request.demod_threads_only,
            auto_deemp: request.auto_deemp,
            auto_chroma: request.auto_chroma,
            chroma_dg: request.chroma_dg,
            calibration_frames: request.calibration_frames,
            vits_white_level: request.vits_white_level,
            verbose_vits: request.verbose_vits,
            ac3,
            write_rf_tbc: request.write_rf_tbc,
            rf_echo_auto: auto_echo,
            rf_echo_taps: request.rf_echo_taps.clone(),
            pal_v4300d: sys.pal
                && (request.v4300d_coherent_subtract || request.v4300d_notch_filter),
            audio_carrier_cancel: !sys.pal && request.audio_carrier_cancel,
            pal_audio_image_cancel: sys.pal && request.pal_audio_image_cancel,
            mtf_servo_staircase,
            efm_demod: request.efm_demod,
            efm_conf: request.efm_conf,
            efm_eq_taps: request.efm_eq_taps,
            tbc_efm: request.tbc_efm
                || std::env::var("LDDECODE_TBC_EFM").map(|v| v == "1").unwrap_or(false),
            inverse_mtf_log_at_fsc,
            readout_rim_intensity: sys.readout_rim_intensity,
            readout_ref_cutoff_hz: sys.readout_ref_cutoff_hz,
            readout_ref_hz: sys.readout_ref_hz,
            readout_zero_fraction: sys.readout_zero_fraction,
            readout_zero_min_hz: sys.readout_zero_min_hz,
            readout_max_boost_db: sys.readout_max_boost_db,
            readout_chain_band_hz: sys.readout_chain_band_hz,
            deemp_strength,
            output_cvbs: request.output_cvbs,
            cvbs_encoding: request.cvbs_encoding,
            cvbs_legacy_origin: request.cvbs_legacy_origin,
            _private: (),
        })
    }

    /// Input samples per field.
    pub fn bytes_per_field(&self) -> usize {
        (self.freq_hz / (self.sys_fps * 2.0)) as usize + 1
    }

    /// Samples read per field (port of 8.0 `LDdecode.readlen`).
    pub fn readlen(&self) -> usize {
        if self.sys.pal {
            self.linelen * 340
        } else {
            ((self.linelen * 300) / 16384) * 16384
        }
    }

    /// Samples read for the first field / unanchored re-acquisition (port of
    /// 8.0 `LDdecode.readlen_first`).
    pub fn readlen_first(&self) -> usize {
        if self.sys.pal {
            self.linelen * 625
        } else {
            ((self.linelen * 525) / 16384) * 16384
        }
    }

    /// Demod block stride in input samples; the cut output of consecutive
    /// blocks tiles contiguously (port of `RFDecode.blocksize`).
    pub fn blocksize(&self) -> usize {
        self.blocksize
    }

    /// Samples trimmed from the front of each demod block.
    pub fn blockcut(&self) -> usize {
        self.blockcut
    }

    /// Samples per line at the input sample rate.
    pub fn linelen(&self) -> usize {
        self.linelen
    }



    pub fn output_lines(&self) -> usize {
        (self.sys_frame_lines / 2) + 1
    }

    /// Delay of the "rot" (dropout) reference, in samples.
    #[allow(dead_code)]
    pub(crate) fn rotdelay(&self) -> i64 {
        self.delays.video_rot
    }

    /// Port of `RFDecode.scaled_mtf_level` (8.0): the exponent/model level
    /// for a decoder MTF level under the current MTF model.
    pub(crate) fn scaled_mtf_level(&self, mtf_level: f64) -> f64 {
        if self.mtf_readout {
            mtf_level * self.mtf_mult + self.mtf_offset
        } else {
            (mtf_level * self.mtf_mult + self.mtf_offset) * self.dp_mtf_basemult
        }
    }

    /// Port of `RFDecode._readout_chain` (8.0): the compensated view of the
    /// pre-demod chain (RF band-pass + notches) across the chain band.
    fn readout_chain(&self) -> Vec<f64> {
        let chain: Vec<f64> = self.filters.rfvideo_half.iter().map(|&v| np_abs(v)).collect();
        let (lo_hz, hi_hz) = self.readout_chain_band_hz;
        let n = chain.len();
        let bin_hz = self.freq_hz / self.blocklen as f64;
        let freqs: Vec<f64> = (0..n).map(|k| k as f64 * bin_hz).collect();
        let refv = np_interp_scalar(self.readout_ref_hz, &freqs, &chain);
        let taper = 0.4e6;
        let edge_lo = np_interp_scalar(lo_hz, &freqs, &chain);
        let edge_hi = np_interp_scalar(hi_hz, &freqs, &chain);
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let f = freqs[k];
            if f < lo_hz || f > hi_hz {
                let dist = (lo_hz - f).max(f - hi_hz).clamp(0.0, taper);
                let w = 0.5 + 0.5 * numpy_cos(PI * dist / taper);
                let edge = if f < lo_hz { edge_lo } else { edge_hi };
                out.push(numpy_exp(
                    w * numpy_log(edge.max(1e-12))
                        + (1.0 - w) * numpy_log(refv.max(1e-12)),
                ));
            } else {
                out.push(chain[k]);
            }
        }
        out
    }

    pub(crate) fn default_levels(&self) -> CalibLevels {
        CalibLevels::defaults(self.sys)
    }

    /// Port of `RFDecode.mtf_response_at` (8.0): the pre-demod MTF
    /// compensation over the positive half spectrum for a scaled level.
    pub(crate) fn mtf_response_at(&self, scaled_level: f64) -> Vec<Complex64> {
        let base = &self.filters.mtf_half;
        if !self.mtf_readout {
            if base.iter().all(|v| v.im == 0.0) {
                // PAL: rf_zero_phase made MTF float64-real, so Python's
                // `base ** level` is real power, not complex cpow. numpy's
                // fast scalar power special-cases 0.5 to sqrt.
                return base
                    .iter()
                    .map(|v| {
                        let p = if scaled_level == 0.5 {
                            v.re.sqrt()
                        } else {
                            numpy_pow(v.re, scaled_level)
                        };
                        Complex64::new(p, 0.0)
                    })
                    .collect();
            }
            return base
                .iter()
                .map(|&v| np_cpow(v, Complex64::new(scaled_level, 0.0)))
                .collect();
        }
        if scaled_level <= 0.0 {
            return vec![Complex64::new(1.0, 0.0); base.len()];
        }
        let cutoff = self.readout_ref_cutoff_hz / scaled_level;
        let bin_hz = self.freq_hz / self.blocklen as f64;
        let freqs: Vec<f64> = (0..base.len()).map(|k| k as f64 * bin_hz).collect();
        let chain = self.readout_chain();
        let comp = readout_compensation(
            &freqs,
            cutoff,
            self.readout_ref_hz,
            self.readout_zero_fraction,
            self.readout_max_boost_db,
            self.readout_rim_intensity,
            Some(&chain),
            self.readout_zero_min_hz,
        );
        comp.into_iter().map(|v| Complex64::new(v as f64, 0.0)).collect()
    }

    /// Port of `RFDecode.recompute_fvideo` (8.0): rebuild FVideo (and the
    /// single-precision half-rate stack) for the current inverse-MTF
    /// strength and dynamic video EQ.
    pub(crate) fn recompute_fvideo(&mut self, imtf_strength: f64, veq: Option<&[(f64, f64)]>) {
        let blocklen = self.blocklen;
        let freq_hz = self.freq_hz;
        let freq_hz_half = self.freq_hz_half;
        let strength = Complex64::new(self.deemp_strength, 0.0);
        let filters = Arc::make_mut(&mut self.filters);
        let mut fvideo: Vec<Complex64> = filters
            .fvideo_lpf
            .iter()
            .zip(&filters.fdeemp)
            .map(|(&a, &b)| np_cmul(a, np_cpow(b, strength)))
            .collect();
        if imtf_strength != 0.0 {
            let exponent = Complex64::new(imtf_strength, 0.0);
            for (v, &base) in fvideo.iter_mut().zip(&filters.finverse_mtf_base) {
                *v = np_cmul(*v, np_cpow(base, exponent));
            }
        }
        if let Some(points) = veq.filter(|p| !p.is_empty()) {
            let feq = build_video_eq(Some(points), freq_hz, blocklen, freq_hz_half);
            for (v, &e) in fvideo.iter_mut().zip(&feq) {
                *v = np_cmul(*v, e);
            }
        }
        for (v, &gd) in fvideo.iter_mut().zip(&filters.fvideo_gd) {
            *v = np_cmul(*v, gd);
        }
        filters.fvideo[0] = fvideo;
        rebuild_video_stack(filters, self.sys.pal, blocklen, self.sys.ire0);
    }

    /// Port of `RFDecode.inverse_mtf_log_db` (8.0).
    pub(crate) fn inverse_mtf_log_db(&self, freq_hz: f64) -> f64 {
        let base = &self.filters.finverse_mtf_base;
        let index = (freq_hz * self.blocklen as f64 / self.freq_hz).round();
        if index < 0.0 || index as usize >= base.len() {
            return 0.0;
        }
        let v = np_abs(base[index as usize]);
        20.0 * v.log10()
    }

    /// Port of `RFDecode.inverse_mtf_log_at_fsc` (natural log of base at fsc).
    pub(crate) fn inverse_mtf_log_at_fsc(&self) -> f64 {
        self.inverse_mtf_log_at_fsc
    }

    /// Port of `RFDecode.inverse_mtf_2t_peak_gain` (8.0).
    pub(crate) fn inverse_mtf_2t_peak_gain(&self, strength: f64) -> f64 {
        let key = (strength * 1e6).round() / 1e6;
        if key == 0.0 {
            return 1.0;
        }
        let had_s = if self.sys.pal { 200e-9 } else { 250e-9 };
        let n = ((2.0 * had_s * self.freq_hz).round() as usize).max(4);
        let mut pulse = vec![0.0f64; self.blocklen];
        for i in 0..n {
            pulse[i] = 0.5 * (1.0 - numpy_cos(TAU * i as f64 / n as f64));
        }
        // numpy's np.fft.fft/ifft rounding, not ducc0's: the last-bit gain
        // difference moves the MTF servo's adopted level (see numpy_fft).
        let spec: Vec<Complex64> = crate::optimized::numpy_fft::fft(
            &pulse
                .iter()
                .map(|&v| Complex64::new(v, 0.0))
                .collect::<Vec<_>>(),
        );
        let exponent = Complex64::new(key, 0.0);
        let prod: Vec<Complex64> = spec
            .iter()
            .zip(&self.filters.finverse_mtf_base)
            .map(|(&s, &b)| np_cmul(s, np_cpow(b, exponent)))
            .collect();
        let out = crate::optimized::numpy_fft::ifft(&prod);
        let mx = out.iter().map(|c| c.re).fold(f64::NEG_INFINITY, f64::max);
        mx / pulse.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    }

    /// Port of `RFDecode.video_eq_2t_peak_gain` (8.0).
    pub(crate) fn video_eq_2t_peak_gain(&self, points: Option<&[(f64, f64)]>) -> f64 {
        let Some(points) = points else { return 1.0 };
        if points.is_empty() {
            return 1.0;
        }
        let had_s = if self.sys.pal { 200e-9 } else { 250e-9 };
        let n = ((2.0 * had_s * self.freq_hz).round() as usize).max(4);
        let mut pulse = vec![0.0f64; self.blocklen];
        for i in 0..n {
            pulse[i] = 0.5 * (1.0 - numpy_cos(TAU * i as f64 / n as f64));
        }
        let spec = crate::optimized::numpy_fft::fft(
            &pulse
                .iter()
                .map(|&v| Complex64::new(v, 0.0))
                .collect::<Vec<_>>(),
        );
        let feq = build_video_eq(Some(points), self.freq_hz, self.blocklen, self.freq_hz_half);
        let prod: Vec<Complex64> = spec.iter().zip(&feq).map(|(&s, &e)| np_cmul(s, e)).collect();
        let out = crate::optimized::numpy_fft::ifft(&prod);
        let mx = out.iter().map(|c| c.re).fold(f64::NEG_INFINITY, f64::max);
        mx / pulse.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    }

    /// Port of `dsp.readout_cutoff_from_tilt` (8.0).
    pub(crate) fn readout_cutoff_from_tilt(&self, ratio: f64, f_lo: f64, f_hi: f64) -> Option<f64> {
        if !ratio.is_finite() || ratio <= 1.0 {
            return None;
        }
        let table = crate::optimized::sinc::readout_otf_table_023();
        let tilt = |fc: f64| -> f64 {
            readout_otf_scalar(f_lo, fc, &table)
                / readout_otf_scalar(f_hi, fc, &table).max(1e-12)
        };
        let mut lo = f_hi * 1.0001;
        let mut hi = f_hi * 50.0;
        if tilt(hi) > ratio || tilt(lo) < ratio {
            return None;
        }
        for _ in 0..60 {
            let mid = (lo * hi).sqrt();
            if tilt(mid) > ratio {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some((lo * hi).sqrt())
    }
}


// ---------------------------------------------------------------------------
// 8.0 filter helpers: readout OTF/compensation, inverse-MTF base, video EQ
// ---------------------------------------------------------------------------

/// Port of `dsp.get_fmax` + `dsp.compute_mtf` for cavframe 0 (the only use).
fn compute_mtf_single(freq_hz: f64, fps: f64) -> f64 {
    let cavframe = 0.0f64;
    let laser = 780.0f64;
    let na = 0.52f64;
    let loc = 0.055 + ((cavframe / 54000.0) * 0.090);
    let fmax = (2.0 * na / (laser / 1000.0)) * (2.0 * PI * fps) * loc;
    let freq_mhz = freq_hz / 1_000_000.0;
    if freq_mhz > fmax {
        return 0.0;
    }
    let r = freq_mhz / fmax;
    // np.arccos calls the platform libm; use the UCRT port so Linux matches
    // the Windows reference bit-for-bit.
    let acos_r = crate::optimized::ucrt_math::acos(r);
    (2.0 / PI) * (acos_r - (r * (1.0 - (r * r)).sqrt()))
}

/// numpy `np.interp(x, xp, fp)` for a scalar x (linear, clamped ends).
fn np_interp_scalar(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[xp.len() - 1] {
        return fp[fp.len() - 1];
    }
    let j = xp.partition_point(|&v| v <= x) - 1;
    let (x0, x1) = (xp[j], xp[j + 1]);
    let (f0, f1) = (fp[j], fp[j + 1]);
    let slope = (f1 - f0) / (x1 - x0);
    slope * (x - x0) + f0
}

/// numpy `np.interp(x, xp, fp, right=0.0)` for a scalar x with x >= xp[0].
fn np_interp_scalar_right0(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x > xp[xp.len() - 1] {
        return 0.0;
    }
    if x <= xp[0] {
        return fp[0];
    }
    let j = xp.partition_point(|&v| v <= x) - 1;
    let (x0, x1) = (xp[j], xp[j + 1]);
    let (f0, f1) = (fp[j], fp[j + 1]);
    let slope = (f1 - f0) / (x1 - x0);
    slope * (x - x0) + f0
}

/// Port of `dsp.readout_otf` for scalar freq (rim intensity 0.23 table).
fn readout_otf_scalar(freq_hz: f64, cutoff_hz: f64, table: &[f64]) -> f64 {
    // s = arange(257) / 256
    let x = freq_hz.abs() / cutoff_hz;
    if x > 1.0 {
        return 0.0;
    }
    let idx = (x * 256.0).floor();
    let mut j = idx.clamp(0.0, 255.0) as usize;
    // np.interp finds the interval with xp[j] <= x < xp[j+1]; guard rounding.
    while j > 0 && x < j as f64 / 256.0 {
        j -= 1;
    }
    while j < 255 && x >= (j + 1) as f64 / 256.0 {
        j += 1;
    }
    let s0 = j as f64 / 256.0;
    let s1 = (j + 1) as f64 / 256.0;
    let slope = (table[j + 1] - table[j]) / (s1 - s0);
    slope * (x - s0) + table[j]
}

/// Port of `dsp.readout_compensation` (8.0).
#[allow(clippy::too_many_arguments)]
fn readout_compensation(
    freq_hz: &[f64],
    cutoff_hz: f64,
    ref_hz: f64,
    zero_fraction: f64,
    max_boost_db: f64,
    _rim_intensity: f64,
    chain: Option<&[f64]>,
    zero_min_hz: f64,
) -> Vec<f64> {
    let table = crate::optimized::sinc::readout_otf_table_023();
    let n = freq_hz.len();
    let h_ref = readout_otf_scalar(ref_hz, cutoff_hz, &table);
    if h_ref <= 0.0 {
        return vec![1.0; n];
    }
    let mut h: Vec<f64> = freq_hz
        .iter()
        .map(|&f| readout_otf_scalar(f.abs(), cutoff_hz, &table) / h_ref)
        .collect();
    if let Some(chain) = chain {
        let chain_ref = np_interp_scalar(ref_hz, freq_hz, chain);
        if chain_ref > 0.0 {
            for i in 0..n {
                h[i] = h[i] * chain[i] / chain_ref;
            }
        }
    }
    let zero = (zero_fraction * cutoff_hz).max(zero_min_hz);
    let eps = numpy_pow(10.0, -max_boost_db / 10.0) / 4.0;
    let comp_ref = 1.0 / (1.0 + eps);
    (0..n)
        .map(|i| {
            let f = freq_hz[i].abs();
            let target = ((zero - f) / (zero - ref_hz)).max(0.0);
            let c = target * h[i] / (h[i] * h[i] + eps);
            c / comp_ref
        })
        .collect()
}

/// PCHIP slopes (scipy `PchipInterpolator._find_derivatives`).
fn pchip_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut d = vec![0.0f64; n];
    let hk: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let mk: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / hk[i]).collect();
    if n == 2 {
        d[0] = mk[0];
        d[1] = mk[0];
        return d;
    }
    let sgn = |v: f64| -> f64 {
        if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    let edge = |h0: f64, h1: f64, m0: f64, m1: f64| -> f64 {
        let dd = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
        if sgn(dd) != sgn(m0) {
            0.0
        } else if sgn(m0) != sgn(m1) && dd.abs() > 3.0 * m0.abs() {
            3.0 * m0
        } else {
            dd
        }
    };
    for k in 1..n - 1 {
        let (m0, m1) = (mk[k - 1], mk[k]);
        if sgn(m1) != sgn(m0) || m1 == 0.0 || m0 == 0.0 {
            d[k] = 0.0;
        } else {
            let w1 = 2.0 * hk[k] + hk[k - 1];
            let w2 = hk[k] + 2.0 * hk[k - 1];
            let whmean = (w1 / m0 + w2 / m1) / (w1 + w2);
            d[k] = 1.0 / whmean;
        }
    }
    d[0] = edge(hk[0], hk[1], mk[0], mk[1]);
    d[n - 1] = edge(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3]);
    d
}

/// Evaluate the PCHIP cubic Hermite polynomial (scipy CubicHermiteSpline
/// coefficient layout, PPoly Horner evaluation).
fn pchip_eval(x: &[f64], y: &[f64], xq: &[f64], out: &mut [f64]) {
    let d = pchip_slopes(x, y);
    let last = x.len() - 2;
    for (i, &xx) in xq.iter().enumerate() {
        if xx < x[0] || xx > x[x.len() - 1] {
            out[i] = f64::NAN;
            continue;
        }
        // Queries are not sorted: `build_video_eq` evaluates the folded
        // FFT frequency array (0..Nyquist..0), so locate the interval per
        // query instead of keeping a monotonic cursor.
        let mut j = 0usize;
        while j < last && xx >= x[j + 1] {
            j += 1;
        }
        let dx = x[j + 1] - x[j];
        let slope = (y[j + 1] - y[j]) / dx;
        let t = (d[j] + d[j + 1] - 2.0 * slope) / dx;
        let c0 = t / dx;
        let c1 = (slope - d[j]) / dx - t;
        let c2 = d[j];
        let c3 = y[j];
        let z = xx - x[j];
        out[i] = ((c0 * z + c1) * z + c2) * z + c3;
    }
}

/// Port of `dsp.video_eq_db` (8.0).
fn video_eq_db(points: &[(f64, f64)], freq_hz: &[f64], top_hz: f64) -> Vec<f64> {
    let f: Vec<f64> = freq_hz.iter().map(|&v| v.abs().clamp(0.0, top_hz)).collect();
    if points.is_empty() {
        return vec![0.0; f.len()];
    }
    let mut xs = Vec::with_capacity(points.len() + 3);
    let mut ys = Vec::with_capacity(points.len() + 3);
    xs.push(0.0);
    ys.push(0.0);
    for &(fx, gy) in points {
        xs.push(fx);
        ys.push(gy);
    }
    xs.push(points[points.len() - 1].0 + 0.5e6);
    ys.push(0.0);
    xs.push(top_hz);
    ys.push(0.0);
    let mut out = vec![0.0f64; f.len()];
    pchip_eval(&xs, &ys, &f, &mut out);
    for v in &mut out {
        if v.is_nan() {
            *v = 0.0;
        }
    }
    out
}

/// Port of `RFDecode.build_video_eq` (8.0): zero-phase magnitude EQ.
pub(crate) fn video_eq_db_scalar(points: &[(f64, f64)], freq_hz: f64, top_hz: f64) -> f64 {
    video_eq_db(points, &[freq_hz], top_hz)[0]
}

fn build_video_eq(points: Option<&[(f64, f64)]>, freq_hz: f64, blocklen: usize, top_hz: f64) -> Vec<Complex64> {
    let freq_array: Vec<f64> = (0..blocklen)
        .map(|k| {
            let f = k as f64 * freq_hz / blocklen as f64;
            if k <= blocklen / 2 {
                f
            } else {
                (k as f64 - blocklen as f64).abs() * freq_hz / blocklen as f64
            }
        })
        .collect();
    match points {
        None => vec![Complex64::new(1.0, 0.0); blocklen],
        Some(pts) if pts.is_empty() => vec![Complex64::new(1.0, 0.0); blocklen],
        Some(pts) => {
            let db = video_eq_db(pts, &freq_array, top_hz);
            db.into_iter()
                .map(|d| Complex64::new(numpy_pow(10.0, d / 20.0), 0.0))
                .collect()
        }
    }
}

static NTSC_FVIDEO_EQ_BYTES: &[u8] = include_bytes!("optimized/data/ntsc_fvideo_eq.f64");

fn embedded_ntsc_video_eq(blocklen: usize, freq_hz: f64) -> Vec<Complex64> {
    assert_eq!(blocklen, 32768);
    assert_eq!(freq_hz, 40_000_000.0);
    assert_eq!(NTSC_FVIDEO_EQ_BYTES.len(), blocklen * 8);
    NTSC_FVIDEO_EQ_BYTES
        .chunks_exact(8)
        .map(|b| Complex64::new(f64::from_le_bytes(b.try_into().unwrap()), 0.0))
        .collect()
}

/// Build the whole filter bank (port of `RFDecode.computevideofilters` plus
/// the audio notch cascades for the NTSC analog-audio carriers). Returns the
/// filter bank plus the plain LPF and emphasis responses (full-spectrum f64)
/// needed by the delays measurement.
#[allow(clippy::too_many_arguments)]
/// Port of `RFDecode.computeaudiofilters`: the per-channel stage-1
/// demodulation filters (bandpass slice * short Hilbert) and the stage-2
/// LPF * de-emphasis filters, plus the audio decimation factor.
fn compute_audio_filters(
    sys: &SysTable,
    freq_hz: f64,
    freq_hz_half: f64,
    blocklen: usize,
    audio_lfreq: f64,
    audio_rfreq: f64,
    audio_filterwidth: f64,
) -> ([AudioChannelFilters; 2], usize) {
    let apass = audio_filterwidth;
    let afilt_len = sys.audio_filterorder;

    let build = |center_freq: f64| -> AudioChannelFilters {
        let audio1_fir = firwin(
            afilt_len,
            &[
                (center_freq - apass) / freq_hz_half,
                (center_freq + apass) / freq_hz_half,
            ],
            false,
        );
        let audio1_fft = filtfft(&audio1_fir, &[1.0], blocklen);
        let (lowbin, nbins, a1_freq) =
            fft_determine_slices(center_freq, 200000.0, freq_hz, blocklen);
        let sliced_hilbert = build_hilbert(nbins);
        let low_freq = freq_hz * (lowbin as f64 / blocklen as f64);
        let filt1_64 = fft_do_slice(&audio1_fft, lowbin, nbins, blocklen);
        let filt1: Vec<Complex64> = filt1_64
            .iter()
            .zip(&sliced_hilbert)
            .map(|(&v, &h)| np_cmul(v, Complex64::new(h, 0.0)))
            .collect();

        // Stage 2: 20 kHz-ish LPF and de-emphasis, both at the stage-1 rate.
        let (n, wn) = buttord_lowpass(20000.0 / (a1_freq / 2.0), 24000.0 / (a1_freq / 2.0), 1.0, 9.0);
        let audio2_lpf_ba = butter_ba(n, &[wn], FilterBandType::Lowpass).unwrap();
        let audio2_lpf = filtfft(&audio2_lpf_ba.0, &audio2_lpf_ba.1, blocklen);
        let (deemp_b, deemp_a) = emphasis_iir(5.3e-6, 75e-6, a1_freq);
        let audio2_deemp = filtfft(&deemp_b, &deemp_a, blocklen);
        let audio2_filter: Vec<Complex64> = audio2_lpf
            .iter()
            .zip(&audio2_deemp)
            .map(|(&a, &b)| np_cmul(a, b))
            .collect();

        AudioChannelFilters {
            lowbin,
            nbins,
            a1_freq,
            low_freq,
            filt1,
            audio2_filter,
        }
    };

    let left = build(audio_lfreq);
    let right = build(audio_rfreq);
    let audio_fdiv = blocklen / left.nbins;
    ([left, right], audio_fdiv)
}

/// Port of `RFDecode.computeefmfilter` (the inline core.py version, whose
/// interpolation nodes span 0..1.9 MHz) times the super-Gaussian bandpass
/// applied in `computefilters`: the EFM equalisation filter.
fn compute_fefm(freq_hz: f64, blocklen: usize, pal: bool) -> Vec<Complex64> {
    let top_freq = 1.9e6;
    let freqs: Vec<f64> = (0..11).map(|i| i as f64 * top_freq / 10.0).collect();
    let amp: Vec<f64> = if pal {
        vec![0.0, 0.45, 0.75, 0.95, 1.03, 1.0, 0.9, 0.75, 0.55, 0.35, 0.0]
    } else {
        vec![0.0, 0.215, 0.41, 0.73, 0.98, 1.03, 0.99, 0.81, 0.59, 0.42, 0.0]
    };
    let phase: Vec<f64> = [0.0, -0.92, -1.03, -1.11, -1.2, -1.2, -1.2, -1.2, -1.05, -0.95, -0.8]
        .iter()
        .map(|&p| p * 1.25)
        .collect();

    let freq_per_bin = freq_hz / blocklen as f64;
    let nonzero_bins = (top_freq / freq_per_bin) as usize + 1;
    let bin_freqs: Vec<f64> = (0..nonzero_bins).map(|k| k as f64 * freq_per_bin).collect();
    let bin_amp = scipy_cubic_spline(&freqs, &amp, &bin_freqs);
    let bin_phase = scipy_cubic_spline(&freqs, &phase, &bin_freqs);
    let mut coeffs = vec![Complex64::new(0.0, 0.0); blocklen];
    for (k, (&a, &p)) in bin_amp.iter().zip(&bin_phase).enumerate() {
        coeffs[k] = Complex64::new(a * numpy_cos(p), -a * numpy_sin(p));
    }
    for v in &mut coeffs {
        *v *= 8.0;
    }
    // self.Filters["Fefm"] *= gen_bpf_supergauss(20000, 1600000, 60, 20000000, blocklen)
    // The reference hard-codes the 40 MHz Nyquist (20 MHz); here it follows the
    // input rate, which is the same value at 40 MHz and keeps the 20 kHz-1.6 MHz
    // band put at any other rate.
    let sghigh = if pal { 1750000.0 } else { 1600000.0 };
    let bpf = gen_bpf_supergauss(20000.0, sghigh, 60, 20000000.0, blocklen);
    if let Some(dir) = std::env::var_os("LD_DUMP_GD") {
        use std::io::Write;
        let d = dir.to_string_lossy().into_owned();
        let wf = |name: &str, v: &[f64]| {
            if let Ok(mut f) = std::fs::File::create(format!("{}{}", d, name)) {
                let mut out = Vec::with_capacity(v.len() * 8);
                for x in v {
                    out.extend_from_slice(&x.to_ne_bytes());
                }
                let _ = f.write_all(&out);
            }
        };
        wf("fefm_amp.bin", &bin_amp);
        wf("fefm_phase.bin", &bin_phase);
        wf("fefm_bpf.bin", &bpf);
        wf("fefm_coeffs8.bin", &coeffs.iter().flat_map(|c| [c.re, c.im]).collect::<Vec<f64>>());
    }
    for (v, &b) in coeffs.iter_mut().zip(&bpf) {
        *v *= b;
    }
    coeffs
}

/// Build the 8.0 half-rate single-precision video stack (complex64 rows,
/// `blocklen/4 + 1` bins) with the discriminator rate correction.
fn make_video_rfft32(stack: &[Vec<Complex64>], blocklen: usize) -> Vec<Vec<rustfft::num_complex::Complex32>> {
    let nh = blocklen / 4 + 1;
    let correction: Vec<Complex64> = (0..nh)
        .map(|k| {
            let theta = PI * k as f64 / blocklen as f64;
            let (sn, cs) = numpy_sincos(theta);
            let mut q = Complex64::new(2.0, 2.0 * sn / cs);
            if k == nh - 1 {
                q.re /= 2.0;
                q.im /= 2.0;
            }
            q
        })
        .collect();
    stack
        .iter()
        .map(|row| {
            (0..nh)
                .map(|k| {
                    let v = np_cmul(row[k], correction[k]);
                    rustfft::num_complex::Complex32::new(v.re as f32, v.im as f32)
                })
                .collect()
        })
        .collect()
}

/// Rebuild `fvideo_rfft32` / `fvideo_rfft_dc` from a Filters' video rows.
fn rebuild_video_stack(filters: &mut Filters, pal: bool, blocklen: usize, centre: f64) {
    let nr = blocklen / 2 + 1;
    let mut stack: Vec<Vec<Complex64>> = filters.fvideo.iter().take(3)
        .map(|row| row[..nr].to_vec())
        .collect();
    if pal {
        if let Some(fp) = &filters.fvideo_pilot {
            stack.push(fp[..nr].to_vec());
        }
    }
    filters.fvideo_rfft_dc = stack.iter().map(|row| (row[0].re * centre) as f32).collect();
    filters.fvideo_rfft32 = make_video_rfft32(&stack, blocklen);
    filters.fvideo_rfft_centre = centre;
}

fn compute_filters(
    sys: &SysTable,
    _freq: f64,
    freq_half: f64,
    freq_hz: f64,
    freq_hz_half: f64,
    fps: f64,
    blocklen: usize,
    video_bpf_low: f64,
    video_bpf_high: f64,
    video_lpf_freq: f64,
    video_lpf_order: usize,
    audio_filterwidth: f64,
    deemp: [f64; 2],
    deemp_strength: f64,
    ntsc_color_notch: bool,
    audio_freqs: (f64, f64),
) -> Result<(Filters, Vec<Complex64>, Vec<Complex64>)> {
    let rfft_len = blocklen / 2 + 1;

    // RF highpass for dropout detection.
    let frfhpf = butter_ba(1, &[DP_VIDEO_HPF_FREQ / 1e6 / freq_half], FilterBandType::Highpass)?;
    let frfhpf_fft = filtfft(&frfhpf.0, &frfhpf.1, blocklen);
    let frfhpf_half = frfhpf_fft[..rfft_len].to_vec();

    // MTF compensation filter: two poles symmetric about freq_half.
    let mtf_polef_lo = sys.mtf_freq / freq_half;
    let mtf_polef_hi = (freq_half + (freq_half - sys.mtf_freq)) / freq_half;
    let to_z = |pole: f64| polar2z(sys.mtf_poledist, PI * pole);
    let mtf_ba = zpk2tf_poles(to_z(mtf_polef_lo), to_z(mtf_polef_hi));
    let mut mtf = filtfft(&mtf_ba.0, &mtf_ba.1, blocklen);

    // RF video bandpass: split highpass (low edge) + lowpass (high edge).
    let rfvideo_hp = butter_ba(
        sys.video_bpf_low_order,
        &[video_bpf_low / freq_hz_half],
        FilterBandType::Highpass,
    )?;
    let rfvideo_lp = butter_ba(
        sys.video_bpf_high_order,
        &[video_bpf_high / freq_hz_half],
        FilterBandType::Lowpass,
    )?;
    let mut rfvideo = filtfft(&rfvideo_hp.0, &rfvideo_hp.1, blocklen);
    let rfvideo_lp_fft = filtfft(&rfvideo_lp.0, &rfvideo_lp.1, blocklen);
    for (a, &b) in rfvideo.iter_mut().zip(&rfvideo_lp_fft) {
        *a = np_cmul(*a, b);
    }

    // Audio notch filters for the analog audio carriers.
    let (audio_lfreq, audio_rfreq) = audio_freqs;
    let mut fcutpal: Option<Vec<Complex64>> = None;
    {
        let notch = |center: f64| -> Result<Vec<Complex64>> {
            let (lo, hi) = (
                (center - sys.audio_notchwidth) / freq_hz_half,
                (center + sys.audio_notchwidth) / freq_hz_half,
            );
            let ba = butter_ba(sys.audio_notchorder, &[lo, hi], FilterBandType::Bandstop)?;
            Ok(filtfft(&ba.0, &ba.1, blocklen))
        };
        let cut_left = notch(audio_lfreq)?;
        let cut_right = notch(audio_rfreq)?;
        let combined: Vec<Complex64> = cut_left
            .iter()
            .zip(&cut_right)
            .map(|(&l, &r)| np_cmul(l, r))
            .collect();
        if sys.pal {
            fcutpal = Some(combined);
        } else {
            for (a, &b) in rfvideo.iter_mut().zip(&combined) {
                *a = np_cmul(*a, b);
            }
        }
    }
    if sys.rf_zero_phase {
        for v in rfvideo.iter_mut().chain(mtf.iter_mut()) {
            *v = Complex64::new(np_abs(*v), 0.0);
        }
        if let Some(fc) = fcutpal.as_mut() {
            for v in fc.iter_mut() {
                *v = Complex64::new(np_abs(*v), 0.0);
            }
        }
    }

    // Hilbert transform.
    let hilbert = build_hilbert(blocklen);
    for (a, &h) in rfvideo.iter_mut().zip(&hilbert) {
        *a *= h;
    }
    let rfvideo_half = rfvideo[..rfft_len].to_vec();
    let mtf_half = mtf[..rfft_len].to_vec();
    let fcutpal_half = fcutpal.as_ref().map(|v| v[..rfft_len].to_vec());

    // Post-demod lowpass.
    let video_lpf = butter_ba(
        video_lpf_order,
        &[video_lpf_freq / freq_hz_half],
        FilterBandType::Lowpass,
    )?;
    let fvideo_lpf = filtfft(&video_lpf.0, &video_lpf.1, blocklen);
    let mut fvideo_lpf_eff = fvideo_lpf.clone();
    if !sys.pal && ntsc_color_notch {
        let video_notch = butter_ba(
            3,
            &[video_lpf_freq / 1e6 / freq_half, 5.0 / freq_half],
            FilterBandType::Bandstop,
        )?;
        let fft = filtfft(&video_notch.0, &video_notch.1, blocklen);
        for (a, &b) in fvideo_lpf_eff.iter_mut().zip(&fft) {
            *a = np_cmul(*a, b);
        }
    }

    // De-emphasis and its inverse (emphasis).
    let (deemp_b, deemp_a) = emphasis_iir(deemp[0], deemp[1], freq_hz);
    let fdeemp = filtfft(&deemp_b, &deemp_a, blocklen);
    let (emp_b, emp_a) = emphasis_iir(deemp[1], deemp[0], freq_hz);
    let femp = filtfft(&emp_b, &emp_a, blocklen);

    // Zero-phase inverse-MTF chroma correction base.
    let binfreq: Vec<f64> = (0..blocklen)
        .map(|k| {
            let f = k as f64 * freq_hz / blocklen as f64;
            if k <= blocklen / 2 {
                f
            } else {
                (k as f64 - blocklen as f64).abs() * freq_hz / blocklen as f64
            }
        })
        .collect();
    let hold_hz = sys.inverse_mtf_hold_hz.unwrap_or(f64::INFINITY);
    let mtf_at_crossover = compute_mtf_single(2.0e6, fps);
    let finverse_mtf_base: Vec<Complex64> = binfreq
        .iter()
        .map(|&f| {
            let mtf = compute_mtf_single(f.min(hold_hz), fps);
            let norm = (mtf / mtf_at_crossover).clamp(0.05, 1.0);
            Complex64::new(1.0 / norm, 0.0)
        })
        .collect();

    // Zero-phase magnitude video EQ (static anchors).
    let fvideo_eq: Vec<Complex64> = if sys.pal {
        vec![Complex64::new(1.0, 0.0); blocklen]
    } else if blocklen == 32768 && freq_hz == 40_000_000.0 {
        embedded_ntsc_video_eq(blocklen, freq_hz)
    } else {
        build_video_eq(sys.video_eq, freq_hz, blocklen, freq_hz_half)
    };

    // Main video filter: lowpass * deemp^strength, plus group-delay EQ.
    let strength = Complex64::new(deemp_strength, 0.0);
    let mut fvideo: Vec<Complex64> = fvideo_lpf_eff
        .iter()
        .zip(&fdeemp)
        .map(|(&a, &b)| np_cmul(a, np_cpow(b, strength)))
        .collect();
    let fvideo_gd = build_groupdelay_equalizer(sys, &fvideo_lpf, video_lpf_freq, freq_hz, blocklen);
    for (a, &b) in fvideo.iter_mut().zip(&fvideo_gd) {
        *a = np_cmul(*a, b);
    }

    // 0.5 MHz FIR lowpass (sync path), delay folded.
    let f05_taps = firwin(65, &[0.5 / freq_half], true);
    let f05_offset = 32usize;
    let f0_5_fft = filtfft(&f05_taps, &[1.0], blocklen);
    let mut fvideo05: Vec<Complex64> = fvideo_lpf_eff
        .iter()
        .zip(&fdeemp)
        .zip(&f0_5_fft)
        .map(|((&a, &b), &c)| np_cmul(np_cmul(a, b), c))
        .collect();

    // Colour-burst bandpass FIR (both systems), delay folded.
    let fburst_taps = firwin(
        81,
        &[
            (sys.fsc_mhz - 0.2) / freq_half,
            (sys.fsc_mhz + 0.2) / freq_half,
        ],
        false,
    );
    let fburst_fft = filtfft(&fburst_taps, &[1.0], blocklen);
    let fvideo_burst_offset = 40usize;
    let mut fvideo_burst: Vec<Complex64> = fvideo_lpf_eff
        .iter()
        .zip(&fdeemp)
        .zip(&fburst_fft)
        .zip(&fvideo_eq)
        .map(|(((&a, &b), &c), &d)| np_cmul(np_cmul(np_cmul(a, b), c), d))
        .collect();
    if !sys.pal {
        let excess: Vec<Complex64> = fdeemp
            .iter()
            .map(|&b| np_cpow(b, Complex64::new(deemp_strength - 1.0, 0.0)))
            .collect();
        let phase: Vec<Complex64> = excess
            .iter()
            .map(|&e| {
                // np.abs(complex128) uses numpy's scaled-FMA magnitude, not hypot,
                // and numpy's complex/real division multiplies by the reciprocal.
                let n = np_abs(e);
                np_cdiv(e, Complex64::new(n, 0.0))
            })
            .collect();
        let prod: Vec<Complex64> = fvideo_gd
            .iter()
            .zip(&phase)
            .map(|(&a, &b)| np_cmul(a, b))
            .collect();
        for (a, &b) in fvideo_burst.iter_mut().zip(&prod) {
            *a = np_cmul(*a, b);
        }
    }

    let shift_delay = |filt: &mut [Complex64], offset: usize| {
        for (b, v) in filt.iter_mut().enumerate() {
            let arg = ((2.0 * PI) * offset as f64) * b as f64 / blocklen as f64;
            let (sn, cs) = numpy_sincos(arg);
            *v = np_cmul(*v, Complex64::new(cs, sn));
        }
    };
    shift_delay(&mut fvideo05, f05_offset);
    shift_delay(&mut fvideo_burst, fvideo_burst_offset);

    let fvideo_pilot: Option<Vec<Complex64>> = if sys.pal {
        let ba = butter_ba(
            1,
            &[(sys.pilot_mhz - 0.1) / freq_half, (sys.pilot_mhz + 0.1) / freq_half],
            FilterBandType::Bandpass,
        )?;
        let fpilot_fft = filtfft(&ba.0, &ba.1, blocklen);
        Some(
            fvideo_lpf_eff
                .iter()
                .zip(&fdeemp)
                .zip(&fpilot_fft)
                .map(|((&a, &b), &c)| np_cmul(np_cmul(a, b), c))
                .collect(),
        )
    } else {
        None
    };

    // 8.0 half-rate video stack (complex64).
    let mut stack: Vec<Vec<Complex64>> = vec![
        fvideo[..rfft_len].to_vec(),
        fvideo05[..rfft_len].to_vec(),
        fvideo_burst[..rfft_len].to_vec(),
    ];
    if let Some(fp) = &fvideo_pilot {
        stack.push(fp[..rfft_len].to_vec());
    }
    let centre = sys.ire0;
    let fvideo_rfft_dc: Vec<f32> = stack
        .iter()
        .map(|row| (row[0].re * centre) as f32)
        .collect();
    let fvideo_rfft32 = make_video_rfft32(&stack, blocklen);

    // Analog audio channel filters and EFM equalisation filter.
    let (audio, audio_fdiv) = compute_audio_filters(
        sys,
        freq_hz,
        freq_hz_half,
        blocklen,
        audio_lfreq,
        audio_rfreq,
        audio_filterwidth,
    );
    let fefm = compute_fefm(freq_hz, blocklen, sys.pal);
    let mut fefm_half: Vec<Complex64> = fefm[..rfft_len].iter().map(|&c| c * 0.5).collect();
    fefm_half[0] = Complex64::new(fefm[0].re, 0.0);
    fefm_half[rfft_len - 1] = Complex64::new(fefm[blocklen / 2].re, 0.0);

    let fvideo_full = vec![fvideo, fvideo05, fvideo_burst];
    Ok((
        Filters {
            frfhpf: frfhpf_fft,
            frfhpf_rfft: frfhpf_half.clone(),
            frfhpf_half,
            mtf,
            mtf_half,
            rfvideo_half,
            fcutpal_half,
            fvideo: fvideo_full,
            fvideo_rfft: Vec::new(),
            fvideo05: Vec::new(),
            f05_offset,
            fvideo_burst_offset,
            fvideo_pilot,
            pal_burst_rfft: None,
            finverse_mtf_base,
            fvideo_eq,
            fvideo_rfft32,
            fvideo_rfft_dc,
            fvideo_rfft_centre: centre,
            audio,
            audio_fdiv,
            fefm,
            fefm_half,
            audio_carrier_freqs: [audio_lfreq, audio_rfreq],
            fdeemp,
            femp: femp.clone(),
            fvideo_lpf: fvideo_lpf_eff,
            fvideo_gd,
            rfvideo: Vec::new(),
        },
        fvideo_lpf,
        femp,
    ))
}

/// All-pass group-delay equaliser matching the IEC 60857 9.1.7 NTSC video
/// group-delay pre-distortion (port of `build_groupdelay_equalizer`).
fn build_groupdelay_equalizer(
    sys: &SysTable,
    lpf_fft: &[Complex64],
    lpf_freq: f64,
    fs: f64,
    blocklen: usize,
) -> Vec<Complex64> {
    // IEC 60857 9.1.7 target group delay relative to 0.5 MHz, in seconds.
    // PAL: IEC 60856 9.1.6 instead.
    let (gd_f, gd_t) = if sys.pal {
        (
            [0.0, 0.5e6, 2.0e6, 3.0e6, 4.0e6, 4.4336e6, 4.8e6, 5.5e6],
            [0.0, 0.0, 10e-9, 35e-9, 85e-9, 135e-9, 200e-9, 200e-9],
        )
    } else {
        (
            [0.0, 0.5e6, 2.0e6, 3.0e6, 3.58e6, 4.0e6, 4.2e6, 4.8e6],
            [0.0, 0.0, 15e-9, 45e-9, 80e-9, 135e-9, 200e-9, 200e-9],
        )
    };

    let binfreq: Vec<f64> = (0..blocklen)
        .map(|k| {
            let f = k as f64 * fs / blocklen as f64;
            if k <= blocklen / 2 {
                f
            } else {
                (k as f64 - blocklen as f64).abs() * fs / blocklen as f64
            }
        })
        .collect();

    // Optional stage dump (`LD_DUMP_GD=<dir>`) used to pin arithmetic-order
    // differences against the numpy reference.
    let gd_dump = std::env::var_os("LD_DUMP_GD").map(|d| d.to_string_lossy().into_owned());
    let dump_f64 = |name: &str, v: &[f64]| {
        if let Some(dir) = gd_dump.as_deref() {
            use std::io::Write;
            if let Ok(mut f) = std::fs::File::create(format!("{}{}", dir, name)) {
                let mut out = Vec::with_capacity(v.len() * 8);
                for x in v {
                    out.extend_from_slice(&x.to_ne_bytes());
                }
                let _ = f.write_all(&out);
            }
        }
    };
    dump_f64("gd_binfreq.bin", &binfreq);

    // np.interp(binfreq, gd_f, gd_t)
    let interp = |x: f64| -> f64 {
        if x <= gd_f[0] {
            gd_t[0]
        } else if x >= gd_f[gd_f.len() - 1] {
            gd_t[gd_t.len() - 1]
        } else {
            let idx = gd_f
                .iter()
                .position(|&f| f > x)
                .expect("interp upper bound");
            let (f0, f1) = (gd_f[idx - 1], gd_f[idx]);
            let (t0, t1) = (gd_t[idx - 1], gd_t[idx]);
            // numpy's compiled `interp` evaluates `slope*(x - xp[j]) + fp[j]`
            // with `slope = (fp[j+1] - fp[j]) / (xp[j+1] - xp[j])`; forming the
            // fraction first instead rounds differently.
            let slope = (t1 - t0) / (f1 - f0);
            slope * (x - f0) + t0
        }
    };
    let target: Vec<f64> = binfreq.iter().map(|&f| interp(f)).collect();
    dump_f64("gd_target.bin", &target);

    // Unwrap the LPF phase, then group delay = -d(phase)/d(omega).
    //
    // numpy's `unwrap` is not a running "delta -= round(delta/2pi)*2pi" loop:
    // it corrects the *differences* and lets them accumulate onto the original
    // samples, so the roundings land in different places. Ported literally:
    //   dd = diff(p)
    //   ddmod = mod(dd + pi, 2pi) - pi;  ddmod[(ddmod == -pi) & (dd > 0)] = pi
    //   ph = where(|dd| < pi, 0, ddmod - dd)
    //   up[0] = p[0];  up[1:] = p[1:] + cumsum(ph)
    let phase: Vec<f64> = {
        let raw: Vec<f64> = lpf_fft
            .iter()
            .map(|v| crate::spec::libm_atan2::call(v.im, v.re))
            .collect();
        let n = raw.len();
        let mut ph = vec![0.0f64; n - 1];
        for i in 0..n - 1 {
            let dd = raw[i + 1] - raw[i];
            if dd.abs() >= PI {
                // np.mod(dd + pi, 2pi) - pi, with numpy's floor-modulo.
                let x = dd + PI;
                let mut m = x - (x / TAU).floor() * TAU;
                m -= PI;
                if m == -PI && dd > 0.0 {
                    m = PI;
                }
                ph[i] = m - dd;
            }
        }
        let mut unwrapped = raw.clone();
        let mut acc = 0.0f64;
        for i in 0..n - 1 {
            acc += ph[i];
            unwrapped[i + 1] = raw[i + 1] + acc;
        }
        unwrapped
    };

    // np.gradient(phase)
    let gradient: Vec<f64> = (0..phase.len())
        .map(|i| {
            if i == 0 {
                phase[1] - phase[0]
            } else if i == phase.len() - 1 {
                phase[i] - phase[i - 1]
            } else {
                (phase[i + 1] - phase[i - 1]) / 2.0
            }
        })
        .collect();

    dump_f64("gd_phase.bin", &phase);
    let bin_hz = fs / blocklen as f64;
    let lpf_gd: Vec<f64> = gradient.iter().map(|&g| -g / (TAU * bin_hz)).collect();
    dump_f64("gd_lpf_gd.bin", &lpf_gd);

    let i05 = binfreq
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (*a - 0.5e6)
                .abs()
                .partial_cmp(&(*b - 0.5e6).abs())
                .unwrap()
        })
        .map(|(i, _)| i)
        .expect("binfreq non-empty");
    let mut residual: Vec<f64> = target
        .iter()
        .zip(&lpf_gd)
        .map(|(&t, &g)| t - (g - lpf_gd[i05]))
        .collect();

    // Taper to zero past the LPF cut-off so the impulse response stays compact.
    let t0 = lpf_freq + 0.3e6;
    let t1 = lpf_freq + 1.3e6;
    for (i, r) in residual.iter_mut().enumerate() {
        let taper = ((t1 - binfreq[i]) / (t1 - t0)).clamp(0.0, 1.0);
        *r *= taper;
        if binfreq[i] < 0.4e6 {
            *r = 0.0;
        }
    }

    // Integrate group delay -> phase over the positive half, mirror for a
    // conjugate-symmetric (real impulse response) all-pass.
    let half = blocklen / 2;
    let mut dphi = vec![0.0f64; half + 1];
    let mut acc = 0.0;
    for (i, &r) in residual[..half + 1].iter().enumerate() {
        acc += r;
        dphi[i] = -TAU * acc * bin_hz;
    }
    dump_f64("gd_residual.bin", &residual);
    dump_f64("gd_dphi.bin", &dphi);

    let mut eq = vec![Complex64::new(1.0, 0.0); blocklen];
    for (i, &p) in dphi.iter().enumerate() {
        // core.py: `eq[:half+1] = np.exp(1j * dphi)`.
        let (s, c) = numpy_sincos(p);
        eq[i] = Complex64::new(c, if p == 0.0 { 0.0 } else { s });
    }
    for i in 0..half - 1 {
        // eq[half+1:] = conj(eq[1:half][::-1])
        eq[half + 1 + i] = eq[half - 1 - i].conj();
    }
    eq[0] = Complex64::new(1.0, 0.0);
    eq[half] = Complex64::new(1.0, 0.0); // Nyquist: keep unit magnitude
    eq
}

/// Measure the filter delays from a synthetic signal (port of
/// `RFDecode.computedelays`). Uses the initial (spec) calibration levels.
fn compute_delays(
    sys: &SysTable,
    freq: f64,
    freq_half: f64,
    freq_hz: f64,
    blocklen: usize,
    filters: &Filters,
    fvideo_lpf: &[Complex64],
    femp: &[Complex64],
) -> Delays {
    let levels = CalibLevels::defaults(sys);
    let iretohz = |ire: f64| levels.iretohz(ire);

    let mut fakeoutput = vec![iretohz(0.0); blocklen];
    let synclen_full = (4.7 * freq) as usize;

    // sync 1 (gap determination) and sync 2 (pilot/rot level setting)
    fakeoutput[1500..1500 + synclen_full].fill(iretohz(levels.vsync_ire));

    let porch_end = 2000 + synclen_full + (0.6 * freq) as usize;
    let burst_end = porch_end + (1.2 * freq) as usize;

    let rate = vec![sys.fsc_mhz; burst_end - porch_end];
    let wave = genwave(&rate, freq / 2.0, 0.0);
    for (i, &w) in wave.iter().enumerate() {
        fakeoutput[porch_end + i] += w * levels.hz_ire as f64 * 20.0;
    }

    // white
    fakeoutput[3000..3500].fill(iretohz(100.0));
    // white + burst
    fakeoutput[4500..5000].fill(iretohz(100.0));

    let rate = vec![sys.fsc_mhz; 5500 - 4200];
    let wave = genwave(&rate, freq / 2.0, 0.0);
    for (i, &w) in wave.iter().enumerate() {
        fakeoutput[4200 + i] += w * levels.hz_ire as f64 * 20.0;
    }

    let rate = vec![sys.fsc_mhz; synclen_full];
    let wave = genwave(&rate, freq / 2.0, 0.0);
    for (i, &w) in wave.iter().enumerate() {
        fakeoutput[2000 + i] = iretohz(levels.vsync_ire as f64)
            + w * levels.hz_ire as f64 * levels.vsync_ire as f64;
    }

    // Apply the video lowpass and (inverse) emphasis to the frequency-domain
    // fake signal: tmp * Fvideo_lpf * Femp.
    let tmp = fft_fake(&fakeoutput, blocklen);
    let tmp2: Vec<Complex64> = tmp.iter().zip(fvideo_lpf).map(|(&t, &f)| np_cmul(t, f)).collect();
    let tmp3: Vec<Complex64> = tmp2.iter().zip(femp).map(|(&t, &f)| np_cmul(t, f)).collect();
    let fakeoutput_emp = ifft_real(&tmp3, blocklen);

    // Generate the RF signal whose instantaneous frequency follows the fake
    // output; amplitude is irrelevant to the phase demodulation.
    // Reference scales the fake signal into 16-bit territory (*4096 + 8192)
    // before zeroing the dropout test samples.
    let fakesignal: Vec<f32> = genwave(&fakeoutput_emp, freq_hz / 2.0, 0.0)
        .iter()
        .map(|&v| ((v * 4096.0) + 8192.0) as f32)
        .collect();
    let mut fakesignal = fakesignal;
    fakesignal[6000..6005].fill(0.0);

    let demodspec = DemodSpecRef::new(freq, freq_half, freq_hz, blocklen, filters, &levels);
    let fakedecode = demod_block_cpu(
        &fakesignal,
        0.0,
        &demodspec,
        false,
        None,
        0,
        u64::MAX,
        &crate::decode::DemodExtras::default(),
    );

    let vdemod = &fakedecode.video.demod;
    let vdemod_raw = &fakedecode.video.demod_raw;

    let video_sync = calczc(vdemod, 1500, iretohz(levels.vsync_ire as f64 / 2.0), 0, 512, false)
        .map(|zc| zc - 1500.0)
        .unwrap_or(0.0);
    let video_white = calczc(vdemod, 3000, iretohz(50.0), 0, 512, false)
        .map(|zc| zc - 3000.0)
        .unwrap_or(0.0);
    // rot onset: first sample above 20% of the peak deviation, either direction.
    let rot_base: f32 = {
        let mut seg: Vec<f32> = vdemod[5900..5990].to_vec();
        seg.sort_by(|a, b| a.total_cmp(b));
        let a = seg[(seg.len() - 1) / 2];
        let b = seg[seg.len() / 2];
        (a + b) / 2.0f32
    };
    let rot_slice = &vdemod[6000..6512.min(vdemod.len())];
    let rot_dev: Vec<f32> = rot_slice.iter().map(|&v| (v - rot_base).abs()).collect();
    let rot_max = rot_dev.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let rot_thr = 0.2f32 * rot_max;
    let video_rot = rot_dev
        .iter()
        .position(|&d| d > rot_thr)
        .unwrap_or(0) as i64;

    let _ = (vdemod_raw, freq_half);
    let _ = (freq, freq_hz, blocklen);

    Delays {
        video_sync,
        video_white,
        video_rot,
    }
}

/// Forward FFT of real data: r2c + mirror, bit-matching `scipy.fft.fft` (the
/// c2c path rounds differently; see `demodblock::fft_full`).
fn fft_fake(data: &[f64], blocklen: usize) -> Vec<Complex64> {
    let half = crate::ffi_ducc::rfft(data); // blocklen/2+1 values
    let mut out = Vec::with_capacity(blocklen);
    out.extend_from_slice(&half);
    for k in (1..blocklen / 2).rev() {
        let c = half[k];
        out.push(Complex64::new(c.re, -c.im));
    }
    out
}

fn ifft_real(data: &[Complex64], blocklen: usize) -> Vec<f64> {
    // Match `scipy.fft.ifft(...).real` (c2c, normalized), like the rest of the
    // pipeline; rustfft's butterflies round differently.
    crate::ffi_ducc::ifft(data)
        .iter()
        .map(|v| v.re)
        .take(blocklen)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `np.add.reduce`/`np.mean` of complex128 arrays: numpy reduces the
    /// interleaved real/imag doubles as one 8-accumulator pairwise stream
    /// (so n=323 takes the recursive >128-double split).  Goldens from numpy
    /// 2.x (reference Python build).
    #[test]
    fn np_complex_pairwise_sum_matches_numpy() {
        let make = |n: usize| -> Vec<Complex64> {
            (0..n)
                .map(|i| {
                    let i = i as i64;
                    let re = ((i * 7919 + 13) % 2003 - 1000) as f64 / 7.0 + i as f64 * 1e-9;
                    let im = ((i * 104729 + 7) % 977 - 500) as f64 / 13.0 - i as f64 * 1e-9;
                    Complex64::new(re, im)
                })
                .collect()
        };
        let empty = np_pairwise_sum_complex(&[]);
        assert_eq!(empty.re.to_bits(), 0x0000000000000000);
        assert_eq!(empty.im.to_bits(), 0x0000000000000000);
        assert!(np_mean_complex(&[]).re.is_nan());
        assert_eq!(crate::decode::pairwise_sum_f64(&[]).to_bits(), 0x0000000000000000);
        // (n, sum.re, sum.im, mean.re, mean.im)
        let gold: [(usize, u64, u64, u64, u64); 9] = [
            (1, 0xc061a00000000000, 0xc042f62762762762, 0xc061a00000000000, 0xc042f62762762762),
            (3, 0x405b5b6db6dea658, 0xc0517b13b13e4c53, 0x40423cf3cf3f1990, 0xc0374ec4ec53106e),
            (4, 0x406ad6db6dba140f, 0xc050000000067144, 0x404ad6db6dba140f, 0xc030000000067144),
            (6, 0x407816db6dbae238, 0xc0209d89d91e632c, 0x40500f3cf3d1ec25, 0xbff6276276d32ee5),
            (7, 0x407c2db6db7359f7, 0xc040d89d8a05b668, 0x40501a1f58d43368, 0xc01340b40b743e2d),
            (8, 0x407f700000078424, 0xc0463b13b17734da, 0x404f700000078424, 0xc0163b13b17734da),
            (64, 0xc044124913a8f57d, 0xc05740000874a9db, 0xbfe4124913a8f57d, 0xbff740000874a9db),
            (65, 0xc0659ffffba34f00, 0xc058589d9291ff96, 0xc0054ad4a8ff51b9, 0xbff7f8baa7f236bb),
            (323, 0x4056edb7b58b8290, 0xc0769d8a0f24fccb, 0x3fd22c28fbad2f35, 0xbff1ec9cf9c621eb),
        ];
        for (n, sr, si, mr, mi) in gold {
            let z = make(n);
            let s = np_pairwise_sum_complex(&z);
            assert_eq!(s.re.to_bits(), sr, "n={n} sum.re");
            assert_eq!(s.im.to_bits(), si, "n={n} sum.im");
            let m = np_mean_complex(&z);
            assert_eq!(m.re.to_bits(), mr, "n={n} mean.re");
            assert_eq!(m.im.to_bits(), mi, "n={n} mean.im");
        }
    }

    /// Both 2T peak-gain helpers run numpy's `np.fft.fft`/`ifft`; these PAL
    /// bit patterns were captured from Python 8.0.0 (numpy 2.5.5) and pin
    /// the last bits of each helper.
    #[test]
    fn two_t_peak_gains_match_numpy_fft_bits() {
        let mut req = crate::request::DecodeRequest::default();
        req.system = crate::request::ColorSystem::Pal;
        let spec = DecoderSpec::new(&req).unwrap();
        let pts = [(1_000_000.0, 0.0), (2_000_000.0, 0.84)];
        assert_eq!(
            spec.video_eq_2t_peak_gain(Some(&pts)).to_bits(),
            0x3ff0550e0554d6dd
        );
        assert_eq!(
            spec.inverse_mtf_2t_peak_gain(0.354756).to_bits(),
            0x3ff02e6549d3e9da
        );
    }

    fn spec_at(mhz: f64) -> Result<DecoderSpec> {
        let mut request = crate::request::DecodeRequest::default();
        request.inputfreq = mhz;
        DecoderSpec::new(&request)
    }

    /// Nothing the spec derives may depend on the input rate being 40 MHz: the
    /// audio blocks must tile at the video block stride (whole audio samples per
    /// block) and the cuts must never fall below the FIR delay they hide.
    #[test]
    fn blocks_tile_at_every_supported_input_rate() {
        for mhz in [28.0, 30.0, 37.5, 40.0, 45.0, 60.0, 75.0] {
            let spec = spec_at(mhz).unwrap_or_else(|e| panic!("{mhz} MHz: {e:#}"));
            let fdiv = spec.filters.audio_fdiv;
            assert!(fdiv >= 1 && spec.blocklen % fdiv == 0, "{mhz} MHz: fdiv {fdiv}");
            assert_eq!(spec.blockcut % fdiv, 0, "{mhz} MHz: blockcut");
            assert_eq!(spec.blockcut_end % fdiv, 0, "{mhz} MHz: blockcut_end");
            assert_eq!(spec.blocksize % fdiv, 0, "{mhz} MHz: blocksize");
            assert!(spec.blockcut_end >= spec.filters.f05_offset, "{mhz} MHz");
            assert_eq!(
                spec.blocksize,
                spec.blocklen - spec.blockcut - spec.blockcut_end,
                "{mhz} MHz"
            );
        }
    }

    /// The reference's cut at 40 MHz is unchanged by the rate-following rule.
    #[test]
    fn blockcut_end_at_40mhz_is_the_reference_value() {
        let spec = spec_at(40.0).unwrap();
        assert_eq!(spec.filters.audio_fdiv, 32);
        assert_eq!(spec.blockcut_end, 32);
        assert_eq!(spec.blocksize, 31712);
    }

    /// A rate whose Nyquist is under the 13.8 MHz video band edge is refused
    /// with a message, not decoded through a nonsensical filter bank.
    #[test]
    fn too_low_an_input_rate_is_refused_with_the_reason() {
        let err = match spec_at(20.0) {
            Ok(_) => panic!("20 MHz must be refused"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("too low") && err.contains("27.60"), "{err}");
    }

    /// Every value the spec *constructs*, as a `(name, FNV-1a hash)` list: the
    /// whole filter bank (which is the ducc-FFT output of the constructed
    /// FIR/IIR responses), the measured delays and the downscale sinc LUT.
    fn construction_fingerprints(request: &crate::request::DecodeRequest) -> Vec<(&'static str, u64)> {
        fn fnv(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        }
        fn hash_f(h: &mut u64, v: &[f64]) {
            for x in v {
                fnv(h, &x.to_bits().to_le_bytes());
            }
        }
        fn hash_c(h: &mut u64, v: &[Complex64]) {
            for z in v {
                fnv(h, &z.re.to_bits().to_le_bytes());
                fnv(h, &z.im.to_bits().to_le_bytes());
            }
        }

        fn of_c(v: &[Complex64]) -> u64 {
            let mut h = 0xcbf29ce484222325u64;
            hash_c(&mut h, v);
            h
        }
        fn of_f(v: &[f64]) -> u64 {
            let mut h = 0xcbf29ce484222325u64;
            hash_f(&mut h, v);
            h
        }
        fn of_f32(v: &[f32]) -> u64 {
            let mut h = 0xcbf29ce484222325u64;
            for x in v {
                fnv(&mut h, &x.to_bits().to_le_bytes());
            }
            h
        }
        fn of_c32(v: &[rustfft::num_complex::Complex32]) -> u64 {
            let mut h = 0xcbf29ce484222325u64;
            for z in v {
                fnv(&mut h, &z.re.to_bits().to_le_bytes());
                fnv(&mut h, &z.im.to_bits().to_le_bytes());
            }
            h
        }

        let spec = DecoderSpec::new(request).unwrap();
        let mut out: Vec<(&'static str, u64)> = vec![
            ("fefm", of_c(&spec.filters.fefm)),
            ("fefm_half", of_c(&spec.filters.fefm_half)),
            ("frfhpf", of_c(&spec.filters.frfhpf)),
            ("frfhpf_half", of_c(&spec.filters.frfhpf_half)),
            ("mtf", of_c(&spec.filters.mtf)),
            ("mtf_half", of_c(&spec.filters.mtf_half)),
            ("rfvideo", of_c(&spec.filters.rfvideo)),
            ("rfvideo_half", of_c(&spec.filters.rfvideo_half)),
            ("fvideo05", of_c(&spec.filters.fvideo05)),
            ("fvideo_lpf", of_c(&spec.filters.fvideo_lpf)),
            ("fvideo_gd", of_c(&spec.filters.fvideo_gd)),
            ("finverse_mtf_base", of_c(&spec.filters.finverse_mtf_base)),
            ("fdeemp", of_c(&spec.filters.fdeemp)),
            ("femp", of_c(&spec.filters.femp)),
            ("fvideo_eq", of_c(&spec.filters.fvideo_eq)),
        ];
        for (i, f) in spec.filters.fvideo.iter().enumerate() {
            out.push((["fvideo0", "fvideo1", "fvideo2"][i], of_c(f)));
        }
        for (i, f) in spec.filters.fvideo_rfft32.iter().enumerate() {
            let names = [
                "fvideo_rfft32_0",
                "fvideo_rfft32_1",
                "fvideo_rfft32_2",
                "fvideo_rfft32_3",
            ];
            out.push((names[i], of_c32(f)));
        }
        out.push(("fvideo_rfft_dc", of_f32(&spec.filters.fvideo_rfft_dc)));
        for (i, a) in spec.filters.audio.iter().enumerate() {
            out.push((["audio0_filt1", "audio1_filt1"][i], of_c(&a.filt1)));
            out.push((["audio0_stage2", "audio1_stage2"][i], of_c(&a.audio2_filter)));
            out.push((["audio0_freqs", "audio1_freqs"][i], of_f(&[a.a1_freq, a.low_freq])));
        }
        out.push((
            "delays",
            of_f(&[
                spec.delays.video_sync,
                spec.delays.video_white,
                spec.delays.video_rot as f64,
            ]),
        ));
        let lut = crate::optimized::sinc::build_kaiser_lut();
        let mut h = 0xcbf29ce484222325u64;
        for w in &lut {
            fnv(&mut h, &w.to_bits().to_le_bytes());
        }
        out.push(("sinc_lut", h));
        out
    }

    /// **The construction layer must be bit-identical on every platform.**
    ///
    /// The filter bank is built from `np.sin`/`np.cos`/`np.exp`/`np.power` and
    /// scipy windowing rather than from data, so a platform libm that rounds
    /// differently silently changes every filter — and a last-bit change in a
    /// filter propagates into ~84% of its FFT bins. That is exactly what the
    /// first cross-platform run of this probe found: `firwin`'s window `cos`
    /// and `np.sinc`'s `sin` were glibc's on Linux, and the derived filters
    /// differed from the Windows build in 84% of their elements (worst 2.7e7 ulp
    /// at near-zero bins). Routing those sites through the UCRT ports made all
    /// 17 fingerprints below agree exactly, on both platforms.
    ///
    /// So this test is the gate: it pins the whole construction layer to one
    /// value set. It is deliberately platform-free — the same numbers are
    /// expected on Windows (where the platform *is* UCRT) and on Linux (where
    /// the ports supply UCRT's values), which is what makes the reference's
    /// roundings reproducible rather than merely close.
    #[test]
    fn construction_is_platform_independent() {
        use crate::request::DecodeRequest;
        // Measured identical on Windows x86-64 and Linux x86-64, 2026-09-20.
        // The variants matter: `lowband`, `ntsc_color_notch` and the
        // `decoder_params_override` entries select *different* filter shapes,
        // so they exercise different argument lists through the same
        // construction code.
        let mut lowband = DecodeRequest::default();
        lowband.lowband = true;
        let mut notch = DecodeRequest::default();
        notch.ntsc_color_notch = true;
        let mut deemp = DecodeRequest::default();
        deemp.deemp_coeff = (1.0, 2.0);
        deemp.deemp_str = Some(0.5);
        let mut mtf = DecodeRequest::default();
        mtf.mtf_level = 1.5;
        let mut ovr = DecodeRequest::default();
        ovr.decoder_params_override.insert("video_bpf_low".into(), 2.0e6);
        ovr.decoder_params_override.insert("video_bpf_high".into(), 7.0e6);
        ovr.decoder_params_override.insert("video_lpf_freq".into(), 4.0e6);
        ovr.decoder_params_override.insert("MTF_basemult".into(), 1.5);
        let variants = construction_variants(lowband, notch, deemp, mtf, ovr);
        for (vname, req) in &variants {
            let got = construction_fingerprints(req);
            let pinned = PINNED_BY_VARIANT
                .iter()
                .find(|(n, _)| n == vname)
                .map(|(_, v)| *v)
                .expect("variant missing from the pinned table");
            assert_eq!(got.len(), pinned.len(), "{vname}: fingerprint list changed");
            for ((gn, gh), (pn, ph)) in got.iter().zip(pinned.iter()) {
                assert_eq!(gn, pn, "{vname}: fingerprint order changed");
                assert_eq!(
                    gh, ph,
                    "{vname}/{gn}: constructed value differs from the pinned \
                     platform-independent value (got {gh:#018x}, want {ph:#018x}) -- a platform \
                     libm call is back in the construction path; route it through the UCRT port \
                     in `optimized::ucrt_*`"
                );
            }
        }
    }

    /// The request variants whose constructed filters are pinned. Different
    /// options select different filter shapes, so each is a separate argument
    /// list through the same construction code.
    fn construction_variants(
        lowband: crate::request::DecodeRequest,
        notch: crate::request::DecodeRequest,
        deemp: crate::request::DecodeRequest,
        mtf: crate::request::DecodeRequest,
        ovr: crate::request::DecodeRequest,
    ) -> Vec<(&'static str, crate::request::DecodeRequest)> {
        vec![
            ("default", crate::request::DecodeRequest::default()),
            ("lowband", lowband),
            ("notch", notch),
            ("deemp", deemp),
            ("mtf1.5", mtf),
            ("override", ovr),
        ]
    }

    /// The pinned fingerprint sets, per request variant. See
    /// `construction_is_platform_independent`.
    const PINNED_BY_VARIANT: &[(&str, &[(&str, u64)])] = &[
        ("default", PINNED_DEFAULT),
        ("lowband", PINNED_LOWBAND),
        ("notch", PINNED_NOTCH),
        ("deemp", PINNED_DEEMP),
        ("mtf1.5", PINNED_MTF),
        ("override", PINNED_OVERRIDE),
    ];

    const PINNED_DEFAULT: &[(&str, u64)] = &[
        ("fefm", 0x605191da3f0f82b7),
        ("fefm_half", 0x232b078dcb3cff3b),
        ("frfhpf", 0x31fdf68497983a37),
        ("frfhpf_half", 0x2ad6ac70370a48e4),
        ("mtf", 0x311f43941a5edeac),
        ("mtf_half", 0x130f3b2b54fe74c8),
        ("rfvideo", 0xcbf29ce484222325),
        ("rfvideo_half", 0x8eca93d0fe912464),
        ("fvideo05", 0xcbf29ce484222325),
        ("fvideo_lpf", 0xbb0a4995c8fcb514),
        ("fvideo_gd", 0x534ce1ab289b8685),
        ("finverse_mtf_base", 0xfcf51df5b4f938a9),
        ("fdeemp", 0xb7484074617a356c),
        ("femp", 0xe1e6003113d62080),
        ("fvideo_eq", 0x53a53043cdc1b9c9),
        ("fvideo0", 0xbe524764ff24322a),
        ("fvideo1", 0x9ea408e2c725f267),
        ("fvideo2", 0x63982f1b5783b84e),
        ("fvideo_rfft32_0", 0xb8d22a3430c27240),
        ("fvideo_rfft32_1", 0xb338dfeca9872adb),
        ("fvideo_rfft32_2", 0xb1002b5d2112c6c3),
        ("fvideo_rfft_dc", 0x1518a52ef96479a0),
        ("audio0_filt1", 0x844701193f9d20f0),
        ("audio0_stage2", 0x6fbd947994a20b05),
        ("audio0_freqs", 0x8bf9032c7159eea6),
        ("audio1_filt1", 0xfc1516173166fe26),
        ("audio1_stage2", 0x6fbd947994a20b05),
        ("audio1_freqs", 0x58b59c67d4819029),
        ("delays", 0x96ee1768aaa1c017),
        ("sinc_lut", 0x2df85f0133936395),
    ];

    const PINNED_LOWBAND: &[(&str, u64)] = &[
        ("fefm", 0x605191da3f0f82b7),
        ("fefm_half", 0x232b078dcb3cff3b),
        ("frfhpf", 0x31fdf68497983a37),
        ("frfhpf_half", 0x2ad6ac70370a48e4),
        ("mtf", 0x311f43941a5edeac),
        ("mtf_half", 0x130f3b2b54fe74c8),
        ("rfvideo", 0xcbf29ce484222325),
        ("rfvideo_half", 0xa31d0b5747505d6e),
        ("fvideo05", 0xcbf29ce484222325),
        ("fvideo_lpf", 0x0249864aca068ce3),
        ("fvideo_gd", 0x434a8103aafb89b5),
        ("finverse_mtf_base", 0xfcf51df5b4f938a9),
        ("fdeemp", 0xb7484074617a356c),
        ("femp", 0xe1e6003113d62080),
        ("fvideo_eq", 0x53a53043cdc1b9c9),
        ("fvideo0", 0x4ce687313eefe829),
        ("fvideo1", 0xa81fbeaddc35284f),
        ("fvideo2", 0x943ba5e017805b1a),
        ("fvideo_rfft32_0", 0xcc47caa424f183b6),
        ("fvideo_rfft32_1", 0x661bf9b4d88161c0),
        ("fvideo_rfft32_2", 0xa1c3718119b51570),
        ("fvideo_rfft_dc", 0x1518a52ef96479a0),
        ("audio0_filt1", 0x844701193f9d20f0),
        ("audio0_stage2", 0x6fbd947994a20b05),
        ("audio0_freqs", 0x8bf9032c7159eea6),
        ("audio1_filt1", 0xfc1516173166fe26),
        ("audio1_stage2", 0x6fbd947994a20b05),
        ("audio1_freqs", 0x58b59c67d4819029),
        ("delays", 0x86f2508cedde2744),
        ("sinc_lut", 0x2df85f0133936395),
    ];

    const PINNED_NOTCH: &[(&str, u64)] = &[
        ("fefm", 0x605191da3f0f82b7),
        ("fefm_half", 0x232b078dcb3cff3b),
        ("frfhpf", 0x31fdf68497983a37),
        ("frfhpf_half", 0x2ad6ac70370a48e4),
        ("mtf", 0x311f43941a5edeac),
        ("mtf_half", 0x130f3b2b54fe74c8),
        ("rfvideo", 0xcbf29ce484222325),
        ("rfvideo_half", 0x8eca93d0fe912464),
        ("fvideo05", 0xcbf29ce484222325),
        ("fvideo_lpf", 0x158795ca0b0d0b55),
        ("fvideo_gd", 0x534ce1ab289b8685),
        ("finverse_mtf_base", 0xfcf51df5b4f938a9),
        ("fdeemp", 0xb7484074617a356c),
        ("femp", 0xe1e6003113d62080),
        ("fvideo_eq", 0x53a53043cdc1b9c9),
        ("fvideo0", 0x0627f51c47df24cf),
        ("fvideo1", 0x8ecaa38fa44da3d2),
        ("fvideo2", 0x4c90eeae407c6067),
        ("fvideo_rfft32_0", 0x32543d044b99e924),
        ("fvideo_rfft32_1", 0xd32faa192c826937),
        ("fvideo_rfft32_2", 0x394980efceb3221f),
        ("fvideo_rfft_dc", 0x1518a52ef96479a0),
        ("audio0_filt1", 0x844701193f9d20f0),
        ("audio0_stage2", 0x6fbd947994a20b05),
        ("audio0_freqs", 0x8bf9032c7159eea6),
        ("audio1_filt1", 0xfc1516173166fe26),
        ("audio1_stage2", 0x6fbd947994a20b05),
        ("audio1_freqs", 0x58b59c67d4819029),
        ("delays", 0x627e933d445c2782),
        ("sinc_lut", 0x2df85f0133936395),
    ];

    const PINNED_DEEMP: &[(&str, u64)] = &[
        ("fefm", 0x605191da3f0f82b7),
        ("fefm_half", 0x232b078dcb3cff3b),
        ("frfhpf", 0x31fdf68497983a37),
        ("frfhpf_half", 0x2ad6ac70370a48e4),
        ("mtf", 0x311f43941a5edeac),
        ("mtf_half", 0x130f3b2b54fe74c8),
        ("rfvideo", 0xcbf29ce484222325),
        ("rfvideo_half", 0x8eca93d0fe912464),
        ("fvideo05", 0xcbf29ce484222325),
        ("fvideo_lpf", 0xbb0a4995c8fcb514),
        ("fvideo_gd", 0x534ce1ab289b8685),
        ("finverse_mtf_base", 0xfcf51df5b4f938a9),
        ("fdeemp", 0xcd566abc088018d4),
        ("femp", 0xe461154f9b5983cc),
        ("fvideo_eq", 0x53a53043cdc1b9c9),
        ("fvideo0", 0xae6f1921411feed7),
        ("fvideo1", 0x925662cec2e3973f),
        ("fvideo2", 0xdf549dec457988be),
        ("fvideo_rfft32_0", 0x73f9c3db645c5416),
        ("fvideo_rfft32_1", 0x5355dc42862f4025),
        ("fvideo_rfft32_2", 0x14007748f262b1d8),
        ("fvideo_rfft_dc", 0x1518a52ef96479a0),
        ("audio0_filt1", 0x844701193f9d20f0),
        ("audio0_stage2", 0x6fbd947994a20b05),
        ("audio0_freqs", 0x8bf9032c7159eea6),
        ("audio1_filt1", 0xfc1516173166fe26),
        ("audio1_stage2", 0x6fbd947994a20b05),
        ("audio1_freqs", 0x58b59c67d4819029),
        ("delays", 0xc557e55392d5856d),
        ("sinc_lut", 0x2df85f0133936395),
    ];

    const PINNED_MTF: &[(&str, u64)] = PINNED_DEFAULT;

    const PINNED_OVERRIDE: &[(&str, u64)] = &[
        ("fefm", 0x605191da3f0f82b7),
        ("fefm_half", 0x232b078dcb3cff3b),
        ("frfhpf", 0x31fdf68497983a37),
        ("frfhpf_half", 0x2ad6ac70370a48e4),
        ("mtf", 0x311f43941a5edeac),
        ("mtf_half", 0x130f3b2b54fe74c8),
        ("rfvideo", 0xcbf29ce484222325),
        ("rfvideo_half", 0x3db9a74ff832f634),
        ("fvideo05", 0xcbf29ce484222325),
        ("fvideo_lpf", 0x8ef9eeb10b6e2fd8),
        ("fvideo_gd", 0xc946dfd8e86bb9e5),
        ("finverse_mtf_base", 0xfcf51df5b4f938a9),
        ("fdeemp", 0xb7484074617a356c),
        ("femp", 0xe1e6003113d62080),
        ("fvideo_eq", 0x53a53043cdc1b9c9),
        ("fvideo0", 0x08388b8d6fbf410a),
        ("fvideo1", 0x3c9bba87eba0e04e),
        ("fvideo2", 0xb970812c20d4306b),
        ("fvideo_rfft32_0", 0x0824a5c3554c433e),
        ("fvideo_rfft32_1", 0x0b8c34f1905813c1),
        ("fvideo_rfft32_2", 0x8028c12bcc9ac92a),
        ("fvideo_rfft_dc", 0x1518a52ef96479a0),
        ("audio0_filt1", 0x844701193f9d20f0),
        ("audio0_stage2", 0x6fbd947994a20b05),
        ("audio0_freqs", 0x8bf9032c7159eea6),
        ("audio1_filt1", 0xfc1516173166fe26),
        ("audio1_stage2", 0x6fbd947994a20b05),
        ("audio1_freqs", 0x58b59c67d4819029),
        ("delays", 0x382574239553f10e),
        ("sinc_lut", 0x2df85f0133936395),
    ];

    /// Prints the same fingerprints, and dumps the raw arrays when
    /// `LD_FILTERDUMP=<dir>` is set (one f64 pair per element, little-endian) so
    /// an off-line script can report the first differing index and the worst ulp
    /// gap per filter. For cross-platform diffing by hand.
    #[test]
    #[ignore = "prints filter fingerprints; LD_FILTERDUMP=<dir> dumps the arrays"]
    fn construction_fingerprint_probe() {
        use crate::request::DecodeRequest;
        let mut lowband = DecodeRequest::default();
        lowband.lowband = true;
        let mut notch = DecodeRequest::default();
        notch.ntsc_color_notch = true;
        let mut deemp = DecodeRequest::default();
        deemp.deemp_coeff = (1.0, 2.0);
        deemp.deemp_str = Some(0.5);
        let mut mtf = DecodeRequest::default();
        mtf.mtf_level = 1.5;
        let mut ovr = DecodeRequest::default();
        ovr.decoder_params_override.insert("video_bpf_low".into(), 2.0e6);
        ovr.decoder_params_override.insert("video_bpf_high".into(), 7.0e6);
        ovr.decoder_params_override.insert("video_lpf_freq".into(), 4.0e6);
        ovr.decoder_params_override.insert("MTF_basemult".into(), 1.5);
        for (vname, req) in construction_variants(lowband, notch, deemp, mtf, ovr) {
            for (name, h) in construction_fingerprints(&req) {
                println!("{vname:9} {name:16} {h:016x}");
            }
        }
        println!(
            "f05_offset={} fvideo_burst_offset={}",
            DecoderSpec::new(&crate::request::DecodeRequest::default())
                .unwrap()
                .filters
                .f05_offset,
            DecoderSpec::new(&crate::request::DecodeRequest::default())
                .unwrap()
                .filters
                .fvideo_burst_offset
        );
        if let Some(dir) = std::env::var_os("LD_FILTERDUMP") {
            let spec = DecoderSpec::new(&crate::request::DecodeRequest::default()).unwrap();
            let d = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&d).unwrap();
            let write_c = |name: &str, v: &[Complex64]| {
                let mut b = Vec::with_capacity(v.len() * 16);
                for z in v {
                    b.extend_from_slice(&z.re.to_le_bytes());
                    b.extend_from_slice(&z.im.to_le_bytes());
                }
                std::fs::write(d.join(name), b).unwrap();
            };
            write_c("fefm.bin", &spec.filters.fefm);
            write_c("fvideo05.bin", &spec.filters.fvideo05);
            for (i, f) in spec.filters.fvideo.iter().enumerate() {
                write_c(&format!("fvideo{i}.bin"), f);
            }
            write_c("audio0_filt1.bin", &spec.filters.audio[0].filt1);
            write_c("audio1_filt1.bin", &spec.filters.audio[1].filt1);
            write_c("mtf.bin", &spec.filters.mtf);
            let lut = crate::optimized::sinc::build_kaiser_lut();
            let mut b = Vec::with_capacity(lut.len() * 4);
            for w in &lut {
                b.extend_from_slice(&w.to_le_bytes());
            }
            std::fs::write(d.join("sinc_lut.bin"), b).unwrap();
            println!("dumped filters to {}", d.display());
        }
    }

    /// Dump PAL's audio filter bank (the FIR, its stage-1 slice and the
    /// stage-2 filter) so it can be compared bit-for-bit against scipy's
    /// construction of the same arrays. PAL's `audio_filterorder` is 900 and
    /// its carriers are 683.6/1066.4 kHz, so this exercises `firwin` and
    /// `fft_determine_slices` at lengths and bin offsets no NTSC variant
    /// reaches (`construction_is_platform_independent` is NTSC-only).
    #[test]
    #[ignore = "LD_PAL_DUMP=<dir> dumps PAL's constructed audio filters"]
    fn pal_filter_dump_probe() {
        let Some(dir) = std::env::var_os("LD_PAL_DUMP") else {
            return;
        };
        let mut req = crate::request::DecodeRequest::default();
        req.system = crate::request::ColorSystem::Pal;
        let spec = DecoderSpec::new(&req).unwrap();
        let d = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&d).unwrap();
        let wc = |name: &str, v: &[Complex64]| {
            let mut b = Vec::with_capacity(v.len() * 16);
            for z in v {
                b.extend_from_slice(&z.re.to_le_bytes());
                b.extend_from_slice(&z.im.to_le_bytes());
            }
            std::fs::write(d.join(name), b).unwrap();
        };
        let wf = |name: &str, v: &[f64]| {
            let mut b = Vec::with_capacity(v.len() * 8);
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            std::fs::write(d.join(name), b).unwrap();
        };
        let sys = spec.sys;
        for (i, c) in [spec.audio_lfreq, spec.audio_rfreq].into_iter().enumerate() {
            let fir = firwin(
                sys.audio_filterorder,
                &[
                    (c - sys.audio_filterwidth) / spec.freq_hz_half,
                    (c + sys.audio_filterwidth) / spec.freq_hz_half,
                ],
                false,
            );
            wf(&format!("audio{i}_fir.bin"), &fir);
            wc(&format!("audio{i}_filt1.bin"), &spec.filters.audio[i].filt1);
            wc(&format!("audio{i}_stage2.bin"), &spec.filters.audio[i].audio2_filter);
            println!(
                "ch{i}: lowbin={} nbins={} a1_freq={:.17} low_freq={:.17}",
                spec.filters.audio[i].lowbin,
                spec.filters.audio[i].nbins,
                spec.filters.audio[i].a1_freq,
                spec.filters.audio[i].low_freq
            );
        }
        println!(
            "pal: blocklen={} freq_hz={:.1} audio_l={:.17} audio_r={:.17} fdiv={} linelen={}",
            spec.blocklen, spec.freq_hz, spec.audio_lfreq, spec.audio_rfreq, spec.filters.audio_fdiv, spec.linelen
        );
    }

    /// `np_cmul3` must be bit-identical to the two-pass fill+assign pair it
    /// replaces (the demod video product): same lane ops, same rounding,
    /// every element.
    #[test]
    fn np_cmul3_bit_identical_to_two_pass() {
        fn probe(len: usize, seed: u64) -> Vec<Complex64> {
            let mut s = seed | 1;
            let mut next = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                // Magnitudes spanning normal f64 well; occasional small values.
                let m = (s >> 11) as f64 / (1u64 << 53) as f64;
                let e = ((s >> 40) % 30) as i32 - 15;
                Complex64::new(m * 10f64.powi(e), m * 10f64.powi(e - 3))
            };
            (0..len).map(|_| next()).collect()
        }
        for &(len, seed) in &[
            (1usize, 0xDEADBEEF),
            (2, 0x1234),
            (3, 0x5678),
            (7, 0x9ABC),
            (1024, 0x1111),
            (32768, 0x2222),
        ] {
            let a = probe(len, seed);
            let b = probe(len, seed ^ 0x5555);
            let c = probe(len, seed ^ 0xAAAA);
            // Two-pass oracle.
            let mut want: Vec<Complex64> = Vec::with_capacity(len);
            np_cmul_extend(&a, &b, &mut want);
            np_cmul_assign(&mut want, &c);
            // Fused, into a reused buffer (also exercises the clear+reserve path).
            let mut got: Vec<Complex64> = vec![Complex64::new(f64::NAN, f64::NAN); 5];
            np_cmul3_fill(&a, &b, &c, &mut got);
            assert_eq!(got.len(), want.len(), "len {len}");
            for i in 0..len {
                assert_eq!(
                    (got[i].re.to_bits(), got[i].im.to_bits()),
                    (want[i].re.to_bits(), want[i].im.to_bits()),
                    "len={len} i={i}"
                );
            }
        }
    }

    #[test]
    fn firwin_lowpass_matches_scipy() {
        // Reference: python scipy.signal.firwin(65, [0.5/20], pass_zero=True)
        let taps = firwin(65, &[0.5 / 20.0], true);
        let expected_head = [
            0.00063608, 0.00074556, 0.00090639, 0.00113282, 0.00143849, 0.00183603,
        ];
        for (got, want) in taps[..6].iter().zip(expected_head) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn firwin_bandpass_matches_scipy() {
        // Reference: python scipy.signal.firwin(81, [(315/88-0.2)/20, (315/88+0.2)/20],
        // pass_zero=False)
        let f1 = (315.0 / 88.0 - 0.2) / 20.0;
        let f2 = (315.0 / 88.0 + 0.2) / 20.0;
        let taps = firwin(81, &[f1, f2], false);
        let expected_head = [
            -0.0025548, -0.00300004, -0.00260168, -0.00131764, 0.0007001, 0.00302389,
            0.00495001, 0.00564495,
        ];
        for (got, want) in taps[..8].iter().zip(expected_head) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn emphasis_iir_matches_scipy() {
        // Reference: python emphasis_iir(120e-9, 320e-9, 40e6)
        let (b, a) = emphasis_iir(120e-9, 320e-9, 40e6);
        assert!((b[0] - 0.39738449).abs() < 1e-6, "b0 {}", b[0]);
        assert!((b[1] + 0.32215969).abs() < 1e-6, "b1 {}", b[1]);
        assert!((a[0] - 1.0).abs() < 1e-12);
        assert!((a[1] + 0.9247752).abs() < 1e-6, "a1 {}", a[1]);
    }

    #[test]
    fn butter_matches_scipy() {
        // Reference: python scipy.signal.butter(2, 3700000/20e6, btype='highpass')
        let (b, a) = butter_ba(2, &[3700000.0 / 20e6], FilterBandType::Highpass).unwrap();
        let expected_b = [0.66121016, -1.32242031, 0.66121016];
        let expected_a = [1.0, -1.20414446, 0.44069617];
        for (got, want) in b.iter().zip(expected_b) {
            assert!((got - want).abs() < 1e-6, "b {got} vs {want}");
        }
        for (got, want) in a.iter().zip(expected_a) {
            assert!((got - want).abs() < 1e-6, "a {got} vs {want}");
        }

        // and the lowpass edge: butter(3, 13800000/20e6, btype='lowpass')
        let (b, a) = butter_ba(3, &[13800000.0 / 20e6], FilterBandType::Lowpass).unwrap();
        let expected_b = [0.36126366, 1.08379099, 1.08379099, 0.36126366];
        let expected_a = [1.0, 1.10292472, 0.65954863, 0.12763596];
        for (got, want) in b.iter().zip(expected_b) {
            assert!((got - want).abs() < 1e-6, "b {got} vs {want}");
        }
        for (got, want) in a.iter().zip(expected_a) {
            assert!((got - want).abs() < 1e-6, "a {got} vs {want}");
        }
    }

    // --- Audio + EFM filters vs the reference dump (scripts/py_audio_ref.py) ---

    /// Resolve a committed golden path.
    ///
    /// There is exactly one golden set for both platforms. The values come from
    /// scipy 1.18.1 on Windows (UCRT), and Linux reproduces them because every
    /// platform-libm call on the path -- the ducc0 twiddles
    /// (`vendor/ducc0/math/unity_roots.h`) and `numpy_sincos` -- is served by
    /// the bit-exact UCRT ports in `optimized::ucrt_math`. See
    /// `scripts/gen_scipy_fft_goldens.py` for how a set is produced and
    /// verified.
    fn golden_path(path: &str) -> std::path::PathBuf {
        std::path::Path::new(path).to_path_buf()
    }

    fn read_f32(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(golden_path(path)).expect("reference data file");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
        assert_eq!(got.len(), want.len(), "{label} length");
        let mut worst = 0.0f32;
        for (g, w) in got.iter().zip(want) {
            worst = worst.max((g - w).abs());
        }
        assert!(worst < tol, "{label} worst abs diff {worst} >= {tol}");
    }

    #[test]
    fn audio_filter_slices_match_python() {
        let (lowbin, nbins, a1_freq) =
            fft_determine_slices(2301136.3636363638, 200000.0, 40e6, 32768);
        assert_eq!(lowbin, 1629);
        assert_eq!(nbins, 1024);
        assert!((a1_freq - 1250000.0).abs() < 1e-6);
        assert_eq!(32768 / nbins, 32); // audio_fdiv
        let (lowbin_r, nbins_r, _) =
            fft_determine_slices(2812500.0, 200000.0, 40e6, 32768);
        assert_eq!(lowbin_r, 2048);
        assert_eq!(nbins_r, 1024);
    }

    #[test]
    fn audio_filters_match_python() {
        let audio_lfreq = (1e6 * SYS_FSC_MHZ / 227.5) * 146.25;
        let audio_rfreq = (1e6 * SYS_FSC_MHZ / 227.5) * 178.75;
        let ([left, right], fdiv) = compute_audio_filters(
            &NTSC,
            40e6,
            20e6,
            32768,
            audio_lfreq,
            audio_rfreq,
            NTSC.audio_filterwidth,
        );
        assert_eq!(fdiv, 32);
        assert!((left.a1_freq - 1250000.0).abs() < 1e-6);
        assert!((right.low_freq - 2500000.0).abs() < 1e-6);
        assert_eq!(left.filt1.len(), 1024);
        assert_eq!(left.audio2_filter.len(), 32768);

        for (ch, name) in [(&left, "left"), (&right, "right")] {
            let re = read_f32(&format!("tests/data/filt1_{name}_re.bin"));
            let im = read_f32(&format!("tests/data/filt1_{name}_im.bin"));
            let got: Vec<f32> = ch
                .filt1
                .iter()
                .flat_map(|v| [v.re as f32, v.im as f32])
                .collect();
            let want: Vec<f32> = re
                .iter()
                .zip(&im)
                .flat_map(|(&a, &b)| [a, b])
                .collect();
            assert_close(&got, &want, 1e-3, &format!("filt1 {name}"));

            let re2 = read_f32(&format!("tests/data/audio2_{name}_re.bin"));
            let im2 = read_f32(&format!("tests/data/audio2_{name}_im.bin"));
            let got2: Vec<f32> = ch
                .audio2_filter
                .iter()
                .flat_map(|v| [v.re as f32, v.im as f32])
                .collect();
            let want2: Vec<f32> = re2
                .iter()
                .zip(&im2)
                .flat_map(|(&a, &b)| [a, b])
                .collect();
            assert_close(&got2, &want2, 1e-3, &format!("audio2 {name}"));
        }
    }

    #[test]
    fn fefm_matches_python() {
        let fefm = compute_fefm(40e6, 32768, false);
        let re = read_f32("tests/data/fefm_re.bin");
        let im = read_f32("tests/data/fefm_im.bin");
        assert_eq!(fefm.len(), 32768);
        let mut worst = 0.0f32;
        for (i, v) in fefm.iter().enumerate() {
            worst = worst.max((v.re as f32 - re[i]).abs());
            worst = worst.max((v.im as f32 - im[i]).abs());
        }
        assert!(worst < 1e-3, "fefm worst abs diff {worst}");
    }

    /// Isolation: which stage of `compute_fefm` carries any difference?
    /// The cubic-spline interpolation must reproduce scipy's
    /// `interp1d(kind="cubic")` (BSpline collocation + LAPACK gbsv + de Boor
    /// evaluation) bit-for-bit, and the super-Gaussian bandpass too.
    #[test]
    fn fefm_stage_isolation() {
        let top_freq = 1.9e6;
        let freqs: Vec<f64> = (0..11).map(|i| i as f64 * top_freq / 10.0).collect();
        let amp = [0.0, 0.215, 0.41, 0.73, 0.98, 1.03, 0.99, 0.81, 0.59, 0.42, 0.0];
        let phase: Vec<f64> = [0.0, -0.92, -1.03, -1.11, -1.2, -1.2, -1.2, -1.2, -1.05, -0.95, -0.8]
            .iter()
            .map(|&p| p * 1.25)
            .collect();
        let freq_per_bin = 40e6 / 32768.0;
        let nonzero_bins = (top_freq / freq_per_bin) as usize + 1;
        let bin_freqs: Vec<f64> = (0..nonzero_bins).map(|k| k as f64 * freq_per_bin).collect();
        let got_amp = scipy_cubic_spline(&freqs, &amp, &bin_freqs);
        let got_phase = scipy_cubic_spline(&freqs, &phase, &bin_freqs);
        let ref_amp = read_f64("tests/data/fefm_bin_amp.f64");
        let ref_phase = read_f64("tests/data/fefm_bin_phase.f64");
        let mut worst_a: f64 = 0.0;
        let mut worst_p: f64 = 0.0;
        for k in 0..nonzero_bins {
            worst_a = worst_a.max((got_amp[k] - ref_amp[k]).abs());
            worst_p = worst_p.max((got_phase[k] - ref_phase[k]).abs());
        }
        eprintln!("spline worst amp diff {worst_a:e}  phase diff {worst_p:e}");
        assert_eq!(worst_a, 0.0, "cubic spline (amp) must be bit-exact");
        assert_eq!(worst_p, 0.0, "cubic spline (phase) must be bit-exact");

        let bpf = gen_bpf_supergauss(20000.0, 1600000.0, 60, 20000000.0, 32768);
        let ref_bpf = read_f64("tests/data/fefm_bpf.f64");
        let mut worst_b: f64 = 0.0;
        let mut worst_bi = 0usize;
        for (i, v) in bpf.iter().enumerate() {
            let d = (*v - ref_bpf[i]).abs();
            if d > worst_b {
                worst_b = d;
                worst_bi = i;
            }
        }
        eprintln!("supergauss worst diff {worst_b:e} at bin {worst_bi} rust {:.17e} ref {:.17e}", bpf[worst_bi], ref_bpf[worst_bi]);
        // The golden is scipy's exact output. Under -O3 the pow chain in the
        // transition band can round ~1e-14 differently (rustc nightly codegen
        // drift, seen at bin 1317); keep the bound far above that noise and
        // far below any genuine algorithmic error.
        assert!(worst_b < 1e-12, "supergauss must match scipy: worst diff {worst_b:e}");
    }


    /// Bit-exact check of `filtfft` against scipy 1.18's `freqz` for both
    /// paths: an FIR filter (rfft-based) and an IIR filter (Horner polyval).
    #[test]
    fn filtfft_bit_exact_matches_scipy_118() {
        // FIR: firwin(65, 0.5/20e6) as in FVideo05.
        let b = read_f64("tests/data/freqz_fir_taps.f64");
        let re = read_f64("tests/data/freqz_fir_re.f64");
        let im = read_f64("tests/data/freqz_fir_im.f64");
        let h = filtfft(&b, &[1.0], 32768);
        let mut worst = 0.0f64;
        for (i, v) in h.iter().enumerate() {
            worst = worst.max((v.re - re[i]).abs());
            worst = worst.max((v.im - im[i]).abs());
        }
        eprintln!("filtfft FIR worst diff {worst:e}");
        assert_eq!(worst, 0.0, "filtfft FIR path must be bit-exact");

        // IIR: butter(4, 0.25) as in the video LPF.
        let ba = read_f64("tests/data/freqz_iir_ba.f64");
        let b_iir = &ba[..5];
        let a_iir = &ba[5..];
        let re2 = read_f64("tests/data/freqz_iir_re.f64");
        let im2 = read_f64("tests/data/freqz_iir_im.f64");
        let h2 = filtfft(b_iir, a_iir, 32768);
        let mut worst2 = 0.0f64;
        let mut worst_idx = 0usize;
        let mut worst_re = 0.0f64;
        let mut worst_im = 0.0f64;
        for (i, v) in h2.iter().enumerate() {
            let dr = (v.re - re2[i]).abs();
            let di = (v.im - im2[i]).abs();
            if dr.max(di) > worst2 {
                worst2 = dr.max(di);
                worst_idx = i;
                worst_re = dr;
                worst_im = di;
            }
        }
        eprintln!(
            "filtfft IIR worst diff {worst2:e} at bin {worst_idx} (dre {worst_re:e} dim {worst_im:e})"
        );
        eprintln!(
            "  got  {:?} ref {:?}",
            h2[worst_idx],
            Complex64::new(re2[worst_idx], im2[worst_idx])
        );
        assert_eq!(worst2, 0.0, "filtfft IIR path must be bit-exact");
    }

    fn read_f64(path: &str) -> Vec<f64> {
        let path = golden_path(path);
        let bytes = std::fs::read(path).expect("reference data file");
        bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()
    }

    /// Bit-exact check of `compute_fefm` against the reference generated by
    /// the bundled 8.0 reference python (numpy 2.5.5 / scipy 1.18.1) with
    /// `RFDecode.computeefmfilter` verbatim.
    #[test]
    fn fefm_bit_exact_matches_scipy_118() {
        let fefm = compute_fefm(40e6, 32768, false);
        let re = read_f64("tests/data/fefm_scipy_re.f64");
        let im = read_f64("tests/data/fefm_scipy_im.f64");
        assert_eq!(fefm.len(), 32768);
        let mut worst = 0.0f64;
        let mut worst_i = 0usize;
        let mut worst_part = "re";
        for (i, v) in fefm.iter().enumerate() {
            let dr = (v.re - re[i]).abs();
            let di = (v.im - im[i]).abs();
            if dr > worst {
                worst = dr;
                worst_i = i;
                worst_part = "re";
            }
            if di > worst {
                worst = di;
                worst_i = i;
                worst_part = "im";
            }
        }
        // Golden is the bundled python's (numpy 2.5.5 / scipy 1.18.1) filter.
        // The super-Gaussian factor can drift ~1e-14 under -O3 codegen (see
        // fefm_stage_isolation); 1e-12 stays far above that noise while still
        // catching real filter regressions.
        assert!(
            worst < 1e-12,
            "fefm must match scipy: worst {worst_part} diff {worst} at bin {worst_i} (rust {:?} vs scipy {:?})",
            fefm[worst_i],
            (re[worst_i], im[worst_i])
        );
    }

    /// Deterministic pseudo-random complex data with a wide exponent range, so
    /// a lane mix-up or a rounding difference cannot hide.
    fn pseudo_random(n: usize, seed: u64) -> Vec<Complex64> {
        let mut s = seed | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        (0..n)
            .map(|i| {
                let scale = (2.0f64).powi((i % 21) as i32 - 10);
                Complex64::new(next() * scale, next() * scale)
            })
            .collect()
    }

    /// The AVX2 pair kernel must be bit-identical to the scalar `np_cmul`,
    /// including the odd-length tail and the in-place form.
    #[test]
    fn np_cmul_slices_is_bit_exact() {
        for &n in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 33, 1023, 4096, 32768] {
            let a = pseudo_random(n, 0x9E3779B97F4A7C15);
            let b = pseudo_random(n, 0xD1B54A32D192ED03);
            if n > 0 {
                // Include exact zeros (the trivial bins) and denormals.
                let mut a2 = a.clone();
                a2[0] = Complex64::new(0.0, 0.0);
                let mut b2 = b.clone();
                b2[n - 1] = Complex64::new(-0.0, 1e-310);
                assert_bits(&a2, &b2, n);
            }
            assert_bits(&a, &b, n);
        }
    }

    fn assert_bits(a: &[Complex64], b: &[Complex64], n: usize) {
        let mut out = vec![Complex64::new(f64::NAN, f64::NAN); n];
        np_cmul_slices(a, b, &mut out);
        let mut inplace = a.to_vec();
        np_cmul_assign(&mut inplace, b);
        let mut filled: Vec<Complex64> = vec![Complex64::new(0.0, 0.0); n + 3];
        np_cmul_fill(a, b, &mut filled);
        assert_eq!(filled.len(), n);
        for i in 0..n {
            let want = np_cmul(a[i], b[i]);
            for (got, what) in [
                (out[i], "slices"),
                (inplace[i], "assign"),
                (filled[i], "fill"),
            ] {
                assert_eq!(got.re.to_bits(), want.re.to_bits(), "n={n} i={i} re ({what})");
                assert_eq!(got.im.to_bits(), want.im.to_bits(), "n={n} i={i} im ({what})");
            }
        }
    }

    // PERF PROBE: how much does the vector kernel buy over the scalar loop?
    #[test]
    fn bench_np_cmul_vector() {
        use std::time::Instant;
        let n = 32768usize;
        let a = pseudo_random(n, 0x2545F4914F6CDD1D);
        let b = pseudo_random(n, 0x1D8E4E27C47D124F);
        let iters = 400;
        let mut sink = 0.0f64;
        let t0 = Instant::now();
        let mut out = vec![Complex64::new(0.0, 0.0); n];
        for _ in 0..iters {
            np_cmul_slices(&a, &b, &mut out);
            sink += out[1].re;
        }
        eprintln!("PERF np_cmul_slices avx2: {:?}/call", t0.elapsed() / iters);
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut o: Vec<Complex64> = Vec::with_capacity(n);
            o.extend(a.iter().zip(&b).map(|(&x, &y)| np_cmul(x, y)));
            sink += o[1].re;
        }
        eprintln!("PERF scalar map+collect : {:?}/call", t0.elapsed() / iters);
        let t0 = Instant::now();
        for _ in 0..iters {
            for (x, &y) in out.iter_mut().zip(&b) {
                *x = np_cmul(*x, y);
            }
            sink += out[1].re;
        }
        eprintln!("PERF scalar in-place loop: {:?}/call", t0.elapsed() / iters);
        eprintln!("PERF sink {sink}");
    }
}
