//! AC3-RF QPSK demodulation for LaserDisc — port of `lddecode/ac3rf.py`.
//!
//! On AC3 discs the analog right audio channel is replaced by a QPSK signal at
//! 2.88 MHz carrying Dolby Digital data at 288 kbaud. This module demodulates
//! the RF signal to a stream of raw differential QPSK symbols (one byte per
//! symbol, values 0-3). Framing, Reed-Solomon and AC3 frame assembly happen
//! downstream.
//!
//! The input signal (float32, at the raw capture sample rate) is decimated by
//! half-band stages to at least 7 MHz, mixed down with a 2.88 MHz carrier,
//! decimated further to at least 5 samples per symbol, matched filtered
//! (root-raised cosine) and reclocked by a DPLL. All filter and timing state
//! is carried across calls, so input blocks may have any length.
//!
//! Numerics: the reference's numba `_fir_decimate` is compiled with
//! `fastmath=True`, which makes LLVM vectorize the tap loop (4 lanes, 4-way
//! unrolled main loop) and contract the multiply-adds into FMA. The
//! accumulation order below reproduces that generated code exactly (verified
//! bit-for-bit against the reference on the filter lengths used here); the
//! DPLL itself uses plain non-contracted float32 multiply-add.

use crate::decode::pairwise_sum_f64;
use crate::spec::{numpy_cos, numpy_exp, numpy_sin};

pub(crate) const SYMBOL_RATE: f64 = 288e3;
pub(crate) const CARRIER_FREQ: f64 = 2.88e6;

/// Kaiser beta for ~80 dB stopband attenuation: beta = 0.1102 * (A_dB - 8.7)
const KAISER_BETA_80DB: f64 = 7.857;

/// DPLL counter is `_DPLL_COUNTER_BITS` wide; it wraps once per symbol.
const DPLL_COUNTER_BITS: u32 = 10;
const DPLL_ERROR_SUM_BITS: u32 = 15;

/// Phase accumulator width for the mixer NCO.
const PHASE_ACCUM_BITS: u32 = 14;

// ---------------------------------------------------------------------------
// Cephes I0 (as used by NumPy's `np.i0`, which `np.kaiser` calls)
// ---------------------------------------------------------------------------

/// Chebyshev coefficients for exp(-x) I0(x) on [0, 8].
const I0_A: [f64; 30] = [
    -4.41534164647933937950E-18,
    3.33079451882223809783E-17,
    -2.43127984654795469359E-16,
    1.71539128555513303061E-15,
    -1.16853328779934516808E-14,
    7.67618549860493561688E-14,
    -4.85644678311192946090E-13,
    2.95505266312963983461E-12,
    -1.72682629144155570723E-11,
    9.67580903537323691224E-11,
    -5.18979560163526290666E-10,
    2.65982372468238665035E-9,
    -1.30002500998624804212E-8,
    6.04699502254191894932E-8,
    -2.67079385394061173391E-7,
    1.11738753912010371815E-6,
    -4.41673835845875056359E-6,
    1.64484480707288970893E-5,
    -5.75419501008210370398E-5,
    1.88502885095841655729E-4,
    -5.76375574538582365885E-4,
    1.63947561694133579842E-3,
    -4.32430999505057594430E-3,
    1.05464603945949983183E-2,
    -2.37374148058994688156E-2,
    4.93052842396707084878E-2,
    -9.49010970480476444210E-2,
    1.71620901522208775349E-1,
    -3.04682672343198398683E-1,
    6.76795274409476084995E-1,
];

/// Chebyshev coefficients for exp(-x) sqrt(x) I0(x) on [8, infinity).
const I0_B: [f64; 25] = [
    -7.23318048787475395456E-18,
    -4.83050448594418207126E-18,
    4.46562142029675999901E-17,
    3.46122286769746109310E-17,
    -2.82762398051658348494E-16,
    -3.42548561967721913462E-16,
    1.77256013305652638360E-15,
    3.81168066935262242075E-15,
    -9.55484669882830764870E-15,
    -4.15056934728722208663E-14,
    1.54008621752140982691E-14,
    3.85277838274214270114E-13,
    7.18012445138366623367E-13,
    -1.79417853150680611778E-12,
    -1.32158118404477131188E-11,
    -3.14991652796324136454E-11,
    1.18891471078464383424E-11,
    4.94060238822496958910E-10,
    3.39623202570838634515E-9,
    2.26666899049817806459E-8,
    2.04891858946906374183E-7,
    2.89137052083475648297E-6,
    6.88975834691682398426E-5,
    3.36911647825569408990E-3,
    8.04490411014108831608E-1,
];

/// Cephes `chbevl`: Clenshaw evaluation of a Chebyshev series.
fn chbevl(x: f64, array: &[f64]) -> f64 {
    let mut b0 = array[0];
    let mut b1 = 0.0f64;
    let mut b2 = 0.0f64;
    for &c in &array[1..] {
        b2 = b1;
        b1 = b0;
        b0 = (x * b1 - b2) + c;
    }
    0.5 * (b0 - b2)
}

/// NumPy `np.i0` (Cephes) for the scalar arguments `np.kaiser` passes.
fn np_i0(mut x: f64) -> f64 {
    if x < 0.0 {
        x = -x;
    }
    if x <= 8.0 {
        let y = (x / 2.0) - 2.0;
        return numpy_exp(x) * chbevl(y, &I0_A);
    }
    if x > 7.09782712893383996732E2 {
        let e = numpy_exp(x / 2.0);
        return e * chbevl(32.0 / x - 2.0, &I0_B) / x.sqrt() * e;
    }
    numpy_exp(x) * chbevl(32.0 / x - 2.0, &I0_B) / x.sqrt()
}

/// NumPy `np.kaiser(ntaps, beta)`.
fn np_kaiser(ntaps: usize, beta: f64) -> Vec<f64> {
    if ntaps == 1 {
        return vec![1.0];
    }
    let m = ntaps as f64;
    let alpha = (m - 1.0) / 2.0;
    let denom = np_i0(beta);
    (0..ntaps)
        .map(|i| {
            let t = (i as f64 - alpha) / alpha;
            let v = beta * (1.0 - t * t).sqrt();
            np_i0(v) / denom
        })
        .collect()
}

/// Kaiser-windowed half-band lowpass FIR with cutoff Fs/4
/// (`ac3rf.halfband_kaiser`). `ntaps` must be 4k+3.
fn halfband_kaiser(ntaps: usize, beta: f64) -> Vec<f64> {
    assert!(
        ntaps % 4 == 3,
        "half-band length must be 4k+3"
    );
    let mid = (ntaps - 1) / 2;
    let mut h = vec![0.0f64; ntaps];
    for (i, slot) in h.iter_mut().enumerate() {
        let n = i as isize - mid as isize;
        if n == 0 {
            *slot = 0.5;
        } else if n % 2 == 0 {
            *slot = 0.0;
        } else {
            let nf = n as f64;
            *slot = numpy_sin(nf * std::f64::consts::PI / 2.0)
                / (nf * std::f64::consts::PI);
        }
    }
    let w = np_kaiser(ntaps, beta);
    h.iter().zip(w.iter()).map(|(a, b)| a * b).collect()
}

/// Root-raised cosine FIR, normalized to unit energy
/// (`ac3rf.rrc_filter`). `samples_per_symbol` need not be an integer.
fn rrc_filter(ntaps_in: usize, samples_per_symbol: f64, beta: f64) -> Vec<f64> {
    let mut ntaps = ntaps_in;
    if ntaps % 2 == 0 {
        ntaps += 1;
    }
    let t_span = samples_per_symbol;
    let half = (ntaps / 2) as i64;
    let pi = std::f64::consts::PI;
    let mut h = vec![0.0f64; ntaps];
    for (i, slot) in h.iter_mut().enumerate() {
        let ti_int = i as i64 - half;
        let ti = ti_int as f64;
        if ti_int == 0 {
            *slot = 1.0 / t_span * (1.0 + beta * (4.0 / pi - 1.0));
        } else {
            let arg = (4.0 * beta * ti) / t_span;
            if (arg.abs() - 1.0).abs() < 1e-10 {
                *slot = beta / (t_span * 2.0f64.sqrt())
                    * ((1.0 + 2.0 / pi) * numpy_sin(pi / (4.0 * beta))
                        + (1.0 - 2.0 / pi) * numpy_cos(pi / (4.0 * beta)));
            } else {
                let p = (pi * ti) / t_span;
                *slot = ((1.0 / t_span)
                    * (numpy_sin(p * (1.0 - beta))
                        + arg * numpy_cos(p * (1.0 + beta))))
                    / (p * (1.0 - arg * arg));
            }
        }
    }
    let sq: Vec<f64> = h.iter().map(|&v| v * v).collect();
    let norm = pairwise_sum_f64(&sq).sqrt();
    h.iter().map(|&v| v / norm).collect()
}

// ---------------------------------------------------------------------------
// FIR decimator
// ---------------------------------------------------------------------------

/// Streaming FIR filter + decimator (`ac3rf._FirDecimStage`).
///
/// The summation order replicates numba's `_fir_decimate` as compiled by
/// LLVM with `fastmath=True` on the reference build: the tap loop is
/// vectorized 4-wide (and 4x unrolled when at least 16 taps remain after the
/// first), with f32 FMA for every `acc += tap * x` step and a fixed
/// reduction tree.
struct FirDecimStage {
    tap_values: Vec<f32>,
    tap_offsets: Vec<usize>,
    ntaps: usize,
    decimation: usize,
    history: Vec<f32>,
    phase: usize,
}

impl FirDecimStage {
    fn new(taps: &[f64], decimation: usize) -> Self {
        let taps32: Vec<f32> = taps.iter().map(|&v| v as f32).collect();
        let mut tap_values = Vec::new();
        let mut tap_offsets = Vec::new();
        for (i, &v) in taps32.iter().enumerate() {
            if v != 0.0 {
                tap_values.push(v);
                tap_offsets.push(i);
            }
        }
        let ntaps = taps32.len();
        Self {
            tap_values,
            tap_offsets,
            ntaps,
            decimation,
            history: vec![0.0f32; ntaps - 1],
            phase: (ntaps - 1) % decimation,
        }
    }

    fn process(&mut self, data: &[f32]) -> Vec<f32> {
        let n = data.len();
        let ntaps = self.ntaps;
        let mut x = Vec::with_capacity(n + ntaps - 1);
        x.extend_from_slice(&self.history);
        x.extend_from_slice(data);

        let n_out = (n + (self.decimation - 1 - self.phase)) / self.decimation;
        let mut out = Vec::with_capacity(n_out);
        let k_count = self.tap_values.len();
        let tail = k_count - 1; // taps after the first
        for j in 0..n_out {
            let base = self.phase + j * self.decimation + ntaps - 1;
            let tv = &self.tap_values;
            let to = &self.tap_offsets;
            let mut acc = tv[0] * x[base - to[0]];
            if tail >= 4 {
                let mut vec_start = 0usize;
                if tail >= 16 {
                    let nvec = tail & !15;
                    let mut v0 = [acc, 0.0f32, 0.0f32, 0.0f32];
                    let mut v1 = [0.0f32; 4];
                    let mut v2 = [0.0f32; 4];
                    let mut v3 = [0.0f32; 4];
                    let mut k0 = 1usize;
                    while k0 < 1 + nvec {
                        for l in 0..4 {
                            let k = k0 + l;
                            v0[l] = tv[k].mul_add(x[base - to[k]], v0[l]);
                            v1[l] = tv[k + 4].mul_add(x[base - to[k + 4]], v1[l]);
                            v2[l] = tv[k + 8].mul_add(x[base - to[k + 8]], v2[l]);
                            v3[l] = tv[k + 12].mul_add(x[base - to[k + 12]], v3[l]);
                        }
                        k0 += 16;
                    }
                    let s = [
                        (v0[0] + v1[0]) + (v2[0] + v3[0]),
                        (v0[1] + v1[1]) + (v2[1] + v3[1]),
                        (v0[2] + v1[2]) + (v2[2] + v3[2]),
                        (v0[3] + v1[3]) + (v2[3] + v3[3]),
                    ];
                    acc = 0.0f32 + ((s[0] + s[2]) + (s[1] + s[3]));
                    vec_start = nvec;
                }
                let nvec73 = tail & !3;
                if nvec73 > vec_start {
                    let mut v = [acc, 0.0f32, 0.0f32, 0.0f32];
                    let mut kk = 1 + vec_start;
                    while kk < 1 + nvec73 {
                        for l in 0..4 {
                            let k = kk + l;
                            v[l] = tv[k].mul_add(x[base - to[k]], v[l]);
                        }
                        kk += 4;
                    }
                    acc = 0.0f32 + ((v[0] + v[2]) + (v[1] + v[3]));
                }
                for k in (1 + nvec73)..k_count {
                    acc = tv[k].mul_add(x[base - to[k]], acc);
                }
            } else {
                for k in 1..k_count {
                    acc = tv[k].mul_add(x[base - to[k]], acc);
                }
            }
            out.push(acc);
        }

        self.history.clear();
        self.history.extend_from_slice(&x[n..]);
        self.phase = (self.phase as i64 - n as i64)
            .rem_euclid(self.decimation as i64) as usize;
        out
    }
}

/// Filters I and Q with the same real taps, as two independent real stages
/// (`ac3rf._ComplexFirDecimStage`).
struct ComplexFirDecimStage {
    re_filter: FirDecimStage,
    im_filter: FirDecimStage,
}

impl ComplexFirDecimStage {
    fn new(taps: &[f64], decimation: usize) -> Self {
        Self {
            re_filter: FirDecimStage::new(taps, decimation),
            im_filter: FirDecimStage::new(taps, decimation),
        }
    }

    fn process(&mut self, data_re: &[f32], data_im: &[f32]) -> (Vec<f32>, Vec<f32>) {
        (self.re_filter.process(data_re), self.im_filter.process(data_im))
    }
}

// ---------------------------------------------------------------------------
// DPLL
// ---------------------------------------------------------------------------

/// Proportional and integral loop gains (`_DPLL_G1`, `_DPLL_G2`).
fn dpll_gains() -> (f64, f64) {
    let omega = 2.0 * std::f64::consts::PI * 1800.0;
    let zeta = 0.6f64;
    let ts = 1.0 / SYMBOL_RATE;
    let gpd_gvco = 0.3f64;
    let g1 = (1.0 - numpy_exp(-2.0 * zeta * omega * ts)) / gpd_gvco;
    let g2 = (1.0 + numpy_exp(-2.0 * omega * zeta * ts)
        - 2.0 * numpy_exp(-omega * zeta * ts)
            * numpy_cos(omega * ts * (1.0 - zeta * zeta).sqrt()))
        / gpd_gvco;
    (g1, g2)
}

/// `ac3rf.AC3_DPLL`: symbol timing recovery for the differentially encoded
/// QPSK signal.
struct Ac3Dpll {
    symbol_distance: usize,
    nominal_add: i32,
    prev_i: Vec<f32>,
    prev_q: Vec<f32>,
    prev_symbol: u8,
    error_sum: i32,
    filter_out: i32,
    clk_counter: i32,
    toggle_position: i32,
    number_of_toggles: i32,
}

impl Ac3Dpll {
    fn new(input_sample_frequency: f64) -> Self {
        let distance = (input_sample_frequency / SYMBOL_RATE).round_ties_even() as i32;
        assert!(distance >= 0, "symbol distance must be non-negative");
        let sd = distance as usize;
        let nominal_add = (((1u64 << DPLL_COUNTER_BITS) as f64) * SYMBOL_RATE
            / input_sample_frequency) as i32;
        Self {
            symbol_distance: sd,
            nominal_add,
            prev_i: vec![0.0f32; sd],
            prev_q: vec![0.0f32; sd],
            prev_symbol: 0,
            error_sum: 0,
            filter_out: 0,
            clk_counter: 0,
            toggle_position: 0,
            number_of_toggles: 0,
        }
    }

    /// `input_i` / `input_q`: baseband I/Q at the final (decimated) sample
    /// rate. Returns the reclocked QPSK symbols (values 0-3).
    fn reclock_symbols(&mut self, input_i: &[f32], input_q: &[f32]) -> Vec<u8> {
        let n = input_i.len();
        let mut output = Vec::with_capacity(n);
        let sd = self.symbol_distance;
        let counter_mask: i32 = (1 << DPLL_COUNTER_BITS) - 1;
        let error_sum_mask: i32 = (1 << DPLL_ERROR_SUM_BITS) - 1;
        let error_sum_sign: i32 = 1 << (DPLL_ERROR_SUM_BITS - 1);
        let (g1, g2) = dpll_gains();

        for i in 0..n {
            let (d_i, d_q) = if i >= sd {
                (input_i[i - sd], input_q[i - sd])
            } else {
                (self.prev_i[i], self.prev_q[i])
            };

            // (i + jq) * conj(d_i + j d_q), float32 without contraction.
            let re = input_i[i] * d_i + input_q[i] * d_q;
            let im = input_q[i] * d_i - input_i[i] * d_q;

            let current_symbol = if re.abs() >= im.abs() {
                if re >= 0.0 {
                    0u8
                } else {
                    3u8
                }
            } else if im >= 0.0 {
                1u8
            } else {
                2u8
            };

            if current_symbol != self.prev_symbol {
                self.toggle_position = self.clk_counter;
                self.number_of_toggles += 1;
            }
            self.prev_symbol = current_symbol;

            let new_counter =
                (self.clk_counter + self.nominal_add + self.filter_out) & counter_mask;
            self.filter_out = 0;
            if new_counter < self.clk_counter {
                output.push(self.prev_symbol);

                let error = if self.number_of_toggles == 1 {
                    -(self.toggle_position - (1 << (DPLL_COUNTER_BITS - 1)))
                } else {
                    0
                };

                let mut error_sum = (self.error_sum + error) & error_sum_mask;
                if error_sum >= error_sum_sign {
                    error_sum -= 1 << DPLL_ERROR_SUM_BITS;
                }
                self.error_sum = error_sum;

                let val = error as f64 * g1 + error_sum as f64 * g2;
                self.filter_out = val as i32;
                self.number_of_toggles = 0;
            }
            self.clk_counter = new_counter;
        }

        // Keep exactly the last `symbol_distance` samples seen. A block shorter
        // than that shifts the old tail along.
        if n >= sd {
            self.prev_i.clear();
            self.prev_i.extend_from_slice(&input_i[n - sd..]);
            self.prev_q.clear();
            self.prev_q.extend_from_slice(&input_q[n - sd..]);
        } else {
            let mut tail_i = vec![0.0f32; sd];
            let mut tail_q = vec![0.0f32; sd];
            tail_i[..sd - n].copy_from_slice(&self.prev_i[n..]);
            tail_q[..sd - n].copy_from_slice(&self.prev_q[n..]);
            tail_i[sd - n..].copy_from_slice(input_i);
            tail_q[sd - n..].copy_from_slice(input_q);
            self.prev_i = tail_i;
            self.prev_q = tail_q;
        }

        output
    }
}

// ---------------------------------------------------------------------------
// Demodulator
// ---------------------------------------------------------------------------

/// `ac3rf.Ac3RfDemodulator`: streaming demodulator from raw RF samples to raw
/// QPSK symbol bytes.
pub(crate) struct Ac3RfDemodulator {
    pre_mix_filters: Vec<FirDecimStage>,
    /// Half-band decimators followed by the RRC matched filter (decimation 1).
    post_mix_filters: Vec<ComplexFirDecimStage>,
    cos_lut: Vec<f32>,
    sin_lut: Vec<f32>,
    phase_step: u64,
    phase_accumulator: u64,
    dpll: Ac3Dpll,
}

impl Ac3RfDemodulator {
    pub(crate) fn new(input_sample_frequency: f64) -> Self {
        // Decimate so that the sample rate is at least 7 MHz before mixing
        // (the signal occupies 2.88 MHz +- 150 kHz).
        let pre_mix_stages = (input_sample_frequency / 7e6).log2() as i32;
        assert!(
            pre_mix_stages >= 0,
            "input sample frequency must be >= 7 MHz"
        );
        let mix_frequency = input_sample_frequency / ((1u64 << pre_mix_stages) as f64);

        // After mixing, decimate to at least 5 samples per QPSK symbol.
        let post_mix_stages = (mix_frequency / 5.0 / SYMBOL_RATE).log2() as i32;
        assert!(post_mix_stages >= 0, "post-mix decimation must be non-negative");
        let final_frequency = mix_frequency / ((1u64 << post_mix_stages) as f64);

        let hb19 = halfband_kaiser(19, KAISER_BETA_80DB);
        let pre_mix_filters = (0..pre_mix_stages)
            .map(|_| FirDecimStage::new(&hb19, 2))
            .collect();

        // The last decimating stage runs closest to the signal band and gets
        // a slightly longer filter.
        let mut post_mix_filters = Vec::new();
        for i in 0..post_mix_stages {
            let taps = if i == post_mix_stages - 1 {
                halfband_kaiser(23, KAISER_BETA_80DB)
            } else {
                hb19.clone()
            };
            post_mix_filters.push(ComplexFirDecimStage::new(&taps, 2));
        }

        // Matched filter for the QPSK pulse shape.
        let sps = final_frequency / SYMBOL_RATE;
        let rrc_ntaps = ((3.0 * sps).ceil() as usize) * 2 + 1;
        post_mix_filters.push(ComplexFirDecimStage::new(
            &rrc_filter(rrc_ntaps, sps, 0.7),
            1,
        ));

        // Mixer NCO: an integer phase accumulator indexing cos/sin tables.
        let lut_size = 1usize << PHASE_ACCUM_BITS;
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut cos_lut = Vec::with_capacity(lut_size);
        let mut sin_lut = Vec::with_capacity(lut_size);
        for i in 0..lut_size {
            let phase = two_pi * (i as f64) / (lut_size as f64);
            cos_lut.push(numpy_cos(phase) as f32);
            sin_lut.push(numpy_sin(phase) as f32);
        }
        let phase_step = ((lut_size as f64 * CARRIER_FREQ) / mix_frequency) as u64;

        tracing::debug!(
            "AC3 demodulator: mix Fs={:.0}, final Fs={:.0}, {:.1} samples/symbol",
            mix_frequency,
            final_frequency,
            final_frequency / SYMBOL_RATE
        );

        Self {
            pre_mix_filters,
            post_mix_filters,
            cos_lut,
            sin_lut,
            phase_step,
            phase_accumulator: 0,
            dpll: Ac3Dpll::new(final_frequency),
        }
    }

    /// Input blocks may have any length (kept for API compatibility with the
    /// previous C++ extension module).
    #[allow(dead_code)]
    pub(crate) fn input_sample_alignment(&self) -> usize {
        1
    }

    /// Demodulate raw RF samples (float32) and return the raw QPSK symbols
    /// completed by this block (one byte per symbol, values 0-3).
    pub(crate) fn demodulate_to_symbols(&mut self, input: &[f32]) -> Vec<u8> {
        let mut data = input.to_vec();
        for stage in &mut self.pre_mix_filters {
            data = stage.process(&data);
        }

        // Mix with exp(i * 2 * pi * CARRIER_FREQ * t) to shift the signal band
        // down to 0.
        let lut_mask = (1u64 << PHASE_ACCUM_BITS) - 1;
        let mut data_re = Vec::with_capacity(data.len());
        let mut data_im = Vec::with_capacity(data.len());
        let mut phase = self.phase_accumulator;
        for &v in &data {
            let p = (phase & lut_mask) as usize;
            data_re.push(v * self.cos_lut[p]);
            data_im.push(v * self.sin_lut[p]);
            phase = phase.wrapping_add(self.phase_step);
        }
        self.phase_accumulator = self
            .phase_accumulator
            .wrapping_add(self.phase_step.wrapping_mul(data.len() as u64))
            & lut_mask;

        for stage in &mut self.post_mix_filters {
            let (re, im) = stage.process(&data_re, &data_im);
            data_re = re;
            data_im = im;
        }

        self.dpll.reclock_symbols(&data_re, &data_im)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_bytes(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        assert_eq!(b.len() % 2, 0);
        (0..b.len() / 2)
            .map(|i| {
                let hi = (b[2 * i] as char).to_digit(16).unwrap() as u8;
                let lo = (b[2 * i + 1] as char).to_digit(16).unwrap() as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    fn f32_bits(values: &[f64]) -> Vec<u32> {
        values.iter().map(|&v| (v as f32).to_bits()).collect()
    }

    fn fnv1a64_f32(values: &[f32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for v in values {
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    fn feed_chunks(
        demod: &mut Ac3RfDemodulator,
        input: &[f32],
        chunks: &[usize],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut ci = 0usize;
        while pos < input.len() {
            let len = chunks[ci % chunks.len()];
            ci += 1;
            let end = (pos + len).min(input.len());
            out.extend_from_slice(&demod.demodulate_to_symbols(&input[pos..end]));
            pos = end;
        }
        out
    }

    /// Golden values produced by the reference Python module
    /// (`lddecode/ac3rf.py`) under the reference interpreter.
    const HB19_BITS: [u32; 19] = [
        952518617, 0, 3142412236, 0, 1016643359, 0, 3180262265, 0, 1050393736, 1056964608,
        1050393736, 0, 3180262265, 0, 1016643359, 0, 3142412236, 0, 952518617,
    ];
    const HB23_BITS: [u32; 23] = [
        3097639625, 0, 987495934, 0, 3155004661, 0, 1022014420, 0, 3181680676, 0,
        1050548472, 1056964608, 1050548472, 0, 3181680676, 0, 1022014420, 0, 3155004661, 0,
        987495934, 0, 3097639625,
    ];
    const RRC55_BITS: [u32; 55] = [
        991790865, 998488455, 998944202, 992981963, 3116749685, 3146058044, 3152538548,
        3154476339, 3151262981, 3138426756, 996462223, 1007397096, 1009470898, 1005514210,
        3134930725, 3162057450, 3170190628, 3173434904, 3173656997, 3168579743, 1004042386,
        1030972218, 1040390174, 1045575910, 1049633354, 1051797396, 1053245866, 1053755316,
        1053245866, 1051797396, 1049633354, 1045575910, 1040390174, 1030972218, 1004042386,
        3168579743, 3173656997, 3173434904, 3170190628, 3162057450, 3134930725, 1005514210,
        1009470898, 1007397096, 996462223, 3138426756, 3151262981, 3154476339, 3152538548,
        3146058044, 3116749685, 992981963, 998944202, 998488455, 991790865,
    ];

    #[test]
    fn dpll_constants_match_reference() {
        let (g1, g2) = dpll_gains();
        assert_eq!(g1.to_bits(), 4594696134404246358);
        assert_eq!(g2.to_bits(), 4572438305831392598);
        // i0(7.857) as np.i0 computes it.
        assert_eq!(np_i0(7.857).to_bits(), 0x4077612deb72fdc4);
    }

    #[test]
    fn filter_design_matches_reference() {
        let hb19 = halfband_kaiser(19, KAISER_BETA_80DB);
        assert_eq!(f32_bits(&hb19), HB19_BITS.to_vec());
        let hb23 = halfband_kaiser(23, KAISER_BETA_80DB);
        assert_eq!(f32_bits(&hb23), HB23_BITS.to_vec());
        let sps = 2.5e6 / 288e3;
        let rrc = rrc_filter(55, sps, 0.7);
        assert_eq!(rrc.len(), 55);
        assert_eq!(f32_bits(&rrc), RRC55_BITS.to_vec());
        // Even tap counts are bumped to the next odd length.
        let rrc54 = rrc_filter(54, sps, 0.7);
        assert_eq!(rrc54.len(), 55);
        assert_eq!(f32_bits(&rrc54), RRC55_BITS.to_vec());
    }

    #[test]
    fn demodulator_params_match_reference() {
        // (fs, pre_mix stages, post_mix list length (halfbands + RRC),
        //  RRC ntaps, phase_step, symbol_distance, nominal_add)
        let cases: &[(f64, usize, usize, usize, u64, usize, i32)] = &[
            (40e6, 2, 3, 55, 4718, 9, 117),
            (46.08e6, 2, 4, 31, 4096, 5, 204),
            (11.52e6, 0, 4, 31, 4096, 5, 204),
            (8e6, 0, 3, 43, 5898, 7, 147),
            (28e6, 2, 3, 39, 6740, 6, 168),
        ];
        for &(fs, pre, post_list, rrc_ntaps, phase_step, sd, nom_add) in cases {
            let d = Ac3RfDemodulator::new(fs);
            assert_eq!(d.pre_mix_filters.len(), pre, "pre stages fs={fs}");
            assert_eq!(d.post_mix_filters.len(), post_list, "post list fs={fs}");
            let rrc = &d.post_mix_filters.last().unwrap().re_filter;
            assert_eq!(rrc.ntaps, rrc_ntaps, "rrc ntaps fs={fs}");
            assert_eq!(rrc.decimation, 1);
            assert_eq!(rrc.tap_values.len(), rrc_ntaps, "all RRC taps nonzero fs={fs}");
            assert_eq!(d.phase_step, phase_step, "phase_step fs={fs}");
            assert_eq!(d.dpll.symbol_distance, sd, "sd fs={fs}");
            assert_eq!(d.dpll.nominal_add, nom_add, "nominal_add fs={fs}");
            assert_eq!(d.phase_accumulator, 0);
            assert_eq!(d.input_sample_alignment(), 1);
        }
    }

    #[test]
    fn mixer_lut_matches_reference() {
        let d = Ac3RfDemodulator::new(40e6);
        assert_eq!(d.cos_lut.len(), 1 << 14);
        assert_eq!(d.sin_lut.len(), 1 << 14);
        assert_eq!(fnv1a64_f32(&d.cos_lut), 0xdd3bb50f5ea21660);
        assert_eq!(fnv1a64_f32(&d.sin_lut), 0xad64bf4c19a05ef6);
        for &(i, c, s) in &[
            (0usize, 1065353216u32, 0u32),
            (1, 1065353215, 969478106),
            (2, 1065353211, 977866713),
            (4096, 613232946, 1065353216),
            (8192, 3212836864, 621621554),
            (16383, 1065353215, 3116961754),
        ] {
            assert_eq!(d.cos_lut[i].to_bits(), c, "cos_lut[{i}]");
            assert_eq!(d.sin_lut[i].to_bits(), s, "sin_lut[{i}]");
        }
    }

    fn lcg_signal_seed(n: usize, seed: u32) -> Vec<f32> {
        let mut s: u32 = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push(((s >> 8) as f32) * (1.0f32 / 16_777_216.0) - 0.5f32);
        }
        out
    }

    fn lcg_signal(n: usize) -> Vec<f32> {
        lcg_signal_seed(n, 0x1234_5678)
    }

    // Reference `AC3_DPLL(2.5e6)` output for two LCG streams (seeds
    // 0x13579bdf / 0x2468ace0), fed in chunks [3, 0, 5, 2, 100, 4, 7,
    // 1000, 3]; exercises the short-block (`n < symbol_distance`) tail shift.
    const DPLL_CHUNKED_HEX: &str = concat!(
        "000301020102020103010101000002010100000001000003030301000203000102020301000101000300020101020200",
        "030103030203000302030000030301020201020001030102000003000202010000010300030003020103010300020202",
        "020103030303000303000202020100030300000000010200030003000001000103010002020202020101010303020303",
        "000101030302000200010303010202030100030303000102000001010200000003000300020101020201020103030203",
        "030001030300000300020200000300020300010001020201000102030201000303030103010301030302010001030003",
        "000202000303020100010102020101020300030003030301000101010203000201010000010301030100030000030203",
        "030202020100000300000102030002020103000300010000000202000003010100030002010000000203010100020000",
        "000000000303030203020200010301000203030000000203010003010102010101010200030003010002000102030302",
        "020002020000000100000303010102000102010101020203030100010100030201010202000001010102010201000303",
        "01010200030001020300010103010203020202020300020201",
    );

    #[test]
    fn dpll_short_chunks_match_reference() {
        let si = lcg_signal_seed(4000, 0x13579bdf);
        let sq = lcg_signal_seed(4000, 0x2468ace0);
        let want = hex_to_bytes(DPLL_CHUNKED_HEX);
        assert_eq!(want.len(), 457);

        let chunks = [3usize, 0, 5, 2, 100, 4, 7, 1000, 3];
        let mut dpll = Ac3Dpll::new(2.5e6);
        let mut got = Vec::new();
        let mut pos = 0usize;
        let mut ci = 0usize;
        while pos < si.len() {
            let len = chunks[ci % chunks.len()];
            ci += 1;
            let end = (pos + len).min(si.len());
            got.extend_from_slice(&dpll.reclock_symbols(&si[pos..end], &sq[pos..end]));
            pos = end;
        }
        assert_eq!(got, want);
        assert_eq!(dpll.prev_symbol, 1);
        assert_eq!(dpll.error_sum, 0);
        assert_eq!(dpll.filter_out, 0);
        assert_eq!(dpll.clk_counter, 32);
        assert_eq!(dpll.toggle_position, 939);
        assert_eq!(dpll.number_of_toggles, 0);

        let mut single = Ac3Dpll::new(2.5e6);
        assert_eq!(single.reclock_symbols(&si, &sq), want);
    }

    // FNV-1a 64 over the reference symbol bytes (hex, generated by Python).
    const LCG40_SYMBOLS_HEX: &str = concat!(
        "000000010300010002030102010101000201020302000301010202020300000301030200030101020300000102020003",
        "000103030103010002000100030303010301020202010201030301020003030202000103020000030103020303020300",
        "020101030000010102010001000001000202030301020002010302000303000103000103010001010202020302020300",
        "000000020200010100020203000301000102000203020101030000020202020001030003030001000103030302010203",
        "020003010101030100030000000002030301000302030202010203010002020000030002020102010100000002000202",
        "010001020202000100000303030100000102000303000300020201000103000301030300010103010003010003020202",
        "010101000202000201000302010203030202030003030302020101010203000300010101000003000103030303030303",
        "030102020300000202000001010102000003030203010102000101020303030103010002010203000102010002030203",
        "000300030000030200010203000303020201000101000200000202000100020302010102010300010300020203030300",
        "020003020303000302020303010302010100030300030203020201010301030303010002000001000002010201020301",
        "010303020203030103030302030001000201000201020303030301030302020103010300010203030203000202000101",
        "000302020000000200030102000003010200020101020102020000010003010000000300030300020102020203030301",
        "030201020302000103030001000001030201020001000302030303030302020203010101000002030000020101010200",
        "030202000200030102010203020201010303000301030300010202020303000203010302000002020101000103000101",
        "030100010202000101020200010103010003000000030003000103020002030101010200030200030300030101000202",
        "030100020101010001020202030101000103020102000002010103000200010101020103020200030202030001010001",
        "000102000101030100010202020302020202010301030103020102020300010302010101010001000101000101010000",
        "020101010202010103030100000301030303030200030003",
    );

    const QPSK46_SYMBOLS_HEX: &str = concat!(
        "01000300030200010001000301010103020001020203000102020302000303000102010301010103000202",
        "01020202020003030003000102010103020002000302000203030102000103030002010102020301010002",
        "00010202010202030001000003020300010303000200020000000202020200030303010302020002030302",
        "02010203020303020300020301000101030001010300010103010003000202030102010100000103020300",
        "00000200010203020202020201000200020202010300000302010102020002020100020302000201010101",
        "02030000030101000302020203010102030300010100010100030101010301020202020002000103020200",
        "0101000101000001010000000002030202010301000002030200010302030300030102020300020003",
    );

    const COS16_BITS: [u32; 16] = [
        1065353216, 1064076126, 1060439283, 1053028117, 613232946, 3200511765, 3207922931,
        3211559774, 3212836864, 3211559774, 3207922931, 3200511765, 2773731786, 1053028117,
        1060439283, 1064076126,
    ];
    const SIN16_BITS: [u32; 16] = [
        0, 1053028117, 1060439283, 1064076126, 1065353216, 1064076126, 1060439283, 1053028117,
        621621554, 3200511765, 3207922931, 3211559774, 3212836864, 3211559774, 3207922931,
        3200511765,
    ];

    #[test]
    fn lcg_40mhz_symbols_match_reference() {
        let input = lcg_signal(120_000);
        let want = hex_to_bytes(LCG40_SYMBOLS_HEX);
        assert_eq!(want.len(), 840);

        let mut demod = Ac3RfDemodulator::new(40e6);
        let got = demod.demodulate_to_symbols(&input);
        assert_eq!(got, want);
        assert_eq!(demod.dpll.prev_symbol, 3);
        assert_eq!(demod.dpll.error_sum, -5102);
        assert_eq!(demod.dpll.filter_out, 0);
        assert_eq!(demod.dpll.clk_counter, 208);
        assert_eq!(demod.dpll.toggle_position, 1023);
        assert_eq!(demod.dpll.number_of_toggles, 0);

        // Any splitting of the input stream produces the same symbols.
        let mut demod2 = Ac3RfDemodulator::new(40e6);
        let chunked = feed_chunks(
            &mut demod2,
            &input,
            &[7919, 3, 15000, 1, 32768, 40000],
        );
        assert_eq!(chunked, want);
        assert_eq!(demod2.dpll.error_sum, -5102);
        assert_eq!(demod2.dpll.clk_counter, 208);

        // Empty blocks are no-ops.
        assert!(demod2.demodulate_to_symbols(&[]).is_empty());
        assert_eq!(demod2.dpll.clk_counter, 208);
        assert_eq!(demod2.dpll.error_sum, -5102);
        assert_eq!(demod2.phase_accumulator, demod.phase_accumulator);
    }

    fn qpsk_signal() -> Vec<f32> {
        let cos16: Vec<f32> = COS16_BITS.iter().map(|&b| f32::from_bits(b)).collect();
        let sin16: Vec<f32> = SIN16_BITS.iter().map(|&b| f32::from_bits(b)).collect();
        let nsym = 300usize;
        let samples_per_sym = 160usize;
        let mut out = vec![0.0f32; nsym * samples_per_sym];
        let mut s: u32 = 0xdead_beef;
        let mut sym_i = vec![0.0f32; nsym];
        let mut sym_q = vec![0.0f32; nsym];
        for k in 0..nsym {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            sym_i[k] = if (s >> 16) & 1 != 0 { 1.0 } else { -1.0 };
            sym_q[k] = if (s >> 17) & 1 != 0 { 1.0 } else { -1.0 };
        }
        for n in 0..out.len() {
            let k = n / samples_per_sym;
            let j = n % 16;
            out[n] = (sym_i[k] * cos16[j]) + (sym_q[k] * sin16[j]);
        }
        out
    }

    #[test]
    fn qpsk_46mhz_symbols_match_reference() {
        let input = qpsk_signal();
        let want = hex_to_bytes(QPSK46_SYMBOLS_HEX);
        assert_eq!(want.len(), 299);

        let mut demod = Ac3RfDemodulator::new(46.08e6);
        let got = demod.demodulate_to_symbols(&input);
        assert_eq!(got, want);
        assert_eq!(demod.dpll.prev_symbol, 3);
        assert_eq!(demod.dpll.error_sum, 966);
        assert_eq!(demod.dpll.filter_out, 0);
        assert_eq!(demod.dpll.clk_counter, 512);
        assert_eq!(demod.dpll.toggle_position, 512);
        assert_eq!(demod.dpll.number_of_toggles, 0);

        let mut demod2 = Ac3RfDemodulator::new(46.08e6);
        let chunked = feed_chunks(
            &mut demod2,
            &input,
            &[1000, 3, 4444, 7, 32000, 13000, 1000, 2000, 1_000_000],
        );
        assert_eq!(chunked, want);
        assert_eq!(demod2.dpll.error_sum, 966);
        assert_eq!(demod2.dpll.clk_counter, 512);
    }
}
