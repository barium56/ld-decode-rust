//! Port of ld-decode 8.0 `efm_demod.EFMTimingDemod`: symbol-rate
//! timing-recovery EFM demodulator (the default `.efm` writer in 8.0).
//!
//! Decimates (two half-band stages at 40 MSPS -> 10 MHz), conditions (one-pole
//! DC blocker + running-power AGC), recovers the channel clock with a Mueller &
//! Muller timing loop and cubic interpolator, then legalises runs and frames on
//! the T11-T11 sync pattern. State persists across field chunks; `flush`
//! releases the final pending runs unvalidated.

use crate::spec::numpy_exp;

const EFM_BIT_RATE_HZ: f64 = 4321800.0;
const SYNC_PATTERN: i64 = 0x801002;
const SYNC_MASK: i64 = 0xFFFFFF;
const SYNC_PATTERN_BITS: i64 = 24;
const FRAME_CHANNEL_BITS: i64 = 588;
const T_MIN: i64 = 3;
const T_MAX: i64 = 11;
const CONF_LOWCAP: i64 = 112;
const CONF_LEGALISED: i64 = 16;
const CONF_RESTORED: i64 = 0;
const MIN_DECIMATED_RATE_HZ: f64 = 8.0e6;
const PENDING_CAPACITY: i64 = 4096;

// Non-zero taps of `halfband_taps(23, 8.0)` (NumPy values, exact f64).
// `lags` are the tap indices; `coeffs` the corresponding weights.
const HB_LAGS: [usize; 13] = [0, 2, 4, 6, 8, 10, 11, 12, 14, 16, 18, 20, 22];
const HB_COEFFS: [f64; 13] = [
    -6.767617126556657e-05,
    0.0015788014551820512,
    -0.00836025772631078,
    0.02820326000547116,
    -0.07992882155175407,
    0.3085864440440847,
    0.49997649988918513,
    0.3085864440440847,
    -0.07992882155175407,
    0.02820326000547116,
    -0.00836025772631078,
    0.0015788014551820512,
    -6.767617126556657e-05,
];

// ---------------------------------------------------------------------------
// Half-band decimator
// ---------------------------------------------------------------------------

struct HalfbandStage {
    tail: [f64; 22],
    abs_pos: i64,
}

impl HalfbandStage {
    fn new() -> Self {
        Self {
            tail: [0.0; 22],
            abs_pos: 0,
        }
    }

    fn process(&mut self, x: &[f64]) -> Vec<f64> {
        let n_taps = 23usize;
        let tail_len = n_taps - 1;
        let mut ext = Vec::with_capacity(tail_len + x.len());
        ext.extend_from_slice(&self.tail);
        ext.extend_from_slice(x);

        let start_abs = self.abs_pos - (tail_len as i64);
        let mut i0: i64 = tail_len as i64;
        if (start_abs + i0) % 2 != 0 {
            i0 += 1;
        }
        let out_len = (ext.len() as i64 - i0 + 1).div_euclid(2);
        self.abs_pos += x.len() as i64;
        self.tail
            .copy_from_slice(&ext[ext.len() - tail_len..ext.len()]);
        if out_len <= 0 {
            return Vec::new();
        }
        let i0 = i0 as usize;
        let mut y = vec![0.0f64; out_len as usize];
        unsafe {
            halfband_filter(&ext, i0, &mut y);
        }
        y
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn halfband_filter(ext: &[f64], i0: usize, y: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = y.len();
    let mut coeffs = [_mm256_setzero_pd(); HB_LAGS.len()];
    for j in 0..HB_LAGS.len() {
        coeffs[j] = _mm256_set1_pd(HB_COEFFS[j]);
    }
    let mut m = 0usize;
    while m + 4 <= n {
        let base = i0 + 2 * m;
        let mut acc = _mm256_setzero_pd();
        for j in 0..HB_LAGS.len() {
            let idx = base - HB_LAGS[j];
            let x = _mm256_set_pd(
                *ext.get_unchecked(idx + 6),
                *ext.get_unchecked(idx + 4),
                *ext.get_unchecked(idx + 2),
                *ext.get_unchecked(idx),
            );
            acc = _mm256_add_pd(acc, _mm256_mul_pd(coeffs[j], x));
        }
        _mm256_storeu_pd(y.as_mut_ptr().add(m), acc);
        m += 4;
    }
    while m < n {
        let base = i0 + 2 * m;
        let mut acc = 0.0f64;
        for j in 0..HB_LAGS.len() {
            acc += HB_COEFFS[j] * *ext.get_unchecked(base - HB_LAGS[j]);
        }
        *y.get_unchecked_mut(m) = acc;
        m += 1;
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
unsafe fn halfband_filter(ext: &[f64], i0: usize, y: &mut [f64]) {
    for (m, slot) in y.iter_mut().enumerate() {
        let base = i0 + 2 * m;
        let mut acc = 0.0f64;
        for j in 0..HB_LAGS.len() {
            acc += HB_COEFFS[j] * *ext.get_unchecked(base - HB_LAGS[j]);
        }
        *slot = acc;
    }
}

struct StreamingDecimator {
    stages: Vec<HalfbandStage>,
    output_rate_hz: f64,
}

impl StreamingDecimator {
    fn new(sample_rate_hz: f64) -> Self {
        let mut stages_n = 0usize;
        let mut rate = sample_rate_hz;
        while rate / 2.0 >= MIN_DECIMATED_RATE_HZ {
            stages_n += 1;
            rate /= 2.0;
        }
        let output_rate_hz = sample_rate_hz / 2.0f64.powi(stages_n as i32);
        let stages = (0..stages_n).map(|_| HalfbandStage::new()).collect();
        Self {
            stages,
            output_rate_hz,
        }
    }

    fn process(&mut self, samples: &[i16]) -> Vec<f64> {
        if samples.is_empty() {
            return Vec::new();
        }
        let mut x: Vec<f64> = samples.iter().map(|&v| f64::from(v)).collect();
        for stage in &mut self.stages {
            x = stage.process(&x);
        }
        x
    }
}

// ---------------------------------------------------------------------------
// DC blocker + AGC
// ---------------------------------------------------------------------------

struct StreamingConditioner {
    dc_pole: f64,
    dc_x_prev: f64,
    dc_y_prev: f64,
    agc_beta: f64,
    power: f64,
    power_floor: f64,
}

impl StreamingConditioner {
    fn new(sample_rate_hz: f64) -> Self {
        let dc_cutoff_hz = 1000.0f64;
        let agc_time_s = 5.0e-4f64;
        let dc_pole = numpy_exp(-2.0 * std::f64::consts::PI * dc_cutoff_hz / sample_rate_hz);
        let agc_beta = 1.0 - numpy_exp(-1.0 / (agc_time_s * sample_rate_hz));
        Self {
            dc_pole,
            dc_x_prev: 0.0,
            dc_y_prev: 0.0,
            agc_beta,
            power: 1.0e7,
            power_floor: 1.0,
        }
    }

    fn process(&mut self, samples: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(samples.len());
        for &xv in samples {
            let yv = xv - self.dc_x_prev + self.dc_pole * self.dc_y_prev;
            self.dc_x_prev = xv;
            self.dc_y_prev = yv;
            self.power += self.agc_beta * (yv * yv - self.power);
            let p = if self.power > self.power_floor {
                self.power
            } else {
                self.power_floor
            };
            out.push(yv / p.sqrt());
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Timing core state indices (mirrors `_F_*` / `_I_*` in efm_demod.py)
// ---------------------------------------------------------------------------

const F_STEP_NOMINAL: usize = 0;
const F_KP: usize = 1;
const F_KI: usize = 2;
const F_KP_ACQ: usize = 3;
const F_KI_ACQ: usize = 4;
const F_E_EMA: usize = 5;
const F_E_ALPHA: usize = 6;
const F_ACQ_ENTER: usize = 7;
const F_ACQ_LEAVE: usize = 8;
const F_PROP_LIMIT: usize = 9;
const F_INTEG_LIMIT: usize = 10;
const F_INTEGRATOR: usize = 11;
const F_CTL: usize = 12;
const F_MU: usize = 13;
const F_P0: usize = 14;
const F_P1: usize = 15;
const F_P2: usize = 16;
const F_P3: usize = 17;
const F_Y_PREV: usize = 18;
const F_CONF_SCALE: usize = 19;
const F_TIMING_SCALE: usize = 20;
const F_RUN_MIN_ABS: usize = 21;
const F_RUN_EDGE_MIN: usize = 22;
const F_EQ_MU: usize = 23;
const F_EQ_LEAK: usize = 24;
const F_EQ_BOUND: usize = 25;
const F_COUNT: usize = 26;

const I_ACQUIRING: usize = 0;
const I_D_PREV: usize = 1;
const I_CONF_LOWCAP: usize = 2;
const I_CONF_LEGALISED: usize = 3;
const I_CONF_RESTORED: usize = 4;
const I_RESTORE_SYNC: usize = 5;
const I_RUN_COUNT: usize = 6;
const I_CARRY: usize = 7;
const I_RUN_START_BIT: usize = 8;
const I_BIT_IDX: usize = 9;
const I_REG: usize = 10;
const I_LOCKED: usize = 11;
const I_CONSEC: usize = 12;
const I_MISS: usize = 13;
const I_LAST_MATCH: usize = 14;
const I_EXPECTED_MATCH: usize = 15;
const I_PREV_BOUNDARY: usize = 16;
const I_LOCK_THRESHOLD: usize = 17;
const I_UNLOCK_THRESHOLD: usize = 18;
const I_SYNC_WINDOW: usize = 19;
const I_PENDING_N: usize = 20;
const I_OUT_N: usize = 21;
const I_EQ_N: usize = 22;
const I_COUNT: usize = 23;

struct TimingCore {
    fs: [f64; F_COUNT],
    iv: [i64; I_COUNT],
    pending_t: Vec<i8>,
    pending_conf: Vec<u8>,
    pending_start: Vec<i64>,
    out_t: Vec<i8>,
    out_conf: Vec<u8>,
    eq_w: Vec<f64>,
    eq_init: Vec<f64>,
    eq_buf: Vec<f64>,
}

impl TimingCore {
    #[allow(clippy::too_many_arguments)]
    fn new(
        step_nominal: f64,
        kp: f64,
        ki: f64,
        acq_boost: f64,
        prop_limit: f64,
        integ_limit: f64,
        conf_scale: f64,
        timing_scale: f64,
        conf_lowcap: i64,
        conf_legalised: i64,
        conf_restored: i64,
        restore_sync: bool,
        lock_threshold: i64,
        unlock_threshold: i64,
        sync_window: i64,
        eq_taps: usize,
        eq_mu: f64,
        eq_leak: f64,
        eq_bound: f64,
    ) -> Self {
        let mut fs = [0.0f64; F_COUNT];
        let mut iv = [0i64; I_COUNT];
        fs[F_STEP_NOMINAL] = step_nominal;
        fs[F_KP] = kp;
        fs[F_KI] = ki;
        fs[F_KP_ACQ] = kp * acq_boost;
        fs[F_KI_ACQ] = ki * acq_boost * acq_boost;
        fs[F_E_EMA] = 1.0;
        fs[F_E_ALPHA] = 1.0 / 256.0;
        fs[F_ACQ_ENTER] = 0.40;
        fs[F_ACQ_LEAVE] = 0.25;
        iv[I_ACQUIRING] = 1;
        fs[F_PROP_LIMIT] = prop_limit;
        fs[F_INTEG_LIMIT] = integ_limit;
        fs[F_MU] = 2.0;
        iv[I_D_PREV] = 1;

        fs[F_CONF_SCALE] = conf_scale;
        fs[F_TIMING_SCALE] = timing_scale;
        iv[I_CONF_LOWCAP] = conf_lowcap;
        iv[I_CONF_LEGALISED] = conf_legalised;
        iv[I_CONF_RESTORED] = conf_restored;
        iv[I_RESTORE_SYNC] = i64::from(restore_sync);

        iv[I_RUN_START_BIT] = 1;
        fs[F_RUN_MIN_ABS] = 1.0e30;
        fs[F_RUN_EDGE_MIN] = 1.0;

        iv[I_LAST_MATCH] = -(1i64 << 40);
        iv[I_EXPECTED_MATCH] = -1;
        iv[I_PREV_BOUNDARY] = -1;
        iv[I_LOCK_THRESHOLD] = lock_threshold;
        iv[I_UNLOCK_THRESHOLD] = unlock_threshold;
        iv[I_SYNC_WINDOW] = sync_window;

        iv[I_EQ_N] = eq_taps as i64;
        let eq_len = eq_taps.max(1);
        let mut eq_w = vec![0.0f64; eq_len];
        let mut eq_init = vec![0.0f64; eq_len];
        if eq_taps > 0 {
            eq_w[eq_taps / 2] = 1.0;
            eq_init[eq_taps / 2] = 1.0;
        }
        let eq_buf = vec![0.0f64; eq_len];
        fs[F_EQ_MU] = eq_mu;
        fs[F_EQ_LEAK] = eq_leak;
        fs[F_EQ_BOUND] = eq_bound;

        Self {
            fs,
            iv,
            pending_t: vec![0i8; PENDING_CAPACITY as usize],
            pending_conf: vec![0u8; PENDING_CAPACITY as usize],
            pending_start: vec![0i64; PENDING_CAPACITY as usize],
            out_t: Vec::new(),
            out_conf: Vec::new(),
            eq_w,
            eq_init,
            eq_buf,
        }
    }

    fn begin(&mut self) {
        self.iv[I_OUT_N] = 0;
        self.out_t.clear();
        self.out_conf.clear();
    }

    #[inline]
    fn conf_value(&self, edge_margin: f64) -> u8 {
        let mut c = self.fs[F_RUN_MIN_ABS] / self.fs[F_CONF_SCALE];
        let t = edge_margin / self.fs[F_TIMING_SCALE];
        if t < c {
            c = t;
        }
        if c > 1.0 {
            c = 1.0;
        } else if c < 0.0 {
            c = 0.0;
        }
        (255.0 * c) as u8
    }

    #[inline]
    fn fabricated(&self, conf: u8) -> u8 {
        if i64::from(conf) > self.iv[I_CONF_LEGALISED] {
            self.iv[I_CONF_LEGALISED] as u8
        } else {
            conf
        }
    }

    fn flush_pending(&mut self, count: usize, frame_ok: bool) {
        for j in 0..count {
            let mut conf = self.pending_conf[j];
            if !frame_ok && i64::from(conf) > self.iv[I_CONF_LOWCAP] {
                conf = self.iv[I_CONF_LOWCAP] as u8;
            }
            let out_n = self.iv[I_OUT_N] as usize;
            self.out_t.push(self.pending_t[j]);
            self.out_conf.push(conf);
            self.iv[I_OUT_N] = (out_n + 1) as i64;
        }
        let pending_n = self.iv[I_PENDING_N] as usize;
        for j in count..pending_n {
            self.pending_t[j - count] = self.pending_t[j];
            self.pending_conf[j - count] = self.pending_conf[j];
            self.pending_start[j - count] = self.pending_start[j];
        }
        self.iv[I_PENDING_N] = (pending_n - count) as i64;
    }

    fn emit(&mut self, t: i8, conf: u8, start_bit: i64) {
        if self.iv[I_PENDING_N] >= PENDING_CAPACITY {
            let half = (PENDING_CAPACITY / 2) as usize;
            self.flush_pending(half, false);
        }
        let n = self.iv[I_PENDING_N] as usize;
        self.pending_t[n] = t;
        self.pending_conf[n] = conf;
        self.pending_start[n] = start_bit;
        self.iv[I_PENDING_N] = (n + 1) as i64;
    }

    fn restore_sync(&mut self, boundary_bit: i64) {
        let pending_n = self.iv[I_PENDING_N];
        let mut first: i64 = -1;
        let mut last: i64 = -1;
        for j in 0..pending_n as usize {
            let start = self.pending_start[j];
            if start >= boundary_bit + SYNC_PATTERN_BITS - 1 {
                break;
            }
            if start + i64::from(self.pending_t[j]) > boundary_bit {
                if first < 0 {
                    first = j as i64;
                }
                last = j as i64;
            }
        }
        if first < 0 {
            return;
        }
        let first = first as usize;
        let last = last as usize;
        let region_start = self.pending_start[first];
        let mut region_len: i64 = 0;
        for j in first..=last {
            region_len += i64::from(self.pending_t[j]);
        }
        let head = boundary_bit - region_start;
        let tail = region_start + region_len - (boundary_bit + 2 * T_MAX);
        if head < 0 || tail < 0 {
            return;
        }
        if head != 0 && !(T_MIN <= head && head <= T_MAX) {
            return;
        }
        if tail != 0 && !(T_MIN <= tail && tail <= T_MAX) {
            return;
        }
        let mut new_t = [0i8; 4];
        let mut new_start = [0i64; 4];
        let mut n_new = 0usize;
        if head != 0 {
            new_t[n_new] = head as i8;
            new_start[n_new] = region_start;
            n_new += 1;
        }
        new_t[n_new] = T_MAX as i8;
        new_start[n_new] = boundary_bit;
        new_t[n_new + 1] = T_MAX as i8;
        new_start[n_new + 1] = boundary_bit + T_MAX;
        n_new += 2;
        if tail != 0 {
            new_t[n_new] = tail as i8;
            new_start[n_new] = boundary_bit + 2 * T_MAX;
            n_new += 1;
        }
        let n_old = last - first + 1;
        let shift = n_new as i64 - n_old as i64;
        if pending_n + shift > PENDING_CAPACITY {
            return;
        }
        if shift > 0 {
            let mut j = pending_n - 1;
            while j > last as i64 {
                let jj = j as usize;
                let dst = (j + shift) as usize;
                self.pending_t[dst] = self.pending_t[jj];
                self.pending_conf[dst] = self.pending_conf[jj];
                self.pending_start[dst] = self.pending_start[jj];
                j -= 1;
            }
        } else if shift < 0 {
            for j in (last + 1)..pending_n as usize {
                let dst = (j as i64 + shift) as usize;
                self.pending_t[dst] = self.pending_t[j];
                self.pending_conf[dst] = self.pending_conf[j];
                self.pending_start[dst] = self.pending_start[j];
            }
        }
        for j in 0..n_new {
            self.pending_t[first + j] = new_t[j];
            self.pending_conf[first + j] = self.iv[I_CONF_RESTORED] as u8;
            self.pending_start[first + j] = new_start[j];
        }
        self.iv[I_PENDING_N] = pending_n + shift;
    }

    fn accept_boundary(&mut self, boundary_bit: i64, sync_found: bool) {
        let ok = sync_found
            && self.iv[I_PREV_BOUNDARY] >= 0
            && boundary_bit - self.iv[I_PREV_BOUNDARY] == FRAME_CHANNEL_BITS;
        let mut cut = 0usize;
        let pending_n = self.iv[I_PENDING_N] as usize;
        while cut < pending_n && self.pending_start[cut] < boundary_bit {
            cut += 1;
        }
        self.flush_pending(cut, ok);
        self.iv[I_PREV_BOUNDARY] = boundary_bit;
    }

    fn push_bit(&mut self, bit: i64) {
        let bit_idx = self.iv[I_BIT_IDX] + 1;
        self.iv[I_BIT_IDX] = bit_idx;
        let reg = ((self.iv[I_REG] << 1) | bit) & SYNC_MASK;
        self.iv[I_REG] = reg;
        let matched = reg == SYNC_PATTERN;

        if self.iv[I_LOCKED] != 0 {
            let delta = bit_idx - self.iv[I_EXPECTED_MATCH];
            let window = self.iv[I_SYNC_WINDOW];
            if matched && -window <= delta && delta <= window {
                self.accept_boundary(bit_idx - (SYNC_PATTERN_BITS - 1), true);
                self.iv[I_EXPECTED_MATCH] = bit_idx + FRAME_CHANNEL_BITS;
                self.iv[I_MISS] = 0;
            } else if delta == window + 1 {
                let boundary = self.iv[I_EXPECTED_MATCH] - (SYNC_PATTERN_BITS - 1);
                if self.iv[I_RESTORE_SYNC] != 0 {
                    self.restore_sync(boundary);
                }
                self.accept_boundary(boundary, false);
                self.iv[I_EXPECTED_MATCH] += FRAME_CHANNEL_BITS;
                self.iv[I_MISS] += 1;
                if self.iv[I_MISS] >= self.iv[I_UNLOCK_THRESHOLD] {
                    self.iv[I_LOCKED] = 0;
                    self.iv[I_CONSEC] = 0;
                }
            }
        } else if matched {
            if bit_idx - self.iv[I_LAST_MATCH] == FRAME_CHANNEL_BITS {
                self.iv[I_CONSEC] += 1;
            } else {
                self.iv[I_CONSEC] = 1;
            }
            self.iv[I_LAST_MATCH] = bit_idx;
            if self.iv[I_CONSEC] >= self.iv[I_LOCK_THRESHOLD] {
                self.iv[I_LOCKED] = 1;
                self.iv[I_MISS] = 0;
                self.accept_boundary(bit_idx - (SYNC_PATTERN_BITS - 1), false);
                self.iv[I_EXPECTED_MATCH] = bit_idx + FRAME_CHANNEL_BITS;
            }
        }
    }

    fn equalise(&mut self, y: f64) -> f64 {
        let n = self.iv[I_EQ_N] as usize;
        for j in 0..n.saturating_sub(1) {
            self.eq_buf[j] = self.eq_buf[j + 1];
        }
        self.eq_buf[n - 1] = y;
        let mut acc = 0.0f64;
        for j in 0..n {
            acc += self.eq_w[j] * self.eq_buf[j];
        }
        let err = acc - if acc >= 0.0 { 1.0 } else { -1.0 };
        let step = if err > 0.0 {
            self.fs[F_EQ_MU]
        } else {
            -self.fs[F_EQ_MU]
        };
        for j in 0..n {
            let mut w = self.eq_w[j];
            w -= if self.eq_buf[j] >= 0.0 {
                step
            } else {
                -step
            };
            w += self.fs[F_EQ_LEAK] * (self.eq_init[j] - w);
            let low = self.eq_init[j] - self.fs[F_EQ_BOUND];
            let high = self.eq_init[j] + self.fs[F_EQ_BOUND];
            if w < low {
                w = low;
            } else if w > high {
                w = high;
            }
            self.eq_w[j] = w;
        }
        acc
    }

    fn symbol(&mut self, y: f64) {
        let d: i64 = if y >= 0.0 { 1 } else { -1 };
        let d_prev = self.iv[I_D_PREV];
        let y_prev = self.fs[F_Y_PREV];

        let e = d_prev as f64 * y - d as f64 * y_prev;
        let ae = if e < 0.0 { -e } else { e };
        self.fs[F_E_EMA] += self.fs[F_E_ALPHA] * (ae - self.fs[F_E_EMA]);
        if self.iv[I_ACQUIRING] != 0 {
            if self.fs[F_E_EMA] < self.fs[F_ACQ_LEAVE] {
                self.iv[I_ACQUIRING] = 0;
            }
        } else if self.fs[F_E_EMA] > self.fs[F_ACQ_ENTER] {
            self.iv[I_ACQUIRING] = 1;
        }
        let (kp, ki) = if self.iv[I_ACQUIRING] != 0 {
            (self.fs[F_KP_ACQ], self.fs[F_KI_ACQ])
        } else {
            (self.fs[F_KP], self.fs[F_KI])
        };
        let mut prop = kp * e;
        if prop > self.fs[F_PROP_LIMIT] {
            prop = self.fs[F_PROP_LIMIT];
        } else if prop < -self.fs[F_PROP_LIMIT] {
            prop = -self.fs[F_PROP_LIMIT];
        }
        let mut integrator = self.fs[F_INTEGRATOR] + ki * e;
        if integrator > self.fs[F_INTEG_LIMIT] {
            integrator = self.fs[F_INTEG_LIMIT];
        } else if integrator < -self.fs[F_INTEG_LIMIT] {
            integrator = -self.fs[F_INTEG_LIMIT];
        }
        self.fs[F_INTEGRATOR] = integrator;
        self.fs[F_CTL] = prop + integrator;

        let ay = if y < 0.0 { -y } else { y };
        if ay < self.fs[F_RUN_MIN_ABS] {
            self.fs[F_RUN_MIN_ABS] = ay;
        }

        let bit: i64 = if d != d_prev { 1 } else { 0 };
        let em = if bit == 1 {
            let ap = if y_prev < 0.0 { -y_prev } else { y_prev };
            let span = ay + ap;
            if span > 0.0 {
                1.0 - ae / span
            } else {
                0.0
            }
        } else {
            1.0
        };
        self.iv[I_D_PREV] = d;
        self.fs[F_Y_PREV] = y;

        if bit == 1 {
            let mut edge = self.fs[F_RUN_EDGE_MIN];
            if em < edge {
                edge = em;
            }
            let rr = self.iv[I_RUN_COUNT] + self.iv[I_CARRY];
            let merged = self.iv[I_CARRY] != 0;
            self.iv[I_CARRY] = 0;
            let conf = self.conf_value(edge);
            let start = self.iv[I_RUN_START_BIT];
            let mut next_start = self.iv[I_BIT_IDX] + 1;
            let mut next_min = ay;
            let mut next_edge = em;
            if rr >= T_MIN {
                if rr > T_MAX {
                    let c = self.fabricated(conf);
                    self.emit(T_MAX as i8, c, start);
                    self.iv[I_CARRY] = rr - T_MAX;
                    next_start = start + T_MAX;
                    next_min = self.fs[F_RUN_MIN_ABS];
                    next_edge = edge;
                } else {
                    let c = if merged { self.fabricated(conf) } else { conf };
                    self.emit(rr as i8, c, start);
                }
            } else if rr > 0 {
                self.iv[I_CARRY] = rr;
                next_start = start;
                next_min = self.fs[F_RUN_MIN_ABS];
                next_edge = edge;
            }
            self.iv[I_RUN_COUNT] = 1;
            self.iv[I_RUN_START_BIT] = next_start;
            self.fs[F_RUN_MIN_ABS] = next_min;
            self.fs[F_RUN_EDGE_MIN] = next_edge;
        } else {
            self.iv[I_RUN_COUNT] += 1;
            if self.iv[I_RUN_COUNT] + self.iv[I_CARRY] >= T_MAX + 1 {
                let conf = self.conf_value(self.fs[F_RUN_EDGE_MIN]);
                let c = self.fabricated(conf);
                let start = self.iv[I_RUN_START_BIT];
                self.emit(T_MAX as i8, c, start);
                self.iv[I_CARRY] = self.iv[I_RUN_COUNT] + self.iv[I_CARRY] - T_MAX;
                self.iv[I_RUN_COUNT] = 0;
                self.iv[I_RUN_START_BIT] = self.iv[I_BIT_IDX] + 1;
            }
        }
        self.push_bit(bit);
    }

    fn consume(&mut self, samples: &[f64]) {
        for &sample in samples {
            self.fs[F_P0] = self.fs[F_P1];
            self.fs[F_P1] = self.fs[F_P2];
            self.fs[F_P2] = self.fs[F_P3];
            self.fs[F_P3] = sample;
            self.fs[F_MU] -= 1.0;
            while self.fs[F_MU] < 1.0 {
                let p0 = self.fs[F_P0];
                let p1 = self.fs[F_P1];
                let p2 = self.fs[F_P2];
                let p3 = self.fs[F_P3];
                let mut f = self.fs[F_MU];
                if f < 0.0 {
                    f = 0.0;
                }
                let c1 = 0.5 * (p2 - p0);
                let c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
                let c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2);
                let mut y = ((c3 * f + c2) * f + c1) * f + p1;
                if self.iv[I_EQ_N] > 0 {
                    y = self.equalise(y);
                }
                self.symbol(y);
                self.fs[F_MU] += self.fs[F_STEP_NOMINAL] * (1.0 + self.fs[F_CTL]);
            }
        }
    }

    fn final_flush(&mut self) {
        let pending_n = self.iv[I_PENDING_N] as usize;
        self.flush_pending(pending_n, false);
    }
}

fn timing_loop_gains(fn_hz: f64, zeta: f64, bit_rate_hz: f64, ted_gain: f64) -> (f64, f64) {
    let wn_tb = 2.0 * std::f64::consts::PI * fn_hz / bit_rate_hz;
    (
        2.0 * zeta * wn_tb / ted_gain,
        wn_tb * wn_tb / ted_gain,
    )
}

/// Streaming EFM timing-recovery demodulator (8.0 default).
pub(crate) struct EfmTimingDemod {
    decimator: StreamingDecimator,
    conditioner: StreamingConditioner,
    core: TimingCore,
}

impl EfmTimingDemod {
    pub fn new(sample_rate_hz: f64, eq_taps_default: usize) -> Self {
        let bit_rate_hz = EFM_BIT_RATE_HZ;
        let decimator = StreamingDecimator::new(sample_rate_hz);
        let conditioner = StreamingConditioner::new(decimator.output_rate_hz);
        let env_f = |name: &str, default: f64| -> f64 {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(default)
        };
        let (kp, ki) = timing_loop_gains(
            env_f("LDDECODE_EFM_TIMING_FN", 1200.0),
            env_f("LDDECODE_EFM_TIMING_ZETA", 0.6),
            bit_rate_hz,
            env_f("LDDECODE_EFM_TIMING_TED", 0.5),
        );
        let acq_boost = env_f("LDDECODE_EFM_TIMING_ACQBOOST", 6.0);
        let step_nominal = decimator.output_rate_hz / bit_rate_hz;
        let eq_taps = std::env::var("LDDECODE_EFM_TIMING_EQTAPS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(eq_taps_default);
        let restore_sync = std::env::var("LDDECODE_EFM_RESTORE_SYNC")
            .map(|v| v != "0")
            .unwrap_or(true);
        let core = TimingCore::new(
            step_nominal,
            kp,
            ki,
            acq_boost,
            0.02,
            0.04,
            0.5,
            0.5,
            CONF_LOWCAP,
            CONF_LEGALISED,
            CONF_RESTORED,
            restore_sync,
            7,
            7,
            2,
            eq_taps,
            1e-4,
            1e-5,
            0.5,
        );
        Self {
            decimator,
            conditioner,
            core,
        }
    }

    pub fn process(&mut self, input: &[i16]) -> Vec<i8> {
        let dec = self.decimator.process(input);
        let cond = self.conditioner.process(&dec);
        self.core.begin();
        if !cond.is_empty() {
            self.core.consume(&cond);
        }
        self.core.out_t.clone()
    }

    pub fn flush(&mut self) -> Vec<i8> {
        self.core.begin();
        self.core.final_flush();
        self.core.out_t.clone()
    }

    pub fn conf_view(&self) -> &[u8] {
        &self.core.out_conf
    }
}
