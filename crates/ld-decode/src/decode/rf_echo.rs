//! RF echo canceller ported from ld-decode 8.0 (`lddecode/rfdecode.py`):
//! `RFDecode._build_echo_inverse`, `_echo_despur`, `_estimate_echo`,
//! `_refine_taps`, `_verify_and_build`, `_echo_reestimate`, `_echo_update`,
//! and the echo hook at the top of `RFDecode.demodblock`.
//!
//! NumPy 2.5 complex128 arithmetic is reproduced bit-for-bit:
//! * multiply: `(fma(ar, br, -(ai*bi)), fma(ar, bi, ai*br))`
//! * divide: Smith ratio form with `scl = 1/(br + bi*rat)` and FMA numerators
//!   (the `1.0 / Hf` scalar-over-array path used by the reference)
//! * `np.abs`: the scaled `m * sqrt(fma(q, q, 1))` form in `spec::np_abs`
//!
//! The reference computes its verification energy over `cep[idx]` where
//! `idx = np.fromiter(set, dtype=int)`; the sum is order-sensitive, so the
//! CPython 3.12 integer-set iteration order is emulated as well.

use rustfft::num_complex::Complex64;

use crate::decode::vits::pairwise_sum_f64;
use crate::ffi_ducc;
use crate::spec::np_abs;

/// Echo auto-detection tuning (opt-in via `--rf_echo_cancel` / `--rf_echo`).
const ECHO_WARMUP: usize = 30; // blocks observed before the first estimate
const ECHO_REEST: usize = 30; // blocks between re-estimates (continuous adaptation)
const ECHO_TAU: usize = 30; // magnitude-EMA memory, in blocks
const ECHO_QMIN: usize = 10; // min quefrency searched
const ECHO_QMAX: usize = 400; // max quefrency searched
const ECHO_SPUR_WIN: usize = 129; // bins; wide median window for spur baseline
const ECHO_SPUR_K: f64 = 5.0; // spur if |mag| > K * wide-median baseline
const ECHO_BASE_WIN: usize = 21; // quefrency window for cepstral envelope baseline
const ECHO_PEAK_K: f64 = 4.0; // echo peak must exceed K * local cepstral baseline
const ECHO_FLOOR_K: f64 = 6.0; // ...and K * the deep-quefrency noise floor
const ECHO_MIN_AMP: f64 = 0.06; // don't correct echoes fainter than this

const ECHO_LOCAL_MARGIN: f64 = 0.4;
const ECHO_HMIN: f64 = 0.25;
const ECHO_REFINE_ITERS: usize = 5;

/// `np.log(float64)` on this platform's NumPy resolves to UCRT `log`, which the
/// project's bit-exact UCRT port implements (`spec.rs` uses the same call).
#[inline]
fn numpy_log(x: f64) -> f64 {
    crate::optimized::ucrt_exp_log::log(x).unwrap_or_else(|| x.ln())
}

/// Python `int(round(d))` (round half to even).
#[inline]
fn round_half_even_to_i64(d: f64) -> i64 {
    d.round_ties_even() as i64
}

/// NumPy complex128 multiply: re = fma(ar, br, -(ai*bi)), im = fma(ar, bi, ai*br).
#[inline]
fn np_cmul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        a.re.mul_add(b.re, -(a.im * b.im)),
        a.re.mul_add(b.im, a.im * b.re),
    )
}

/// NumPy complex128 true divide (`np.true_divide`, scalar numerator 1.0 over a
/// complex128 array): Smith ratio form with FMA numerators and a reciprocal
/// scale, as in NumPy's `loops.c.src` complex division loop.
fn np_cdiv(ar: f64, ai: f64, br: f64, bi: f64) -> Complex64 {
    let abs_br = br.abs();
    let abs_bi = bi.abs();
    if abs_br >= abs_bi {
        if abs_br == 0.0 && abs_bi == 0.0 {
            return Complex64::new(ar / abs_br, ai / abs_bi);
        }
        let rat = bi / br;
        let scl = 1.0 / (br + bi * rat);
        Complex64::new(
            ai.mul_add(rat, ar) * scl,
            (-ar).mul_add(rat, ai) * scl,
        )
    } else {
        let rat = br / bi;
        let scl = 1.0 / (bi + br * rat);
        Complex64::new(
            ar.mul_add(rat, ai) * scl,
            ai.mul_add(rat, -ar) * scl,
        )
    }
}

/// `RFDecode.mirror_spectrum`: whole DFT of a real block from its positive
/// half (rfft length `blocklen/2 + 1`).
fn mirror_spectrum(half: &[Complex64]) -> Vec<Complex64> {
    let nrf = half.len();
    if nrf < 2 {
        return half.to_vec();
    }
    let n = 2 * (nrf - 1);
    let mut whole = vec![Complex64::new(0.0, 0.0); n];
    whole[..nrf].copy_from_slice(half);
    let m = nrf - 2;
    for j in 0..m {
        whole[nrf + j] = half[m - j].conj();
    }
    whole
}

/// Build `h = 1 + sum a_i z^-d_i` as a real impulse response of length blocklen.
fn build_echo_h(blocklen: usize, taps: &[(i64, f64)]) -> Vec<f64> {
    let mut h = vec![0.0; blocklen];
    h[0] = 1.0;
    for &(d, a) in taps {
        if d > 0 && (d as usize) < blocklen {
            h[d as usize] += a;
        }
    }
    h
}

/// `RFDecode._build_echo_inverse`: exact inverse `1 / fft(h)` (manual taps).
fn build_echo_inverse(blocklen: usize, taps: &[(i64, f64)]) -> Vec<Complex64> {
    let h = build_echo_h(blocklen, taps);
    let hf = ffi_ducc::fft_real_full(&h);
    hf.iter()
        .map(|&z| np_cdiv(1.0, 0.0, z.re, z.im))
        .collect()
}

/// `npfft.ifft(x).real` for a **real** float64 input `x`.
///
/// scipy.fft's c2c entry point takes a real-input shortcut (r2c-based forward
/// transform with conjugate reflection); for a real input `x` the inverse is
/// `conj(fft_real_full(x)) / n`, so its real part is `fft_real_full(x).re / n`.
/// This is *not* the same rounding as a full complex c2c with zero imaginary
/// parts (measured: 3304/2048 samples differ), and every `ifft` in the echo
/// reference (`np.log(...)` is real) takes this path.
fn real_ifft_real_part(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    ffi_ducc::fft_real_full(x).iter().map(|z| z.re / n).collect()
}

/// `npfft.ifft(np.log(np.abs(Hf) + 1e-12)).real` (real cepstrum of the
/// log-magnitude spectrum).
fn cepstrum_from_hf(hf: &[Complex64]) -> Vec<f64> {
    let logv: Vec<f64> = hf
        .iter()
        .map(|&z| numpy_log(np_abs(z) + 1e-12))
        .collect();
    real_ifft_real_part(&logv)
}

fn model_cepstrum(blocklen: usize, taps: &[(i64, f64)]) -> Vec<f64> {
    let h = build_echo_h(blocklen, taps);
    let hf = ffi_ducc::fft_real_full(&h);
    cepstrum_from_hf(&hf)
}

/// `np.median` of a float64 vector (plain sort; even length averages the two
/// middle values).
fn median_f64(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// `scipy.ndimage.median_filter(x, size=size, mode="nearest")` for a 1-D
/// vector and odd `size`: each output is the median of the window with
/// out-of-range indices clamped to the edge elements.
fn median_filter_nearest(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    let half = size / 2;
    let mut out = vec![0.0; n];
    if n == 0 {
        return out;
    }
    let mut win: Vec<f64> = Vec::with_capacity(size);
    for i in 0..n {
        win.clear();
        let lo = i as isize - half as isize;
        let hi = i as isize + half as isize;
        for j in lo..=hi {
            let idx = j.clamp(0, n as isize - 1) as usize;
            win.push(x[idx]);
        }
        win.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out[i] = win[half];
    }
    out
}

/// `RFDecode._echo_despur`: replace narrow spectral spurs in the magnitude EMA
/// with a linear interpolation across them, then mirror the positive half so
/// the spectrum stays even.
fn echo_despur(magacc: &[f64]) -> Vec<f64> {
    let mut m = magacc.to_vec();
    let half = m.len() / 2;
    let mut pos = m[..=half].to_vec();
    let base = median_filter_nearest(&pos, ECHO_SPUR_WIN);
    let spur: Vec<bool> = (0..pos.len())
        .map(|i| pos[i] > ECHO_SPUR_K * base[i])
        .collect();
    let mut i = 0usize;
    while i < spur.len() {
        if !spur[i] {
            i += 1;
            continue;
        }
        let lo = i;
        while i + 1 < spur.len() && spur[i + 1] {
            i += 1;
        }
        let hi = i;
        let a = if lo > 0 { pos[lo - 1] } else { pos[hi + 1] };
        let b = if hi + 1 <= half { pos[hi + 1] } else { pos[lo - 1] };
        let xp0 = (lo as isize - 1) as f64;
        let xp1 = (hi + 1) as f64;
        let slope = (b - a) / (xp1 - xp0);
        for k in lo..=hi {
            pos[k] = slope * ((k as f64) - xp0) + a;
        }
        i += 1;
    }
    m[..=half].copy_from_slice(&pos);
    if half >= 1 {
        for j in 0..(half - 1) {
            m[half + 1 + j] = pos[half - 1 - j];
        }
    }
    m
}

/// CPython 3.12 `set` of small non-negative ints, enough to reproduce the
/// iteration order of `np.fromiter(set_of_indices, dtype=int)`. The reference
/// sums `cep[idx] ** 2` over that order, and `np.sum`'s pairwise summation is
/// order-sensitive.
struct PyIntSet {
    table: Vec<Option<usize>>, // empty = no entries
    mask: usize,
    fill: usize,
    used: usize,
}

const PY_LINEAR_PROBES: usize = 9;
const PY_PERTURB_SHIFT: u32 = 5;

impl PyIntSet {
    fn new() -> Self {
        PyIntSet {
            table: vec![None; 8], // PySet_MINSIZE
            mask: 7,
            fill: 0,
            used: 0,
        }
    }

    /// `set_insert_clean`: insert a key known to be absent.
    fn insert_clean(table: &mut [Option<usize>], mask: usize, key: usize) {
        let hash = key;
        let mut perturb = hash;
        let mut i = hash & mask;
        loop {
            let probes = if i + PY_LINEAR_PROBES <= mask {
                PY_LINEAR_PROBES
            } else {
                0
            };
            for j in 0..=probes {
                if table[i + j].is_none() {
                    table[i + j] = Some(key);
                    return;
                }
            }
            perturb >>= PY_PERTURB_SHIFT;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    fn resize(&mut self, minused: usize) {
        let mut newsize = 8usize;
        while newsize <= minused {
            newsize <<= 1;
        }
        let old = std::mem::take(&mut self.table);
        self.table = vec![None; newsize];
        self.mask = newsize - 1;
        self.fill = self.used;
        let mask = self.mask;
        for key in old.into_iter().flatten() {
            Self::insert_clean(&mut self.table, mask, key);
        }
    }

    fn add(&mut self, key: usize) {
        let hash = key;
        let mask = self.mask;
        let mut perturb = hash;
        let mut i = hash & mask;
        loop {
            let probes = if i + PY_LINEAR_PROBES <= mask {
                PY_LINEAR_PROBES
            } else {
                0
            };
            for j in 0..=probes {
                match self.table[i + j] {
                    None => {
                        self.table[i + j] = Some(key);
                        self.fill += 1;
                        self.used += 1;
                        if self.fill * 5 >= self.mask * 3 {
                            let minused = if self.used > 50000 {
                                self.used * 2
                            } else {
                                self.used * 4
                            };
                            self.resize(minused);
                        }
                        return;
                    }
                    Some(k) if k == key => return,
                    Some(_) => {}
                }
            }
            perturb >>= PY_PERTURB_SHIFT;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    fn iter_order(&self) -> Vec<usize> {
        self.table.iter().flatten().copied().collect()
    }
}

/// `RFDecode._estimate_echo`: detect isolated echo delays in the cepstrum.
fn estimate_echo(cep: &[f64]) -> Vec<(i64, f64)> {
    let ac: Vec<f64> = cep.iter().map(|x| x.abs()).collect();
    let floor = median_f64(&ac[80..ECHO_QMAX]);
    if floor <= 0.0 {
        return Vec::new();
    }
    let base = median_filter_nearest(&ac[..ECHO_QMAX + 2], ECHO_BASE_WIN);
    let mut peaks: Vec<(i64, f64)> = Vec::new();
    for k in ECHO_QMIN..ECHO_QMAX {
        if ac[k] > ECHO_FLOOR_K * floor
            && ac[k] > ECHO_PEAK_K * base[k]
            && ac[k] >= ac[k - 1]
            && ac[k] >= ac[k + 1]
        {
            peaks.push((k as i64, cep[k]));
        }
    }
    peaks.sort_by(|a, b| {
        (-a.1.abs())
            .partial_cmp(&(-b.1.abs()))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    peaks.truncate(3);
    peaks
}

/// `RFDecode._refine_taps`: homomorphic Newton steps on the cepstral tap
/// amplitudes.
fn refine_taps(
    blocklen: usize,
    cep: &[f64],
    taps: &[(i64, f64)],
    iters: usize,
) -> Vec<(i64, f64)> {
    if taps.is_empty() {
        return Vec::new();
    }
    let mut refined: Vec<(i64, f64)> = taps
        .iter()
        .filter_map(|&(d, a)| {
            if d > 0 && (d as usize) < blocklen {
                Some((d, a))
            } else {
                None
            }
        })
        .collect();
    for _ in 0..iters {
        let c_model = model_cepstrum(blocklen, &refined);
        refined = refined
            .into_iter()
            .map(|(d, a)| (d, a + (cep[d as usize] - c_model[d as usize])))
            .collect();
    }
    refined
}

/// `RFDecode._verify_and_build`: build the inverse only when the strongest tap
/// is significant, `1/H` is well-conditioned, and the model cancels enough of
/// the local cepstral energy.
fn verify_and_build(
    blocklen: usize,
    cep: &[f64],
    taps: &[(i64, f64)],
    local_margin: f64,
    hmin: f64,
) -> Option<Vec<Complex64>> {
    if taps.is_empty() {
        return None;
    }
    let max_abs = taps.iter().map(|&(_, a)| a.abs()).fold(0.0f64, f64::max);
    if max_abs < ECHO_MIN_AMP {
        return None;
    }
    let h = build_echo_h(blocklen, taps);
    let hf = ffi_ducc::fft_real_full(&h);
    let mut min_abs = f64::INFINITY;
    for &z in &hf {
        let a = np_abs(z);
        if a < min_abs {
            min_abs = a;
        }
    }
    if min_abs < hmin {
        return None;
    }
    let c_model = cepstrum_from_hf(&hf);
    let mut set = PyIntSet::new();
    for &(d, _) in taps {
        for q in [d, 2 * d] {
            for off in -2i64..=2 {
                let k = q + off;
                if k >= ECHO_QMIN as i64 && k < ECHO_QMAX as i64 {
                    set.add(k as usize);
                }
            }
        }
    }
    let idx = set.iter_order();
    let before_vals: Vec<f64> = idx.iter().map(|&k| cep[k] * cep[k]).collect();
    let after_vals: Vec<f64> = idx
        .iter()
        .map(|&k| {
            let diff = cep[k] - c_model[k];
            diff * diff
        })
        .collect();
    let e_before = pairwise_sum_f64(&before_vals);
    let e_after = pairwise_sum_f64(&after_vals);
    if e_before <= 0.0 || e_after >= (1.0 - local_margin) * e_before {
        return None;
    }
    Some(
        hf.iter()
            .map(|&z| np_cdiv(1.0, 0.0, z.re, z.im))
            .collect(),
    )
}

/// RF echo canceller state.
pub(crate) struct RfEcho {
    blocklen: usize,
    auto: bool,
    inv: Option<Vec<Complex64>>,
    accum: Option<Vec<f64>>,  // spur-free RF cepstrum (set at re-estimate)
    magacc: Option<Vec<f64>>, // magnitude-spectrum EMA
    n: usize,
}

impl RfEcho {
    /// Manual mode: taps are `(delay_samples, amplitude)`. Empty taps leave the
    /// canceller inactive (the reference never enters the echo path for an
    /// empty `--rf_echo` list).
    pub(crate) fn manual(taps: &[(f64, f64)], blocklen: usize) -> Self {
        let inv = if taps.is_empty() {
            None
        } else {
            let converted: Vec<(i64, f64)> = taps
                .iter()
                .map(|&(d, a)| (round_half_even_to_i64(d), a))
                .collect();
            Some(build_echo_inverse(blocklen, &converted))
        };
        RfEcho {
            blocklen,
            auto: false,
            inv,
            accum: None,
            magacc: None,
            n: 0,
        }
    }

    /// Auto mode (`--rf_echo_cancel`): stateful across the stream of blocks.
    /// The reference runs auto mode serially, so one instance observes every
    /// block in order.
    pub(crate) fn auto(blocklen: usize) -> Self {
        RfEcho {
            blocklen,
            auto: true,
            inv: None,
            accum: None,
            magacc: None,
            n: 0,
        }
    }

    pub(crate) fn is_auto(&self) -> bool {
        self.auto
    }

    /// `RFDecode._echo_update` + `_echo_reestimate`: observe one raw block's
    /// whole spectrum (before the inverse is applied).
    fn echo_update(&mut self, whole: &[Complex64]) {
        let m: Vec<f64> = whole.iter().map(|&z| np_abs(z)).collect();
        self.n += 1;
        match &mut self.magacc {
            None => {
                self.magacc = Some(m);
            }
            Some(acc) => {
                let w = 1.0 / (self.n.min(ECHO_TAU) as f64);
                let one_minus_w = 1.0 - w;
                for i in 0..acc.len() {
                    let scaled = acc[i] * one_minus_w;
                    acc[i] = scaled + w * m[i];
                }
            }
        }
        let n = self.n;
        if n >= ECHO_WARMUP && (n == ECHO_WARMUP || (n % ECHO_REEST) == 0) {
            self.echo_reestimate();
        }
    }

    fn echo_reestimate(&mut self) {
        let magacc = match &self.magacc {
            Some(m) => m.clone(),
            None => return,
        };
        let mag = echo_despur(&magacc);
        let logv: Vec<f64> = mag.iter().map(|&x| numpy_log(x + 1e-9)).collect();
        let accum: Vec<f64> = real_ifft_real_part(&logv);
        let raw_taps = estimate_echo(&accum);
        let taps = refine_taps(self.blocklen, &accum, &raw_taps, ECHO_REFINE_ITERS);
        let was_off = self.inv.is_none();
        let new_inv = verify_and_build(
            self.blocklen,
            &accum,
            &taps,
            ECHO_LOCAL_MARGIN,
            ECHO_HMIN,
        );
        let now_on = new_inv.is_some();
        self.accum = Some(accum);
        self.inv = new_inv;
        if was_off && now_on {
            let joined = taps
                .iter()
                .map(|(d, a)| format!("{}:{:.3}", d, a))
                .collect::<Vec<_>>()
                .join(", ");
            tracing::info!("RF echo detected - cancelling taps {}", joined);
        }
    }

    /// Process one block's positive RF half spectrum (complex128, length
    /// `blocklen/2 + 1`). Mirrors `demodblock`: in auto mode the raw magnitude
    /// EMA is always updated; when an inverse is active (manual taps, or auto
    /// after a verified detection) the corrected positive half is returned,
    /// otherwise `None` leaves the block unchanged.
    pub(crate) fn apply(&mut self, half: &[Complex64]) -> Option<Vec<Complex64>> {
        if !self.auto && self.inv.is_none() {
            return None;
        }
        let whole = mirror_spectrum(half);
        if self.auto {
            self.echo_update(&whole);
        }
        let inv = self.inv.as_ref()?;
        let nrf = half.len();
        Some(
            whole
                .iter()
                .zip(inv.iter())
                .take(nrf)
                .map(|(&w, &f)| np_cmul(w, f))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 2048;
    const NRF: usize = N / 2 + 1;
    const A1: f64 = 0.14;
    const A2: f64 = -0.09;
    // cos/sin of -2*pi*D/N for D = 64 and D = 150 (repr from the reference run).
    const S1: (f64, f64) = (0.9807852804032304, -0.19509032201612825);
    const S2: (f64, f64) = (0.8959662497561852, -0.4441221445704292);

    fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
        for &x in bytes {
            *h ^= x as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    }

    fn hash_f64s(v: &[f64]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for x in v {
            fnv_bytes(&mut h, &x.to_bits().to_le_bytes());
        }
        h
    }

    fn hash_c128(v: &[Complex64]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for z in v {
            fnv_bytes(&mut h, &z.re.to_bits().to_le_bytes());
            fnv_bytes(&mut h, &z.im.to_bits().to_le_bytes());
        }
        h
    }

    fn cmul_plain(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
    }

    /// Deterministic synthetic positive half-spectrum, identical to the
    /// generator used to produce the reference goldens (pure IEEE double
    /// arithmetic in the same order, so both sides see bit-identical input).
    fn make_half(b: usize) -> Vec<Complex64> {
        let mut state: u32 = 0x9E37_79B9u32 ^ ((b as u32).wrapping_mul(0x85EB_CA6B));
        let mut z1 = (1.0f64, 0.0f64);
        let mut z2 = (1.0f64, 0.0f64);
        let mut out = Vec::with_capacity(NRF);
        for k in 0..NRF {
            let hr = (1.0 + A1 * z1.0) + A2 * z2.0;
            let hi = A1 * z1.1 + A2 * z2.1;
            let abs_h = (hr * hr + hi * hi).sqrt();
            let frac = (k as f64) / (NRF as f64);
            let base = 1.0e5 * (1.0 + 0.5 * frac);
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((state >> 8) as f64) / 16777216.0;
            let noise = 0.95 + 0.10 * u;
            let mut mag = (base * abs_h) * noise;
            if (300..=301).contains(&k) || k == 640 {
                mag = mag * 25.0;
            }
            let (c, s) = match k & 3 {
                0 => (mag, 0.0),
                1 => (0.0, mag),
                2 => (-mag, 0.0),
                _ => (0.0, -mag),
            };
            out.push(Complex64::new(c, s));
            z1 = cmul_plain(z1, S1);
            z2 = cmul_plain(z2, S2);
        }
        out
    }

    #[test]
    fn input_generator_matches_reference() {
        assert_eq!(hash_c128(&make_half(1)), 0x01f72ede128d3eaf);
        assert_eq!(hash_c128(&make_half(130)), 0x69737cc08f798df5);
    }

    #[test]
    fn manual_mode_matches_reference() {
        // Delays exercise Python round-half-even (20.6 -> 21, 56.5 -> 56,
        // 100.5 -> 100, 0.4 -> 0 dropped) and out-of-range delays (N+5 dropped).
        let taps = [
            (20.6, 0.12),
            (56.5, -0.04),
            (100.5, -0.3),
            (0.4, 0.5),
            (N as f64 + 5.0, 0.2),
            (37.0, 0.07),
        ];
        let mut echo = RfEcho::manual(&taps, N);
        assert!(!echo.is_auto());
        let inv = echo.inv.as_ref().expect("manual taps build an inverse");
        assert_eq!(hash_c128(inv), 0x3a4cc60926e2e505);
        let out = echo.apply(&make_half(1)).expect("manual inverse is applied");
        assert_eq!(out.len(), NRF);
        assert_eq!(hash_c128(&out), 0x2dc170a202fb7e2c);

        // Empty manual taps: inactive no-op, like the reference skipping the
        // echo path for an empty --rf_echo list.
        let mut empty = RfEcho::manual(&[], N);
        assert!(empty.inv.is_none());
        assert!(empty.apply(&make_half(1)).is_none());
    }

    fn py_set_order(ds: &[i64]) -> Vec<usize> {
        let mut set = PyIntSet::new();
        for &d in ds {
            for q in [d, 2 * d] {
                for off in -2i64..=2 {
                    let k = q + off;
                    if k >= ECHO_QMIN as i64 && k < ECHO_QMAX as i64 {
                        set.add(k as usize);
                    }
                }
            }
        }
        set.iter_order()
    }

    #[test]
    fn python_set_iteration_order_matches_reference() {
        assert_eq!(py_set_order(&[20]), vec![38, 39, 40, 41, 42, 18, 19, 20, 21, 22]);
        assert_eq!(
            py_set_order(&[20, 60, 120]),
            vec![
                18, 19, 20, 21, 22, 38, 39, 40, 41, 42, 58, 59, 60, 61, 62, 238, 239, 240, 241,
                242, 118, 119, 120, 121, 122
            ]
        );
        assert_eq!(
            py_set_order(&[13, 57, 199]),
            vec![
                11, 12, 13, 14, 15, 396, 397, 398, 399, 24, 25, 26, 27, 28, 55, 56, 57, 58, 59,
                197, 198, 199, 200, 201, 112, 113, 114, 115, 116
            ]
        );
        assert_eq!(
            py_set_order(&[11, 22, 44]),
            vec![10, 11, 12, 13, 20, 21, 22, 23, 24, 42, 43, 44, 45, 46, 86, 87, 88, 89, 90]
        );
        assert_eq!(
            py_set_order(&[27, 64, 150, 300]),
            vec![
                128, 129, 130, 148, 149, 150, 151, 152, 25, 26, 27, 28, 29, 298, 299, 300, 301,
                302, 52, 53, 54, 55, 56, 62, 63, 64, 65, 66, 126, 127
            ]
        );
    }

    #[test]
    fn despur_matches_reference() {
        let whole = mirror_spectrum(&make_half(7));
        let magacc: Vec<f64> = whole.iter().map(|&z| np_abs(z)).collect();
        let out = echo_despur(&magacc);
        assert_eq!(out.len(), N);
        assert_eq!(hash_f64s(&out), 0x57854c3771d9a7fa);
    }

    #[test]
    fn auto_mode_matches_reference() {
        #[rustfmt::skip]
        let expected: [Option<u64>; 130] = [
            None, None, None, None, None,
            None, None, None, None, None,
            None, None, None, None, None,
            None, None, None, None, None,
            None, None, None, None, None,
            None, None, None, None, Some(0xa5b5d75ffc1edd80),
            Some(0x6523e9f359b5dac0), Some(0x964730477a508801), Some(0xd1bec9a6dca22588), Some(0x9c3fb77a49512edb), Some(0xc36d8f88eb3cbccf),
            Some(0x39d771071fae43f8), Some(0xd53782e6a408f87d), Some(0x76aa7c2da0e302f4), Some(0x1779e5cf560a52ce), Some(0xf6791013ae9e4fea),
            Some(0x86dd05636096a16b), Some(0x0286264af10ed678), Some(0x6b948c60492f257c), Some(0xf4fab7e5d6274bd8), Some(0xf89e7c61c83f3f37),
            Some(0x916365d3d67fff09), Some(0xdfbe4f98cdd6c226), Some(0xa0185d1df4a988fa), Some(0xb865f2e32220100a), Some(0xe1a88773070d896b),
            Some(0x603f93bf8dfdf8aa), Some(0x695d82170fb03823), Some(0x057bfd18a11fc57f), Some(0x733f391dba98d784), Some(0x0e89f9a440d91495),
            Some(0xdd24c66a3d504c8c), Some(0x990bbd53793c1ab8), Some(0x774b732aba337058), Some(0xe824badd65d864ab), Some(0x6fd6b994970f38c3),
            Some(0x269ec91c148bc297), Some(0xc3738b34e118e0b5), Some(0xc9785d90dd0b1247), Some(0x5201a06188806915), Some(0x7fff2d01ce0c2251),
            Some(0x45b76206f61e7509), Some(0x9b805102708b916e), Some(0x246cc206ec24af66), Some(0xc646e60f0a28ac15), Some(0x9f559b5d8d4c5b8a),
            Some(0xfba1b213bb0b0483), Some(0xe04d32e7666cc6bb), Some(0x42d31be0227a2590), Some(0x5bc28f748ff683bd), Some(0xeba70686f51042a0),
            Some(0xc14dc61ae4a5cec0), Some(0xbb8bacb0ee529ad2), Some(0x6b0c3b1ef4d7ab63), Some(0xa120e7d549ca8676), Some(0x4f35cea800dfd76b),
            Some(0xf0c972c8fda722bb), Some(0x0272c10afa747990), Some(0xc9627b38861d80a9), Some(0x32385aad1e50e35e), Some(0x233a3298409cdc64),
            Some(0x2cf90f177e59ddd2), Some(0x5cc26ef25a5a251f), Some(0x1f1c8498b671184b), Some(0xcaacefae8cc81fea), Some(0x30ce1e2a2c78ba8d),
            Some(0x6d69290881124856), Some(0x5ef19dd459382fe5), Some(0x7c0f6e46d691d4ad), Some(0xa16664a783edb934), Some(0xaab204fc39da750f),
            Some(0x4cbce8db02f29715), Some(0x07b11efba5e9c649), Some(0x59bedbcd091a21a2), Some(0x5ddb131c04594dde), Some(0x3820bc26766ef6a6),
            Some(0xf9689aa49494c304), Some(0xa1ce539af37ca5e8), Some(0xa552c0e71e917589), Some(0x5848709f6c30b480), Some(0xd3ee5410d4d44167),
            Some(0xfb432318ad2a94db), Some(0x0b6923c85c4d7a8f), Some(0xb01f7b04ea157d64), Some(0x3f0916f50cfc6b26), Some(0x94cf893f946715d5),
            Some(0x21d0283e75e0be9e), Some(0x51b22b74076515c1), Some(0xb709da19340b40a4), Some(0x4ceac89bd749e8bc), Some(0x16f2fa5001e76065),
            Some(0xdcd911c56bbe9932), Some(0xb955c939c8aa51ff), Some(0x18e9bbc8efb04b7a), Some(0xbab0810deb0ec0d2), Some(0x33400b7ec07a5b30),
            Some(0x61949586a6cc862d), Some(0xf8da25f048918276), Some(0xf32c2b1af544e355), Some(0x922ffeeff4655f6e), Some(0x462ff13da13c8aba),
            Some(0x459871fc9ac793a6), Some(0x5c47be2cadd399ca), Some(0x7ad519cec964893f), Some(0x3026ca2f94292768), Some(0xea62ea7d07638baf),
        ];

        let mut echo = RfEcho::auto(N);
        assert!(echo.is_auto());
        for b in 1..=130usize {
            let half = make_half(b);
            let out = echo.apply(&half);
            let got = out.as_ref().map(|v| hash_c128(v));
            match b {
                30 => {
                    assert_eq!(hash_f64s(echo.magacc.as_ref().unwrap()), 0x5dfbebe64d7a3af5);
                    assert_eq!(hash_f64s(echo.accum.as_ref().unwrap()), 0xa3ab048adb06fe5f);
                }
                60 => {
                    assert_eq!(hash_f64s(echo.magacc.as_ref().unwrap()), 0xbb2d8459599fdc70);
                    assert_eq!(hash_f64s(echo.accum.as_ref().unwrap()), 0x7b16c07e5c74adbc);
                }
                90 => {
                    assert_eq!(hash_f64s(echo.magacc.as_ref().unwrap()), 0x0b2d54bb2f22a130);
                    assert_eq!(hash_f64s(echo.accum.as_ref().unwrap()), 0x28bcb77d7e6dc0ad);
                }
                120 => {
                    assert_eq!(hash_f64s(echo.magacc.as_ref().unwrap()), 0x66de68c17106580c);
                    assert_eq!(hash_f64s(echo.accum.as_ref().unwrap()), 0x94ac17ba57260fae);
                }
                _ => {}
            }
            assert_eq!(got, expected[b - 1], "block {b} corrected-half hash");
        }
        assert_eq!(echo.n, 130);
        assert_eq!(hash_f64s(echo.magacc.as_ref().unwrap()), 0xff09a0363b728d2e);
        assert_eq!(hash_f64s(echo.accum.as_ref().unwrap()), 0x94ac17ba57260fae);
        assert_eq!(hash_c128(echo.inv.as_ref().unwrap()), 0x42f48b702cb88cf1);

        // Estimator, Newton refinement and verification results at the final
        // state, bit-for-bit against the reference run.
        let accum = echo.accum.as_ref().unwrap();
        let est = estimate_echo(accum);
        let est_bits: Vec<(i64, u64)> = est.iter().map(|&(d, a)| (d, a.to_bits())).collect();
        assert_eq!(
            est_bits,
            vec![
                (64, 0x3fb1e8b392d3a6ca),
                (150, 0xbfa7091e58c4daa8),
                (214, 0x3f79a00bb8a1e3db),
            ]
        );
        let refined = refine_taps(N, accum, &est, ECHO_REFINE_ITERS);
        let ref_bits: Vec<(i64, u64)> = refined.iter().map(|&(d, a)| (d, a.to_bits())).collect();
        assert_eq!(
            ref_bits,
            vec![
                (64, 0x3fc1a110c48869f2),
                (150, 0xbfb6acf9df61de39),
                (214, 0x3f5f1468a6a4ab0c),
            ]
        );
        let verified = verify_and_build(N, accum, &refined, ECHO_LOCAL_MARGIN, ECHO_HMIN)
            .expect("reference detects the synthetic echo");
        assert_eq!(hash_c128(&verified), 0x42f48b702cb88cf1);
    }

    #[test]
    fn auto_no_echo_stays_off() {
        let mut echo = RfEcho::auto(1024);
        let half = vec![Complex64::new(1.0, 0.0); 513];
        for _ in 0..70 {
            assert!(echo.apply(&half).is_none());
        }
        assert!(echo.inv.is_none());
        // verify_and_build rejects taps below _ECHO_MIN_AMP.
        let cep = vec![0.0; 1024];
        assert!(verify_and_build(1024, &cep, &[(20, 0.05)], 0.4, 0.25).is_none());
        assert!(verify_and_build(1024, &cep, &[], 0.4, 0.25).is_none());
    }
}
