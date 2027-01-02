//! 8.0 per-field measurement code (port of metrics.py / dsp.py helpers).
#![allow(dead_code)]

use crate::decode::field::Field;
use crate::decode::pairwise_sum_f64;
use super::lapack_lsq;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

pub(crate) fn hanning(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    // `np.hanning(M)`: n = arange(1-M, M, 2); 0.5 + 0.5*cos(pi*n/(M-1)).
    let m = n as f64;
    (0..n)
        .map(|i| {
            let k = (1 - n as i64 + 2 * i as i64) as f64;
            0.5 + 0.5 * (std::f64::consts::PI * k / (m - 1.0)).cos()
        })
        .collect()
}

fn mean_np(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        pairwise_sum_f64(v) / v.len() as f64
    }
}

/// `np.abs` of a complex value (numpy 2.x `simd_cabsolute`):
/// `larger * sqrt(fma(ratio, ratio, 1))`, `ratio = smaller / larger`.
fn cabs_np(c: Complex64) -> f64 {
    let ar = c.re.abs();
    let ai = c.im.abs();
    let (la, sm) = if ar >= ai { (ar, ai) } else { (ai, ar) };
    if la == 0.0 {
        return 0.0;
    }
    let ratio = sm / la;
    ratio.mul_add(ratio, 1.0).sqrt() * la
}

/// `np.std(v)` (ddof=0): mean, squared deviations, mean, sqrt.
fn std_np(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let m = mean_np(v);
    let sq: Vec<f64> = v
        .iter()
        .map(|&x| {
            let d = x - m;
            d * d
        })
        .collect();
    (pairwise_sum_f64(&sq) / v.len() as f64).sqrt()
}

pub(crate) fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

pub(crate) fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = (sorted.len() - 1) as f64 * q;
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] + (idx - lo as f64) * (sorted[hi] - sorted[lo])
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn var_pop(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let m = mean(v);
    v.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64
}

fn std_pop(v: &[f64]) -> f64 {
    var_pop(v).sqrt()
}

thread_local! {
    /// One planner per thread, so repeated small FFTs (the multiburst window
    /// scan runs ~100 of length 44 per line) reuse their plans instead of
    /// factoring and building twiddles for every call. Plans are deterministic
    /// for a given length, so the output is bit-identical to a fresh planner.
    static FFT_PLANNER: std::cell::RefCell<FftPlanner<f64>> =
        std::cell::RefCell::new(FftPlanner::new());
}

fn fft_complex(x: &mut [Complex64], inverse: bool) {
    let fft = FFT_PLANNER.with(|p| {
        let mut planner = p.borrow_mut();
        if inverse {
            planner.plan_fft_inverse(x.len())
        } else {
            planner.plan_fft_forward(x.len())
        }
    });
    fft.process(x);
    if inverse {
        let n = x.len() as f64;
        for c in x.iter_mut() {
            *c /= n;
        }
    }
}

fn rfft_mag(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut buf: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    fft_complex(&mut buf, false);
    (0..=n / 2).map(|k| buf[k].norm()).collect()
}

/// Port of `dsp.carrier_amplitude`.
pub(crate) fn carrier_amplitude(segment: &[f32], fs_hz: f64) -> Option<f64> {
    let n = segment.len();
    if n < 64 {
        return None;
    }
    let x0: Vec<f64> = segment.iter().map(|&v| f64::from(v)).collect();
    let m0 = mean(&x0);
    let w = hanning(n);
    let mut buf: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new((x0[i] - m0) * w[i], 0.0))
        .collect();
    fft_complex(&mut buf, false);
    let lo = 5.0e6;
    let hi = 12.0e6;
    for k in 0..n {
        let freq = if k <= n / 2 {
            k as f64 * fs_hz / n as f64
        } else {
            (k as f64 - n as f64) * fs_hz / n as f64
        };
        if freq < lo || freq > hi {
            buf[k] = Complex64::new(0.0, 0.0);
        } else {
            buf[k] *= 2.0;
        }
    }
    fft_complex(&mut buf, true);
    let a = n / 4;
    let b = 3 * n / 4;
    let mut p = Vec::with_capacity(b - a);
    for i in a..b {
        let ww = w[i] * w[i];
        p.push(buf[i].norm_sqr() / ww);
    }
    let m = mean(&p);
    let v = var_pop(&p);
    if m <= 0.0 || m * m <= v {
        return None;
    }
    Some((m * m - v).powf(0.25))
}

/// Port of `dsp.tone_sideband_powers`.
pub(crate) fn tone_sideband_powers(
    segments: &[&[f32]],
    fs_hz: f64,
    carrier_hz: f64,
    tone_hz: f64,
) -> Option<(f64, f64, f64, f64)> {
    if segments.is_empty() || segments[0].len() < 16 {
        return None;
    }
    let n = segments.iter().map(|s| s.len()).min().unwrap();
    let w = hanning(n);
    let wsum: f64 = w.iter().sum();
    let lo = carrier_hz - tone_hz;
    let hi = carrier_hz + tone_hz;
    let probe = 1.0e6;
    let freqs = [lo, hi, lo - probe, lo + probe, hi - probe, hi + probe];
    let mut basis = vec![vec![Complex64::new(0.0, 0.0); n]; 6];
    for (fi, &f) in freqs.iter().enumerate() {
        for i in 0..n {
            let t = i as f64 / fs_hz;
            let ang = -2.0 * std::f64::consts::PI * f * t;
            let sc = w[i] * 2.0 / wsum;
            basis[fi][i] = Complex64::new(sc * ang.cos(), sc * ang.sin());
        }
    }
    let mut pacc = [0.0f64; 6];
    for seg in segments {
        let x0: Vec<f64> = seg[..n].iter().map(|&v| f64::from(v)).collect();
        let m0 = mean(&x0);
        for fi in 0..6 {
            let mut sum = Complex64::new(0.0, 0.0);
            for i in 0..n {
                sum += Complex64::new(x0[i] - m0, 0.0) * basis[fi][i];
            }
            pacc[fi] += sum.norm_sqr();
        }
    }
    let p: Vec<f64> = pacc.iter().map(|&v| v / segments.len() as f64).collect();
    let noise_lo = 0.5 * (p[2] + p[3]);
    let noise_hi = 0.5 * (p[4] + p[5]);
    Some((p[0] - noise_lo, p[1] - noise_hi, noise_lo, noise_hi))
}

const SIDEBAND_LINES: std::ops::Range<usize> = 20..250;

fn tone_sideband_ratio(
    field: &Field,
    window_us: (f64, f64),
    carrier_hz: f64,
    tone_hz: f64,
) -> Option<f64> {
    let (b0, b1) = window_us;
    let delay = field.spec.delays.video_sync as usize;
    let mut segs: Vec<&[f32]> = Vec::new();
    let raw = &field.data.input;
    for line in SIDEBAND_LINES {
        if line + field.lineoffset >= field.linelocs.len() {
            break;
        }
        let sl = field.lineslice(line, Some(b0), Some(b1 - b0), None, 0.0);
        if sl.0 >= delay && sl.1.checked_sub(delay).map_or(false, |e| e <= raw.len()) {
            segs.push(&raw[sl.0 - delay..sl.1 - delay]);
        }
    }
    if segs.is_empty() {
        return None;
    }
    let (lower, upper, lower_noise, upper_noise) =
        tone_sideband_powers(&segs, field.spec.freq_hz, carrier_hz, tone_hz)?;
    if lower < 1.0 * lower_noise || upper < 1.0 * upper_noise {
        return None;
    }
    Some((lower / upper).sqrt())
}

pub(crate) fn burst_sideband_ratio(field: &Field) -> Option<f64> {
    let [b0, b1] = field.spec.sys_color_burst_us;
    tone_sideband_ratio(
        field,
        (b0 + 0.2, b1 - 0.2),
        field.levels.ire0,
        field.spec.sys_fsc_mhz * 1.0e6,
    )
}

pub(crate) fn pilot_sideband_ratio(field: &Field) -> Option<f64> {
    if !field.spec.sys.pal {
        return None;
    }
    tone_sideband_ratio(
        field,
        (0.8, 4.3),
        field.levels.iretohz(field.levels.vsync_ire),
        field.spec.sys.pilot_mhz * 1.0e6,
    )
}

fn output_to_ire_row(field: &Field, sl: (usize, usize)) -> Option<Vec<f64>> {
    if sl.1 > field.dspicture.len() || sl.1 <= sl.0 || sl.0 >= field.dspicture.len() {
        return None;
    }
    Some(
        field.dspicture[sl.0..sl.1]
            .iter()
            .map(|&v| field.output_to_ire(f64::from(v)))
            .collect(),
    )
}

/// Port of `metrics.measure_its_2t_ratio`.
pub(crate) fn measure_its_2t_ratio(field: &Field) -> Option<(f64, usize)> {
    let pal = field.spec.sys.pal;
    let (bar_win, base_win, pulse_win, def_lines): ((f64, f64), (f64, f64), (f64, f64), [usize; 3]) =
        if pal {
            ((13.0, 19.0), (22.2, 24.4), (24.4, 26.4), [19, 18, 20])
        } else {
            ((18.0, 28.0), (31.0, 33.0), (33.0, 35.0), [20, 19, 13])
        };
    for &line in &def_lines {
        let seg = |w: (f64, f64)| -> Option<Vec<f64>> {
            let sl = field.lineslice_tbc(line, Some(w.0), Some(w.1 - w.0));
            output_to_ire_row(field, sl)
        };
        let (baseline_seg, bar_seg, pulse_seg) = match (seg(base_win), seg(bar_win), seg(pulse_win)) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => continue,
        };
        if pulse_seg.len() < 8 || bar_seg.len() < 8 || baseline_seg.len() < 8 {
            continue;
        }
        let baseline = median(baseline_seg.clone());
        let bar = median(bar_seg.clone()) - baseline;
        if !(80.0..=125.0).contains(&bar) || baseline.abs() > 6.0 {
            continue;
        }
        if std_pop(&bar_seg) > 0.15 * bar || std_pop(&baseline_seg) > 0.15 * bar {
            continue;
        }
        let np = pulse_seg.len();
        let mut sm = vec![0.0; np];
        for i in 0..np {
            let a = if i > 0 { pulse_seg[i - 1] } else { 0.0 };
            let b = if i + 1 < np { pulse_seg[i + 1] } else { 0.0 };
            sm[i] = 0.25 * a + 0.5 * pulse_seg[i] + 0.25 * b;
        }
        let mut besti = 0usize;
        let mut bestv = f64::NEG_INFINITY;
        for i in 1..np.saturating_sub(1) {
            if sm[i] > bestv {
                bestv = sm[i];
                besti = i;
            }
        }
        let pk = besti;
        if pk == 0 || pk == np - 1 {
            continue;
        }
        let (a, b, c) = (pulse_seg[pk - 1], pulse_seg[pk], pulse_seg[pk + 1]);
        let denom = a - 2.0 * b + c;
        let peak = if denom >= 0.0 {
            b
        } else {
            b - 0.125 * (a - c) * (a - c) / denom
        };
        let pulse = peak - baseline;
        let ratio = pulse / bar;
        if !(0.5..=1.6).contains(&ratio) {
            continue;
        }
        let half = baseline + pulse / 2.0;
        let width = pulse_seg.iter().filter(|&&v| v > half).count();
        let had_ns = width as f64 / field.spec.sys_outfreq * 1000.0;
        if !(80.0..=400.0).contains(&had_ns) {
            continue;
        }
        let mut tails: Vec<f64> = Vec::new();
        let ta = (pk as i64 - 6).max(0) as usize;
        tails.extend_from_slice(&pulse_seg[..ta]);
        if pk + 7 < np {
            tails.extend_from_slice(&pulse_seg[pk + 7..]);
        }
        if tails.len() < 8 {
            continue;
        }
        let tail_abs: Vec<f64> = tails.iter().map(|&v| (v - baseline).abs()).collect();
        if median(tail_abs) > 0.15 * pulse {
            continue;
        }
        return Some((ratio, line));
    }
    None
}

/// Port of `metrics.measure_its_white_level`: the ITS white bar above its
/// blanking baseline, in IRE, read from the line `measure_its_2t_ratio`
/// accepts. Returns (level_ire, line).
pub(crate) fn measure_its_white_level(field: &Field) -> Option<(f64, usize)> {
    let found = measure_its_2t_ratio(field)?;
    let line = found.1;
    let pal = field.spec.sys.pal;
    let (bar_win, base_win) = if pal {
        ((13.0, 19.0), (22.2, 24.4))
    } else {
        ((18.0, 28.0), (31.0, 33.0))
    };
    let median_win = |w: (f64, f64)| -> Option<f64> {
        let sl = field.lineslice_tbc(line, Some(w.0), Some(w.1 - w.0));
        let row = output_to_ire_row(field, sl)?;
        if row.is_empty() {
            return None;
        }
        Some(median(row))
    };
    Some((median_win(bar_win)? - median_win(base_win)?, line))
}

/// Port of `decoder.measure_staircase_linearity`: the modulated staircase's
/// linearity slope from `dspicture`. Returns (slope_per_ire, treads, line).
pub(crate) fn measure_staircase_linearity(field: &Field) -> Option<(f64, usize, usize)> {
    let pal = field.spec.sys.pal;
    let (default_lines, on_first): (&[usize], bool) = if pal {
        (&[19, 18, 20], false)
    } else {
        (&[20, 19, 13], true)
    };
    if field.is_first_field() != on_first || field.dspicture.is_empty() {
        return None;
    }
    let fs_mhz = field.spec.sys_outfreq;
    for &line in default_lines {
        let sl = field.lineslice_tbc(line, None, None);
        let Some(row) = output_to_ire_row(field, sl) else {
            continue;
        };
        if let Some((slope, treads)) = staircase_linearity(&row, fs_mhz) {
            return Some((slope, treads, line));
        }
    }
    None
}

fn conv_same_real(x: &[f64], k: &[f64]) -> Vec<f64> {
    let n = x.len();
    let kn = k.len();
    let off = (kn - 1) / 2;
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..kn {
            let idx = i as i64 + off as i64 - j as i64;
            if idx >= 0 && (idx as usize) < n {
                s += x[idx as usize] * k[j];
            }
        }
        out[i] = s;
    }
    out
}

fn conv_same_complex(x: &[Complex64], k: &[f64]) -> Vec<Complex64> {
    let n = x.len();
    let kn = k.len();
    let off = (kn - 1) / 2;
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    for i in 0..n {
        let mut s = Complex64::new(0.0, 0.0);
        for j in 0..kn {
            let idx = i as i64 + off as i64 - j as i64;
            if idx >= 0 && (idx as usize) < n {
                s += x[idx as usize] * k[j];
            }
        }
        out[i] = s;
    }
    out
}

/// Port of `metrics.staircase_linearity`.
pub(crate) fn staircase_linearity(line_ire: &[f64], fs_mhz: f64) -> Option<(f64, usize)> {
    let x = line_ire;
    let n = x.len();
    if n < 64 {
        return None;
    }
    let luma = conv_same_real(x, &[0.25; 4]);
    let rot: Vec<Complex64> = (0..n)
        .map(|k| {
            let ang = -0.5 * std::f64::consts::PI * k as f64;
            (x[k] - luma[k]) * Complex64::new(ang.cos(), ang.sin())
        })
        .collect();
    let chroma = conv_same_complex(&rot, &vec![1.0 / 16.0; 16]);
    let env: Vec<f64> = chroma
        .iter()
        .map(|c| 2.0 * c.norm())
        .collect();
    let mut sorted = env.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let peak = percentile(&sorted, 0.99);
    if !(8.0..=60.0).contains(&peak) {
        return None;
    }
    let smooth = conv_same_real(&luma, &vec![1.0 / 12.0; 12]);
    let mut flat = vec![false; n];
    for i in 3..n.saturating_sub(3) {
        if i + 6 < n {
            flat[i] = (smooth[i + 6] - smooth[i]).abs() < 2.0;
        }
    }
    let good: Vec<bool> = (0..n).map(|i| env[i] > 0.6 * peak && flat[i]).collect();
    let min_run = (1.2 * fs_mhz) as usize;
    let trim = (0.25 * fs_mhz) as usize;
    let mut lumas = Vec::new();
    let mut amps = Vec::new();
    let mut i = 0;
    while i < n {
        if !good[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && good[j] {
            j += 1;
        }
        if j - i > min_run {
            let a = i + trim;
            let b = j - trim;
            if b > a && b <= n {
                lumas.push(mean(&luma[a..b]));
                let mut e = env[a..b].to_vec();
                e.sort_by(|x, y| x.total_cmp(y));
                amps.push(median(e));
            }
        }
        i = j;
    }
    if lumas.len() < 5 {
        return None;
    }
    let lmin = lumas.iter().cloned().fold(f64::INFINITY, f64::min);
    let lmax = lumas.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let amin = amps.iter().cloned().fold(f64::INFINITY, f64::min);
    let amax = amps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if lmax - lmin < 60.0 || amin < 5.0 || amax > 50.0 {
        return None;
    }
    let (slope, intercept) = polyfit_1(&lumas, &amps);
    let at_50 = intercept + 50.0 * slope;
    if at_50 <= 5.0 {
        return None;
    }
    let per_ire = slope / at_50;
    if per_ire.abs() > 0.01 {
        return None;
    }
    Some((per_ire, lumas.len()))
}

/// NumPy `np.polyfit(x, y, 1)` bit for bit: Vandermonde [x, 1] with column
/// scaling, then `np.linalg.lstsq` (OpenBLAS DGELSD emulation), then the
/// coefficients divided back by the column scales.
pub(crate) fn polyfit_1(x: &[f64], y: &[f64]) -> (f64, f64) {
    let m = x.len();
    let mut s0 = -0.0f64;
    for &v in x {
        s0 += v * v;
    }
    let scale0 = s0.sqrt();
    let scale1 = (m as f64).sqrt();
    let mut a_col = vec![0.0f64; 2 * m];
    for i in 0..m {
        a_col[i] = x[i] / scale0;
        a_col[m + i] = 1.0 / scale1;
    }
    let c = lapack_lsq::lstsq_m2(&a_col, y, m);
    (c[0] / scale0, c[1] / scale1)
}

fn multiburst_window_scan(y: &[f64], fs_mhz: f64, wlen: usize, step: usize) -> Vec<(f64, f64, f64)> {
    if y.len() < wlen {
        return Vec::new();
    }
    let nwin = (y.len() - wlen) / step;
    if nwin == 0 {
        return Vec::new();
    }
    let win = hanning(wlen);
    let mut out = Vec::new();
    for wi in 0..nwin {
        let start = wi * step;
        let seg = &y[start..start + wlen];
        let m = mean_np(seg);
        let wd: Vec<f64> = seg.iter().map(|&v| v - m).collect();
        let pp = 2.0 * 2.0f64.sqrt() * std_np(&wd);
        if pp < 12.0 {
            continue;
        }
        let xw: Vec<f64> = wd.iter().zip(&win).map(|(&a, &b)| a * b).collect();
        let spec: Vec<f64> = crate::optimized::numpy_fft::rfft_real_44(&xw)
            .iter()
            .map(|&c| cabs_np(c))
            .collect();
        // argmax over spec[1..]
        let mut k = 1usize;
        let mut best = f64::NEG_INFINITY;
        for j in 1..spec.len() {
            if spec[j] > best {
                best = spec[j];
                k = j;
            }
        }
        if k >= spec.len() - 1 {
            continue;
        }
        let (a, b, c) = (spec[k - 1], spec[k], spec[k + 1]);
        let e_pk = a * a + b * b + c * c;
        let sq: Vec<f64> = spec.iter().map(|&v| v * v).collect();
        let esum = pairwise_sum_f64(&sq);
        if e_pk < 0.8 * esum {
            continue;
        }
        let denom = a - 2.0 * b + c;
        let mut kf = k as f64;
        if denom.abs() > 1e-12 {
            kf += 0.5 * (a - c) / denom;
        }
        let freq = kf * fs_mhz / wlen as f64 * 1.0e6;
        out.push((freq, pp, start as f64));
    }
    out
}

fn packet_interior(y: &[f64], freq_hz: f64, fs_mhz: f64, lo: usize, hi: usize) -> Option<(usize, usize)> {
    let hi = hi.min(y.len());
    let lo = lo.min(hi);
    let seg = &y[lo..hi];
    if seg.len() < 16 {
        return None;
    }
    let per = fs_mhz * 1.0e6 / freq_hz;
    let length = 4usize.max(
        (per * (1.0f64).max((12.0 / per).round_ties_even())).round_ties_even() as usize,
    );
    let med = median(seg.to_vec());
    let mut bb = Vec::with_capacity(seg.len());
    for (j, &v) in seg.iter().enumerate() {
        let n = (lo + j) as f64;
        let ang = -2.0 * std::f64::consts::PI * freq_hz / (fs_mhz * 1.0e6) * n;
        bb.push((v - med) * Complex64::new(ang.cos(), ang.sin()));
    }
    let env_c = conv_same_complex(&bb, &vec![1.0 / length as f64; length]);
    let env: Vec<f64> = env_c.iter().map(|c| 2.0 * c.norm()).collect();
    let mut sorted = env.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p90 = percentile(&sorted, 0.90);
    let on: Vec<bool> = env.iter().map(|&v| v >= 0.7 * p90).collect();
    let mut best = (0usize, 0usize, 0usize);
    let mut run = 0usize;
    let mut start = 0usize;
    for (i, &v) in on.iter().enumerate() {
        if v {
            if run == 0 {
                start = i;
            }
            run += 1;
            if run > best.0 {
                best = (run, start, i + 1);
            }
        } else {
            run = 0;
        }
    }
    let (run, a, b) = best;
    let trim = (length / 2).max(run / 8);
    if a + trim <= b.saturating_sub(trim) {
        let a = a + trim;
        let b = b - trim;
        if b - a >= 16 {
            return Some((lo + a, lo + b));
        }
    }
    None
}

fn rising_run(fitted: Vec<(usize, f64, f64)>) -> Vec<(f64, f64)> {
    let n = fitted.len();
    if n == 0 {
        return Vec::new();
    }
    let mut length = vec![1usize; n];
    let mut prev = vec![-1i64; n];
    for i in 0..n {
        for j in 0..i {
            if fitted[j].1 < fitted[i].1 && length[j] + 1 > length[i] {
                length[i] = length[j] + 1;
                prev[i] = j as i64;
            }
        }
    }
    let mut best = 0usize;
    for k in 1..n {
        if length[k] > length[best] {
            best = k;
        }
    }
    let mut out = Vec::new();
    let mut i = best as i64;
    while i >= 0 {
        let u = i as usize;
        out.push((fitted[u].1, fitted[u].2));
        i = prev[u];
    }
    out.reverse();
    out
}

/// Port of `decoder.measure_vits_dg_staircase`.
pub(crate) fn measure_vits_dg_staircase(field: &Field) -> Option<(f64, f64, usize)> {
    let pal = field.spec.sys.pal;
    let (zones, default_lines, on_first): (&[(f64, f64)], &[usize], bool) = if pal {
        (
            &[
                (31.0, 39.0),
                (40.7, 43.3),
                (44.7, 47.3),
                (48.7, 51.3),
                (52.7, 55.3),
                (56.7, 59.3),
            ],
            &[19, 18, 20],
            false,
        )
    } else {
        (
            &[
                (42.8, 45.2),
                (46.6, 48.3),
                (49.6, 51.3),
                (52.6, 54.3),
                (55.6, 57.3),
                (58.6, 60.0),
            ],
            &[20, 19, 13],
            true,
        )
    };
    if field.is_first_field() != on_first || field.dspicture.is_empty() {
        return None;
    }
    for &line in default_lines {
        let mut lumas = Vec::with_capacity(zones.len());
        let mut amps = Vec::with_capacity(zones.len());
        let mut phasors: Vec<Complex64> = Vec::with_capacity(zones.len());
        let mut ok = true;
        for &(start, end) in zones {
            let sl = field.lineslice_tbc_keepphase(line, Some(start), Some(end - start));
            let a = sl.0.min(field.dspicture.len());
            let b = sl.1.min(field.dspicture.len());
            if b <= a {
                ok = false;
                break;
            }
            let mut zone: Vec<f64> = field.dspicture[a..b]
                .iter()
                .map(|&v| field.output_to_ire(f64::from(v)))
                .collect();
            let usable = (zone.len() / 4) * 4;
            if usable < 16 {
                ok = false;
                break;
            }
            zone.truncate(usable);
            let luma = mean_np(&zone);
            // np.mean((zone - luma) * np.exp(-0.5j*np.pi*np.arange(usable)))
            let prod: Vec<Complex64> = zone
                .iter()
                .enumerate()
                .map(|(k, &v)| {
                    let ang = -0.5 * std::f64::consts::PI * k as f64;
                    let e = Complex64::new(
                        crate::spec::numpy_cos(ang),
                        crate::spec::numpy_sin(ang),
                    );
                    crate::spec::np_cmul(Complex64::new(v - luma, 0.0), e)
                })
                .collect();
            let phasor = crate::spec::np_mean_complex(&prod);
            lumas.push(luma);
            amps.push(2.0 * crate::spec::np_abs(phasor));
            phasors.push(phasor);
        }
        if !ok || lumas.len() != zones.len() {
            continue;
        }
        if lumas[0].abs() > 8.0 {
            continue;
        }
        let treads = &lumas[1..];
        if treads.windows(2).any(|w| w[1] - w[0] < 8.0) {
            continue;
        }
        if !(85.0..=115.0).contains(&treads[treads.len() - 1]) {
            continue;
        }
        let amin = amps.iter().cloned().fold(f64::INFINITY, f64::min);
        let amax = amps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if amin < 8.0 || amax > 45.0 {
            continue;
        }
        let (slope, intercept) = polyfit_1(&lumas, &amps);
        if intercept <= 5.0 {
            continue;
        }
        let per_ire = slope / intercept;
        if per_ire.abs() > 0.01 {
            continue;
        }
        let mut relative = Vec::with_capacity(phasors.len());
        let c0 = phasors[0].conj();
        for &p in &phasors {
            let z = crate::spec::np_cmul(p, c0);
            relative.push(crate::spec::libm_atan2::call(z.im, z.re).to_degrees());
        }
        if relative.iter().any(|v| v.abs() > 90.0) {
            continue;
        }
        let (phase_per_ire, _) = polyfit_1(&lumas, &relative);
        if phase_per_ire.abs() > 0.5 {
            continue;
        }
        return Some((per_ire, phase_per_ire, line));
    }
    None
}

/// Port of `metrics.measure_vits_multiburst`.
pub(crate) fn measure_vits_multiburst(field: &Field) -> Option<(Vec<(f64, f64)>, usize)> {
    let pal = field.spec.sys.pal;
    let lines: Vec<usize> = if pal {
        if !field.is_first_field() {
            return None;
        }
        vec![13, 20]
    } else if field.is_first_field() {
        vec![22]
    } else {
        vec![22, 13, 20]
    };
    let fs_mhz = field.spec.sys_outfreq;
    for line in lines {
        let sl = field.lineslice_tbc(line, Some(16.0), Some(46.0));
        let y = match output_to_ire_row(field, sl) {
            Some(y) => y,
            None => continue,
        };
        if y.len() < 400 {
            continue;
        }
        let wlen = 44usize;
        let mut cands = multiburst_window_scan(&y, fs_mhz, wlen, 6);
        if cands.len() < 8 {
            continue;
        }
        cands.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then(a.1.total_cmp(&b.1))
                .then(a.2.total_cmp(&b.2))
        });
        struct Group {
            fl: Vec<f64>,
            a: f64,
            il: Vec<f64>,
        }
        let mut groups: Vec<Group> = Vec::new();
        for (f, a, i0) in cands {
            if let Some(last) = groups.last_mut() {
                if (f - median(last.fl.clone())).abs() < 0.3e6 {
                    last.fl.push(f);
                    last.il.push(i0);
                    continue;
                }
            }
            groups.push(Group {
                fl: vec![f],
                a,
                il: vec![i0],
            });
        }
        let mut runs: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for g in groups {
            let mut order: Vec<usize> = (0..g.il.len()).collect();
            order.sort_by(|&a, &b| g.il[a].total_cmp(&g.il[b]));
            let fl: Vec<f64> = order.iter().map(|&i| g.fl[i]).collect();
            let il: Vec<f64> = order.iter().map(|&i| g.il[i]).collect();
            let _ = g.a;
            let mut start = 0usize;
            for k in 1..=il.len() {
                if k == il.len() || il[k] - il[k - 1] > wlen as f64 {
                    if k - start >= 2 {
                        runs.push((fl[start..k].to_vec(), il[start..k].to_vec()));
                    }
                    start = k;
                }
            }
        }
        let mut fitted: Vec<(usize, f64, f64)> = Vec::new();
        for (fl, il) in runs {
            let fmed = median(fl);
            let lo = il.iter().cloned().fold(f64::INFINITY, f64::min) as usize;
            let hi = il.iter().cloned().fold(f64::NEG_INFINITY, f64::max) as usize + wlen;
            let extent = match packet_interior(&y, fmed, fs_mhz, lo, hi) {
                Some(e) => e,
                None => continue,
            };
            let seg = &y[extent.0..extent.1];
            let n = seg.len();
            // Least squares A = [sin t, cos t, 1] via the OpenBLAS DGELSD
            // emulation, so the coefficients match numpy bit for bit.
            let mut a_col = vec![0.0f64; 3 * n];
            for i in 0..n {
                let t = 2.0 * std::f64::consts::PI * fmed / (fs_mhz * 1.0e6) * i as f64;
                a_col[i] = t.sin();
                a_col[n + i] = t.cos();
                a_col[2 * n + i] = 1.0;
            }
            let coef = lapack_lsq::lstsq_m3(&a_col, seg, n);
            let amp = 2.0 * coef[0].hypot(coef[1]);
            let mut resid = Vec::with_capacity(n);
            for i in 0..n {
                let t = 2.0 * std::f64::consts::PI * fmed / (fs_mhz * 1.0e6) * i as f64;
                let fit = coef[0] * t.sin() + coef[1] * t.cos() + coef[2];
                resid.push(seg[i] - fit);
            }
            let sm = mean(seg);
            let seg_c: Vec<f64> = seg.iter().map(|&v| v - sm).collect();
            if var_pop(&resid) > 0.35 * var_pop(&seg_c) {
                continue;
            }
            fitted.push((extent.0, fmed, amp));
        }
        let packets = rising_run(fitted);
        if packets.len() < 4 {
            continue;
        }
        let freqs: Vec<f64> = packets.iter().map(|p| p.0).collect();
        if freqs.windows(2).any(|w| w[1] <= w[0]) {
            continue;
        }
        if freqs[freqs.len() - 1] - freqs[0] < 2.5e6 {
            continue;
        }
        let rf = packets.iter().find(|p| (0.75e6..=1.45e6).contains(&p.0));
        if let Some(r) = rf {
            if (25.0..=90.0).contains(&r.1) {
                return Some((packets, line));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::polyfit_1;

    fn hx(s: &str) -> f64 {
        f64::from_bits(u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap())
    }

    /// `polyfit_1` against `np.polyfit(x, y, 1)` goldens (numpy 2.5.5 / OpenBLAS
    /// 0.3.34, reference Python build): six-zone DG staircases (amplitudes and
    /// relative phases), staircase-linearity fits and long PSNR detrends.
    #[test]
    fn polyfit_1_matches_numpy() {
        let txt = include_str!("../../tests/data/polyfit_goldens.txt");
        let mut x: Vec<f64> = Vec::new();
        let mut y: Vec<f64> = Vec::new();
        let mut ncase = 0;
        let mut bad = 0;
        for line in txt.lines() {
            let mut it = line.split_whitespace();
            match it.next() {
                Some("x") => x = it.map(hx).collect(),
                Some("y") => y = it.map(hx).collect(),
                Some("CASE") => {}
                Some("c") => {
                    assert_eq!(x.len(), y.len());
                    let c0 = hx(it.next().unwrap());
                    let c1 = hx(it.next().unwrap());
                    let (s, i) = polyfit_1(&x, &y);
                    ncase += 1;
                    if s.to_bits() != c0.to_bits() || i.to_bits() != c1.to_bits() {
                        bad += 1;
                    }
                }
                Some(other) => panic!("unexpected golden line token {other:?} in {line:?}"),
                None => {}
            }
        }
        assert!(ncase >= 16);
        assert_eq!(bad, 0, "{bad}/{ncase} polyfit cases differ from numpy");
    }
}
