//! Field resampling with the ld-decode sinc-LUT scaler.
//!
//! This is the Rust port of `utils.scale_field` from the Python ld-decode:
//! the line-location spline (computed from expected vs. actual line locations)
//! gives per-output-sample coordinates and wow factors, and the wow factor is
//! used both as a level adjustment and (through the coordinate) to pick the
//! fractional-phase row of the Kaiser-windowed sinc lookup table. The spline
//! machinery (knots/coefficients and evaluation) is ported from the tape-decode
//! Rust project, which in turn matched the scipy `make_interp_spline` used by
//! both Python codebases.
#![allow(dead_code)]

use anyhow::{bail, Result};
use rayon::prelude::*;

use super::sinc::{build_kaiser_lut, SINC_PHASE_COUNT, SINC_TAP_COUNT};

/// Median (mean of the two middle order statistics for an even count) of a
/// slice, in place (reorders). Uses `f64::total_cmp` for the partition
/// comparator: it is branch-free vs `partial_cmp().unwrap_or(Greater)` and
/// orders finite non-NaN values identically (wow factors and their abs-diffs
/// contain no NaN; ±0.0 pairs, if any, are equal in magnitude and do not
/// affect the median of a real-valued signal).
///
/// Two faster-looking alternatives were measured on a real field (n = 239 330,
/// 2-3 runs each) and both lost, so this stays:
/// - MSD radix select on an order-preserving f64 key: 1.8-4.5 ms/field against
///   this 1.47. Wow factors cluster into a handful of leading bytes, so the
///   histogram's read-modify-write chain serializes on store forwarding.
/// - `np.median`-style partitioning of both halves: the quickselect below is
///   already one pass plus a max scan of the left half.
fn median_f64(values: &mut [f64]) -> f64 {
    assert!(!values.is_empty());
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        let (left, &mut hi, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
        let lo = *left.iter().max_by(|a, b| a.total_cmp(b)).unwrap();
        (lo + hi) / 2.0
    } else {
        let (_, &mut median, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
        median
    }
}

/// Four independent 16-tap gathers, each accumulated in the exact serial f64
/// order the scalar loop uses.
///
/// The f32 product is pure per-lane arithmetic, so computing it eight taps at a
/// time with AVX2 yields bit-identical values to the scalar form — no
/// reassociation, no contraction, and each f32 op keeps its own rounding. Only
/// the *loads* are vectorized, which is the point: the scalar shape issues two
/// loads per tap (the LUT row plus the sample), i.e. 32 loads per output sample
/// against Zen's three load ports. Widening with `cvtps_pd` is exact (f32 to
/// f64 is lossless), and the accumulation then replays t = 0..15 into four
/// independent chains, so every f64 add rounds exactly as before.
///
/// There is no two-row weight blend here: 7.4.0 picks the nearest tabulated
/// phase (`int(frac * sinc_phase_count + 0.5)`), so the blend weight is a
/// literal `0.0` and `ws + 0*(wt - ws)` is `ws` — its second LUT row load and
/// three ALU ops were pure dead work. Dropping them cannot move a value except
/// the sign of an all-zero result (`-0.0 + 0.0` is `+0.0`), which the u16
/// output path cannot observe.
#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn gather_lanes_16(
    buf: &[f32],
    sinc_lut: &[f32],
    start: &[usize; 4],
    rowoff: &[usize; 4],
) -> [f64; 4] {
    use std::arch::x86_64::*;
    let mut prod = [[0.0f64; SINC_TAP_COUNT]; 4];
    for k in 0..4 {
        let lut = sinc_lut.as_ptr().add(*rowoff.get_unchecked(k));
        let b = buf.as_ptr().add(*start.get_unchecked(k));
        let dst = prod[k].as_mut_ptr();
        let mut t = 0;
        while t < SINC_TAP_COUNT {
            let w = _mm256_loadu_ps(lut.add(t));
            let p = _mm256_mul_ps(_mm256_loadu_ps(b.add(t)), w);
            let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(p));
            let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1));
            _mm256_storeu_pd(dst.add(t), lo);
            _mm256_storeu_pd(dst.add(t + 4), hi);
            t += 8;
        }
    }
    let mut r = [0.0f64; 4];
    for t in 0..SINC_TAP_COUNT {
        r[0] += *prod[0].get_unchecked(t);
        r[1] += *prod[1].get_unchecked(t);
        r[2] += *prod[2].get_unchecked(t);
        r[3] += *prod[3].get_unchecked(t);
    }
    r
}

/// Scalar fallback for targets without AVX2 — the original per-tap form.
#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
unsafe fn gather_lanes_16(
    buf: &[f32],
    sinc_lut: &[f32],
    start: &[usize; 4],
    rowoff: &[usize; 4],
) -> [f64; 4] {
    let mut r = [0.0f64; 4];
    for t in 0..SINC_TAP_COUNT {
        for k in 0..4 {
            r[k] += f64::from(
                *buf.get_unchecked(start[k] + t) * *sinc_lut.get_unchecked(rowoff[k] + t),
            );
        }
    }
    r
}

/// Parameters for one [`scale_field_sinc`] call.
#[derive(Clone, Copy)]
pub(crate) struct SincScaleParams {
    pub lineoffset: usize,
    pub outwidth: usize,
    pub wow_level_adjust_smoothing: f32,
    pub level_adjust_threshold: f64,
}

/// Resample `buf` into `dsout` (length `linesout * outwidth`) using the
/// precomputed per-output-sample coordinates and wow factors from the
/// line-location spline. Port of `utils.scale_field` (Python ld-decode).
///
/// `interpolated_pixel_locs` and `wowfactors` must have at least
/// `outwidth * (lineoffset + 1) + dsout.len()` entries.
pub(crate) fn scale_field_sinc(
    buf: &[f32],
    dsout: &mut [f32],
    interpolated_pixel_locs: &[f64],
    wowfactors: &[f64],
    sinc_lut: &[f32],
    params: SincScaleParams,
) {
    assert_eq!(sinc_lut.len(), (SINC_PHASE_COUNT + 1) * SINC_TAP_COUNT);
    let level_adjust_threshold = params.level_adjust_threshold;
    let subt = std::env::var_os("LD_SUBTIME").is_some();
    let ts0 = std::time::Instant::now();

    // Average out unusual per-line spikes in wow: these indicate an hsync TBC
    // error rather than real playback-speed variation, so fall back to the
    // average wow to avoid a bright/dark line.
    //
    // `wow_copy` is reused for the MAD abs-diff pass (the median select
    // reorders it, which is fine — the original `wowfactors` is still needed
    // for `level_adjusts` below, so we read from `wow_copy` here, not from
    // `wowfactors`). This avoids a second 240k-element Vec allocation+copy per
    // field, cutting the serial preamble's allocator traffic.
    let mut wow_copy = wowfactors.to_vec();
    let _ta = std::time::Instant::now();
    let median = median_f64(&mut wow_copy);
    let _t_med1 = _ta.elapsed().as_nanos() as u64;
    // Overwrite wow_copy in place with |w - median| — same values, same order
    // of operations: `w - median` then `.abs()`. Bit-identical results.
    for w in wow_copy.iter_mut() {
        *w = (*w - median).abs();
    }
    let mad = median_f64(&mut wow_copy);
    let _t_med2 = _ta.elapsed().as_nanos() as u64;
    let threshold = if mad > 0.0 {
        level_adjust_threshold * mad
    } else {
        0.001 // fallback for no variance
    };

    // When smoothing is off (the default), defer the level-adjust
    // computation into the gather itself: skip a 240k-element Vec
    // allocation and a serial pass, computing `adjust` inline from
    // `wowfactors[i]` + `median` + `threshold` — same arithmetic, bit-identical.
    // When smoothing is on, the sequential IIR recurrence needs the full
    // pre-built Vec.
    let level_adjusts: Vec<f64> = if params.wow_level_adjust_smoothing > 0.0 {
        // Removes oscillating brightness variations: a low-pass filter that
        // smooths sudden brightness changes while staying reactive enough for
        // low-frequency wow.
        let mut la: Vec<f64> = wowfactors
            .iter()
            .map(|&w| {
                if (w - median).abs() > threshold {
                    median
                } else {
                    w
                }
            })
            .collect();
        let alpha = 1.0 / (f64::from(params.wow_level_adjust_smoothing) * params.outwidth as f64);
        let one_minus_alpha = 1.0 - alpha;
        for i in 1..la.len() {
            la[i] = alpha * la[i] + one_minus_alpha * la[i - 1];
        }
        la
    } else {
        Vec::new() // unused; adjust computed inline in the gather below
    };
    let no_smoothing = level_adjusts.is_empty();

    let t_adjust = ts0.elapsed().as_nanos() as u64;
    if subt {
        eprintln!(
            "SINCPRE med1={:.3} med2={:.3} total={:.3} ms",
            _t_med1 as f64 / 1e6,
            (_t_med2 - _t_med1) as f64 / 1e6,
            t_adjust as f64 / 1e6
        );
    }
    let half_taps_m1 = (SINC_TAP_COUNT / 2) - 1;
    let dsout_start = params.outwidth * (params.lineoffset + 1);

    // Every output sample is an independent gather from `buf`, so the
    // interpolation is parallelized across chunks of the output (the per
    // sample f32/f64 arithmetic is unchanged, keeping the output bit-identical
    // to the serial loop).
    let dsout_len = dsout.len();
    let chunk = 4096usize;
    // Sum of the per-chunk durations. Compared against this section's wall
    // time it separates "the gather is slow" from "the pool did not give the
    // gather the threads it asked for" — the two have different fixes.
    let gather_cpu = std::sync::atomic::AtomicU64::new(0);
    dsout
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(ci, out)| {
            let c0 = std::time::Instant::now();
            let base = dsout_start + ci * chunk;
            // Fused per-sample: resolve the LUT row pair, blend the 16 weights,
            // gather+accumulate, then move on. No intermediate gather lists —
            // weights live in registers and LLVM interleaves the weight blend
            // of sample j+1 with the gather of sample j. Per-sample arithmetic
            // (f32 weight blend, f32 product, f64 accumulate chain) is exactly
            // the original two-pass version.
            let n = out.len();
            // 4 independent per-sample accumulators (samples j..j+3 interleave
            // their 16-tap f64 chains) — every sample keeps its exact serial
            // arithmetic order, so the output is bit-identical to the fully
            // serial loop; the lanes only overlap in execution.
            let mut j = 0usize;
            while j + 4 <= n {
                let mut coord = [0.0f64; 4];
                let mut start = [0usize; 4];
                let mut rowoff = [0usize; 4];
                let mut adj = [0.0f64; 4];
                unsafe {
                    for (k, i) in (base + j..base + j + 4).enumerate() {
                        // Compensates for the amplitude/frequency shift caused
                        // by FM demodulation under varying playback speed.
                        adj[k] = if no_smoothing {
                            let w = *wowfactors.get_unchecked(i);
                            if (w - median).abs() > threshold {
                                median
                            } else {
                                w
                            }
                        } else {
                            *level_adjusts.get_unchecked(i)
                        };

                        // Reconstruct the waveform at the proper fractional
                        // sample position, undoing wow-induced timing
                        // variations. Clamp into the interior so the 16-tap
                        // window stays in bounds; valid fields never reach the
                        // edge, and the Python original raised there (which
                        // its caller turned into a dropped field).
                        coord[k] = interpolated_pixel_locs.get_unchecked(i)
                            .max(half_taps_m1 as f64)
                            .min((buf.len() - SINC_TAP_COUNT - half_taps_m1) as f64);
                        let coord_int = coord[k] as usize;
                        let frac = coord[k] - coord_int as f64;
                        let phase_pos = frac * SINC_PHASE_COUNT as f64;
                        let phase = (phase_pos as usize).min(SINC_PHASE_COUNT - 1);
                        rowoff[k] = phase * SINC_TAP_COUNT;
                        start[k] = coord_int - half_taps_m1;
                    }
                    let r = gather_lanes_16(buf, sinc_lut, &start, &rowoff);
                    // The final level_adjust * result multiply happens in f64
                    // and rounds to f32 on the store. Reuses adj[] computed above
                    // (same arithmetic, no redundant recompute).
                    *out.get_unchecked_mut(j) = (adj[0] * r[0]) as f32;
                    *out.get_unchecked_mut(j + 1) = (adj[1] * r[1]) as f32;
                    *out.get_unchecked_mut(j + 2) = (adj[2] * r[2]) as f32;
                    *out.get_unchecked_mut(j + 3) = (adj[3] * r[3]) as f32;
                }
                j += 4;
            }
            for jj in j..n {
                let i = base + jj;
                // Compensates for the amplitude/frequency shift caused by FM
                // demodulation under varying playback speed.
                let adjust = if no_smoothing {
                    let w = wowfactors[i];
                    if (w - median).abs() > threshold {
                        median
                    } else {
                        w
                    }
                } else {
                    level_adjusts[i]
                };

                // Reconstruct the waveform at the proper fractional sample
                // position, undoing wow-induced timing variations. Clamp into
                // the interior so the 16-tap window stays in bounds; valid
                // fields never reach the edge, and the Python original raised
                // there (which its caller turned into a dropped field).
                let coord = interpolated_pixel_locs[i]
                    .max(half_taps_m1 as f64)
                    .min((buf.len() - SINC_TAP_COUNT - half_taps_m1) as f64);
                let coord_int = coord as usize;
                let frac = coord - coord_int as f64;
                let phase_pos = frac * SINC_PHASE_COUNT as f64;
                let phase = (phase_pos as usize).min(SINC_PHASE_COUNT - 1);
                let base = phase * SINC_TAP_COUNT;

                let start = coord_int - half_taps_m1;
                // numba types `result = 0.0` as float64 so the accumulator is
                // f64 while each product is computed in f32; the final
                // level_adjust * result multiply happens in f64 and rounds to
                // f32 on the store.
                let mut result = 0.0f64;
                unsafe {
                    for t in 0..SINC_TAP_COUNT {
                        result += f64::from(
                            *buf.get_unchecked(start + t) * *sinc_lut.get_unchecked(base + t),
                        );
                    }
                }
                out[jj] = (adjust * result) as f32;
            }
            if subt {
                gather_cpu.fetch_add(
                    c0.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        });

    if subt {
        let t_gather = ts0.elapsed().as_nanos() as u64;
        let cpu = gather_cpu.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "SINCSPLIT adjust={:.3} gather={:.3} gathercpu={:.3} n={} threads={}",
            t_adjust as f64 / 1e6,
            (t_gather - t_adjust) as f64 / 1e6,
            cpu as f64 / 1e6,
            dsout_len,
            rayon::current_num_threads()
        );
    }
}

// ============================================================================
// Interpolating spline (knots + coefficients) over the line locations
// ============================================================================

/// Build an interpolating spline of degree `k` over (x, y) for the wow
/// interpolation modes (k=1 linear, k=2 quadratic, k=3 natural cubic).
/// Ported from the tape-decode Rust project.
pub(crate) fn make_interp_spline_scaled(x: &[f64], y: &[f64], k: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    match k {
        1 => make_interp_spline::<1>(x, y, false),
        2 => make_interp_spline::<2>(x, y, false),
        3 => make_interp_spline::<3>(x, y, true),
        _ => bail!("unsupported spline degree"),
    }
}

/// Construct an interpolating B-spline (knots + coefficients) for degree `k`.
/// `natural` selects the zero-second-derivative boundary condition at both
/// ends, used for the cubic case; otherwise not-a-knot knots are used.
fn make_interp_spline<const K: usize>(
    x: &[f64],
    y: &[f64],
    natural: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = x.len();
    if n != y.len() {
        bail!("make_interp_spline: x and y length mismatch");
    }
    if n < 2 {
        bail!("make_interp_spline: need at least two points");
    }

    // special-case k=1: t = [x0, x, x_{-1}], c = y (Lyche and Morken, Eq.(2.16)).
    if K == 1 {
        let mut t = Vec::with_capacity(n + 2);
        t.push(x[0]);
        t.extend_from_slice(x);
        t.push(x[n - 1]);
        return Ok((t, y.to_vec()));
    }

    // Construct the knot vector.
    let t: Vec<f64> = if natural {
        // _augknt(x, k): k copies of x0, x, k copies of x_{-1}.
        let mut t = Vec::with_capacity(n + 2 * K);
        for _ in 0..K {
            t.push(x[0]);
        }
        t.extend_from_slice(x);
        for _ in 0..K {
            t.push(x[n - 1]);
        }
        t
    } else {
        // _not_a_knot(x, k).
        let interior: Vec<f64> = if K % 2 == 1 {
            let k2 = K.div_ceil(2);
            x[k2..n - k2].to_vec()
        } else {
            let k2 = K / 2;
            let mids: Vec<f64> = (0..n - 1).map(|i| (x[i + 1] + x[i]) / 2.0).collect();
            mids[k2..mids.len() - k2].to_vec()
        };
        let mut t = Vec::with_capacity(2 * (K + 1) + interior.len());
        for _ in 0..=K {
            t.push(x[0]);
        }
        t.extend_from_slice(&interior);
        for _ in 0..=K {
            t.push(x[n - 1]);
        }
        t
    };

    let nt = t.len() - K - 1;
    let (nleft, nright) = if natural { (1usize, 1usize) } else { (0usize, 0usize) };
    if nt != n + nleft + nright {
        bail!("make_interp_spline: knot/condition count mismatch");
    }

    // Build the collocation matrix with boundary derivative rows.
    let mut a = vec![vec![0.0; nt]; nt];
    let mut rhs = vec![0.0; nt];

    // Left boundary derivative rows (natural: 2nd derivative == 0 at x[0]).
    if nleft > 0 {
        let span = bspline_find_span(&t, K, nt, x[0]);
        let ders = bspline_ders_basis::<K>(&t, span, x[0], 2);
        for j in 0..=K {
            a[0][span - K + j] = ders[2][j];
        }
        rhs[0] = 0.0;
    }

    // Collocation rows: spline value at each data point equals y.
    for i in 0..n {
        let span = bspline_find_span(&t, K, nt, x[i]);
        let ders = bspline_ders_basis::<K>(&t, span, x[i], 0);
        let row = nleft + i;
        for j in 0..=K {
            a[row][span - K + j] = ders[0][j];
        }
        rhs[row] = y[i];
    }

    // Right boundary derivative rows.
    if nright > 0 {
        let span = bspline_find_span(&t, K, nt, x[n - 1]);
        let ders = bspline_ders_basis::<K>(&t, span, x[n - 1], 2);
        let row = nt - nright;
        for j in 0..=K {
            a[row][span - K + j] = ders[2][j];
        }
        rhs[row] = 0.0;
    }

    let c = solve_dense(a, rhs)?;
    Ok((t, c))
}

/// Evaluate the spline value and first derivative at `x`. `span` is the
/// running knot-span index (updated in place) so consecutive evaluations walk
/// forward efficiently. Ported from the tape-decode Rust project.
/// Evaluate the spline value and first derivative at `x` with the knot span
/// already known. Identical arithmetic to [`eval_spline_value_deriv_k`]; only
/// the span search is hoisted out (precomputed serially by the caller).
pub(crate) fn eval_spline_at<const K: usize>(
    t: &[f64],
    c: &[f64],
    _nt: usize,
    span: usize,
    x: f64,
) -> (f64, f64) {
    if K == 1 {
        let s = span;
        let inv_h = 1.0 / (t[s + 1] - t[s]);
        let b0 = (t[s + 1] - x) * inv_h;
        let b1 = (x - t[s]) * inv_h;
        let c0 = c[s - 1];
        let c1 = c[s];
        let mut deriv = c0 * (-inv_h);
        deriv += c1 * inv_h;
        return (b0 * c0 + b1 * c1, deriv);
    }
    let ders = bspline_ders_basis::<K>(t, span, x, 1);
    let cofs = &c[span - K..=span];
    let mut value = 0.0;
    let mut deriv = 0.0;
    let dh = fitpack_deboor_deriv::<K>(t, span, x);
    for j in 0..=K {
        let cj = cofs[j];
        value += ders[0][j] * cj;
        deriv += dh[j] * cj;
    }
    (value, deriv)
}

pub(crate) fn eval_spline_value_deriv_k<const K: usize>(
    t: &[f64],
    c: &[f64],
    nt: usize,
    span: &mut usize,
    x: f64,
) -> (f64, f64) {
    if x <= t[K] {
        *span = K;
    } else if x >= t[nt] {
        *span = nt - 1;
    } else {
        while *span + 1 < nt && x >= t[*span + 1] {
            *span += 1;
        }
    }
    if K == 1 {
        let s = *span;
        let inv_h = 1.0 / (t[s + 1] - t[s]);
        let b0 = (t[s + 1] - x) * inv_h;
        let b1 = (x - t[s]) * inv_h;
        let c0 = c[s - 1];
        let c1 = c[s];
        // Value matches scipy's evaluate_spline bit-exactly. The derivative,
        // however, must reproduce FITPACK `_deBoor_D` (m = 1) followed by the
        // ascending accumulation `out += c * wrk` that scipy 1.18 performs in
        // `_dierckx.evaluate_spline` -- not the NURBS A2.3 basis, whose last-ulp
        // arithmetic differs.
        let mut deriv = c0 * (-inv_h);
        deriv += c1 * inv_h;
        return (b0 * c0 + b1 * c1, deriv);
    }
    let ders = bspline_ders_basis::<K>(t, *span, x, 1);
    let cofs = &c[*span - K..=*span];
    let mut value = 0.0;
    let mut deriv = 0.0;
    let dh = fitpack_deboor_deriv::<K>(t, *span, x);
    for j in 0..=K {
        let cj = cofs[j];
        value += ders[0][j] * cj;
        deriv += dh[j] * cj;
    }
    (value, deriv)
}

/// First-derivative basis values at `x` in knot span `span`, replicating
/// scipy's FITPACK `_deBoor_D` recursion with `m = 1` exactly (same operation
/// order and the same `xb == xa` guard), so that the wow factors match
/// python's `spl(x, 1)` bit-for-bit.
fn fitpack_deboor_deriv<const K: usize>(t: &[f64], ell: usize, x: f64) -> [f64; 4] {
    debug_assert!(K <= 3);
    let mut h = [0.0f64; 4];
    let mut hh = [0.0f64; 4];
    h[0] = 1.0;

    // k - m = K - 1 standard de Boor iterations (m == 1).
    for j in 1..K {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for n in 1..=j {
            let ind = ell + n;
            let xb = t[ind];
            let xa = t[ind - j];
            if xb == xa {
                h[n] = 0.0;
                continue;
            }
            let w = hh[n - 1] / (xb - xa);
            h[n - 1] += w * (xb - x);
            h[n] = w * (x - xa);
        }
    }

    // The single derivative recursion at level j == k.
    let j = K;
    hh[..j].copy_from_slice(&h[..j]);
    h[0] = 0.0;
    for n in 1..=j {
        let ind = ell + n;
        let xb = t[ind];
        let xa = t[ind - j];
        if xb == xa {
            h[n] = 0.0;
            continue;
        }
        let w = (j as f64) * hh[n - 1] / (xb - xa);
        h[n - 1] -= w;
        h[n] = w;
    }

    h
}

/// Evaluate the k+1 nonzero B-spline basis functions and their derivatives up
/// to order `d` at `x` in knot span `span`. Returns ders[order][j],
/// j = 0..=k indexing the basis functions B_{span-k+j}. Algorithm A2.3 from
/// "The NURBS Book". Degree is bounded by 3 here, so scratch storage is
/// fixed-size.
fn bspline_ders_basis<const K: usize>(t: &[f64], span: usize, x: f64, d: usize) -> [[f64; 4]; 3] {
    let p = K;
    debug_assert!(p <= 3 && d <= 2);
    let mut ndu = [[0.0f64; 4]; 4];
    let mut left = [0.0f64; 4];
    let mut right = [0.0f64; 4];
    ndu[0][0] = 1.0;
    for j in 1..=p {
        left[j] = x - t[span + 1 - j];
        right[j] = t[span + j] - x;
        let mut saved = 0.0;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let temp = ndu[r][j - 1] / ndu[j][r];
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }

    let mut ders = [[0.0f64; 4]; 3];
    for j in 0..=p {
        ders[0][j] = ndu[j][p];
    }

    let mut a = [[0.0f64; 4]; 2];
    for r in 0..=p {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0][0] = 1.0;
        for kk in 1..=d {
            let mut acc = 0.0;
            let rk = r as isize - kk as isize;
            let pk = p as isize - kk as isize;
            if r >= kk {
                a[s2][0] = a[s1][0] / ndu[(pk + 1) as usize][rk as usize];
                acc = a[s2][0] * ndu[rk as usize][pk as usize];
            }
            let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk {
                kk - 1
            } else {
                p - r
            };
            for j in j1..=j2 {
                a[s2][j] =
                    (a[s1][j] - a[s1][j - 1]) / ndu[(pk + 1) as usize][(rk + j as isize) as usize];
                acc += a[s2][j] * ndu[(rk + j as isize) as usize][pk as usize];
            }
            if (r as isize) <= pk {
                a[s2][kk] = -a[s1][kk - 1] / ndu[(pk + 1) as usize][r];
                acc += a[s2][kk] * ndu[r][pk as usize];
            }
            ders[kk][r] = acc;
            std::mem::swap(&mut s1, &mut s2);
        }
    }

    // Multiply through by the correct factors (Eq. [2.9] in "The NURBS Book").
    let mut r = p;
    for kk in 1..=d {
        for j in 0..=p {
            ders[kk][j] *= r as f64;
        }
        r *= p - kk;
    }
    ders
}

/// Find the knot span index `i` such that t[i] <= x < t[i+1], clamped to the
/// valid evaluation range [k, nt-1] so out-of-bounds x uses the edge polynomial.
fn bspline_find_span(t: &[f64], k: usize, nt: usize, x: f64) -> usize {
    if x <= t[k] {
        return k;
    }
    if x >= t[nt] {
        return nt - 1;
    }
    let mut lo = k;
    let mut hi = nt;
    let mut mid = (lo + hi) / 2;
    while x < t[mid] || x >= t[mid + 1] {
        if x < t[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
        mid = (lo + hi) / 2;
    }
    mid
}

/// Solve a dense linear system A x = b in place using Gaussian elimination
/// with partial pivoting. `a` is row-major n x n; returns the solution vector.
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best == 0.0 {
            bail!("Collocation matrix is singular.");
        }
        if pivot != col {
            a.swap(pivot, col);
            b.swap(pivot, col);
        }
        let inv = 1.0 / a[col][col];
        for row in (col + 1)..n {
            let factor = a[row][col] * inv;
            if factor != 0.0 {
                for c in col..n {
                    a[row][c] -= factor * a[col][c];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for c in (i + 1)..n {
            sum -= a[i][c] * x[c];
        }
        x[i] = sum / a[i][i];
    }
    Ok(x)
}


// ============================================================================
// ld-decode 8.0: piecewise-polynomial wow spline + scale_spline
// ============================================================================

/// Piecewise polynomial spline in scipy PPoly layout: `coeffs[m][j]`
/// multiplies `(x - breaks[j]) ** (k - m)` on interval `j`.
#[derive(Clone)]
pub(crate) struct PPoly {
    pub breaks: Vec<f64>,
    pub coeffs: Vec<Vec<f64>>,
}

/// FITPACK `_deBoor_D` for derivative order m (0..=k).
fn bspline_deriv_basis(t: &[f64], x: f64, k: usize, ell: usize, m: usize) -> [f64; 4] {
    let mut wrk = [0.0f64; 8];
    crate::spec::deboor_d(t, x, k, ell as i64, m, &mut wrk);
    let mut out = [0.0f64; 4];
    out[..=k].copy_from_slice(&wrk[..=k]);
    out
}

/// Build the scipy-`spline_pieces` PPoly representation from an interpolating
/// B-spline `(t, c)` of degree k: breaks are the interior k-fold knots, and
/// `coeffs[k-m][j] = spl(left, m)/m!` with FITPACK derivative evaluation.
pub(crate) fn spline_pieces_from_bspline(t: &[f64], c: &[f64], k: usize) -> PPoly {
    let nt = t.len() - k - 1;
    let breaks: Vec<f64> = t[k..t.len() - k].to_vec();
    assert!(breaks.len() >= 2, "spline needs at least one interval");
    let nleft = breaks.len() - 1;
    let mut coeffs = vec![vec![0.0f64; nleft]; k + 1];
    let mut factorial = 1.0f64;
    for m in 0..=k {
        if m > 0 {
            factorial *= m as f64;
        }
        for (j, &left) in breaks[..nleft].iter().enumerate() {
            let span = bspline_find_span(t, k, nt, left);
            let wrk = bspline_deriv_basis(t, left, k, span, m);
            let mut value = 0.0f64;
            for a in 0..=k {
                value += c[span - k + a] * wrk[a];
            }
            coeffs[k - m][j] = value / factorial;
        }
    }
    PPoly { breaks, coeffs }
}

/// Value and slope of a linear PPoly at `x`, updating interval `j`.
#[inline]
fn ppoly_linear_at(pp: &PPoly, x: f64, j: &mut usize) -> (f64, f64) {
    let last = pp.breaks.len() - 2;
    while *j < last && x >= pp.breaks[*j + 1] {
        *j += 1;
    }
    while *j > 0 && x < pp.breaks[*j] {
        *j -= 1;
    }
    let c0 = pp.coeffs[0][*j];
    let c1 = pp.coeffs[1][*j];
    // Numba contracts this multiply-add into an FMA even without fastmath.
    (c0.mul_add(x - pp.breaks[*j], c1), c0)
}

/// Value and slope of a general PPoly at `x`, updating interval `j`.
#[inline]
fn ppoly_general_at(pp: &PPoly, x: f64, j: &mut usize) -> (f64, f64) {
    let k = pp.coeffs.len() - 1;
    let last = pp.breaks.len() - 2;
    while *j < last && x >= pp.breaks[*j + 1] {
        *j += 1;
    }
    while *j > 0 && x < pp.breaks[*j] {
        *j -= 1;
    }
    let dx = x - pp.breaks[*j];
    let mut v = pp.coeffs[0][*j];
    let mut d = k as f64 * pp.coeffs[0][*j];
    for m in 1..=k {
        v = v.mul_add(dx, pp.coeffs[m][*j]);
        if m < k {
            d = d.mul_add(dx, (k - m) as f64 * pp.coeffs[m][*j]);
        }
    }
    (v, d)
}

#[inline]
fn ppoly_at(pp: &PPoly, x: f64, j: &mut usize) -> (f64, f64) {
    if pp.coeffs.len() == 2 {
        ppoly_linear_at(pp, x, j)
    } else {
        ppoly_general_at(pp, x, j)
    }
}

/// Port of `dsp._piecewise_poly_eval`: value and slope over `xq`.
fn piecewise_poly_eval(pp: &PPoly, xq: &[f64], values: &mut [f64], slopes: &mut [f64]) {
    let mut j = 0usize;
    for i in 0..xq.len() {
        let (v, d) = ppoly_at(pp, xq[i], &mut j);
        values[i] = v;
        slopes[i] = d;
    }
}

/// Port of `dsp._counted_median`.
fn counted_median(values: &[f64], counts: &[usize], total: usize) -> f64 {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let lo_rank = (total - 1) / 2;
    let hi_rank = total / 2;
    let mut lo = values[order[0]];
    let mut hi = lo;
    let mut seen = 0usize;
    let mut found_lo = false;
    for &idx in &order {
        seen += counts[idx];
        if !found_lo && seen > lo_rank {
            lo = values[idx];
            found_lo = true;
        }
        if seen > hi_rank {
            hi = values[idx];
            break;
        }
    }
    if lo_rank == hi_rank {
        lo
    } else {
        (lo + hi) / 2.0
    }
}

/// Port of `dsp._wow_median_mad`.
pub(crate) fn wow_median_mad(pp: &PPoly, xq: &[f64]) -> (f64, f64) {
    let n = xq.len();
    // The contiguous-run count below is only valid for a non-decreasing xq;
    // NaN comparisons are false, so a NaN also takes the scalar fallback.
    if pp.coeffs.len() == 2 && xq.windows(2).all(|w| w[0] <= w[1]) {
        let mut counts = vec![0usize; pp.coeffs[1].len()];
        let last = pp.breaks.len() - 2;
        // xq is monotonic, so each interval's samples are a contiguous run
        // found by binary search instead of walking all n points.
        let mut start = 0usize;
        for j in 0..=last {
            let end = if j < last {
                xq.partition_point(|&x| x < pp.breaks[j + 1])
            } else {
                n
            };
            counts[j] = end.saturating_sub(start);
            start = end;
        }
        let slopes = pp.coeffs[0].clone();
        let median = counted_median(&slopes, &counts, n);
        let dev: Vec<f64> = slopes.iter().map(|&s| (s - median).abs()).collect();
        let mad = counted_median(&dev, &counts, n);
        return (median, mad);
    }
    let mut values = vec![0.0f64; n];
    let mut slopes = vec![0.0f64; n];
    piecewise_poly_eval(pp, xq, &mut values, &mut slopes);
    let median = median_f64(&mut slopes.clone());
    let dev: Vec<f64> = slopes.iter().map(|&s| (s - median).abs()).collect();
    let mad = median_f64(&mut dev.clone());
    (median, mad)
}

/// Port of `dsp.scale_spline`: evaluate the wow spline as it is needed and
/// resample `buf` at the resulting positions into `dsout`. `out_start` is the
/// index in `xq`-space corresponding to `dsout[0]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scale_spline(
    buf: &[f32],
    dsout: &mut [f32],
    out_start: usize,
    xq: &[f64],
    pp: &PPoly,
    sinc_lut: &[f32],
    samples_per_line: f64,
    wow_level_adjust_smoothing: f32,
    level_adjust_threshold: f64,
) {
    assert_eq!(sinc_lut.len(), (SINC_PHASE_COUNT + 1) * SINC_TAP_COUNT);
    let n = xq.len();
    assert!(n > 0);
    let (median, mad) = wow_median_mad(pp, xq);
    let threshold = if mad > 0.0 {
        level_adjust_threshold * mad
    } else {
        0.001
    };
    let smooth = wow_level_adjust_smoothing > 0.0;
    let mut alpha = 0.0f64;
    let mut one_minus_alpha = 1.0f64;
    if smooth {
        alpha = 1.0 / (f64::from(wow_level_adjust_smoothing) * samples_per_line);
        one_minus_alpha = 1.0 - alpha;
    }

    // Only the smoothed path reads the pre-evaluated coordinates/levels; the
    // default path evaluates them per output sample, so skip two n-element
    // allocations here.
    let mut locs: Vec<f64> = Vec::new();
    let mut levels: Vec<f64> = Vec::new();
    if smooth {
        locs = vec![0.0f64; n];
        levels = vec![0.0f64; n];
        piecewise_poly_eval(pp, xq, &mut locs, &mut levels);
        for c in 0..n {
            if (levels[c] - median).abs() > threshold {
                levels[c] = median;
            }
        }
        let mut level_prev = 0.0f64;
        for c in 0..n {
            if c > 0 {
                levels[c] = alpha * levels[c] + one_minus_alpha * level_prev;
            }
            level_prev = levels[c];
        }
    }

    let end = (out_start + dsout.len()).min(n);
    let half_taps_m1 = (SINC_TAP_COUNT / 2) - 1;
    let chunk = 8192usize;
    let max_start = (buf.len() - SINC_TAP_COUNT) as i64;
    debug_assert!(max_start >= 0 && max_start <= i32::MAX as i64);
    let is_linear = pp.coeffs.len() == 2;
    let last_interval = pp.breaks.len().saturating_sub(2);
    dsout
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(ci, out)| {
            let base = out_start + ci * chunk;
            if base >= end {
                out.fill(0.0);
                return;
            }
            let count = (end - base).min(out.len());
            if count < out.len() {
                out[count..].fill(0.0);
            }
            let mut j = if smooth {
                0
            } else {
                let last = pp.breaks.len() - 2;
                pp.breaks
                    .partition_point(|&b| b <= xq[base])
                    .saturating_sub(1)
                    .min(last)
            };
            let mut jj = 0usize;
            while jj + 4 <= count {
                let mut starts = [0i32; 4];
                let mut rowoffs = [0i32; 4];
                let mut alphas = [0.0f32; 4];
                let mut slopes = [0.0f64; 4];
                let c0 = base + jj;
                let mut fast = false;
                if !smooth && is_linear && cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")) {
                    let x0 = xq[c0];
                    let x1 = xq[c0 + 1];
                    let x2 = xq[c0 + 2];
                    let x3 = xq[c0 + 3];
                    // The SIMD prep uses one span and i32 coordinates: only
                    // take it when the four xq values are ordered in this
                    // span (NaN fails the ordering) and the span is correct.
                    fast = x0 <= x1
                        && x1 <= x2
                        && x2 <= x3
                        && (j == last_interval || x3 < pp.breaks[j + 1])
                        && (j == 0 || x0 >= pp.breaks[j]);
                }
                let mut done = false;
                if fast {
                    done = unsafe {
                        prep_linear4(
                            pp,
                            xq.as_ptr().add(c0),
                            j,
                            median,
                            threshold,
                            half_taps_m1 as i32,
                            max_start as i32,
                            &mut starts,
                            &mut rowoffs,
                            &mut alphas,
                            &mut slopes,
                        )
                    };
                }
                if !done {
                    for k in 0..4 {
                        let c = base + jj + k;
                        let (coord, raw_slope) = if smooth {
                            (locs[c], levels[c])
                        } else {
                            let (v, d) = ppoly_at(pp, xq[c], &mut j);
                            let level = if (d - median).abs() > threshold {
                                median
                            } else {
                                d
                            };
                            (v, level)
                        };
                        let coord_int = coord as i64;
                        let frac = coord - coord_int as f64;
                        let phase_pos = frac * SINC_PHASE_COUNT as f64;
                        let phase_start = (phase_pos as usize).min(SINC_PHASE_COUNT - 1);
                        let phase_alpha = (phase_pos - phase_start as f64) as f32;
                        let start = coord_int - half_taps_m1 as i64;
                        starts[k] = start.max(0).min(max_start) as i32;
                        rowoffs[k] = (phase_start * SINC_TAP_COUNT) as i32;
                        alphas[k] = phase_alpha;
                        slopes[k] = raw_slope;
                    }
                }
                unsafe {
                    gather_spline_4(
                        buf,
                        sinc_lut,
                        &starts,
                        &rowoffs,
                        &alphas,
                        &slopes,
                        out.as_mut_ptr().add(jj),
                    );
                }
                jj += 4;
            }
            for jj in jj..count {
                let c = base + jj;
                let (coord, raw_slope) = if smooth {
                    (locs[c], levels[c])
                } else {
                    let (v, d) = ppoly_at(pp, xq[c], &mut j);
                    let level = if (d - median).abs() > threshold {
                        median
                    } else {
                        d
                    };
                    (v, level)
                };
                let coord_int = coord as i64;
                let frac = coord - coord_int as f64;
                let phase_pos = frac * SINC_PHASE_COUNT as f64;
                let phase_start = (phase_pos as usize).min(SINC_PHASE_COUNT - 1);
                let phase_alpha = (phase_pos - phase_start as f64) as f32;
                let w_start = &sinc_lut
                    [phase_start * SINC_TAP_COUNT..phase_start * SINC_TAP_COUNT + SINC_TAP_COUNT];
                let w_end = &sinc_lut[(phase_start + 1) * SINC_TAP_COUNT
                    ..(phase_start + 1) * SINC_TAP_COUNT + SINC_TAP_COUNT];
                let start = coord_int - half_taps_m1 as i64;
                let clamped = start.max(0).min(max_start) as usize;
                let mut result = 0.0f64;
                for t in 0..SINC_TAP_COUNT {
                    let ws = w_start[t];
                    // Numba compiles the reference loop with fastmath, contracting
                    // ws + phase_alpha * (w_end - ws) into a single f32 FMA.
                    let weight = phase_alpha.mul_add(w_end[t] - ws, ws);
                    let product = buf[clamped + t] * weight;
                    result += f64::from(product);
                }
                out[jj] = (raw_slope * result) as f32;
            }
        });
}

/// Port of `dsp.scale_spline_pair`: `scale_spline` of `buf` into `dsout` and
/// of `buf - image` (formed sample by sample in f32) into `dsclean`, in one
/// pass. The wow spline, its outlier medians, the level smoothing and every
/// pixel's interpolation weights are shared; only the multiply-adds differ.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scale_spline_pair(
    buf: &[f32],
    image: &[f32],
    dsout: &mut [f32],
    dsclean: &mut [f32],
    out_start: usize,
    xq: &[f64],
    pp: &PPoly,
    sinc_lut: &[f32],
    samples_per_line: f64,
    wow_level_adjust_smoothing: f32,
    level_adjust_threshold: f64,
) {
    assert_eq!(sinc_lut.len(), (SINC_PHASE_COUNT + 1) * SINC_TAP_COUNT);
    assert_eq!(dsout.len(), dsclean.len());
    assert!(image.len() == buf.len());
    let n = xq.len();
    assert!(n > 0);
    let (median, mad) = wow_median_mad(pp, xq);
    let threshold = if mad > 0.0 {
        level_adjust_threshold * mad
    } else {
        0.001
    };
    let smooth = wow_level_adjust_smoothing > 0.0;
    let mut alpha = 0.0f64;
    let mut one_minus_alpha = 1.0f64;
    if smooth {
        alpha = 1.0 / (f64::from(wow_level_adjust_smoothing) * samples_per_line);
        one_minus_alpha = 1.0 - alpha;
    }
    let mut locs: Vec<f64> = Vec::new();
    let mut levels: Vec<f64> = Vec::new();
    if smooth {
        locs = vec![0.0f64; n];
        levels = vec![0.0f64; n];
        piecewise_poly_eval(pp, xq, &mut locs, &mut levels);
        for c in 0..n {
            if (levels[c] - median).abs() > threshold {
                levels[c] = median;
            }
        }
        let mut level_prev = 0.0f64;
        for c in 0..n {
            if c > 0 {
                levels[c] = alpha * levels[c] + one_minus_alpha * level_prev;
            }
            level_prev = levels[c];
        }
    }
    let end = out_start + dsout.len();
    assert!(end <= n);
    let half_taps_m1 = (SINC_TAP_COUNT / 2) - 1;
    let max_start = (buf.len() - SINC_TAP_COUNT) as i64;
    let mut j = if smooth {
        0
    } else {
        let last = pp.breaks.len() - 2;
        pp.breaks
            .partition_point(|&b| b <= xq[out_start])
            .saturating_sub(1)
            .min(last)
    };
    for (i, (out, clean_out)) in dsout.iter_mut().zip(dsclean.iter_mut()).enumerate() {
        let c = out_start + i;
        let (coord, raw_slope) = if smooth {
            (locs[c], levels[c])
        } else {
            let (v, d) = ppoly_at(pp, xq[c], &mut j);
            let level = if (d - median).abs() > threshold {
                median
            } else {
                d
            };
            (v, level)
        };
        let coord_int = coord as i64;
        let frac = coord - coord_int as f64;
        let phase_pos = frac * SINC_PHASE_COUNT as f64;
        let phase_start = (phase_pos as usize).min(SINC_PHASE_COUNT - 1);
        let phase_alpha = (phase_pos - phase_start as f64) as f32;
        let w_start =
            &sinc_lut[phase_start * SINC_TAP_COUNT..phase_start * SINC_TAP_COUNT + SINC_TAP_COUNT];
        let w_end = &sinc_lut
            [(phase_start + 1) * SINC_TAP_COUNT..(phase_start + 1) * SINC_TAP_COUNT + SINC_TAP_COUNT];
        let start = coord_int - half_taps_m1 as i64;
        let clamped = start.max(0).min(max_start) as usize;
        let mut result = 0.0f64;
        let mut clean = 0.0f64;
        for t in 0..SINC_TAP_COUNT {
            let ws = w_start[t];
            let weight = phase_alpha.mul_add(w_end[t] - ws, ws);
            let v = buf[clamped + t];
            result += f64::from(v * weight);
            let diff = v - image[clamped + t];
            clean += f64::from(diff * weight);
        }
        *out = (raw_slope * result) as f32;
        *clean_out = (raw_slope * clean) as f32;
    }
}

/// Four output samples at once: vector f32 weight blend (exact fused FMA),
/// vector f32 product, then the exact ascending-tap f64 accumulation per
/// sample. Every lane executes the same operation order as the scalar loop.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
#[inline(always)]
unsafe fn prep_linear4(
    pp: &PPoly,
    xp: *const f64,
    j: usize,
    median: f64,
    threshold: f64,
    half: i32,
    max_start: i32,
    starts: &mut [i32; 4],
    rowoffs: &mut [i32; 4],
    alphas: &mut [f32; 4],
    slopes: &mut [f64; 4],
) -> bool {
    for k in 0..4 {
        let x = *xp.add(k);
        let c0 = *pp.coeffs[0].get_unchecked(j);
        let c1 = *pp.coeffs[1].get_unchecked(j);
        let brk = *pp.breaks.get_unchecked(j);
        let coord = c0.mul_add(x - brk, c1);
        let level = if (c0 - median).abs() > threshold {
            median
        } else {
            c0
        };
        slopes[k] = level;
        let coord_int = coord as i64;
        let frac = coord - coord_int as f64;
        let phase_pos = frac * SINC_PHASE_COUNT as f64;
        let phase_start = (phase_pos as usize).min(SINC_PHASE_COUNT - 1);
        let start = coord_int - half as i64;
        starts[k] = start.max(0).min(max_start as i64) as i32;
        rowoffs[k] = (phase_start * SINC_TAP_COUNT) as i32;
        alphas[k] = (phase_pos - phase_start as f64) as f32;
    }
    true
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn prep_linear4(
    pp: &PPoly,
    xp: *const f64,
    j: usize,
    median: f64,
    threshold: f64,
    half: i32,
    max_start: i32,
    starts: &mut [i32; 4],
    rowoffs: &mut [i32; 4],
    alphas: &mut [f32; 4],
    slopes: &mut [f64; 4],
) -> bool {
    use std::arch::x86_64::*;
    let x = _mm256_loadu_pd(xp);
    let c0v = _mm256_set1_pd(*pp.coeffs[0].get_unchecked(j));
    let c1v = _mm256_set1_pd(*pp.coeffs[1].get_unchecked(j));
    let brk = _mm256_set1_pd(*pp.breaks.get_unchecked(j));
    let coord = _mm256_fmadd_pd(c0v, _mm256_sub_pd(x, brk), c1v);
    // `_mm256_cvttpd_epi32` saturates out-of-range values (and is undefined
    // for NaN); the scalar path uses an i64 coordinate and clamps the start.
    // Fall back whenever any coordinate is outside a safe i32 range.
    let lo = _mm256_set1_pd(-1.0e9);
    let hi = _mm256_set1_pd(1.0e9);
    let in_range = _mm256_and_pd(
        _mm256_cmp_pd(coord, lo, _CMP_GE_OQ),
        _mm256_cmp_pd(coord, hi, _CMP_LE_OQ),
    );
    if _mm256_movemask_pd(in_range) != 0xF {
        return false;
    }
    let medv = _mm256_set1_pd(median);
    let thv = _mm256_set1_pd(threshold);
    let abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(c0v, medv));
    let gt = _mm256_cmp_pd(abs, thv, _CMP_GT_OQ);
    let level = _mm256_blendv_pd(c0v, medv, gt);
    _mm256_storeu_pd(slopes.as_mut_ptr(), level);
    let ci_i = _mm256_cvttpd_epi32(coord);
    let ci_d = _mm256_cvtepi32_pd(ci_i);
    let frac = _mm256_sub_pd(coord, ci_d);
    let pos = _mm256_mul_pd(frac, _mm256_set1_pd(SINC_PHASE_COUNT as f64));
    let zero = _mm_setzero_si128();
    let pi = _mm256_cvttpd_epi32(pos);
    let pi = _mm_max_epi32(pi, zero);
    let pi = _mm_min_epi32(pi, _mm_set1_epi32((SINC_PHASE_COUNT - 1) as i32));
    let alpha_d = _mm256_sub_pd(pos, _mm256_cvtepi32_pd(pi));
    _mm_storeu_ps(alphas.as_mut_ptr(), _mm256_cvtpd_ps(alpha_d));
    let row = _mm_slli_epi32(pi, 4);
    debug_assert_eq!(SINC_TAP_COUNT, 16);
    _mm_storeu_si128(rowoffs.as_mut_ptr() as *mut __m128i, row);
    let st = _mm_sub_epi32(ci_i, _mm_set1_epi32(half));
    let st = _mm_max_epi32(st, zero);
    let st = _mm_min_epi32(st, _mm_set1_epi32(max_start));
    _mm_storeu_si128(starts.as_mut_ptr() as *mut __m128i, st);
    true
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn gather_spline_4(
    buf: &[f32],
    sinc_lut: &[f32],
    starts: &[i32; 4],
    rowoffs: &[i32; 4],
    alphas: &[f32; 4],
    slopes: &[f64; 4],
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn lane8(
        buf: &[f32],
        sinc_lut: &[f32],
        k: usize,
        starts: &[i32; 4],
        rowoffs: &[i32; 4],
        alphas: &[f32; 4],
        off: usize,
    ) -> (__m256d, __m256d) {
        let b = buf.as_ptr().add(*starts.get_unchecked(k) as usize + off);
        let ws_ptr = sinc_lut.as_ptr().add(*rowoffs.get_unchecked(k) as usize + off);
        let we_ptr = ws_ptr.add(SINC_TAP_COUNT);
        let alpha = _mm256_set1_ps(*alphas.get_unchecked(k));
        let ws = _mm256_loadu_ps(ws_ptr);
        let we = _mm256_loadu_ps(we_ptr);
        let w = _mm256_fmadd_ps(alpha, _mm256_sub_ps(we, ws), ws);
        let p = _mm256_mul_ps(_mm256_loadu_ps(b), w);
        (
            _mm256_cvtps_pd(_mm256_castps256_ps128(p)),
            _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)),
        )
    }
    #[inline(always)]
    unsafe fn add_cols(
        acc: __m256d,
        r0: __m256d,
        r1: __m256d,
        r2: __m256d,
        r3: __m256d,
    ) -> __m256d {
        let t0 = _mm256_unpacklo_pd(r0, r1);
        let t1 = _mm256_unpackhi_pd(r0, r1);
        let t2 = _mm256_unpacklo_pd(r2, r3);
        let t3 = _mm256_unpackhi_pd(r2, r3);
        let c0 = _mm256_permute2f128_pd(t0, t2, 0x20);
        let c1 = _mm256_permute2f128_pd(t1, t3, 0x20);
        let c2 = _mm256_permute2f128_pd(t0, t2, 0x31);
        let c3 = _mm256_permute2f128_pd(t1, t3, 0x31);
        let acc = _mm256_add_pd(acc, c0);
        let acc = _mm256_add_pd(acc, c1);
        let acc = _mm256_add_pd(acc, c2);
        _mm256_add_pd(acc, c3)
    }
    let mut acc = _mm256_setzero_pd();
    let mut off = 0usize;
    while off < SINC_TAP_COUNT {
        let (l0, h0) = lane8(buf, sinc_lut, 0, starts, rowoffs, alphas, off);
        let (l1, h1) = lane8(buf, sinc_lut, 1, starts, rowoffs, alphas, off);
        let (l2, h2) = lane8(buf, sinc_lut, 2, starts, rowoffs, alphas, off);
        let (l3, h3) = lane8(buf, sinc_lut, 3, starts, rowoffs, alphas, off);
        acc = add_cols(acc, l0, l1, l2, l3);
        acc = add_cols(acc, h0, h1, h2, h3);
        off += 8;
    }
    let sl = _mm256_loadu_pd(slopes.as_ptr());
    let r = _mm256_mul_pd(acc, sl);
    _mm_storeu_ps(out, _mm256_cvtpd_ps(r));
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
#[inline(always)]
unsafe fn gather_spline_4(
    buf: &[f32],
    sinc_lut: &[f32],
    starts: &[i32; 4],
    rowoffs: &[i32; 4],
    alphas: &[f32; 4],
    slopes: &[f64; 4],
    out: *mut f32,
) {
    for k in 0..4 {
        let b = &buf[starts[k] as usize..starts[k] as usize + SINC_TAP_COUNT];
        let ws = &sinc_lut[rowoffs[k] as usize..rowoffs[k] as usize + SINC_TAP_COUNT];
        let we = &sinc_lut
            [rowoffs[k] as usize + SINC_TAP_COUNT..rowoffs[k] as usize + 2 * SINC_TAP_COUNT];
        let mut result = 0.0f64;
        for t in 0..SINC_TAP_COUNT {
            let weight = alphas[k].mul_add(we[t] - ws[t], ws[t]);
            result += f64::from(b[t] * weight);
        }
        *out.add(k) = (slopes[k] * result) as f32;
    }
}

/// Convenience: the kaiser sinc LUT, built once and cached.
pub(crate) fn sinc_lut() -> &'static [f32] {
    use std::sync::OnceLock;
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| {
        let lut = build_kaiser_lut();
        if let Some(p) = std::env::var_os("LD_DUMP_LUT") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::File::create(&p) {
                for v in &lut {
                    let _ = writeln!(f, "{:08x}", v.to_bits());
                }
            }
        }
        lut
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_spline_reproduces_points() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0, 1.0, 0.0, 1.0];
        let (t, c) = make_interp_spline_scaled(&x, &y, 1).unwrap();
        let nt = t.len() - 2;
        let mut span = 1usize;
        for i in 0..4 {
            let (value, _) = eval_spline_value_deriv_k::<1>(&t, &c, nt, &mut span, x[i]);
            assert!((value - y[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn wow_median_mad_accepts_non_monotone_xq() {
        // Linear slopes +1 on [0, 2) and -2 on [2, 4]. With unsorted xq the
        // contiguous-run fast path is invalid and must fall back to per-point
        // evaluation: slopes are [-2, 1, -2, 1] -> sorted [-2, -2, 1, 1].
        let pp = PPoly {
            breaks: vec![0.0, 2.0, 4.0],
            coeffs: vec![vec![1.0, -2.0], vec![0.0, 4.0]],
        };
        let xq = [3.0, 0.5, 3.5, 1.0];
        let (median, mad) = wow_median_mad(&pp, &xq);
        assert_eq!(median, -0.5);
        assert_eq!(mad, 1.5);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[test]
    fn prep_linear4_falls_back_for_out_of_i32_coords() {
        let pp = PPoly {
            breaks: vec![0.0, 10.0],
            coeffs: vec![vec![1.0e12], vec![0.0]],
        };
        let xq = [1.0, 2.0, 3.0, 4.0];
        let mut starts = [0i32; 4];
        let mut rowoffs = [0i32; 4];
        let mut alphas = [0.0f32; 4];
        let mut slopes = [0.0f64; 4];
        let ok = unsafe {
            prep_linear4(
                &pp,
                xq.as_ptr(),
                0,
                0.0,
                0.001,
                7,
                1000,
                &mut starts,
                &mut rowoffs,
                &mut alphas,
                &mut slopes,
            )
        };
        assert!(!ok);
    }

    #[test]
    fn sinc_scaler_passes_through_aligned_signal() {
        // With identity wow factors and coordinates, resampling a constant
        // signal must preserve it exactly (LUT rows sum to 1).
        let lut = build_kaiser_lut();
        let buf = vec![7.0f32; 1000];
        let outwidth = 100;
        let lineoffset = 2;
        let eval_count = outwidth * (lineoffset + 1) + 300;
        let locs: Vec<f64> = (0..eval_count).map(|i| i as f64).collect();
        let wow = vec![1.0f64; eval_count];
        let mut out = vec![0.0f32; 300];
        scale_field_sinc(
            &buf,
            &mut out,
            &locs,
            &wow,
            &lut,
            SincScaleParams {
                lineoffset,
                outwidth,
                wow_level_adjust_smoothing: 0.0,
                level_adjust_threshold: 15.0,
            },
        );
        for &v in &out {
            assert!((v - 7.0).abs() < 1e-4, "got {v}");
        }
    }
}
