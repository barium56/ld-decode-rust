//! Analog audio post-processing (port of `RFDecode.audio_phase2` and the
//! `downscale_audio` helpers from core.py).
//!
//! `audio_phase2` runs the stage-2 LPF * de-emphasis filter over the whole
//! field's stage-1 audio with an overlap-save scheme, then `downscale_audio`
//! resamples it to 44.1 kHz interleaved int16 stereo for the `.pcm` output.

use crate::spec::{np_cmul_assign, DecoderSpec};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;

/// Port of `RFDecode.runfilter_audio_phase2`: one overlap-save window of the
/// stage-2 filter for both channels. `start` may be negative (Python's
/// negative-index slicing semantics: `frame[start : start + blocklen]`).
///
/// The FFT runs in f64 through the ducc backend, exactly like Python: the
/// float32 stage-1 audio is center-subtracted in float32 (numpy in-place),
/// then zero-padded into a float64 array (`np.zeros_like(audio2_filter)`)
/// before the transform, and the float64 filter + center re-add round in f64.
fn runfilter_audio_phase2(
    spec: &DecoderSpec,
    frame_audio: &[Vec<f32>; 2],
    start: i64,
) -> [Vec<f64>; 2] {
    let blocklen = spec.blocklen;
    let centers = [spec.audio_lfreq, spec.audio_rfreq];

    // Slice + center-subtract both channels in float32 (numpy in-place).
    let mut raws: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    for ch in 0..2 {
        let len = frame_audio[ch].len() as i64;
        // Python slice frame_audio[ch][start : start + blocklen]
        let (s, e) = if start < 0 {
            let s = (len + start).max(0);
            let e = (len + start + blocklen as i64).min(len);
            (s as usize, e as usize)
        } else {
            let s = start.min(len) as usize;
            let e = (start + blocklen as i64).min(len) as usize;
            (s, e)
        };
        let mut raw: Vec<f32> = if s < e {
            frame_audio[ch][s..e].to_vec()
        } else {
            Vec::new()
        };
        let center = centers[ch] as f32;
        for v in &mut raw {
            *v -= center;
        }
        raws[ch] = raw;
    }

    // 8.0 clip/dropout mask: raw left > 500 kHz deviation, widened by 8
    // samples each side with `np.convolve(mask, ones(17), mode="same") > 0`
    // (i.e. any flagged sample within +-8), applied to BOTH channels.
    let left = &raws[0];
    let mut clipmask = vec![false; left.len()];
    let any_clip = left.iter().any(|&v| v > 500000.0);
    if any_clip {
        const R: usize = 8;
        for (i, m) in clipmask.iter_mut().enumerate() {
            let lo = i.saturating_sub(R);
            let hi = (i + R + 1).min(left.len());
            *m = left[lo..hi].iter().any(|&v| v > 500000.0);
        }
        for ch in 0..2 {
            for (v, &m) in raws[ch].iter_mut().zip(&clipmask) {
                if m {
                    *v = 0.0;
                }
            }
        }
    }

    // The channels are independent once the clip mask exists, so run their
    // FFT-dominated tails in parallel (each output element is computed by the
    // exact same code path — bit-identical f64 results).
    let channels: Vec<Vec<f64>> = (0..2)
        .into_par_iter()
        .map(|ch| {
            let raw = raws[ch].clone();

        // `scipy.fft.fft` keeps the precision of its input, so WHICH branch
        // core.py's `runfilter_audio_phase2` takes decides the transform:
        //
        //  * `len(a2_in_real) < blocklen`: `a2_in = np.zeros_like(
        //    audio2_filter)` is a **complex128** buffer, so the transform is a
        //    full complex c2c in double. NTSC's fields (~20 850 stage-1
        //    samples) take this branch, and it is what the port has always
        //    done, only via `fft_real_full` (r2c + reflection), which differs
        //    from a complex c2c at the last bit -- invisible here because the
        //    result is then quantised to f32.
        //  * `len(a2_in_real) == blocklen`: `a2_in = a2_in_real` is the
        //    **float32** buffer itself, so the transform is a single-precision
        //    real FFT (complex64 output). Every PAL field is 34 685 samples, so
        //    every PAL stage-2 window takes this branch -- and getting it wrong
        //    is what made PAL's `.pcm` differ by 1 LSB on ~0.5% of samples.
        let n = raw.len().min(blocklen);
        let mut a2_fft: Vec<Complex64> = if n < blocklen {
            let mut a2_in = vec![Complex64::new(0.0, 0.0); blocklen];
            for (dst, &s) in a2_in[..n].iter_mut().zip(&raw[..n]) {
                *dst = Complex64::new(f64::from(s), 0.0);
            }
            crate::ffi_ducc::fft(&a2_in)
        } else {
            // f32 r2c, then numpy's `np.concatenate([h, conj(h[-2:0:-1])])`
            // reflection (exact in f32: the imaginary parts only change sign),
            // and only then widen to f64 for the filter multiply.
            let half = crate::ffi_ducc::rfft_f32(&raw[..n]);
            let mut full = vec![Complex64::new(0.0, 0.0); n];
            for (dst, &h) in full.iter_mut().zip(&half) {
                *dst = Complex64::new(f64::from(h.re), f64::from(h.im));
            }
            for k in 1..half.len() - 1 {
                let h = half[k];
                full[n - k] = Complex64::new(f64::from(h.re), -f64::from(h.im));
            }
            full
        };
        // Python's `a2_fft * audio2_filter` is a numpy complex128 array
        // multiply, whose SIMD kernel rounds with FMA (`np_cmul`), not the
        // plain 4-product complex multiply.  The difference is sub-LSB at
        // 16-bit but can flip the last code of a 24-bit sample, so the
        // audio path has to use numpy's arithmetic as well.
        np_cmul_assign(&mut a2_fft, &spec.filters.audio[ch].audio2_filter);
            let out_full = crate::ffi_ducc::ifft(&a2_fft);
            let mut output = Vec::with_capacity(raw.len());
            for v in out_full.iter().take(raw.len()) {
                output.push(v.re + centers[ch]);
            }
            output
        })
        .collect();
    let mut outputs: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    let mut channels = channels.into_iter();
    outputs[0] = channels.next().expect("channel 0");
    outputs[1] = channels.next().expect("channel 1");
    outputs
}

/// Port of `RFDecode.audio_phase2`: overlap-save stage-2 filtering of the
/// field's stage-1 audio.
///
/// Returns f64: Python's fast path (one block covering the whole field)
/// returns the raw f64 phase-2 result, and the slow path's f32 array stores
/// are rounded f64 -> f32 then widened back (same stored values).
///
/// The `bool` is whether the result came through the slow path, i.e. is
/// f32-quantised (Python's `output_audio2` has the dtype of the stage-1 audio
/// there). `downscale_audio` needs it: `nb_mean` sums in the array's dtype, so
/// an f32 array gives an f32 mean.
pub(crate) fn audio_phase2(spec: &DecoderSpec, field_audio: &[Vec<f32>; 2]) -> ([Vec<f64>; 2], bool) {
    let blocklen = spec.blocklen;
    let len = field_audio[0].len();
    // Copy the first block in its entirety, to keep audio and video samples aligned.
    let tmp = runfilter_audio_phase2(spec, field_audio, 0);
    if tmp[0].len() >= len {
        // Python's `return tmp[: len(output_audio2)]` keeps the f64 result.
        let mut out: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        for ch in 0..2 {
            out[ch] = tmp[ch][..len].to_vec();
        }
        return (out, false);
    }
    // Slow path: Python's `output_audio2` is an f32 array (dtype of the
    // stage-1 audio), so every store rounds f64 -> f32 (round-half-even).
    let mut output_audio2: [Vec<f32>; 2] = [vec![0.0f32; len], vec![0.0f32; len]];
    for ch in 0..2 {
        let n = tmp[ch].len().min(len);
        for (d, &s) in output_audio2[ch][..n].iter_mut().zip(&tmp[ch][..n]) {
            *d = s as f32;
        }
    }

    let askip = 512; // length of filters that needs to be chopped out of the ifft
    let sjump = blocklen - askip;

    let mut ostart = tmp[0].len();
    let mut sample = sjump;
    while sample < len.saturating_sub(sjump) {
        let tmp = runfilter_audio_phase2(spec, field_audio, sample as i64);
        let oend = ostart + tmp[0].len() - askip;
        for ch in 0..2 {
            for (d, &s) in output_audio2[ch][ostart..oend].iter_mut().zip(&tmp[ch][askip..]) {
                *d = s as f32;
            }
        }
        ostart += tmp[0].len() - askip;
        sample += sjump;
    }

    let tmp = runfilter_audio_phase2(spec, field_audio, len as i64 - blocklen as i64 - 1);
    if tmp[0].len() > askip {
        let tail = tmp[0].len() - askip;
        for ch in 0..2 {
            let dst_start = len - tail;
            for (d, &s) in output_audio2[ch][dst_start..].iter_mut().zip(&tmp[ch][askip..]) {
                *d = s as f32;
            }
        }
    }

    // Widen back so the rest of the pipeline sees f64 (the values are exactly
    // what Python's f32 array holds).
    let mut out: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for ch in 0..2 {
        out[ch] = output_audio2[ch].iter().map(|&v| f64::from(v)).collect();
    }
    (out, true)
}

/// Port of `_downscale_audio_compute_locs_and_swow`.
fn downscale_audio_compute_locs_and_swow(
    lineinfo: &[f64],
    line_period: f64,
    linelen: f64,
    linecount: usize,
    timeoffset: f64,
    freq: f64,
    scale: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    // Negative frequencies are a multiple of the HSYNC clock (--ntsc_audio_rate).
    let (timeoffset, freq) = if freq < 0.0 {
        (0.0, (1e6 / line_period) * -freq)
    } else {
        (timeoffset, freq)
    };
    let frametime = linecount as f64 / (1e6 / line_period);
    let soundgap = 1.0 / freq;

    // arange(timeoffset, frametime + soundgap/2, soundgap) -- np.arange's
    // element count is ceil((stop - start)/step).
    let n = (((frametime + soundgap / 2.0 - timeoffset) / soundgap).ceil() as usize).max(0);
    let arange: Vec<f64> = (0..n).map(|i| timeoffset + i as f64 * soundgap).collect();

    let mut locs = vec![0.0f64; n];
    let mut swow = vec![0.0f64; n];

    for (i, &t) in arange.iter().enumerate() {
        let linenum = ((t * 1e6) / line_period) + 1.0;
        let intlinenum = linenum as usize;

        let (lineloc_cur, lineloc_next) = if linenum < 0.0 {
            let cur = lineinfo[0] + linelen * linenum;
            (cur, cur + linelen)
        } else if lineinfo.len() > linenum as usize + 2 {
            (lineinfo[intlinenum], lineinfo[intlinenum + 1])
        } else {
            let cur = lineinfo[lineinfo.len() - 2];
            (cur, cur + linelen)
        };

        let mut sampleloc = lineloc_cur;
        sampleloc += (lineloc_next - lineloc_cur) * (linenum - linenum.floor());

        let mut sw = (lineloc_next - lineloc_cur) / linelen;
        sw = (sw - 1.0) + 1.0;
        if i > 0 && (sw - swow[i - 1]).abs() > 0.015 {
            sw = swow[i - 1];
        }
        swow[i] = sw;
        locs[i] = sampleloc / scale as f64;
    }

    (locs, swow, arange, frametime)
}

/// Port of `dsa_rescale_and_clip`. numba runs this on a float64 value and
/// `np.round` rounds half-to-even, so match both.
fn dsa_rescale_and_clip(infloat: f64, fullscale: f64) -> i32 {
    let value = (infloat * fullscale / 371081.0).round_ties_even() as i64;
    let lim = fullscale as i64 - 1;
    value.clamp(-lim, lim) as i32
}

/// Port of `_downscale_audio_to_output`: decimate the stage-2 audio to
/// interleaved int16/int32 (16 or 24-bit) at the output rate.
fn downscale_audio_to_output(
    locs: &[f64],
    swow: &[f64],
    audio_left: &[f64],
    audio_right: &[f64],
    audio_lfreq: f64,
    audio_rfreq: f64,
    source_f32: bool,
    fullscale: f64,
) -> (Vec<i32>, bool) {
    let mut output = vec![0i32; 2 * locs.len().saturating_sub(1)];
    let mut failed = false;

    for i in 0..locs.len().saturating_sub(1) {
        let start = locs[i] as usize;
        let end = locs[i + 1] as usize;
        if end > start && end <= audio_left.len() {
            // numba's `np.mean` sums **in the array's dtype** and divides in
            // that dtype too: a serial f32 accumulation for the f32 array
            // `audio_phase2`'s slow path produces, a serial f64 one otherwise.
            // Measured against `nb_mean` over 200 random slices of real audio:
            // f32-sum/f32-divide matches 200/200, f32-sum/f64-divide 23/200.
            // Using an f64 mean for the f32 case is not equivalent -- it moves
            // the pre-rounding value by ~1e-7 relative, which flips the final
            // i16 by one LSB on ~0.5% of samples.
            let mean = |s: usize, e: usize, data: &[f64]| -> f64 {
                if source_f32 {
                    let mut acc = 0.0f32;
                    for &v in &data[s..e] {
                        acc += v as f32;
                    }
                    f64::from(acc / (e - s) as f32)
                } else {
                    data[s..e].iter().sum::<f64>() / (e - s) as f64
                }
            };
            let output_left = mean(start, end, audio_left) * swow[i] - audio_lfreq;
            let output_right = mean(start, end, audio_right) * swow[i] - audio_rfreq;
            // Flipping audio here to line up with ralf/he010 digital sample.
            output[i * 2] = -dsa_rescale_and_clip(output_left, fullscale);
            output[i * 2 + 1] = -dsa_rescale_and_clip(output_right, fullscale);
        } else {
            failed = true;
        }
    }
    (output, failed)
}

/// Port of `downscale_audio`: resample the stage-2 audio to the output rate
/// (positive `freq` in Hz, e.g. 44100) and return interleaved int16 samples.
pub(crate) fn downscale_audio(
    spec: &DecoderSpec,
    audio: &[Vec<f64>; 2],
    lineinfo: &[f64],
    linecount: usize,
    timeoffset: f64,
    freq: f64,
    _startloc: u64,
    source_f32: bool,
    bits: u32,
) -> (Vec<i32>, f64) {
    let fullscale = ((1u64 << (bits - 1)) - 1) as f64;
    let (locs, swow, arange, frametime) = downscale_audio_compute_locs_and_swow(
        lineinfo,
        spec.sys_line_period,
        spec.linelen as f64,
        linecount,
        timeoffset,
        freq,
        spec.filters.audio_fdiv,
    );
    let (output16, failed) = downscale_audio_to_output(
        &locs,
        &swow,
        &audio[0],
        &audio[1],
        spec.audio_lfreq,
        spec.audio_rfreq,
        source_f32,
        fullscale,
    );
    if failed {
        tracing::warn!("Analog audio processing error, muting samples");
    }

    let next = *arange.last().unwrap_or(&0.0) - frametime;
    (output16, next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::DecodeRequest;
    use crate::spec::np_cmul;

    /// Reference for `runfilter_audio_phase2` with the stage-2 product
    /// selectable: numpy's FMA complex multiply (`np_cmul`) or the plain
    /// 4-product formula.  The synthetic input stays below the clip threshold,
    /// so the clip mask is inactive in both.
    fn stage2_reference(spec: &DecoderSpec, field: &[Vec<f32>; 2], use_fma: bool) -> [Vec<f64>; 2] {
        let blocklen = spec.blocklen;
        let centers = [spec.audio_lfreq, spec.audio_rfreq];
        let mut out: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        for ch in 0..2 {
            let n = field[ch].len().min(blocklen);
            let center = centers[ch];
            let raw: Vec<f32> = field[ch][..n].iter().map(|&v| v - center as f32).collect();
            let mut a2_fft: Vec<Complex64> = if n < blocklen {
                let mut a2_in = vec![Complex64::new(0.0, 0.0); blocklen];
                for (dst, &s) in a2_in[..n].iter_mut().zip(&raw) {
                    *dst = Complex64::new(f64::from(s), 0.0);
                }
                crate::ffi_ducc::fft(&a2_in)
            } else {
                let half = crate::ffi_ducc::rfft_f32(&raw);
                let mut full = vec![Complex64::new(0.0, 0.0); n];
                for (dst, &h) in full.iter_mut().zip(&half) {
                    *dst = Complex64::new(f64::from(h.re), f64::from(h.im));
                }
                for k in 1..half.len() - 1 {
                    let h = half[k];
                    full[n - k] = Complex64::new(f64::from(h.re), -f64::from(h.im));
                }
                full
            };
            for (v, &f) in a2_fft.iter_mut().zip(&spec.filters.audio[ch].audio2_filter) {
                *v = if use_fma { np_cmul(*v, f) } else { *v * f };
            }
            let ifft = crate::ffi_ducc::ifft(&a2_fft);
            out[ch] = ifft.iter().take(n).map(|v| v.re + center).collect();
        }
        out
    }

    fn check_stage2_product(spec: &DecoderSpec, n: usize) {
        let centers = [spec.audio_lfreq, spec.audio_rfreq];
        let mut field: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for ch in 0..2 {
            field[ch] = (0..n)
                .map(|i| {
                    let t = i as f64;
                    (centers[ch]
                        + 90000.0 * ((t * 0.37).sin() + 0.5 * (t * 0.011).cos()))
                        as f32
                })
                .collect();
        }
        let got = runfilter_audio_phase2(spec, &field, 0);
        let fma = stage2_reference(spec, &field, true);
        let plain = stage2_reference(spec, &field, false);
        for ch in 0..2 {
            assert_eq!(got[ch].len(), fma[ch].len());
            for (i, (a, b)) in got[ch].iter().zip(&fma[ch]).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "channel {ch} sample {i}: stage-2 product is not numpy's FMA complex multiply"
                );
            }
            assert!(
                fma[ch]
                    .iter()
                    .zip(&plain[ch])
                    .any(|(a, b)| a.to_bits() != b.to_bits()),
                "channel {ch}: test input does not distinguish FMA from plain multiply"
            );
        }
    }

    /// The stage-2 product `a2_fft * audio2_filter` must use numpy's FMA
    /// complex multiply.  The plain 4-product formula differs only in the
    /// last bits, which 16-bit output hides -- but it flipped one 24-bit WAV
    /// sample in the 84321-frame RF-Sample_CLV_NTSC_side2 decode.
    #[test]
    fn stage2_product_uses_numpy_fma_complex_multiply() {
        // NTSC: zero-padded f64 c2c branch (len < blocklen).
        let ntsc = DecoderSpec::new(&DecodeRequest::default()).unwrap();
        check_stage2_product(&ntsc, ntsc.blocklen / 5);
        // PAL: f32 rfft branch widened to f64 (len == blocklen).
        let mut req = DecodeRequest::default();
        req.system = crate::request::ColorSystem::Pal;
        let pal = DecoderSpec::new(&req).unwrap();
        check_stage2_product(&pal, pal.blocklen);
    }
}
