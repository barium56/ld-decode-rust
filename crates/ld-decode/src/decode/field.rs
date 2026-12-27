//! Field-level decoding (port of `Field` and `FieldNTSC` from the Python
//! ld-decode): sync-pulse detection, the vblank state machine, line-location
//! computation and refinement, colour-burst phase tracking, and the final
//! wow-compensated downscale to the TBC picture.

use std::sync::Arc;

use anyhow::Result;

use crate::decode::demodblock::VideoChannels;
use crate::decode::dropouts;
use rayon::prelude::*;

use crate::optimized::{
    eval_spline_at, make_interp_spline_scaled, scale_spline, scale_spline_pair,
    sinc_lut, spline_pieces_from_bspline, PPoly,
};
use crate::spec::{CalibLevels, DecoderSpec};

// Vblank state machine states (matching the Python HSYNC..EQPL2 order).
pub(crate) const STATE_HSYNC: u8 = 0;
pub(crate) const STATE_EQPL1: u8 = 1;
pub(crate) const STATE_VSYNC: u8 = 2;
pub(crate) const STATE_EQPL2: u8 = 3;

/// One detected pulse (start + length in samples).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pulse {
    pub start: f64,
    pub len: f64,
}

/// A pulse accepted by the vblank state machine.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValidPulse {
    pub state: u8,
    pub start: f64,
    pub len: f64,
    pub good: bool,
}

/// Everything the decoder needs from the previously decoded field.
/// The large buffers are `Arc`ed: `to_prevfield` takes them via
/// `std::mem::take` (ownership moves out of the consumed field), so the
/// snapshot is a pointer bump instead of a multi-megabyte memcpy.
#[derive(Clone)]
pub(crate) struct PrevField {
    pub linelocs: Vec<f64>,
    pub linecount: usize,
    pub is_first_field: bool,
    pub sync_confidence: i64,
    pub valid: bool,
    pub startloc: u64,
    pub readloc: u64,
    pub demod: Arc<Vec<f32>>,
    pub lineoffset: usize,
    pub outlinecount: usize,
    pub phase_adjust_median: f64,
    pub field_phase_id: i64,
    /// PAL: the burst phase adjustments of lines 7, 11, 15, 19.
    pub pal_phase_adjust: [f64; 4],
    /// TBC picture of the previous field (for 3D comb metrics).
    pub dspicture: Arc<Vec<u16>>,
    pub out_scale: f64,
}

impl PrevField {
    /// Port of `Field.skip_check`, evaluated on the previous field.
    fn skip_check(&self, spec: &DecoderSpec, levels: &CalibLevels) -> i64 {
        let mut score = 0i64;
        let mut vsync_lines = 0i64;
        let vsync_ire = levels.vsync_ire;

        for l in self.outlinecount..self.outlinecount + 8 {
            let l_adj = l + self.lineoffset;
            let _begin = f64::from(self.linelocs[l_adj]);
            let _length = spec.sys_line_period;
            let linelen = _length * line_freq_from_linelen_impl(spec, self.linelocs.len());
            let start = _begin as usize;
            let end = (_begin + linelen) as usize + 1;
            if start >= end || end > self.demod.len() {
                continue;
            }
            let median = median_f32(&mut self.demod[start..end].to_vec());
            let line_ire = levels.hztoire(f64::from(median));

            if inrange(f64::from(line_ire), f64::from(vsync_ire - 10.0), f64::from(vsync_ire / 2.0))
            {
                vsync_lines += 1;
            } else if inrange(f64::from(line_ire), -5.0, 5.0) {
                score += 1;
            } else {
                score -= 1;
            }
        }

        if vsync_lines >= 2 {
            100
        } else if vsync_lines == 1 && score > 0 {
            50
        } else if score > 0 {
            25
        } else {
            0
        }
    }
}

/// The demodulated input window a field decodes from.
pub(crate) struct FieldData {
    pub input: Vec<f32>,
    pub video: VideoChannels,
    pub rfhpf: Arc<Vec<f32>>,
    /// Background `std_f32(rfhpf)` job started as soon as the rfhpf channel is
    /// assembled, joined during `finish_field`.
    pub rf_std_pending: Option<std::thread::JoinHandle<f64>>,
    /// Stage-2 filtered analog audio, [left, right] (after `audio_phase2`);
    /// f64 like Python's fast-path result. Filled lazily from `audio_pend`
    /// right before the audio downscale consumes it.
    pub audio: [Vec<f64>; 2],
    /// Background `audio_phase2` job for this field (spawned right after
    /// assembly so it overlaps the serial `process`/wow/sinc path). The cell
    /// carries `Ok(audio2)` or `Err(())` on worker panic; `downscale` waits
    /// for it before the audio resample. `OnceLock` keeps `Field` `Sync` so
    /// the existing `rayon::join`/`par_iter` borrows stay legal.
    ///
    /// The `bool` is "stage 2 stored through Python's f32 slow path": the audio
    /// downscale's `nb_mean` must then accumulate in f32 (see
    /// `audio::downscale_audio_to_output`).
    pub audio_pend: Option<Arc<std::sync::OnceLock<Result<([Vec<f64>; 2], bool), ()>>>>,
    /// Whether `audio` holds f32-quantised values (Python's slow path).
    pub audio_f32: bool,
    /// EFM equalised signal (i16), for the .efm output.
    pub efm: Vec<i16>,
    pub startloc: u64,
}

impl Drop for FieldData {
    fn drop(&mut self) {
        // A field can be discarded (redo, rejected field, analog audio off)
        // before `downscale` consumes `audio_pend`. That background job is
        // spawned on the global rayon pool and still calls the FFT; wait for
        // it here so no worker can outlive the decoder and touch C++ statics
        // while the process is shutting down.
        if let Some(cell) = self.audio_pend.take() {
            while cell.get().is_none() {
                std::thread::yield_now();
            }
        }
        if let Some(h) = self.rf_std_pending.take() {
            let _ = h.join();
        }
    }
}

/// A decoded field. Owns a working copy of the calibration levels (the
/// `getpulses` retry may recalibrate ire0) and its own `Arc` handle to the
/// spec, so a field can outlive any borrow of the decoder that built it.
#[allow(dead_code)]
pub(crate) struct Field {
    pub spec: Arc<DecoderSpec>,
    pub levels: CalibLevels,
    pub data: FieldData,
    pub prevfield: Option<PrevField>,
    pub fields_written: usize,
    pub readloc: u64,
    pub initphase: bool,

    pub inlinelen: usize,
    pub outlinelen: usize,
    pub lineoffset: usize,
    pub valid: bool,
    pub sync_confidence: i64,
    pub outlinecount: usize,
    pub linecount: Option<usize>,

    pub rawpulses: Vec<Pulse>,
    pub validpulses: Vec<ValidPulse>,
    pub linelocs: Vec<f64>,
    pub linelocs0: Vec<f64>,
    pub linelocs1: Vec<f64>,
    pub linelocs2: Vec<f64>,
    /// The decoder MTF level used for this field's demodulation.
    pub mtf_level: f64,
    pub linebad: Vec<bool>,
    pub nextfieldoffset: Option<f64>,
    pub vblank_next: Option<f64>,
    pub is_first_field: Option<bool>,
    pub needrerun: bool,
    pub skipdetected: bool,
    /// PAL: the burst phase adjustments of lines 7, 11, 15, 19 (seeds the
    /// next field's).
    pub pal_phase_adjust: [f64; 4],
    pub phase_adjust_median: f64,
    pub field_phase_id: i64,
    pub phase_id_fallback: bool,
    /// PAL 4-field position from line 6 / parity, and the burst phase on
    /// lines 7/11/15/19 in half-cycles (see `settle_pal_phase_id`).
    pub phase_m4: Option<i64>,
    pub burst_phase: Option<f64>,
    pub line0loc: Option<f64>,
    pub trust_window: bool,
    pub decoded_imtf_strength: f64,
    pub decoded_video_eq: Option<Vec<(f64,f64)>>,
    pub burstmedian: f64,
    pub linecode: Vec<Option<i64>>,
    pub out_scale: f64,
    /// The TBC picture (u16) once downscaled.
    pub dspicture: Vec<u16>,
    /// The picture to write when it differs from `dspicture` (the PAL audio
    /// image canceller's cleaned picture); empty when absent.
    pub dspicture_out: Vec<u16>,
    /// Dropout detection result, computed as a side task during downscale and
    /// consumed by buildmetadata (dropouts are pure over the field's decoded
    /// data, so precomputing them early is observationally identical).
    pub dropouts_cached: Option<(Vec<usize>, Vec<usize>, Vec<usize>)>,
    /// `std_f32(data.rfhpf)` computed in the background during `process()` so
    /// dropout detection does not pay its serial latency pass.
    pub dropout_rf_std: Option<f64>,
    /// The raw (f32) downscaled luma.
    /// Downscaled interleaved audio (int16 values, or genuine 24-bit values
    /// in int32 for CVBS output).
    pub dsaudio: Vec<i32>,
    /// EFM slice for the .efm output (fed to the PLL at write time).
    pub efmout: Vec<i16>,
    pub lt: Timings,
}

/// Timing expectations derived from the measured pulses (port of `get_timings`).
#[derive(Clone, Default)]
pub(crate) struct Timings {
    pub hsync: (f64, f64),
    pub eq: (f64, f64),
    pub vsync: (f64, f64),
    pub hsync_median: f64,
    pub hsync_offset: f64,
}

fn inrange(a: f64, mi: f64, ma: f64) -> bool {
    a >= mi && a <= ma
}

/// Which readlocs the `LD_DUMP_LLSTAGES` dump is limited to. Defaults to the
/// two long-standing s16 probe fields; `LD_DUMP_LLSTAGES_RL` overrides with a
/// comma-separated list.
/// Readloc of the field currently being processed by the hsync refinement, for
/// the free zero-crossing helpers that have no access to the field.
static CUR_READLOC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// `LD_DUMP_ZC2_RAW` destination and its readloc filter. Both are probed once
/// per zero crossing (tens of thousands of times per field, from every pool
/// worker), so they are cached values rather than fresh `std::env` reads — on
/// Windows each read takes a process-wide lock plus a syscall, and the shared
/// lock serializes otherwise independent burst/sinc workers.
static ZC2_RAW_PATH: crate::envflag::CachedVar = crate::envflag::CachedVar::new("LD_DUMP_ZC2_RAW");
static ZC_RL: crate::envflag::CachedVar = crate::envflag::CachedVar::new("LD_DUMP_ZC_RL");

/// `LD_DUMP_ZC2_RAW` honouring an optional `LD_DUMP_ZC_RL` readloc filter.
#[inline]
fn zc2_dump_ok() -> bool {
    if !ZC2_RAW_PATH.is_present() {
        return false;
    }
    let rl = CUR_READLOC.load(std::sync::atomic::Ordering::Relaxed);
    let f = ZC_RL.str_or_empty();
    if f.trim().is_empty() {
        return true;
    }
    f.split(',')
        .any(|s| s.trim().parse::<u64>().ok() == Some(rl))
}

fn llstages_ok(readloc: u64) -> bool {
    if let Ok(f) = std::env::var("LD_DUMP_LLSTAGES_RL") {
        if !f.trim().is_empty() {
            return f
                .split(',')
                .any(|s| s.trim().parse::<u64>().ok() == Some(readloc));
        }
    }
    readloc == 1334631232 || readloc == 1341417600
}

// ---------------------------------------------------------------------------
// Zero-crossing and pulse detection (utils.calczc / findpulses)
// ---------------------------------------------------------------------------

/// Port of `calczc_findfirst`.
fn calczc_findfirst(data: &[f32], target: f64, rising: bool) -> Option<usize> {
    if rising {
        (1..data.len()).find(|&i| f64::from(data[i - 1]) < target && f64::from(data[i]) >= target)
    } else {
        (1..data.len()).find(|&i| f64::from(data[i - 1]) > target && f64::from(data[i]) <= target)
    }
}

/// Port of `calczc_do`: linear-interpolated zero crossing.
pub(crate) fn calczc_do(
    data: &[f32],
    start_offset: usize,
    target: f64,
    edge: i32,
    count: usize,
) -> Option<f64> {
    let icount = count + 1;
    let edge = if edge == 0 {
        if f64::from(data.get(start_offset).copied().unwrap_or(target as f32)) < target {
            1
        } else {
            -1
        }
    } else {
        edge
    };

    let end = (start_offset + icount).min(data.len());
    let loc = calczc_findfirst(&data[start_offset..end], target, edge == 1)?;

    let x = start_offset + loc;
    let a = f64::from(data[x - 1]) - target;
    let b = f64::from(data[x]) - target;

    if b - a != 0.0 {
        let y = -a / (-a + b);
        Some(x as f64 - 1.0 + y)
    } else {
        Some(x as f64 - 1.0)
    }
}

/// Port of `calczc_do` when the Python target is a float32 scalar (e.g.
/// `(porch_level + sync_level) / 2`): numba keeps the arithmetic in f32.
pub(crate) fn calczc_do_f32(
    data: &[f32],
    start_offset: usize,
    target: f32,
    edge: i32,
    count: usize,
) -> Option<f64> {
    let icount = count + 1;
    let edge = if edge == 0 {
        if data.get(start_offset).copied().unwrap_or(target) < target {
            1
        } else {
            -1
        }
    } else {
        edge
    };

    let end = (start_offset + icount).min(data.len());
    let loc = calczc_findfirst_f32(&data[start_offset..end], target, edge == 1)?;

    let x = start_offset + loc;
    let a = data[x - 1] - target;
    let b = data[x] - target;

    if zc2_dump_ok() {
        use std::io::Write;
        let p = ZC2_RAW_PATH.get().unwrap();
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
            let _ = writeln!(f, "x={} a={:.17} b={:.17} target={:.17} d0={:.9} d1={:.9}", x, a, b, target, data[x - 1], data[x]);
        }
    }

    if b - a != 0.0 {
        let y = -a / (-a + b);
        Some(x as f64 - 1.0 + f64::from(y))
    } else {
        Some(x as f64 - 1.0)
    }
}

fn calczc_findfirst_f32(data: &[f32], target: f32, rising: bool) -> Option<usize> {
    if rising {
        (1..data.len()).find(|&i| data[i - 1] < target && data[i] >= target)
    } else {
        (1..data.len()).find(|&i| data[i - 1] > target && data[i] <= target)
    }
}

/// Port of `calczc`. `edge`: -1 falling, 0 either, 1 rising.
pub(crate) fn calczc(
    data: &[f32],
    start_offset: usize,
    target: f64,
    edge: i32,
    count: usize,
    reverse: bool,
) -> Option<f64> {
    if reverse {
        let end = start_offset.min(data.len().saturating_sub(1));
        let mut rev: Vec<f32> = data[..=end].iter().rev().copied().collect();
        let rev_zc = calczc_do(&mut rev, 0, target, edge, count);
        rev_zc.map(|zc| start_offset as f64 - zc)
    } else {
        calczc_do(data, start_offset, target, edge, count)
    }
}

/// The f32 threshold equivalent to the f64 predicate `f64::from(x) > high`.
///
/// The scan in [`findpulses`] compares every sample against `high` as f64,
/// which costs a widen per sample. Because f32 -> f64 is exact and strictly
/// order-preserving, `f64::from(x) > high` is *exactly* `x > t` when `t` is the
/// **largest** f32 with `f64::from(t) <= high`: any `x > t` is at least the next
/// f32 above `t`, which by construction exceeds `high`; and any `x <= t` cannot
/// exceed it. NaN is neither `> t` nor `<= t`, matching the f64 comparison's
/// unordered result, which is what leaves the pulse state unchanged on NaN.
///
/// So hoisting the comparison into f32 changes no decision, only its width.
fn f32_threshold(high: f64) -> f32 {
    debug_assert!(!high.is_nan(), "pulse threshold must not be NaN");
    let t = high as f32;
    if t.is_nan() || f64::from(t) <= high {
        return t;
    }
    // One f32 step toward -inf: `bits - 1` for positive values, `bits + 1` for
    // negative ones (the sign bit puts the magnitude order backwards).
    let bits = t.to_bits();
    let down = if t > 0.0 {
        bits - 1
    } else if t < 0.0 {
        bits + 1
    } else {
        // `t` is a zero: `f64::from(t) > high` means `high < 0`, and the next
        // value below either zero is the negative subnormal closest to it.
        0x8000_0001
    };
    f32::from_bits(down)
}

/// Port of `findpulses_numba_raw` + `findpulses`: locate pulses by looking at
/// areas of `sync_ref` below `high`.
///
/// The run boundaries are the only thing the state machine reacts to, so this is
/// the scalar form of that machine — kept as the reference the vector path is
/// differentially tested against, and used verbatim on targets without AVX2.
#[allow(dead_code)]
pub(crate) fn findpulses_scalar(sync_ref: &[f32], high: f64) -> Vec<Pulse> {
    let mut in_pulse = sync_ref.first().map_or(false, |&v| f64::from(v) <= high);
    let mut starts = Vec::new();
    let mut lengths = Vec::new();
    let mut cur_start = 0usize;

    for (pos, &value) in sync_ref.iter().enumerate() {
        if in_pulse {
            if f64::from(value) > high {
                let length = pos - cur_start;
                // Python's findpulses_numba_raw defaults: min_synclen=0,
                // max_synclen=5000.  Long sub-threshold runs (noise in the
                // no-signal zones) must be dropped exactly like python.
                if length <= 5000 && cur_start != 0 {
                    starts.push(cur_start as f64);
                    lengths.push(length as f64);
                }
                in_pulse = false;
            }
        } else if f64::from(value) <= high {
            cur_start = pos;
            in_pulse = true;
        }
    }

    starts
        .into_iter()
        .zip(lengths)
        .map(|(start, len)| Pulse { start, len })
        .collect()
}

/// [`findpulses_scalar`], with the sample scan done 16 at a time.
///
/// `compute_linelocs` runs this over the whole field's `demod_05` (~665k
/// samples) on the *serial* tail, where it was **1.24 ms/field** — the largest
/// single serial item left now that the demod pool runs ahead of the tail
/// (`pffold` 0.63 ms). The state machine only changes state on a threshold
/// crossing, so each 16-sample chunk becomes two bitmasks and the transitions
/// are read out of them with `trailing_zeros`; the pulse bookkeeping is then
/// identical arithmetic on identical indices, and the tail (< 16 samples) runs
/// the scalar loop. See [`f32_threshold`] for why the compare may be f32.
pub(crate) fn findpulses(sync_ref: &[f32], high: f64) -> Vec<Pulse> {
    #[cfg(not(target_feature = "avx2"))]
    {
        findpulses_scalar(sync_ref, high)
    }
    #[cfg(target_feature = "avx2")]
    {
        use core::arch::x86_64::*;
        let n = sync_ref.len();
        if n == 0 {
            return Vec::new();
        }
        let t = f32_threshold(high);
        let mut starts: Vec<f64> = Vec::new();
        let mut lengths: Vec<f64> = Vec::new();
        let mut cur_start = 0usize;
        let mut in_pulse = sync_ref[0] <= t;
        let mut pos = 0usize;
        unsafe {
            let tv = _mm256_set1_ps(t);
            while pos + 16 <= n {
                let p = sync_ref.as_ptr().add(pos);
                let a = _mm256_loadu_ps(p);
                let b = _mm256_loadu_ps(p.add(8));
                // Bit k set = sample pos+k is above `t` (resp. at/below it).
                // NaN sets neither bit, exactly like the f64 predicates.
                let mut g = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(a, tv)) as u32)
                    | ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(b, tv)) as u32) << 8);
                let mut l = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(a, tv)) as u32)
                    | ((_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(b, tv)) as u32) << 8);
                loop {
                    // Only one kind of event can matter in the current state,
                    // so an empty mask for that kind ends the chunk.
                    let mask = if in_pulse { g } else { l };
                    if mask == 0 {
                        break;
                    }
                    let k = mask.trailing_zeros();
                    if in_pulse {
                        let length = pos + k as usize - cur_start;
                        if length <= 5000 && cur_start != 0 {
                            starts.push(cur_start as f64);
                            lengths.push(length as f64);
                        }
                        in_pulse = false;
                    } else {
                        cur_start = pos + k as usize;
                        in_pulse = true;
                    }
                    // k <= 15, so the shift is in range.
                    let keep = u32::MAX << (k + 1);
                    g &= keep;
                    l &= keep;
                }
                pos += 16;
            }
        }
        for (off, &value) in sync_ref[pos..].iter().enumerate() {
            if in_pulse {
                if value > t {
                    let length = pos + off - cur_start;
                    if length <= 5000 && cur_start != 0 {
                        starts.push(cur_start as f64);
                        lengths.push(length as f64);
                    }
                    in_pulse = false;
                }
            } else if value <= t {
                cur_start = pos + off;
                in_pulse = true;
            }
        }
        starts
            .into_iter()
            .zip(lengths)
            .map(|(start, len)| Pulse { start, len })
            .collect()
    }
}

fn median_f32(values: &mut [f32]) -> f32 {
    assert!(!values.is_empty());
    let mid = values.len() / 2;
    let cmp = |a: &f32, b: &f32| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Greater);
    if values.len().is_multiple_of(2) {
        let (left, &mut hi, _) = values.select_nth_unstable_by(mid, cmp);
        let lo = *left.iter().max_by(|a, b| cmp(a, b)).unwrap();
        (lo + hi) / 2.0
    } else {
        let (_, &mut median, _) = values.select_nth_unstable_by(mid, cmp);
        median
    }
}

/// Median of a small slice without a heap allocation (the hsync porch and
/// sync windows are tens of samples and run 266 times per field).
#[inline]
fn median_f32_small(values: &[f32]) -> f32 {
    const STACK: usize = 512;
    if values.len() <= STACK {
        let mut buf = [0.0f32; STACK];
        buf[..values.len()].copy_from_slice(values);
        median_f32(&mut buf[..values.len()])
    } else {
        median_f32(&mut values.to_vec())
    }
}

fn median_f64_(values: &mut [f64]) -> f64 {
    assert!(!values.is_empty());
    let mid = values.len() / 2;
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Greater);
    if values.len().is_multiple_of(2) {
        let (left, &mut hi, _) = values.select_nth_unstable_by(mid, cmp);
        let lo = *left.iter().max_by(|a, b| cmp(a, b)).unwrap();
        (lo + hi) / 2.0
    } else {
        let (_, &mut median, _) = values.select_nth_unstable_by(mid, cmp);
        median
    }
}

fn mean_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

fn rms(values: &[f32]) -> f32 {
    let mean = mean_f32(values);
    let square_mean = values
        .iter()
        .map(|&v| (v - mean) * (v - mean))
        .sum::<f32>()
        / values.len() as f32;
    square_mean.sqrt()
}

fn line_freq_from_linelen_impl(spec: &DecoderSpec, linelen: usize) -> f64 {
    let samplesperline = spec.freq / linelen as f64;
    samplesperline * linelen as f64
}

// ---------------------------------------------------------------------------
// Field construction
// ---------------------------------------------------------------------------

fn line6_burst_state(level6: Option<f64>, median: f64) -> Option<bool> {
    let level6 = level6?;
    if median * 0.8 <= level6 && level6 <= median * 1.2 {
        Some(true)
    } else if level6 < median * 0.2 {
        Some(false)
    } else {
        None
    }
}

fn line6_burst_self_referenced(
    level6: Option<f64>,
    level5: Option<f64>,
    median: f64,
) -> Option<bool> {
    let (Some(level6), Some(level5)) = (level6, level5) else {
        return None;
    };
    if level6 <= 0.0 || level5 <= 0.0 {
        return None;
    }
    if median * 0.8 <= level6 && level6 <= median * 1.2 {
        return Some(true);
    }
    if level6 <= 2.0 * level5 && level6 < (level5 + median) / 2.0 && level6 < median * 0.8 {
        return Some(false);
    }
    None
}

fn circular_mean_halfcycles(phases: &[f64]) -> f64 {
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for &p in phases {
        let a = std::f64::consts::PI * p;
        re += a.cos();
        im += a.sin();
    }
    (im.atan2(re) / std::f64::consts::PI).rem_euclid(2.0)
}

impl Field {
    pub fn new(
        spec: Arc<DecoderSpec>,
        levels: CalibLevels,
        data: FieldData,
        prevfield: Option<PrevField>,
        fields_written: usize,
        readloc: u64,
        initphase: bool,
        mtf_level: f64,
    ) -> Self {
        let outlinecount = (spec.sys_frame_lines / 2) + 1;
        let linelen = spec.linelen;
        let outlinelen = spec.sys_outlinelen;
        let mut field = Field {
            spec,
            levels,
            data,
            prevfield,
            fields_written,
            readloc,
            initphase,
            inlinelen: linelen,
            outlinelen,
            lineoffset: 0,
            valid: false,
            sync_confidence: 100,
            outlinecount,
            linecount: None,
            rawpulses: Vec::new(),
            validpulses: Vec::new(),
            linelocs: Vec::new(),
            linelocs0: Vec::new(),
            linelocs1: Vec::new(),
            linelocs2: Vec::new(),
            mtf_level,
            linebad: Vec::new(),
            nextfieldoffset: None,
            vblank_next: None,
            is_first_field: None,
            needrerun: false,
            skipdetected: false,
            phase_adjust_median: 0.0,
            pal_phase_adjust: [0.0; 4],
            field_phase_id: 1,
            phase_id_fallback: false,
            phase_m4: None,
            burst_phase: None,
            line0loc: None,
            trust_window: false,
            decoded_imtf_strength: 0.0,
            decoded_video_eq: None,
            burstmedian: 0.0,
            linecode: vec![None; 3],
            out_scale: 0.0,
            dspicture: Vec::new(),
            dspicture_out: Vec::new(),
            dropouts_cached: None,
            dropout_rf_std: None,
            dsaudio: Vec::new(),
            efmout: Vec::new(),
            lt: Timings::default(),
        };
        field.update_out_scale();
        field
    }

    fn update_out_scale(&mut self) {
        // (output_white - output_black) / (100 - vsync_ire); the codes are
        // NTSC 0xC800 / 0x0400, PAL 0xD300 / 0x0100.
        let (white, black) = if self.spec.sys.pal { (54016.0, 256.0) } else { (51200.0, 1024.0) };
        self.out_scale = (white - black) / (100.0 - self.levels.vsync_ire);
    }

    pub fn is_first_field(&self) -> bool {
        self.is_first_field.unwrap_or(false)
    }

    /// Snapshot the state a later field needs from this one (port of the
    /// `prevfield` chain in the Python decoder).
    pub fn to_prevfield_clone(&self) -> PrevField {
        PrevField {
            linelocs: self.linelocs.clone(),
            linecount: self.linecount.unwrap_or(0),
            is_first_field: self.is_first_field(),
            sync_confidence: self.sync_confidence,
            valid: self.valid,
            startloc: self.data.startloc,
            readloc: self.readloc,
            demod: Arc::new(self.data.video.demod.clone()),
            lineoffset: self.lineoffset,
            outlinecount: self.outlinecount,
            phase_adjust_median: self.phase_adjust_median,
            field_phase_id: self.field_phase_id,
            pal_phase_adjust: self.pal_phase_adjust,
            dspicture: Arc::new(self.dspicture.clone()),
            out_scale: self.out_scale,
        }
    }

    pub fn to_prevfield(&mut self) -> PrevField {
        PrevField {
            linelocs: self.linelocs.clone(),
            linecount: self.linecount.unwrap_or(0),
            is_first_field: self.is_first_field(),
            sync_confidence: self.sync_confidence,
            valid: self.valid,
            startloc: self.data.startloc,
            readloc: self.readloc,
            demod: Arc::new(std::mem::take(&mut self.data.video.demod)),
            lineoffset: self.lineoffset,
            outlinecount: self.outlinecount,
            phase_adjust_median: self.phase_adjust_median,
            field_phase_id: self.field_phase_id,
            pal_phase_adjust: self.pal_phase_adjust,
            dspicture: Arc::new(std::mem::take(&mut self.dspicture)),
            out_scale: self.out_scale,
        }
    }

    // -----------------------------------------------------------------------
    // Line geometry helpers
    // -----------------------------------------------------------------------

    pub fn get_linelen(&self, line: Option<usize>, linelocs: Option<&[f64]>) -> f64 {
        let linelocs = match linelocs {
            Some(l) => l,
            None if !self.linelocs.is_empty() => &self.linelocs,
            None => return self.inlinelen as f64,
        };
        let Some(line) = line else {
            return self.inlinelen as f64;
        };
        if line + 1 >= linelocs.len() {
            return self.inlinelen as f64;
        }

        let linecount = self.linecount.unwrap_or(0);
        let length = if line >= linecount + self.lineoffset {
            f64::from(linelocs[line]) - f64::from(linelocs[line - 1])
        } else if line > 0 {
            (f64::from(linelocs[line + 1]) - f64::from(linelocs[line - 1])) / 2.0
        } else {
            f64::from(linelocs[line + 1]) - f64::from(linelocs[line])
        };

        if length <= 0.0 {
            self.inlinelen as f64
        } else {
            length
        }
    }

    pub fn get_linefreq(&self, line: Option<usize>, linelocs: Option<&[f64]>) -> f64 {
        let length = self.get_linelen(line, linelocs);
        // samplesperline = freq / linelen (MHz / samples)
        let samplesperline = self.spec.freq / self.inlinelen as f64;
        samplesperline * length
    }

    pub fn usectoinpx(&self, x: f64, line: Option<usize>, linelocs: Option<&[f64]>) -> f64 {
        x * self.get_linefreq(line, linelocs)
    }

    pub fn inpxtousec(&self, x: f64, line: Option<usize>) -> f64 {
        x / self.get_linefreq(line, None)
    }

    pub fn usectooutpx(&self, x: f64) -> f64 {
        x * self.spec.sys_outfreq
    }

    /// Port of `lineslice`: a slice (start, end) of the pre-TBC demod window
    /// for line `l`.
    pub fn lineslice(
        &self,
        l: usize,
        begin: Option<f64>,
        length: Option<f64>,
        linelocs: Option<&[f64]>,
        begin_offset: f64,
    ) -> (usize, usize) {
        let linelocs = match linelocs {
            Some(l) => l,
            None => &self.linelocs,
        };
        let l_adj = l + self.lineoffset;
        if l_adj >= linelocs.len() {
            return (0, 0);
        }
        let mut _begin = linelocs[l_adj];
        if let Some(begin) = begin {
            _begin += self.usectoinpx(begin, Some(l_adj), Some(linelocs));
        }
        let _length = match length {
            Some(l) => l,
            None => self.spec.sys_line_period,
        };
        let _length = self.usectoinpx(_length, None, Some(linelocs));

        ((_begin + begin_offset) as usize, (_begin + _length + begin_offset) as usize + 1)
    }

    /// Port of `lineslice_tbc(..., keepphase=True)`.
    pub fn lineslice_tbc_keepphase(
        &self,
        l: usize,
        begin: Option<f64>,
        length: Option<f64>,
    ) -> (usize, usize) {
        let outlinelen = self.outlinelen as f64;
        let mut _begin = outlinelen * (l - 1) as f64;
        let begin_offset = match begin {
            Some(b) => {
                let o = self.usectooutpx(b);
                (o / 4.0).floor() * 4.0
            }
            None => 0.0,
        };
        _begin += begin_offset;
        let _length = match length {
            Some(l) => self.usectooutpx(l),
            None => outlinelen,
        };
        (
            _begin.round_ties_even() as usize,
            (_begin + _length).round_ties_even() as usize,
        )
    }

    /// Port of `lineslice_tbc`: a slice of the TBC picture for (pre-TBC) line `l`.
    pub fn lineslice_tbc(&self, l: usize, begin: Option<f64>, length: Option<f64>) -> (usize, usize) {
        let outlinelen = self.outlinelen as f64;
        let mut _begin = outlinelen * (l - 1) as f64;
        let begin_offset = match begin {
            Some(b) => self.usectooutpx(b),
            None => 0.0,
        };
        _begin += begin_offset;
        let _length = match length {
            Some(l) => self.usectooutpx(l),
            None => outlinelen,
        };
        (
            _begin.round_ties_even() as usize,
            (_begin + _length).round_ties_even() as usize,
        )
    }

    // -----------------------------------------------------------------------
    // Level conversions
    // -----------------------------------------------------------------------

    pub fn hz_to_output_array(&self, input: &[f32]) -> Vec<u16> {
        // Numba compiles the reference loop with fastmath, which rewrites
        // input*scale + offset + 0.5 into these fused double operations:
        //   base = fma(-vsync, out_scale, output_zero + 0.5)
        //   value = fma((input - ire0) * out_scale, 1/hz_ire, base)
        let recip = 1.0 / self.levels.hz_ire;
        let base = (-self.levels.vsync_ire)
            .mul_add(self.out_scale, self.spec.sys_output_zero as f64 + 0.5);
        // Elementwise map: chunk-parallel with identical per-sample
        // arithmetic, so the output is bit-identical to the serial loop.
        let mut out = vec![0u16; input.len()];
        out.par_chunks_mut(16384)
            .zip(input.par_chunks(16384))
            .for_each(|(dst, src)| {
                for (slot, &sample) in dst.iter_mut().zip(src.iter()) {
                    let scaled = (f64::from(sample) - self.levels.ire0) * self.out_scale;
                    let value = scaled.mul_add(recip, base);
                    *slot = value.clamp(0.0, 65535.0) as u16;
                }
            });
        out
    }

    #[allow(dead_code)]
    pub fn hz_to_output_scalar(&self, input: f64) -> f64 {
        let mut reduced = (input - self.levels.ire0) / self.levels.hz_ire;
        reduced -= self.levels.vsync_ire;
        (((reduced * self.out_scale) + self.spec.sys_output_zero as f64).clamp(0.0, 65535.0) + 0.5)
            as u16 as f64
    }

    pub fn output_to_ire(&self, output: f64) -> f64 {
        ((output - self.spec.sys_output_zero as f64) / self.out_scale)
            + self.levels.vsync_ire
    }

    // -----------------------------------------------------------------------
    // Sync detection
    // -----------------------------------------------------------------------

    /// Port of `getpulses`: find raw sync pulses, recalibrating ire0 once on
    /// the first field if nothing is found.
    pub fn getpulses(&mut self, do_retry: bool) -> Vec<Pulse> {
        if let Some(p) = std::env::var_os("LD_DUMP_PULSES") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&p)
            {
                let _ = writeln!(f, "# getpulses do_retry={} readloc={}", do_retry, self.readloc);
                for pl in findpulses(&self.data.video.demod_05, self.levels.iretohz(-20.0)) {
                    let _ = writeln!(f, "{} {}", pl.start, pl.len);
                }
            }
        }
        let pulse_hz_min = self.levels.iretohz(self.levels.vsync_ire - 20.0);
        let pulse_hz_max = self.levels.iretohz(-20.0);
        let _ = pulse_hz_min;
        if let Some(p) = std::env::var_os("LD_DUMP_PULSE_THRESH") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&p)
            {
                let _ = writeln!(
                    f,
                    "# readloc={} high={:.17} ire0={:.17} hz_ire={:.17} vsync_ire={:.17}",
                    self.readloc,
                    pulse_hz_max,
                    self.levels.ire0,
                    self.levels.hz_ire,
                    self.levels.vsync_ire
                );
            }
        }
        if self.readloc == 0 || self.readloc == 39957120 {
            if let Some(p) = std::env::var_os("LD_DUMP_DEMOD05") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(f, "# pass rl={} fields_written={} demodlen={} d05len={} ire0={:.17}", self.readloc, self.fields_written, self.data.video.demod.len(), self.data.video.demod_05.len(), self.levels.ire0);
                    for v in self.data.video.demod_05.iter() {
                        let _ = writeln!(f, "{:.17}", f64::from(*v));
                    }
                }
            }
        }

        let pulses = findpulses(&self.data.video.demod_05, pulse_hz_max);

        if pulses.is_empty() {
            if do_retry && self.fields_written == 0 {
                // Recalibrate sync levels and retry. Python computes
                // `np.percentile(demod_05, 15)` (linear method), whose index is
                // `(n-1)*q/100` and whose value is numpy's `_lerp` of the two
                // neighboring order statistics: `b - (b-a)*(1-t)` for t >= 0.5,
                // else `a + (b-a)*t`, with the difference computed in float32
                // and the final value rounded back to float32.
                let mut sorted = self.data.video.demod_05.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let n = sorted.len();
                let vi = (n as f64 - 1.0) * 0.15;
                let lo = vi.floor() as usize;
                let frac = vi - lo as f64;
                let a = sorted[lo];
                let b = sorted[lo + 1];
                let diff = f64::from(b - a);
                let v = if frac >= 0.5 {
                    f64::from(b) - diff * (1.0 - frac)
                } else {
                    f64::from(a) + diff * frac
                };
                self.levels.ire0 = f64::from(v as f32);
                // Python assigns a `np.float32` to `DecoderParams["ire0"]` here,
                // which makes all later `iretohz` arithmetic float32.
                self.levels.prec = crate::spec::LEVELS_IRE0_F32;
                return self.getpulses(false);
            }
            return pulses;
        }

        // Determine sync level from the vsync (long) pulses.
        let mut vsync_locs = Vec::new();
        let mut vsync_means = Vec::new();
        let minlength = self.usectoinpx(10.0, None, None);

        for (i, p) in pulses.iter().enumerate() {
            if p.len > minlength {
                vsync_locs.push(i);
                let start = (p.start + self.spec.freq) as usize;
                let end = (p.start + p.len - self.spec.freq) as usize;
                if end <= self.data.video.demod_05.len() {
                    vsync_means.push(mean_f32(&self.data.video.demod_05[start..end]));
                }
            }
        }

        if vsync_means.is_empty() {
            return Vec::new();
        }

        let synclevel = median_f32(&mut vsync_means);

        if (self.levels.hztoire(f64::from(synclevel)) - self.levels.vsync_ire).abs() < 5.0 {
            return pulses;
        }

        // Compute black level from the eq pulses around the vsync and retry.
        let mut black_means = Vec::new();
        let last = *vsync_locs.last().unwrap();
        for i in vsync_locs[0].saturating_sub(5)..vsync_locs[0] {
            if i >= pulses.len() {
                continue;
            }
            let p = pulses[i];
            if inrange(p.len, self.spec.freq * 0.75, self.spec.freq * 2.5) {
                let start = (p.start + self.spec.freq * 5.0) as usize;
                let end = (p.start + self.spec.freq * 20.0) as usize;
                if end <= self.data.video.demod_05.len() {
                    black_means.push(mean_f32(&self.data.video.demod_05[start..end]));
                }
            }
        }
        for i in last + 1..last + 6 {
            if i >= pulses.len() {
                continue;
            }
            let p = pulses[i];
            if inrange(p.len, self.spec.freq * 0.75, self.spec.freq * 2.5) {
                let start = (p.start + self.spec.freq * 5.0) as usize;
                let end = (p.start + self.spec.freq * 20.0) as usize;
                if end <= self.data.video.demod_05.len() {
                    black_means.push(mean_f32(&self.data.video.demod_05[start..end]));
                }
            }
        }

        if black_means.is_empty() {
            return Vec::new();
        }
        let blacklevel = median_f32(&mut black_means);

        // Python: both levels are np.float32, so the division stays f32.
        let pulse_hz_min = f64::from(synclevel) - self.levels.hz_ire * 10.0;
        let pulse_hz_max = f64::from((blacklevel + synclevel) / 2.0);
        let _ = pulse_hz_min;

        findpulses(&self.data.video.demod_05, pulse_hz_max)
    }

    /// Port of `get_timings`.
    pub fn get_timings(&self) -> Timings {
        let pulses = &self.rawpulses;
        let hsync_typical = self.usectoinpx(self.spec.sys_hsync_pulse_us, None, None);

        let hsync_checkmin = self.usectoinpx(self.spec.sys_hsync_pulse_us - 1.75, None, None);
        let hsync_checkmax = self.usectoinpx(self.spec.sys_hsync_pulse_us + 2.0, None, None);

        let mut hlens = Vec::new();
        for p in pulses {
            if inrange(p.len, hsync_checkmin, hsync_checkmax) {
                hlens.push(p.len);
            }
        }

        let mut lt = Timings::default();
        if !hlens.is_empty() {
            lt.hsync_median = median_f64_(&mut hlens);
        } else {
            lt.hsync_median = hsync_typical;
        }

        let hsync_min = lt.hsync_median + self.usectoinpx(-0.5, None, None);
        let hsync_max = lt.hsync_median + self.usectoinpx(0.5, None, None);
        lt.hsync = (hsync_min, hsync_max);
        lt.hsync_offset = lt.hsync_median - hsync_typical;

        let eq_min = self.usectoinpx(self.spec.sys_eq_pulse_us - 0.5, None, None) + lt.hsync_offset;
        let eq_max = self.usectoinpx(self.spec.sys_eq_pulse_us + 0.5, None, None) + lt.hsync_offset;
        lt.eq = (eq_min, eq_max);

        let vsync_min =
            self.usectoinpx(self.spec.sys_vsync_pulse_us * 0.5, None, None) + lt.hsync_offset;
        let vsync_max =
            self.usectoinpx(self.spec.sys_vsync_pulse_us + 1.0, None, None) + lt.hsync_offset;
        lt.vsync = (vsync_min, vsync_max);

        lt
    }

    fn pulse_qualitycheck(&self, prevpulse: Option<&ValidPulse>, state: u8, pulse: &Pulse) -> bool {
        let Some(prev) = prevpulse else {
            return false;
        };
        let exprange = if prev.state > 0 && state > 0 {
            (0.4, 0.6)
        } else if prev.state == 0 && state == 0 {
            (0.9, 1.1)
        } else {
            (0.4, 1.1)
        };
        let linelen = (pulse.start - prev.start) / self.inlinelen as f64;
        inrange(linelen, exprange.0, exprange.1)
    }

    /// Port of `run_vblank_state_machine`.
    fn run_vblank_state_machine(&self, pulses: &[Pulse], lt: &Timings) -> (bool, Vec<ValidPulse>) {
        let mut done = false;
        let mut validpulses: Vec<ValidPulse> = Vec::new();
        let mut state_end = 0.0f64;
        let mut state_length: Option<f64> = None;

        for p in pulses {
            let mut spulse: Option<(u8, &Pulse)> = None;
            let state = validpulses.last().map(|v| v.state).unwrap_or(255);

            if state == 255 {
                // First valid pulse must be a regular HSYNC.
                if inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((STATE_HSYNC, p));
                }
            } else if state == STATE_HSYNC {
                if inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((STATE_HSYNC, p));
                } else if inrange(p.len, lt.eq.0, lt.eq.1) {
                    spulse = Some((STATE_EQPL1, p));
                    state_length = Some(self.spec.sys_num_pulses as f64 / 2.0);
                } else if inrange(p.len, lt.vsync.0, lt.vsync.1) {
                    spulse = Some((STATE_VSYNC, p));
                }
            } else if state == STATE_EQPL1 {
                if inrange(p.len, lt.eq.0, lt.eq.1) {
                    spulse = Some((STATE_EQPL1, p));
                } else if inrange(p.len, lt.vsync.0, lt.vsync.1) {
                    spulse = Some((STATE_VSYNC, p));
                    state_length = Some(self.spec.sys_num_pulses as f64 / 2.0);
                } else if inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((STATE_HSYNC, p));
                }
            } else if state == STATE_VSYNC {
                if inrange(p.len, lt.eq.0, lt.eq.1) {
                    spulse = Some((STATE_EQPL2, p));
                    state_length = Some(self.spec.sys_num_pulses as f64 / 2.0);
                } else if inrange(p.len, lt.vsync.0, lt.vsync.1) {
                    spulse = Some((STATE_VSYNC, p));
                } else if p.start > state_end && inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((STATE_HSYNC, p));
                }
            } else if state == STATE_EQPL2 {
                if inrange(p.len, lt.eq.0, lt.eq.1) {
                    spulse = Some((STATE_EQPL2, p));
                } else if inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((STATE_HSYNC, p));
                    done = true;
                }
            }

            if let Some((s, pulse)) = spulse {
                if s != state {
                    if pulse.start < state_end {
                        spulse = None;
                    } else if let Some(sl) = state_length {
                        state_end = pulse.start + ((sl - 0.1) * self.inlinelen as f64);
                        state_length = None;
                    }
                }
            }

            if let Some((s, pulse)) = spulse {
                let good = self.pulse_qualitycheck(validpulses.last(), s, pulse);
                validpulses.push(ValidPulse {
                    state: s,
                    start: pulse.start,
                    len: pulse.len,
                    good,
                });
            }

            if done {
                return (done, validpulses);
            }
        }

        (done, validpulses)
    }

    /// Port of `refinepulses`.
    fn refinepulses(&mut self) -> Vec<ValidPulse> {
        self.lt = self.get_timings();
        let lt = self.lt.clone();

        let rawpulses = self.rawpulses.clone();
        let mut valid_pulses: Vec<ValidPulse> = Vec::new();

        let mut i = 0usize;
        while i < rawpulses.len() {
            let curpulse = rawpulses[i];
            if inrange(curpulse.len, lt.hsync.0, lt.hsync.1) {
                let good = self.pulse_qualitycheck(valid_pulses.last(), STATE_HSYNC, &curpulse);
                valid_pulses.push(ValidPulse {
                    state: STATE_HSYNC,
                    start: curpulse.start,
                    len: curpulse.len,
                    good,
                });
                i += 1;
            } else if i > 2
                && inrange(rawpulses[i].len, lt.eq.0, lt.eq.1)
                && valid_pulses.last().map(|v| v.state) == Some(STATE_HSYNC)
            {
                let window_end = (i + 24).min(rawpulses.len());
                let start_idx = i.saturating_sub(2);
                let (done, vblank_pulses) =
                    self.run_vblank_state_machine(&rawpulses[start_idx..window_end], &lt);
                if done {
                    for vp in vblank_pulses.iter().skip(2) {
                        valid_pulses.push(*vp);
                    }
                    i += vblank_pulses.len().saturating_sub(2);
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        valid_pulses
    }

    /// Port of `getBlankRange`.
    fn get_blank_range(
        &self,
        validpulses: &[ValidPulse],
        start: usize,
    ) -> (Option<usize>, Option<usize>) {
        let vp_type: Vec<u8> = validpulses.iter().map(|p| p.state).collect();
        let vsyncs: Vec<usize> = vp_type
            .iter()
            .enumerate()
            .skip(start)
            .filter(|(_, &t)| t == STATE_VSYNC)
            .map(|(i, _)| i)
            .collect();
        let Some(&firstvsync) = vsyncs.first() else {
            return (None, None);
        };
        // `enumerate` already yields absolute indices, so `firstvsync` is
        // absolute (Python's `+ start` exists only because `np.where` on a
        // sliced array returns slice-relative indices).
        if firstvsync < 10 {
            return (None, None);
        }

        for newstart in (firstvsync - 10)..(firstvsync - 4) {
            let blank_locs: Vec<usize> = vp_type
                .iter()
                .enumerate()
                .skip(newstart)
                .filter(|(_, &t)| t > 0)
                .map(|(i, _)| i)
                .collect();
            let Some(&firstblank) = blank_locs.first() else {
                continue;
            };
            let hsync_locs: Vec<usize> = vp_type
                .iter()
                .enumerate()
                .skip(firstblank)
                .filter(|(_, &t)| t == 0)
                .map(|(i, _)| i)
                .collect();
            let Some(&first_hsync) = hsync_locs.first() else {
                continue;
            };
            // Python: hsync_locs[0] is relative to firstblank, so
            // lastblank = hsync_locs[0] + firstblank - 1 = first_hsync - 1.
            let lastblank = first_hsync - 1;
            if lastblank - firstblank > 12 {
                return (Some(firstblank), Some(lastblank));
            }
        }

        (None, None)
    }

    #[allow(dead_code)]
    fn get_vblank_length(&self, is_first_field: bool) -> f64 {
        let core = self.spec.sys_num_pulses as f64 * 3.0 * 0.5;
        if self.spec.sys.pal {
            core + 0.5 + if is_first_field { 0.0 } else { 1.0 }
        } else {
            core + 1.0
        }
    }

    /// Port of `processVBlank`.
    #[allow(clippy::type_complexity)]
    fn process_vblank(
        &mut self,
        validpulses: &[ValidPulse],
        start: usize,
        limit: Option<usize>,
    ) -> (Option<f64>, Option<bool>, Option<usize>, i64) {
        let (firstblank, lastblank) = self.get_blank_range(validpulses, start);

        let lastvalid = match limit {
            Some(l) => start + l,
            None => validpulses.len(),
        };
        let (Some(firstblank), Some(lastblank)) = (firstblank, lastblank) else {
            return (None, None, None, 0);
        };
        if firstblank > lastvalid {
            return (None, None, None, 0);
        }

        let loc_presync = validpulses[firstblank - 1].start;

        let pt: Vec<u8> = validpulses[firstblank..].iter().map(|v| v.state).collect();
        let pstart: Vec<f64> = validpulses[firstblank..].iter().map(|v| v.start).collect();
        let plen: Vec<f64> = validpulses[firstblank..].iter().map(|v| v.len).collect();

        let num_pulses = self.spec.sys_num_pulses;

        for state in [STATE_VSYNC, STATE_EQPL1, STATE_EQPL2] {
            let mut grouploc: Option<usize> = None;

            for j in 0..(lastblank - firstblank) {
                if j + num_pulses + 4 > pt.len() {
                    break;
                }
                if pt[j..j + num_pulses].iter().all(|&t| t == state) {
                    let sum_next: usize = pt[j..j + num_pulses + 4]
                        .iter()
                        .map(|&t| (t == state) as usize)
                        .sum();
                    if sum_next != num_pulses {
                        break;
                    }

                    let gaps = diff2(&pstart[j..j + num_pulses]);
                    let lengths = diff(&plen[j..j + num_pulses]);
                    let max_gap = gaps.iter().cloned().fold(0.0f64, f64::max);
                    let max_len = lengths.iter().cloned().fold(0.0f64, f64::max);
                    if max_gap < self.spec.freq * 0.2 && max_len < self.spec.freq * 0.2 {
                        grouploc = Some(j);
                        break;
                    }
                }
            }

            let Some(grouploc) = grouploc else {
                continue;
            };

            let setbegin = validpulses[firstblank + grouploc];
            let firstloc = setbegin.start;

            // distance of the first pulse of this block to line 1
            let distfroml1 = ((state as f64 - 1.0) * self.spec.sys_num_pulses as f64) * 0.5;

            let dist = (firstloc - loc_presync) / self.inlinelen as f64;
            let hdist = (dist * 2.0).round_ties_even();

            let mut isfirstfield = (hdist % 2.0)
                == if self.spec.sys_first_field_h[1] as f64 != 1.0 {
                    1.0
                } else {
                    0.0
                };
            if ((distfroml1 * 2.0) % 2.0) != 0.0 {
                isfirstfield = !isfirstfield;
            }

            let eqgap = self.spec.sys_first_field_h[isfirstfield as usize];
            let line0 = firstloc - ((eqgap + distfroml1) * self.inlinelen as f64);

            return (Some(line0), Some(isfirstfield), Some(firstblank), 100);
        }

        // Fallback: check line 0 and the first/last eq pulses.
        if lastblank + 1 < validpulses.len()
            && validpulses[firstblank - 1].good
            && validpulses[firstblank].good
            && validpulses[lastblank].good
            && validpulses[lastblank + 1].good
        {
            let gap1 = validpulses[firstblank].start - validpulses[firstblank - 1].start;
            let gap2 = validpulses[lastblank + 1].start - validpulses[lastblank].start;

            if self.spec.sys.pal && inrange((gap2 - gap1).abs(), 0.0, self.spec.freq) {
                let isfirstfield = inrange(gap1 / self.inlinelen as f64, 0.45, 0.55);
                return (
                    Some(validpulses[firstblank - 1].start),
                    Some(isfirstfield),
                    Some(firstblank),
                    50,
                );
            }
            if !self.spec.sys.pal
                && inrange(
                    (gap2 + gap1).abs(),
                    self.inlinelen as f64 * 1.4,
                    self.inlinelen as f64 * 1.6,
                )
            {
                let isfirstfield = inrange(gap1 / self.inlinelen as f64, 0.95, 1.05);
                return (
                    Some(validpulses[firstblank - 1].start),
                    Some(isfirstfield),
                    Some(firstblank),
                    50,
                );
            }
            // Python sets sync_confidence = 0 in this else branch; the final
            // bare return below leaves it untouched.
            self.sync_confidence = 0;
            return (None, None, None, 0);
        }

        (None, None, None, 0)
    }

    /// Port of `computeLineLen`.
    fn compute_line_len(&self, validpulses: &[ValidPulse]) -> f64 {
        // longest run of HSYNC (state 0)
        let mut longrun: (usize, i64) = (0, -1);
        let mut currun: Option<(usize, i64)> = None;
        for (i, v) in validpulses.iter().enumerate() {
            if v.state != 0 {
                if let Some(cur) = currun {
                    if cur.1 > longrun.1 {
                        longrun = cur;
                    }
                }
                currun = None;
            } else if let Some(cur) = &mut currun {
                cur.1 += 1;
            } else {
                currun = Some((i, 0));
            }
        }
        if let Some(cur) = currun {
            if cur.1 > longrun.1 {
                longrun = cur;
            }
        }

        let mut linelens = Vec::new();
        // Python iterates range(longrun[0]+1, longrun[0]+longrun[1]); with no
        // pulses longrun[1] stays -1 and the range is simply empty.  Casting
        // -1 to usize would wrap, so guard and clamp like python's range.
        if longrun.1 >= 0 {
            let end = (longrun.0 + longrun.1 as usize).min(validpulses.len());
            for i in (longrun.0 + 1)..end {
                let linelen = validpulses[i].start - validpulses[i - 1].start;
                if inrange(linelen / self.inlinelen as f64, 0.95, 1.05) {
                    linelens.push(linelen);
                }
            }
        }

        if linelens.is_empty() {
            self.inlinelen as f64
        } else {
            linelens.iter().sum::<f64>() / linelens.len() as f64
        }
    }

    fn gl0_trace(&self, msg: &str) {
        use std::io::Write;
        if let Some(p) = std::env::var_os("LD_TRACE_GL0") {
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                let _ = writeln!(f, "{} {}", self.readloc, msg);
            }
        }
    }

    /// Port of `getLine0`.
    fn get_line0(
        &mut self,
        validpulses: &[ValidPulse],
        meanlinelen: f64,
    ) -> (Option<f64>, Option<bool>) {
        self.sync_confidence = 100;

        let limit = if self.trust_window
            || self
                .prevfield
                .as_ref()
                .is_some_and(|p| p.valid && p.skip_check(&self.spec, &self.levels) >= 50)
        {
            Some(100)
        } else {
            None
        };

        let (line0loc_local, is_first_local, firstblank_local, conf_local) =
            self.process_vblank(validpulses, 0, limit);

        let mut line0loc_next: Option<f64> = None;
        let mut is_first_next: Option<bool> = None;
        let mut conf_next: i64 = 0;

        if let (Some(_), Some(firstblank_local)) = (line0loc_local, firstblank_local) {
            let (vblank_next, is_not_first_next, _, conf) =
                self.process_vblank(validpulses, firstblank_local + 40, None);
            self.vblank_next = vblank_next;
            if let Some(vblank_next) = self.vblank_next {
                is_first_next = Some(!is_not_first_next.unwrap_or(true));
                let fieldlen = meanlinelen
                    * self.spec.sys_field_lines
                        [if is_first_next.unwrap() { 0 } else { 1 }]
                        as f64;
                line0loc_next = Some((vblank_next - fieldlen).round_ties_even());
                if line0loc_next.unwrap() < 0.0 {
                    self.sync_confidence = 10;
                }
            }
            conf_next = conf;
        } else {
            self.vblank_next = None;
        }

        // Use the previous field's end to compute a possible line 0.
        let mut line0loc_prev: Option<f64> = None;
        let mut is_first_prev: Option<bool> = None;
        let mut conf_prev: i64 = 0;
        if let Some(prev) = &self.prevfield {
            if prev.valid {
                let frameoffset = self.data.startloc as f64 - prev.startloc as f64;
                line0loc_prev = Some(f64::from(prev.linelocs[prev.linecount]) - frameoffset);
                is_first_prev = Some(!prev.is_first_field);
                conf_prev = prev.sync_confidence;
            }
        }

        if line0loc_local.is_some() && line0loc_next.is_some() && line0loc_prev.is_some() {
            let votes = [
                is_first_local.unwrap_or(false),
                is_first_prev.unwrap_or(false),
                is_first_next.unwrap_or(false),
            ]
            .iter()
            .filter(|&&v| v)
            .count();
            let is_first_all = votes >= 2;
            let mut locs = [
                line0loc_local.unwrap(),
                line0loc_next.unwrap(),
                line0loc_prev.unwrap(),
            ];
            let median = median_f64_(&mut locs);
            self.gl0_trace(&format!(
                "med local={:?} conf_local={} next={:?} prev={:?} conf_prev={} conf={}",
                line0loc_local, conf_local, line0loc_next, line0loc_prev, conf_prev, self.sync_confidence
            ));
            return (Some(median), Some(is_first_all));
        }

        if let Some(line0loc_local) = line0loc_local {
            if conf_local > 50 {
                self.sync_confidence = self.sync_confidence.min(90);
                self.gl0_trace(&format!(
                    "local local={:?} conf_local={} next={:?} prev={:?} conf_prev={} conf={}",
                    Some(line0loc_local), conf_local, line0loc_next, line0loc_prev, conf_prev, self.sync_confidence
                ));
                return (Some(line0loc_local), is_first_local);
            }
        }
        if let Some(line0loc_prev) = line0loc_prev {
            let new_sync_confidence = (conf_prev - 10).max(0).max(10);
            self.sync_confidence = self.sync_confidence.min(new_sync_confidence);
            self.gl0_trace(&format!(
                "prev local={:?} conf_local={} next={:?} prev={:?} conf_prev={} conf={}",
                line0loc_local, conf_local, line0loc_next, Some(line0loc_prev), conf_prev, self.sync_confidence
            ));
            return (Some(line0loc_prev), is_first_prev);
        }
        if let Some(line0loc_next) = line0loc_next {
            self.sync_confidence = conf_next;
            self.gl0_trace(&format!(
                "next local={:?} conf_local={} next={:?} prev={:?} conf_prev={} conf={}",
                line0loc_local, conf_local, Some(line0loc_next), line0loc_prev, conf_prev, self.sync_confidence
            ));
            return (Some(line0loc_next), is_first_next);
        }

        self.gl0_trace(&format!(
            "none local={:?} conf_local={} next={:?} prev={:?} conf_prev={} conf={}",
            line0loc_local, conf_local, line0loc_next, line0loc_prev, conf_prev, self.sync_confidence
        ));
        (None, None)
    }

    /// Port of `compute_linelocs`. Returns (linelocs, linebad, nextfieldoffset).
    /// An empty linelocs means failure.
    fn compute_linelocs(&mut self, spec: &DecoderSpec) -> (Vec<f64>, Vec<bool>, Option<f64>) {
        self.rawpulses = self.getpulses(true);
        if self.rawpulses.is_empty() {
            if self.fields_written > 0 {
                tracing::error!("Unable to find any sync pulses, skipping one field");
                return (Vec::new(), Vec::new(), None);
            }
            tracing::error!("Unable to find any sync pulses, skipping one second");
            return (Vec::new(), Vec::new(), Some(spec.freq_hz));
        }

        let validpulses = self.refinepulses();
        let meanlinelen = self.compute_line_len(&validpulses);
        let (line0loc, is_first_field) = self.get_line0(&validpulses, meanlinelen);
        if let Some(p) = std::env::var_os("LD_DUMP_VP") {
            use std::io::Write;
            let filter = std::env::var("LD_DUMP_VP_RL").unwrap_or_default();
            if filter.is_empty()
                || filter
                    .split(',')
                    .any(|s| s.parse::<u64>().ok() == Some(self.readloc))
            {
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&p)
                {
                    let _ = writeln!(
                        f,
                        "# rl={} n={} meanlinelen={:.17} line0loc={:?}",
                        self.readloc,
                        validpulses.len(),
                        meanlinelen,
                        line0loc
                    );
                    for vp in &validpulses {
                        let _ = writeln!(f, "{} {:.6} {:.6} {}", vp.state, vp.start, vp.len, vp.good);
                    }
                }
            }
        }
        self.is_first_field = is_first_field;
        self.line0loc = line0loc;
        let first_flag = is_first_field.unwrap_or(false);
        self.linecount = Some(self.spec.sys_field_lines[if first_flag { 0 } else { 1 }]);
        let linecount = self.linecount.unwrap();

        // Number of lines to actually process; the entire following VSYNC is
        // processed.
        let mut proclines = self.outlinecount + self.lineoffset + 10;
        if self.spec.sys.pal {
            proclines += 3;
        }

        // lastlineloc comes from the next vblank (may be None).
        let lastlineloc = self.vblank_next;

        self.skipdetected = match (line0loc, lastlineloc) {
            (Some(line0loc), Some(lastlineloc)) => {
                let numlines = (lastlineloc - line0loc) / self.inlinelen as f64;
                numlines < (linecount as f64 - 5.0)
            }
            _ => false,
        };

        let Some(line0loc) = line0loc else {
            if !self.initphase {
                tracing::error!("Unable to determine start of field - dropping field");
            }
            return (Vec::new(), Vec::new(), Some((self.inlinelen * 200) as f64));
        };

        // If we don't have enough data at the end, move on to the next field.
        let lastline = (self.rawpulses.last().unwrap().start - line0loc) / meanlinelen;
        if lastline < proclines as f64 {
            let windowlines = (self.data.video.demod.len() as f64 - line0loc) / meanlinelen;
            if windowlines >= proclines as f64 + 100.0 {
                if !self.initphase {
                    tracing::error!(
                        "Sync lost at line {} of the field - dropping field",
                        lastline as i64
                    );
                }
                return (Vec::new(), Vec::new(), Some(line0loc + (self.inlinelen * 200) as f64));
            }
            // `line0loc` is measured from the start of this field's demod
            // window, so `line0loc - meanlinelen*20` can be negative here
            // (the vsync sits at the very start of a window that has almost
            // no data). The reference decoder never reaches this branch in
            // practice (its 40M-sample read window still holds junk after the
            // last field, so `getpulses` comes up empty and the EOF path
            // fires instead), where adding that value to the absolute
            // `fdoffset` would step *backward* and loop forever re-decoding
            // the same blocks. Clamp to a forward step like the "dropping
            // field" branch below so the tail of a capture always advances
            // and the decode reaches EOF.
            let mut nfo = line0loc - (meanlinelen * 20.0);
            if nfo <= 0.0 {
                nfo = (self.inlinelen * 200) as f64;
            }
            return (Vec::new(), Vec::new(), Some(nfo));
        }

        // Use Vec<Option<f64>> instead of HashMap<isize,f64> — rlineloc_i is
        // bounded to 0..proclines (the only indices ever looked up below).
        // Entries outside that range are never read, same as the HashMap.
        let proclines_usize = proclines;
        let mut linelocs_dict: Vec<Option<f64>> = vec![None; proclines_usize];
        let mut linelocs_dist: Vec<Option<f64>> = vec![None; proclines_usize];

        for vp in &validpulses {
            let lineloc = (vp.start - line0loc) / meanlinelen;
            let mut rlineloc = lineloc.round_ties_even();
            let mut lineloc_distance = (lineloc - rlineloc).abs();

            if self.skipdetected {
                let lineloc_end = linecount as f64
                    - ((lastlineloc.unwrap_or(line0loc) - vp.start) / meanlinelen);
                let rlineloc_end = lineloc_end.round_ties_even();
                let lineloc_end_distance = (lineloc_end - rlineloc_end).abs();

                if vp.state == 0 && rlineloc > 23.0 && lineloc_end_distance < lineloc_distance {
                    rlineloc = rlineloc_end;
                    lineloc_distance = lineloc_end_distance;
                }
            }

            let rlineloc_i = rlineloc as isize;
            let rlineloc_idx = rlineloc_i as usize;

            // only record if it's closer to the (probable) beginning of the line.
            // Out-of-range indices are skipped (never looked up below).
            if rlineloc < 0.0 || rlineloc_idx >= proclines_usize {
                continue;
            }
            if lineloc_distance > self.spec_hsync_tolerance()
                || (linelocs_dist[rlineloc_idx].is_some()
                    && lineloc_distance > linelocs_dist[rlineloc_idx].unwrap())
            {
                continue;
            }

            // skip non-regular lines (non-hsync) that don't seem to be in
            // valid order, or hsync lines in the vblank area
            if rlineloc > 0.0 && !vp.good {
                if vp.state > 0 || (vp.state == 0 && rlineloc < 10.0) {
                    continue;
                }
            }

            linelocs_dict[rlineloc_idx] = Some(vp.start);
            linelocs_dist[rlineloc_idx] = Some(lineloc_distance);
        }

        let mut rv_err = vec![false; proclines];

        let linelocs: Vec<f64> = linelocs_dict
            .iter()
            .map(|&opt| opt.unwrap_or(-1.0))
            .collect();
        let mut linelocs_filled = linelocs.clone();

        self.linelocs0 = linelocs.clone();

        if linelocs_filled[0] < 0.0 {
            let mut next_valid: Option<usize> = None;
            for i in 0..=self.outlinecount {
                if linelocs[i] > 0.0 {
                    next_valid = Some(i);
                    break;
                }
            }

            let Some(next_valid) = next_valid else {
                return (
                    Vec::new(),
                    Vec::new(),
                    Some(line0loc + (self.inlinelen as f64 * self.outlinecount as f64 - 7.0)),
                );
            };

            linelocs_filled[0] = linelocs_filled[next_valid] - (next_valid as f64 * meanlinelen);

            if linelocs_filled[0] < self.inlinelen as f64 {
                return (
                    Vec::new(),
                    Vec::new(),
                    Some(line0loc + (self.inlinelen as f64 * self.outlinecount as f64 - 7.0)),
                );
            }
        }

        for l in 1..proclines {
            if linelocs_filled[l] < 0.0 {
                rv_err[l] = true;

                let mut prev_valid: Option<usize> = None;
                let mut next_valid: Option<usize> = None;

                for i in (0..=l).rev() {
                    if linelocs[i] > 0.0 {
                        prev_valid = Some(i);
                        break;
                    }
                }
                for i in l..=self.outlinecount {
                    if linelocs[i] > 0.0 {
                        next_valid = Some(i);
                        break;
                    }
                }

                if let Some(next_valid) = next_valid {
                    if let Some(prev_valid) = prev_valid {
                        let avglen = (linelocs_filled[next_valid] - linelocs_filled[prev_valid])
                            as f64
                            / (next_valid - prev_valid) as f64;
                        linelocs_filled[l] =
                            linelocs_filled[prev_valid] + (avglen * (l - prev_valid) as f64);
                    } else {
                        let avglen = self.inlinelen as f64;
                        linelocs_filled[l] = linelocs_filled[next_valid]
                            - (avglen * (next_valid - l) as f64);
                    }
                } else if let Some(prev_valid) = prev_valid {
                    let avglen = self.inlinelen as f64;
                    linelocs_filled[l] =
                        linelocs_filled[prev_valid] + (avglen * (l - prev_valid) as f64);
                }
            }
        }

        let nextfield = match self.vblank_next {
            Some(vblank_next) => vblank_next - (self.inlinelen as f64 * 8.0),
            None => f64::from(linelocs_filled[self.outlinecount - 7]),
        };
        (linelocs_filled, rv_err, Some(nextfield))
    }

    fn spec_hsync_tolerance(&self) -> f64 {
        // rf.hsync_tolerance in the Python decoder.
        0.4
    }

    /// Port of `refine_linelocs_hsync`.
    fn refine_linelocs_hsync(&mut self, _spec: &DecoderSpec) -> Vec<f64> {
        if self.readloc == 1341417600 {
            if let Some(p) = std::env::var_os("LD_DUMP_LEVELS") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(f, "# levels ire0={:.17} hz_ire={:.17} vsync_ire={:.17}", self.levels.ire0, self.levels.hz_ire, self.levels.vsync_ire);
                }
            }
        }
        CUR_READLOC.store(self.readloc, std::sync::atomic::Ordering::Relaxed);
        let mut linelocs2 = self.linelocs1.clone();
        let demod_05 = &self.data.video.demod_05;

        // Each line's hsync refinement is an independent pure read over the
        // demodulated data, so per-line results (linebad flag + optional
        // refined location) are computed in parallel and applied afterwards
        // in line order — identical outcome to the serial loop.
        // Python passes `iretohz(...)` straight into `calczc`; when `ire0` is an
        // `np.float32` scalar (NEP 50) the numba `calczc_do` therefore runs its
        // subtraction, interpolation and comparison in float32.
        let target0 = self.levels.iretohz(self.levels.vsync_ire / 2.0);
        let target_is_f32 = self.levels.prec != crate::spec::LEVELS_F64;

        // (bad, refined, ll1, zc, (porch, sync), zc2) — the trailing fields are
        // only kept for the LD_DUMP_ZC*/LD_DUMP_CLB debug dumps.
        type LineResult = (bool, Option<f64>, usize, Option<f64>, Option<(f64, f64)>, Option<f64>);
        let per_line: Vec<LineResult> = (0..self.linelocs1.len())
            .into_par_iter()
            .map(|i| {
                // skip VSYNC lines (they handle pulses differently)
                if inrange(i as f64, 3.0, 6.0) || (self.spec.sys.pal && inrange(i as f64, 1.0, 2.0)) {
                    return (true, None, usize::MAX, None, None, None);
                }

                // refine beginning of hsync
                let ll1 = (f64::from(self.linelocs1[i]) - self.spec.freq) as usize;
                let zc = if target_is_f32 {
                    calczc_do_f32(demod_05, ll1, target0 as f32, 0, (self.spec.freq * 2.0) as usize)
                } else {
                    calczc(
                        demod_05,
                        ll1,
                        target0,
                        0,
                        (self.spec.freq * 2.0) as usize,
                        false,
                    )
                };

                if let (Some(zc), false) = (zc, self.linebad[i]) {
                    // The hsync area, burst, and porches should not leave
                    // -50 to 30 IRE.
                    let hsync_start = (zc - self.spec.freq * 0.75) as usize;
                    let hsync_end = (zc + self.spec.freq * 8.0) as usize;
                    if hsync_end <= demod_05.len() {
                        let hsync_area = &demod_05[hsync_start..hsync_end];
                        let min_h = hsync_area.iter().cloned().fold(f32::INFINITY, f32::min);
                        let max_h = hsync_area.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        if f64::from(min_h) < self.levels.iretohz(-55.0) || f64::from(max_h) > self.levels.iretohz(30.0) {
                            (true, Some(self.linelocs1[i]), ll1, Some(zc), None, None)
                        } else {
                            let porch_start = (zc + self.spec.freq * 8.0) as usize;
                            let porch_end = (zc + self.spec.freq * 9.0) as usize;
                            let sync_start = (zc + self.spec.freq * 1.0) as usize;
                            let sync_end = (zc + self.spec.freq * 2.5) as usize;
                            // Python's nb_median (numba np.median) computes the
                            // median in f32 but returns float64; the average then
                            // happens in f64.
                            let porch_slice = &demod_05[porch_start..porch_end];
                            let sync_slice = &demod_05[sync_start..sync_end];
                            let porch_level = f64::from(median_f32_small(porch_slice));
                            let sync_level = f64::from(median_f32_small(sync_slice));

                            let zc2 = calczc(
                                demod_05,
                                ll1,
                                (porch_level + sync_level) / 2.0,
                                0,
                                400,
                                false,
                            );

                            match zc2 {
                                Some(zc2) if (zc2 - zc).abs() < self.spec.freq / 2.0 => {
                                    (false, Some(zc2), ll1, Some(zc), Some((porch_level, sync_level)), Some(zc2))
                                }
                                _ => (true, None, ll1, Some(zc), Some((porch_level, sync_level)), zc2),
                            }
                        }
                    } else {
                        (true, None, ll1, Some(zc), None, None)
                    }
                } else {
                    (true, None, ll1, zc, None, None)
                }
            })
            .collect();

        // Debug dumps mirroring the Python reference's LD_DUMP_ZC / ZC2 / ZC2_RAW.
        if std::env::var_os("LD_DUMP_ZC").is_some()
            || std::env::var_os("LD_DUMP_ZC2").is_some()
            || std::env::var_os("LD_DUMP_ZC2_RAW").is_some()
        {
            use std::io::Write;
            let filter = std::env::var("LD_DUMP_ZC_RL").unwrap_or_default();
            if filter.is_empty()
                || filter.split(',').any(|s| s.parse::<u64>().ok() == Some(self.readloc))
            {
                let fmt = |v: Option<f64>| match v {
                    Some(x) => format!("{}", x),
                    None => "None".to_string(),
                };
                if let Some(p) = std::env::var_os("LD_DUMP_ZC") {
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                        for (i, (_b, _r, ll1, zc, _ps, _z2)) in per_line.iter().enumerate() {
                            if *ll1 == usize::MAX {
                                continue;
                            }
                            let _ = writeln!(f, "# readloc={} do_retry=1", self.readloc);
                            let _ = writeln!(f, "{} ll1={} target={:.17} zc={}", i, ll1, target0, fmt(*zc));
                        }
                    }
                }
                if let Some(p) = std::env::var_os("LD_DUMP_ZC2_RAW") {
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                        for (_b, _r, _ll1, _zc, ps, _z2) in per_line.iter() {
                            if let Some((porch, sync)) = ps {
                                let _ = writeln!(f, "target={:.17} porch={:.9} sync={:.9} tp=float ts=float tt=float", (porch + sync) / 2.0, porch, sync);
                            }
                        }
                    }
                }
                if let Some(p) = std::env::var_os("LD_DUMP_ZC2") {
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                        for (i, (_b, _r, _ll1, zc, ps, z2)) in per_line.iter().enumerate() {
                            if let Some((porch, sync)) = ps {
                                let _ = writeln!(f, "{} zc={:.17} porch={:.9} sync={:.9} zc2={}", i, zc.unwrap(), porch, sync, fmt(*z2));
                            }
                        }
                    }
                }
                if let Some(p) = std::env::var_os("LD_DUMP_PORCH_SLICE") {
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                        for (i, (_b, _r, _ll1, zc, ps, _z2)) in per_line.iter().enumerate() {
                            if let (Some(zc), Some((porch, sync))) = (zc, ps) {
                                let ps0 = (*zc + self.spec.freq * 8.0) as usize;
                                let pe0 = (*zc + self.spec.freq * 9.0) as usize;
                                let ss0 = (*zc + self.spec.freq * 1.0) as usize;
                                let se0 = (*zc + self.spec.freq * 2.5) as usize;
                                let _ = writeln!(f, "# line={} porch={}..{} sync={}..{} porch_med={:.9} sync_med={:.9} len={} startloc={} bs={} bnum0={} k0={}", i, ps0, pe0, ss0, se0, porch, sync, demod_05.len(), self.data.startloc, self.spec.blocksize, (self.data.startloc + ps0 as u64) / self.spec.blocksize as u64, (self.data.startloc + ps0 as u64) % self.spec.blocksize as u64);
                                let pv: Vec<String> = demod_05[ps0..pe0].iter().map(|v| format!("{:08x}", v.to_bits())).collect();
                                let _ = writeln!(f, "porch {}", pv.join(" "));
                                let sv: Vec<String> = demod_05[ss0..se0].iter().map(|v| format!("{:08x}", v.to_bits())).collect();
                                let _ = writeln!(f, "sync {}", sv.join(" "));
                            }
                        }
                    }
                }
            }
        }

        // Serial apply (order matters for the final linebad/linelocs2 state).
        for (i, (bad, refined, _ll1, _zc, _ps, _z2)) in per_line.into_iter().enumerate() {
            self.linebad[i] = bad;
            if let Some(zc) = refined {
                linelocs2[i] = zc;
            }
            if self.linebad[i] {
                linelocs2[i] = self.linelocs1[i];
            }
        }

        linelocs2
    }

    /// Port of `compute_deriv_error`.
    pub fn compute_deriv_error(&self, linelocs: &[f64], baserr: &[bool]) -> Vec<bool> {
        let mut derr1 = vec![false; linelocs.len()];
        if linelocs.len() >= 3 {
            for i in 1..linelocs.len() - 1 {
                let d2 = linelocs[i + 1] - 2.0 * linelocs[i] + linelocs[i - 1];
                derr1[i] = d2.abs() > 4.0;
            }
        }
        let mut derr2 = vec![false; linelocs.len()];
        if linelocs.len() >= 3 {
            for i in 2..linelocs.len() {
                let d2 = linelocs[i] - 2.0 * linelocs[i - 1] + linelocs[i - 2];
                derr2[i] = d2.abs() > 4.0;
            }
        }

        (0..linelocs.len())
            .map(|i| baserr[i] | derr1[i] | derr2[i])
            .collect()
    }

    /// Port of `fix_badlines`.
    fn fix_badlines(
        &mut self,
        _spec: &DecoderSpec,
        linelocs_in: &[f64],
        linelocs_backup_in: Option<&[f64]>,
    ) -> Vec<f64> {
        let linebad = self.compute_deriv_error(linelocs_in, &self.linebad);
        self.linebad = linebad;
        let mut linelocs = linelocs_in.to_vec();

        if let Some(backup) = linelocs_backup_in {
            for (l, v) in linelocs.iter_mut().enumerate() {
                if v.is_nan() {
                    *v = backup[l];
                }
            }
        }

        for l in 0..linelocs.len() {
            if !self.linebad[l] {
                continue;
            }
            let mut prevgood = l as isize - 1;
            while prevgood >= 0 && self.linebad[prevgood as usize] {
                prevgood -= 1;
            }
            let mut nextgood = l + 1;
            while nextgood < linelocs.len() && self.linebad[nextgood] {
                nextgood += 1;
            }

            let firstcheck = if self.spec.sys.pal { 0 } else { 1 };
            if prevgood >= firstcheck && nextgood < linelocs.len() + self.lineoffset {
                let gap = (linelocs[nextgood] - linelocs[prevgood as usize])
                    / (nextgood - prevgood as usize) as f64;
                linelocs[l] = gap * (l as f64 - prevgood as f64) + linelocs[prevgood as usize];
            }
        }

        linelocs
    }

    // -----------------------------------------------------------------------
    // Wow-compensated downscale
    // -----------------------------------------------------------------------

    /// Port of `computewow_scaled`: build the spline over line locations and
    /// evaluate per-output-sample coordinates and wow factors.
    /// ld-decode 8.0 wow spline: interpolating B-spline through
    /// (expected position, actual line location), converted to the PPoly
    /// pieces the scaler evaluates (port of `wow_spline` + `spline_pieces`).
    pub fn wow_ppoly(&self) -> Result<PPoly> {
        let actual_linelocs: Vec<f64> = self.linelocs.iter().map(|&v| f64::from(v)).collect();
        let expected_linelocs: Vec<f64> = (0..actual_linelocs.len())
            .map(|i| i as f64 * self.inlinelen as f64)
            .collect();
        let k = self.spec.wow_interpolation_method.spline_degree();
        let (t, c) = make_interp_spline_scaled(&expected_linelocs, &actual_linelocs, k)?;
        Ok(spline_pieces_from_bspline(&t, &c, k))
    }

    #[allow(dead_code)]
    pub fn computewow_scaled(&mut self) -> Result<(Vec<f64>, Vec<f64>)> {
        let actual_linelocs: Vec<f64> = self.linelocs.iter().map(|&v| f64::from(v)).collect();
        let expected_linelocs: Vec<f64> = (0..actual_linelocs.len())
            .map(|i| i as f64 * self.inlinelen as f64)
            .collect();

        let outscale = self.inlinelen as f64 / self.outlinelen as f64;
        let outsamples = self.outlinecount * self.outlinelen;
        let outline_offset = (self.lineoffset + 1) * self.outlinelen;

        let k = self.spec.wow_interpolation_method.spline_degree();
        let _subt = std::env::var_os("LD_SUBTIME").is_some();
        let _ts0 = std::time::Instant::now();
        let (t, c) = make_interp_spline_scaled(&expected_linelocs, &actual_linelocs, k)?;
        let _t_spline = _ts0.elapsed().as_nanos() as u64;
        let nt = t.len() - k - 1;

        let eval_count = outsamples + outline_offset;

        // x is strictly increasing (i * outscale), so every knot span is
        // precomputable; the per-point spline arithmetic is then independent
        // and runs in parallel. Same arithmetic as the serial loop,
        // bit-for-bit: the chunk-start spans are seeded with a sequential
        // monotone scan (O(nt + chunks) work), then each chunk re-runs exactly
        // the serial rule starting from its own seed.
        let chunk = 16384usize;
        let n_chunks = eval_count.div_ceil(chunk);
        // Sequential seed pass over the chunk starts: the span rule is
        // monotone in x and x is increasing, so a single forward scan over the
        // ~15 chunk starts costs O(nt) and gives each chunk its own starting
        // span. Each chunk then re-runs the serial rule verbatim, producing
        // identical spans (and therefore identical spline values).
        let mut seeds = vec![k; n_chunks];
        {
            let mut span = k;
            for (ci, seed) in seeds.iter_mut().enumerate() {
                knot_span(&t, k, nt, ((ci * chunk) as f64) * outscale, &mut span);
                *seed = span;
            }
        }

        let mut interpolated_pixel_locs = vec![0.0f64; eval_count];
        let mut wowfactors = vec![0.0f64; eval_count];
        let _t_spans = _ts0.elapsed().as_nanos() as u64;
        {
            let locs_out: Vec<&mut [f64]> = interpolated_pixel_locs.chunks_mut(chunk).collect();
            let wows_out: Vec<&mut [f64]> = wowfactors.chunks_mut(chunk).collect();
            locs_out
                .into_par_iter()
                .zip(wows_out)
                .zip(seeds)
                .enumerate()
                .for_each(|(ci, ((locs, wows), seed))| {
                    let lo = ci * chunk;
                    let mut span = seed;
                    for (k_i, (loc_slot, wow_slot)) in locs.iter_mut().zip(wows.iter_mut()).enumerate() {
                        let x = (lo + k_i) as f64 * outscale;
                        knot_span(&t, k, nt, x, &mut span);
                        let (loc, wow) = match k {
                            1 => eval_spline_at::<1>(&t, &c, nt, span, x),
                            2 => eval_spline_at::<2>(&t, &c, nt, span, x),
                            _ => eval_spline_at::<3>(&t, &c, nt, span, x),
                        };
                        *loc_slot = loc;
                        *wow_slot = wow;
                    }
                });
        }

        if _subt {
            let t_end = _ts0.elapsed().as_nanos() as u64;
            eprintln!(
                "WOWSPLIT spline={:.3} spans={:.3} eval={:.3} n={} threads={}",
                _t_spline as f64 / 1e6,
                (_t_spans - _t_spline) as f64 / 1e6,
                (t_end - _t_spans) as f64 / 1e6,
                eval_count,
                rayon::current_num_threads()
            );
        }

        Ok((interpolated_pixel_locs, wowfactors))
    }

    /// Port of 8.0 `Field.image_cleaned_demod`: the demodulated video less
    /// the PAL audio carriers' image beat, or None when the decode does not
    /// carry the `demod_image` channel.
    pub fn image_cleaned_demod(&self) -> Option<Vec<f32>> {
        let image = &self.data.video.demod_image;
        if image.is_empty() {
            return None;
        }
        let demod = &self.data.video.demod;
        Some(
            demod
                .iter()
                .zip(image.iter())
                .map(|(&d, &i)| d - i)
                .collect(),
        )
    }

    /// Port of 8.0 `Field.rf_tbc`: resample the raw input RF samples onto the
    /// video line time-base with the cubic `dsp.scale` (int16, no clip).
    pub fn rf_tbc(&self) -> Vec<i16> {
        let fdata: Vec<f64> = self.data.input.iter().map(|&v| f64::from(v)).collect();
        let linelen = self.inlinelen;
        let delay = self.spec.delays.video_white;
        let startline = if self.spec.sys.pal { 1 } else { self.lineoffset };
        let linecount = self.linecount.unwrap_or(self.outlinecount);
        let endline = startline + linecount;
        let mut out: Vec<i16> = Vec::with_capacity(linecount.saturating_mul(linelen));
        let scale_line = |begin: f64, end: f64| -> Vec<f64> {
            let sfactor = (end - begin) / linelen as f64;
            let mut o = vec![0.0f64; linelen];
            for (i, slot) in o.iter_mut().enumerate() {
                let coord = i as f64 * sfactor + begin;
                let icoord = coord as i64;
                let start = icoord - 1;
                let x = coord - icoord as f64;
                if start < 0 || start + 3 >= fdata.len() as i64 {
                    continue;
                }
                let s = start as usize;
                let p0 = fdata[s];
                let p1 = fdata[s + 1];
                let p2 = fdata[s + 2];
                let p3 = fdata[s + 3];
                *slot = p1
                    + 0.5
                        * x
                        * (p2 - p0
                            + x * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
                                + x * (3.0 * (p1 - p2) + p3 - p0)));
            }
            o
        };
        for l in startline..endline {
            if l + 1 >= self.linelocs.len() {
                break;
            }
            let begin = self.linelocs[l] - delay;
            let end = self.linelocs[l + 1] - delay;
            for v in scale_line(begin, end) {
                let rounded = v.round_ties_even();
                out.push(rounded as i16);
            }
        }
        out
    }

    /// Port of `Field.downscale` (video path only; analog audio is not yet
    /// ported). `final_=true` converts the luma to u16.
    /// Port of 8.0 `Field.efm_tbc`: resample the filtered EFM waveform onto
    /// the video line time-base (dsp.scale cubic interpolation per line).
    fn efm_tbc(&self) -> Vec<i16> {
        let fdata: Vec<f64> = self.data.efm.iter().map(|&v| f64::from(v)).collect();
        let linelen = self.inlinelen;
        let delay = self.spec.delays.video_white;
        let startline = if self.spec.sys.pal { 1 } else { self.lineoffset };
        let linecount = self.linecount.unwrap_or(self.outlinecount);
        let endline = startline + linecount;
        let mut out: Vec<i16> = Vec::with_capacity(linecount.saturating_mul(linelen));
        let scale = |begin: f64, end: f64| -> Vec<f64> {
            let sfactor = (end - begin) / linelen as f64;
            let mut o = vec![0.0f64; linelen];
            for (i, slot) in o.iter_mut().enumerate() {
                let coord = i as f64 * sfactor + begin;
                let icoord = coord as i64;
                let start = icoord - 1;
                let x = coord - icoord as f64;
                if start < 0 || start + 3 >= fdata.len() as i64 {
                    continue;
                }
                let s = start as usize;
                let p0 = fdata[s];
                let p1 = fdata[s + 1];
                let p2 = fdata[s + 2];
                let p3 = fdata[s + 3];
                *slot = p1
                    + 0.5
                        * x
                        * (p2 - p0
                            + x * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
                                + x * (3.0 * (p1 - p2) + p3 - p0)));
            }
            o
        };
        for l in startline..endline {
            let begin = self.linelocs[l] - delay;
            let end = self.linelocs[l + 1] - delay;
            for v in scale(begin, end) {
                let clipped = v.clamp(-32768.0, 32767.0).round_ties_even();
                out.push(clipped as i16);
            }
        }
        out
    }

    /// Bounds of this field's EFM slice — `[linelocs[1], linelocs[linecount+1])`
    /// — or `None` when the field is too short or the bounds are out of range.
    /// `downscale` cuts `efmout` with this; the driver calls the same helper so
    /// the speculative PLL runs on exactly the bytes that get written.
    pub fn efm_slice_bounds(&self) -> Option<(usize, usize)> {
        if self.data.efm.len() <= 2 || self.linelocs.len() <= 2 {
            return None;
        }
        let linecount = self.linecount.unwrap_or(self.outlinecount);
        let start = self.linelocs[1] as usize;
        let end = self
            .linelocs
            .get(linecount + 1)
            .map(|&l| l as usize)
            .unwrap_or(self.data.efm.len());
        if start < end && end <= self.data.efm.len() {
            Some((start, end))
        } else {
            None
        }
    }

    pub fn downscale(
        &mut self,
        linesout: usize,
        outwidth: usize,
        channel: usize,
        final_: bool,
        audio_freq: f64,
        audio_offset: f64,
        side_pool: &rayon::ThreadPool,
        efm_pre: Option<&[i16]>,
    ) -> Result<Vec<f32>> {
        let sub = std::env::var_os("LD_SUBTIME").is_some();
        let t0 = std::time::Instant::now();
        let pp = self.wow_ppoly()?;
        let outscale = self.inlinelen as f64 / self.outlinelen as f64;
        let npixels = (self.outlinecount + self.lineoffset + 1) * self.outlinelen;
        let xq: Vec<f64> = (0..npixels).map(|i| i as f64 * outscale).collect();
        let out_start = outwidth * (self.lineoffset + 1);
        let t_wow = t0.elapsed().as_nanos() as u64;

        if let Some(p) = std::env::var_os("LD_DUMP_SCALE_IN") {
            use std::io::Write;
            let filter = std::env::var("LD_DUMP_SCALE_FILTER").unwrap_or_default();
            let ok = filter.is_empty()
                || filter.split(',').any(|s| s == self.data.startloc.to_string());
            if ok {
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(f, "# startloc={} linesout={} outwidth={}", self.data.startloc, linesout, outwidth);
                }
            }
        }
        let mut dsout = vec![0.0f32; linesout * outwidth];
        let mut dsclean: Option<Vec<f32>> = None;
        let channel_data = match channel {
            0 => &self.data.video.demod,
            1 => &self.data.video.demod_raw,
            2 => &self.data.video.demod_05,
            3 => &self.data.video.demod_burst,
            4 => &self.data.video.demod_image,
            _ => unreachable!(),
        };
        let image_data: Option<&[f32]> = if channel == 0
            && final_
            && !self.data.video.demod_image.is_empty()
        {
            Some(&self.data.video.demod_image)
        } else {
            None
        };
        if let Some(p) = std::env::var_os("LD_DUMP_SCALE_IN") {
            use std::io::Write;
            let filter = std::env::var("LD_DUMP_SCALE_FILTER").unwrap_or_default();
            let ok = filter.is_empty()
                || filter.split(',').any(|s| s == self.data.startloc.to_string());
            if ok {
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    for v in channel_data.iter() {
                        let _ = writeln!(f, "{:.9e}", v);
                    }
                }
            }
        }
        let t1 = std::time::Instant::now();
        // Dropout detection and the EFM slice are pure functions of this
        // field's decoded data, so they run on their own OS threads while the
        // sinc rescale uses the whole rayon pool. `rayon::join` was the
        // earlier shape for dropouts, but both branches shared one pool: the
        // detector stole ~2 ms of pool time from the gather for no wall-time
        // gain. One thread spawn per job is ~40 us — far cheaper than the
        // pool time it frees.
        let dod = self.spec.do_dod && std::env::var_os("LD_NO_DOD_PRE").is_none();
        let linecount = self.linecount.unwrap_or(self.outlinecount);
        let efm_bounds = if !self.spec.tbc_efm {
            self.efm_slice_bounds()
        } else {
            None
        };
        let field_ref: &Field = self;
        let mut dropouts: Option<(Vec<usize>, Vec<usize>, Vec<usize>)> = None;
        let mut efm_join: Option<(Vec<i16>, u64)> = None;
        std::thread::scope(|sc| {
            let dod_handle = if dod {
                // Inside the side pool: the detector's own par_chunks then use
                // the side pool's threads (its `current_num_threads` stride),
                // instead of stealing the global pool's workers from the sinc
                // gather running below on this thread.
                Some(sc.spawn(move || side_pool.install(|| dropouts::detect_dropouts(field_ref))))
            } else {
                None
            };
            let efm_handle = if self.spec.tbc_efm || efm_bounds.is_some() {
                Some(sc.spawn(move || {
                    let te = std::time::Instant::now();
                    let efm = if field_ref.spec.tbc_efm {
                        field_ref.efm_tbc()
                    } else if let Some((start, end)) = efm_bounds {
                        // The driver already cut these exact bytes (same bounds, same
                        // field) to run the speculative PLL on, so reuse them: a
                        // re-slice would be identical anyway, and sharing the vector
                        // is what ties the speculative result to this field's data.
                        match efm_pre {
                            Some(pre) => pre.to_vec(),
                            None => field_ref.data.efm[start..end].to_vec(),
                        }
                    } else {
                        Vec::new()
                    };
                    (efm, te.elapsed().as_nanos() as u64)
                }))
            } else {
                None
            };
            if let Some(image) = image_data {
                let mut clean = vec![0.0f32; dsout.len()];
                scale_spline_pair(
                    channel_data,
                    image,
                    &mut dsout,
                    &mut clean,
                    out_start,
                    &xq,
                    &pp,
                    sinc_lut(),
                    outwidth as f64,
                    self.spec.wow_level_adjust_smoothing,
                    15.0,
                );
                dsclean = Some(clean);
            } else {
                scale_spline(
                    channel_data,
                    &mut dsout,
                    out_start,
                    &xq,
                    &pp,
                    sinc_lut(),
                    outwidth as f64,
                    self.spec.wow_level_adjust_smoothing,
                    15.0,
                );
            }
            if let Some(handle) = dod_handle {
                dropouts = Some(handle.join().expect("dropout detection panicked"));
            }
            if let Some(handle) = efm_handle {
                efm_join = Some(handle.join().expect("EFM slice panicked"));
            }
        });
        if dod {
            self.dropouts_cached = dropouts;
        }
        let mut t_efm = 0u64;
        if let Some((efm, dur)) = efm_join {
            self.efmout = efm;
            t_efm = dur;
        }
        let t_sinc = t1.elapsed().as_nanos() as u64;

        let t2 = std::time::Instant::now();
        if final_ {
            self.dspicture = self.hz_to_output_array(&dsout);
            match &dsclean {
                Some(clean) => self.dspicture_out = self.hz_to_output_array(clean),
                None => self.dspicture_out.clear(),
            }
        }

        if let Some(p) = std::env::var_os("LD_DUMP_FIELDCHAIN") {
            use std::io::Write;
            let filter = std::env::var("LD_DUMP_FIELDCHAIN_RL").unwrap_or_default();
            let ok = filter.is_empty()
                || filter.split(',').any(|s| {
                    s == self.readloc.to_string() || s == self.data.startloc.to_string()
                });
            if ok {
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(
                        f,
                        "# readloc={} startloc={} lineoffset={} outwidth={} out_scale={:.17} ire0={:.17} hz_ire={:.17} vsync_ire={:.17} smoothing={} mtf_level={:.17}",
                        self.readloc,
                        self.data.startloc,
                        self.lineoffset,
                        outwidth,
                        self.out_scale,
                        self.levels.ire0,
                        self.levels.hz_ire,
                        self.levels.vsync_ire,
                        self.spec.wow_level_adjust_smoothing,
                        self.mtf_level
                    );
                    let _ = writeln!(f, "D {}", channel_data.len());
                    for v in channel_data.iter() {
                        let _ = writeln!(f, "{:.9e}", v);
                    }
                    let _ = writeln!(f, "O {}", dsout.len());
                    for v in dsout.iter() {
                        let _ = writeln!(f, "{:.9e}", v);
                    }
                    let _ = writeln!(f, "P {}", self.dspicture.len());
                    for v in self.dspicture.iter() {
                        let _ = writeln!(f, "{}", v);
                    }
                }
            }
        }
        let t_hz = t2.elapsed().as_nanos() as u64;

        // Analog audio: resample the stage-2 audio to the output rate.
        let t3 = std::time::Instant::now();
        if audio_freq != 0.0 {
            // Join the background audio_phase2 job (spawned right after
            // assembly). By this point the wow/sinc work has long since
            // covered its runtime, so the wait is instant. On a worker panic
            // (Err) fall back to the inline call so the output is still
            // produced identically.
            if let Some(cell) = self.data.audio_pend.take() {
                let mut guard = 0usize;
                let res = loop {
                    if let Some(r) = cell.get() {
                        break r.clone();
                    }
                    guard += 1;
                    if guard % 64 == 0 {
                        std::thread::yield_now();
                    }
                };
                let (audio2, f32q) = match res {
                    Ok(v) => v,
                    Err(()) => crate::decode::audio::audio_phase2(
                        &self.spec,
                        &self.data.video.audio,
                    ),
                };
                self.data.audio = audio2;
                self.data.audio_f32 = f32q;
            }
            let (dsaudio, _next) = crate::decode::audio::downscale_audio(
                &self.spec,
                &self.data.audio,
                &self.linelocs,
                linecount,
                audio_offset,
                audio_freq,
                self.data.startloc,
                self.data.audio_f32,
                if self.spec.output_cvbs { 24 } else { 16 },
            );
            self.dsaudio = dsaudio;
        }
        let t_aud = t3.elapsed().as_nanos() as u64;

        // EFM debug dumps (the slice itself was computed above, in parallel).
        if let Some((start, end)) = efm_bounds {
            if let Some(p) = std::env::var_os("LD_DUMP_LINELOCS_FULL") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&p)
                {
                    for v in self.linelocs.iter() {
                        let _ = writeln!(f, "{:.17}", v);
                    }
                }
            }
            if let Some(p) = std::env::var_os("LD_DUMP_LINELOCS") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&p)
                {
                    let _ = writeln!(
                        f,
                        "{} {} {} {} {} {}",
                        linecount,
                        start,
                        end,
                        self.data.efm.len(),
                        self.readloc,
                        self.readloc
                    );
                }
            }
            if let Some(p) = std::env::var_os("LD_DUMP_EFMHEAD") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::File::create(&p) {
                    let n = self.data.efm.len().min(200000);
                    for v in &self.data.efm[..n] {
                        let _ = writeln!(f, "{}", v);
                    }
                }
            }
            if let Some(p) = std::env::var_os("LD_DUMP_D05HEAD") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::File::create(&p) {
                    let n = self.data.video.demod_05.len().min(200000);
                    for v in &self.data.video.demod_05[..n] {
                        let _ = writeln!(f, "{}", v);
                    }
                }
            }
            if let Some(p) = std::env::var_os("LD_DUMP_INPUTHEAD") {
                use std::io::Write;
                if self.readloc == 1341417600 {
                    if let Ok(mut f) = std::fs::File::create(&p) {
                        let _ = writeln!(
                            f,
                            "# startloc={} blockcut={} blockcut_end={} readloc={}",
                            self.data.startloc,
                            self.spec.blockcut,
                            self.spec.blockcut_end,
                            self.readloc
                        );
                        let n = self.data.input.len().min(200000);
                        for v in &self.data.input[..n] {
                            let _ = writeln!(f, "{}", v);
                        }
                    }
                }
            }
            if let Some(p) = std::env::var_os("LD_DUMP_DEMODHEAD") {
                use std::io::Write;
                if self.data.startloc == 1414799168 || self.data.startloc == 1417494688 {
                    let mut fname = p.clone();
                    fname.push(format!("_{}", self.data.startloc));
                    if let Ok(mut f) = std::fs::File::create(&fname) {
                        let _ = writeln!(
                            f,
                            "# startloc={} mtf_level={}",
                            self.data.startloc, self.mtf_level
                        );
                        for v in &self.data.video.demod {
                            let _ = writeln!(f, "{}", v);
                        }
                    }
                }
            }
            if let Some(p) = std::env::var_os("LD_DUMP_LL1") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&p)
                {
                    let _ = writeln!(f, "# rl={} start={} end={}", self.readloc, start, end);
                    for v in &self.linelocs {
                        let _ = writeln!(f, "{:.6}", v);
                    }
                }
            }
        }
        if sub {
            eprintln!("SUBTIME wow={:.3} sinc={:.3} hz={:.3} aud={:.3} efm={:.3} ms", t_wow as f64 / 1e6, t_sinc as f64 / 1e6, t_hz as f64 / 1e6, t_aud as f64 / 1e6, t_efm as f64 / 1e6);
        }

        Ok(dsclean.unwrap_or(dsout))
    }

    // -----------------------------------------------------------------------
    // NTSC colour burst tracking
    // -----------------------------------------------------------------------

    pub fn get_burstlevel(&self, l: usize, linelocs: Option<&[f64]>) -> Option<f64> {
        self.get_burstlevel_limited(l, linelocs, true)
    }

    fn get_burstlevel_limited(
        &self,
        l: usize,
        linelocs: Option<&[f64]>,
        limit: bool,
    ) -> Option<f64> {
        let (start, end) = self.lineslice(l, Some(5.5), Some(2.4), linelocs, 0.0);
        if start >= end || end > self.data.video.demod.len() {
            return None;
        }
        let burstarea = &self.data.video.demod[start..end];
        // 8.0 base get_burstlevel centres in f32 before the limit test and
        // then `rms` centres again; both centrings are load-bearing.
        let mean = mean_f32(burstarea);
        let centred: Vec<f32> = burstarea.iter().map(|&v| v - mean).collect();
        let max_ire = if limit && self.spec.sys.pal { Some(30.0) } else { None };
        if let Some(m) = max_ire {
            let limit = m * self.levels.hz_ire;
            // Python's max(): a NaN stands only in first place.
            let mut peak = centred[0];
            for &v in centred.iter().skip(1) {
                if v > peak { peak = v; }
            }
            if f64::from(peak) > limit {
                return None;
            }
        }
        Some(f64::from(rms(&centred)) * std::f64::consts::SQRT_2)
    }

    fn calc_burstmedian(&self, _spec: &DecoderSpec) -> f64 {
        let lines = if self.spec.sys.pal { 11..313 } else { 11..264 };
        let burstlevel: Vec<f64> = lines
            .into_par_iter()
            .filter_map(|l| self.get_burstlevel(l, None))
            .collect();
        let median = if burstlevel.is_empty() {
            0.0
        } else {
            median_f64_(&mut burstlevel.clone())
        };
        median / self.levels.hz_ire
    }

    /// Port of `compute_line_bursts`.
    fn compute_line_bursts(
        &self,
        linelocs: &[f64],
        line: usize,
        prev_phaseadjust: f64,
    ) -> (Option<bool>, f64) {
        // These two probes sit in the per-line path (266 lines per field, on
        // every pool worker), so they are cached once instead of re-read.
        static BURSTAREA_DUMP: crate::envflag::CachedVar =
            crate::envflag::CachedVar::new("LD_DUMP_BURSTAREA");
        static BURSTAREA_RL: crate::envflag::CachedVar =
            crate::envflag::CachedVar::new("LD_DUMP_BURSTAREA_RL");
        let line = line + self.lineoffset;
        // calczc works from integers, so get the start and remainder.
        let s = linelocs[line] as usize;
        let s_rem = linelocs[line] - s as f64;

        if let Some(p) = BURSTAREA_DUMP.get() {
            use std::io::Write;
            let filter = BURSTAREA_RL.str_or_empty();
            if filter.split(',').any(|x| x.parse::<u64>().ok() == Some(self.readloc)) && line == 8 {
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                {
                    let _ = writeln!(
                        f,
                        "# rl={} line={} s={} burstlen={} demodlen={}",
                        self.readloc,
                        line,
                        s,
                        self.data.video.demod_burst.len(),
                        self.data.video.demod.len()
                    );
                    for v in self.data.video.demod_burst.iter().skip(s).take(300) {
                        let _ = writeln!(f, "{:.9}", v);
                    }
                }
            }
        }

        let lfreq = self.get_linefreq(Some(line), Some(linelocs));

        let fsc_mhz_inv = 1.0 / self.spec.sys_fsc_mhz;

        // approximate burst beginning/end in usecs
        let bstime = 21.0 * fsc_mhz_inv;
        let betime = 28.0 * fsc_mhz_inv;

        let bstart = (bstime * lfreq) as usize;
        let bend = (betime * lfreq) as usize;

        let Some((start, end)) = burst_window(
            s,
            bstart,
            bend,
            self.data.video.demod_burst.len(),
            self.data.video.demod.len(),
        ) else {
            return (None, 0.0);
        };
        let burstarea_raw = &self.data.video.demod_burst[start..end];
        let mean = mean_f32(burstarea_raw);
        let burstarea: Vec<f32> = burstarea_raw.iter().map(|&v| v - mean).collect();
        let threshold = rms(&burstarea);

        let burstarea_demod = &self.data.video.demod[start..end];
        let dmean = mean_f32(burstarea_demod);
        let demod_mean_removed: Vec<f32> = burstarea_demod.iter().map(|&v| v - dmean).collect();
        let absmax = demod_mean_removed.iter().map(|&v| v.abs()).fold(0.0f32, f32::max);
        if f64::from(absmax) > 30.0 * self.levels.hz_ire {
            return (None, 0.0);
        }

        let zcburstdiv = (lfreq * fsc_mhz_inv) / 2.0;

        // Apply phase adjustment from the previous frame/line if available.
        let mut phase_adjust = -prev_phaseadjust;

        // A proper colour burst should have ~12-13 zero crossings.
        let mut isrising = [false; 16];
        let mut zcs = [0.0f32; 16];

        let mut zc_count = 0usize;
        let mut rising_count = 0usize;
        for _pass in 0..2 {
            let (zc, pa, rc) = clb_findbursts(
                &mut isrising,
                &mut zcs,
                &burstarea,
                0,
                burstarea.len() - 1,
                threshold,
                bstart,
                s_rem,
                zcburstdiv,
                phase_adjust,
            );
            zc_count = zc;
            phase_adjust = pa;
            rising_count = rc;
        }

        let rising = rising_count > (zc_count / 2);
        if let Some(p) = BURSTAREA_DUMP.get() {
            use std::io::Write;
            let filter = BURSTAREA_RL.str_or_empty();
            if filter.split(',').any(|x| x.parse::<u64>().ok() == Some(self.readloc)) && line == 8 {
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                {
                    let _ = writeln!(
                        f,
                        "# line8 threshold={:.17} absmax={:.17} limit={:.17} ba_len={} zc_count={} rising_count={} rising={:?} pa={:.9}",
                        threshold,
                        f64::from(absmax),
                        30.0 * self.levels.hz_ire,
                        burstarea.len(),
                        zc_count,
                        rising_count,
                        rising,
                        phase_adjust
                    );
                }
            }
        }
        (Some(rising), -phase_adjust)
    }

    /// Port of `compute_burst_offsets`.
    fn compute_burst_offsets(&mut self, linelocs: &[f64]) -> (bool, Vec<bool>, Vec<f64>) {
        let mut prev_phaseadjust = self.phase_adjust_median;
        if prev_phaseadjust == 0.0 {
            if let Some(prev) = &self.prevfield {
                prev_phaseadjust = prev.phase_adjust_median;
            }
        }
        let nlines = 266usize.min(linelocs.len());
        // Every line's burst measurement is a pure read of the field data and
        // uses the same constant `prev_phaseadjust`, so the lines run in
        // parallel and are applied in line order afterwards (same result as
        // the serial loop).
        let per_line: Vec<(Option<bool>, f64)> = (0..nlines)
            .into_par_iter()
            .map(|l| self.compute_line_bursts(linelocs, l, prev_phaseadjust))
            .collect();
        let mut measured = vec![false; 266];
        let mut rising = vec![false; 266];
        let mut adjs = vec![0.0f64; 266];
        for l in 0..nlines {
            let (r, p) = per_line[l];
            if let Some(r) = r {
                measured[l] = true;
                rising[l] = r;
                adjs[l] = p / 2.0;
            }
        }
        let rising_sum = (0..nlines).step_by(2)
            .filter(|&l| measured[l] && rising[l])
            .count();
        let nmeasured = measured.iter().filter(|&&m| m).count();
        let field14 = rising_sum > (nmeasured / 4);
        if nmeasured > 0 {
            let mut vals: Vec<f64> = (0..nlines).filter(|&l| measured[l]).map(|l| adjs[l]).collect();
            self.phase_adjust_median = median_f64_(&mut vals) * 2.0;
        } else {
            self.phase_adjust_median = prev_phaseadjust;
        }
        (field14, measured, adjs)
    }

    /// Port of `refine_linelocs_burst`.
    fn refine_linelocs_burst(&mut self, spec: &DecoderSpec, linelocs: &[f64]) -> Vec<f64> {
        let mut linelocs_adj = linelocs.to_vec();
        let nlines = 266usize.min(linelocs_adj.len());
        let (field14, measured, adjs_new) = self.compute_burst_offsets(&linelocs_adj);
        for l in 1..nlines {
            if !measured[l] && l < self.linebad.len() {
                self.linebad[l] = true;
            }
        }
        let mut lines: Vec<usize> = Vec::new();
        let mut adjs: Vec<f64> = Vec::new();
        let linelens = self.get_linelens_for(&linelocs, 0..nlines);
        for l in 0..nlines {
            let bad = self.linebad.get(l).copied().unwrap_or(false);
            if measured[l] && !linelocs_adj[l].is_nan() && !bad {
                let lfreq = self.spec.samplesperline * linelens[l];
                lines.push(l);
                adjs.push(adjs_new[l] * lfreq * (1.0 / spec.sys_fsc_mhz));
            }
        }
        if !lines.is_empty() {
            let adjs_median = median_f64_(&mut adjs.clone());
            let mut valid = vec![false; nlines];
            for (k, &l) in lines.iter().enumerate() {
                let d = adjs[k] - adjs_median;
                valid[l] = d >= -2.0 && d <= 2.0;
            }
            let mut adj = vec![0.0f64; nlines];
            for (k, &l) in lines.iter().enumerate() {
                adj[l] = adjs[k];
            }
            let mut lastvalid: i64 = -1;
            for l in 0..nlines {
                if valid[l] {
                    lastvalid = l as i64;
                }
                let delta = if lastvalid >= 0 { adj[lastvalid as usize] } else { adjs_median };
                linelocs_adj[l] += delta;
            }
            let is_first = self.is_first_field.unwrap_or(false);
            self.field_phase_id = match (is_first, field14) {
                (true, true) => 1,
                (false, false) => 2,
                (true, false) => 3,
                (false, true) => 4,
            };
        } else {
            self.field_phase_id = 1;
            self.phase_id_fallback = true;
        }
        linelocs_adj
    }

    fn get_linelens_for(&self, linelocs: &[f64], lines: std::ops::Range<usize>) -> Vec<f64> {
        let last_line = self.linecount.unwrap_or(0) + self.lineoffset;
        lines
            .map(|line| {
                let length = if line >= last_line && line > 0 && line < linelocs.len() {
                    linelocs[line] - linelocs[line - 1]
                } else if line > 0 && line + 1 < linelocs.len() {
                    (linelocs[line + 1] - linelocs[line - 1]) / 2.0
                } else if linelocs.len() >= 2 {
                    linelocs[1] - linelocs[0]
                } else {
                    self.inlinelen as f64
                };
                if length <= 0.0 { self.inlinelen as f64 } else { length }
            })
            .collect()
    }

    /// Port of `decodephillipscode`.
    fn decodephillipscode(&self, _spec: &DecoderSpec, linenum: usize) -> Option<i64> {
        let linestart = f64::from(self.linelocs[linenum]);
        let data = &self.data.video.demod;

        let mut curzc = calczc(
            data,
            (linestart + self.usectoinpx(2.0, None, None)) as usize,
            self.levels.iretohz(50.0),
            0,
            self.usectoinpx(12.0, None, None) as usize,
            false,
        );

        let mut zc: Vec<(f64, bool)> = Vec::new();
        while let Some(c) = curzc {
            let idx = (c - self.usectoinpx(0.5, None, None)) as usize;
            let bit = idx < data.len() && f64::from(data[idx]) < self.levels.iretohz(50.0);
            zc.push((c, bit));
            curzc = calczc(
                data,
                (c + self.usectoinpx(1.9, None, None)) as usize,
                self.levels.iretohz(50.0),
                0,
                self.usectoinpx(0.2, None, None) as usize,
                false,
            );
        }

        if zc.len() != 24 {
            return None;
        }
        let usecgap: Vec<f64> = zc.windows(2).map(|w| self.inpxtousec(w[1].0 - w[0].0, None)).collect();
        let min_gap = usecgap.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_gap = usecgap.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if !(min_gap > 1.85 && max_gap < 2.15) {
            return None;
        }

        let mut linecode: i64 = 0;
        for b in (0..24).step_by(4) {
            linecode *= 0x10;
            let mut byte = 0u8;
            for (k, bit) in zc[b..b + 4].iter().enumerate() {
                if bit.1 {
                    byte |= 1 << (3 - k);
                }
            }
            linecode += i64::from(byte);
        }

        Some(linecode)
    }

    /// Port of `compute_syncconf`.
    pub fn compute_syncconf(&mut self) -> i64 {
        let mut newconf = 100i64;

        let linecount = self.linecount.unwrap_or(0);
        let end = (self.lineoffset + linecount).min(self.linelocs.len());
        let mut lld2max = 0.0f64;
        if self.lineoffset + 2 <= end {
            let mut over4 = 0i64;
            for i in self.lineoffset..end - 2 {
                let lld2 = self.linelocs[i + 2] - 2.0 * self.linelocs[i + 1] + self.linelocs[i];
                lld2max = lld2max.max(lld2);
                if lld2 > 4.0 {
                    over4 += 1;
                }
            }
            if lld2max > 4.0 {
                newconf = (50 - 5 * over4).max(0);
            }
        }
        newconf = newconf.max(0);
        let in_conf = self.sync_confidence;
        self.sync_confidence = self.sync_confidence.min(newconf);
        self.gl0_trace(&format!(
            "syncconf in={} newconf={} out={} lld2max={:.6} n={}",
            in_conf, newconf, self.sync_confidence, lld2max, (end - self.lineoffset).saturating_sub(2)
        ));
        self.sync_confidence
    }

    pub fn get_vsync_lines(&self) -> Vec<usize> {
        let mut rv = Vec::new();
        let end = if self.is_first_field() { 10 } else { 9 };
        for i in 1..end {
            rv.push(i);
        }
        if self.spec.sys.pal {
            let start2 = if self.is_first_field() { 311 } else { 310 };
            rv.extend(start2..318);
        }
        rv
    }

    /// The `get_vblank_length` value plus a small margin (port of the same).
    #[allow(dead_code)]
    pub fn vsync_area_lines(&self) -> usize {
        (self.get_vblank_length(self.is_first_field()) + 0.6) as usize
    }

    /// `FieldPAL.process`: the lines are locked onto the 3.75 MHz pilot (two
    /// passes, the second fine-tunes the adjusted line frequency), then the
    /// output lines start at line 2 or 3 of the field.
    fn process_pal(&mut self, spec: &DecoderSpec) {
        self.update_out_scale();
        let linelocs2 = self.linelocs2.clone();
        let linelocs3 = self.refine_linelocs_pilot(&linelocs2);
        let linelocs3a = self.refine_linelocs_pilot(&linelocs3);
        self.linelocs = self.fix_badlines(spec, &linelocs3a, None);
        self.burstmedian = self.calc_burstmedian(spec);
        let first = self.is_first_field();
        self.linecount = Some(if first { 312 } else { 313 });
        self.lineoffset = if first { 2 } else { 3 };
        self.linecode = [16, 17, 18]
            .iter()
            .map(|&l| self.decodephillipscode(spec, l + self.lineoffset))
            .collect();
        self.field_phase_id = self.determine_field_number();
    }

    /// `get_following_field_number`: the previous field's phase + 1 (8 -> 1).
    fn following_field_number(&mut self) -> i64 {
        self.phase_id_fallback = true;
        match &self.prevfield {
            Some(p) => {
                let n = p.field_phase_id + 1;
                if n == 9 { 1 } else { n }
            }
            None => 1,
        }
    }

    /// `FieldPAL.determine_field_number`: the 4-field sequence from the
    /// parity and the burst on line 6 (present on fields 2 and 3), then fields
    /// 5-8 told from 1-4 by the burst phase on lines 7, 11, 15, 19.
    fn determine_field_number(&mut self) -> i64 {
        self.phase_m4 = None;
        self.burst_phase = None;
        let hz_ire = self.levels.hz_ire;
        let bl6 = self.get_burstlevel(6, None).map(|v| v / hz_ire);
        let hasburst = match line6_burst_state(bl6, self.burstmedian) {
            Some(b) => Some(b),
            None => {
                let level6 = self
                    .get_burstlevel_limited(6, None, false)
                    .map(|v| v / hz_ire);
                let level5 = self
                    .get_burstlevel_limited(5, None, false)
                    .map(|v| v / hz_ire);
                line6_burst_self_referenced(level6, level5, self.burstmedian)
            }
        };
        let Some(hasburst) = hasburst else {
            return self.following_field_number();
        };
        let m4 = match (self.is_first_field(), hasburst) {
            (true, false) => 1,
            (false, true) => 2,
            (true, true) => 3,
            (false, false) => 4,
        };

        let lines = [7usize, 11, 15, 19];
        let prev: [f64; 4] = self.prevfield.as_ref().map_or([0.0; 4], |p| p.pal_phase_adjust);
        let linelocs = self.linelocs.clone();
        let (mut rcount, mut count) = (0, 0);
        let mut phases: Vec<f64> = Vec::with_capacity(4);
        for (k, &line) in lines.iter().enumerate() {
            let (rising, adj) = self.compute_line_bursts(&linelocs, line, prev[k]);
            self.pal_phase_adjust[k] = adj;
            if let Some(r) = rising {
                rcount += usize::from(r);
                count += 1;
                phases.push(if r { 0.0 } else { 1.0 } + adj);
            }
        }
        if count > 0 {
            self.phase_m4 = Some(m4);
            let mut bp = circular_mean_halfcycles(&phases);
            if m4 == 2 {
                bp += 1.0;
            }
            self.burst_phase = Some(bp.rem_euclid(2.0));
        }

        if count == 0 || rcount * 2 == count {
            return self.following_field_number();
        }
        let mut is_firstfour = rcount * 2 > count;
        if m4 == 2 {
            is_firstfour = !is_firstfour;
        }
        m4 + if is_firstfour { 0 } else { 4 }
    }

    /// 7.4's burst channel (`FVideoBurst` on the clamped raw demod) around
    /// the given lines, one demod block per line; zero elsewhere.
    #[allow(dead_code)]
    fn pal_burst_signal(&self, lines: &[usize]) -> Vec<f32> {
        let raw = &self.data.video.demod_raw;
        let mut out = vec![0.0f32; raw.len()];
        let Some(filt) = self.spec.filters.pal_burst_rfft.as_ref() else { return out };
        let n = self.spec.blocklen;
        if raw.len() < n {
            return out;
        }
        let hi = self.spec.freq_hz * 0.75;
        for &l in lines {
            let Some(&loc) = self.linelocs.get(l + self.lineoffset) else { continue };
            let s = loc.max(0.0) as usize;
            let a = s.saturating_sub(n / 2).min(raw.len() - n);
            let block: Vec<f64> = raw[a..a + n].iter().map(|&v| f64::from(v).clamp(1_500_000.0, hi)).collect();
            let prod: Vec<rustfft::num_complex::Complex64> = crate::ffi_ducc::rfft(&block).iter().zip(filt).map(|(&x, &h)| x * h).collect();
            let real = crate::ffi_ducc::irfft(&prod, n);
            let e = (s + 2 * self.inlinelen).min(a + n);
            for i in s..e {
                out[i] = real[i - a] as f32;
            }
        }
        out
    }

    /// NumPy's complex128 `np.mean` reduction (`pairwise_sum`): four lane
    /// accumulators up to 64 elements, then a recursive split on a multiple
    /// of four.  Bit-exact parity of the PAL pilot circular mean depends on
    /// this summation order.
    fn numpy_complex_mean(angles: &[(f64, f64)]) -> (f64, f64) {
        fn pairwise_sum(a: &[(f64, f64)]) -> (f64, f64) {
            let n = a.len();
            if n < 4 {
                let mut r = (0.0f64, 0.0f64);
                for &v in a {
                    r.0 += v.0;
                    r.1 += v.1;
                }
                return r;
            }
            if n <= 64 {
                let lim = n - (n % 4);
                let mut r = [a[0], a[1], a[2], a[3]];
                let mut i = 4;
                while i < lim {
                    for j in 0..4 {
                        r[j].0 += a[i + j].0;
                        r[j].1 += a[i + j].1;
                    }
                    i += 4;
                }
                let mut res = (
                    (r[0].0 + r[1].0) + (r[2].0 + r[3].0),
                    (r[0].1 + r[1].1) + (r[2].1 + r[3].1),
                );
                while i < n {
                    res.0 += a[i].0;
                    res.1 += a[i].1;
                    i += 1;
                }
                return res;
            }
            let mut n2 = n / 2;
            n2 -= n2 % 4;
            let left = pairwise_sum(&a[..n2]);
            let right = pairwise_sum(&a[n2..]);
            (left.0 + right.0, left.1 + right.1)
        }
        let sum = pairwise_sum(angles);
        let n = angles.len() as f64;
        (sum.0 / n, sum.1 / n)
    }

    /// `FieldPAL.refine_linelocs_pilot` (`refine_pilot_zcs`): each line is
    /// moved onto the mean phase of the pilot's zero crossings, measured in
    /// half pilot periods at the line's own frequency.
    fn refine_linelocs_pilot(&self, linelocs: &[f64]) -> Vec<f64> {
        let mut out = linelocs.to_vec();
        let n = 323.min(linelocs.len());
        let pilot = &self.data.video.demod_pilot;
        let freq = self.spec.freq;
        let linelen = self.inlinelen as f64;
        let length_px = self.usectoinpx(6.0, None, None);
        let mut zcs = vec![0.0f64; n];
        let mut plen = vec![0.0f64; n];
        let mut prev = 0.0;
        for l in 0..n {
            let mut adjfreq = freq;
            if l > 1 {
                let spacing = (linelocs[l] - linelocs[l - 1]) / linelen;
                if spacing > 0.1 {
                    adjfreq = freq * spacing;
                }
            }
            let pl = (adjfreq / self.spec.sys.pilot_mhz) / 2.0;
            plen[l] = pl;
            let begin = linelocs[l];
            let start = begin as usize;
            let stop = ((begin + length_px + 1.0) as usize).min(pilot.len());
            let lsoffset = begin - start as f64;
            let zc = if start < stop {
                let pilots = &pilot[start..stop];
                let mut peakloc = 0usize;
                let mut mx = -1.0f32;
                for (i, &v) in pilots.iter().enumerate() {
                    let v = v.abs();
                    if v > mx {
                        mx = v;
                        peakloc = i;
                    }
                }
                calczc_do(pilots, peakloc, 0.0, 0, 16).map(|z| (z - lsoffset) / pl)
            } else {
                None
            };
            zcs[l] = zc.unwrap_or(prev);
            prev = zcs[l];
        }
        let angles: Vec<(f64, f64)> = zcs
            .iter()
            .map(|&z| {
                let x = z - z.trunc();
                let a = (x * std::f64::consts::PI) * 2.0;
                (a.cos(), a.sin())
            })
            .collect();
        let (c, sn) = Self::numpy_complex_mean(&angles);
        let mut am = sn.atan2(c) / (std::f64::consts::PI * 2.0);
        if am < 0.0 {
            am += 1.0;
        }
        for l in 0..n {
            let mut d = (zcs[l] - zcs[l].floor()) - am;
            if d < -0.5 {
                d += 1.0;
            } else if d > 0.5 {
                d -= 1.0;
            }
            out[l] += d * plen[l];
        }
        out
    }

    /// Port of `Field.process` + the NTSC additions from `FieldNTSC.process`.
    pub fn process(&mut self) -> Result<()> {
        let spec = self.spec.clone();
        let pt = std::env::var_os("LD_PROCTIME").is_some();
        let t_pt0 = std::time::Instant::now();
        let (linelocs1, linebad, nextfieldoffset) = self.compute_linelocs(&spec);
        let t_ll = t_pt0.elapsed().as_nanos() as u64;
        if linelocs1.is_empty() {
            self.nextfieldoffset = match nextfieldoffset {
                Some(v) => Some(v),
                None => Some((self.inlinelen * 200) as f64),
            };
            return Ok(());
        }
        self.linelocs1 = linelocs1;
        self.linebad = linebad;
        self.nextfieldoffset = nextfieldoffset;
        if llstages_ok(self.readloc) {
            if let Some(p) = std::env::var_os("LD_DUMP_LLSTAGES") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(f, "# ll1 readloc={}", self.readloc);
                    for v in self.linelocs1.iter() { let _ = writeln!(f, "{:.17}", v); }
                }
            }
        }

        let t_a = std::time::Instant::now();
        self.linebad = self.compute_deriv_error(&self.linelocs1, &self.linebad);
        self.linelocs2 = self.refine_linelocs_hsync(&spec);
        let t_hsync = t_a.elapsed().as_nanos() as u64;
        if llstages_ok(self.readloc) {
            if let Some(p) = std::env::var_os("LD_DUMP_LLSTAGES") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(f, "# ll2 readloc={}", self.readloc);
                    for v in self.linelocs2.iter() { let _ = writeln!(f, "{:.17}", v); }
                }
            }
        }
        self.linebad = self.compute_deriv_error(&self.linelocs2, &self.linebad);
        self.linelocs = self.linelocs2.clone();
        self.valid = true;
        if spec.sys.pal {
            self.process_pal(&spec);
            return Ok(());
        }

        // ---- NTSC-specific process ----
        self.update_out_scale();
        if !self.valid {
            return Ok(());
        }

        let t_a = std::time::Instant::now();
        self.linecode = [
            self.decodephillipscode(&spec, 16 + self.lineoffset),
            self.decodephillipscode(&spec, 17 + self.lineoffset),
            self.decodephillipscode(&spec, 18 + self.lineoffset),
        ]
        .to_vec();
        let t_ph = t_a.elapsed().as_nanos() as u64;

        let linelocs2 = self.linelocs2.clone();
        let t_a = std::time::Instant::now();
        let linelocs3 = self.refine_linelocs_burst(&spec, &linelocs2);
        let t_burst = t_a.elapsed().as_nanos() as u64;
        let t_a = std::time::Instant::now();
        let linelocs4 = self.fix_badlines(&spec, &linelocs3, Some(&linelocs2));
        let t_fix = t_a.elapsed().as_nanos() as u64;
        if self.readloc == 1334631232 {
            if let Some(p) = std::env::var_os("LD_DUMP_LLFINAL") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(f, "# ll4");
                    for v in linelocs4.iter() { let _ = writeln!(f, "{:.17}", v); }
                }
            }
        }
        let t_a = std::time::Instant::now();
        self.burstmedian = self.calc_burstmedian(&spec);
        let t_bmed = t_a.elapsed().as_nanos() as u64;

        // Subcarrier phase offset in degrees, calibrated for correct NTSC
        // burst phase (~147 deg) at the output.
        let fsc_phase_deg = 121.71;
        let shift_samples = (fsc_phase_deg / 360.0) / self.spec.sys_fsc_mhz * self.spec.freq;
        self.linelocs = linelocs4.iter().map(|&v| v - shift_samples).collect();

        if pt {
            let ms = |n: u64| n as f64 / 1e6;
            eprintln!(
                "PROCTIME ll={:.3} hsync={:.3} ph={:.3} burst={:.3} fix={:.3} bmed={:.3} ms",
                ms(t_ll),
                ms(t_hsync),
                ms(t_ph),
                ms(t_burst),
                ms(t_fix),
                ms(t_bmed)
            );
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// clb_findbursts (utils.clb_findbursts)
// ---------------------------------------------------------------------------

/// The burst window Python slices for one line, `demod_burst[s+bstart : s+bend]`,
/// intersected with the two demod arrays.
///
/// `None` is Python's `if len(burstarea) == 0: return None, None` early return in
/// `compute_line_bursts`, and it is a real case rather than a theoretical one: a
/// degenerate, sub-sample line length drives `lfreq` low enough that `bstart` and
/// `bend` truncate to the same sample, so the slice is empty.  Python then passes
/// `len(burstarea) - 1 == -1` as `endburstarea` and `clb_findbursts`'s loop body
/// never runs; written literally that is a `usize` underflow indexing an empty
/// slice, which panicked mid-capture on the GGV1016 CAV side-1 disc (a single
/// degenerate lineloc is enough; it needs no no-signal region).  Reporting the
/// empty window here keeps the caller on Python's path (`rising is None` ->
/// `continue`).
#[inline]
fn burst_window(
    s: usize,
    bstart: usize,
    bend: usize,
    burst_len: usize,
    demod_len: usize,
) -> Option<(usize, usize)> {
    let start = s + bstart;
    let end = (s + bend).min(burst_len).min(demod_len);
    if start >= burst_len || start >= demod_len || end <= start {
        None
    } else {
        Some((start, end))
    }
}

#[allow(clippy::too_many_arguments)]
fn clb_findbursts(
    isrising: &mut [bool; 16],
    zcs: &mut [f32; 16],
    burstarea: &[f32],
    i: usize,
    endburstarea: usize,
    threshold: f32,
    bstart: usize,
    s_rem: f64,
    zcburstdiv: f64,
    mut phase_adjust: f64,
) -> (usize, f64, usize) {
    let mut zc_count = 0usize;
    let mut rising_count = 0usize;
    let mut j = i;

    isrising.fill(false);
    zcs.fill(0.0);

    while j < endburstarea && zc_count < zcs.len() {
        if burstarea[j].abs() > threshold {
            let zc = calczc_do(burstarea, j, 0.0, 0, 16);
            if let Some(zc) = zc {
                isrising[zc_count] = burstarea[j] < 0.0;
                zcs[zc_count] = zc as f32;
                zc_count += 1;
                j = zc as usize + 1;
            } else {
                break;
            }
        } else {
            j += 1;
        }
    }

    if zc_count > 0 {
        // Only the crossings found: the zero-filled slots past zc_count must
        // not join the median or the rising count.
        let zc_cycles: Vec<f64> = zcs[..zc_count]
            .iter()
            .map(|&zc| (bstart as f64 + f64::from(zc) - s_rem) / zcburstdiv + phase_adjust)
            .collect();
        let zc_rounds: Vec<i64> = zc_cycles.iter().map(|&c| (c + 0.5) as i64).collect();
        let mut diffs: Vec<f64> = zc_rounds
            .iter()
            .zip(&zc_cycles)
            .map(|(&r, &c)| r as f64 - c)
            .collect();
        phase_adjust += median_f64_(&mut diffs);
        rising_count = (0..zc_count)
            .filter(|&k| isrising[k] != (zc_rounds[k] % 2 != 0))
            .count();
    }

    (zc_count, phase_adjust, rising_count)
}

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

/// Advance `span` to the knot span containing `x` using the serial rule of
/// `computewow_scaled`: clamp to the valid range, otherwise walk forward while
/// `x >= t[span + 1]` (the caller keeps `span` monotonically increasing, so the
/// walk is amortized O(1) per point). Identical arithmetic to the original
/// inline loop, so the resulting spans — and every spline value derived from
/// them — are bit-for-bit the same.
#[inline]
#[allow(dead_code)]
fn knot_span(t: &[f64], k: usize, nt: usize, x: f64, span: &mut usize) {
    if x <= t[k] {
        *span = k;
    } else if x >= t[nt] {
        *span = nt - 1;
    } else {
        while *span + 1 < nt && x >= t[*span + 1] {
            *span += 1;
        }
    }
}

fn diff(values: &[f64]) -> Vec<f64> {
    values.windows(2).map(|w| w[1] - w[0]).collect()
}

fn diff2(values: &[f64]) -> Vec<f64> {
    let d = diff(values);
    diff(&d)
}

/// Port of `LDdecode.detectLevels`: returns (sync_hz, ire0_hz, ire100_hz).
pub(crate) fn detect_levels(field: &Field) -> (f64, f64, f64) {
    // Two probes per line (and a third after the loop): cached, like the rest
    // of the dump switches.
    static LEVELS_RAW: crate::envflag::CachedVar =
        crate::envflag::CachedVar::new("LD_DUMP_LEVELS_RAW");
    let spec = &field.spec;
    let mut sync_hzs: Vec<f64> = Vec::new();
    let mut ire0_hzs: Vec<f64> = Vec::new();
    let mut ire100_hzs: Vec<f32> = Vec::new();

    for wl in spec
        .sys_ld_vits_whitelocs
        .iter()
        .map(|w| (w[0], w[1], w[2], 50))
        .chain(spec.sys_ld_vits_code_slices.iter().map(|w| (w[0], w[1], w[2], w[3])))
    {
        let (start, end) = field.lineslice(wl.0, Some(wl.1 as f64), Some(wl.2 as f64), None, 0.0);
        if start >= end || end > field.data.video.demod.len() {
            continue;
        }
        let cut = &field.data.video.demod[start..end];
        let mut sorted = cut.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // np.percentile default 'linear' method: index = (n-1)*p/100 with
        // linear interpolation between neighbors, computed in float32.
        let idx = (sorted.len() as f64 - 1.0) * (wl.3 as f64 / 100.0);
        let lo = idx.floor() as usize;
        let frac = idx - lo as f64;
        let freq = if lo + 1 < sorted.len() {
            let f = frac as f32;
            sorted[lo] + (sorted[lo + 1] - sorted[lo]) * f
        } else {
            sorted[lo]
        };
        // NOTE: the Python computes IRE against the *spec* levels (spec=True).
        let freq_ire = (f64::from(freq) - spec.sys.ire0) / spec.sys.hz_ire;

        if inrange(freq_ire, 95.0, 110.0) {
            ire100_hzs.push(freq);
        }
    }

    let output_lines = spec.output_lines();
    for l in 12..output_lines {
        let (sa, ea) = field.lineslice(l, Some(0.25), Some(4.0), None, 0.0);
        let begin_ire0 = spec.sys_color_burst_us[1];
        let end_ire0 = spec.sys_active_video_us[0];
        let (sb, eb) = field.lineslice(
            l,
            Some(begin_ire0 + 0.25),
            Some(end_ire0 - begin_ire0 - 0.5),
            None,
            0.0,
        );

        // compute wow adjustment
        let thislinelen = f64::from(
            field.linelocs[l + field.lineoffset] - field.linelocs[l + field.lineoffset - 1],
        );
        let adj = field.inlinelen as f64 / thislinelen;

        if inrange(adj, 0.98, 1.02) {
            if sa < ea && ea <= field.data.video.demod_05.len() {
                let med = median_f32(&mut field.data.video.demod_05[sa..ea].to_vec());
                if let Some(p) = LEVELS_RAW.get() {
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                        let _ = writeln!(f, "# sync l={} sa={} ea={} adj={:.17} med={:.9}", l, sa, ea, adj, med);
                    }
                }
                sync_hzs.push(f64::from(med) / adj);
            }
            if sb < eb && eb <= field.data.video.demod_05.len() {
                let med = median_f32(&mut field.data.video.demod_05[sb..eb].to_vec());
                if let Some(p) = LEVELS_RAW.get() {
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                        let _ = writeln!(f, "# ire0 l={} sb={} eb={} adj={:.17} med={:.9}", l, sb, eb, adj, med);
                    }
                }
                ire0_hzs.push(f64::from(med) / adj);
            }
        }
    }

    if let Some(p) = LEVELS_RAW.get() {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
            let _ = writeln!(f, "# sync_hzs len={}", sync_hzs.len());
            for v in sync_hzs.iter() { let _ = writeln!(f, "{:.17}", v); }
            let _ = writeln!(f, "# ire0_hzs len={}", ire0_hzs.len());
            for v in ire0_hzs.iter() { let _ = writeln!(f, "{:.17}", v); }
            let _ = writeln!(f, "# ire100_hzs len={}", ire100_hzs.len());
            for v in ire100_hzs.iter() { let _ = writeln!(f, "{:.17}", v); }
        }
    }

    let vsync_hz = field.levels.iretohz(field.levels.vsync_ire);

    let m_synchz = if sync_hzs.is_empty() {
        vsync_hz
    } else {
        median_f64_(&mut sync_hzs)
    };
    let m_ire0hz = if ire0_hzs.is_empty() {
        field.levels.iretohz(0.0)
    } else {
        median_f64_(&mut ire0_hzs)
    };
    let m_ire100hz = if ire100_hzs.is_empty() {
        field.levels.iretohz(100.0)
    } else {
        f64::from(median_f32(&mut ire100_hzs))
    };

    (m_synchz, m_ire0hz, m_ire100hz)
}

#[cfg(test)]
mod tests {
    use super::{burst_window, findpulses, findpulses_scalar, f32_threshold};

    /// `(start, len)` pairs as bits, so a mismatch prints the first index that
    /// differs instead of a wall of floats.
    fn triples(v: &[super::Pulse]) -> Vec<(u64, u64)> {
        v.iter().map(|p| (p.start.to_bits(), p.len.to_bits())).collect()
    }

    /// The vector scan must reproduce the scalar state machine exactly — same
    /// pulses, same order, same f64 values — including the cases the state
    /// machine is fussy about: a run starting at index 0 (dropped by
    /// `cur_start != 0`), a trailing run that never closes (dropped), runs over
    /// the 5000-sample `max_synclen` filter, NaN/±inf samples (neither above
    /// nor below, so they leave the state alone), and lengths that straddle the
    /// 16-sample chunk boundary.
    #[test]
    fn findpulses_vector_scan_matches_the_scalar_machine() {
        let mut seed = 0x5EED_1234_ABCD_0001u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Thresholds: exactly representable, between two f32s (the
        // `f32_threshold` next-down branch), negative, zero, and extreme.
        let thresholds = [
            1000.0f64,
            1000.000_000_1,
            -1000.0,
            -1000.000_000_1,
            0.0,
            -0.0,
            1.0e-40,
            -1.0e-40,
            f32::MAX as f64,
            (f32::MAX as f64) * 2.0,
            f64::from(f32::MIN), // -inf as f32
        ];
        for &high in &thresholds {
            for len in 0..40usize {
                for _ in 0..8 {
                    let data: Vec<f32> = (0..len)
                        .map(|i| match (rand() % 16, i % 7) {
                            (0, _) => f32::NAN,
                            (1, _) => f32::INFINITY,
                            (2, _) => f32::NEG_INFINITY,
                            // Exactly on the threshold half the time.
                            (3, _) => high as f32,
                            (4, _) => -high as f32,
                            _ => {
                                let base = high as f32;
                                let step = ((rand() >> 40) % 5) as f32 - 2.0;
                                base + step
                            }
                        })
                        .collect();
                    assert_eq!(
                        triples(&findpulses(&data, high)),
                        triples(&findpulses_scalar(&data, high)),
                        "high={high:?} len={len} data={data:?}"
                    );
                }
            }
        }

        // Decoder-shaped: mostly above threshold with sync-length runs below,
        // plus a >5000-sample no-signal run and a run at index 0.
        let mut data = vec![1000.0f32; 20_000];
        for k in 0..5 {
            let start = 200 + k * 3000;
            for s in data.iter_mut().skip(start).take(160) {
                *s = -500.0;
            }
        }
        for s in data.iter_mut().take(40) {
            *s = -500.0;
        }
        for s in data.iter_mut().skip(9_000).take(7_000) {
            *s = -500.0;
        }
        assert_eq!(triples(&findpulses(&data, 0.0)), triples(&findpulses_scalar(&data, 0.0)));
        // Vetted count, so the differential test cannot pass with both paths
        // wrong: the runs at 200/3200/6200 are kept, the one at index 0 is
        // dropped (`cur_start != 0`), and the 7000-sample no-signal run swallows
        // the 9200 and 12200 pulses and is itself over `max_synclen`.
        assert_eq!(findpulses(&data, 0.0).len(), 3);
    }

    /// The f32 threshold must decide every sample exactly like the f64 compare
    /// it replaces, on both sides of the boundary.
    #[test]
    fn f32_threshold_matches_the_f64_comparison() {
        let mut seed = 0xFEED_FACE_0000_0003u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let highs = [
            1.0e6f64,
            1.0e6 + 1.0e-4,
            6_500_000.0,
            -1.0e6,
            -1.0e6 - 1.0e-4,
            0.0,
            -0.0,
            1.0e-45,
            f32::MAX as f64,
        ];
        for &high in &highs {
            let t = f32_threshold(high);
            let near = high as f32;
            let mut probes: Vec<f32> = vec![near, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
            for b in [near.to_bits().wrapping_sub(2), near.to_bits().wrapping_sub(1), near.to_bits(), near.to_bits() + 1, near.to_bits() + 2] {
                probes.push(f32::from_bits(b));
            }
            for _ in 0..200 {
                let base = high * (0.5 + (rand() % 1000) as f64 / 1000.0);
                probes.push(base as f32);
            }
            for &x in &probes {
                assert_eq!(
                    f64::from(x) > high,
                    x > t,
                    "above: high={high:?} x={x:?} t={t:?}"
                );
                assert_eq!(
                    f64::from(x) <= high,
                    x <= t,
                    "below: high={high:?} x={x:?} t={t:?}"
                );
            }
        }
    }

    #[test]
    fn normal_window_is_a_half_open_slice() {
        // burst of ~7 usec at ~40 MHz: bstart=230, bend=300 samples.
        assert_eq!(burst_window(100, 230, 300, 100_000, 100_000), Some((330, 400)));
        // A partial slice past the array end is clamped to it, not rejected.
        assert_eq!(burst_window(99_750, 230, 300, 100_000, 100_000), Some((99_980, 100_000)));
        // The shorter of the two demod arrays bounds the end.
        assert_eq!(burst_window(900, 0, 200, 1000, 950), Some((900, 950)));
    }

    #[test]
    fn empty_window_is_reported_instead_of_underflowing() {
        // The GGV1016 CAV side-1 case: a degenerate, sub-sample line length
        // makes `lfreq` small enough that `bstart` and `bend` both truncate to
        // 0, so Python's `demod_burst[s+0 : s+0]` is empty and
        // `len(burstarea) - 1` becomes -1.  Anything other than `None` here
        // panics in `clb_findbursts` (index 0 of a length-0 slice).
        assert_eq!(burst_window(50_000, 0, 0, 100_000, 100_000), None);
        // Python slices out of range to empty as well.
        assert_eq!(burst_window(100_000, 0, 200, 100_000, 100_000), None);
        assert_eq!(burst_window(100_000, 230, 300, 100_000, 100_000), None);
        // Same, driven by the shorter of the two arrays.
        assert_eq!(burst_window(950, 0, 200, 1000, 950), None);
        assert_eq!(burst_window(950, 230, 300, 1000, 950), None);
    }
}
