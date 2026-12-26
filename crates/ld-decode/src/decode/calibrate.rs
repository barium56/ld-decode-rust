//! 8.0 calibration servos: warm-up, MTF, video EQ, auto de-emphasis.

use crate::decode::field::Field;
use crate::decode::vits::VitsOutcome;
use std::sync::Arc;

pub(crate) const MTF_SERVO_MIN_SAMPLES: usize = 8;
pub(crate) const MTF_SERVO_KEEP: usize = 60;
pub(crate) const MTF_SERVO_MAX_AGE_FIELDS: f64 = 240.0;
pub(crate) const MTF_SERVO_MIN_ADOPT_FIELDS: f64 = 100.0;
pub(crate) const MTF_SERVO_SETTLE_SAMPLES: usize = 4;
pub(crate) const VEQ_CLAMP_DB: f64 = 2.5;
pub(crate) const VEQ_DEADBAND_DB: f64 = 0.3;
pub(crate) const VEQ_MIN_SAMPLES: usize = 6;
pub(crate) const VEQ_KEEP: usize = 24;
pub(crate) const VEQ_MAX_AGE_FIELDS: f64 = 240.0;
pub(crate) const VEQ_MIN_ADOPT_FIELDS: f64 = 100.0;
pub(crate) const IMTF_DEADBAND_DB_PAL: f64 = 0.135;
pub(crate) const IMTF_DEADBAND_DB_NTSC: f64 = 0.083;
pub(crate) const IMTF_ENGAGE_DB_PAL: f64 = 0.054;
pub(crate) const IMTF_ENGAGE_DB_NTSC: f64 = 0.033;
pub(crate) const IMTF_LIMIT_DB_PAL: f64 = 5.39;
pub(crate) const IMTF_LIMIT_DB_NTSC: f64 = 3.33;
pub(crate) const IMTF_CUT_ENGAGE_DB: f64 = 1.5;
pub(crate) const IMTF_CEILING_ENGAGE_DB_PAL: f64 = 0.0;
pub(crate) const IMTF_CEILING_ENGAGE_DB_NTSC: f64 = 1.5;
pub(crate) const MTF_DEEMP_FEEDFORWARD_DB_PAL: f64 = 3.23;
pub(crate) const MTF_DEEMP_FEEDFORWARD_DB_NTSC: f64 = 1.00;
pub(crate) const READOUT_LEVEL_DEADBAND: f64 = 0.03;
pub(crate) const READOUT_LEVEL_MAX: f64 = 1.5;
pub(crate) const READOUT_SIDEBAND_MIN: usize = 5;
pub(crate) const WARMUP_STABLE_FIELDS: usize = 6;
pub(crate) const WARMUP_MAX_FIELDS: usize = 60;
pub(crate) const DG_PHASE_MIN_SAMPLES: usize = 16;
pub(crate) const WARMUP_DG_PHASE_FIELDS: usize = 50;
pub(crate) const DG_SLOPE_DEADBAND: f64 = 0.0004;
pub(crate) const DG_PHASE_DEADBAND: f64 = 0.005;
const CHROMA_DG_ANCHOR_IRE: f64 = 50.0;
// PAL staircase servo constants (8.0 decoder.py).
pub(crate) const MTF_LINEARITY_SLOPE_PER_LEVEL: f64 = 1.5e-3;
pub(crate) const MTF_LINEARITY_SCATTER: f64 = 0.8;
pub(crate) const MTF_LINEARITY_MIN_SAMPLES: usize = 6;
pub(crate) const MTF_2T_GAIN_PAL: f64 = 6.0;
pub(crate) const MTF_2T_SCATTER_PAL: f64 = 0.35;
pub(crate) const MTF_LINEARITY_HANDBACK: f64 = 0.5;
// VITS white-level servo constants (8.0 checkLumaLevel).
const ITS_WHITE_NOMINAL_IRE: f64 = 100.0;
const LEVEL_KEEP: usize = 24;
const LEVEL_MAX_AGE_FIELDS: f64 = 240.0;
const LEVEL_MIN_SAMPLES: usize = 6;
const LEVEL_DEADBAND: f64 = 0.002;
const LEVEL_CLAMP: f64 = 0.05;
const LEVEL_MIN_ADOPT_FIELDS: f64 = 100.0;

#[derive(Clone)]
pub(crate) struct VitsSample {
    pub key: u64,
    pub level_used: f64,
    pub ratio: f64,
    pub parity: bool,
}

#[derive(Clone)]
pub(crate) struct VeqSample {
    pub key: u64,
    pub applied: Vec<(f64, f64)>,
    pub devs: Vec<(f64, f64)>,
    pub strength: f64,
}

pub(crate) struct CalibState {
    pub servo_samples: Vec<VitsSample>,
    /// 2T readings kept beside the staircase pool for handover.
    pub servo_samples_2t: Vec<VitsSample>,
    pub servo_handed_over: bool,
    pub servo_last_adopt: Option<f64>,
    pub servo_engaged: bool,
    pub mtf_servo_staircase: bool,
    pub mtf_servo_min_samples: usize,
    /// VITS white-level servo state (--vits_white_level).
    pub luma_level_servo: bool,
    pub luma_level_gain: f64,
    pub level_samples: Vec<(u64, f64)>,
    pub level_last_adopt: Option<f64>,
    pub level_calibrated: bool,
    pub deemp_burst_samples: Vec<f64>,
    pub deemp_burst_offset: Option<f64>,
    pub deemp_calibrated: bool,
    pub imtf_strength: f64,
    pub imtf_strength_limit: f64,
    pub imtf_strength_deadband: f64,
    pub imtf_strength_engage: f64,
    #[allow(dead_code)]
    pub imtf_db_per_fsc: f64,
    pub video_eq_auto: Option<Vec<(f64, f64)>>,
    pub veq_samples: Vec<VeqSample>,
    pub veq_calibrated: bool,
    pub veq_held: bool,
    pub veq_last_adopt: Option<f64>,
    pub imtf_flat_band: Option<f64>,
    pub imtf_flat_band_last_publish: Option<f64>,
    pub tilt_ratios: Vec<f64>,
    pub sideband_ratios: Vec<f64>,
    pub pilot_ratios: Vec<f64>,
    pub servo_pos: f64,
    pub warmup_done: bool,
    pub pipeline_warm: bool,
    pub fields_since_redo: u64,
    pub auto_deemp: bool,
    pub auto_chroma: bool,
    pub chroma_dg_servo: bool,
    /// Fields the calibration warm-up decodes ahead at the least
    /// (--calibration_frames, two fields a frame).
    pub warmup_min_fields: usize,
    pub dg_samples: Vec<(u64, f64, f64)>,
    pub dg_calibrated: bool,
    pub dg_last_adopt: Option<f64>,
    pub chroma_dg_slope: f64,
    pub chroma_dg_phase: f64,
    pub mtf_2t_servo: bool,
    pub mtf_servo_gain: f64,
    pub mtf_servo_deadband: f64,
    pub mtf_servo_scatter: f64,
    pub mtf_servo_clip: (f64, f64),
    pub mtf_deemp_feedforward: f64,
    pub veq_max_freq: f64,
    #[allow(dead_code)]
    pub mtf_deemp_ff_db: f64,
    pub warmup_run: Option<WarmupRun>,
    /// Set when 8.0's `_flush_pipeline` hard-restarts the field engine: an
    /// AGC change or the first auto-deemp adoption discards in-flight jobs
    /// and resets the window predictor.
    pub last_spec_hard_reset: bool,
    /// 8.0 `_agc_adjusted_last`: the last `calibrate` call adjusted the AGC
    /// levels, so the redo path logs the worker restart (`_restart_workers`).
    pub agc_adjusted_last: bool,
    /// Cached `servo_target` keyed by (rounded imtf_strength bits, video_eq).
    pub servo_target_cache: Option<(u64, Option<Vec<(f64, f64)>>, f64)>,
    /// Cached per-field 2T peak gains keyed by (imtf_strength bits, video_eq).
    pub two_t_gain_cache: Option<(u64, Option<Vec<(f64, f64)>>, f64, f64)>,
}

pub(crate) struct PendingEntry {
    pub field: Field,
    pub metrics: VitsOutcome,
    pub measures: VitsMeasures,
    pub start: f64,
    pub offset: f64,
    pub redos: u32,
    pub force_redo: bool,
    pub independent: bool,
}

pub(crate) struct WarmupRun {
    pub entry: PendingEntry,
    pub prev: Option<crate::decode::field::PrevField>,
    pub pos: f64,
    pub stable: usize,
    pub seen: usize,
    pub budget_left: usize,
    pub agc_moved: bool,
    pub mtf0: f64,
    pub strength0: f64,
    pub veq0: Option<Vec<(f64, f64)>>,
}

#[derive(Clone, Copy, PartialEq)]
enum ServoRef {
    Staircase,
    Current,
    TwoT,
}

impl CalibState {
    pub fn new(spec: &crate::spec::DecoderSpec) -> Self {
        let pal = spec.sys.pal;
        let fsc_hz = spec.sys_fsc_mhz * 1.0e6;
        let db_per_unit = spec.inverse_mtf_log_db(fsc_hz);
        let dead_db = if pal { IMTF_DEADBAND_DB_PAL } else { IMTF_DEADBAND_DB_NTSC };
        let engage_db = if pal { IMTF_ENGAGE_DB_PAL } else { IMTF_ENGAGE_DB_NTSC };
        let limit_db = if pal { IMTF_LIMIT_DB_PAL } else { IMTF_LIMIT_DB_NTSC };
        // Closed-loop 2T MTF servo: disabled by --no_mtf_servo, by an
        // explicit MTF override, and on the readout model (8.0 decoder.py).
        let mtf_2t = spec.mtf_servo
            && spec.mtf_mult == 1.0
            && spec.mtf_offset == 0.0
            && !spec.mtf_readout;
        let auto_deemp = spec.auto_deemp;
        let staircase = spec.mtf_servo_staircase;
        let (gain, deadband, scatter, min_samples) = if staircase {
            (
                1.0 / MTF_LINEARITY_SLOPE_PER_LEVEL,
                0.10,
                MTF_LINEARITY_SCATTER,
                MTF_LINEARITY_MIN_SAMPLES,
            )
        } else {
            let g = if pal { 6.0 } else { 20.0 };
            (
                g,
                0.10 * g / 6.0,
                0.35 * g / 6.0,
                MTF_SERVO_MIN_SAMPLES,
            )
        };
        let ff_db = if pal { MTF_DEEMP_FEEDFORWARD_DB_PAL } else { MTF_DEEMP_FEEDFORWARD_DB_NTSC };
        let ff = if spec.mtf_readout { 0.0 } else { ff_db / db_per_unit };
        Self {
            servo_samples: Vec::new(),
            servo_samples_2t: Vec::new(),
            servo_handed_over: false,
            servo_last_adopt: None,
            servo_engaged: false,
            mtf_servo_staircase: staircase,
            mtf_servo_min_samples: min_samples,
            luma_level_servo: spec.vits_white_level,
            luma_level_gain: 1.0,
            level_samples: Vec::new(),
            level_last_adopt: None,
            level_calibrated: false,
            deemp_burst_samples: Vec::new(),
            deemp_burst_offset: None,
            deemp_calibrated: !auto_deemp,
            imtf_strength: 0.0,
            imtf_strength_limit: limit_db / db_per_unit,
            imtf_strength_deadband: dead_db / db_per_unit,
            imtf_strength_engage: engage_db / db_per_unit,
            imtf_db_per_fsc: db_per_unit,
            video_eq_auto: None,
            veq_samples: Vec::new(),
            veq_calibrated: false,
            veq_held: false,
            veq_last_adopt: None,
            imtf_flat_band: None,
            imtf_flat_band_last_publish: None,
            tilt_ratios: Vec::new(),
            sideband_ratios: Vec::new(),
            pilot_ratios: Vec::new(),
            servo_pos: 0.0,
            warmup_done: false,
            pipeline_warm: false,
            fields_since_redo: 0,
            auto_deemp,
            auto_chroma: spec.auto_chroma,
            chroma_dg_servo: spec.chroma_dg,
            warmup_min_fields: (spec.calibration_frames as usize) * 2,
            dg_samples: Vec::new(),
            dg_calibrated: false,
            dg_last_adopt: None,
            chroma_dg_slope: 0.0,
            chroma_dg_phase: 0.0,
            mtf_2t_servo: mtf_2t,
            mtf_servo_gain: gain,
            mtf_servo_deadband: deadband,
            mtf_servo_scatter: scatter,
            mtf_servo_clip: if pal { (-1.0, 1.0) } else { (0.0, 1.5) },
            mtf_deemp_feedforward: ff,
            veq_max_freq: if pal { 3.6e6 } else { 2.8e6 },
            mtf_deemp_ff_db: ff_db,
            warmup_run: None,
            last_spec_hard_reset: false,
            agc_adjusted_last: false,
            servo_target_cache: None,
            two_t_gain_cache: None,
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct VitsMeasures {
    pub two_t: Option<(f64, usize)>,
    pub multiburst: Option<(Vec<(f64, f64)>, usize)>,
}

fn std_pop(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

fn pool_reading<T: Clone>(pool: &mut Vec<T>, key: u64, entry: T, keep: usize, key_of: impl Fn(&T) -> u64) {
    for old in pool.iter_mut() {
        if key_of(old) == key {
            *old = entry;
            return;
        }
    }
    pool.push(entry);
    if pool.len() > keep {
        let cut = pool.len() - keep;
        pool.drain(..cut);
    }
}

fn np_interp_scalar(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[xp.len() - 1] {
        return fp[fp.len() - 1];
    }
    for i in 1..xp.len() {
        if x <= xp[i] {
            let t = (x - xp[i - 1]) / (xp[i] - xp[i - 1]);
            return fp[i - 1] + t * (fp[i] - fp[i - 1]);
        }
    }
    fp[fp.len() - 1]
}

/// Per-field VITS servo measures (2T ratio and multiburst), pure over the
/// field plus the `mtf_2t_servo` switch, so stage 2 can run it on a helper
/// thread without borrowing the decoder.
pub(crate) fn stage2_measures(two_t_servo: bool, field: &Field) -> VitsMeasures {
    let two_t = if two_t_servo {
        crate::decode::metrics::measure_its_2t_ratio(field)
    } else {
        None
    };
    let multiburst = crate::decode::metrics::measure_vits_multiburst(field);
    VitsMeasures { two_t, multiburst }
}

impl super::Decoder {
    fn pal(&self) -> bool {
        self.spec.sys.pal
    }

    fn invalidate_cache(&mut self) {
        self.demod_cache.clear();
        self.demod_cache_order.clear();
        self.demod_cache_mtf = None;
        // Wait out any in-flight prefetch from the old video parameters
        // rather than detaching it; its results are discarded.
        self.join_pending_prefetch();
    }

    fn apply_video_params(&mut self) {
        self.filter_gen = self.filter_gen.wrapping_add(1);
        let s = Arc::make_mut(&mut self.spec);
        s.recompute_fvideo(self.calib.imtf_strength, self.calib.video_eq_auto.as_deref());
        self.invalidate_cache();
    }

    fn applied_eq_db(applied: &[(f64, f64)], freq: f64) -> f64 {
        if applied.is_empty() {
            return 0.0;
        }
        let top = (applied[applied.len() - 1].0 + 1.0e6).max(freq);
        let db = crate::spec::video_eq_db_scalar(applied, freq, top);
        db
    }

    fn servo_target(&mut self) -> f64 {
        let key = ((self.calib.imtf_strength * 1e6).round() / 1e6).to_bits();
        if let Some((k, eq, v)) = &self.calib.servo_target_cache {
            if *k == key && eq.as_deref() == self.calib.video_eq_auto.as_deref() {
                return *v;
            }
        }
        let gain = self.spec.inverse_mtf_2t_peak_gain(self.calib.imtf_strength)
            * self.spec.video_eq_2t_peak_gain(self.calib.video_eq_auto.as_deref());
        let target = if !(gain > 0.0) { 1.0 } else { 1.0 / gain };
        self.calib.servo_target_cache = Some((key, self.calib.video_eq_auto.clone(), target));
        target
    }

    fn mtf_servo_pooled(
        &mut self,
        samples: &[VitsSample],
        reference: ServoRef,
        clip: bool,
    ) -> (f64, f64) {
        let (target, gain) = match reference {
            ServoRef::Staircase => (0.0, self.calib.mtf_servo_gain),
            ServoRef::Current => (self.servo_target(), self.calib.mtf_servo_gain),
            ServoRef::TwoT => (self.servo_target(), MTF_2T_GAIN_PAL),
        };
        let mut par_true = Vec::new();
        let mut par_false = Vec::new();
        for s in samples {
            let e = s.level_used + (s.ratio - target) * gain;
            if s.parity {
                par_true.push(e);
            } else {
                par_false.push(e);
            }
        }
        let mut meds = Vec::new();
        if par_true.len() >= 3 {
            meds.push(crate::decode::metrics::median(par_true.clone()));
        }
        if par_false.len() >= 3 {
            meds.push(crate::decode::metrics::median(par_false.clone()));
        }
        if meds.is_empty() {
            let all: Vec<f64> = samples
                .iter()
                .map(|s| s.level_used + (s.ratio - target) * gain)
                .collect();
            meds.push(crate::decode::metrics::median(all));
        }
        let mut ests = Vec::new();
        ests.extend_from_slice(&par_true);
        ests.extend_from_slice(&par_false);
        let scatter = std_pop(&ests);
        let mut estimate = meds.iter().sum::<f64>() / meds.len() as f64;
        if clip {
            estimate = estimate.clamp(self.calib.mtf_servo_clip.0, self.calib.mtf_servo_clip.1);
        }
        (estimate, scatter)
    }

    fn mtf_servo_estimate(&mut self, field: &Field, m2t: Option<&(f64, usize)>) -> Option<f64> {
        if !self.calib.mtf_2t_servo {
            return None;
        }
        if !field.dspicture.is_empty() {
            if self.calib.mtf_servo_staircase {
                if let Some((slope, _treads, _line)) =
                    crate::decode::metrics::measure_staircase_linearity(field)
                {
                    let entry = VitsSample {
                        key: field.readloc,
                        level_used: field.mtf_level,
                        ratio: slope,
                        parity: field.is_first_field(),
                    };
                    pool_reading(
                        &mut self.calib.servo_samples,
                        field.readloc,
                        entry,
                        MTF_SERVO_KEEP,
                        |s| s.key,
                    );
                }
            }
            if let Some(&(ratio0, _)) = m2t {
                let mut ratio = ratio0;
                let key = ((field.decoded_imtf_strength * 1e6).round() / 1e6).to_bits();
                let cached = match &self.calib.two_t_gain_cache {
                    Some((k, eq, gi, ge))
                        if *k == key && eq.as_deref() == field.decoded_video_eq.as_deref() =>
                    {
                        Some((*gi, *ge))
                    }
                    _ => None,
                };
                let (g_inv, g_eq) = match cached {
                    Some(v) => v,
                    None => {
                        let gi = self
                            .spec
                            .inverse_mtf_2t_peak_gain(field.decoded_imtf_strength);
                        let ge = self
                            .spec
                            .video_eq_2t_peak_gain(field.decoded_video_eq.as_deref());
                        self.calib.two_t_gain_cache =
                            Some((key, field.decoded_video_eq.clone(), gi, ge));
                        (gi, ge)
                    }
                };
                ratio /= g_inv;
                ratio /= g_eq;
                let entry = VitsSample {
                    key: field.readloc,
                    level_used: field.mtf_level,
                    ratio,
                    parity: field.is_first_field(),
                };
                let pool = if self.calib.mtf_servo_staircase {
                    &mut self.calib.servo_samples_2t
                } else {
                    &mut self.calib.servo_samples
                };
                pool_reading(pool, field.readloc, entry, MTF_SERVO_KEEP, |s| s.key);
            }
        }
        let horizon = self.calib.servo_pos
            - MTF_SERVO_MAX_AGE_FIELDS * self.bytes_per_field;
        self.calib.servo_samples.retain(|s| s.key as f64 >= horizon);
        if self.calib.mtf_servo_staircase {
            self.calib.servo_samples_2t.retain(|s| s.key as f64 >= horizon);
            let samples = self.calib.servo_samples.clone();
            let pulse = self.calib.servo_samples_2t.clone();
            let chosen = self.mtf_servo_choose(
                &samples,
                &pulse,
                self.calib.mtf_servo_min_samples,
                MTF_SERVO_MIN_SAMPLES,
            )?;
            self.calib.servo_handed_over = chosen.1;
            self.calib.servo_engaged = true;
            return Some(chosen.0);
        }
        if self.calib.servo_samples.len() < self.calib.mtf_servo_min_samples {
            return None;
        }
        let samples = self.calib.servo_samples.clone();
        let (estimate, scatter) = self.mtf_servo_pooled(&samples, ServoRef::Current, true);
        if scatter > self.calib.mtf_servo_scatter {
            return None;
        }
        self.calib.servo_engaged = true;
        Some(estimate)
    }

    /// Port of 8.0 `_mtf_servo_choose`: the PAL staircase reference's level
    /// from its pool and the 2T pool it hands over to.
    fn mtf_servo_choose(
        &mut self,
        staircase: &[VitsSample],
        pulse: &[VitsSample],
        min_staircase: usize,
        min_pulse: usize,
    ) -> Option<(f64, bool)> {
        if staircase.len() < min_staircase {
            return None;
        }
        let (raw, scatter) = self.mtf_servo_pooled(staircase, ServoRef::Staircase, false);
        if scatter > self.calib.mtf_servo_scatter {
            return None;
        }
        let (lo, hi) = self.calib.mtf_servo_clip;
        let margin = if self.calib.servo_handed_over {
            MTF_LINEARITY_HANDBACK
        } else {
            0.0
        };
        if raw >= lo + margin && raw <= hi - margin {
            return Some((raw, false));
        }
        if pulse.len() >= min_pulse {
            let (level, spread) = self.mtf_servo_pooled(pulse, ServoRef::TwoT, true);
            if spread <= MTF_2T_SCATTER_PAL {
                return Some((level, true));
            }
        }
        Some((raw.clamp(lo, hi), self.calib.servo_handed_over))
    }

    fn check_luma_level(&mut self, field: &Field) {
        if !self.calib.luma_level_servo {
            return;
        }
        if let Some((level, _line)) = crate::decode::metrics::measure_its_white_level(field) {
            pool_reading(
                &mut self.calib.level_samples,
                field.readloc,
                (field.readloc, level),
                LEVEL_KEEP,
                |s| s.0,
            );
        }
        let horizon =
            self.calib.servo_pos - LEVEL_MAX_AGE_FIELDS * self.bytes_per_field;
        self.calib.level_samples.retain(|s| s.0 as f64 >= horizon);
        let need = if !self.calib.level_calibrated {
            3
        } else {
            LEVEL_MIN_SAMPLES
        };
        if self.calib.level_samples.len() < need {
            return;
        }
        let white = crate::decode::metrics::median(
            self.calib.level_samples.iter().map(|s| s.1).collect(),
        );
        let gain = (ITS_WHITE_NOMINAL_IRE / white)
            .clamp(1.0 - LEVEL_CLAMP, 1.0 + LEVEL_CLAMP);
        let current = self.calib.luma_level_gain;
        if (gain - current).abs() < LEVEL_DEADBAND {
            self.calib.level_calibrated = true;
            return;
        }
        if self.calib.level_calibrated && self.fields_written > 0 {
            if let Some(last) = self.calib.level_last_adopt {
                if self.calib.servo_pos - last
                    < LEVEL_MIN_ADOPT_FIELDS * self.bytes_per_field
                {
                    return;
                }
            }
            self.calib.level_last_adopt = Some(self.calib.servo_pos);
        }
        tracing::debug!(
            "VITS white level servo: white bar {:.2} IRE, luminance gain {:.4} → {:.4}",
            white,
            current,
            gain
        );
        self.calib.level_calibrated = true;
        self.calib.luma_level_gain = gain;
    }

    fn readout_measurement(&self) -> Option<(String, f64, f64, f64)> {
        let enough = |pool: &Vec<f64>| {
            pool.len() >= READOUT_SIDEBAND_MIN && 2 * pool.len() >= self.calib.tilt_ratios.len()
        };
        if enough(&self.calib.pilot_ratios) {
            let tip = self.levels.iretohz(self.levels.vsync_ire);
            let pilot = self.spec.sys.pilot_mhz * 1.0e6;
            let ratio = crate::decode::metrics::median(self.calib.pilot_ratios.clone());
            return Some((format!("pilot sidebands {:.3}", ratio), ratio, tip - pilot, tip + pilot));
        }
        if enough(&self.calib.sideband_ratios) {
            let fsc = self.spec.sys_fsc_mhz * 1.0e6;
            let ratio = crate::decode::metrics::median(self.calib.sideband_ratios.clone());
            return Some((
                format!("burst sidebands {:.3}", ratio),
                ratio,
                self.levels.ire0 - fsc,
                self.levels.ire0 + fsc,
            ));
        }
        let pool = if !self.calib.tilt_ratios.is_empty() {
            &self.calib.tilt_ratios
        } else {
            &self.bw_ratios
        };
        if pool.is_empty() {
            return None;
        }
        let ratio = crate::decode::metrics::median(pool.clone());
        Some((
            format!("carrier tilt {:.3}", ratio),
            ratio,
            self.levels.ire0,
            self.levels.iretohz(100.0),
        ))
    }

    fn readout_level_estimate(&self) -> Option<(f64, String)> {
        let (desc, ratio, f_lo, f_hi) = self.readout_measurement()?;
        let cutoff = self.spec.readout_cutoff_from_tilt(ratio, f_lo, f_hi);
        let estimate = if cutoff.is_none() {
            if ratio > 1.0 { READOUT_LEVEL_MAX } else { 0.0 }
        } else {
            (self.spec.readout_ref_cutoff_hz / cutoff.unwrap()).clamp(0.0, READOUT_LEVEL_MAX)
        };
        let source = format!(
            "{}, cutoff {:.2} MHz",
            desc,
            self.spec.readout_ref_cutoff_hz / estimate.max(1e-9) / 1.0e6
        );
        Some((estimate, source))
    }

    /// Port of `checkMTF`: true = no redo.
    pub(crate) fn check_mtf(&mut self, field: &Field, m2t: Option<&(f64, usize)>) -> bool {
        let estimate = self.mtf_servo_estimate(field, m2t);
        let mut servo_source = true;
        let mut source = if self.calib.mtf_servo_staircase {
            "staircase linearity servo".to_string()
        } else {
            "2T servo".to_string()
        };
        let mut deadband = self.calib.mtf_servo_deadband;
        let mut estimate = estimate;
        if estimate.is_none() && self.calib.servo_engaged && !self.calib.servo_samples.is_empty() {
            return true;
        }
        if estimate.is_none() && self.spec.mtf_readout {
            let measured = self.readout_level_estimate();
            if let Some((est, src)) = measured {
                estimate = Some(est);
                source = src;
            }
            if estimate.is_none() {
                return true;
            }
            servo_source = false;
            deadband = READOUT_LEVEL_DEADBAND;
        } else if estimate.is_none() {
            if self.bw_ratios.is_empty() {
                return true;
            }
            let mean = self.bw_ratios.iter().sum::<f64>() / self.bw_ratios.len() as f64;
            source = format!("b/w RF ratio {:.3}", mean);
            estimate = Some(((mean - 1.08) / 0.38).clamp(0.0, 1.0));
            servo_source = false;
            deadband = 0.05;
        }
        let estimate = estimate.unwrap();
        if (estimate - self.mtf_level).abs() < deadband {
            return true;
        }
        if servo_source && self.fields_written > 0 {
            if let Some(last) = self.calib.servo_last_adopt {
                if self.calib.servo_pos - last
                    < MTF_SERVO_MIN_ADOPT_FIELDS * self.bytes_per_field
                {
                    return true;
                }
            }
            self.calib.servo_last_adopt = Some(self.calib.servo_pos);
        }
        tracing::debug!("MTF level {:.3} → {:.3} ({})", self.mtf_level, estimate, source);
        let delta = estimate - self.mtf_level;
        self.mtf_level = estimate;
        self.invalidate_cache();
        if let Some(fb) = self.calib.imtf_flat_band {
            let shifted = fb + self.calib.mtf_deemp_feedforward * delta;
            if shifted < fb {
                self.calib.imtf_flat_band = Some(shifted.max(fb.min(0.0)));
            }
        }
        if self.calib.auto_deemp && self.calib.deemp_calibrated {
            let current = self.calib.imtf_strength;
            let s = (current + self.calib.mtf_deemp_feedforward * delta)
                .clamp(current.min(0.0), self.calib.imtf_strength_limit);
            self.calib.imtf_strength = s;
            self.apply_video_params();
            self.calib.deemp_burst_samples.clear();
            self.calib.deemp_burst_offset = None;
        }
        false
    }

    fn veq_estimate(&mut self, field: &Field, mb: Option<&(Vec<(f64, f64)>, usize)>) -> Option<Vec<(f64, f64)>> {
        let applied = field.decoded_video_eq.clone().unwrap_or_default();
        if let Some((packets, _)) = mb {
            if let Some(r) = packets.iter().find(|p| (0.75e6..=1.45e6).contains(&p.0)) {
                let mut devs: Vec<(f64, f64)> = Vec::new();
                for &(f, a) in packets {
                    if f < 0.7e6 {
                        continue;
                    }
                    let fkey = (f / 2.5e5).round_ties_even() * 2.5e5;
                    let dev = 20.0 * (a / r.1).log10();
                    if let Some(e) = devs.iter_mut().find(|e| e.0 == fkey) {
                        e.1 = dev;
                    } else {
                        devs.push((fkey, dev));
                    }
                }
                if !devs.is_empty() {
                    let entry = VeqSample {
                        key: field.readloc,
                        applied: applied.clone(),
                        devs,
                        strength: field.decoded_imtf_strength,
                    };
                    pool_reading(
                        &mut self.calib.veq_samples,
                        field.readloc,
                        entry,
                        VEQ_KEEP,
                        |s| s.key,
                    );
                }
            }
        }
        let horizon = self.calib.servo_pos - VEQ_MAX_AGE_FIELDS * self.bytes_per_field;
        self.calib.veq_samples.retain(|s| s.key as f64 >= horizon);
        let need = if !self.calib.veq_calibrated { 3 } else { VEQ_MIN_SAMPLES };
        if self.calib.veq_samples.len() < need {
            return None;
        }
        let strength_now = self.calib.imtf_strength;
        let mut by_key: Vec<(f64, Vec<f64>)> = Vec::new();
        for s in &self.calib.veq_samples {
            for &(fkey, dev) in &s.devs {
                if fkey > self.calib.veq_max_freq {
                    continue;
                }
                let est = Self::applied_eq_db(&s.applied, fkey) - dev
                    + (s.strength - strength_now) * self.spec.inverse_mtf_log_db(fkey);
                if let Some(e) = by_key.iter_mut().find(|e| e.0 == fkey) {
                    e.1.push(est);
                } else {
                    by_key.push((fkey, vec![est]));
                }
            }
        }
        by_key.sort_by(|a, b| a.0.total_cmp(&b.0));
        let half = self.calib.veq_samples.len() / 2;
        let mut anchors = Vec::new();
        for (fkey, ests) in by_key {
            if ests.len() <= half {
                continue;
            }
            if std_pop(&ests) > 0.8 {
                return None;
            }
            let db = crate::decode::metrics::median(ests)
                .clamp(-VEQ_CLAMP_DB, VEQ_CLAMP_DB);
            anchors.push((fkey, (db * 100.0).round_ties_even() / 100.0));
        }
        if anchors.is_empty() {
            None
        } else {
            Some(anchors)
        }
    }

    fn imtf_strength_for_flat_band(&self, first: bool) -> Option<f64> {
        let (low, high) = if self.pal() { (3.75e6, 5.25e6) } else { (2.9e6, 4.3e6) };
        let fsc = self.spec.sys_fsc_mhz * 1.0e6;
        let fsc_per_unit = self.spec.inverse_mtf_log_db(fsc);
        if fsc_per_unit <= 0.0 {
            return None;
        }
        let mut pooled = Vec::new();
        for s in &self.calib.veq_samples {
            let mut bare: Vec<(f64, f64)> = Vec::new();
            for &(fkey, dev) in &s.devs {
                if !(low..=high).contains(&fkey) {
                    continue;
                }
                bare.push((
                    fkey,
                    dev - Self::applied_eq_db(&s.applied, fkey)
                        - s.strength * self.spec.inverse_mtf_log_db(fkey),
                ));
            }
            if bare.is_empty() {
                continue;
            }
            bare.sort_by(|a, b| a.0.total_cmp(&b.0));
            let xs: Vec<f64> = bare.iter().map(|p| p.0).collect();
            let ys: Vec<f64> = bare.iter().map(|p| p.1).collect();
            let at_fsc = np_interp_scalar(fsc, &xs, &ys);
            pooled.push(-at_fsc / fsc_per_unit);
        }
        if pooled.len() < if first { 3 } else { VEQ_MIN_SAMPLES } {
            return None;
        }
        Some(crate::decode::metrics::median(pooled))
    }

    fn imtf_ceiling_binds(&self, wanted: f64, ceiling: f64) -> bool {
        if wanted <= ceiling {
            return false;
        }
        let per_unit = self.spec.inverse_mtf_log_db(self.spec.sys_fsc_mhz * 1.0e6);
        let engage = if self.pal() { IMTF_CEILING_ENGAGE_DB_PAL } else { IMTF_CEILING_ENGAGE_DB_NTSC };
        per_unit <= 0.0 || (wanted - ceiling) * per_unit > engage
    }

    fn imtf_cut_engaged(&self, flat: f64) -> bool {
        let per_unit = self.spec.inverse_mtf_log_db(self.spec.sys_fsc_mhz * 1.0e6);
        if per_unit <= 0.0 {
            return false;
        }
        -flat * per_unit >= IMTF_CUT_ENGAGE_DB
    }

    fn imtf_ceiling(&self) -> Option<f64> {
        let flat = self.calib.imtf_flat_band?;
        if flat < 0.0 && !self.imtf_cut_engaged(flat) {
            return Some(0.0);
        }
        Some(flat.max(-self.calib.imtf_strength_limit))
    }

    fn apply_imtf_ceiling(&mut self) -> bool {
        if !self.calib.auto_chroma {
            return false;
        }
        let ceiling = match self.imtf_ceiling() {
            Some(c) => c,
            None => return false,
        };
        let current = self.calib.imtf_strength;
        if !self.imtf_ceiling_binds(current, ceiling) {
            return false;
        }
        tracing::debug!(
            "Auto inverse-MTF chroma: inverse_mtf_strength {:.3} → {:.3}, capped by the multiburst chroma band",
            current,
            ceiling
        );
        self.calib.imtf_strength = ceiling;
        self.calib.deemp_burst_samples.clear();
        self.calib.deemp_burst_offset = None;
        true
    }

    fn publish_imtf_flat_band(&mut self, first: bool) -> bool {
        let flat_band = match self.imtf_strength_for_flat_band(first) {
            Some(f) => f,
            None => return false,
        };
        if let Some(old) = self.calib.imtf_flat_band {
            if (flat_band - old).abs() < self.calib.imtf_strength_deadband {
                return false;
            }
        }
        if self.fields_written > 0 {
            if let Some(last) = self.calib.imtf_flat_band_last_publish {
                if self.calib.servo_pos - last
                    < VEQ_MIN_ADOPT_FIELDS * self.bytes_per_field
                {
                    return false;
                }
            }
        }
        self.calib.imtf_flat_band_last_publish = Some(self.calib.servo_pos);
        self.calib.imtf_flat_band = Some(flat_band);
        let moved = self.apply_imtf_ceiling();
        if moved {
            self.apply_video_params();
        }
        moved
    }

    /// Port of `checkVideoEQ`: true = no redo.
    pub(crate) fn check_video_eq(&mut self, field: &Field, mb: Option<&(Vec<(f64, f64)>, usize)>) -> bool {
        let anchors = self.veq_estimate(field, mb);
        self.calib.veq_held = false;
        let anchors = match anchors {
            Some(a) => a,
            None => return true,
        };
        let ceiling_moved = self.publish_imtf_flat_band(!self.calib.veq_calibrated);
        // 8.0: a ceiling that moved inverse_mtf_strength is a filter change,
        // adopted from the next field on once fields are being written.
        if ceiling_moved && self.fields_written > 0 {
            self.adopt_from_next_field();
        }
        let current = self.calib.video_eq_auto.clone().unwrap_or_default();
        let mut keys: Vec<f64> = current.iter().map(|p| p.0).collect();
        for &(f, _) in &anchors {
            if !keys.iter().any(|&k| k == f) {
                keys.push(f);
            }
        }
        let get = |v: &[(f64, f64)], k: f64| v.iter().find(|p| p.0 == k).map(|p| p.1).unwrap_or(0.0);
        let mut delta = 0.0f64;
        for k in keys {
            delta = delta.max((get(&anchors, k) - get(&current, k)).abs());
        }
        if delta < VEQ_DEADBAND_DB {
            self.calib.veq_held = true;
            return true;
        }
        let first = !self.calib.veq_calibrated;
        if !first && self.fields_written > 0 {
            if let Some(last) = self.calib.veq_last_adopt {
                if self.calib.servo_pos - last < VEQ_MIN_ADOPT_FIELDS * self.bytes_per_field {
                    return true;
                }
            }
            self.calib.veq_last_adopt = Some(self.calib.servo_pos);
        }
        tracing::debug!(
            "Video EQ (VITS multiburst): {}",
            anchors
                .iter()
                .map(|(f, db)| format!("{:.2}MHz:{:+.2}dB", f / 1.0e6, db))
                .collect::<Vec<_>>()
                .join("  ")
        );
        self.calib.veq_calibrated = true;
        self.calib.video_eq_auto = Some(anchors);
        self.apply_imtf_ceiling();
        self.apply_video_params();
        if !first {
            // 8.0: the dead-band-sized trim applies from the next field on.
            self.adopt_from_next_field();
        }
        !first
    }

    fn deemp_calibrate(&mut self) -> bool {
        let expected = if self.pal() { 150.0 / 7.0 } else { 20.0 };
        let measured = crate::decode::metrics::median(self.calib.deemp_burst_samples.clone());
        let log_base = self.spec.inverse_mtf_log_at_fsc();
        let current = self.calib.imtf_strength;
        let first = !self.calib.deemp_calibrated;
        self.calib.deemp_calibrated = true;
        if !measured.is_finite() || measured <= 0.0 || log_base <= 0.0 {
            return false;
        }
        let mut estimate = (current + (expected / measured).ln() / log_base)
            .clamp(0.0, self.calib.imtf_strength_limit);
        let ceiling = self.imtf_ceiling();
        if let Some(c) = ceiling {
            if self.imtf_ceiling_binds(estimate, c) {
                estimate = c;
            }
        }
        if first {
            if estimate.abs() < self.calib.imtf_strength_engage {
                return false;
            }
        } else if self.calib.deemp_burst_samples.len() < 3
            || (estimate - current).abs() < self.calib.imtf_strength_deadband
        {
            return false;
        }
        let capped = match ceiling {
            Some(c) if estimate == c => {
                format!(", capped at {:.3} by the multiburst chroma band", c)
            }
            _ => String::new(),
        };
        tracing::debug!(
            "Auto inverse-MTF chroma: burst {:.1} IRE (expected {:.1}), inverse_mtf_strength {:.3} → {:.3}{}",
            measured,
            expected,
            current,
            estimate,
            capped
        );
        self.calib.imtf_strength = estimate;
        self.apply_video_params();
        self.calib.deemp_burst_samples.clear();
        self.calib.deemp_burst_offset = None;
        if !first {
            // 8.0: a dead-band tracking trim applies from the next field on.
            self.adopt_from_next_field();
        }
        first
    }

    /// Port of `checkAutoDeemp`: true = no adjustment.
    fn check_auto_deemp(&mut self, field: &Field) -> bool {
        if !self.calib.auto_deemp {
            return true;
        }
        if !field.burstmedian.is_finite() || field.burstmedian <= 5.0 {
            return true;
        }
        if field.decoded_imtf_strength != self.calib.imtf_strength {
            return true;
        }
        if self.calib.deemp_burst_offset == Some(self.calib.servo_pos)
            && !self.calib.deemp_burst_samples.is_empty()
        {
            let last = self.calib.deemp_burst_samples.len() - 1;
            self.calib.deemp_burst_samples[last] = field.burstmedian;
        } else {
            self.calib.deemp_burst_samples.push(field.burstmedian);
            self.calib.deemp_burst_offset = Some(self.calib.servo_pos);
        }
        if self.calib.deemp_burst_samples.len() > 30 {
            let cut = self.calib.deemp_burst_samples.len() - 30;
            self.calib.deemp_burst_samples.drain(..cut);
        }
        if self.calib.deemp_burst_samples.len() < 3 {
            return true;
        }
        !self.deemp_calibrate()
    }

    /// Port of `_adjust_agc` (returns true when levels changed).
    pub(crate) fn adjust_agc(&mut self, field: &Field) -> bool {
        if !(self.spec.use_agc && field.is_first_field() && field.sync_confidence > 80) {
            return false;
        }
        let (sync_hz, ire0_hz, ire100_hz) = crate::decode::field::detect_levels(field);
        let sync_ire_diff = (self.levels.hztoire(sync_hz) - self.levels.vsync_ire).abs();
        let ire0_diff = self.levels.hztoire(ire0_hz).abs();
        let acceptable = if self.fields_written > 0 { 2.0 } else { 0.5 };
        if ire0_diff.max(sync_ire_diff) > acceptable {
            let hz_ire = (ire100_hz - ire0_hz) / 100.0;
            let vsync_ire = (sync_hz - ire0_hz) / hz_ire;
            if vsync_ire > -20.0 {
                let vsync_ire_rounded = (vsync_ire * 100.0).round_ties_even() / 100.0;
                tracing::warn!(
                    "At field #{}, Auto-level detection malfunction (vsync IRE computed at {:?}, nominal ~= -40), possible disk skipping",
                    self.fieldinfo.len(),
                    vsync_ire_rounded
                );
            } else {
                self.levels.ire0 = ire0_hz;
                self.levels.hz_ire = hz_ire;
                self.levels.vsync_ire = vsync_ire;
                self.levels.prec = crate::spec::LEVELS_F64;
                return true;
            }
        }
        false
    }

    fn push_ratio(pool: &mut Vec<f64>, v: Option<f64>, keep: usize) {
        if let Some(x) = v {
            pool.push(x);
            if pool.len() > keep {
                let cut = pool.len() - keep;
                pool.drain(..cut);
            }
        }
    }

    pub(crate) fn calibrate_field(
        &mut self,
        field: &Field,
        metrics: &VitsOutcome,
        measures: &VitsMeasures,
        redos: u32,
    ) -> bool {
        let keep = if self.is_clv { 900 } else { 30 };
        self.calib.last_spec_hard_reset = false;
        if redos == 0 {
            Self::push_ratio(&mut self.bw_ratios, metrics.black_to_white_rf_ratio, keep);
            Self::push_ratio(&mut self.calib.tilt_ratios, metrics.carrier_tilt_ratio, keep);
            Self::push_ratio(&mut self.calib.sideband_ratios, metrics.burst_sideband_ratio, keep);
            Self::push_ratio(&mut self.calib.pilot_ratios, metrics.pilot_sideband_ratio, keep);
        }
        let agc_adjusted = self.adjust_agc(field);
        // 8.0 `calibrate`: `_agc_adjusted_last` drives the redo path's worker
        // respawn (and its INFO record).
        self.calib.agc_adjusted_last = agc_adjusted;
        if agc_adjusted {
            self.calib.deemp_burst_samples.clear();
            self.calib.deemp_burst_offset = None;
            self.calib.veq_samples.clear();
            self.calib.dg_samples.clear();
        }
        let redo = !self.check_mtf(field, measures.two_t.as_ref());
        if redo {
            self.calib.deemp_burst_samples.clear();
            self.calib.deemp_burst_offset = None;
            self.calib.veq_samples.clear();
            self.calib.dg_samples.clear();
        }
        let mut veq_redo = false;
        if !agc_adjusted && !redo {
            veq_redo = !self.check_video_eq(field, measures.multiburst.as_ref());
        }
        let mut deemp_adjusted = false;
        if !agc_adjusted && !redo && !veq_redo {
            deemp_adjusted = !self.check_auto_deemp(field);
        }
        let changed = agc_adjusted || redo || veq_redo || deemp_adjusted;
        if agc_adjusted || deemp_adjusted {
            self.calib.last_spec_hard_reset = true;
        }
        if changed {
            // Pooled staircase readings span different channels once a
            // parameter moves; mirror 8.0 calibrate_field's clear and only
            // update chroma DG / luma level on an unchanged committed field.
            self.calib.dg_samples.clear();
            self.calib.level_samples.clear();
        } else {
            self.check_chroma_dg(field);
            self.check_luma_level(field);
        }
        changed
    }

    fn check_chroma_dg(&mut self, field: &Field) {
        if !self.calib.chroma_dg_servo {
            return;
        }
        if let Some((slope, phase, _line)) = crate::decode::metrics::measure_vits_dg_staircase(field) {
            pool_reading(
                &mut self.calib.dg_samples,
                field.readloc,
                (field.readloc, slope, phase),
                24,
                |s| s.0,
            );
        }
        let horizon = self.calib.servo_pos - 240.0 * self.bytes_per_field;
        self.calib.dg_samples.retain(|s| s.0 as f64 >= horizon);
        let need = if !self.calib.dg_calibrated { 3 } else { 6 };
        if self.calib.dg_samples.len() < need {
            return;
        }
        let pal = self.pal();
        let estimate = crate::decode::metrics::median(
            self.calib.dg_samples.iter().map(|s| s.1).collect(),
        )
        .clamp(-0.004, 0.008);
        let current = self.calib.chroma_dg_slope;
        let slope_threshold = if current == 0.0 {
            if pal { 0.0015 } else { 0.0010 }
        } else if pal {
            0.0010
        } else {
            0.0008
        };
        let estimate = if estimate.abs() < slope_threshold { 0.0 } else { estimate };
        let current_phase = self.calib.chroma_dg_phase;
        let phase = if self.calib.dg_samples.len() >= 16 {
            let ph = crate::decode::metrics::median(
                self.calib.dg_samples.iter().map(|s| s.2).collect(),
            )
            .clamp(-0.15, 0.15);
            let threshold = if current_phase == 0.0 { 0.035 } else { 0.02 };
            if ph.abs() < threshold { 0.0 } else { ph }
        } else {
            current_phase
        };
        if (estimate - current).abs() < DG_SLOPE_DEADBAND
            && (phase - current_phase).abs() < DG_PHASE_DEADBAND
        {
            self.calib.dg_calibrated = true;
            return;
        }
        if self.calib.dg_calibrated && self.fields_written > 0 {
            let engaging = current_phase == 0.0 && phase != 0.0;
            if !engaging {
                if let Some(last) = self.calib.dg_last_adopt {
                    if self.calib.servo_pos - last < 100.0 * self.bytes_per_field {
                        return;
                    }
                }
            }
            self.calib.dg_last_adopt = Some(self.calib.servo_pos);
        }
        self.calib.dg_calibrated = true;
        let gain_100 =
            (1.0 + estimate * CHROMA_DG_ANCHOR_IRE) / (1.0 + estimate * 100.0);
        tracing::debug!(
            "Chroma DG servo: slope {:+.5} → {:+.5} per IRE, phase {:+.4} → {:+.4} deg per IRE (chroma at 100 IRE scaled by {:.3}, rotated by {:+.1} deg)",
            current,
            estimate,
            current_phase,
            phase,
            gain_100,
            -phase * 100.0
        );
        self.calib.chroma_dg_slope = estimate;
        self.calib.chroma_dg_phase = phase;
    }

    fn mtf_servo_settled(&mut self) -> bool {
        if !self.calib.mtf_2t_servo || self.calib.servo_samples.is_empty() {
            return true;
        }
        if self.calib.servo_samples.len() < self.calib.mtf_servo_min_samples {
            return false;
        }
        if self.calib.mtf_servo_staircase {
            let samples = self.calib.servo_samples.clone();
            let pulse = self.calib.servo_samples_2t.clone();
            if self
                .mtf_servo_choose(
                    &samples,
                    &pulse,
                    self.calib.mtf_servo_min_samples,
                    MTF_SERVO_MIN_SAMPLES,
                )
                .is_none()
            {
                return true;
            }
            let here: Vec<VitsSample> = self
                .calib
                .servo_samples
                .iter()
                .filter(|s| s.level_used == self.mtf_level)
                .cloned()
                .collect();
            let here_2t: Vec<VitsSample> = self
                .calib
                .servo_samples_2t
                .iter()
                .filter(|s| s.level_used == self.mtf_level)
                .cloned()
                .collect();
            let chosen = self.mtf_servo_choose(
                &here,
                &here_2t,
                MTF_SERVO_SETTLE_SAMPLES,
                MTF_SERVO_SETTLE_SAMPLES,
            );
            return chosen.is_some_and(|(e, _)| {
                (e - self.mtf_level).abs() < self.calib.mtf_servo_deadband
            });
        }
        let samples = self.calib.servo_samples.clone();
        let (_, scatter) = self.mtf_servo_pooled(&samples, ServoRef::Current, true);
        if scatter > self.calib.mtf_servo_scatter {
            return true;
        }
        let here: Vec<VitsSample> = self
            .calib
            .servo_samples
            .iter()
            .filter(|s| s.level_used == self.mtf_level)
            .cloned()
            .collect();
        if here.len() < MTF_SERVO_SETTLE_SAMPLES {
            return false;
        }
        let (estimate, _) = self.mtf_servo_pooled(&here, ServoRef::Current, true);
        (estimate - self.mtf_level).abs() < self.calib.mtf_servo_deadband
    }

    /// Port of `_calibration_warmup`. Runs from `entry`.
    /// Returns (changed, next_pos) or NeedData/Eof via enum.
    pub(crate) fn warmup_field_step(
        &mut self,
        field: &mut Field,
        metrics: &VitsOutcome,
        measures: &VitsMeasures,
        stable: &mut usize,
        seen: &mut usize,
        bw_keep: usize,
        agc_moved: &mut bool,
    ) -> bool {
        let keep = if self.is_clv { 900 } else { 30 };
        Self::push_ratio(&mut self.bw_ratios, metrics.black_to_white_rf_ratio, keep);
        Self::push_ratio(&mut self.calib.tilt_ratios, metrics.carrier_tilt_ratio, keep);
        Self::push_ratio(&mut self.calib.sideband_ratios, metrics.burst_sideband_ratio, keep);
        Self::push_ratio(&mut self.calib.pilot_ratios, metrics.pilot_sideband_ratio, keep);
        let mut moved = !self.check_mtf(field, measures.two_t.as_ref());
        if moved && self.calib.veq_calibrated {
            self.calib.veq_calibrated = false;
        }
        if self.adjust_agc(field) {
            moved = true;
            *agc_moved = true;
        }
        if !moved {
            moved = !self.check_video_eq(field, measures.multiburst.as_ref());
        }
        if !moved {
            self.check_chroma_dg(field);
        }
        if moved {
            self.calib.deemp_burst_samples.clear();
            self.calib.veq_samples.clear();
            self.calib.veq_held = false;
            self.calib.dg_samples.clear();
        } else if field.burstmedian.is_finite() && field.burstmedian > 5.0 {
            self.calib.deemp_burst_samples.push(field.burstmedian);
            if self.calib.deemp_burst_samples.len() > 30 {
                let cut = self.calib.deemp_burst_samples.len() - 30;
                self.calib.deemp_burst_samples.drain(..cut);
            }
        }
        if self.calib.deemp_burst_samples.len() >= 3 {
            if self.deemp_calibrate() {
                moved = true;
            }
        }
        *stable = if moved { 0 } else { *stable + 1 };
        *seen += 1;
        let _ = bw_keep;
        moved
    }

    pub(crate) fn warmup_should_stop(&mut self, stable: usize, seen: usize) -> bool {
        let full_pass = self.calib.warmup_min_fields > 0;
        let stable_needed = if full_pass { WARMUP_STABLE_FIELDS } else { 2 };
        self.calib.deemp_calibrated
            && stable >= stable_needed
            && seen >= self.calib.warmup_min_fields
            && (self.calib.veq_calibrated
                || self.calib.veq_held
                || self.calib.veq_samples.is_empty())
            && self.mtf_servo_settled()
            && (!self.calib.chroma_dg_servo
                || self.calib.dg_samples.is_empty()
                || (self.calib.dg_calibrated
                    && (!full_pass
                        || self.calib.dg_samples.len() >= DG_PHASE_MIN_SAMPLES
                        || seen >= WARMUP_DG_PHASE_FIELDS)))
    }

    pub(crate) fn finish_warmup(&mut self) {
        if !self.calib.deemp_calibrated && !self.calib.deemp_burst_samples.is_empty() {
            self.deemp_calibrate();
        }
        self.calib.warmup_done = true;
    }
}
