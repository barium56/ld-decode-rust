//! CVBS 4fsc output (port of `lddecode/cvbs.py` and the CVBS-only parts of
//! `field.py` / `decoder.py`).
//!
//! `CvbsWriter` assembles decoded field pairs into the spec's frame lattice:
//! NTSC takes the decoder's line-locked rows as they are (whole-sample origin
//! shift measured on the first frame), PAL resamples both fields from the
//! demodulated stream onto the 625-line frame lattice under the burst lock.
//! The writer owns `<out>.cvbs`, the optional `<out>_audio_0.wav` (48 kHz
//! 24-bit stereo, trimmed/zero-padded to the normative per-frame count) and
//! `<out>.efm`; the CLI writes the SQLite `.meta` / `.dropouts.meta` /
//! `.efm.meta` sidecars from the summary `close` returns.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError};
use std::sync::Arc;

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::decode::chroma_dg;
use crate::optimized::{scale_spline, sinc_lut, PPoly};
use crate::request::CvbsEncoding;
use crate::spec::CalibLevels;
use crate::FieldInfoEntry;

pub const PAL_FRAME_SAMPLES: usize = 709379;
pub const NTSC_FRAME_SAMPLES: usize = 477750;
const PAL_FRAME_LINES: f64 = 625.0;
const NTSC_SAMPLES_PER_LINE: usize = 910;

const CVBS_CLAMP_LO10: f64 = 4.0;
const CVBS_CLAMP_HI10: f64 = 1019.0;
const CVBS_U10_CONTAINER_MAX: f64 = 32767.0;

const PAL_LOCK_TARGET: f64 = 45.0;
const NTSC_LOCK_TARGET: f64 = 147.25;
const LOCK_TOL: f64 = 3.0;
const PAL_LOCK_GAIN: f64 = 0.75;

const AUDIO_RATE: u32 = 48000;
const AUDIO_BITS: u16 = 24;
const AUDIO_BYTES_PER_SAMPLE: usize = 2 * (AUDIO_BITS as usize / 8);
const WAV_HEADER_LEN: usize = 44;

const SIDECAR_SUFFIXES: [&str; 4] = [".dropouts.meta", ".efm", ".efm.meta", "_audio_0.wav"];

/// Per-field snapshot of everything the CVBS writer reads from the field
/// and the decoder parameters at commit time (`field_output_view` in 8.0).
#[derive(Clone)]
pub struct CvbsField {
    pub(crate) picture: Arc<Vec<u16>>,
    pub(crate) demod: Option<Arc<Vec<f32>>>,
    pub(crate) ppoly: Option<Arc<PPoly>>,
    pub(crate) inlinelen: usize,
    pub(crate) lineoffset: usize,
    pub(crate) is_first_field: bool,
    pub(crate) out_scale: f64,
    pub(crate) wow_smoothing: f32,
    pub(crate) levels: CalibLevels,
    pub(crate) output_zero: f64,
    pub(crate) outfreq: f64,
    pub(crate) pal: bool,
    pub(crate) dg_slope: f64,
    pub(crate) dg_phase: f64,
    pub(crate) luma_gain: f64,
}

impl CvbsField {
    /// `_pair_cvbs_view`: a frame's first field reads the second field's
    /// parameter snapshot when the writer resamples the pair.
    fn adopt_params(&mut self, second: &CvbsField) {
        self.levels = second.levels.clone();
        self.dg_slope = second.dg_slope;
        self.dg_phase = second.dg_phase;
        self.luma_gain = second.luma_gain;
    }

    fn correction_active(&self) -> bool {
        self.dg_slope != 0.0 || self.dg_phase != 0.0 || self.luma_gain != 1.0
    }

    /// Scalar `Field.hz_to_output` (the decoder's 16-bit output domain).
    fn hz_to_output_scalar(&self, input: f64) -> f64 {
        let mut reduced = (input - self.levels.ire0) / self.levels.hz_ire;
        reduced -= self.levels.vsync_ire;
        (((reduced * self.out_scale) + self.output_zero).clamp(0.0, 65535.0) + 0.5) as u16 as f64
    }

    /// `Field.hz_to_output` on an array (numba fastmath form, matching the
    /// TBC downscale path).
    fn hz_to_output_array(&self, input: &[f32]) -> Vec<u16> {
        let recip = 1.0 / self.levels.hz_ire;
        let base = (-self.levels.vsync_ire).mul_add(self.out_scale, self.output_zero + 0.5);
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

    /// `FieldPAL.downscale_cvbs`: resample this field onto its portion of the
    /// PAL 4fsc frame lattice under `phase_shift` lattice samples.
    fn downscale_cvbs(&self, phase_shift: f64) -> Vec<u16> {
        let n_a = (PAL_FRAME_SAMPLES + 1) / 2; // 354690
        let step = PAL_FRAME_LINES / PAL_FRAME_SAMPLES as f64;
        let n = if self.is_first_field {
            n_a
        } else {
            PAL_FRAME_SAMPLES - n_a
        };
        let mut t_lines = Vec::with_capacity(n);
        if self.is_first_field {
            for i in 0..n {
                t_lines.push(i as f64 * step);
            }
        } else {
            for i in 0..n {
                t_lines.push((i as f64 + n_a as f64) * step - 313.0);
            }
        }
        if phase_shift != 0.0 {
            let ps = phase_shift * step;
            for v in t_lines.iter_mut() {
                *v += ps;
            }
        }
        let loff = (self.lineoffset + 1) as f64;
        let inlinelen = self.inlinelen as f64;
        let pos: Vec<f64> = t_lines.iter().map(|&t| (t + loff) * inlinelen).collect();

        let demod = self
            .demod
            .as_ref()
            .expect("PAL CVBS downscale needs the field demod");
        let pp = self
            .ppoly
            .as_ref()
            .expect("PAL CVBS downscale needs the wow spline");

        let mut out = vec![0.0f32; pos.len()];
        scale_spline(
            demod,
            &mut out,
            0,
            &pos,
            pp,
            sinc_lut(),
            PAL_FRAME_SAMPLES as f64 / PAL_FRAME_LINES,
            self.wow_smoothing,
            15.0,
        );

        if self.correction_active() {
            let ire: Vec<f64> = out
                .iter()
                .map(|&v| (f64::from(v) - self.levels.ire0) / self.levels.hz_ire)
                .collect();
            let corrected = chroma_dg::correct_chroma_vs_luma(
                &ire,
                self.outfreq,
                self.dg_slope,
                self.dg_phase,
                self.luma_gain,
            );
            for (slot, &v) in out.iter_mut().zip(corrected.iter()) {
                *slot = (v * self.levels.hz_ire + self.levels.ire0) as f32;
            }
        }

        self.hz_to_output_array(&out)
    }

    /// `CVBSWriter._to_spec_levels`: remap the decoder's 16-bit output onto
    /// the spec's blanking and 100 IRE anchors (10-bit * 64 working domain).
    fn to_spec_levels(&self, x: &[u16]) -> Vec<f64> {
        let (blank16, white16) = if self.pal {
            (256.0 * 64.0, 844.0 * 64.0)
        } else {
            (240.0 * 64.0, 800.0 * 64.0)
        };
        let blank_dec = self.hz_to_output_scalar(self.levels.ire0);
        let white_dec = self.hz_to_output_scalar(self.levels.iretohz(100.0));
        let gain = (white16 - blank16) / (white_dec - blank_dec);
        x.iter()
            .map(|&v| (v as f64 - blank_dec) * gain + blank16)
            .collect()
    }
}

/// Pair of components for numpy complex128 arithmetic.
#[derive(Clone, Copy)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    /// numpy's SIMD complex multiply (`simd_cmul_f64`): one cross product
    /// is fused into the other by FMA (`muladdsub`).
    fn mul(self, o: C64) -> C64 {
        C64 {
            re: self.re.mul_add(o.re, -(self.im * o.im)),
            im: self.re.mul_add(o.im, self.im * o.re),
        }
    }
    /// `np.abs(complex128)` (numpy's scaled `m * sqrt(fma(q, q, 1))`).
    fn abs(self) -> f64 {
        crate::spec::np_abs(rustfft::num_complex::Complex64::new(self.re, self.im))
    }
}

/// numpy's `pairwise_sum_DOUBLE` (single owner:
/// `decode::vits::pairwise_sum_f64`).
fn pairwise_sum(a: &[f64]) -> f64 {
    crate::decode::pairwise_sum_f64(a)
}

/// numpy's `CDOUBLE_pairwise_sum` (single owner:
/// `spec::np_pairwise_sum_complex`).
fn pairwise_sum_complex(a: &[(f64, f64)]) -> C64 {
    let v: Vec<rustfft::num_complex::Complex64> = a
        .iter()
        .map(|&(re, im)| rustfft::num_complex::Complex64::new(re, im))
        .collect();
    let s = crate::spec::np_pairwise_sum_complex(&v);
    C64 { re: s.re, im: s.im }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    let mid = n / 2;
    if n % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// numpy percentile with the linear method for q=5 (numpy 2.x `_lerp`).
fn percentile5(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let idx = (5.0 / 100.0) * (n - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let t = idx - lo as f64;
    let a = sorted[lo];
    let b = sorted[hi];
    if t >= 0.5 {
        b - (b - a) * (1.0 - t)
    } else {
        a + (b - a) * t
    }
}

/// Python's `%` for floats (result takes the sign of the divisor).
fn py_mod(a: f64, b: f64) -> f64 {
    a.rem_euclid(b)
}

/// `np.mean((seg - mean(seg)) * exp(-0.5j*pi*n))` over the segment whose
/// first sample index is `n_start`.
fn mean_complex_rotated(seg: &[f64], n_start: usize) -> C64 {
    let n = seg.len() as f64;
    let mean = pairwise_sum(seg) / n;
    let pairs: Vec<(f64, f64)> = seg
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let d = v - mean;
            let ang = -0.5 * std::f64::consts::PI * (n_start + i) as f64;
            (d * crate::spec::numpy_cos(ang), d * crate::spec::numpy_sin(ang))
        })
        .collect();
    let s = pairwise_sum_complex(&pairs);
    // numpy's complex mean multiplies the sum by the reciprocal count.
    let recip = 1.0 / n;
    C64 { re: s.re * recip, im: s.im * recip }
}

/// `parse_build_version` from cvbs.py: the `(git_branch, git_commit)` a
/// decoder version string records.
pub fn parse_build_version(version: &str) -> (Option<String>, Option<String>) {
    let trimmed = version.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    let mut rest = trimmed.to_string();
    let mut branch: Option<String> = None;
    if let Some(idx) = rest.find(':') {
        let b = rest[..idx].to_string();
        rest = rest[idx + 1..].to_string();
        branch = if b.is_empty() { None } else { Some(b) };
    } else if !rest.contains("+git.") && rest.matches('/').count() == 1 {
        let (b, c) = rest.split_once('/').unwrap();
        return (
            if b.is_empty() { None } else { Some(b.to_string()) },
            if c.is_empty() { None } else { Some(c.to_string()) },
        );
    }
    let mut commit = None;
    if let Some(pos) = rest.find("+git.") {
        let after = &rest[pos + 5..];
        let rev = after.split(':').next().unwrap_or("").split('.').next().unwrap_or("");
        if !rev.is_empty() && rev != "unknown" {
            commit = Some(rev.to_string());
        }
    }
    (branch, commit)
}

/// `encode_cvbs_frame`: quantise one frame from the working domain to file
/// bytes, returning `(payload, clamped_sample_count)`.
fn encode_cvbs_frame(
    frame: &[f64],
    sample_encoding: CvbsEncoding,
    has_nonstandard_values: bool,
) -> (Vec<u8>, u64) {
    let lo = CVBS_CLAMP_LO10;
    let hi = if sample_encoding == CvbsEncoding::U10 && has_nonstandard_values {
        CVBS_U10_CONTAINER_MAX
    } else {
        CVBS_CLAMP_HI10
    };
    let reserved = hi > CVBS_CLAMP_HI10;
    let mut n_clamped = 0u64;
    let mut out = vec![0u8; frame.len() * 2];
    let ptr = out.as_mut_ptr();
    for (i, &raw) in frame.iter().enumerate() {
        let mut v10 = raw / 64.0;
        if v10 < lo || v10 > hi {
            v10 = v10.clamp(lo, hi);
            n_clamped += 1;
        }
        let mut code = v10.round_ties_even();
        if reserved && code > CVBS_CLAMP_HI10 && code <= 1023.0 {
            code = if v10 < 1021.5 {
                CVBS_CLAMP_HI10
            } else {
                1024.0
            };
            n_clamped += 1;
        }
        let bits = match sample_encoding {
            CvbsEncoding::U10 => (code as i16) as u16,
            CvbsEncoding::U16 => ((code as i32) << 6) as u16,
        };
        let bytes = bits.to_le_bytes();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(2 * i), 2);
        }
    }
    (out, n_clamped)
}

/// Options for opening a [`CvbsWriter`].
pub struct CvbsOptions {
    /// Output base path (without suffix): writes `<base>.cvbs` etc.
    pub out_base: PathBuf,
    pub pal: bool,
    /// None selects automatically: U10 when `has_nonstandard_values`.
    pub sample_encoding: Option<CvbsEncoding>,
    pub has_nonstandard_values: bool,
    pub black_level: Option<i64>,
    pub write_audio: bool,
    pub write_efm: bool,
    pub legacy_origin: bool,
    /// `"NTSC"` or `"PAL"` (the `.meta` preset).
    pub system: &'static str,
    /// Decoder version string (`parse_build_version` yields git branch/commit).
    pub version: String,
}

impl CvbsOptions {
    /// The resolved sample encoding preset (also needed for the `.meta` row).
    pub fn resolved_encoding(&self) -> CvbsEncoding {
        self.sample_encoding.unwrap_or(if self.has_nonstandard_values {
            CvbsEncoding::U10
        } else {
            CvbsEncoding::U16
        })
    }
}

/// What the CLI needs to write the SQLite sidecars after `close`.
pub struct CvbsSummary {
    pub preset: &'static str,
    pub black_level: Option<i64>,
    pub has_nonstandard_values: Option<bool>,
    pub git_branch: Option<String>,
    pub git_commit: Option<String>,
    pub frames_written: usize,
    pub sample_encoding: &'static str,
    pub signal_state: &'static str,
    pub sequence_continuous: Option<bool>,
    pub capture_notes: Option<String>,
    pub audio_present: bool,
    pub efm_written: bool,
    /// `(frame_id, sample_start, sample_count, severity)`.
    pub dropout_rows: Vec<(i64, i64, i64, i64)>,
    /// `(frame_id, t_value_offset, t_value_count)`.
    pub efm_index: Vec<(i64, i64, i64)>,
}

struct PendingField {
    field: CvbsField,
    dropouts: Vec<(i64, i64, i64)>,
    efm: Vec<i8>,
    audio: Vec<i32>,
}

/// The per-field side data that is only needed when the frame is committed.
struct FrameSide {
    dropouts: Vec<(i64, i64, i64)>,
    efm: Vec<i8>,
    audio: Vec<i32>,
}

enum PrepWork {
    Ntsc,
    PalA,
    PalB,
}

enum PrepReply {
    Spec(Vec<f64>),
    Raw(CvbsField, Vec<u16>),
}

fn prep_spec(reply: PrepReply) -> Vec<f64> {
    match reply {
        PrepReply::Spec(v) => v,
        PrepReply::Raw(..) => unreachable!("unexpected CVBS prep reply"),
    }
}

fn prep_raw(reply: PrepReply) -> (CvbsField, Vec<u16>) {
    match reply {
        PrepReply::Raw(field, raw) => (field, raw),
        PrepReply::Spec(_) => unreachable!("unexpected CVBS prep reply"),
    }
}

/// One NTSC frame waiting for its two prepared fields (`to_spec_levels` output).
struct PendingFrame {
    a_rx: Receiver<PrepReply>,
    b_rx: Receiver<PrepReply>,
    a: Option<Vec<f64>>,
    b: Option<Vec<f64>>,
    first: FrameSide,
    second: FrameSide,
}

/// One PAL frame waiting for its resampled fields; A keeps its raw lattice so
/// the burst-lock residual can be measured before spec-level conversion.
struct PendingPalFrame {
    a_rx: Receiver<PrepReply>,
    b_rx: Receiver<PrepReply>,
    a: Option<(CvbsField, Vec<u16>)>,
    b: Option<Vec<f64>>,
    first: FrameSide,
    second: FrameSide,
}

struct CompletedFrame {
    a: Vec<f64>,
    b: Vec<f64>,
    first: FrameSide,
    second: FrameSide,
}

/// Maximum number of submitted frames that are not yet committed. Keeps
/// memory bounded while letting the workers run ahead of the writer thread.
const MAX_PENDING_FRAMES: usize = 2;

/// `Field.chroma_dg_cvbs_picture` + `CVBSWriter._to_spec_levels` for the NTSC
/// path. When no chroma correction is held the picture is read directly
/// (the clone would only be copied into the levels anyway).
fn ntsc_spec_levels(f: &CvbsField) -> Vec<f64> {
    if !f.correction_active() {
        return f.to_spec_levels(f.picture.as_slice());
    }
    let pic = chroma_dg::apply_output_picture(
        &f.picture,
        f.out_scale,
        f.levels.vsync_ire,
        f.output_zero,
        f.outfreq,
        f.dg_slope,
        f.dg_phase,
        f.luma_gain,
    );
    f.to_spec_levels(&pic)
}

struct PrepJob {
    work: PrepWork,
    field: CvbsField,
    pal_shift: f64,
    reply: SyncSender<PrepReply>,
}

/// Small fixed pool for the heavy per-frame CVBS field preparation (chroma DG
/// FFTs, PAL resampling and spec-level remap). Pulling this off the writer
/// thread lets fields be prepared while the writer thread keeps feeding
/// EFM/audio/dropouts and writing the previous frames.
struct CvbsPrepPool {
    tx: Option<std::sync::mpsc::Sender<PrepJob>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl CvbsPrepPool {
    fn new(workers: usize) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<PrepJob>();
        let rx = Arc::new(std::sync::Mutex::new(rx));
        let mut handles = Vec::with_capacity(workers);
        for i in 0..workers {
            let rx = Arc::clone(&rx);
            let h = std::thread::Builder::new()
                .name(format!("cvbs-prep-{i}"))
                .spawn(move || loop {
                    let job = {
                        let guard = rx.lock().unwrap();
                        guard.recv()
                    };
                    let Ok(job) = job else { break };
                    let out = match job.work {
                        PrepWork::Ntsc => PrepReply::Spec(ntsc_spec_levels(&job.field)),
                        PrepWork::PalA => {
                            let raw = job.field.downscale_cvbs(job.pal_shift);
                            PrepReply::Raw(job.field, raw)
                        }
                        PrepWork::PalB => {
                            let raw = job.field.downscale_cvbs(job.pal_shift);
                            PrepReply::Spec(job.field.to_spec_levels(&raw))
                        }
                    };
                    let _ = job.reply.send(out);
                })
                .expect("spawning CVBS prep worker");
            handles.push(h);
        }
        Self { tx: Some(tx), handles }
    }

    fn submit(&self, field: CvbsField) -> Receiver<PrepReply> {
        self.submit_job(PrepWork::Ntsc, field, 0.0)
    }

    fn submit_pal_a(&self, field: CvbsField, pal_shift: f64) -> Receiver<PrepReply> {
        self.submit_job(PrepWork::PalA, field, pal_shift)
    }

    fn submit_pal_b(&self, field: CvbsField, pal_shift: f64) -> Receiver<PrepReply> {
        self.submit_job(PrepWork::PalB, field, pal_shift)
    }

    fn submit_job(&self, work: PrepWork, field: CvbsField, pal_shift: f64) -> Receiver<PrepReply> {
        let (reply, rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .as_ref()
            .expect("CVBS prep pool closed")
            .send(PrepJob {
                work,
                field,
                pal_shift,
                reply,
            })
            .expect("CVBS prep pool closed");
        rx
    }
}

impl Drop for CvbsPrepPool {
    fn drop(&mut self) {
        self.tx.take();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Port of `CVBSWriter`.
pub struct CvbsWriter {
    fname_out: PathBuf,
    pal: bool,
    sample_encoding: CvbsEncoding,
    has_nonstandard: bool,
    legacy_origin: bool,
    system: &'static str,
    black_level: Option<i64>,
    git_branch: Option<String>,
    git_commit: Option<String>,

    f_video: Option<BufWriter<File>>,

    pending_first: Option<PendingField>,
    started: bool,
    fields_seen: usize,
    frames_written: usize,
    clamped_samples: u64,

    blank16: f64,

    pal_shift: f64,
    ntsc_shift: Option<i64>,
    ntsc_prev_tail: Option<Vec<f64>>,
    lock_initialised: bool,
    lock_residuals: Vec<f64>,

    seq_broken: bool,
    phase_seen: bool,
    last_phase: Option<i64>,

    prep_pool: Option<CvbsPrepPool>,
    pending_frames: VecDeque<PendingFrame>,
    pending_pal: VecDeque<PendingPalFrame>,

    dropout_rows: Vec<(i64, i64, i64, i64)>,
    write_efm: bool,
    f_efm: Option<BufWriter<File>>,
    efm_index: Vec<(i64, i64, i64)>,
    efm_offset: i64,
    efm_created: bool,

    write_audio: bool,
    f_wav: Option<BufWriter<File>>,
    audio_bytes: u64,
}

impl CvbsWriter {
    pub fn new(opts: CvbsOptions) -> Result<Self> {
        let sample_encoding = opts.resolved_encoding();
        let video_path = append_suffix(&opts.out_base, ".cvbs");
        let f_video = File::create(&video_path)
            .with_context(|| format!("creating {}", video_path.display()))?;

        for suffix in SIDECAR_SUFFIXES {
            let p = append_suffix(&opts.out_base, suffix);
            if p.exists() {
                std::fs::remove_file(&p)
                    .with_context(|| format!("removing stale sidecar {}", p.display()))?;
            }
        }

        let blank16 = if opts.pal { 256.0 * 64.0 } else { 240.0 * 64.0 };
        let ntsc_shift = if opts.legacy_origin { Some(0) } else { None };
        let (git_branch, git_commit) = parse_build_version(&opts.version);

        Ok(Self {
            fname_out: opts.out_base,
            pal: opts.pal,
            sample_encoding,
            has_nonstandard: opts.has_nonstandard_values,
            legacy_origin: opts.legacy_origin,
            system: opts.system,
            black_level: opts.black_level,
            git_branch,
            git_commit,
            f_video: Some(BufWriter::with_capacity(4 * 1024 * 1024, f_video)),
            pending_first: None,
            started: false,
            fields_seen: 0,
            frames_written: 0,
            clamped_samples: 0,
            blank16,
            pal_shift: 0.0,
            ntsc_shift,
            ntsc_prev_tail: None,
            lock_initialised: false,
            lock_residuals: Vec::new(),
            seq_broken: false,
            phase_seen: false,
            last_phase: None,
            prep_pool: None,
            pending_frames: VecDeque::new(),
            pending_pal: VecDeque::new(),
            dropout_rows: Vec::new(),
            write_efm: opts.write_efm,
            f_efm: None,
            efm_index: Vec::new(),
            efm_offset: 0,
            efm_created: false,
            write_audio: opts.write_audio,
            f_wav: None,
            audio_bytes: 0,
        })
    }

    /// Output base path (without suffix).
    pub fn out_base(&self) -> &std::path::Path {
        &self.fname_out
    }

    /// Add one decoded field to the frame pairing.
    pub fn push_field(
        &mut self,
        fi: &FieldInfoEntry,
        field: CvbsField,
        efm: &[i8],
        audio: &[i32],
    ) -> Result<()> {
        // Write any completed pending frames first so frame bookkeeping below
        // sees the same state as the synchronous path.
        self.drain_pending(false)?;
        let is_first = fi.is_first_field;
        self.fields_seen += 1;

        if !self.started {
            let cap = if self.pal { 16 } else { 8 };
            let phase_ok = fi.field_phase_id == 1 || self.fields_seen > cap;
            if !(is_first && phase_ok) {
                return Ok(());
            }
            self.started = true;
        }

        let phase = fi.field_phase_id;
        let cycle = if self.pal { 8 } else { 4 };
        let phase_bad = self
            .last_phase
            .is_some_and(|last| phase != last % cycle + 1);
        if phase_bad {
            self.drain_pending(true)?;
        }
        if phase_bad && (self.frames_written > 0 || self.pending_first.is_some()) {
            self.seq_broken = true;
        }
        self.last_phase = Some(phase);
        self.phase_seen = true;

        let dropouts = fi
            .drop_outs
            .as_ref()
            .map(|d| {
                d.field_line
                    .iter()
                    .zip(d.startx.iter().zip(d.endx.iter()))
                    .map(|(&l, (&s, &e))| (l as i64, s as i64, e as i64))
                    .collect()
            })
            .unwrap_or_default();
        let item = PendingField {
            field,
            dropouts,
            efm: efm.to_vec(),
            audio: audio.to_vec(),
        };

        if is_first {
            if self.pending_first.is_some() {
                self.drain_pending(true)?;
                if self.frames_written > 0 {
                    self.seq_broken = true;
                }
                tracing::warn!("CVBS: dropping unpaired first field");
            }
            self.pending_first = Some(item);
            return Ok(());
        }

        if self.pending_first.is_none() {
            self.drain_pending(true)?;
            if self.frames_written > 0 {
                self.seq_broken = true;
            }
            tracing::warn!("CVBS: dropping unpaired second field");
            return Ok(());
        }

        let pending = self.pending_first.take().unwrap();
        self.emit_frame(pending, item)
    }

    fn emit_frame(&mut self, first: PendingField, second: PendingField) -> Result<()> {
        let PendingField { field: mut f_a, dropouts: do_a, efm: efm_a, audio: audio_a } = first;
        let PendingField { field: f_b, dropouts: do_b, efm: efm_b, audio: audio_b } = second;
        f_a.adopt_params(&f_b);
        let side_a = FrameSide { dropouts: do_a, efm: efm_a, audio: audio_a };
        let side_b = FrameSide { dropouts: do_b, efm: efm_b, audio: audio_b };

        if self.pal {
            return self.emit_pal_frame(f_a, f_b, side_a, side_b);
        }

        if self.ntsc_shift.is_none() {
            // The first frame measures the line origin: prepare it inline.
            let (a, b) = std::thread::scope(|sc| {
                let ha = sc.spawn(|| ntsc_spec_levels(&f_a));
                let b = ntsc_spec_levels(&f_b);
                (ha.join().expect("CVBS picture thread panicked"), b)
            });
            self.ntsc_shift = Some(self.ntsc_origin_shift(&a));
            let done = CompletedFrame { a, b, first: side_a, second: side_b };
            return self.commit_ntsc(done);
        }

        self.drain_pending(false)?;
        if self.pending_frames.len() >= MAX_PENDING_FRAMES {
            self.drain_pending(true)?;
        }
        let (a_rx, b_rx) = {
            let pool = self.prep_pool.get_or_insert_with(|| CvbsPrepPool::new(2));
            (pool.submit(f_a), pool.submit(f_b))
        };
        self.pending_frames.push_back(PendingFrame {
            a_rx,
            b_rx,
            a: None,
            b: None,
            first: side_a,
            second: side_b,
        });
        Ok(())
    }

    /// Commit every ready pending frame in submission order. With `block`
    /// set, wait for the front frame first if it is not ready yet.
    fn drain_pending(&mut self, block: bool) -> Result<()> {
        if self.pal {
            return self.drain_pal_pending(block);
        }
        let mut allow_block = block;
        loop {
            let Some(front) = self.pending_frames.front_mut() else {
                break;
            };
            if front.a.is_none() {
                match front.a_rx.try_recv() {
                    Ok(v) => front.a = Some(prep_spec(v)),
                    Err(TryRecvError::Empty) => {}
                    Err(TryRecvError::Disconnected) => {
                        panic!("CVBS picture thread panicked")
                    }
                }
            }
            if front.b.is_none() {
                match front.b_rx.try_recv() {
                    Ok(v) => front.b = Some(prep_spec(v)),
                    Err(TryRecvError::Empty) => {}
                    Err(TryRecvError::Disconnected) => {
                        panic!("CVBS picture thread panicked")
                    }
                }
            }
            let ready = front.a.is_some() && front.b.is_some();
            if ready {
                let pf = self.pending_frames.pop_front().unwrap();
                let done = CompletedFrame {
                    a: pf.a.unwrap(),
                    b: pf.b.unwrap(),
                    first: pf.first,
                    second: pf.second,
                };
                self.commit_ntsc(done)?;
                continue;
            }
            if !allow_block {
                break;
            }
            allow_block = false;
            let front = self.pending_frames.front_mut().unwrap();
            if front.a.is_none() {
                front.a = Some(prep_spec(
                    front.a_rx.recv().expect("CVBS picture thread panicked"),
                ));
            }
            if front.b.is_none() {
                front.b = Some(prep_spec(
                    front.b_rx.recv().expect("CVBS picture thread panicked"),
                ));
            }
        }
        Ok(())
    }

    /// Commit every ready pending PAL frame in submission order. With
    /// `block` set, wait for the front frame's resampled fields first.
    fn drain_pal_pending(&mut self, block: bool) -> Result<()> {
        let mut allow_block = block;
        loop {
            let Some(front) = self.pending_pal.front_mut() else {
                break;
            };
            if front.a.is_none() {
                match front.a_rx.try_recv() {
                    Ok(v) => front.a = Some(prep_raw(v)),
                    Err(TryRecvError::Empty) => {}
                    Err(TryRecvError::Disconnected) => {
                        panic!("CVBS prep worker panicked")
                    }
                }
            }
            if front.b.is_none() {
                match front.b_rx.try_recv() {
                    Ok(v) => front.b = Some(prep_spec(v)),
                    Err(TryRecvError::Empty) => {}
                    Err(TryRecvError::Disconnected) => {
                        panic!("CVBS prep worker panicked")
                    }
                }
            }
            if front.a.is_some() && front.b.is_some() {
                let pf = self.pending_pal.pop_front().unwrap();
                let (f_a, a_raw) = pf.a.unwrap();
                let b = pf.b.unwrap();
                if let Some(resid) = self.pal_phase_error(&a_raw) {
                    self.lock_residuals.push(resid);
                    self.pal_shift +=
                        (PAL_LOCK_GAIN * resid / 90.0).clamp(-0.05, 0.05);
                }
                let a = f_a.to_spec_levels(&a_raw);
                let mut frame = Vec::with_capacity(PAL_FRAME_SAMPLES);
                frame.extend_from_slice(&a);
                frame.extend_from_slice(&b);
                self.commit_frame(&frame, &pf.first, &pf.second)?;
                continue;
            }
            if !allow_block {
                break;
            }
            allow_block = false;
            let front = self.pending_pal.front_mut().unwrap();
            if front.a.is_none() {
                front.a = Some(prep_raw(
                    front.a_rx.recv().expect("CVBS prep worker panicked"),
                ));
            }
            if front.b.is_none() {
                front.b = Some(prep_spec(
                    front.b_rx.recv().expect("CVBS prep worker panicked"),
                ));
            }
        }
        Ok(())
    }

    /// NTSC frame lattice assembly (line origin shift applied to the two
    /// prepared fields) and burst-lock measurement.
    fn ntsc_assemble(&mut self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let spl = NTSC_SAMPLES_PER_LINE;
        let k = self.ntsc_shift.unwrap();
        let mut frame = Vec::with_capacity(NTSC_FRAME_SAMPLES);
        if k >= 0 {
            let k = k as usize;
            frame.extend_from_slice(&a[k.min(a.len())..(263 * spl).min(a.len())]);
            let end = (262 * spl + k).min(b.len());
            frame.extend_from_slice(&b[..end]);
        } else {
            let head_len = (-k) as usize;
            match &self.ntsc_prev_tail {
                Some(tail) => frame.extend_from_slice(tail),
                None => frame.extend(std::iter::repeat(self.blank16).take(head_len)),
            }
            frame.extend_from_slice(&a[..(263 * spl).min(a.len())]);
            let end = (262 * spl as i64 + k).clamp(0, b.len() as i64) as usize;
            frame.extend_from_slice(&b[..end]);
            self.ntsc_prev_tail = Some(b[end..(262 * spl).min(b.len())].to_vec());
        }
        self.measure_ntsc_lock(&frame);
        frame
    }

    fn commit_ntsc(&mut self, done: CompletedFrame) -> Result<()> {
        let frame = self.ntsc_assemble(&done.a, &done.b);
        self.commit_frame(&frame, &done.first, &done.second)
    }

    /// Write one frame and its side data (dropouts, EFM, WAV), in frame order.
    fn commit_frame(&mut self, frame: &[f64], first: &FrameSide, second: &FrameSide) -> Result<()> {
        let frame_id = self.frames_written as i64;
        if !self.write_frame(frame)? {
            return Ok(());
        }
        self.collect_dropouts(frame_id, &first.dropouts, &second.dropouts);
        self.collect_efm(frame_id, &first.efm, &second.efm)?;
        if self.write_audio {
            self.push_audio(&first.audio)?;
            self.push_audio(&second.audio)?;
        }
        Ok(())
    }

    fn emit_pal_frame(
        &mut self,
        f_a: CvbsField,
        f_b: CvbsField,
        first: FrameSide,
        second: FrameSide,
    ) -> Result<()> {
        if !self.lock_initialised {
            let mut a_raw = f_a.downscale_cvbs(self.pal_shift);
            if let Some(delta) = self.pal_phase_error(&a_raw) {
                self.pal_shift += delta / 90.0;
                a_raw = f_a.downscale_cvbs(self.pal_shift);
            }
            let origin = if self.legacy_origin {
                None
            } else {
                self.origin_shift(&a_raw, PAL_FRAME_SAMPLES as f64 / PAL_FRAME_LINES)
            };
            if let Some(o) = origin {
                if o != 0 {
                    self.pal_shift += o as f64;
                    a_raw = f_a.downscale_cvbs(self.pal_shift);
                }
            }
            self.lock_initialised = true;
            let b_raw = f_b.downscale_cvbs(self.pal_shift);
            if let Some(resid) = self.pal_phase_error(&a_raw) {
                self.lock_residuals.push(resid);
                self.pal_shift +=
                    (PAL_LOCK_GAIN * resid / 90.0).clamp(-0.05, 0.05);
            }
            let a = f_a.to_spec_levels(&a_raw);
            let b = f_b.to_spec_levels(&b_raw);
            let mut frame = Vec::with_capacity(PAL_FRAME_SAMPLES);
            frame.extend_from_slice(&a);
            frame.extend_from_slice(&b);
            return self.commit_frame(&frame, &first, &second);
        }

        // The next frame's lock shift depends on this frame's measured
        // residual, so finish any previous pending frame before submitting
        // the new pair. Both fields then run on the prep workers while the
        // writer thread keeps processing the following fields.
        self.drain_pending(true)?;
        let shift = self.pal_shift;
        let (a_rx, b_rx) = {
            let pool = self.prep_pool.get_or_insert_with(|| CvbsPrepPool::new(2));
            (
                pool.submit_pal_a(f_a, shift),
                pool.submit_pal_b(f_b, shift),
            )
        };
        self.pending_pal.push_back(PendingPalFrame {
            a_rx,
            b_rx,
            a: None,
            b: None,
            first,
            second,
        });
        Ok(())
    }

    fn write_frame(&mut self, frame: &[f64]) -> Result<bool> {
        let fs = if self.pal { PAL_FRAME_SAMPLES } else { NTSC_FRAME_SAMPLES };
        if frame.len() != fs {
            if self.frames_written > 0 {
                self.seq_broken = true;
            }
            tracing::warn!(
                "CVBS: frame size {} != {}, dropping",
                frame.len(),
                fs
            );
            return Ok(false);
        }
        let (payload, n_clamped) =
            encode_cvbs_frame(frame, self.sample_encoding, self.has_nonstandard);
        self.clamped_samples += n_clamped;
        if let Some(f) = self.f_video.as_mut() {
            f.write_all(&payload)?;
        }
        self.frames_written += 1;
        Ok(true)
    }

    // -- burst lock -------------------------------------------------------

    fn pal_phase_error(&self, field_a_lattice: &[u16]) -> Option<f64> {
        let x: Vec<f64> = field_a_lattice.iter().map(|&v| v as f64).collect();
        let spl = PAL_FRAME_SAMPLES as f64 / PAL_FRAME_LINES;
        let mut bursts: Vec<C64> = Vec::new();
        for k in 30..120usize {
            let j0 = (k as f64 * spl).ceil() as usize;
            let start = j0 + 98;
            let end = (j0 + 138).min(x.len());
            if end.saturating_sub(start) < 40 {
                break;
            }
            let seg = &x[start..end];
            let b = mean_complex_rotated(seg, start);
            bursts.push(b);
        }
        if bursts.len() < 20 {
            return None;
        }
        let amps: Vec<f64> = bursts.iter().map(|b| b.abs()).collect();
        if median(amps) < 40.0 {
            return None;
        }
        let prods: Vec<(f64, f64)> = bursts
            .windows(2)
            .map(|w| {
                let p = w[0].mul(w[1]);
                (p.re, p.im)
            })
            .collect();
        let p = pairwise_sum_complex(&prods);
        if p.abs() == 0.0 {
            return None;
        }
        let measured =
            py_mod(crate::spec::libm_atan2::call(p.im, p.re).to_degrees() / 2.0, 90.0);
        let delta = py_mod(PAL_LOCK_TARGET - measured + 45.0, 90.0) - 45.0;
        Some(delta)
    }

    /// `_origin_shift`: whole samples from the start of the lines to 0H.
    fn origin_shift_f64(&self, xf: &[f64], line_len: f64) -> Option<i64> {
        let starts: Vec<usize> = (40..200)
            .map(|r| (r as f64 * line_len).ceil() as usize)
            .collect();
        let tips: Vec<f64> = starts
            .iter()
            .map(|&s| percentile5(&xf[s + 4..s + 60]))
            .collect();
        let tip = median(tips);
        let porches: Vec<f64> = starts
            .iter()
            .map(|&s| median(xf[s - 18..s - 6].to_vec()))
            .collect();
        let porch = median(porches);
        let thr = (tip + porch) / 2.0;
        let mut crossings = Vec::new();
        for (r, &s) in (40..200).zip(starts.iter()) {
            let seg = &xf[s - 8..s + 12];
            if let Some(i) = (0..seg.len() - 1).find(|&i| seg[i] >= thr && seg[i + 1] < thr) {
                let at = (s - 8) as f64
                    + i as f64
                    + (seg[i] - thr) / (seg[i] - seg[i + 1]);
                crossings.push(at - r as f64 * line_len);
            }
        }
        if crossings.len() < starts.len() / 2 {
            return None;
        }
        let h0 = median(crossings);
        tracing::debug!("CVBS: 0H at {:+.2} samples into the line", h0);
        Some(h0.ceil() as i64)
    }

    fn origin_shift(&self, x: &[u16], line_len: f64) -> Option<i64> {
        let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        self.origin_shift_f64(&xf, line_len)
    }

    fn ntsc_origin_shift(&self, field_a: &[f64]) -> i64 {
        match self.origin_shift_f64(field_a, NTSC_SAMPLES_PER_LINE as f64) {
            Some(shift) => shift,
            None => {
                tracing::warn!(
                    "CVBS: no NTSC sync edge to align frames to; leaving the decoder's line origin"
                );
                0
            }
        }
    }

    fn measure_ntsc_lock(&mut self, frame: &[f64]) {
        let x = frame;
        let mut phasors: Vec<(f64, f64)> = Vec::new();
        for k in (40..200usize).step_by(2) {
            let start = k * NTSC_SAMPLES_PER_LINE + 72;
            let end = k * NTSC_SAMPLES_PER_LINE + 108;
            if end.saturating_sub(start) < 36 || end > x.len() {
                return;
            }
            let seg = &x[start..end];
            let b = mean_complex_rotated(seg, 72);
            phasors.push((b.re, b.im));
        }
        let p = pairwise_sum_complex(&phasors);
        if p.abs() < 40.0 * phasors.len() as f64 / 4.0 {
            return;
        }
        let measured =
            py_mod(crate::spec::libm_atan2::call(p.im, p.re).to_degrees(), 360.0);
        let resid = py_mod(NTSC_LOCK_TARGET - measured + 45.0, 90.0) - 45.0;
        self.lock_residuals.push(resid);
    }

    fn lock_state(&self) -> &'static str {
        if self.lock_residuals.len() < (self.frames_written / 2).max(1) {
            return "STANDARD_STABLE_UNLOCKED";
        }
        let r: &[f64] = if self.lock_residuals.len() > 1 {
            &self.lock_residuals[1..]
        } else {
            &self.lock_residuals
        };
        let max = r.iter().map(|v| v.abs()).fold(f64::NEG_INFINITY, f64::max);
        if max <= LOCK_TOL {
            "STANDARD_STABLE_LOCKED"
        } else {
            "STANDARD_STABLE_UNLOCKED"
        }
    }

    // -- extensions -------------------------------------------------------

    fn collect_dropouts(&mut self, frame_id: i64, do_a: &[(i64, i64, i64)], do_b: &[(i64, i64, i64)]) {
        let fs = if self.pal { PAL_FRAME_SAMPLES } else { NTSC_FRAME_SAMPLES };
        for (parity, rows) in [(0i64, do_a), (1i64, do_b)] {
            for &(line, sx, ex) in rows {
                let (start, mut count);
                if !self.pal {
                    let base: i64 = if parity == 0 { 0 } else { 263 * 910 };
                    let shift = self.ntsc_shift.unwrap_or(0);
                    let mut st = base + (line - 1) * 910 + sx - shift;
                    let mut cnt = (ex - sx).max(1);
                    if st < 0 {
                        cnt += st;
                        st = 0;
                        if cnt <= 0 {
                            continue;
                        }
                    }
                    start = st;
                    count = cnt;
                } else {
                    let mut t = (line - 1) as f64 + sx as f64 / 1135.0;
                    if parity != 0 {
                        t += 313.0;
                    }
                    start = (t * PAL_FRAME_SAMPLES as f64 / PAL_FRAME_LINES).round_ties_even() as i64;
                    count = ((ex - sx) as f64).round_ties_even() as i64;
                    if count < 1 {
                        count = 1;
                    }
                }
                if start < 0 || start >= fs as i64 {
                    continue;
                }
                let count = count.min(fs as i64 - start);
                self.dropout_rows.push((frame_id, start, count, 100));
            }
        }
    }

    fn collect_efm(&mut self, frame_id: i64, efm_a: &[i8], efm_b: &[i8]) -> Result<()> {
        if !self.write_efm {
            return Ok(());
        }
        if self.f_efm.is_none() {
            let path = append_suffix(&self.fname_out, ".efm");
            let f = File::create(&path)
                .with_context(|| format!("creating {}", path.display()))?;
            self.f_efm = Some(BufWriter::with_capacity(1024 * 1024, f));
            self.efm_created = true;
        }
        let mut count = 0i64;
        if let Some(f) = self.f_efm.as_mut() {
            for efm in [efm_a, efm_b] {
                let mut bytes = Vec::with_capacity(efm.len());
                for &v in efm {
                    bytes.push(v as u8);
                }
                f.write_all(&bytes)?;
                count += bytes.len() as i64;
            }
        }
        self.efm_index.push((frame_id, self.efm_offset, count));
        self.efm_offset += count;
        Ok(())
    }

    // -- audio ------------------------------------------------------------

    fn audio_sample_target(&self, n_frames: usize) -> u64 {
        if self.pal {
            1920 * n_frames as u64
        } else {
            const SEQ_OFFSET: [u64; 5] = [0, 1602, 3203, 4805, 6406];
            8008 * (n_frames as u64 / 5) + SEQ_OFFSET[n_frames % 5]
        }
    }

    fn push_audio(&mut self, data: &[i32]) -> Result<()> {
        if !self.write_audio {
            return Ok(());
        }
        if self.f_wav.is_none() {
            let path = append_suffix(&self.fname_out, "_audio_0.wav");
            let f = File::create(&path)
                .with_context(|| format!("creating {}", path.display()))?;
            let mut w = BufWriter::with_capacity(1024 * 1024, f);
            w.write_all(&wav_header(0))?;
            self.f_wav = Some(w);
        }
        let mut buf = Vec::with_capacity(data.len() * 3);
        for &v in data {
            let b = v.to_le_bytes();
            buf.extend_from_slice(&b[..3]);
        }
        if let Some(w) = self.f_wav.as_mut() {
            w.write_all(&buf)?;
        }
        self.audio_bytes += buf.len() as u64;
        Ok(())
    }

    fn finalise_audio(&mut self, w: &mut BufWriter<File>) -> Result<()> {
        let bps = AUDIO_BYTES_PER_SAMPLE as u64;
        let target_bytes = self.audio_sample_target(self.frames_written) * bps;
        if self.audio_bytes > target_bytes {
            w.flush()?;
            let f = w.get_mut();
            f.seek(SeekFrom::Start(WAV_HEADER_LEN as u64 + target_bytes))?;
            f.set_len(WAV_HEADER_LEN as u64 + target_bytes)?;
            self.audio_bytes = target_bytes;
        } else if self.audio_bytes < target_bytes {
            let mut left = (target_bytes - self.audio_bytes) as usize;
            let zeros = [0u8; 65536];
            while left > 0 {
                let n = left.min(zeros.len());
                w.write_all(&zeros[..n])?;
                left -= n;
            }
            self.audio_bytes = target_bytes;
        }
        w.flush()?;
        w.get_mut().seek(SeekFrom::Start(0))?;
        w.write_all(&wav_header(self.audio_bytes as u32))?;
        w.flush()?;
        Ok(())
    }

    // -- close ------------------------------------------------------------

    fn sequence_continuous(&self) -> Option<bool> {
        if self.frames_written == 0 {
            return None;
        }
        if self.seq_broken {
            return Some(false);
        }
        if self.phase_seen {
            Some(true)
        } else {
            None
        }
    }

    pub fn close(&mut self, capture_notes: Option<String>) -> Result<CvbsSummary> {
        self.drain_pending(true)?;
        self.prep_pool = None;
        if let Some(mut f) = self.f_video.take() {
            f.flush()?;
        }

        if let Some(mut w) = self.f_wav.take() {
            self.finalise_audio(&mut w)?;
        }

        if let Some(mut f) = self.f_efm.take() {
            f.flush()?;
        }

        let state = self.lock_state();
        let seq = self.sequence_continuous();
        let audio_present = self.audio_bytes > 0;
        let seq_str = match seq {
            Some(true) => "continuous",
            Some(false) => "BROKEN",
            None => "unknown",
        };
        let r = &self.lock_residuals;
        let max_resid = r.iter().map(|v| v.abs()).fold(f64::NAN, |acc, v| {
            if acc.is_nan() || v > acc { v } else { acc }
        });
        let rms = if r.is_empty() {
            f64::NAN
        } else {
            let sq: Vec<f64> = r.iter().map(|v| v * v).collect();
            (pairwise_sum(&sq) / r.len() as f64).sqrt()
        };
        tracing::info!(
            "CVBS: wrote {} frames {}, {}, sequence {} ({} samples clamped, burst residual max {} deg rms {} deg over {} frames)",
            self.frames_written,
            self.sample_encoding.name(),
            state,
            seq_str,
            self.clamped_samples,
            fmt_fixed2(max_resid),
            fmt_fixed2(rms),
            r.len()
        );

        Ok(CvbsSummary {
            preset: self.system,
            black_level: self.black_level,
            has_nonstandard_values: if self.pal { Some(true) } else { None },
            git_branch: self.git_branch.clone(),
            git_commit: self.git_commit.clone(),
            frames_written: self.frames_written,
            sample_encoding: self.sample_encoding.name(),
            signal_state: state,
            sequence_continuous: seq,
            capture_notes,
            audio_present,
            efm_written: self.efm_created,
            dropout_rows: std::mem::take(&mut self.dropout_rows),
            efm_index: std::mem::take(&mut self.efm_index),
        })
    }
}

fn append_suffix(base: &std::path::Path, suffix: &str) -> PathBuf {
    let mut s = base.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

fn fmt_fixed2(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 { "inf".to_string() } else { "-inf".to_string() }
    } else {
        format!("{:.2}", v)
    }
}

fn wav_header(data_len: u32) -> [u8; WAV_HEADER_LEN] {
    let rate = AUDIO_RATE;
    let bits = AUDIO_BITS;
    let block_align = AUDIO_BYTES_PER_SAMPLE as u16;
    let byte_rate = rate * block_align as u32;
    let mut h = Vec::with_capacity(WAV_HEADER_LEN);
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&(36 + data_len).to_le_bytes());
    h.extend_from_slice(b"WAVE");
    h.extend_from_slice(b"fmt ");
    h.extend_from_slice(&16u32.to_le_bytes());
    h.extend_from_slice(&1u16.to_le_bytes());
    h.extend_from_slice(&2u16.to_le_bytes());
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&byte_rate.to_le_bytes());
    h.extend_from_slice(&block_align.to_le_bytes());
    h.extend_from_slice(&bits.to_le_bytes());
    h.extend_from_slice(b"data");
    h.extend_from_slice(&data_len.to_le_bytes());
    h.try_into().unwrap()
}

#[cfg(test)]
mod tests {
    use super::{
        encode_cvbs_frame, mean_complex_rotated, pairwise_sum_complex, parse_build_version, C64,
    };
    use crate::request::CvbsEncoding;
    use crate::{REFERENCE_BRANCH, REFERENCE_COMMIT, REFERENCE_VERSION};

    #[test]
    fn parse_build_version_matches_cvbs_py() {
        let s = |v: Option<&str>| v.map(str::to_string);
        assert_eq!(
            parse_build_version(REFERENCE_VERSION),
            (s(Some(REFERENCE_BRANCH)), s(Some(REFERENCE_COMMIT)))
        );
        assert_eq!(
            parse_build_version("8.0.0pre1+git.abcdef1.dirty"),
            (None, s(Some("abcdef1")))
        );
        assert_eq!(
            parse_build_version("release/abc123"),
            (s(Some("release")), s(Some("abc123")))
        );
        assert_eq!(parse_build_version(""), (None, None));
        assert_eq!(
            parse_build_version("main:8.0.0+git.unknown"),
            (s(Some("main")), None)
        );
    }

    #[test]
    fn encode_cvbs_frame_clamps_and_reserved_codes() {
        // U16: floor 4, ceiling 1019, values above 1019 clamped and counted.
        let vals10 = [0.0, 4.0, 800.0, 1019.0, 1500.0, 1020.0, 1022.0];
        let frame: Vec<f64> = vals10.iter().map(|v| v * 64.0).collect();
        let (bytes, clamped) = encode_cvbs_frame(&frame, CvbsEncoding::U16, false);
        assert_eq!(clamped, 4);
        let u16s: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(
            u16s,
            vec![256, 256, 51200, 65216, 65216, 65216, 65216]
        );

        // U10 with headroom (non-standard values): floor 4, ceiling 32767;
        // codes 1020..1023 move to 1019 (frame_10 < 1021.5) or 1024.
        let vals10 = [3.9, 4.0, 1019.5, 1020.4, 1022.0, 1023.4, 32767.0, 40000.0];
        let frame: Vec<f64> = vals10.iter().map(|v| v * 64.0).collect();
        let (bytes, clamped) = encode_cvbs_frame(&frame, CvbsEncoding::U10, true);
        assert_eq!(clamped, 6);
        let i16s: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(i16s, vec![4, 4, 1019, 1019, 1024, 1024, 32767, 32767]);
    }

    #[test]
    fn phase_lock_numpy_complex_reductions_match_numpy() {
        // Goldens from numpy 2.5.5: complex add.reduce uses the interleaved
        // CDOUBLE_pairwise_sum, complex mean multiplies by 1/n, and complex
        // multiply fuses one cross product with FMA (`muladdsub`).
        let sum40: Vec<(f64, f64)> = (0..40)
            .map(|i| {
                (
                    (((i * 7919 + 13) % 2003) - 1000) as f64,
                    (((i * 104729 + 7) % 977) - 500) as f64,
                )
            })
            .collect();
        let s = pairwise_sum_complex(&sum40);
        assert_eq!(s.re.to_bits(), 0x40a0ce0000000000);
        assert_eq!(s.im.to_bits(), 0xc096d40000000000);
        let recip40 = 1.0 / 40.0;
        assert_eq!((s.re * recip40).to_bits(), 0x404ae33333333334);
        assert_eq!((s.im * recip40).to_bits(), 0xc042433333333333);

        let sum89: Vec<(f64, f64)> = (0..89)
            .map(|i| {
                (
                    (((i * 37 + 5) % 101) * 125) as f64 / 1000.0 + 3.25,
                    -((((i * 53 + 1) % 97) * 500) as f64 / 1000.0) - 1.5,
                )
            })
            .collect();
        let s = pairwise_sum_complex(&sum89);
        assert_eq!(s.re.to_bits(), 0x408a640000000000);
        assert_eq!(s.im.to_bits(), 0xc0a18f0000000000);
        let recip89 = 1.0 / 89.0;
        assert_eq!((s.re * recip89).to_bits(), 0x4022fa3f47e8fd1f);
        assert_eq!((s.im * recip89).to_bits(), 0xc03940b81702e05c);

        let p = C64 { re: 1234.5678901234567, im: -987.6543210987654 }
            .mul(C64 { re: -543.210987654321, im: 678.9012345678901 });
        assert_eq!(p.re.to_bits(), 0xc05bc6b851f745b1);
        assert_eq!(p.im.to_bits(), 0x4134f9be580f95c3);

        let seg: Vec<f64> = (0..40)
            .map(|i| (((i * 7919 + 13) % 2003) - 1000) as f64)
            .collect();
        let b = mean_complex_rotated(&seg, 1000 + 98);
        assert_eq!(b.re.to_bits(), 0x404ad3333333327d);
        assert_eq!(b.im.to_bits(), 0xc00c9999999975fd);
    }
}
