//! The decoder driver (port of `LDdecode.readfield` / `decodefield` /
//! `buildmetadata` / `writeout` and friends from the Python ld-decode).
//!
//! The `Decoder` decodes a stream of f32 RF samples window by window. Each
//! call to [`Decoder::decode`] is one "readfield" pass: it locates the next
//! field, demodulates the needed blocks, runs the field-level sync/chroma
//! pipeline, computes VITS metrics and dropouts, applies automatic MTF/AGC
//! corrections (re-decoding once when they move the levels), and returns the
//! fields ready to write to the TBC output. When the supplied window does not
//! yet cover the next field and more input may still arrive, decoding pauses
//! with its state intact and reports the earliest sample offset still needed.

mod ac3rf;
mod audio;
mod calibrate;
mod chroma_dg;
mod cvbs;
mod demodblock;
pub use chroma_dg::ChromaDgOutput;
pub use cvbs::{parse_build_version, CvbsField, CvbsOptions, CvbsSummary, CvbsWriter};
// `--gpu`: the whole FM demodulator on an OpenCL device (`demod_gpu_exact`,
// the reference's arithmetic via `ducc_gpu`/`ducc_gpu32`/`ducc_plan`). The
// OpenCL runtime is loaded at run time, so the code is always compiled in.
mod demod_gpu_exact;
mod ducc_gpu;
mod ducc_gpu32;
mod ducc_plan;
#[cfg(test)]
mod probe_test;
mod dropouts;
mod efm_demod;
#[allow(dead_code)]
mod efm_pll;
mod field;
mod image_cancel;
mod lapack_lsq;
mod metrics;
mod rf_echo;
mod spur_cancel;
mod vits;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use rayon::prelude::*;
use serde::Serialize;

use crate::request::{ColorSystem, EfmConfMode, EfmDemodKind};
use rustfft::num_complex::Complex64;
use crate::spec::{CalibLevels, DecoderSpec};
use audio::audio_phase2;
use demodblock::{BlockDecode, VideoChannels};
use efm_demod::EfmTimingDemod;
use efm_pll::EfmPll;
use field::{Field, FieldData, PrevField};

pub(crate) use demodblock::{demod_block_cpu, DemodExtras, DemodSpecRef};
pub(crate) use vits::pairwise_sum_f64;

/// Selected EFM demodulator (`--efm_demod`): the 8.0 timing-recovery
/// demodulator by default, or the legacy run-length PLL.
enum EfmDemod {
    Timing(EfmTimingDemod),
    Pll(EfmPll),
}

impl EfmDemod {
    fn new(spec: &DecoderSpec) -> Self {
        match spec.efm_demod {
            EfmDemodKind::Timing => EfmDemod::Timing(EfmTimingDemod::new(
                spec.freq_hz,
                spec.efm_eq_taps,
            )),
            EfmDemodKind::Pll => {
                // Reference `efm_pll.EFM_PLL.__init__` hardcodes the 40 MSPS
                // base period, independent of `--inputfreq`.
                let mut p = EfmPll::new(efm_pll::REFERENCE_RATE_HZ);
                p.init_gearshift();
                EfmDemod::Pll(p)
            }
        }
    }

    fn process(&mut self, input: &[i16]) -> Vec<i8> {
        match self {
            EfmDemod::Timing(d) => d.process(input),
            EfmDemod::Pll(d) => d.process(input),
        }
    }

    fn flush(&mut self) -> Vec<i8> {
        match self {
            EfmDemod::Timing(d) => d.flush(),
            EfmDemod::Pll(d) => d.flush(),
        }
    }

    fn conf_view(&self) -> &[u8] {
        match self {
            EfmDemod::Timing(d) => d.conf_view(),
            EfmDemod::Pll(d) => d.conf_view(),
        }
    }
}

fn resolve_efm_conf_packed(spec: &DecoderSpec, warn: bool) -> bool {
    // Resolve --efm_conf / LDDECODE_EFM_EMITCONF the way decoder.py does
    // for TBC output (auto and off both leave the plain .efm).
    let mut conf_mode = spec.efm_conf;
    match std::env::var("LDDECODE_EFM_EMITCONF").as_deref() {
        Ok("1") => conf_mode = EfmConfMode::On,
        Ok("0") => conf_mode = EfmConfMode::Off,
        _ => {}
    }
    if spec.output_cvbs {
        if warn && conf_mode == EfmConfMode::Off {
            tracing::warn!(
                "CVBS .efm output always carries confidence (the EFM extension format defines the byte layout); ignoring --efm_conf off"
            );
        }
        true
    } else {
        conf_mode == EfmConfMode::On
    }
}

/// Standalone EFM demodulator/confidence-packer for consumers that run the
/// selected EFM demodulator off the decode thread (the CLI writer thread).
/// Feeding the raw field slices in writeout order gives the same byte stream
/// and state as `Decoder::writeout`.
pub struct EfmProcessor {
    inner: EfmDemod,
    conf_packed: bool,
}

impl EfmProcessor {
    pub fn new(spec: &DecoderSpec) -> Self {
        Self {
            inner: EfmDemod::new(spec),
            conf_packed: resolve_efm_conf_packed(spec, false),
        }
    }

    pub fn process(&mut self, raw: &[i16]) -> Vec<i8> {
        let t = self.inner.process(raw);
        if self.conf_packed {
            pack_t_conf(&t, self.inner.conf_view())
        } else {
            t
        }
    }

    pub fn flush(&mut self) -> Vec<i8> {
        let tail = self.inner.flush();
        if self.conf_packed && !tail.is_empty() {
            pack_t_conf(&tail, self.inner.conf_view())
        } else {
            tail
        }
    }
}

/// 8.0 `efm_score.pack_t_conf`: the T-value keeps the low nibble and a 4-bit
/// doubt rides the high nibble (`(~conf & 0xF0) | t`).
fn pack_t_conf(t_values: &[i8], confidence: &[u8]) -> Vec<i8> {
    assert_eq!(
        t_values.len(),
        confidence.len(),
        "confidence must be 1:1 with T-values ({} vs {})",
        confidence.len(),
        t_values.len()
    );
    t_values
        .iter()
        .zip(confidence)
        .map(|(&t, &conf)| (((!conf) & 0xF0) | ((t as u8) & 0x0F)) as i8)
        .collect()
}

/// Python truthiness for a redo target: `if redo:` / `if adjusted is False
/// and redo:` treat 0.0 as false. The reference computes redo targets as
/// `self.fdoffset - offset` AFTER `fdoffset += offset`, so a redo of the very
/// first field (or a redo landing exactly on sample 0) has target 0.0 and is
/// silently cancelled there. Option::Some(0.0) in Rust would be truthy.
#[allow(dead_code)]
fn py_falsy_redo(target: f64) -> Option<f64> {
    if target == 0.0 { None } else { Some(target) }
}

/// Memoized `MTF ** mtf_level`. Pure function of the (immutable) mtf filter
/// and the scalar mtf, keyed by mtf's f64 bits. mtf is near-constant in
/// steady state (constant for thousands of fields), so this turns the ~ms
/// serial complex-pow per prefetch spawn into a hash lookup. Values are
/// identical, only the timeline moves. Bounded to a few entries: when mtf
/// moves, the old spectrum is never needed again (redo flushes the demod
/// cache).
fn mtf_pow_memo_get(
    memo: &Mutex<HashMap<u64, Arc<Vec<Complex64>>>>,
    spec: &DecoderSpec,
    scaled_mtf: f64,
) -> Option<Arc<Vec<Complex64>>> {
    if scaled_mtf == 0.0 {
        return None;
    }
    let key = scaled_mtf.to_bits();
    let mut m = memo.lock().unwrap();
    if let Some(p) = m.get(&key) {
        return Some(Arc::clone(p));
    }
    if m.len() >= 4 {
        m.clear();
    }
    let t = std::time::Instant::now();
    let p = Arc::new(spec.mtf_response_at(scaled_mtf));
    MTF_POW_NANOS.fetch_add(
        t.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    MTF_POW_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    m.insert(key, Arc::clone(&p));
    Some(p)
}

/// Size of one FFT demodulation block (matches `BLOCKSIZE` in core.py).
pub const BLOCKSIZE: usize = 32 * 1024;

pub(crate) use field::calczc;

// ---------------------------------------------------------------------------
// Public output types
// ---------------------------------------------------------------------------

/// The SNR metrics reported per field in the TBC JSON.
#[derive(Clone, Default)]
pub struct VitsMetrics {
    pub w_snr: Option<f64>,
    pub b_psnr: Option<f64>,
    pub w_snr_w: Option<f64>,
    pub b_psnr_w: Option<f64>,
    pub ntsc_line19_burst70_ire: Option<f64>,
    pub ntsc_line19_color_3d_raw_snr: Option<f64>,
    pub ntsc_line19_burst0_ire: Option<f64>,
    /// Full metric list for `--verboseVITS`, in reference insertion order.
    pub verbose: Option<Vec<(&'static str, f64)>>,
}

impl Serialize for VitsMetrics {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        if let Some(entries) = &self.verbose {
            let mut map = serializer.serialize_map(Some(entries.len()))?;
            for (key, value) in entries {
                map.serialize_entry(key, value)?;
            }
            return map.end();
        }
        let fields: [(&str, Option<f64>); 7] = [
            ("wSNR", self.w_snr),
            ("bPSNR", self.b_psnr),
            ("wSNRw", self.w_snr_w),
            ("bPSNRw", self.b_psnr_w),
            ("ntscLine19Burst70IRE", self.ntsc_line19_burst70_ire),
            ("ntscLine19Color3DRawSNR", self.ntsc_line19_color_3d_raw_snr),
            ("ntscLine19Burst0IRE", self.ntsc_line19_burst0_ire),
        ];
        let count = fields.iter().filter(|(_, v)| v.is_some()).count();
        let mut map = serializer.serialize_map(Some(count))?;
        for (key, value) in fields {
            if let Some(v) = value {
                map.serialize_entry(key, &v)?;
            }
        }
        map.end()
    }
}

/// Detected dropouts, in TBC picture coordinates.
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DropOuts {
    pub field_line: Vec<usize>,
    pub startx: Vec<usize>,
    pub endx: Vec<usize>,
}

/// VBI (Philips code) data decoded from the field's line codes.
#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VbiData {
    pub vbi_data: Vec<i64>,
}

/// Per-field information, serialized into the TBC JSON `fields` array.
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FieldInfoEntry {
    pub is_first_field: bool,
    pub sync_conf: i64,
    pub seq_no: usize,
    pub disk_loc: f64,
    pub file_loc: u64,
    #[serde(rename = "medianBurstIRE")]
    pub median_burst_ire: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drop_outs: Option<DropOuts>,
    #[serde(rename = "fieldPhaseID")]
    pub field_phase_id: i64,
    /// Only present on completed fields: the reference's buildmetadata returns
    /// early (with these keys never set) when it gives up on a field pair
    /// ("Skipped field"), so the JSON must omit them there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_faults: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vits_metrics: Option<VitsMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vbi: Option<VbiData>,
    /// Number of stereo sample pairs written to the .pcm file for this field.
    pub audio_samples: usize,
    /// Number of EFM T-values written to the .efm file for this field.
    pub efm_t_values: usize,
    /// AC3 symbols written to the .ac3sym file for this field (0 without --AC3).
    pub ac3_symbols: usize,
}

/// One `Decoder::scan_field` result (the seek path's view of a field).
pub enum ScannedField {
    /// The window does not hold the demod blocks this field needs yet; the
    /// value is the earliest sample offset it needs to keep.
    NeedData(u64),
    /// End of the available demod data (the reference's `decodefield` ->
    /// `None`).
    Eof,
    /// A field was decoded (it may still be invalid).
    Field {
        valid: bool,
        /// The field's `readloc` (what the reference's `seek` divides by
        /// `bytes_per_field` to get its final position).
        readloc: u64,
        /// Frame number completed by this field, paired with the previous valid
        /// field of the same scan.
        frame_number: Option<i64>,
        /// Whether decodeFrameNumber flagged an early CLV timecode.
        early_clv: bool,
    },
}

/// Decoder-level metadata for the JSON sidecar (port of `build_json`).
#[derive(Clone)]
pub struct DecoderMetadata {
    pub system: &'static str,
    pub number_of_sequential_fields: usize,
    pub field_width: usize,
    pub sample_rate: f64,
    pub black_16b_ire: f64,
    pub white_16b_ire: f64,
    pub blanking_16b_ire: f64,
    pub field_height: usize,
    pub colour_burst_start: i64,
    pub colour_burst_end: i64,
    pub active_video_start: i64,
    pub active_video_end: i64,
    pub capture_notes: Option<String>,
}

/// The luma picture of a decoded field.
#[derive(Clone)]
pub enum LumaOutput {
    /// 16-bit encoded picture (the normal TBC output).
    Encoded(Arc<Vec<u16>>),
    /// Raw pre-encoding luma.
    Raw(Arc<Vec<f32>>),
}

impl LumaOutput {
    pub fn encoded(&self) -> &[u16] {
        match self {
            LumaOutput::Encoded(v) => v,
            LumaOutput::Raw(_) => &[],
        }
    }

    pub fn raw(&self) -> &[f32] {
        match self {
            LumaOutput::Raw(v) => v,
            LumaOutput::Encoded(_) => &[],
        }
    }
}

/// A decoded field ready to be written: its metadata plus the TBC picture,
/// analog audio (.pcm) and EFM data (.efm).
#[derive(Clone)]
pub struct WriteableField {
    pub info: FieldInfoEntry,
    pub luma: LumaOutput,
    /// Interleaved stereo audio samples (16-bit values, or 24-bit values for
    /// CVBS output).
    pub audio: Vec<i32>,
    /// Raw EFM samples (i16) before the PLL; the PLL runs at write time.
    pub efm_raw: Vec<i16>,
    /// EFM T-values (through the PLL) for the .efm file.
    pub efm: Vec<i8>,
    /// Deferred TBC chroma-DG correction parameters. When set, the writer
    /// applies the correction to the encoded luma before writing it.
    pub chroma_dg_output: Option<chroma_dg::ChromaDgOutput>,
    /// Per-line locations (input samples) within the field.
    pub linelocs: Vec<f64>,
    /// Which speculative PLL run this field's EFM belongs to (0 = none). Set by
    /// the decode loop from the speculation it spawned for this field; the PLL
    /// at `writeout` accepts a speculative result only when this token matches.
    pub efm_token: u64,
    /// Inverse-MTF strength the field was decoded with (capture-notes record).
    pub decoded_imtf_strength: f64,
    /// CVBS writer snapshot (CVBS output mode only).
    pub cvbs: Option<CvbsField>,
    /// Raw RF time-base-corrected samples for `--RF_TBC` (.tbc.ldf).
    pub rf_tbc: Vec<i16>,
    /// AC3 symbols demodulated at writeout for `--AC3` (.ac3sym).
    pub ac3_symbols: Vec<u8>,
    /// Raw input RF samples and field readloc, kept only for `--AC3` so the
    /// stateful demodulator runs in write order in `writeout`.
    pub(crate) ac3_input: Option<(Arc<Vec<f32>>, u64)>,
}

impl WriteableField {
    pub fn new(info: FieldInfoEntry, luma: LumaOutput) -> Self {
        Self {
            info,
            luma,
            audio: Vec::new(),
            efm_raw: Vec::new(),
            efm: Vec::new(),
            chroma_dg_output: None,
            linelocs: Vec::new(),
            efm_token: 0,
            decoded_imtf_strength: 0.0,
            cvbs: None,
            rf_tbc: Vec::new(),
            ac3_symbols: Vec::new(),
            ac3_input: None,
        }
    }

    pub fn info(&self) -> &FieldInfoEntry {
        &self.info
    }

    pub fn luma(&self) -> &LumaOutput {
        &self.luma
    }
}

/// One `speculation_log` row (8.0 `_log_speculation`): a speculative field
/// job was rejected, discarded, or the engine resynced, keyed to the field
/// about to be committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculationRow {
    /// 0-based index of the field about to be committed (`fields_written`).
    pub field_id: usize,
    /// `int(fdoffset)` when the event was logged.
    pub file_loc: u64,
    /// `window-mismatch`, `resync`, `flush`, `invalid-field`, `chain-validation`, ...
    pub reason: &'static str,
    pub detail: String,
}

// ---------------------------------------------------------------------------
// Speculative EFM PLL
//
// The EFM PLL is the last serial step of a field (writeout), but its input is
// already fixed right after `process()`: the slice bounds come from `linelocs`
// and the state only changes at writeout. On the machines ld-decode runs on,
// the demod prefetch batch is still the binding constraint, so the ~1.2 ms the
// PLL costs on the serial tail can be spent on a helper thread during the
// ~9 ms of downscale+vits+metadata that precede writeout.
//
// Correctness rests on two ids:
//   * `token` — per-speculation, carried into the field's `WriteableField`, so
//     a speculative result can only ever be installed on the field it was
//     computed for (a backfill write of an older field has an older token).
//   * `gen` — bumped on *every* PLL state advance, so a result computed from a
//     state that a later writeout has already moved past is discarded.
// Anything that fails those checks falls back to the plain inline call, which
// is why the output cannot change: the commit path installs exactly the state
// the inline call would have produced.

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

struct MetadataFieldState {
    out_scale: f64,
    outlinecount: usize,
}

enum AssembleOutcome {
    /// The window does not yet cover the next field; the value is the earliest
    /// absolute sample offset needed.
    NeedData(u64),
    /// The input is exhausted.
    Eof,
    /// Window demodulated and assembled; `process()` has not run yet.
    Field(AssembledField),
}

enum DecodeOne {
    NeedData(u64),
    Eof,
    #[allow(dead_code)]
    Field(Field, Option<f64>, f64),
}

/// A field whose window is demodulated and assembled but not processed.
///
/// `process()` is the last step of a field's decode and the only one that
/// consumes the *previous* field's post-`buildmetadata` snapshot (`prevfield`),
/// so it is kept separable from the assembly: the driver can then run the next
/// field's assembly while the previous field's tail work is still in flight.
/// Everything the later accounting and the next-window offset need travels
/// with the field.
struct AssembledField {
    field: Field,
    /// Where the field's window was read from, for the next-offset arithmetic.
    readloc: u64,
    block_begin: u64,
    /// `start` (f64), kept for the `LD_DBG_ALL` trace.
    start: f64,
    /// When the assembly began, so `finish_field` can close the per-field
    /// timing window across the call boundary.
    assemble_start: std::time::Instant,
    /// The window was cut short by EOF (`demod_read` tail read): a valid field
    /// can still decode, but an invalid one is the end of input.
    truncated: bool,
    /// NTSC only: channels `process()` does not read (rfhpf, demod_raw,
    /// demod_pilot, efm) are concatenated on a background thread while
    /// `process()` runs on the caller. Joined and assigned in `finish_field`.
    deferred: Option<std::thread::JoinHandle<DeferredCopied>>,
}

/// Output of the deferred NTSC channel copy (`asm-copy` thread).
struct DeferredCopied {
    rfhpf: Arc<Vec<f32>>,
    rf_std_pending: Option<std::thread::JoinHandle<f64>>,
    demod_raw: Vec<f32>,
    demod_pilot: Vec<f32>,
    efm: Vec<i16>,
}

/// Concatenate per-block parts in order into one Vec on the calling thread.
/// Same bytes as a sequential extend; kept off the rayon pool so the
/// background copy cannot steal workers from process()'s parallel loops.
fn copy_parts_serial<T: Copy>(parts: &[&[T]], nt: bool) -> Vec<T> {
    let esz = std::mem::size_of::<T>();
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out: Vec<T> = Vec::with_capacity(total);
    if total == 0 || esz == 0 {
        return out;
    }
    let base = out.as_mut_ptr() as *mut u8;
    let mut off = 0usize;
    for p in parts.iter() {
        let nbytes = p.len() * esz;
        if nbytes > 0 {
            let dst = unsafe { base.add(off * esz) };
            let src = p.as_ptr() as *const u8;
            unsafe {
                if nt && nbytes >= 4096 {
                    stream_copy(src, dst, nbytes);
                } else {
                    std::ptr::copy_nonoverlapping(src, dst, nbytes);
                }
            }
            off += p.len();
        }
    }
    unsafe { out.set_len(total) };
    out
}

/// Non-temporal copy for the per-field assembly stage (default; `LD_ASM_ST=1`
/// is the ordinary-store control).
///
/// Pure data movement: the bytes written are identical to
/// `copy_nonoverlapping`, only the store path differs — the destination is
/// aligned for the 32-byte streaming stores, the unaligned head/tail go through
/// the ordinary copy, and `_mm_sfence` makes the stores visible to the tail
/// that reads them after the parallel join.
#[cfg(target_feature = "avx2")]
unsafe fn stream_copy(src: *const u8, dst: *mut u8, n: usize) {
    use std::arch::x86_64::*;
    let misalign = (dst as usize) & 31;
    let head = if misalign == 0 { 0 } else { 32 - misalign }.min(n);
    if head > 0 {
        std::ptr::copy_nonoverlapping(src, dst, head);
    }
    let body = (n - head) & !31;
    let mut i = 0usize;
    while i < body {
        let v = _mm256_loadu_si256(src.add(head + i) as *const __m256i);
        _mm256_stream_si256(dst.add(head + i) as *mut __m256i, v);
        i += 32;
    }
    std::ptr::copy_nonoverlapping(
        src.add(head + body),
        dst.add(head + body),
        n - head - body,
    );
    _mm_sfence();
}

/// Scalar-target fallback: always the ordinary copy.
#[cfg(not(target_feature = "avx2"))]
unsafe fn stream_copy(src: *const u8, dst: *mut u8, n: usize) {
    std::ptr::copy_nonoverlapping(src, dst, n);
}

/// Per-field wall-clock accumulation for the LD_TIMING breakdown (temporary
/// instrumentation; nanos per phase, set by decode_field/decode).
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct DbgTiming {
    demod: u64,
    asm_: u64,
    asm_insert: u64,
    asm_extend: u64,
    phase2: u64,
    prefetch: u64,
    pf_fold: u64,
    proc: u64,
    df_rest: u64,
    meta_dod: u64,
    meta_vits: u64,
    /// Window blocks demodulated in this field's own pass (cache misses).
    missing_blocks: u64,
    /// Blocks queued into the async prefetch for the next fields.
    pf_blocks: u64,
    /// Cumulative demod kernel calls and CPU nanoseconds at this field.
    demod_calls: u64,
    demod_cpu_ns: u64,
    /// Time spent copying the prefetch input blocks out of the window.
    pf_copy: u64,
    /// Fine-grained splits of `df_rest`.
    df_resolve: u64,
    df_plan: u64,
    df_new: u64,
}

/// Wall span of the most recent async prefetch batch, in nanoseconds: from just
/// before the batch is spawned to the moment its worker has collected every
/// block (so it includes the pool's dispatch latency). Compared against the
/// batch's throughput requirement (`dcpu / threads`) and against `pffold`, it
/// separates "the batch is slow" from "the batch was fed too late" — the two
/// have different fixes. Written by the worker thread, dumped by the `LD_TIMING`
/// line of a later field; a probe, not a control input.
pub(crate) static PF_SPAN_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Always-on counters for the (potentially expensive) MTF power-spectrum cache
/// miss: `compute_mtf_pow` maps `np_cpow` over the whole filter — 32k slow
/// `ucrtbase!cpow` calls — and the prefetch batch cannot start a block until it
/// returns, so a miss is serial dead time on the batch's critical path. Two
/// relaxed atomics per miss is nothing against a call that costs milliseconds;
/// the `LD_TIMING` line reports both per field.
pub(crate) static MTF_POW_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) static MTF_POW_MISSES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `LD_TIMING`-only unit timeline of a single prefetch batch
/// (`LD_PF_TIMELINE=<fw>`): `(phase, plan index, start µs, end µs, rayon
/// thread)` relative to the batch start. `pfspan` vs `pfwork/threads` says how
/// much of a span is idle thread time; this says where it is.
type PfTimelineRows = Vec<(u8, usize, u32, u32, u16)>;
static PF_TIMELINE: std::sync::Mutex<Option<PfTimelineRows>> = std::sync::Mutex::new(None);

/// Push one timeline row (no-op unless a dump is in progress for this field).
fn pf_tl_push(phase: u8, start_us: u32, end_us: u32, idx: usize) {
    if let Some(rows) = PF_TIMELINE.lock().unwrap().as_mut() {
        rows.push((
            phase,
            idx,
            start_us,
            end_us,
            rayon::current_thread_index().unwrap_or(usize::MAX) as u16,
        ));
    }
}

/// `LD_TIMING`-only: sum of the per-unit wall times in the prefetch batch.
/// Compared against `PF_SPAN_NANOS`, this separates the two explanations for a
/// span that exceeds `dcpu/threads`: if `work/threads` reaches the span, every
/// thread was busy (units simply run slower under memory contention); if it
/// stays near `dcpu/threads`, threads sat idle (a scheduling problem).
pub(crate) static PF_WORK_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// An in-flight background prefetch demodulation (one per field). The window
/// blocks of the current field are already demodulated and inserted, so the
/// prefetch results can be computed on the rayon pool while the field's
/// serial tail runs; the results are folded into the cache (in the same order
/// the serial schedule would) at the start of the next `decode_field`, before
/// anything reads the cache. The worker only ever touches the copies it owns,
/// never the cache, so no locking is needed.
struct PendingPrefetch {
    /// The MTF the blocks were demodulated with (the cache memo).
    mtf: f64,
    /// Video-filter generation the blocks were demodulated with.
    filter_gen: u64,
    recv: std::sync::mpsc::Receiver<Vec<(u64, BlockDecode)>>,
}

#[derive(Default)]
#[allow(dead_code)]
struct DbgMeta {
    dod: u64,
    vits: u64,
}

/// Demodulate a batch of blocks: the CPU pool normally, or -- with `--gpu` --
/// the whole demodulator on the device (`demod_gpu_exact`). A device failure
/// falls back to the CPU kernel.
fn demod_batch(
    gpu: Option<&Arc<demod_gpu_exact::GpuDemodExact>>,
    blocks: &[(u64, &[f32])],
    mtf: f64,
    dspec: &DemodSpecRef,
    mtf_pow: Option<&[Complex64]>,
    rotdelay: i64,
    extras: &DemodExtras,
) -> Vec<(u64, BlockDecode)> {
    let dev = if extras.is_empty() { gpu } else { None };
    let Some(dev) = dev else {
        return blocks
            .par_iter()
            .map(|&(bnum, data)| {
                (
                    bnum,
                    demod_block_cpu(data, mtf, dspec, true, mtf_pow, rotdelay, bnum, extras),
                )
            })
            .collect();
    };
    let out = gpu_demod_blocks(dev, blocks, mtf, mtf_pow, dspec, rotdelay);
    blocks.iter().map(|b| b.0).zip(out).collect()
}

/// The chroma-DG output correction a field job applied (or would apply) at
/// dispatch time. Mirrors 8.0's `chroma_dg_output_key`: the servo estimates
/// plus the AGC's `vsync_ire` and the VITS white-level gain.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct ChromaDgKey {
    slope: f64,
    phase: f64,
    vsync_ire: f64,
    luma_gain: f64,
}

impl ChromaDgKey {
    fn active(self) -> bool {
        self.slope != 0.0 || self.phase != 0.0 || self.luma_gain != 1.0
    }
}

/// Block-quantized demodulation window numbers `(predicted, true)` for 8.0's
/// `window-mismatch` check: `readloc // blocksize` of both starts.
fn window_blocks(start: f64, predicted: f64, blockcut: usize, blocklen: usize) -> (u64, u64) {
    let readloc = |v: f64| -> u64 { ((v - blockcut as f64) as i64).max(0) as u64 };
    let blocklen = blocklen.max(1) as u64;
    (readloc(predicted) / blocklen, readloc(start) / blocklen)
}

/// 8.0 `_accept_job`'s `window-mismatch` detail string.
fn window_mismatch_text(predicted_block: u64, true_block: u64) -> String {
    format!(
        "predicted window block {predicted_block}, true {true_block} (delta {:+})",
        predicted_block as i64 - true_block as i64
    )
}

/// Reference field-job dispatcher used for the opening in-order pipeline
/// window, before the worker/main timing settles into the steady-state
/// alternate-rebase pattern modelled by `ReferenceWindowModel`.
struct EarlyWindowEngine {
    depth: usize,
    cur_start: f64,
    cur_parity: bool,
    parity_t: f64,
    parity_f: f64,
    next_dispatch: usize,
    next_take: usize,
    rebase_seq: usize,
    est_start: HashMap<usize, f64>,
    nxt_by_seq: HashMap<usize, (f64, bool)>,
    predictions: HashMap<usize, f64>,
}

impl EarlyWindowEngine {
    fn new(start: f64, next_is_first: bool, parity_t: f64, parity_f: f64, depth: usize) -> Self {
        Self {
            depth,
            cur_start: start,
            cur_parity: next_is_first,
            parity_t,
            parity_f,
            next_dispatch: 0,
            next_take: 0,
            rebase_seq: 0,
            est_start: HashMap::new(),
            nxt_by_seq: HashMap::new(),
            predictions: HashMap::new(),
        }
    }

    fn parity_len(&self, parity: bool) -> f64 {
        if parity { self.parity_t } else { self.parity_f }
    }

    fn set_parity_len(&mut self, parity: bool, value: f64) {
        if parity { self.parity_t = value } else { self.parity_f = value }
    }

    fn dispatch_one(&mut self) {
        let seq = self.next_dispatch;
        let start = self.est_start.remove(&seq).unwrap_or(self.cur_start);
        self.predictions.insert(seq, start);
        let parity = self.cur_parity;
        self.cur_start = start + self.parity_len(parity);
        self.cur_parity = !parity;
        self.next_dispatch = seq + 1;
    }

    fn fill(&mut self) {
        while self.next_dispatch.saturating_sub(self.next_take) < self.depth {
            self.dispatch_one();
        }
    }

    fn observe_length(&mut self, seq: usize) {
        let Some(&end) = self.nxt_by_seq.get(&seq) else { return };
        let Some(&begin) = seq.checked_sub(1).and_then(|s| self.nxt_by_seq.get(&s)) else {
            return;
        };
        let parity = end.1;
        let old = self.parity_len(parity);
        self.set_parity_len(parity, 0.75 * old + 0.25 * (end.0 - begin.0));
    }

    fn complete(&mut self, seq: usize, true_next: f64, is_first: bool, predicted: f64) {
        let nxt = true_next + (predicted - predicted.floor());
        if seq + 1 >= self.next_dispatch {
            self.est_start.insert(seq + 1, nxt);
        }
        self.nxt_by_seq.insert(seq, (nxt, is_first));
        self.observe_length(seq);
        self.observe_length(seq + 1);
        if seq >= 32 {
            self.nxt_by_seq.remove(&(seq - 32));
        }
        if seq >= self.rebase_seq {
            let steps = self.next_dispatch as isize - (seq as isize + 1);
            if steps >= 0 {
                let mut base = nxt;
                let parity = !is_first;
                let pair = self.parity_t + self.parity_f;
                base += (steps / 2) as f64 * pair;
                if steps % 2 != 0 {
                    base += self.parity_len(parity);
                }
                self.cur_start = base;
                self.rebase_seq = seq;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct WindowHistoryEntry {
    start: f64,
    parity_t: f64,
    parity_f: f64,
}

/// Deterministic model of 8.0's field-job start prediction used to decide
/// `window-mismatch` rejections in the serial decoder. The opening pipeline
/// follows `EarlyWindowEngine`; after that the observed steady-state pattern
/// rebases on an even sequence about five fields back and extrapolates with
/// the parity-length EWMA. A field that would land in another window block
/// is rejected by the reference and must decode inline with current
/// parameters instead of a stale dispatch snapshot.
struct ReferenceWindowModel {
    active: bool,
    next_seq: usize,
    parity0: bool,
    default_parity_t: f64,
    default_parity_f: f64,
    depth: usize,
    parity_t: f64,
    parity_f: f64,
    early: Option<EarlyWindowEngine>,
    hist: VecDeque<WindowHistoryEntry>,
    hist_base: usize,
    pending_prediction: Option<f64>,
}

const WINDOW_EARLY_FIELDS: usize = 63;
const WINDOW_HISTORY_CAP: usize = 32;

impl ReferenceWindowModel {
    fn new(parity_t: f64, parity_f: f64, depth: usize) -> Self {
        Self {
            active: false,
            next_seq: 0,
            parity0: false,
            default_parity_t: parity_t,
            default_parity_f: parity_f,
            depth,
            parity_t,
            parity_f,
            early: None,
            hist: VecDeque::new(),
            hist_base: 0,
            pending_prediction: None,
        }
    }

    fn reset(&mut self, start: f64, next_is_first: bool) {
        self.active = true;
        self.next_seq = 0;
        self.parity0 = next_is_first;
        self.parity_t = self.default_parity_t;
        self.parity_f = self.default_parity_f;
        self.hist.clear();
        self.hist_base = 0;
        self.pending_prediction = None;
        let mut early = EarlyWindowEngine::new(
            start,
            next_is_first,
            self.default_parity_t,
            self.default_parity_f,
            self.depth,
        );
        early.next_take = 1;
        early.fill();
        self.early = Some(early);
    }

    fn history(&self, seq: usize) -> Option<&WindowHistoryEntry> {
        seq.checked_sub(self.hist_base).and_then(|i| self.hist.get(i))
    }

    fn steady_prediction(&self, seq: usize) -> Option<f64> {
        let rebase = if seq % 2 == 0 {
            seq.saturating_sub(6)
        } else {
            seq.saturating_sub(5)
        };
        let anchor = self.history(rebase + 1)?.start;
        let ewma = self.history(rebase)?;
        let mut predicted = anchor;
        for k in rebase + 1..seq {
            let parity = self.parity0 ^ (k % 2 == 1);
            predicted += if parity { ewma.parity_t } else { ewma.parity_f };
        }
        Some(predicted)
    }

    fn begin_field(&mut self, true_start: f64) -> f64 {
        let seq = self.next_seq;
        let predicted = if seq < WINDOW_EARLY_FIELDS {
            self.early
                .as_ref()
                .and_then(|e| e.predictions.get(&seq).copied())
                .unwrap_or(true_start)
        } else {
            self.steady_prediction(seq).unwrap_or(true_start)
        };
        self.pending_prediction = Some(predicted);
        predicted
    }

    fn cancel_field(&mut self) {
        self.pending_prediction = None;
    }

    fn finish_field(&mut self, true_start: f64, true_next: f64, is_first: bool) {
        let seq = self.next_seq;
        let predicted = self.pending_prediction.take().unwrap_or(true_start);
        if seq < WINDOW_EARLY_FIELDS {
            if let Some(early) = self.early.as_mut() {
                early.complete(seq, true_next, is_first, predicted);
                if seq + 1 < WINDOW_EARLY_FIELDS {
                    early.next_take = seq + 2;
                    early.fill();
                } else {
                    self.early = None;
                }
            }
        }
        let duration = true_next - true_start;
        if is_first {
            self.parity_t = 0.75 * self.parity_t + 0.25 * duration;
        } else {
            self.parity_f = 0.75 * self.parity_f + 0.25 * duration;
        }
        while self.hist.len() >= WINDOW_HISTORY_CAP {
            self.hist.pop_front();
            self.hist_base += 1;
        }
        self.hist.push_back(WindowHistoryEntry {
            start: true_start,
            parity_t: self.parity_t,
            parity_f: self.parity_f,
        });
        self.next_seq += 1;
    }
}

/// Port of 8.0's `FieldInfo(field_history_size=3)` ring buffer: the last
/// three committed field-info entries and the total count (`len()`). The
/// reference only indexes it from the end (`[-1]`, `[-2]`, ...) and reads
/// `len()`; keeping every entry in an unbounded `Vec` made `writeout`'s
/// backfill lookup scan a list that grows without limit (O(n^2) over a
/// decode) and kept every field's cloned dropout/VBI data alive.
const FIELD_HISTORY: usize = 3;

struct FieldInfoRing {
    buf: [Option<FieldInfoEntry>; FIELD_HISTORY],
    len: usize,
}

impl FieldInfoRing {
    fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| None),
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `fieldinfo[key]` for the negative keys the reference uses, or `None`
    /// when the key is outside the buffered history.
    fn get(&self, key: isize) -> Option<&FieldInfoEntry> {
        if key >= 0 || key.unsigned_abs() > FIELD_HISTORY.min(self.len) {
            return None;
        }
        let idx = (self.len as isize + key).rem_euclid(FIELD_HISTORY as isize) as usize;
        self.buf[idx].as_ref()
    }

    fn last(&self) -> Option<&FieldInfoEntry> {
        self.get(-1)
    }

    fn push(&mut self, value: FieldInfoEntry) {
        self.buf[self.len % FIELD_HISTORY] = Some(value);
        self.len += 1;
    }

    /// Mutable lookup of the newest entry with `seq_no` inside the buffered
    /// history (the backfill duplicate-write reconciliation in `writeout`).
    fn find_seq_mut(&mut self, seq_no: usize) -> Option<&mut FieldInfoEntry> {
        for back in 1..=FIELD_HISTORY.min(self.len) {
            let idx = (self.len - back) % FIELD_HISTORY;
            if self.buf[idx].as_ref().is_some_and(|p| p.seq_no == seq_no) {
                return self.buf[idx].as_mut();
            }
        }
        None
    }
}

pub struct Decoder {
    spec: Arc<DecoderSpec>,
    dbg: DbgTiming,
    levels: CalibLevels,
    fdoffset: u64,
    fdoffset_frac: f64,
    fields_written: usize,
    fieldinfo: FieldInfoRing,
    /// The last valid field, used as the previous field of the next decode.
    prevfield: Option<PrevField>,
    /// The field two commits back (Python's `fieldstack[2]`), used for the
    /// previous-frame-dependent NTSC line-19 metrics.
    fieldstack_prev2: Option<PrevField>,
    /// `fieldstack[0]`: the last field that finished decoding (cleared by
    /// nothing). The redo path of `readfield` passes this one as the previous
    /// field, so an AGC/MTF rewind re-decodes against the last *committed*
    /// field even when the fields in between were junk; `prevfield` cannot do
    /// that job because an invalid field has to clear it (see its clearing
    /// site). PAL's `determine_field_number` and `getLine0` both read it.
    fieldstack_prev: Option<PrevField>,
    /// PAL 8-field sequence settling state (8.0 `settle_pal_phase_id`).
    burst_phase_ref: Option<rustfft::num_complex::Complex64>,
    phase_id_measured: bool,
    phase_jump_pending: Option<i64>,
    /// Line codes of the last decoded *first* field, for VBI frame decoding.
    firstfield_linecode: Option<Vec<Option<i64>>>,
    /// (medianBurstIRE as written, inverse-MTF strength) per committed field,
    /// for the `capture_notes` chroma-correction summary.
    chroma_record: Vec<(Option<f64>, f64)>,
    lastvalidfield: [Option<WriteableField>; 2],
    /// (fields_written, readloc) of the last written field, for the analog
    /// audio A/V-sync offset (port of `LDdecode.lastFieldWritten`).
    last_written: Option<(f64, u64)>,
    /// EFM demodulator and confidence packer, carried across fields (the EFM
    /// track is continuous).
    efm: EfmProcessor,
    /// Vits metrics computed in the decode loop for the current field, reused
    /// by buildmetadata (wSNR/bPSNR don't depend on the previous field).
    cached_vits: Option<vits::VitsOutcome>,
    /// Port of `LDdecode.blackIRE`: the IRE level reported as `black16bIre`.
    /// The reference's decoder starts at 0 and `main.py` sets 7.5 for NTSC
    /// (``--NTSCJ`` leaves it at 0, which is the Japanese 0 IRE black level).
    black_ire: f64,
    frame_number: Option<i64>,
    /// Linecodes of the last valid field decoded by `scan_field` (the seek
    /// path's `prevfield`), paired with the next valid field to read a frame
    /// code exactly like `seek_getframenr`'s local `prevfield`/`curfield`.
    scan_prev_linecode: Option<Vec<Option<i64>>>,
    // CLV/CAV VBI state.
    is_clv: bool,
    early_clv: bool,
    clv_minutes: Option<i64>,
    clv_seconds: Option<i64>,
    clv_frame_num: Option<i64>,
    lead_in: bool,
    lead_out: bool,
    leadout_run: u32,
    leadout_hit: bool,
    bw_ratios: Vec<f64>,
    mtf_level: f64,
    /// Port of 8.0's DemodBlockCache: demodulated blocks keyed by block
    /// number for the current (MTF, inverse-MTF, video-EQ) parameter set.
    /// Changing MTF or rebuilding the video filters clears the cache, like
    /// the reference's parameter-keyed eviction and flush. `demod_cache_order`
    /// tracks insertion order so the cache can be FIFO-pruned to the
    /// reference's `cachesize` (256). Blocks are stored behind an `Arc` so
    /// hits and field assembly don't deep-copy ~1.3 MB per block.
    demod_cache: HashMap<u64, (f64, Arc<BlockDecode>)>,
    demod_cache_order: VecDeque<u64>,
    /// Raw MTF level the cached blocks were demodulated at (DemodBlockCache
    /// keys entries by MTF in 8.0 and evicts entries from another level).
    demod_cache_mtf: Option<u64>,
    /// Video-filter generation of the cached blocks (`spec.filters` content).
    demod_cache_filter_gen: u64,
    /// Incremented whenever `apply_video_params` rebuilds the video filters.
    filter_gen: u64,
    /// Optional dedicated thread pool for the background prefetch demod
    /// (LD_PF_POOL threads). When unset, prefetch runs on the global rayon
    /// pool and the main thread's later `par_iter` stages (downscale,
    /// dropouts, audio phase 2) join-block behind the long prefetch tasks;
    /// a dedicated pool lets both run concurrently.
    pf_pool: Option<Arc<rayon::ThreadPool>>,
    /// Small pool for the serial tail's side computations (dropout detection,
    /// stage-2 audio). These are pure, self-contained jobs whose results are
    /// only needed a few stages later, so running them here keeps the *global*
    /// pool free for the tail's own data-parallel sections (the sinc gather),
    /// which otherwise lose half their threads to the side work.
    side_pool: Arc<rayon::ThreadPool>,
    /// `--gpu` (the reference's arithmetic): the FM demodulator on an OpenCL
    /// device. `None` is the CPU kernel (and the fallback if the device fails
    /// mid-decode).
    gpu: Option<Arc<demod_gpu_exact::GpuDemodExact>>,
    /// Memo of `MTF ** mtf_level` per mtf value (keyed by f64 bits). mtf is a
    /// slowly-varying scalar — constant for thousands of fields in steady
    /// state — and the pow spectrum is a pure function of (mtf filter, mtf),
    /// so the ~ms serial complex-pow per prefetch spawn becomes a hash
    /// lookup. Pure memoization: values are identical, only the timeline
    /// moves. Bounded to the last few distinct mtf values.
    mtf_pow_memo: Arc<Mutex<HashMap<u64, Arc<Vec<Complex64>>>>>,
    /// Two most recent check_mtf levels, oldest first. Python starts the next
    /// field's decode thread *before* the current field's checkMTF runs, so a
    /// field is demodulated with a level that lags our serial loop by one
    /// check step: the field decoded at iteration k uses the level from
    /// iteration k-2. Redos always use the fresh level.
    #[allow(dead_code)]
    mtf_hist: VecDeque<f64>,
    pending_prefetch: Option<PendingPrefetch>,
    metadata: Option<MetadataFieldState>,
    output_lines: usize,
    bytes_per_field: f64,
    readlen: usize,
    readlen_first: usize,
    /// Analog audio output rate in Hz (0 disables .pcm output; negative means
    /// HSYNC-locked, matching ld-decode's `--ntsc_audio_rate`).
    analog_audio_freq: f64,
    /// Whether to produce EFM (.efm) output.
    digital_audio: bool,
    /// Leave raw EFM slices in `WriteableField::efm_raw` for the writer's
    /// `EfmProcessor` instead of demodulating on the decode thread.
    defer_efm: bool,
    /// Optional per-block demod stages (RF echo, V4300D, spur/image cancel).
    demod_extras: Arc<DemodExtras>,
    /// Stateful AC3 RF demodulator, present only when `--AC3` output is on.
    ac3_demod: Option<ac3rf::Ac3RfDemodulator>,
    /// Absolute input position fed to the AC3 demodulator so far.
    ac3_processed_samples: u64,
    /// 8.0 calibration servos and pools.
    calib: calibrate::CalibState,
    /// Reference field-job start predictor for window-mismatch rejections.
    reference_window: ReferenceWindowModel,
    /// Restart the window predictor at the next field after an engine reset.
    window_reset_pending: bool,
    /// Parity of the last committed valid field, used to seed engine resets.
    last_field_first: Option<bool>,
    /// 8.0 `use_field_jobs`: whole-field speculative jobs are enabled (-t > 1
    /// without --demod-threads-only).
    field_jobs_enabled: bool,
    /// The reference's job engine exists from the pipeline-warm commit on
    /// (`_job_engine is not None`); only then are speculation events logged.
    job_engine_active: bool,
    /// Consecutive speculative rejects since the last accepted job or engine
    /// reset; 3 in a row trigger a `resync` (8.0 `_job_rejects`).
    job_rejects: u32,
    /// Exact decode adopted a tracking trim that applies from the next field
    /// on: this field still commits, then in-flight work is discarded (8.0
    /// `_discard_ahead`).
    discard_ahead: bool,
    /// `speculation_log` rows logged since the last `take_speculation_rows`.
    spec_rows: Vec<SpeculationRow>,
}


impl Decoder {
    /// Turn on the GPU demodulator: `--gpu` runs the 8.0 demodulator with the
    /// reference arithmetic (ducc plans, numpy complex multiplies, UCRT atan2)
    /// and produces the CPU kernel's bytes. Opening the device is done eagerly
    /// so a host without OpenCL fails at start-up with a reason instead of
    /// decoding half a disc on one path and the rest on the other.
    pub fn enable_gpu(&mut self) -> Result<String, String> {
        let spec = &self.spec;
        let dspec = DemodSpecRef::with_plans(spec.freq, spec.freq_half, spec.freq_hz, spec.blocklen, &spec.filters, &self.levels);
        let dev = demod_gpu_exact::GpuDemodExact::new(&dspec).map_err(|e| format!("{e:#}"))?;
        let name = crate::opencl::Gpu::get().map(|g| g.name.clone()).unwrap_or_default();
        self.gpu = Some(Arc::new(dev));
        Ok(format!("{name} (reference arithmetic)"))
    }

    pub fn new(spec: Arc<DecoderSpec>, fdoffset: u64) -> Self {
        let output_lines = spec.output_lines();
        let bytes_per_field = spec.bytes_per_field() as f64;
        let readlen = spec.readlen();
        let readlen_first = spec.readlen_first();
        let efm = EfmProcessor {
            inner: EfmDemod::new(&spec),
            conf_packed: resolve_efm_conf_packed(&spec, true),
        };
        let levels = CalibLevels::defaults(spec.sys);
        let demod_extras = Arc::new(Self::build_demod_extras(&spec, &levels, 44100.0));
        let spec_for_calib = Arc::clone(&spec);
        // Rust always decodes in exact mode: fields use the parameters in
        // effect when they commit. With -t > 1 and block demodulation left in
        // the workers, the job-engine emulation still emits the reference's
        // speculation_log rows (window-mismatch, resync, flush, ...).
        let window_parity_t =
            spec_for_calib.linelen as f64 * spec_for_calib.sys_field_lines[0] as f64;
        let window_parity_f =
            spec_for_calib.linelen as f64 * spec_for_calib.sys_field_lines[1] as f64;
        let window_depth = crate::demod_threads() * 2 + 4;
        // 8.0 `use_field_jobs`: whole-field speculative jobs exist with more
        // than one thread and block demodulation left in the worker processes
        // (--demod-threads-only keeps it on threads instead).
        let field_jobs_enabled = crate::demod_threads() > 1
            && !spec_for_calib.demod_threads_only
            && !spec_for_calib.rf_echo_auto
            && !spec_for_calib.write_rf_tbc
            && !spec_for_calib.ac3;
        Self {
            spec,
            dbg: DbgTiming {
                demod: 0,
                asm_: 0,
                asm_insert: 0,
                asm_extend: 0,
                phase2: 0,
                prefetch: 0,
                pf_fold: 0,
                proc: 0,
                df_rest: 0,
                meta_dod: 0,
                meta_vits: 0,
                missing_blocks: 0,
                pf_blocks: 0,
                demod_calls: 0,
                demod_cpu_ns: 0,
                pf_copy: 0,
                df_resolve: 0,
                df_plan: 0,
                df_new: 0,
            },
            levels,
            fdoffset,
            fdoffset_frac: 0.0,
            fields_written: 0,
            fieldinfo: FieldInfoRing::new(),
            prevfield: None,
            fieldstack_prev2: None,
            fieldstack_prev: None,
            burst_phase_ref: None,
            phase_id_measured: false,
            phase_jump_pending: None,
            firstfield_linecode: None,
            chroma_record: Vec::new(),
            lastvalidfield: [None, None],
            last_written: None,
            efm,
            cached_vits: None,
            black_ire: 0.0,
            frame_number: None,
            scan_prev_linecode: None,
            is_clv: false,
            early_clv: false,
            clv_minutes: None,
            clv_seconds: None,
            clv_frame_num: None,
            lead_in: false,
            lead_out: false,
            leadout_run: 0,
            leadout_hit: false,
            bw_ratios: Vec::new(),
            mtf_level: 1.0,
            demod_cache: HashMap::new(),
            demod_cache_order: VecDeque::new(),
            demod_cache_mtf: None,
            demod_cache_filter_gen: 0,
            filter_gen: 0,
            // Dedicated prefetch pool: default mirrors the global pool's size
            // (so `-j` keeps meaning the total parallelism); `LD_PF_POOL=0`
            // falls back to the global pool, any other value overrides.
            pf_pool: match std::env::var("LD_PF_POOL")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n| n > 0)
            {
                Some(n) => Some(
                    Arc::new(
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(n)
                            .build()
                            .expect("failed to build prefetch pool"),
                    ),
                ),
                None if std::env::var("LD_PF_POOL")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    == Some(0) =>
                {
                    None
                }
                None => Some(
                    Arc::new(
                        rayon::ThreadPoolBuilder::new()
                            // The default thread budget is physical cores - 2;
                            // the prefetch demod is the binding stage, so give
                            // it two more workers (up to the physical-core
                            // count on the 8-core reference box; more than 8
                            // workers measured worse).
                            .num_threads((crate::demod_threads() + 2).min(8))
                            .build()
                            .expect("failed to build prefetch pool"),
                    ),
                ),
            },
            side_pool: Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(
                        std::env::var("LD_SIDE_POOL")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .filter(|&n| n > 0)
                            .unwrap_or_else(|| (crate::demod_threads() / 2).clamp(2, 8)),
                    )
                    .build()
                    .expect("failed to build side pool"),
            ),
            mtf_hist: VecDeque::from([1.0, 1.0]),
            mtf_pow_memo: Arc::new(Mutex::new(HashMap::new())),
            gpu: None,
            pending_prefetch: None,
            metadata: None,
            output_lines,
            bytes_per_field,
            readlen,
            readlen_first,
            analog_audio_freq: 44100.0,
            digital_audio: true,
            defer_efm: false,
            demod_extras,
            ac3_demod: None,
            ac3_processed_samples: 0,
            calib: calibrate::CalibState::new(&spec_for_calib),
            reference_window: ReferenceWindowModel::new(
                window_parity_t,
                window_parity_f,
                window_depth,
            ),
            window_reset_pending: false,
            last_field_first: None,
            field_jobs_enabled,
            job_engine_active: false,
            job_rejects: 0,
            discard_ahead: false,
            spec_rows: Vec::new(),
        }
    }

    fn build_demod_extras(
        spec: &DecoderSpec,
        levels: &CalibLevels,
        analog_audio_freq: f64,
    ) -> DemodExtras {
        let dspec = DemodSpecRef::with_plans(
            spec.freq,
            spec.freq_half,
            spec.freq_hz,
            spec.blocklen,
            &spec.filters,
            levels,
        );
        let mut extras = DemodExtras::default();
        if spec.rf_echo_auto {
            extras.echo = Some(Mutex::new(rf_echo::RfEcho::auto(spec.blocklen)));
        } else if !spec.rf_echo_taps.is_empty() {
            extras.echo = Some(Mutex::new(rf_echo::RfEcho::manual(
                &spec.rf_echo_taps,
                spec.blocklen,
            )));
        }
        if spec.pal_v4300d {
            extras.v4300d = Some(spur_cancel::V4300d::new(&dspec));
        }
        if spec.audio_carrier_cancel {
            extras.audio_carrier_cancel = Some(spur_cancel::AudioCarrierCancel::new(
                &dspec,
                spec.ac3,
                spec.sys.ire0,
                spec.sys.hz_ire,
            ));
        }
        if spec.pal_audio_image_cancel && analog_audio_freq != 0.0 && spec.sys.pal {
            extras.image_cancel = Some(Mutex::new(image_cancel::PalImageCancel::new(
                &dspec,
                true,
                spec.sys.ire0,
                spec.sys.hz_ire,
            )));
        }
        extras
    }

    /// Configure the analog audio output rate (Hz; 0 disables .pcm output).
    pub fn set_analog_audio(&mut self, freq: f64) {
        self.analog_audio_freq = freq;
        self.demod_extras =
            Arc::new(Self::build_demod_extras(&self.spec, &self.levels, freq));
    }

    /// Enable the `--AC3` symbol output (the RF demodulator runs statefully in
    /// `writeout` order whenever `--AC3` is set and the sidecar is enabled).
    pub fn set_ac3_output(&mut self, enabled: bool) {
        if enabled && self.ac3_demod.is_none() {
            self.ac3_demod = Some(ac3rf::Ac3RfDemodulator::new(self.spec.freq_hz));
            self.ac3_processed_samples = 0;
        }
    }

    /// Enable/disable EFM output.
    pub fn set_digital_audio(&mut self, enabled: bool) {
        self.digital_audio = enabled;
    }

    /// Defer EFM demodulation to an `EfmProcessor` fed in `decode()` output
    /// order (used by the CLI writer thread).
    pub fn set_defer_efm(&mut self, enabled: bool) {
        self.defer_efm = enabled;
    }

    /// Port of the `lastfieldwritten` analog-audio A/V sync offset: how far
    /// into the current field's audio the previous write ended, so consecutive
    /// fields stay sample-aligned.
    fn audio_offset(&self, field: &Field, last_written: Option<(f64, u64)>) -> f64 {
        let Some((last_count, last_loc)) = last_written else {
            return 0.0;
        };
        if self.analog_audio_freq < 16000.0 {
            return 0.0;
        }
        let rf_samples_per_field = self.spec.freq_hz / (self.spec.sys_fps * 2.0);
        let read_gap = (field.readloc as f64 - last_loc as f64) / rf_samples_per_field;
        let field_number = (last_count + read_gap).round_ties_even();
        let mut linecount = (self.spec.sys_field_lines[0] + self.spec.sys_field_lines[1]) as f64
            * (field_number / 2.0).floor();
        if !field.is_first_field() {
            linecount += self.spec.sys_field_lines[0] as f64;
        }
        let samples_per_line = (self.spec.sys_line_period / 1e6) / (1.0 / self.analog_audio_freq);
        let audsamp_count = linecount * samples_per_line;
        let audsamp_offset = audsamp_count - audsamp_count.floor();
        let out = if audsamp_offset > 0.5 {
            (1.0 - audsamp_offset) * (1.0 / self.analog_audio_freq)
        } else {
            -audsamp_offset * (1.0 / self.analog_audio_freq)
        };
        out
    }

    pub fn spec(&self) -> &DecoderSpec {
        &self.spec
    }

    fn fdoffset_abs(&self) -> f64 {
        self.fdoffset as f64 + self.fdoffset_frac
    }

    fn advance_fdoffset(&mut self, offset: f64) {
        let advanced = self.fdoffset_frac + offset;
        let whole = advanced.floor();
        self.fdoffset = self.fdoffset.saturating_add_signed(whole as i64);
        self.fdoffset_frac = advanced - whole;
    }

    /// Decode fields from the window `data` (absolute samples starting at
    /// `data_start`). Returns (earliest input offset no longer needed, fields
    /// produced). `final_chunk` marks the true end of input.
    fn set_fdoffset_abs(&mut self, v: f64) {
        let fl = v.floor();
        self.fdoffset = fl as u64;
        self.fdoffset_frac = v - fl;
    }

    /// A speculative field was skipped or failed before commit: drop its
    /// pending prediction and restart the window predictor from truth once
    /// the chain advances again.
    fn cancel_reference_window(&mut self) {
        if self.reference_window.active {
            self.reference_window.cancel_field();
            self.window_reset_pending = true;
        }
    }

    /// 8.0 `_log_speculation`: a DEBUG line plus a `speculation_log` row keyed
    /// to the field about to be committed (`fields_written`, `int(fdoffset)`).
    fn log_speculation(&mut self, reason: &'static str, detail: String) {
        let field_id = self.fields_written;
        let file_loc = self.fdoffset;
        let suffix = if detail.is_empty() {
            String::new()
        } else {
            format!(": {detail}")
        };
        tracing::debug!("speculation {reason} at field {field_id} (loc {file_loc}){suffix}");
        self.spec_rows.push(SpeculationRow {
            field_id,
            file_loc,
            reason,
            detail,
        });
    }

    /// A speculative job was rejected: log it and count it toward 8.0's
    /// 3-consecutive-reject `resync`, which pauses the engine so the next
    /// field resets the window model from truth.
    fn reject_speculation(&mut self, reason: &'static str, detail: String) {
        self.log_speculation(reason, detail);
        self.job_rejects += 1;
        if self.job_rejects >= 3 {
            self.log_speculation(
                "resync",
                "3 consecutive rejects - restarting speculation from the committed chain"
                    .to_string(),
            );
            self.window_reset_pending = true;
        }
    }

    /// 8.0 `_flush_pipeline` for the job engine: every redo discards the
    /// fields in flight (`flush`).
    fn flush_speculation(&mut self) {
        if !self.job_engine_active {
            return;
        }
        let detail = format!(
            "decoder parameters changed (mtf now {:.4}) - discarding all in-flight speculation",
            self.mtf_level
        );
        self.log_speculation("flush", detail);
        self.window_reset_pending = true;
    }

    /// 8.0 `_adopt_from_next_field`: discard the fields decoded ahead under
    /// the old tracking trim once this field commits.
    pub(crate) fn adopt_from_next_field(&mut self) {
        self.discard_ahead = true;
    }

    /// `speculation_log` rows logged since the last call, in log order.
    pub fn take_speculation_rows(&mut self) -> Vec<SpeculationRow> {
        std::mem::take(&mut self.spec_rows)
    }

    /// Decode one field at `start`.
    fn decode_one(
        &mut self,
        data: &[f32],
        data_start: u64,
        final_chunk: bool,
        start: f64,
        prevfield: Option<PrevField>,
        independent: bool,
        wide: bool,
    ) -> Result<DecodeOne> {
        let (mtf_level, spec, filter_gen, imtf_strength, video_eq_auto) = (
            self.mtf_level,
            Arc::clone(&self.spec),
            self.filter_gen,
            self.calib.imtf_strength,
            self.calib.video_eq_auto.clone(),
        );
        let assembled = self.assemble_field(
            data,
            data_start,
            final_chunk,
            start,
            prevfield,
            false,
            mtf_level,
            wide,
            spec,
            filter_gen,
            true,
        )?;
        match assembled {
            AssembleOutcome::NeedData(n) => Ok(DecodeOne::NeedData(n)),
            AssembleOutcome::Eof => Ok(DecodeOne::Eof),
            AssembleOutcome::Field(a) => {
                let start2 = a.start;
                let truncated = a.truncated;
                let (mut field, offset) =
                    self.finish_field(a, imtf_strength, video_eq_auto, true)?;
                if !field.valid && truncated {
                    return Ok(DecodeOne::Eof);
                }
                if independent {
                    field.trust_window = true;
                }
                Ok(DecodeOne::Field(field, offset, start2))
            }
        }
    }

    /// Stage 2: video downscale, per-field metrics and VITS servo measures.
    fn stage2(&mut self, field: &mut Field) -> Result<(vits::VitsOutcome, calibrate::VitsMeasures)> {
        let audio_offset = self.audio_offset(field, self.last_written);
        field.downscale(
            self.output_lines,
            self.spec.sys_outlinelen,
            0,
            true,
            self.analog_audio_freq,
            audio_offset,
            &self.side_pool,
            None,
        )?;
        let field_ref: &Field = field;
        let two_t_servo = self.calib.mtf_2t_servo;
        // Both jobs are pure reads of the field. Running them through the
        // rayon pool (instead of one after the other) keeps the per-thread
        // FFT plan cache warm and cuts the stage's wall time.
        let (metrics, measures) = rayon::join(
            || vits::compute_vits_metrics(&self.spec, field_ref, None),
            || calibrate::stage2_measures(two_t_servo, field_ref),
        );
        Ok((metrics, measures))
    }

    /// Decode fields from the window `data` (absolute samples starting at
    /// `data_start`). Returns (earliest input offset no longer needed, fields
    /// produced). `final_chunk` marks the true end of input.
    pub fn decode(
        &mut self,
        data: &[f32],
        data_start: u64,
        final_chunk: bool,
    ) -> Result<(u64, Vec<WriteableField>)> {
        let mut output: Vec<WriteableField> = Vec::new();
        let mut warmup_ended = "field limit reached";

        // Reference decoder.py gates the warm-up on `fields_written == 0 and
        // not deemp_calibrated`; with --no_auto_chroma or an explicit
        // --deemp_strength the servo starts calibrated, so no warm-up runs
        // and the first fields are written with the user's parameters.
        let entry: calibrate::PendingEntry = if (!self.calib.warmup_done && !self.calib.deemp_calibrated)
            || self.calib.warmup_run.is_some()
        {
            let mut run = if let Some(r) = self.calib.warmup_run.take() {
                r
            } else {
                // Decode the entry field (skipping invalid fields).
                let mut field;
                let offset;
                let mut start;
                loop {
                    start = self.fdoffset_abs();
                    let (prev, independent) = if self.calib.pipeline_warm {
                        (None, true)
                    } else {
                        (self.prevfield.clone(), false)
                    };
                    let wide = prev.is_none() && !independent;
                    match self.decode_one(data, data_start, final_chunk, start, prev, independent, wide)? {
                        DecodeOne::NeedData(n) => return Ok((n, output)),
                        DecodeOne::Eof => return Ok((self.fdoffset, output)),
                        DecodeOne::Field(f, o, _) => {
                            if !f.valid {
                                let adv = o.unwrap_or(0.0);
                                self.set_fdoffset_abs(start + adv);
                                self.prevfield = None;
                                continue;
                            }
                            field = f;
                            offset = o;
                            break;
                        }
                    }
                }
                let adv = offset.unwrap_or(0.0);
                self.set_fdoffset_abs(start + adv);
                let (metrics, measures) = self.stage2(&mut field)?;
                let mtf0 = self.mtf_level;
                let strength0 = self.calib.imtf_strength;
                let veq0 = self.calib.video_eq_auto.clone();
                let pos = start + adv;
                let prev = Some(field.to_prevfield_clone());
                let min_fields = (self.spec.calibration_frames as usize) * 2;
                let budget_left = if min_fields > 0 {
                    min_fields + calibrate::WARMUP_MAX_FIELDS
                } else {
                    40
                };
                if self.calib.warmup_min_fields > 0 {
                    tracing::info!(
                        "Calibration pass: decoding at least {} frames ahead to settle the decoder's calibration before the first frame is written",
                        self.calib.warmup_min_fields / 2
                    );
                }
                calibrate::WarmupRun {
                    entry: calibrate::PendingEntry {
                        field,
                        metrics,
                        measures,
                        start,
                        offset: adv,
                        redos: 0,
                        force_redo: false,
                        independent: false,
                    },
                    prev,
                    pos,
                    stable: 0,
                    seen: 0,
                    budget_left,
                    agc_moved: false,
                    mtf0,
                    strength0,
                    veq0,
                }
            };
            // 8.0 `_commit_entry` sets `_servo_pos` before `_calibration_warmup`:
            // the servos' clock must be the committed entry's position during
            // the warm-up too (it anchors the rate-limit window for the
            // flat-band publish that the warm-up performs).
            self.calib.servo_pos = run.entry.start + run.entry.offset;

            loop {
                if run.budget_left == 0 {
                    break;
                }
                if self.warmup_should_stop(run.stable, run.seen) {
                    warmup_ended = "settled";
                    break;
                }
                run.budget_left -= 1;
                let prev = run.prev.clone();
                let start = run.pos;
                let (p2, indep) = if self.calib.pipeline_warm {
                    (None, true)
                } else {
                    (prev, false)
                };
                let wide = p2.is_none() && !indep;
                match self.decode_one(data, data_start, final_chunk, start, p2, indep, wide)? {
                    DecodeOne::NeedData(_) => {
                        self.calib.warmup_run = Some(run);
                        return Ok((data_start, output));
                    }
                    DecodeOne::Eof => {
                        warmup_ended = "end of input";
                        break;
                    }
                    DecodeOne::Field(mut nf, off, _) => {
                        let adv = off.unwrap_or(0.0);
                        run.pos += adv;
                        if !nf.valid {
                            continue;
                        }
                        let (metrics, measures) = self.stage2(&mut nf)?;
                        self.warmup_field_step(
                            &mut nf,
                            &metrics,
                            &measures,
                            &mut run.stable,
                            &mut run.seen,
                            if self.is_clv { 900 } else { 30 },
                            &mut run.agc_moved,
                        );
                        run.prev = Some(nf.to_prevfield());
                    }
                }
            }
            self.finish_warmup();
            let full_pass = self.calib.warmup_min_fields > 0;
            let veq = match self.calib.video_eq_auto.as_deref() {
                None => "none".to_string(),
                Some(list) => {
                    let parts: Vec<String> = list
                        .iter()
                        .filter(|(_, db)| *db != 0.0)
                        .map(|(f, db)| format!("{:.2}MHz:{:+.2}dB", f / 1.0e6, db))
                        .collect();
                    if parts.is_empty() {
                        "flat".to_string()
                    } else {
                        parts.join(" ")
                    }
                }
            };
            let dg = if self.calib.chroma_dg_slope == 0.0 {
                "off".to_string()
            } else {
                format!("{:+.5}/IRE", self.calib.chroma_dg_slope)
            };
            tracing::info!(
                "{} {} after {:.1} frames - MTF level {:.3}, chroma strength {:.3}, video EQ {}, chroma DG {}",
                if full_pass { "Calibration pass:" } else { "Calibrating..." },
                warmup_ended,
                run.seen as f64 / 2.0,
                self.mtf_level,
                self.calib.imtf_strength,
                veq,
                dg
            );
            let changed = run.agc_moved
                || self.calib.imtf_strength != run.strength0
                || self.mtf_level != run.mtf0
                || self.calib.video_eq_auto != run.veq0;
            let mut entry = run.entry;
            entry.force_redo = changed;
            self.calib.warmup_done = true;
            entry
        } else {
            // Normal chain advance (8.0 `_advance_chain`): once the
            // pipeline is warm fields decode independently from their own
            // sync structure, anchored to the previous field, and repaired
            // with that anchor when the independent decode fails. After a
            // dropped field there is no anchor, so the next attempt uses the
            // wide re-acquisition window (`readlen_first`).
            let mut repaired = false;
            loop {
                let start = self.fdoffset_abs();
                let unanchored = self.calib.pipeline_warm && self.prevfield.is_some();
                let independent = unanchored && !repaired;
                let prev = if independent {
                    None
                } else {
                    self.prevfield.clone()
                };
                let wide = self.prevfield.is_none();
                // Reference field-job mode: after the pipeline-warm commit the
                // job engine exists and every field is a speculative job whose
                // block-quantized window is checked against the true chain
                // start (8.0 `_accept_job`). The deterministic window model
                // stands in for the threaded dispatcher; a mismatch is the
                // reference's `window-mismatch` reject (logged in the exact
                // DB schema's `speculation_log`).
                let mut window_detail: Option<String> = None;
                if self.job_engine_active && independent {
                    if self.window_reset_pending || !self.reference_window.active {
                        let next_is_first = match self.last_field_first {
                            Some(first) => !first,
                            None => true,
                        };
                        self.reference_window.reset(start, next_is_first);
                        self.window_reset_pending = false;
                        self.job_rejects = 0;
                    }
                    let predicted = self.reference_window.begin_field(start);
                    let (predicted_block, true_block) = window_blocks(
                        start,
                        predicted,
                        self.spec.blockcut,
                        self.spec.blocklen,
                    );
                    if predicted_block != true_block {
                        window_detail = Some(window_mismatch_text(predicted_block, true_block));
                    }
                }
                match self.decode_one(
                    data,
                    data_start,
                    final_chunk,
                    start,
                    prev,
                    independent,
                    wide,
                )? {
                    DecodeOne::NeedData(n) => return Ok((n, output)),
                    DecodeOne::Eof => return Ok((self.fdoffset, output)),
                    DecodeOne::Field(mut f, o, _) => {
                        let adv = o.unwrap_or(0.0);
                        if !f.valid {
                            if independent {
                                // 8.0 `_accept_job`: an invalid field is
                                // logged as `invalid-field` even when the
                                // window also differs.
                                if self.job_engine_active {
                                    self.reject_speculation(
                                        "invalid-field",
                                        "worker could not decode a field here".to_string(),
                                    );
                                }
                                // 8.0: give the anchored decode a chance at the
                                // same position before skipping the field.
                                repaired = true;
                                continue;
                            }
                            self.cancel_reference_window();
                            self.set_fdoffset_abs(start + adv);
                            self.prevfield = None;
                            repaired = false;
                            continue;
                        }
                        if independent {
                            if let Some(detail) = window_detail.clone() {
                                self.reject_speculation("window-mismatch", detail);
                            }
                            let mut problems: Vec<String> = Vec::new();
                            let ok = if let Some(pf) = self.prevfield.as_ref() {
                                let prev_end = pf.readloc as f64
                                    + pf.linelocs
                                        .get(pf.linecount)
                                        .copied()
                                        .unwrap_or(0.0);
                                // 8.0 `_accept_job`'s `chain-validation` detail.
                                if f.sync_confidence < 50 {
                                    problems.push(format!("sync_conf {}", f.sync_confidence));
                                }
                                if pf.is_first_field == f.is_first_field() {
                                    problems.push("parity repeat".to_string());
                                }
                                match f.line0loc {
                                    None => problems.push("no line 0".to_string()),
                                    Some(l0) => {
                                        let delta = ((f.readloc as f64 + l0) - prev_end)
                                            / self.spec.linelen as f64;
                                        if delta.abs() > 2.0 {
                                            problems.push(format!("line 0 off by {delta:+.1} lines"));
                                        }
                                    }
                                }
                                problems.is_empty()
                            } else {
                                true
                            };
                            if !ok {
                                if self.job_engine_active && window_detail.is_none() {
                                    let detail = if problems.is_empty() {
                                        "unknown".to_string()
                                    } else {
                                        problems.join(", ")
                                    };
                                    self.reject_speculation("chain-validation", detail);
                                }
                                // 8.0: repair with the previous field as anchor
                                // before accepting the independent decode.
                                repaired = true;
                                continue;
                            } else if window_detail.is_none() {
                                // 8.0 `_readfield_jobs`: only an accepted job
                                // clears the consecutive-reject counter (a
                                // window-mismatch reject decodes inline too,
                                // but is not an acceptance).
                                self.job_rejects = 0;
                            }
                        }
                        self.set_fdoffset_abs(start + adv);
                        let (metrics, measures) = self.stage2(&mut f)?;
                        let entry = calibrate::PendingEntry {
                            field: f,
                            metrics,
                            measures,
                            start,
                            offset: adv,
                            redos: 0,
                            force_redo: false,
                            independent,
                        };
                        self.calib.servo_pos = entry.start + entry.offset;
                        break entry;
                    }
                }
            }
        };

        // Calibration + bounded redos.
        let mut entry = entry;
        // 8.0 `_commit_entry` starts with `_discard_ahead = False`: only a
        // tracking trim adopted on this field discards the fields ahead.
        self.discard_ahead = false;
        let mut redos = entry.redos;
        self.calib.servo_pos = entry.start + entry.offset;
        loop {
            let force = entry.force_redo;
            let calibrated = if force {
                false
            } else {
                self.calibrate_field(&entry.field, &entry.metrics, &entry.measures, redos)
            };
            if self.calib.last_spec_hard_reset {
                self.window_reset_pending = true;
            }
            let redo = force || calibrated;
            entry.force_redo = false;
            if redos >= 2 || !redo {
                if redos == 0 {
                    self.calib.fields_since_redo += 1;
                }
                break;
            }
            redos += 1;
            entry.redos = redos;
            // 8.0 `_commit_entry` calls `_flush_pipeline()` on every redo:
            // discard the fields decoded ahead under the old parameters.
            self.flush_speculation();
            // 8.0 `_restart_workers()`: an AGC change while the job engine is
            // running logs the worker restart (threads here share the spec, so
            // only the reference's INFO record is emitted).
            if self.calib.agc_adjusted_last && self.job_engine_active {
                tracing::info!("decoder parameters adjusted - restarting worker processes");
            }
            self.calib.fields_since_redo = 0;
            self.join_pending_prefetch();
            self.demod_cache.clear();
            self.demod_cache_order.clear();
            let redo_prev_orig = self.fieldstack_prev.clone();
            let redo_wide = redo_prev_orig.is_none();
            let redo_prev = if entry.independent { None } else { redo_prev_orig };
            match self.decode_one(data, data_start, final_chunk, entry.start, redo_prev, entry.independent, redo_wide)? {
                DecodeOne::NeedData(n) => return Ok((n, output)),
                DecodeOne::Eof => return Ok((self.fdoffset, output)),
                DecodeOne::Field(mut f2, o2, _) => {
                    if !f2.valid || o2.is_none() {
                        tracing::warn!(
                            "Field could not be re-decoded after parameter adjustment - skipping"
                        );
                        self.cancel_reference_window();
                        let skip = if o2.is_some() { o2.unwrap_or(0.0) } else { self.spec.linelen as f64 * 200.0 };
                        self.set_fdoffset_abs(entry.start + skip);
                        self.fieldstack_prev = None;
                        self.last_field_first = None;
                        return Ok((self.fdoffset, output));
                    }
                    let adv = o2.unwrap_or(0.0);
                    self.set_fdoffset_abs(entry.start + adv);
                    self.calib.servo_pos = entry.start + adv;
                    let (m2, ms2) = self.stage2(&mut f2)?;
                    entry.field = f2;
                    entry.offset = adv;
                    entry.metrics = m2;
                    entry.measures = ms2;
                }
            }
        }

        // 8.0 `_commit_entry`: an exact decode that adopted a tracking trim on
        // this field discards what was decoded ahead and restarts the chain
        // just past it (fdoffset already stands at the field's end).
        if self.discard_ahead {
            self.discard_ahead = false;
            self.flush_speculation();
        }
        let mut field = entry.field;
        let field_first = field.is_first_field();
        if self.job_engine_active && self.reference_window.active && !self.window_reset_pending {
            self.reference_window
                .finish_field(entry.start, entry.start + entry.offset, field_first);
        }
        self.last_field_first = Some(field_first);
        let fieldlength = if field.linelocs.len() > self.output_lines && field.inlinelen > 0 {
            (field.linelocs[self.output_lines] - field.linelocs[0]) / field.inlinelen as f64
        } else {
            0.0
        };
        if field.sync_confidence < 50
            && !inrange(
                fieldlength,
                self.output_lines as f64 - 2.0,
                self.output_lines as f64 + 2.0,
            )
        {
            tracing::warn!(
                "WARNING: Possible player skip detected - check output"
            );
        }

        // Pipeline warm gate (one-way). The job engine is created at this
        // transition: jobs before this point were not field jobs.
        if !self.calib.pipeline_warm {
            let warm = self.calib.deemp_calibrated
                && self.fields_written >= 2
                && self.calib.fields_since_redo >= 5
                && (self.bw_ratios.len() >= 10 || self.fields_written >= 60);
            if warm {
                self.window_reset_pending = true;
                // 8.0 `_start_job_engine()`: the job engine is created at this
                // commit (dirty), so the next field is its first job.
                if self.field_jobs_enabled {
                    self.job_engine_active = true;
                }
            }
            self.calib.pipeline_warm = warm;
        }

        self.cached_vits = Some(entry.metrics);
        self.metadata = Some(MetadataFieldState {
            out_scale: field.out_scale,
            outlinecount: field.outlinecount,
        });

        // Only write a FirstField first.
        if self.fieldinfo.is_empty() && !field.is_first_field() {
            let cur = field.to_prevfield();
            self.fieldstack_prev2 = self.prevfield.replace(cur);
            self.fieldstack_prev = self.prevfield.clone();
            return Ok((self.fdoffset, output));
        }

        // 8.0 commit_field: a field whose burst structure could not measure
        // its sequence position continues from the last committed field when
        // anchored to it (the anchor snapshot may be one pipeline step stale),
        // then the PAL 8-field sequence settles against the committed fields.
        if field.phase_id_fallback && !self.fieldinfo.is_empty() {
            let anchored_to_last = match &field.prevfield {
                None => true,
                Some(anchor) => self
                    .fieldinfo
                    .last()
                    .map_or(true, |last| last.file_loc == anchor.startloc),
            };
            if anchored_to_last {
                let last_phase = self
                    .fieldinfo
                    .last()
                    .map_or(0, |last| last.field_phase_id);
                let nphase = last_phase + 1;
                field.field_phase_id = if nphase > self.spec.sys_field_phases as i64 {
                    1
                } else {
                    nphase
                };
            }
        }
        self.settle_pal_phase_id(&mut field);
        let (fi, need_filler) = self.buildmetadata(&mut field)?;
        // Chroma DG is applied to the raw picture at write time with the
        // current calibration key (exact mode).
        let write_dg = ChromaDgKey {
            slope: self.calib.chroma_dg_slope,
            phase: self.calib.chroma_dg_phase,
            vsync_ire: self.levels.vsync_ire,
            luma_gain: self.calib.luma_level_gain,
        };
        let mut chroma_dg_output = None;
        let output_picture = Arc::new(if !field.dspicture_out.is_empty() {
            field.dspicture_out.clone()
        } else {
            field.dspicture.clone()
        });
        let (luma, cvbs) = if self.spec.output_cvbs {
            let picture = Arc::clone(&output_picture);
            let ppoly = if self.spec.sys.pal {
                Some(Arc::new(field.wow_ppoly()?))
            } else {
                None
            };
            let demod = if self.spec.sys.pal {
                let cleaned = field
                    .image_cleaned_demod()
                    .unwrap_or_else(|| field.data.video.demod.clone());
                Some(Arc::new(cleaned))
            } else {
                None
            };
            let cf = CvbsField {
                picture: Arc::clone(&picture),
                demod,
                ppoly,
                inlinelen: field.inlinelen,
                lineoffset: field.lineoffset,
                is_first_field: field.is_first_field(),
                out_scale: field.out_scale,
                wow_smoothing: self.spec.wow_level_adjust_smoothing,
                levels: self.levels.clone(),
                output_zero: self.spec.sys_output_zero as f64,
                outfreq: self.spec.sys_outfreq,
                pal: self.spec.sys.pal,
                dg_slope: self.calib.chroma_dg_slope,
                dg_phase: self.calib.chroma_dg_phase,
                luma_gain: self.calib.luma_level_gain,
            };
            (LumaOutput::Encoded(picture), Some(cf))
        } else if write_dg.active() {
            chroma_dg_output = Some(chroma_dg::ChromaDgOutput {
                out_scale: field.out_scale,
                vsync_ire: write_dg.vsync_ire,
                output_zero: self.spec.sys_output_zero as f64,
                outfreq: self.spec.sys_outfreq,
                slope: write_dg.slope,
                phase: write_dg.phase,
                luma_gain: write_dg.luma_gain,
            });
            (LumaOutput::Encoded(output_picture), None)
        } else {
            (LumaOutput::Encoded(output_picture), None)
        };
        let cur = field.to_prevfield();
        self.fieldstack_prev2 = self.prevfield.replace(cur);
        self.fieldstack_prev = self.prevfield.clone();
        let idx = usize::from(field.is_first_field());
        let mut wf = WriteableField::new(fi, luma);
        wf.audio = std::mem::take(&mut field.dsaudio);
        wf.efm_raw = std::mem::take(&mut field.efmout);
        wf.efm_token = 0;
        wf.chroma_dg_output = chroma_dg_output;
        wf.linelocs = field.linelocs.clone();
        wf.decoded_imtf_strength = field.decoded_imtf_strength;
        wf.cvbs = cvbs;
        wf.rf_tbc = if self.spec.write_rf_tbc {
            field.rf_tbc()
        } else {
            Vec::new()
        };
        if self.ac3_demod.is_some() {
            let raw = Arc::new(std::mem::take(&mut field.data.input));
            wf.ac3_input = Some((raw, field.readloc));
        }
        self.lastvalidfield[idx] = Some(wf);

        if need_filler {
            if self.lastvalidfield[1 - idx].is_some() {
                if let Some(other) = self.lastvalidfield[1 - idx].clone() {
                    output.push(self.writeout(other)?);
                }
                if let Some(current) = self.lastvalidfield[idx].clone() {
                    output.push(self.writeout(current)?);
                }
            }
        } else if let Some(current) = self.lastvalidfield[idx].clone() {
            self.last_written = Some((self.fields_written as f64, current.info.file_loc));
            output.push(self.writeout(current)?);
        }

        if self.lead_out {
            return Ok((self.fdoffset, output));
        }
        if std::env::var_os("LD_TIMING").is_some() {
            crate::teeprintln!(
                "TIMING fw={} df_rest={:.2} pf_fold={:.2} demod={:.2} asm={:.2} phase2={:.2} prefetch={:.2} proc={:.2} missing={} pfblocks={} df_resolve={:.2} df_new={:.2}",
                self.fields_written,
                self.dbg.df_rest as f64 / 1e6,
                self.dbg.pf_fold as f64 / 1e6,
                self.dbg.demod as f64 / 1e6,
                self.dbg.asm_ as f64 / 1e6,
                self.dbg.phase2 as f64 / 1e6,
                self.dbg.prefetch as f64 / 1e6,
                self.dbg.proc as f64 / 1e6,
                self.dbg.missing_blocks,
                self.dbg.pf_blocks,
                self.dbg.df_resolve as f64 / 1e6,
                self.dbg.df_new as f64 / 1e6
            );
        }
        Ok((self.fdoffset, output))
    }

    /// Insert one demodulated block into the cache with Python's DemodCache
    /// semantics (memo + FIFO order). Identical across the window, serial
    /// prefetch and async-fold paths so the cache state each field observes
    /// never depends on which path inserted.
    fn cache_insert(&mut self, bnum: u64, mtf: f64, bd: BlockDecode) -> Arc<BlockDecode> {
        if std::env::var_os("LD_DUMP_CACHE").is_some() {
            use std::io::Write;
            if let Some(p) = std::env::var_os("LD_DUMP_CACHE") {
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(f, "{} {:.17}", bnum, mtf);
                }
            }
        }
        let arc = Arc::new(bd);
        self.demod_cache.insert(bnum, (mtf, Arc::clone(&arc)));
        self.demod_cache_order.push_back(bnum);
        arc
    }

    /// FIFO-prune the cache to Python's `cachesize` (256).
    fn prune_cache(&mut self) {
        while self.demod_cache_order.len() > 256 {
            if let Some(old) = self.demod_cache_order.pop_front() {
                self.demod_cache.remove(&old);
            }
        }
    }

    /// Wait for an in-flight background prefetch and throw its results away.
    /// The worker's inputs/results are not needed after a redo flush or at
    /// shutdown, but the thread must finish before this decoder (and the FFT
    /// plan cache it uses) can go away. Without this, a detached prefetch
    /// could still be demodulating when the process tears down C++ statics.
    fn join_pending_prefetch(&mut self) {
        if let Some(p) = self.pending_prefetch.take() {
            let _ = p.recv.recv();
        }
    }

    /// Fold the previous field's background prefetch results into the cache.
    /// Called at the top of every `decode_field`, before the redo flush and
    /// before any window lookup, so the cache is always in the state the
    /// serial schedule would have produced (window inserts of field k, then
    /// prefetch inserts of field k, in that order).
    fn fold_pending_prefetch(&mut self) {
        let Some(p) = self.pending_prefetch.take() else {
            return;
        };
        let same_params = self.demod_cache_filter_gen == p.filter_gen
            && self.demod_cache_mtf == Some(p.mtf.to_bits());
        match p.recv.recv() {
            Ok(results) if same_params => {
                for (bnum, bd) in results {
                    self.cache_insert(bnum, p.mtf, bd);
                }
                self.prune_cache();
            }
            Ok(_) => {}
            Err(_) => {
                // The worker panicked; the blocks are simply not cached and
                // get demodulated on demand like any other miss.
            }
        }
    }

    /// Demodulate and process one field starting at absolute sample offset
    /// `start`.
    #[allow(unused_assignments)]
    fn assemble_field(
        &mut self,
        data: &[f32],
        data_start: u64,
        final_chunk: bool,
        start: f64,
        prevfield: Option<PrevField>,
        redo: bool,
        mtf_level: f64,
        wide: bool,
        spec: Arc<DecoderSpec>,
        filter_gen: u64,
        compute_rf_std: bool,
    ) -> Result<AssembleOutcome> {
        let readlen = if wide { self.readlen_first } else { self.readlen };
        let t_df0 = std::time::Instant::now();
        self.dbg.pf_fold = 0;
        let t_fold0 = std::time::Instant::now();
        self.fold_pending_prefetch();
        self.dbg.pf_fold = t_fold0.elapsed().as_nanos() as u64;
        // Owned Arc so the `&mut self` cache methods below don't fight this
        // borrow; the refcount bump per field is negligible.
        if redo {
            // Python's `flush_demod` on forceredo: drop every cached demod so
            // the whole window is re-demodulated at the current MTF.
            self.join_pending_prefetch();
            self.demod_cache.clear();
            self.demod_cache_order.clear();
            self.demod_cache_mtf = None;
        }
        // 8.0's DemodBlockCache keys entries by (block, mtf, imtf, veq) and
        // evicts entries from other parameter sets; the serial path
        // recomputes them. A block demodulated with another MTF level or
        // another video-filter generation must not be reused.
        let mtf_key = mtf_level.to_bits();
        if self.demod_cache_mtf != Some(mtf_key) || self.demod_cache_filter_gen != filter_gen {
            self.demod_cache.clear();
            self.demod_cache_order.clear();
            self.demod_cache_mtf = Some(mtf_key);
            self.demod_cache_filter_gen = filter_gen;
        }

        // Port of `decodefield`: `readloc` and `numblocks` use the LDdecode
        // `self.blocksize` field, which equals `rf.blocklen` (32768), while the
        // DemodCache internally re-floors the request onto ITS `blocksize`
        // (blocklen - blockcut - blockcut_end = 31712) grid. Keeping the two
        // grids separate matters: the blocklen-floored begin plus the
        // DemodCache's ceil-to-blocksize expansion reads one extra block
        // (31 here) that a pure-blocksize computation misses.
        let blocklen = spec.blocklen as u64;
        let blocksize = spec.blocksize as u64;
        let readloc = ((start - spec.blockcut as f64) as i64).max(0) as u64;
        let readloc_block = (readloc / blocklen) as usize;
        let numblocks = (readlen as u64 / blocklen) + 2;
        let begin = readloc_block as u64 * blocklen;
        if std::env::var_os("LD_DBG_ALL").is_some() {
            crate::teeprintln!("DBG start={:.1} fdoffset={} readloc={} readloc_block={} begin={} blocklen={} blocksize={} readlen={} data_start={} window_len={} final={}",
                start, self.fdoffset, readloc, readloc_block, begin, spec.blocklen, spec.blocksize, readlen, data_start, data.len(), final_chunk);
        }
        // DemodCache.read(begin, numblocks * blocklen): block b sits at
        // `b * blocksize` for b in [begin/blocksize, end/blocksize].
        let first_block = (begin / blocksize) as usize;
        let end = begin + numblocks as u64 * blocklen;
        let mut numblocks_read = (end / blocksize) as usize - first_block + 1;
        let block_begin = first_block as u64 * blocksize;

        // The window must cover [block_begin, first_block+numblocks_read) in
        // `blocksize` units, plus the DemodCache prefetch range ahead of the
        // window: Python prefetches `prefetch` blocks at the current MTF on
        // every read, and those cached blocks are what later fields reuse, so
        // we must demodulate them now (with this field's MTF) or the reuse
        // schedule diverges.
        let prefetch_blocks = (self.bytes_per_field * 4.0 / spec.blocksize as f64) as usize + 4;
        let needed_end = (first_block + numblocks_read + prefetch_blocks) as u64 * blocksize;
        if needed_end > data_start + data.len() as u64 && !final_chunk {
            return Ok(AssembleOutcome::NeedData(block_begin as u64));
        }

        let levels = self.levels;
        let dspec = DemodSpecRef::with_plans(
            spec.freq,
            spec.freq_half,
            spec.freq_hz,
            spec.blocklen,
            &spec.filters,
            &levels,
        );
        let mtf = spec.scaled_mtf_level(mtf_level);
        if let Some(p) = std::env::var_os("LD_DUMP_MTF") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                let _ = writeln!(f, "# fields_written={} mtf_level={:.17} mtf={:.17}", self.fields_written, mtf_level, mtf);
            }
        }

        // Pre-reserve the exact per-field channel sizes so the serial assembly
        // extends below never reallocate (pure capacity hint, no behavior
        // change).
        let per_block = spec.blocklen - spec.blockcut - spec.blockcut_end;
        let audiob = spec.blocklen / spec.filters.audio_fdiv.max(1) + 2;
        // Pre-sized FieldData; the per-block assembly below fills it. Under
        // the async-prefetch schedule the window blocks are already cached,
        // so this buffer is only produced once per field (reassigned from
        // the assembled `raw` inside the !reached_eof block). The placeholder
        // starts empty: it is unconditionally replaced by the assembled `raw`
        // before `Field::new` consumes it (or dropped on the EOF early return),
        // so pre-reserving ~35MB here was a pure wasted alloc+zero per field.
        let mut rawdecode = FieldData {
            input: Vec::new(),
            video: VideoChannels {
                demod: Vec::new(),
                demod_raw: Vec::new(),
                demod_05: Vec::new(),
                demod_burst: Vec::new(),
                demod_pilot: Vec::new(),
                audio: [Vec::new(), Vec::new()],
                efm: Vec::new(),
                demod_image: Vec::new(),
            },
            rfhpf: Arc::new(Vec::new()),
            rf_std_pending: None,
            audio: [Vec::new(), Vec::new()],
            audio_pend: None,
            audio_f32: false,
            efm: Vec::new(),
            startloc: block_begin as u64,
        };
        let mut deferred_decode: Option<std::thread::JoinHandle<DeferredCopied>> = None;

        // The first demod block's offset within the window. All blocks are
        // contiguous at `blocksize` stride from here, so a single range check
        // covers every block (the `needed_end` check above guarantees the
        // window holds the whole range unless we're at EOF).
        let first_in_window = first_block as i64 * blocksize as i64 - data_start as i64;
        if let Some(p) = std::env::var_os("LD_DUMP_WINDOW") {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                let _ = writeln!(f, "# fw={} start={:.3} readloc={} begin={} end={} first_block={} numblocks_read={} blocklen={} blocksize={} readlen={} mtf={:.17}", self.fields_written, start, readloc, begin, end, first_block, numblocks_read, spec.blocklen, spec.blocksize, readlen, mtf);
            }
        }
        if std::env::var_os("LD_DBG_ALL").is_some() {
            crate::teeprintln!("DBG2 begin={} first_block={} block_begin={} numblocks_read={} first_in_window={}",
                begin, first_block, block_begin, numblocks_read, first_in_window);
        }
        if first_in_window < 0 {
            // The window doesn't start early enough for this block; ask the
            // caller to keep data from `block_begin` on (mirrors the
            // DemodCache being unable to serve the range, which would
            // otherwise stall the decode loop).
            return Ok(AssembleOutcome::NeedData(block_begin));
        }
        // Near EOF the window can overhang the input while the field itself is
        // whole. Port `_demod_read_tail`: keep the complete blocks that fit,
        // and refuse the tail only when they cannot hold a field.
        let truncated = first_in_window as usize + numblocks_read * spec.blocksize > data.len()
            || (first_in_window as usize + (numblocks_read - 1) * spec.blocksize + spec.blocklen
                > data.len());
        if truncated {
            let mut fit = 0usize;
            while fit < numblocks_read {
                let off = first_in_window as usize + fit * spec.blocksize;
                if off + spec.blocklen > data.len() {
                    break;
                }
                fit += 1;
            }
            if fit * spec.blocksize < spec.linelen * self.output_lines {
                return Ok(AssembleOutcome::Eof);
            }
            numblocks_read = fit;
        }

        {
            // Demodulate the blocks. 8.0's DemodBlockCache keys entries by
            // (block, mtf, imtf, veq) and evicts entries from other
            // parameters; the serial path recomputes them. Cache entries
            // from another MTF are cleared above, and video parameter changes
            // invalidate through apply_video_params, so hits here are always
            // for the current parameter set.
            let serial_echo = spec.rf_echo_auto;
            let mut decoded: Vec<Option<Arc<BlockDecode>>> = Vec::with_capacity(numblocks_read);
            let mut window_mtfs: Vec<(u64, f64)> = Vec::with_capacity(numblocks_read);
            for i in 0..numblocks_read {
                let bnum = first_block as u64 + i as u64;
                let hit = if serial_echo { None } else { self.demod_cache.get(&bnum) };
                if let Some((cached_mtf, cached)) = hit {
                    decoded.push(Some(Arc::clone(cached)));
                    window_mtfs.push((bnum, *cached_mtf));
                } else {
                    decoded.push(None);
                    window_mtfs.push((bnum, mtf));
                }
            }
            {
                let dump_cache = std::env::var_os("LD_DUMP_CACHE");
                let rl_filter = std::env::var("LD_DUMP_CACHE_RL").unwrap_or_default();
                let rl_ok = rl_filter
                    .split(',')
                    .any(|s| s.parse::<u64>().ok() == Some(readloc));
                if let Some(p) = dump_cache {
                    if rl_ok {
                        use std::io::Write;
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                            let _ = writeln!(f, "# rl={} cache_len={} order_len={} min={:?} max={:?}", readloc, self.demod_cache.len(), self.demod_cache_order.len(), self.demod_cache_order.front(), self.demod_cache_order.back());
                            for (bnum, bmtf) in &window_mtfs {
                                let _ = writeln!(f, "{} {:.17}", bnum, bmtf);
                            }
                        }
                    }
                }
            }
            // Collect the (block number, window offset) pairs that are not in
            // the cache, demodulate them in parallel (each block is an
            // independent pure function of its input slice, MTF and spec, so
            // the result per block is deterministic), then insert and assemble
            // serially in index order exactly like the serial port so the
            // cache/prune schedule and the output stay bit-identical.
            let missing: Vec<(u64, usize)> = (0..numblocks_read)
                .filter(|&i| decoded[i].is_none())
                .map(|i| {
                    (
                        first_block as u64 + i as u64,
                        first_in_window as usize + i * spec.blocksize,
                    )
                })
                .collect();
            // All blocks of this pass share the same MTF, so the
            // `MTF ** mtf_level` spectrum is computed lazily inside the
            // parallel closure: when every window block is a cache hit
            // (`missing` empty) the 16k complex pows never run, and when it
            // does run it lands inside the parallel demod timing instead of
            // the serial tail. Same value, same call sites as before.
            let mtf_pow: OnceLock<Option<Vec<Complex64>>> = OnceLock::new();
            let t_demod0 = std::time::Instant::now();
            self.dbg.missing_blocks = missing.len() as u64;
            let pow_ref: Option<&[Complex64]> = if missing.is_empty() {
                None
            } else {
                mtf_pow
                    .get_or_init(|| {
                        if mtf != 0.0 {
                            Some(spec.mtf_response_at(mtf))
                        } else {
                            None
                        }
                    })
                    .as_deref()
            };
            let batch: Vec<(u64, &[f32])> = missing
                .iter()
                .map(|&(bnum, off)| (bnum, &data[off..off + spec.blocklen]))
                .collect();
            let computed: Vec<BlockDecode> = if serial_echo {
                let extras = &self.demod_extras;
                batch
                    .iter()
                    .map(|&(bnum, data)| {
                        demod_block_cpu(
                            data,
                            mtf,
                            &dspec,
                            true,
                            pow_ref,
                            spec.delays.video_rot,
                            bnum,
                            extras,
                        )
                    })
                    .collect()
            } else {
                demod_batch(
                    self.gpu.as_ref(),
                    &batch,
                    mtf,
                    &dspec,
                    pow_ref,
                    spec.delays.video_rot,
                    &self.demod_extras,
                )
                .into_iter()
                .map(|(_, bd)| bd)
                .collect()
            };
            self.dbg.demod = t_demod0.elapsed().as_nanos() as u64;
            let t_asm0 = std::time::Instant::now();
            if serial_echo {
                for (&(bnum, _), bd) in missing.iter().zip(computed) {
                    decoded[(bnum - first_block as u64) as usize] = Some(Arc::new(bd));
                }
            } else {
                for (&(bnum, _), bd) in missing.iter().zip(computed) {
                    let arc = self.cache_insert(bnum, mtf, bd);
                    decoded[(bnum - first_block as u64) as usize] = Some(arc);
                }
            }
            // FIFO-prune to the 256 most recently inserted blocks (Python's
            // `lru` list + `cachesize`; eviction never affects output because
            // windows only move forward and redo flushes everything anyway).
            self.prune_cache();
            self.dbg.asm_insert = t_asm0.elapsed().as_nanos() as u64;
            self.dbg.df_resolve = t_df0.elapsed().as_nanos() as u64
                - self.dbg.pf_fold
                - self.dbg.demod
                - self.dbg.asm_insert;

            // Early prefetch spawn: plan + filter against the cache right now
            // (the window blocks above are already inserted, so the plan here
            // is byte-for-byte the one the old end-of-function spawn made) and
            // start the background demod immediately so it overlaps the whole
            // serial tail (assembly, process, metadata, downscale, writeout)
            // instead of only the short remainder after assembly. Results are
            // still folded into the cache at the top of the next
            // `decode_field` in the same order, so every field observes an
            // identical cache; `LD_NO_ASYNC_PREFETCH` forces the inline path
            // at the old location (also used when there is nothing to prefetch).
            if !serial_echo {
                let t_pf0 = std::time::Instant::now();
                let plan = if truncated {
                    Vec::new()
                } else {
                    self.prefetch_plan(data_start, data.len(), start, readlen)
                };
                let prefetch: Vec<(u64, usize)> = plan
                    .into_iter()
                    .filter(|(bnum, _)| !self.demod_cache.contains_key(bnum))
                    .collect();
                self.dbg.pf_blocks = prefetch.len() as u64;
                let async_ok = !prefetch.is_empty()
                    && std::env::var_os("LD_NO_ASYNC_PREFETCH").is_none();
                if async_ok {
                    // The worker owns copies of its input slices, so it never
                    // races the caller's window buffer; it only computes and
                    // sends, never touches the cache.
                    let blocklen = spec.blocklen;
                    let freq = spec.freq;
                    let freq_half = spec.freq_half;
                    let freq_hz = spec.freq_hz;
                    let spec_arc = Arc::clone(&spec);
                    let levels = self.levels;
                    let t_pfc0 = std::time::Instant::now();
                    let inputs: Vec<(u64, Vec<f32>)> = prefetch
                        .iter()
                        .map(|&(bnum, off)| {
                            (bnum, data[off..off + blocklen].to_vec())
                        })
                        .collect();
                    self.dbg.pf_copy = t_pfc0.elapsed().as_nanos() as u64;
                    self.dbg.df_plan = t_pf0.elapsed().as_nanos() as u64;
                    let f_mtf = mtf;
                    let memo = Arc::clone(&self.mtf_pow_memo);
                    let gpu_arc = self.gpu.clone();
                    let extras_arc = Arc::clone(&self.demod_extras);
                    let (tx, rx) = std::sync::mpsc::channel();
                    // `install` (not just `spawn`) sets the thread-local pool
                    // so the inner par_iter dispatches onto the dedicated
                    // prefetch pool instead of the global one, where it would
                    // fight the serial tail's own parallel sections (sinc,
                    // wow, assembly) for the same 10 threads. The worker body
                    // uses a plain batched `collect` + one channel send — the
                    // per-block `for_each_with` streaming shape is what
                    // triggered rayon's unbounded steal-chain stack overflow
                    // here, so it must stay batched.
                    // `LD_TIMING`-only span probe: two clock reads and one
                    // atomic store per field, off by default.
                    let t_span = std::env::var_os("LD_TIMING").is_some().then(std::time::Instant::now);
                    let fw_now = self.fields_written;
                    // `LD_PF_TIMELINE=<fw>`: dump one batch's unit timeline
                    // (`start_us end_us phase block thread`, relative to the batch
                    // start; phase 9 = dispatch task entered right after the timer
                    // was armed, 7 = spec built and the MTF spectrum resolved, 0 =
                    // a demodulated block). `pfspan` vs `pfwork/threads` says *how
                    // much* of a span is idle thread time; this says *where* it
                    // is — which is how the 2.8 ms serial `cpow` prologue was
                    // found. Cached read: one env lookup per process.
                    static PF_TL_FIELD: crate::envflag::CachedVar =
                        crate::envflag::CachedVar::new("LD_PF_TIMELINE");
                    let tl_target: Option<u64> = PF_TL_FIELD
                        .get()
                        .and_then(|v| v.to_str())
                        .and_then(|s| s.trim().parse().ok());
                    let worker = move || {
                        // Timeline phase 9: this task's first instruction. The
                        // driver armed the batch timer just before spawning it,
                        // so phase 0's earliest `start_us` minus this is the
                        // dispatch latency — and a big gap between 9 and 7 is
                        // the spec build / MTF-spectrum lookup.
                        let tl_on = t_span.is_some() && tl_target == Some(fw_now as u64);
                        if tl_on {
                            if let Some(t0) = t_span {
                                let us = t0.elapsed().as_nanos() as u32 / 1000;
                                *PF_TIMELINE.lock().unwrap() =
                                    Some(Vec::with_capacity(inputs.len() + 2));
                                pf_tl_push(9, us, us, 0);
                            }
                        }
                        let dspec = DemodSpecRef::with_plans(
                            freq,
                            freq_half,
                            freq_hz,
                            blocklen,
                            &spec_arc.filters,
                            &levels,
                        );
                        let mtf_pow = mtf_pow_memo_get(&memo, &spec_arc, f_mtf);
                        let work_ns: Option<Arc<std::sync::atomic::AtomicU64>> =
                            t_span.map(|_| Arc::new(std::sync::atomic::AtomicU64::new(0)));
                        // Timeline phase 7: prologue done (spec built, MTF
                        // spectrum resolved), about to dispatch the blocks.
                        if tl_on {
                            if let Some(t0) = t_span {
                                let us = t0.elapsed().as_nanos() as u32 / 1000;
                                pf_tl_push(7, us, us, 0);
                            }
                        }
                        let t_u = work_ns.as_ref().map(|_| std::time::Instant::now());
                        let batch: Vec<(u64, &[f32])> =
                            inputs.iter().map(|(b, v)| (*b, v.as_slice())).collect();
                        let results: Vec<(u64, BlockDecode)> = demod_batch(
                            gpu_arc.as_ref(),
                            &batch,
                            f_mtf,
                            &dspec,
                            mtf_pow.as_deref().map(|v| v.as_slice()),
                            spec_arc.delays.video_rot,
                            &extras_arc,
                        );
                        if let (Some(w), Some(t)) = (&work_ns, t_u) {
                            w.fetch_add(
                                t.elapsed().as_nanos() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                        if let Some(ta) = tl_on.then(|| t_span.unwrap().elapsed().as_nanos() as u32 / 1000) {
                            pf_tl_push(0, ta, t_span.unwrap().elapsed().as_nanos() as u32 / 1000, 0);
                        }
                        if tl_on {
                            let mut rows = PF_TIMELINE.lock().unwrap().take().unwrap_or_default();
                            rows.sort_by_key(|r| r.2);
                            let mut s = String::from("PFTL start_us end_us phase block thread\n");
                            for (ph, bi, st, en, th) in rows {
                                s.push_str(&format!("PFTL {} {} {} {} {}\n", st, en, ph, bi, th));
                            }
                            let span_ms = t_span.unwrap().elapsed().as_secs_f64() * 1e3;
                            crate::teeprintln!("{}PFTLSPAN {:.2}", s, span_ms);
                        }
                        if let Some(w) = &work_ns {
                            PF_WORK_NANOS.store(
                                w.load(std::sync::atomic::Ordering::Relaxed),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                        if let Some(t0) = t_span {
                            PF_SPAN_NANOS.store(
                                t0.elapsed().as_nanos() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                        let _ = tx.send(results);
                    };
                    if let Some(pool) = self.pf_pool.clone() {
                        // `ThreadPool::spawn` runs the closure inside that
                        // pool, so the `par_iter` in `demod_batch` already
                        // dispatches onto the prefetch pool. Do not wrap it
                        // in `Arc<ThreadPool>::install` from inside the job:
                        // the captured pool Arc makes a reference cycle that
                        // keeps the pool (and its worker) alive after the
                        // decoder is dropped, past main's start of process
                        // teardown.
                        pool.spawn(worker)
                    } else {
                        rayon::spawn(worker)
                    }
                    self.pending_prefetch = Some(PendingPrefetch { mtf, filter_gen, recv: rx });
                } else {
                    let pf_pow = mtf_pow_memo_get(&self.mtf_pow_memo, &spec, mtf);
                    let batch: Vec<(u64, &[f32])> = prefetch
                        .iter()
                        .map(|&(bnum, off)| (bnum, &data[off..off + spec.blocklen]))
                        .collect();
                    let computed: Vec<BlockDecode> = demod_batch(
                        self.gpu.as_ref(),
                        &batch,
                        mtf,
                        &dspec,
                        pf_pow.as_deref().map(|v| v.as_slice()),
                        spec.delays.video_rot,
                        &self.demod_extras,
                    )
                    .into_iter()
                    .map(|(_, bd)| bd)
                    .collect();
                    for ((bnum, _), bd) in prefetch.into_iter().zip(computed) {
                        self.cache_insert(bnum, mtf, bd);
                    }
                    self.prune_cache();
                }
                self.dbg.prefetch = t_pf0.elapsed().as_nanos() as u64;
            }
            // Serial-schedule assembly (a straight ~140MB/field copy at DRAM
            // bandwidth — parallel scattering cannot beat the memory ceiling,
            // and an async variant measured neutral-to-negative because the
            // window demod is already fully prefetched), then the stage-2
            // audio filter, matching the reference exactly.
            // NTSC: process() reads only demod, demod_05, demod_burst, audio
            // and input, so the other channels are copied on a background
            // thread while process() runs (see DeferredCopied).
            let deferred_ntsc = !spec.sys.pal;
            let image_channel = !deferred_ntsc && self.demod_extras.image_cancel.is_some();
            let mut raw = FieldData {
                input: Vec::with_capacity(numblocks_read * per_block),
                video: VideoChannels {
                    demod: Vec::with_capacity(numblocks_read * per_block),
                    demod_raw: Vec::with_capacity(if deferred_ntsc { 0 } else { numblocks_read * per_block }),
                    demod_05: Vec::with_capacity(numblocks_read * per_block),
                    demod_burst: Vec::with_capacity(numblocks_read * per_block),
                    demod_pilot: Vec::with_capacity(if deferred_ntsc { 0 } else { numblocks_read * per_block }),
                    audio: [
                        Vec::with_capacity(numblocks_read * audiob),
                        Vec::with_capacity(numblocks_read * audiob),
                    ],
                    efm: Vec::with_capacity(if deferred_ntsc { 0 } else { numblocks_read * per_block }),
                    demod_image: Vec::with_capacity(if image_channel {
                        numblocks_read * per_block
                    } else {
                        0
                    }),
                },
                rfhpf: Arc::new(Vec::new()),
                rf_std_pending: None,
                audio: [Vec::new(), Vec::new()],
                audio_pend: None,
                audio_f32: false,
                efm: Vec::new(),
                startloc: block_begin as u64,
            };
            let t_ext0 = std::time::Instant::now();
            // Each channel is a concatenation of per-block slices into
            // disjoint pre-reserved ranges, so the ~140MB/field memcpy fans
            // out across cores per channel (same bytes, same order — the
            // per-channel layout is unchanged, only the copy parallelism).
            let nt = std::env::var_os("LD_ASM_ST").is_none();
            let decoded_list: Vec<Arc<BlockDecode>> = decoded
                .into_iter()
                .map(|d| d.expect("every block resolved"))
                .collect();
            {
            let input_parts: Vec<&[f32]> = (0..numblocks_read)
                .map(|i| {
                    let off = first_in_window as usize + i * spec.blocksize;
                    let block = &data[off..off + spec.blocklen];
                    let cut_end = spec.blockcut_end.min(block.len());
                    &block[spec.blockcut..block.len() - cut_end]
                })
                .collect();
            // Nine independent channel concatenations; run them as parallel
            // tasks on the rayon pool so the per-channel copies use more
            // memory bandwidth than the single-threaded chain. Each channel
            // still receives its per-block slices in window order, so the
            // assembled bytes are identical to the sequential extends.
            let p_demod = &mut raw.video.demod as *mut Vec<f32>;
            let p_demod_raw = &mut raw.video.demod_raw as *mut Vec<f32>;
            let p_demod_05 = &mut raw.video.demod_05 as *mut Vec<f32>;
            let p_demod_burst = &mut raw.video.demod_burst as *mut Vec<f32>;
            let p_audio0 = &mut raw.video.audio[0] as *mut Vec<f32>;
            let p_audio1 = &mut raw.video.audio[1] as *mut Vec<f32>;
            let p_efm = &mut raw.video.efm as *mut Vec<i16>;
            let p_input = &mut raw.input as *mut Vec<f32>;
            let p_demod_pilot = &mut raw.video.demod_pilot as *mut Vec<f32>;
            let p_demod_image = &mut raw.video.demod_image as *mut Vec<f32>;
            let parts_demod: Vec<&[f32]> = decoded_list.iter().map(|d| &d.video.demod[..]).collect();
            let parts_demod_raw: Vec<&[f32]> = decoded_list.iter().map(|d| &d.video.demod_raw[..]).collect();
            let parts_demod_05: Vec<&[f32]> = decoded_list.iter().map(|d| &d.video.demod_05[..]).collect();
            let parts_demod_burst: Vec<&[f32]> = decoded_list.iter().map(|d| &d.video.demod_burst[..]).collect();
            let parts_demod_pilot: Vec<&[f32]> = decoded_list.iter().map(|d| &d.video.demod_pilot[..]).collect();
            let parts_demod_image: Vec<&[f32]> = decoded_list.iter().map(|d| &d.video.demod_image[..]).collect();
            let parts_audio0: Vec<&[f32]> = decoded_list.iter().map(|d| &d.video.audio[0][..]).collect();
            let parts_audio1: Vec<&[f32]> = decoded_list.iter().map(|d| &d.video.audio[1][..]).collect();
            let parts_efm: Vec<&[i16]> = decoded_list.iter().map(|d| &d.video.efm[..]).collect();
            let parts_rfhpf: Vec<&[f32]> = decoded_list.iter().map(|d| &d.rfhpf[..]).collect();
            let parts_input: Vec<&[f32]> = input_parts.clone();
            struct SendPtr(*mut ());
            unsafe impl Send for SendPtr {}
            unsafe impl Sync for SendPtr {}
            let send_ptrs: [SendPtr; 10] = [
                SendPtr(p_demod as *mut ()),
                SendPtr(p_demod_raw as *mut ()),
                SendPtr(p_demod_05 as *mut ()),
                SendPtr(p_demod_burst as *mut ()),
                SendPtr(p_audio0 as *mut ()),
                SendPtr(p_audio1 as *mut ()),
                SendPtr(p_efm as *mut ()),
                SendPtr(p_input as *mut ()),
                SendPtr(p_demod_pilot as *mut ()),
                SendPtr(p_demod_image as *mut ()),
            ];
            let f32sz = std::mem::size_of::<f32>();
            // PAL keeps the synchronous copy of every channel here (its
            // process_pal reads demod_pilot). NTSC defers the channels that
            // process() never reads to a background thread below; rfhpf is
            // copied first there and its serial `std` started right away so
            // it overlaps the remaining copies and process().
            if !deferred_ntsc {
                let total: usize = parts_rfhpf.iter().map(|p| p.len()).sum();
                let mut rf_vec: Vec<f32> = Vec::with_capacity(total);
                unsafe { rf_vec.set_len(total) };
                let base = rf_vec.as_mut_ptr() as *mut u8;
                struct RfJob {
                    dst: *mut u8,
                    src: *const u8,
                    nbytes: usize,
                }
                unsafe impl Send for RfJob {}
                unsafe impl Sync for RfJob {}
                let mut jobs: Vec<RfJob> = Vec::with_capacity(parts_rfhpf.len());
                let mut off = 0usize;
                for p in parts_rfhpf.iter() {
                    jobs.push(RfJob {
                        dst: unsafe { base.add(off * f32sz) },
                        src: p.as_ptr() as *const u8,
                        nbytes: p.len() * f32sz,
                    });
                    off += p.len();
                }
                jobs.into_par_iter().for_each(|job| unsafe {
                    if nt && job.nbytes >= 4096 {
                        stream_copy(job.src, job.dst, job.nbytes);
                    } else {
                        std::ptr::copy_nonoverlapping(job.src, job.dst, job.nbytes);
                    }
                });
                raw.rfhpf = Arc::new(rf_vec);
                if spec.do_dod && compute_rf_std {
                    let rf = Arc::clone(&raw.rfhpf);
                    raw.rf_std_pending = Some(std::thread::spawn(move || dropouts::std_f32_slice(&rf)));
                }
            }
            // One flat job list over all (channel, block) copies instead of
            // 9 nested par_iters: ~800 rayon join pairs per field cost more
            // wall time than the copies themselves, and each nested level
            // paid a full `resize` zero-fill of its fresh tail before the
            // copies overwrote it. A single par_iter over the flattened
            // jobs gives the scheduler one join tree; every destination
            // range stays disjoint, so the assembled bytes are identical to
            // the per-channel extends.
            struct Job {
                dst: *mut u8,
                src: *const u8,
                nbytes: usize,
            }
            unsafe impl Send for Job {}
            unsafe impl Sync for Job {}
            // Destination vecs, raw pointers, and their element sizes in the
            // fixed channel order used below.
            let dsts: [*mut (); 10] = [
                send_ptrs[0].0, send_ptrs[1].0, send_ptrs[2].0,
                send_ptrs[3].0, send_ptrs[4].0, send_ptrs[5].0,
                send_ptrs[6].0, send_ptrs[7].0, send_ptrs[8].0,
                send_ptrs[9].0,
            ];
            let mut all_jobs: Vec<Job> = Vec::with_capacity(
                (if image_channel { 10 } else { 9 }) * numblocks_read,
            );
            // Grow each destination vec once (no zero-fill), then enqueue one
            // job per (channel, part) with its final byte address.
            macro_rules! enqueue_chan {
                ($chan:expr, $dst:expr, $parts:expr, $esz:expr) => {{
                    let total: usize = $parts.iter().map(|p| p.len()).sum();
                    let v = unsafe { &mut *($dst as *mut Vec<_>) };
                    v.reserve(total);
                    let old_len = v.len();
                    unsafe { v.set_len(old_len + total) };
                    let base = unsafe { (v.as_mut_ptr() as *mut u8).add(old_len * $esz) };
                    let mut off = 0usize;
                    for p in $parts.iter() {
                        all_jobs.push(Job {
                            dst: unsafe { base.add(off * $esz) },
                            src: p.as_ptr() as *const u8,
                            nbytes: p.len() * $esz,
                        });
                        off += p.len();
                    }
                }};
            }
            let i16sz = std::mem::size_of::<i16>();
            let dst0 = dsts[0]; let dst1 = dsts[1]; let dst2 = dsts[2]; let dst3 = dsts[3];
            let dst4 = dsts[4]; let dst5 = dsts[5]; let dst6 = dsts[6]; let dst7 = dsts[7];
            let dst8 = dsts[8];
            let dst9 = dsts[9];
            enqueue_chan!(0, dst0, parts_demod, f32sz);
            if !deferred_ntsc {
                enqueue_chan!(1, dst1, parts_demod_raw, f32sz);
            }
            enqueue_chan!(2, dst2, parts_demod_05, f32sz);
            enqueue_chan!(3, dst3, parts_demod_burst, f32sz);
            enqueue_chan!(4, dst4, parts_audio0, f32sz);
            enqueue_chan!(5, dst5, parts_audio1, f32sz);
            if !deferred_ntsc {
                enqueue_chan!(6, dst6, parts_efm, i16sz);
            }
            enqueue_chan!(7, dst7, parts_input, f32sz);
            if !deferred_ntsc {
                enqueue_chan!(8, dst8, parts_demod_pilot, f32sz);
            }
            if image_channel {
                enqueue_chan!(9, dst9, parts_demod_image, f32sz);
            }
            // Measured on the side pool (6 threads instead of the global 3):
            // the scatter itself drops 2.15 -> 1.72 ms, but the extra memory
            // traffic slows the concurrent prefetch demod enough that the
            // exposed wait grows 1.21 -> 3.51 ms. Net loss, so it stays on the
            // global pool.
            //
            // Non-temporal stores (the default; `LD_ASM_ST=1` is the control):
            // the assembly is 18 MB/field of write-once data whose readers are
            // the serial tail a few ms later, so the RFO traffic the ordinary
            // store path generates (a third of the traffic) buys L3 residency
            // the working set cannot keep anyway. Measured on `.ddd.flac`
            // `-s 300 -l 5000 -t 9`, two interleaved pairs: 46.80/47.01 ->
            // 48.03/47.66 FPS (+2.0%), byte-identical output; s16 `-l 2000`
            // 50.91 -> 51.48 (+1.0%).
            all_jobs.into_par_iter().for_each(|job| unsafe {
                if nt && job.nbytes >= 4096 {
                    stream_copy(job.src, job.dst, job.nbytes);
                } else {
                    std::ptr::copy_nonoverlapping(job.src, job.dst, job.nbytes);
                }
            });
            }
            // NTSC: the phase-1 copies are done; start the deferred copy
            // thread now so it runs alongside process() (spawning it before
            // the phase-1 copies measured slower: it stole memory bandwidth
            // and slowed the phase-1 copy more than it saved).
            let deferred_handle = if deferred_ntsc {
                let do_std = spec.do_dod && compute_rf_std;
                let decoded = decoded_list.clone();
                drop(decoded_list);
                Some(
                    std::thread::Builder::new()
                        .name("asm-copy".into())
                        .spawn(move || {
                            let rfhpf_parts: Vec<&[f32]> =
                                decoded.iter().map(|d| &d.rfhpf[..]).collect();
                            let rfhpf = Arc::new(copy_parts_serial(&rfhpf_parts, nt));
                            let rf_std_pending = if do_std {
                                let rf = Arc::clone(&rfhpf);
                                Some(std::thread::spawn(move || dropouts::std_f32_slice(&rf)))
                            } else {
                                None
                            };
                            let dr_parts: Vec<&[f32]> =
                                decoded.iter().map(|d| &d.video.demod_raw[..]).collect();
                            let demod_raw = copy_parts_serial(&dr_parts, nt);
                            let pilot_parts: Vec<&[f32]> =
                                decoded.iter().map(|d| &d.video.demod_pilot[..]).collect();
                            let demod_pilot = copy_parts_serial(&pilot_parts, nt);
                            let efm_parts: Vec<&[i16]> =
                                decoded.iter().map(|d| &d.video.efm[..]).collect();
                            let efm = copy_parts_serial(&efm_parts, nt);
                            DeferredCopied {
                                rfhpf,
                                rf_std_pending,
                                demod_raw,
                                demod_pilot,
                                efm,
                            }
                        })
                        .expect("spawning assembly copy thread"),
                )
            } else {
                drop(decoded_list);
                None
            };
            self.dbg.asm_extend = t_ext0.elapsed().as_nanos() as u64;
            // `df_rest` subtracts the assembly stages, so the aggregate must
            // actually be set: it was left at 0, which silently folded
            // `asm_extend` into the "unattributed" bucket.
            self.dbg.asm_ = self.dbg.asm_insert + self.dbg.asm_extend;
            // Stage-2 audio filter is a pure function of the assembled stage-1
            // audio, and its only consumer (`downscale_audio`) sits at the far
            // end of the serial tail. Spawn it now so it overlaps `process`,
            // wow and sinc instead of blocking the tail; `downscale` receives
            // the result before reading it (same bytes as the inline call).
            let t_ph0 = std::time::Instant::now();
            let ph2_audio0 = raw.video.audio[0].clone();
            let ph2_audio1 = raw.video.audio[1].clone();
            let ph2_spec = Arc::clone(&spec);
            let ph2_cell: Arc<std::sync::OnceLock<Result<([Vec<f64>; 2], bool), ()>>> =
                Arc::new(std::sync::OnceLock::new());
            let ph2_cell2 = Arc::clone(&ph2_cell);
            rayon::spawn(move || {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    audio_phase2(&ph2_spec, &[ph2_audio0, ph2_audio1])
                }));
                let _ = ph2_cell2.set(res.map_err(|_| ()));
            });
            self.dbg.phase2 = t_ph0.elapsed().as_nanos() as u64;
            raw.audio_pend = Some(ph2_cell);
            deferred_decode = deferred_handle;
            raw.efm = std::mem::take(&mut raw.video.efm);
            rawdecode = raw;

            // Prefetch bookkeeping was moved to the top of `decode_field`
            // (right after the window blocks are resolved): the plan depends
            // only on the cache state after that resolution, which is already
            // final here, so spawning the background demod at that earlier
            // point produces the same blocks at the same MTF — it just gives
            // them the whole serial tail (instead of only the short remainder
            // of it) to overlap with. The results are still folded into the
            // cache at the top of the next `decode_field`, in the same order.
            self.dbg.prefetch = 0;
            if let Some(p) = std::env::var_os("LD_DUMP_CACHEPROG") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    let _ = writeln!(f, "PF fw={} start_b={} n={} bpf={} blocksize={} freq_hz={} linelen={} mtf={:.17}", self.fields_written, first_block as u64 + numblocks_read as u64 - 1, prefetch_blocks, self.bytes_per_field, spec.blocksize, spec.freq_hz, spec.linelen, mtf);
                }
            }
            // Same treatment for the prefetch range: collect the uncached
            // block numbers first (stopping at EOF exactly like the serial
            // loop). Prefetch demod itself now spawns right after the window
            // cache insertion above; see the note there.
            if let Some(p) = std::env::var_os("LD_DUMP_CACHEPROG") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                    for bnum in 42480..42530u64 {
                        if let Some((bmtf, _)) = self.demod_cache.get(&bnum) {
                            let _ = writeln!(f, "fw={} b={} {:.17}", self.fields_written, bnum, bmtf);
                        }
                    }
                }
            }
        }

        {
            // The subtracted counters come from `self.dbg`, which a redo can
            // re-enter, so this difference can go negative. Saturate: the
            // wrapping version printed a meaningless 1.8e19 ms in the timing
            // line (and tripped an overflow panic in checked builds).
            let mut rest = t_df0.elapsed().as_nanos() as u64;
            for part in [
                self.dbg.pf_fold,
                self.dbg.demod,
                self.dbg.asm_insert,
                self.dbg.df_resolve,
                self.dbg.df_plan,
                self.dbg.asm_extend,
                self.dbg.phase2,
                self.dbg.proc,
            ] {
                rest = rest.saturating_sub(part);
            }
            self.dbg.df_new = rest;
        }
        let field = Field::new(
            spec.clone(),
            self.levels,
            rawdecode,
            prevfield,
            // `Field.fields_written` is only tested for truthiness (the
            // "first field" sync-recalibration branches in `getpulses` and
            // `compute_linelocs`); the reference passes the decoder's own
            // counter inline (`fields_written=self.fields_written`) and a
            // truthy `1` in job workers.
            self.fields_written,
            block_begin,
            false,
            mtf_level,
        );
        Ok(AssembleOutcome::Field(AssembledField {
            field,
            readloc,
            block_begin,
            start,
            assemble_start: t_df0,
            truncated,
            deferred: deferred_decode,
        }))
    }

    /// Run `process()` on an assembled field and finish the per-field timing
    /// and next-offset arithmetic. Split out of `assemble_field` so a caller
    /// can overlap the two (see `AssembledField`); the sequence of state
    /// changes is the same as when both ran back to back.
    fn finish_field(
        &mut self,
        assembled: AssembledField,
        imtf_strength: f64,
        video_eq_auto: Option<Vec<(f64, f64)>>,
        compute_rf_std: bool,
    ) -> Result<(Field, Option<f64>)> {
        let AssembledField {
            mut field,
            readloc,
            block_begin,
            start,
            assemble_start,
            truncated: _,
            deferred,
        } = assembled;
        field.decoded_imtf_strength = imtf_strength;
        field.decoded_video_eq = video_eq_auto;
        let t_proc0 = std::time::Instant::now();
        // NTSC defers the channels process() does not read; keep that split
        // honest if a copy is ever moved back into phase 1.
        if deferred.is_some() {
            debug_assert!(field.data.rfhpf.is_empty());
            debug_assert!(field.data.video.demod_raw.is_empty());
            debug_assert!(field.data.video.demod_pilot.is_empty());
            debug_assert!(field.data.efm.is_empty());
        }
        let mut rf_pending = field.data.rf_std_pending.take();
        let proc_res = field.process();
        // NTSC: collect the channels the background thread copied while
        // process() ran, then join rfhpf's serial std like before.
        if let Some(h) = deferred {
            let copied = h.join().expect("assembly copy thread panicked");
            field.data.rfhpf = copied.rfhpf;
            field.data.video.demod_raw = copied.demod_raw;
            field.data.video.demod_pilot = copied.demod_pilot;
            field.data.efm = copied.efm;
            rf_pending = copied.rf_std_pending;
        }
        proc_res?;
        let rf_std = if compute_rf_std
            && field.spec.do_dod
            && field.dropout_rf_std.is_none()
        {
            // The dropout thresholds need the exact serial f32 std of rfhpf.
            // Assembly already started it on a background thread as soon as
            // the rfhpf channel was copied, so it overlaps the rest of the
            // assembly as well as process().
            if let Some(h) = rf_pending.take() {
                Some(h.join().expect("rfhpf std thread panicked"))
            } else {
                Some(dropouts::std_f32_slice(&field.data.rfhpf))
            }
        } else {
            drop(rf_pending);
            None
        };
        if let Some(rf) = rf_std {
            field.dropout_rf_std = Some(rf);
        }
        // `getpulses` recalibrates `ire0` in place on the shared RF levels
        // (a np.float32 `DecoderParams["ire0"]` in the reference, which
        // persists across fields, valid or not); carry the field's copy back
        // to the decoder (used by every decode path, seek and warm-up too).
        self.levels = field.levels;
        self.dbg.proc = t_proc0.elapsed().as_nanos() as u64;
        let t_df_end = std::time::Instant::now();
        self.dbg.df_rest = (t_df_end
            .duration_since(assemble_start)
            .as_nanos() as u64)
            .saturating_sub(
                self.dbg.demod
                    + self.dbg.asm_
                    + self.dbg.phase2
                    + self.dbg.prefetch
                    + self.dbg.pf_fold
                    + self.dbg.proc,
            );

        // nextfieldoffset is measured in the decoded buffer, which starts at
        // the block boundary up to a block before readloc. 8.0 subtracts that
        // offset for an invalid field's skip as well as a valid field's next
        // start (decoder.py decodefield).
        let offset = field.nextfieldoffset.map(|nfo| {
            nfo - (readloc as f64 - block_begin as f64)
        });
        if std::env::var_os("LD_DBG_ALL").is_some() {
            crate::teeprintln!("DBG3 start={:.1} valid={} off={:?} nfo={:?} ll={}",
                start, field.valid, offset, field.nextfieldoffset, field.linelocs1.first().copied().unwrap_or(-1.0));
        }

        Ok((field, offset))
    }

    /// The prefetch range for the field at absolute sample `start` (port of
    /// the DemodCache's `toread_prefetch`-wide lookahead): the `.last` window
    /// block plus the next `prefetch_blocks` blocks, as (block number, offset
    /// into the window data), stopping at the end of the available data. The
    /// caller filters blocks already present in the cache so a block is never
    /// demodulated twice with different MTFs, and the memos are reused by the
    /// later fields' windows.
    fn prefetch_plan(&self, data_start: u64, data_len: usize, start: f64, readlen: usize) -> Vec<(u64, usize)> {
        let spec = &self.spec;
        let blocklen = spec.blocklen as u64;
        let blocksize = spec.blocksize as u64;
        let readloc = ((start - spec.blockcut as f64) as i64).max(0) as u64;
        let numblocks = (readlen as u64 / blocklen) + 2;
        let begin = (readloc / blocklen) as u64 * blocklen;
        let first_block = (begin / blocksize) as usize;
        let end = begin + numblocks * blocklen;
        let numblocks_read = (end / blocksize) as usize - first_block + 1;
        let prefetch_blocks = (self.bytes_per_field * 4.0 / spec.blocksize as f64) as usize + 4;
        let first_in_window = first_block as i64 * blocksize as i64 - data_start as i64;
        let mut out = Vec::with_capacity(prefetch_blocks);
        if first_in_window < 0 {
            return out;
        }
        for j in 0..prefetch_blocks {
            let bnum = first_block as u64 + numblocks_read as u64 - 1 + j as u64;
            let off = first_in_window as usize + (numblocks_read - 1 + j) * spec.blocksize;
            if off + spec.blocklen > data_len {
                break;
            }
            out.push((bnum, off));
        }
        out
    }

    fn follows_last_committed(&self, field: &Field) -> bool {
        let Some(last) = self.fieldinfo.last() else {
            return false;
        };
        let distance = field.readloc as f64 - last.file_loc as f64;
        last.is_first_field != field.is_first_field()
            && distance > 0.5 * self.bytes_per_field
            && distance < 1.5 * self.bytes_per_field
    }

    /// Port of `LDdecode.settle_pal_phase_id` (8.0): commit-stage decision
    /// of a PAL field's 8-field sequence position, holding a single
    /// contradictory reading until a following field confirms a real break.
    fn settle_pal_phase_id(&mut self, field: &mut Field) {
        if self.spec.sys_field_phases != 8 {
            return;
        }
        let follows = self.follows_last_committed(field);
        if !follows {
            self.phase_id_measured = false;
            self.phase_jump_pending = None;
        }
        let (Some(m4), Some(phase)) = (field.phase_m4, field.burst_phase) else {
            if !field.phase_id_fallback {
                self.phase_id_measured = true;
            }
            return;
        };
        let ref_phase = match self.burst_phase_ref {
            Some(z) => z.im.atan2(z.re) / std::f64::consts::PI,
            None => 0.0,
        };
        let measured = if self.burst_phase_ref.is_some() || field.phase_id_fallback {
            let d = (phase - ref_phase + 1.0).rem_euclid(2.0) - 1.0;
            m4 + if d.abs() < 0.5 { 0 } else { 4 }
        } else {
            field.field_phase_id
        };
        field.phase_id_fallback = false;

        if follows && self.phase_id_measured {
            let expected = self
                .fieldinfo
                .last()
                .map_or(1, |last| last.field_phase_id % 8 + 1);
            let offset = (measured - expected).rem_euclid(8);
            if offset != 0 && self.phase_jump_pending != Some(offset) {
                self.phase_jump_pending = Some(offset);
                field.field_phase_id = expected;
                tracing::debug!(
                    "At field #{}, fieldPhaseID read as {} held to the sequence ({}) until a following field confirms it",
                    self.fieldinfo.len(),
                    measured,
                    expected
                );
                return;
            }
        }
        self.phase_jump_pending = None;
        self.phase_id_measured = true;
        field.field_phase_id = measured;
        let half = if measured <= 4 { 0.0 } else { 1.0 };
        let ang = std::f64::consts::PI * (phase - half);
        let sample = rustfft::num_complex::Complex64::new(ang.cos(), ang.sin());
        match self.burst_phase_ref {
            None => self.burst_phase_ref = Some(sample),
            Some(reference) => {
                let w = 1.0 / 16.0;
                self.burst_phase_ref = Some(reference * (1.0 - w) + sample * w);
            }
        }
    }

    /// Port of `buildmetadata`: per-field JSON info plus whether a backfill
    /// (filler) field is needed.
    fn buildmetadata(&mut self, field: &mut Field) -> Result<(FieldInfoEntry, bool)> {
        let prevfi = self.fieldinfo.last().cloned();

        let mut fi = FieldInfoEntry {
            is_first_field: field.is_first_field(),
            sync_conf: field.compute_syncconf(),
            seq_no: self.fieldinfo.len() + 1,
            disk_loc: roundfloat(field.readloc as f64 / self.bytes_per_field, 1),
            file_loc: field.readloc,
            median_burst_ire: roundfloat(field.burstmedian, 3),
            field_phase_id: field.field_phase_id,
            decode_faults: None,
            drop_outs: None,
            vits_metrics: None,
            vbi: None,
            audio_samples: 0,
            efm_t_values: 0,
            ac3_symbols: 0,
        };

        if self.spec.do_dod {
            let t_dod0 = std::time::Instant::now();
            // Dropouts were already computed as a side task during downscale
            // (pure over the field's data); fall back to a synchronous call
            // only if downscale never ran for this field.
            let (lines, starts, ends) = field
                .dropouts_cached
                .clone()
                .unwrap_or_else(|| dropouts::detect_dropouts(field));
            self.dbg.meta_dod = t_dod0.elapsed().as_nanos() as u64;
            if !lines.is_empty() {
                fi.drop_outs = Some(DropOuts {
                    field_line: lines,
                    startx: starts,
                    endx: ends,
                });
            }
        }

        // This is a bitmap, not a counter; kept local so the "Skipped field"
        // early return below leaves decodeFaults out of the JSON (the
        // reference only assigns the key after these checks).
        let mut decode_faults: i64 = 0;
        if let Some(prevfi) = prevfi {
            let phase_ok = (fi.field_phase_id == 1
                && prevfi.field_phase_id == self.spec.sys_field_phases as i64)
                || (fi.field_phase_id == prevfi.field_phase_id + 1);
            if !phase_ok {
                tracing::warn!(
                    "At field #{}, Field phaseID sequence mismatch ({}->{}) (player may be paused)",
                    self.fieldinfo.len(),
                    prevfi.field_phase_id,
                    fi.field_phase_id
                );
                decode_faults |= 2;
            }

            if prevfi.is_first_field == fi.is_first_field {
                if inrange(fi.disk_loc - prevfi.disk_loc, 0.95, 1.05) {
                    decode_faults |= 1;
                    fi.is_first_field = !prevfi.is_first_field;
                    fi.sync_conf = 10;
                } else {
                    tracing::error!("Skipped field");
                    fi.sync_conf = 0;
                    return Ok((fi, true));
                }
            }
        }

        let t_v2 = std::time::Instant::now();
        // The previous-frame-dependent NTSC metrics use fieldstack[2] (the
        // field two commits back), which only exists once 3 fields have been
        // written. Compute the full metrics here so the fp-dependent values
        // are present alongside the cached base ones.
        let fp = if self.fieldinfo.len() >= 3 {
            self.fieldstack_prev2.as_ref()
        } else {
            None
        };
        let cached = self.cached_vits.take();
        let metrics = if self.spec.output_cvbs {
            // CVBS sidecars do not carry VITS metrics; stage2 already ran the
            // copy needed by the calibration servos.
            None
        } else if let Some(base) = cached {
            Some(vits::compute_vits_metrics_fp(field, fp, base))
        } else {
            Some(vits::compute_vits_metrics(&field.spec, field, fp))
        };
        self.dbg.meta_vits = t_v2.elapsed().as_nanos() as u64;
        fi.decode_faults = Some(decode_faults);
        fi.vits_metrics = metrics.map(|metrics| VitsMetrics {
            w_snr: metrics.w_snr,
            b_psnr: metrics.b_psnr,
            w_snr_w: metrics.w_snr_w,
            b_psnr_w: metrics.b_psnr_w,
            ntsc_line19_burst70_ire: metrics.ntsc_line19_burst70_ire,
            ntsc_line19_color_3d_raw_snr: metrics.ntsc_line19_color_3d_raw_snr,
            ntsc_line19_burst0_ire: metrics.ntsc_line19_burst0_ire,
            verbose: if self.spec.verbose_vits {
                Some(metrics.rounded_all)
            } else {
                None
            },
        });
        fi.vbi = Some(VbiData {
            // 8.0 `vbi_line_codes`: one code per VBI line (16, 17, 18), with
            // a missing line as 0 so the list stays positional (flattening
            // the Nones moves line 17/18's code into vbi0/vbi1).
            vbi_data: field.linecode.iter().map(|lc| lc.unwrap_or(0)).collect(),
        });
        // Reference buildmetadata updates the VBI frame-number state here,
        // after calibration/redos and before writeout. Keeping this out of
        // stage2 means warm-up runs before `is_clv` is first set, matching
        // the reference's warm-up pool size.
        self.update_frame_number(field);

        Ok((fi, false))
    }

    /// Update the VBI frame-number state from a just-decoded valid field. This
    /// runs for every valid field (not only written ones) so `--seek` can
    /// locate a target frame while discarding output.
    fn update_frame_number(&mut self, field: &Field) {
        // Python's `buildmetadata` returns early on the "Skipped field"
        // branch (prevfi.isFirstField == isFirstField with a diskLoc gap
        // outside [0.95, 1.05]) *before* `self.firstfield = f` and the
        // decodeFrameNumber call, so a skipped field never updates the stored
        // first field. Rust must mirror that, or the next frame pairs the
        // skipped field's linecodes (e.g. CLV codes on a junk field) and
        // `is_clv` sticks true where the reference trims bw_ratios to 30,
        // shifting the MTF mean and every redo decision after re-acquisition.
        let disk_loc = roundfloat(field.readloc as f64 / self.bytes_per_field, 1);
        let skipped = self.fieldinfo.last().is_some_and(|prev| {
            prev.is_first_field == field.is_first_field()
                && !inrange(disk_loc - prev.disk_loc, 0.95, 1.05)
        });
        if skipped {
            return;
        }
        self.frame_number = None;
        if field.is_first_field() {
            self.firstfield_linecode = Some(field.linecode.clone());
        } else if let Some(first_lc) = self.firstfield_linecode.clone() {
            self.frame_number = self.decode_frame_number(&first_lc, &field.linecode);
        }
    }

    /// Roughly seek to a field index (port of `roughseek`), as a multiple of
    /// the per-field sample count.
    pub fn rough_seek(&mut self, field_index: i64) {
        self.fdoffset = (field_index.max(0) as u64) * self.spec.bytes_per_field() as u64;
        self.fdoffset_frac = 0.0;
        // Python's `roughseek` also clears `prevPhaseID`, and the seek scan's
        // frame-code pairing starts fresh at each scan position.
        self.frame_number = None;
        self.scan_prev_linecode = None;
    }

    /// Reference `roughseek(field_location)` with its float field position
    /// (--start accepts fractional frames).
    pub fn rough_seek_frames(&mut self, field_position: f64) {
        let loc = (field_position.max(0.0)) * self.spec.bytes_per_field() as f64;
        let whole = loc.floor();
        self.fdoffset = whole as u64;
        self.fdoffset_frac = loc - whole;
        self.frame_number = None;
        self.scan_prev_linecode = None;
    }


    /// Set the IRE level reported as `black16bIre` (port of `LDdecode.blackIRE`:
    /// 7.5 for NTSC setup, 0 for `--NTSCJ`).
    pub fn set_black_ire(&mut self, ire: f64) {
        self.black_ire = ire;
    }

    /// Position the decoder at an absolute input sample offset (used by the
    /// LD_START_SAMPLE diagnostic override).
    pub fn set_position_samples(&mut self, samples: u64) {
        self.fdoffset = samples;
        self.fdoffset_frac = 0.0;
    }

    /// Position at a floating point absolute input sample offset
    /// (--start_fileloc).
    pub fn set_position_samples_f64(&mut self, samples: f64) {
        let whole = samples.max(0.0).floor();
        self.fdoffset = whole as u64;
        self.fdoffset_frac = samples.max(0.0) - whole;
    }

    /// The current decode position expressed as a field index.
    pub fn field_index(&self) -> i64 {
        (self.fdoffset / self.spec.bytes_per_field() as u64) as i64
    }

    /// The current decode position as a fractional field index (keeps the
    /// sub-sample remainder used by `--start`/`roughseek`).
    pub fn field_index_f64(&self) -> f64 {
        (self.fdoffset as f64 + self.fdoffset_frac) / self.spec.bytes_per_field() as f64
    }

    /// The VBI frame number of the last decoded frame, if one was read.
    pub fn frame_number(&self) -> Option<i64> {
        self.frame_number
    }

    /// Python's `ldd.leadOut`: true once a frame's Philips codes showed two
    /// lead-out marks. The CLI stops decoding when this is set.
    pub fn lead_out(&self) -> bool {
        self.lead_out
    }

    /// The current decode position, in absolute input samples.
    pub fn position(&self) -> u64 {
        self.fdoffset
    }

    /// Decode one field the way the reference's `seek_getframenr` does: a bare
    /// `decodefield(fdoffset, 0)` with no previous-field hint, and none of the
    /// `readfield`-side work (MTF/AGC calibration, downscale, writeout, field
    /// info, output). The MTF level 0 is not a shortcut -- the reference passes
    /// 0 there, and those blocks stay in the demod cache for the real decode
    /// to reuse -- and the field's recalibrated RF levels carry over, because
    /// `getpulses` updates the shared levels in place.
    ///
    /// `frame_number` is computed from the previous *valid* field of this scan
    /// (the reference's local `prevfield`/`curfield` pair), never from state
    /// left by an earlier scan.
    pub fn scan_field(
        &mut self,
        data: &[f32],
        data_start: u64,
        final_chunk: bool,
    ) -> Result<ScannedField> {
        let start = self.fdoffset_abs();
        // Reference `decodefield(self.fdoffset, 0)` has `prevfield=None`, so
        // `wide` defaults to true and it reads `readlen_first` (not `readlen`).
        let spec = Arc::clone(&self.spec);
        let filter_gen = self.filter_gen;
        let outcome = self.assemble_field(
            data,
            data_start,
            final_chunk,
            start,
            None,
            false,
            0.0,
            true,
            spec,
            filter_gen,
            false,
        )?;
        let imtf_strength = self.calib.imtf_strength;
        let video_eq_auto = self.calib.video_eq_auto.clone();
        let (field, offset) = match outcome {
            AssembleOutcome::NeedData(needed) => return Ok(ScannedField::NeedData(needed)),
            AssembleOutcome::Eof => return Ok(ScannedField::Eof),
            AssembleOutcome::Field(assembled) => {
                let truncated = assembled.truncated;
                let (field, offset) =
                    self.finish_field(assembled, imtf_strength, video_eq_auto, false)?;
                if !field.valid && truncated {
                    return Ok(ScannedField::Eof);
                }
                (field, offset)
            }
        };
        if let Some(off) = offset {
            self.advance_fdoffset(off);
        }
        // `finish_field` already carried `field.levels` back to the decoder,
        // so a scan field's recalibrated RF levels are what the next field
        // (and the real decode) sees.
        // `decodefield` never updates the readfield-side previous-field hint,
        // so the first field of the decode after a seek is decoded without one.
        self.prevfield = None;

        let frame_number = if field.valid {
            let prev = self.scan_prev_linecode.replace(field.linecode.clone());
            prev.and_then(|p| self.decode_frame_number(&p, &field.linecode))
        } else {
            None
        };
        Ok(ScannedField::Field {
            valid: field.valid,
            readloc: field.readloc,
            frame_number,
            early_clv: self.early_clv,
        })
    }

    /// Port of `writeout`: run the EFM PLL, record the field info and hand the
    /// picture, audio and EFM back to the caller for writing.
    fn writeout(&mut self, wf: WriteableField) -> Result<WriteableField> {
        let mut wf = wf;
        if !self.defer_efm {
            wf.efm = if self.digital_audio {
                if let Some(pd) = std::env::var_os("LD_DUMP_PLL") {
                    use std::io::Write;
                    use std::sync::atomic::{AtomicUsize, Ordering};
                    static PSEQ: AtomicUsize = AtomicUsize::new(0);
                    let ps = PSEQ.fetch_add(1, Ordering::SeqCst);
                    let dir = pd.to_string_lossy().into_owned();
                    let mut f = std::fs::File::create(format!("{}/f{:03}_in.bin", dir, ps)).unwrap();
                    for &v in &wf.efm_raw {
                        let _ = f.write_all(&v.to_le_bytes());
                    }
                    drop(f);
                    let mut f = std::fs::File::create(format!("{}/f{:03}_linelocs.bin", dir, ps)).unwrap();
                    for &v in &wf.linelocs {
                        let _ = f.write_all(&v.to_le_bytes());
                    }
                    drop(f);
                    let out = self.efm.process(&wf.efm_raw);
                    let mut f = std::fs::File::create(format!("{}/f{:03}_out.bin", dir, ps)).unwrap();
                    for &v in &out {
                        let _ = f.write_all(&[v as u8]);
                    }
                    drop(f);
                    out
                } else {
                    self.efm.process(&wf.efm_raw)
                }
            } else {
                Vec::new()
            };
        } else {
            wf.efm.clear();
        }
        // 8.0 `writeout` records the commit-time metadata: audioSamples is
        // known now, efmTValues is 0 until the output stage demodulates EFM.
        // The CLI writer does that stage with `EfmProcessor` and rebuilds the
        // DB/CVBS info row from the real T-value count.
        wf.info.audio_samples = wf.audio.len() / 2;
        wf.info.efm_t_values = if self.defer_efm { 0 } else { wf.efm.len() };
        if let Some(demod) = self.ac3_demod.as_mut() {
            let mut symbols = Vec::new();
            if let Some((raw, readloc)) = wf.ac3_input.as_ref() {
                let blocksize = self.spec.blocksize as u64;
                let block_start = (readloc / blocksize) * blocksize;
                let new_start = self
                    .ac3_processed_samples
                    .saturating_sub(block_start) as usize;
                self.ac3_processed_samples = block_start + raw.len() as u64;
                if new_start < raw.len() {
                    symbols = demod.demodulate_to_symbols(&raw[new_start..]);
                }
            }
            wf.info.ac3_symbols = symbols.len();
            wf.ac3_symbols = symbols;
        } else {
            wf.info.ac3_symbols = 0;
        }
        // Backfill writes the same field a second time (the EFM PLL is
        // stateful, so a re-processed pass has a different count). Reconcile
        // the earlier entry when the count is known here; in deferred mode the
        // writer owns the per-write EFM counts for the output rows.
        if let Some(prev) = self.fieldinfo.find_seq_mut(wf.info.seq_no) {
            prev.audio_samples = wf.info.audio_samples;
            prev.ac3_symbols = wf.info.ac3_symbols;
            if !self.defer_efm {
                prev.efm_t_values = wf.info.efm_t_values;
            }
        }
        self.chroma_record.push((
            Some(wf.info.median_burst_ire),
            wf.decoded_imtf_strength,
        ));
        self.fieldinfo.push(wf.info.clone());
        self.fields_written += 1;
        Ok(wf)
    }

    /// Port of `decodeFrameNumber`: decode the Philips code data from both
    /// fields of a frame.
    fn decode_frame_number(
        &mut self,
        f1_linecode: &[Option<i64>],
        f2_linecode: &[Option<i64>],
    ) -> Option<i64> {
        // Python's `decodeFrameNumber` resets the CLV state at the top of
        // every call (self.isCLV = False; clvMinutes/Seconds/FrameNum = None),
        // so a CAV frame that follows CLV minutes is still seen as CAV. Rust
        // must mirror that: a stale `clv_minutes` from an earlier frame would
        // otherwise hit the CLV early-return below before the CAV branch is
        // reached, leaving `is_clv` stuck true and the bw_ratios history at
        // keep=900 where the reference trims it to 30 (which changes the MTF
        // mean and every subsequent redo decision).
        self.is_clv = false;
        self.clv_minutes = None;
        self.clv_seconds = None;
        self.clv_frame_num = None;
        self.early_clv = false;
        let mut leadout_count = 0i64;
        // Consecutive-frame lead-out confirmation, as in 8.0: a single
        // frame with two 0x80EEEE codes can be a mid-programme misread, so
        // require the hit on two consecutive frames.
        if !self.leadout_hit {
            self.leadout_run = 0;
        }
        self.leadout_hit = false;

        for &l in f1_linecode.iter().chain(f2_linecode) {
            let Some(l) = l else { continue };

            if l == 0x80EEEE {
                // lead-out reached
                leadout_count += 1;
                if leadout_count == 2 && !self.leadout_hit {
                    self.leadout_hit = true;
                    self.leadout_run += 1;
                    if self.leadout_run >= 2 {
                        tracing::debug!("VBI: lead-out confirmed");
                        self.lead_out = true;
                    }
                }
            } else if l == 0x88FFFF {
                // lead-in
                self.lead_in = true;
            } else if (l & 0xF0DD00) == 0xF0DD00 {
                // CLV minutes/hours
                if let Ok(minutes) = decode_bcd(l & 0xFF) {
                    if let Ok(hours) = decode_bcd((l >> 16) & 0xF) {
                        self.clv_minutes = Some(minutes + hours * 60);
                        self.is_clv = true;
                    }
                }
            } else if (l & 0xF00000) == 0xF00000 {
                // CAV frame
                if let Ok(rv) = decode_bcd(l & 0x7FFFF) {
                    self.is_clv = false;
                    return Some(rv);
                }
            } else if (l & 0x80F000) == 0x80E000 {
                // CLV picture #
                if let (Ok(sec1s), Ok(frame)) = (decode_bcd((l >> 8) & 0xF), decode_bcd(l & 0xFF)) {
                    let sec10s = ((l >> 16) & 0xF) - 0xA;
                    if sec10s >= 0 {
                        self.clv_frame_num = Some(frame);
                        self.clv_seconds = Some(sec1s + 10 * sec10s);
                        self.is_clv = true;
                    }
                }
            }

            if let Some(clv_minutes) = self.clv_minutes {
                let minute_seconds = clv_minutes * 60;
                if let Some(clv_seconds) = self.clv_seconds {
                    // newer CLV
                    let clvfps = if self.spec.sys.pal { 25 } else { 30 };
                    return Some((minute_seconds + clv_seconds) * clvfps + self.clv_frame_num.unwrap_or(0));
                } else {
                    self.early_clv = true;
                    return Some(minute_seconds);
                }
            }
        }

        None
    }

    /// Decoder metadata for the JSON sidecar (port of `build_json`).
    /// Drain the EFM timing demodulator's pending tail at end of stream (8.0
    /// `_close_outputs`: written after the last field, outside efmTValues).
    pub fn flush_efm(&mut self) -> Vec<i8> {
        if !self.digital_audio || self.defer_efm {
            return Vec::new();
        }
        self.efm.flush()
    }

    fn chroma_note(&self) -> String {
        let nominal_ire = if self.spec.sys.pal { 150.0 / 7.0 } else { 20.0 };
        let db_per_unit = self
            .spec
            .inverse_mtf_log_db(self.spec.sys_fsc_mhz * 1e6);
        chroma_correction_note(
            &self.chroma_record,
            nominal_ire,
            db_per_unit,
            self.calib.auto_chroma,
        )
    }

    fn capture_notes_with(&self, chroma_note: String) -> String {
        let mut note_parts: Vec<String> = Vec::new();
        if self.spec.sys.pal {
            note_parts.push("LaserDisc PAL: pilot burst may be present in blanking".to_string());
        }
        if self.spec.output_cvbs && self.spec.cvbs_legacy_origin {
            note_parts.push(
                "ld-decode legacy line origin: frames are not 0H-aligned (0H falls where the disc's SC/H puts it)"
                    .to_string(),
            );
        }
        note_parts.push(chroma_note);
        note_parts.join("; ")
    }

    /// CVBS `.meta` capture notes (the TBC metadata's notes with the legacy
    /// line-origin note included when `--cvbs-legacy-origin` is set).
    pub fn cvbs_capture_notes(&self) -> Option<String> {
        Some(self.capture_notes_with(self.chroma_note()))
    }

    /// Decoder metadata for the per-field database update. 8.0 calls
    /// `build_sqlite_metadata` (and with it `chroma_correction_note`, which
    /// clones and sorts the whole per-field chroma record) only for the first
    /// field insert and at close; repeating that on every field made the cost
    /// grow with the number of committed fields (about 2.2 ms/call at 50k
    /// fields and 7.7 ms/call at 168k in a release benchmark, the observed
    /// 10.6 -> 16.6 ms/field slowdown). This per-field snapshot leaves
    /// `capture_notes` empty; use `metadata()` for the first-field insert and
    /// the close-time capture-row refresh.
    pub fn metadata_light(&self) -> Option<DecoderMetadata> {
        self.metadata_impl(false)
    }

    /// Per-step metadata snapshot for the decode loop: the batch that writes
    /// the first field carries the full capture notes (8.0 builds the capture
    /// row there); later batches only refresh the field count.
    pub fn metadata_for_step(&self, first_write: bool) -> Option<DecoderMetadata> {
        if first_write {
            self.metadata()
        } else {
            self.metadata_light()
        }
    }

    /// Decoder metadata for the JSON sidecar and capture rows (port of
    /// `build_json`), including the full `capture_notes` summary.
    pub fn metadata(&self) -> Option<DecoderMetadata> {
        self.metadata_impl(true)
    }

    fn metadata_impl(&self, with_capture_notes: bool) -> Option<DecoderMetadata> {
        let m = self.metadata.as_ref()?;
        let ire_to_output = |ire: f64| {
            let hz = self.levels.iretohz(ire);
            let mut reduced = (hz - self.levels.ire0) / self.levels.hz_ire;
            reduced -= self.levels.vsync_ire;
            (((reduced * m.out_scale) + self.spec.sys_output_zero as f64)
                .clamp(0.0, 65535.0)
                + 0.5) as u16 as f64
        };
        // Current burst adjustment (matches the 2/27/19 value in build_json).
        let badj = -1.4;
        let to_sample = |us: f64| ((us * self.spec.sys_outfreq) + badj).round() as i64;

        // NTSC setup: main.py sets `blackIRE = 7.5` unless `--NTSCJ` was given
        // (Japanese discs are 0 IRE black). Blanking is always 0 IRE.
        let black = ire_to_output(self.black_ire);
        let blanking = ire_to_output(0.0);
        let white = ire_to_output(100.0);
        let capture_notes = if with_capture_notes {
            Some(self.capture_notes_with(self.chroma_note()))
        } else {
            None
        };
        Some(DecoderMetadata {
            system: if self.spec.sys.pal { ColorSystem::Pal.as_str() } else { ColorSystem::Ntsc.as_str() },
            number_of_sequential_fields: self.fieldinfo.len(),
            field_width: self.spec.sys_outlinelen,
            sample_rate: self.spec.sys_outfreq * 1e6,
            black_16b_ire: black,
            white_16b_ire: white,
            blanking_16b_ire: blanking,
            field_height: m.outlinecount,
            colour_burst_start: to_sample(self.spec.sys_color_burst_us[0]),
            colour_burst_end: to_sample(self.spec.sys_color_burst_us[1]),
            active_video_start: to_sample(self.spec.sys_active_video_us[0]),
            active_video_end: to_sample(self.spec.sys_active_video_us[1]),
            capture_notes,
        })
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    let mid = n / 2;
    if n % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// Port of `chroma_correction_note` from `metrics.py`.
fn chroma_correction_note(
    record: &[(Option<f64>, f64)],
    nominal_ire: f64,
    db_per_unit_at_fsc: f64,
    auto: bool,
) -> String {
    let usable: Vec<(f64, f64)> = record
        .iter()
        .filter_map(|&(b, s)| {
            b.filter(|&b| b.is_finite() && b > 5.0)
                .map(|b| (b, s))
        })
        .collect();
    let mut parts = vec![format!("chroma_correction={}", if auto { "auto" } else { "off" })];
    if usable.is_empty() {
        return parts.join("; ");
    }
    let bursts: Vec<f64> = usable.iter().map(|&(b, _)| b).collect();
    let strengths: Vec<f64> = usable.iter().map(|&(_, s)| s).collect();
    let written = median_f64(&mut bursts.clone());
    let uncorrected_vals: Vec<f64> = usable
        .iter()
        .map(|&(b, s)| b / 10f64.powf(s * db_per_unit_at_fsc / 20.0))
        .collect();
    let uncorrected = median_f64(&mut uncorrected_vals.clone());
    let min_s = strengths.iter().copied().fold(f64::INFINITY, f64::min);
    let max_s = strengths.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if auto {
        let strength = median_f64(&mut strengths.clone());
        parts.push(format!(
            "inverse_mtf_strength={:.3} ({:.3}..{:.3})",
            strength, min_s, max_s
        ));
        parts.push(format!(
            "inverse_mtf_gain_at_fsc_db={:.2}",
            strength * db_per_unit_at_fsc
        ));
    }
    parts.push(format!("median_burst_ire={:.2}", written));
    if auto {
        parts.push(format!("median_burst_ire_uncorrected={:.2}", uncorrected));
    }
    parts.push(format!("nominal_burst_ire={:.2}", nominal_ire));
    parts.push(format!(
        "chroma_gain_to_nominal={:.4}",
        nominal_ire / written
    ));
    parts.join("; ")
}

fn inrange(a: f64, mi: f64, ma: f64) -> bool {
    a >= mi && a <= ma
}

/// `np.round(x * 10^places) / 10^places` (round half to even).
fn roundfloat(fl: f64, places: i64) -> f64 {
    let r = 10f64.powi(places as i32);
    (fl * r).round_ties_even() / r
}

/// Read a BCD-encoded number; `Err` on any non-decimal digit.
fn decode_bcd(bcd: i64) -> Result<i64, ()> {
    if bcd == 0 {
        return Ok(0);
    }
    let digit = bcd & 0xF;
    if digit > 9 {
        return Err(());
    }
    Ok(10 * decode_bcd(bcd >> 4)? + digit)
}

/// Concatenate `parts` into `dst` (which must be pre-reserved) with the
/// per-part copies spread across the rayon pool. The destination layout is
/// identical to sequential `extend_from_slice` calls in `parts` order; only
/// the copy parallelism differs, so the produced bytes are the same.
#[allow(dead_code)]
fn write_par_concat<T: Copy + Send + Sync>(dst: &mut Vec<T>, parts: &[&[T]]) {
    let lens: Vec<usize> = parts.iter().map(|p| p.len()).collect();
    let total: usize = lens.iter().sum();
    // Grow without the zero-fill: every byte of the fresh tail is overwritten
    // by the copy below, so skipping `resize`'s memset halves the memory
    // traffic of the ~12.8MB/field assembly (identical bytes written).
    dst.reserve(total);
    let old_len = dst.len();
    unsafe { dst.set_len(old_len + total) };
    let start = old_len;
    let mut slices: Vec<&mut [T]> = Vec::with_capacity(parts.len());
    let mut rest = &mut dst[start..];
    for &l in &lens {
        let (head, tail) = rest.split_at_mut(l);
        slices.push(head);
        rest = tail;
    }
    slices
        .into_par_iter()
        .zip(parts.par_iter())
        .for_each(|(d, p)| d.copy_from_slice(p));
}

/// Values whose f32 bit patterns differ, and the largest ULP distance between
/// the two sequences (NaN payloads are not compared as numbers; the decoder's
/// channels never carry one).
fn ulp_span(a: &[f32], b: &[f32]) -> (usize, u32) {
    fn ordered(bits: u32) -> i64 {
        if bits >> 31 == 0 {
            i64::from(bits)
        } else {
            -i64::from(bits & 0x7fff_ffff)
        }
    }
    let mut n = 0usize;
    let mut worst = 0u32;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            n += 1;
            worst = worst.max((ordered(x.to_bits()) - ordered(y.to_bits())).unsigned_abs().min(u32::MAX as u64) as u32);
        }
    }
    (n, worst)
}

/// `n/ulp` as the `LD_GPU_CHECK` line prints it.
fn fmt_span((n, ulp): (usize, u32)) -> String {
    if n == 0 {
        "0".to_string()
    } else {
        format!("{n}/{ulp}ulp")
    }
}

/// Demodulate `blocks` on the GPU. A GPU failure falls back to the CPU kernel
/// (once reported); `LD_GPU_CHECK` also runs the CPU kernel and logs how far
/// apart the two are -- per block, and only when they are not bit-identical
/// (`n/ulp`: how many samples moved and by how many f32 units).
fn gpu_demod_blocks(
    gpu: &demod_gpu_exact::GpuDemodExact,
    blocks: &[(u64, &[f32])],
    mtf: f64,
    pow: Option<&[Complex64]>,
    dspec: &DemodSpecRef,
    rotdelay: i64,
) -> Vec<BlockDecode> {
    let cpu = || -> Vec<BlockDecode> {
        blocks.par_iter().map(|&(bnum, d)| demod_block_cpu(d, mtf, dspec, true, pow, rotdelay, bnum, &DemodExtras::default())).collect()
    };
    let out = match gpu.demod(blocks, mtf, pow, rotdelay, dspec) {
        Ok(v) => v,
        Err(e) => {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!("GPU demod failed, using the CPU: {e:#}");
            }
            return cpu();
        }
    };
    if std::env::var_os("LD_GPU_CHECK").is_some() {
        let reference = cpu();
        for (i, (g, c)) in out.iter().zip(&reference).enumerate() {
            let d = ulp_span(&g.video.demod, &c.video.demod);
            let d05 = ulp_span(&g.video.demod_05, &c.video.demod_05);
            let dburst = ulp_span(&g.video.demod_burst, &c.video.demod_burst);
            let draw = ulp_span(&g.video.demod_raw, &c.video.demod_raw);
            let drf = ulp_span(&g.rfhpf, &c.rfhpf);
            let efm = g
                .video
                .efm
                .iter()
                .zip(&c.video.efm)
                .map(|(x, y)| (i32::from(*x) - i32::from(*y)).unsigned_abs())
                .max()
                .unwrap_or(0);
            let aud = ulp_span(&g.video.audio[0], &c.video.audio[0]);
            // Only the blocks that are not bit-identical are worth a line: a
            // silent "0 everywhere" per block buries the one block that moved.
            // Parenthesised on purpose: in Rust `|` binds tighter than `!=`
            // (the opposite of C), so without them this would still be right --
            // but it reads wrong.
            if (d.0 | d05.0 | dburst.0 | draw.0 | drf.0 | efm as usize | aud.0) != 0 {
                crate::teeprintln!(
                    "GPUCHECK block {} len {}: demod {} | 05 {} | burst {} | raw {} | rfhpf {} | efm {} | audio {}",
                    blocks.get(i).map(|b| b.0).unwrap_or(i as u64),
                    g.video.demod.len(),
                    fmt_span(d),
                    fmt_span(d05),
                    fmt_span(dburst),
                    fmt_span(draw),
                    fmt_span(drf),
                    efm,
                    fmt_span(aud),
                );
            }
        }
    }
    out
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // Do not let a detached prefetch worker outlive the decoder: it calls
        // the C++ ducc FFT and plan cache, whose static destructors run as the
        // process exits.
        self.join_pending_prefetch();
    }
}


#[cfg(test)]
mod metadata_tests {
    use super::{Decoder, MetadataFieldState};
    use crate::request::DecodeRequest;
    use crate::spec::DecoderSpec;
    use std::sync::Arc;

    #[test]
    fn light_metadata_skips_capture_notes() {
        let spec = Arc::new(DecoderSpec::new(&DecodeRequest::default()).unwrap());
        let mut dec = Decoder::new(spec, 0);
        dec.metadata = Some(MetadataFieldState {
            out_scale: 1.0,
            outlinecount: 263,
        });
        dec.chroma_record.push((Some(20.0), 0.5));
        let light = dec.metadata_light().unwrap();
        assert!(light.capture_notes.is_none());
        assert_eq!(light.number_of_sequential_fields, dec.fieldinfo.len());
        let later = dec.metadata_for_step(false).unwrap();
        assert!(later.capture_notes.is_none());
        let full = dec.metadata().unwrap();
        let notes = full.capture_notes.expect("full metadata carries capture notes");
        assert!(notes.contains("chroma_correction="), "{notes}");
        assert!(notes.contains("median_burst_ire=20.00"), "{notes}");
        let first = dec.metadata_for_step(true).unwrap();
        assert_eq!(first.capture_notes.as_deref(), Some(notes.as_str()));
    }
}

#[cfg(test)]
mod speculation_tests {
    use super::{window_blocks, window_mismatch_text, ReferenceWindowModel};

    #[test]
    fn window_mismatch_compares_block_quantized_readloc() {
        let differs = |start: f64, predicted: f64| {
            let (p, t) = window_blocks(start, predicted, 1024, 32768);
            p != t
        };
        assert!(!differs(1000.0 + 1024.0 + 32767.0, 1002.0 + 1024.0 + 32767.0));
        assert!(differs(1024.0 + 32768.0, 1024.0 + 32767.0));
        assert!(differs(500.0, 1024.0 + 32768.0));
    }

    #[test]
    fn window_mismatch_detail_matches_reference_text() {
        // Stock GGV1069 full decode rows: field 8 (true block 5311, predicted
        // one block early) and field 30 (true 5759, predicted one late).
        let text = |start: f64, predicted: f64| {
            let (p, t) = window_blocks(start, predicted, 1024, 32768);
            window_mismatch_text(p, t)
        };
        assert_eq!(
            text(174_039_919.0, 174_031_871.0),
            "predicted window block 5310, true 5311 (delta -1)"
        );
        assert_eq!(
            text(188_738_651.0, 188_744_704.0),
            "predicted window block 5760, true 5759 (delta +1)"
        );
    }

    #[test]
    fn reference_window_steady_predictor_tracks_rebase_history() {
        let mut model = ReferenceWindowModel::new(668546.0, 666004.0, 36);
        model.reset(1_000_000.0, false);
        let mut start = 1_000_000.0;
        for i in 0..64 {
            let is_first = i % 2 == 1;
            let next = start + if is_first { 668_546.0 } else { 666_004.0 };
            let _ = model.begin_field(start);
            model.finish_field(start, next, is_first);
            start = next;
        }
        let predicted = model.begin_field(start);
        assert!((predicted - start).abs() < 2.0);
    }

    #[test]
    fn reference_window_reentry_cancel_and_reset() {
        let mut model = ReferenceWindowModel::new(668546.0, 666004.0, 36);
        model.reset(1_000_000.0, false);
        let first = model.begin_field(1_000_000.0);
        // A partial-window decode asks for more data and retries the field.
        assert_eq!(model.begin_field(1_000_000.0), first);
        model.finish_field(1_000_000.0, 1_666_004.0, false);
        assert_eq!(model.next_seq, 1);
        let skipped = model.begin_field(1_666_004.0);
        assert_eq!(skipped, 1_666_004.0);
        model.cancel_field();
        assert_eq!(model.pending_prediction, None);
        // After a hard reset the model starts again from the current truth.
        model.reset(2_000_000.0, true);
        assert_eq!(model.next_seq, 0);
        assert_eq!(model.begin_field(2_000_000.0), 2_000_000.0);
        model.finish_field(2_000_000.0, 2_668_546.0, true);
        assert_eq!(model.next_seq, 1);
        assert_eq!(model.pending_prediction, None);
    }
}

#[cfg(test)]
mod fieldinfo_tests {
    use super::{FieldInfoEntry, FieldInfoRing, FIELD_HISTORY};

    fn entry(seq: usize) -> FieldInfoEntry {
        FieldInfoEntry {
            is_first_field: seq % 2 == 1,
            sync_conf: 0,
            seq_no: seq,
            disk_loc: seq as f64,
            file_loc: seq as u64,
            median_burst_ire: 0.0,
            drop_outs: None,
            field_phase_id: 1,
            decode_faults: None,
            vits_metrics: None,
            vbi: None,
            audio_samples: 0,
            efm_t_values: 0,
            ac3_symbols: 0,
        }
    }

    #[test]
    fn ring_keeps_last_three_and_counts_all() {
        let mut ring = FieldInfoRing::new();
        assert!(ring.is_empty());
        assert_eq!(ring.len(), 0);
        assert!(ring.last().is_none());
        assert!(ring.find_seq_mut(1).is_none());
        for i in 1..=7 {
            ring.push(entry(i));
            assert_eq!(ring.len(), i);
            assert!(!ring.is_empty());
            assert_eq!(ring.last().unwrap().seq_no, i);
            assert_eq!(ring.get(-1).unwrap().seq_no, i);
            if i >= 2 {
                assert_eq!(ring.get(-2).unwrap().seq_no, i - 1);
            }
            if i >= 3 {
                assert_eq!(ring.get(-3).unwrap().seq_no, i - 2);
            }
            assert!(ring.get(-(FIELD_HISTORY as isize + 1)).is_none());
            assert!(ring.get(0).is_none());
        }
        // Only the last three survive: the newest match is returned first and
        // an evicted seq_no is gone.
        assert_eq!(ring.find_seq_mut(7).unwrap().seq_no, 7);
        assert_eq!(ring.find_seq_mut(5).unwrap().seq_no, 5);
        assert!(ring.find_seq_mut(4).is_none());
        let prev = ring.find_seq_mut(6).unwrap();
        prev.audio_samples = 42;
        assert_eq!(ring.get(-2).unwrap().audio_samples, 42);
    }
}
