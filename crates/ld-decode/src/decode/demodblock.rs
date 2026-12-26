//! Per-block RF demodulation (port of `RFDecode.demodblock_cpu` /
//! `demodblock_sync` from the Python ld-decode).
//!
//! Signal path (mirroring the Python reference exactly):
//! - `indata_fft = fft(data[:blocklen])` (complex f64 FFT)
//! - rfhpf = `ifft(indata_fft * Frfhpf).real` cut to
//!   `[blockcut - rotdelay : -blockcut_end - rotdelay]`, cast to f32
//! - EFM = `ifft(indata_fft * Fefm).real` cut to
//!   `[blockcut : -blockcut_end]`, clipped to i16
//! - `indata_fft_filt = indata_fft * RFVideo` (* MTF**mtf_level when nonzero)
//! - hilbert = ifft(indata_fft_filt); demod = unwrap_hilbert(freq_hz)
//! - demod_fft = fft(clip(demod, 1.5e6, freq_hz*0.75))
//! - out_video = ifft(demod_fft * FVideo).real etc., each `astype(f32)` when
//!   stored, cut to `[blockcut : -blockcut_end]`
//! - analog audio: sliced short-FFT demod, `astype(f32)`, cut to
//!   `[blockcut//fdiv : -blockcut_end//fdiv]`
//!
//! All FFTs are the vendored ducc0 library via `crate::ffi_ducc`, which
//! reproduces `scipy.fft` (scipy >= 1.18) bit-for-bit; the demod runs in f64
//! and only downcasts where the Python does (`.astype(np.float32)`).
#![allow(dead_code)]

use rustfft::num_complex::{Complex32, Complex64};

use crate::ffi_ducc;
use crate::spec::{np_cmul, np_cpow, CalibLevels, Filters};

/// A borrow of everything a demodulation block needs from the spec, so the
/// demod functions stay decoupled from the full `DecoderSpec`.
pub(crate) struct DemodSpecRef<'a> {
    pub freq: f64,
    pub freq_half: f64,
    pub freq_hz: f64,
    pub blocklen: usize,
    pub blockcut: usize,
    pub blockcut_end: usize,
    pub filters: &'a Filters,
    pub levels: &'a CalibLevels,
}

impl<'a> DemodSpecRef<'a> {
    /// Fresh reference (used by the one-shot delay measurement in `spec.rs`).
    pub fn new(
        freq: f64,
        freq_half: f64,
        freq_hz: f64,
        blocklen: usize,
        filters: &'a Filters,
        levels: &'a CalibLevels,
    ) -> Self {
        Self::with_plans(freq, freq_half, freq_hz, blocklen, filters, levels)
    }

    /// Share the spec's configuration.
    pub fn with_plans(
        freq: f64,
        freq_half: f64,
        freq_hz: f64,
        blocklen: usize,
        filters: &'a Filters,
        levels: &'a CalibLevels,
    ) -> Self {
        Self {
            freq,
            freq_half,
            freq_hz,
            blocklen,
            blockcut: 1024,
            blockcut_end: filters.block_cut_end(),
            filters,
            levels,
        }
    }

    #[allow(dead_code)]
    pub fn iretohz(&self, ire: f64) -> f64 {
        self.levels.iretohz(ire)
    }
}

/// The video channels produced by one demodulated block (before or after the
/// overlap-save cut). Stored as f32 exactly where the Python reference casts
/// to float32.
#[derive(Clone)]
pub(crate) struct VideoChannels {
    /// Regular (filtered) video output.
    pub demod: Vec<f32>,
    /// Unfiltered instantaneous frequency.
    pub demod_raw: Vec<f32>,
    /// 0.5 MHz lowpass path, used for sync detection.
    pub demod_05: Vec<f32>,
    /// Colour-burst bandpass path.
    pub demod_burst: Vec<f32>,
    /// PAL 3.75 MHz pilot path (empty on NTSC).
    pub demod_pilot: Vec<f32>,
    /// Stage-1 demodulated analog audio, [left, right] (decimated by fdiv).
    pub audio: [Vec<f32>; 2],
    /// EFM equalised signal, clipped to i16.
    pub efm: Vec<i16>,
    /// PAL audio image beat passed through the demod channel filter
    /// (`demod_image`); empty when the image canceller is inactive.
    pub demod_image: Vec<f32>,
}

/// Decoder-wide optional demodulation stages (RF echo, V4300D spur subtract,
/// audio carrier canceller, PAL audio image canceller). Shared by all worker
/// threads; the stateful stages are behind a mutex.
#[derive(Default)]
pub(crate) struct DemodExtras {
    pub echo: Option<std::sync::Mutex<crate::decode::rf_echo::RfEcho>>,
    pub v4300d: Option<crate::decode::spur_cancel::V4300d>,
    pub audio_carrier_cancel: Option<crate::decode::spur_cancel::AudioCarrierCancel>,
    pub image_cancel: Option<std::sync::Mutex<crate::decode::image_cancel::PalImageCancel>>,
}

impl DemodExtras {
    pub(crate) fn is_empty(&self) -> bool {
        self.echo.is_none()
            && self.v4300d.is_none()
            && self.audio_carrier_cancel.is_none()
            && self.image_cancel.is_none()
    }
}

/// One demodulated block: the video channels plus the (always-cut) RF
/// highpass used for dropout detection.
#[derive(Clone)]
pub(crate) struct BlockDecode {
    pub video: VideoChannels,
    pub rfhpf: Vec<f32>,
}

/// Per-thread work buffers for [`demod_block_cpu`], reused across blocks.
///
/// The kernel runs ~21 times per field and each call used to allocate about a
/// dozen 128-512 KB buffers, nearly all of them holding a pure intermediate.
/// Every buffer here is either fully written by the step that produces it or
/// explicitly initialised, so reusing one cannot change a value: the kernel's
/// arithmetic, operand order and rounding are untouched. Sizes are refitted per
/// call, so any block length this crate demodulates works.
#[derive(Default)]
struct Scratch {
    /// f64 view of the block's samples, feeding the input r2c.
    samples: Vec<f64>,
    /// `fft_real_full` of the block (full Hermitian spectrum); later reused to
    /// hold `demod_fft`, whose input spectrum is dead by then.
    indata: Vec<Complex64>,
    /// Batched spectra: four `blocklen` rows of filter products, inverse
    /// transformed in two batched calls per block (see the kernel body).
    batch_spec: Vec<Complex64>,
    /// Output of the batched *real* inverse (`irfft_batch_rows_strided`),
    /// which unlike the complex one cannot run in place: ducc's c2r forbids a
    /// batch that aliases its input. Two `blocklen` rows, allocated on first
    /// use and reused -- the scalar `irfft` it replaces allocated a fresh
    /// `blocklen` buffer per channel, so this is no more memory than before.
    real_batch: Vec<f64>,
    /// `unwrap_hilbert` output, clamped in place for the second r2c.
    demod_buf: Vec<f64>,
}

thread_local! {
    /// `Option` so the kernel can move the buffers out for the duration of a
    /// block (a panic just means the next block reallocates them).
    static SCRATCH: std::cell::RefCell<Option<Box<Scratch>>> =
        std::cell::RefCell::new(None);
}

/// Port of `utils.unwrap_hilbert`: recover the instantaneous frequency (Hz,
/// in the range [0, freq_hz)) of an analytic (complex) signal via the
/// conjugate-product FM discriminator, in f64 like the reference.
pub(crate) fn unwrap_hilbert(hilbert: &[Complex64], freq_hz: f64) -> Vec<f64> {
    let mut out = Vec::new();
    unwrap_hilbert_into(hilbert, freq_hz, &mut out);
    out
}

/// [`unwrap_hilbert`] into a caller-owned buffer that is reused across blocks.
///
/// The loop writes `1..len` only — index 0 stays the `0.0` the reference's
/// `vec![0.0; len]` starts with — so the buffer is truncated to the new length
/// and index 0 is set explicitly; every other element is overwritten.
pub(crate) fn unwrap_hilbert_into(hilbert: &[Complex64], freq_hz: f64, out: &mut Vec<f64>) {
    use std::f64::consts::TAU;
    let len = hilbert.len();
    if out.len() != len {
        out.clear();
        out.resize(len, 0.0);
    }
    if len == 0 {
        return;
    }
    out[0] = 0.0;
    let scale = freq_hz / TAU;
    // Single pass: the conjugate-product components, the UCRT `atan2` and the
    // wrap/normalise step are all per-index independent, so they are fused.
    // The previous shape materialised `pre` and `pim` — two f64 arrays per
    // call — only to consume them once, then walked `out` a second time to
    // normalise. Arithmetic per element is unchanged:
    //
    // numba's jitted complex128 multiply uses the plain 4-product formula
    // (no FMA), NOT numpy's SIMD fmaddsub kernel, and
    // `d < 0 ? (d + TAU) * scale : d * scale` is the original
    // `if d < 0 { d += TAU }; d * scale`. Verified bit-for-bit against numba
    // 0.62 complex multiply on real data.
    let i = unwrap_hilbert_simd(hilbert, out, 1, scale);
    for i in i..len {
        let z = hilbert[i];
        let w = hilbert[i - 1];
        let (a, bb) = (z.re, z.im);
        let (c, dd) = (w.re, -w.im); // conj(w)
        let pre = a * c - bb * dd;
        let pim = a * dd + bb * c;
        let d = crate::spec::libm_atan2::call(pim, pre);
        out[i] = if d < 0.0 { (d + TAU) * scale } else { d * scale };
    }
}



/// Four-lane fast path for [`unwrap_hilbert_into`], returning the index the
/// scalar loop should resume at.
///
/// The `atan2` port is ~80% of the loop's cost (10.1 of the 12.9 ns/element
/// this machine measures), so groups of four go through the bit-exact 4-lane
/// AVX2 port. Each lane keeps the scalar op sequence exactly — the `pre`/`pim`
/// products, the wrap and the scale are the same instructions — and a group the
/// vector port *declines* (a lane with a NaN/inf/subnormal/zero operand or an
/// exponent gap the early-out branches would swallow) is handed to the scalar
/// call instead, so both paths produce identical bits. A run of declined
/// groups gives up on the vector path for the rest of the slice rather than
/// paying the gather twice on data that is not shaped like the port's class.
#[cfg(target_feature = "avx2")]
#[inline]
fn unwrap_hilbert_simd(hilbert: &[Complex64], out: &mut [f64], from: usize, scale: f64) -> usize {
    use std::f64::consts::TAU;
    let len = hilbert.len();
    let mut i = from;
    let mut declined_groups = 0u32;
    let mut ya = [0.0f64; 4];
    let mut xa = [0.0f64; 4];
    let mut da = [0.0f64; 4];
    while i + 4 <= len && declined_groups < 8 {
        for k in 0..4 {
            let z = hilbert[i + k];
            let w = hilbert[i + k - 1];
            let (a, bb) = (z.re, z.im);
            let (c, dd) = (w.re, -w.im); // conj(w)
            xa[k] = a * c - bb * dd;
            ya[k] = a * dd + bb * c;
        }
        let vector_ok = crate::optimized::ucrt_atan2::atan2_4(&ya, &xa, &mut da);
        for k in 0..4 {
            let d = if vector_ok {
                da[k]
            } else {
                crate::spec::libm_atan2::call(ya[k], xa[k])
            };
            out[i + k] = if d < 0.0 { (d + TAU) * scale } else { d * scale };
        }
        if !vector_ok {
            declined_groups += 1;
        }
        i += 4;
    }
    i
}

/// Non-AVX2 targets run the whole loop scalar.
#[cfg(not(target_feature = "avx2"))]
#[inline]
fn unwrap_hilbert_simd(_hilbert: &[Complex64], _out: &mut [f64], from: usize, _scale: f64) -> usize {
    from
}

/// Cut of a demodulated channel: `[blockcut : -blockcut_end]` (Python slice).
fn cut_block(data: &[f32], spec: &DemodSpecRef) -> Vec<f32> {
    let start = spec.blockcut.min(data.len());
    let end = data.len().saturating_sub(spec.blockcut_end);
    if start >= end {
        Vec::new()
    } else {
        data[start..end].to_vec()
    }
}

/// The output range one channel keeps: `[blockcut : -blockcut_end]` when the
/// caller asked for a cut, the whole array otherwise.
pub(crate) fn kept_range(len: usize, spec: &DemodSpecRef, cut: bool) -> (usize, usize) {
    if cut {
        (
            spec.blockcut.min(len),
            len.saturating_sub(spec.blockcut_end),
        )
    } else {
        (0, len)
    }
}

/// `cut(roll(ifft(x).re as f32))` in a single pass.
///
/// `offset` is the `np.roll(..., -offset)` shift and `start..end` the kept
/// slice. Rolling first and slicing afterwards visits exactly the source
/// indices `(i + offset) % len`, so gathering them in one go is byte-identical
/// to the old convert-everything / `rotate_left` / copy-the-middle chain, with
/// two passes over a 32768-element buffer per channel removed.
fn rolled_f32_range(data: &[Complex64], offset: usize, start: usize, end: usize) -> Vec<f32> {
    let len = data.len();
    let end = end.min(len);
    if len == 0 || start >= end {
        return Vec::new();
    }
    let off = offset % len;
    let n = end - start;
    // `start` and `off` are both `< len`, so one conditional subtract lands on
    // the first source index; from there the gather runs off the end of `data`
    // at most once, i.e. it is two contiguous runs. Splitting them removes the
    // per-element wrap branch and the bounds check that the single loop needed
    // (measured 16.0 -> 6.1 us for a 32768-element block, same values).
    let s0 = {
        let s = start + off;
        if s >= len {
            s - len
        } else {
            s
        }
    };
    let first = (len - s0).min(n);
    let mut out: Vec<f32> = Vec::with_capacity(n);
    out.extend(data[s0..s0 + first].iter().map(|c| c.re as f32));
    out.extend(data[..n - first].iter().map(|c| c.re as f32));
    out
}

/// `cut(demod.astype(f32))` for the raw channel, built at the kept range only.
fn f32_at_range(demod: &[f64], spec: &DemodSpecRef, cut: bool) -> Vec<f32> {
    let (start, end) = kept_range(demod.len(), spec, cut);
    if start >= end {
        return Vec::new();
    }
    demod[start..end].iter().map(|&v| v as f32).collect()
}

/// `cut_rfhpf`, taken straight off the complex inverse-FFT output: `.re` and
/// the f32 cast are the same value the old chain (complex -> f64 Vec -> f32
/// Vec -> cut) produced, with two arrays' worth of traffic removed. The slice
/// arithmetic is unchanged, including the negative-index stop.
fn cut_rfhpf(data: &[Complex64], spec: &DemodSpecRef, rotdelay: i64) -> Vec<f32> {
    let len = data.len() as i64;
    let start_raw = spec.blockcut as i64 - rotdelay;
    // Python slice stop = -blockcut_end - rotdelay (negative index).
    let stop_raw = -((spec.blockcut_end as i64) + rotdelay);
    let start = start_raw.clamp(0, len);
    let stop = if stop_raw < 0 {
        (len + stop_raw).clamp(0, len)
    } else {
        stop_raw.clamp(0, len)
    };
    if start >= stop {
        Vec::new()
    } else {
        data[start as usize..stop as usize]
            .iter()
            .map(|v| v.re as f32)
            .collect()
    }
}





/// Write one stage-dump file into the LD_DUMP_PIPE dir (first block only).
fn pipe_write(dir: &str, name: &str, bytes: &[u8]) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::File::create(std::path::Path::new(dir).join(name)) {
        let _ = f.write_all(bytes);
    }
}

fn pipe_f64(v: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn pipe_cf(v: &[Complex64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 16);
    for &c in v {
        out.extend_from_slice(&c.re.to_le_bytes());
        out.extend_from_slice(&c.im.to_le_bytes());
    }
    out
}

/// Precompute `MTF ** mtf_level` for one demodulation pass. The whole field
/// (window + prefetch) is demodulated at a single MTF, so this is computed
/// once per field and shared by every block; the per-element values are
/// identical to computing them inside each block, so outputs stay bit-identical.
///
/// Run in parallel because it sits on the prefetch batch's *critical path*:
/// each element is a raw-dylib `cpow` call (UCRT on Windows, libm elsewhere),
/// ~3 ms for the whole
/// 32768-point filter, and the batch cannot dispatch a single block until the
/// spectrum exists (measured: the dispatch task enters at +7 µs and does not
/// start a block until +3048 µs, with the whole pool idle). The map is over
/// independent elements whose only shared state is the input slice, so running
/// it on the pool makes the memo miss cost ~0.3 ms instead of ~3 ms serial.
/// Each element performs the same `np_cpow` call on the same input, and
/// `collect` preserves order, so the result is bit-identical to a serial loop.
pub(crate) fn compute_mtf_pow(mtf: &[Complex64], mtf_level: f64) -> Vec<Complex64> {
    use rayon::prelude::*;
    let out: Vec<Complex64> = mtf
        .par_iter()
        .map(|f| {
            if mtf_level == 0.0 {
                Complex64::new(1.0, 0.0)
            } else {
                np_cpow(*f, Complex64::new(mtf_level, 0.0))
            }
        })
        .collect();
    // Parity-debug instrumentation: dump the filter this call consumed and the
    // `cpow` result, so a cross-platform run can be diffed bit-for-bit. This is
    // the only platform-bound call left on the MTF path (raw-dylib `ucrtbase!cpow`
    // on Windows, libm elsewhere), so a `mtf` match plus a `pow` mismatch is the
    // signature of a `cpow` divergence. One lookup per call (~0.5 per field), not
    // per element.
    static DUMP_DIR: crate::envflag::CachedVar =
        crate::envflag::CachedVar::new("LD_DUMP_MTFPOW");
    if let Some(dir) = DUMP_DIR.get() {
        let dir = dir.to_string_lossy();
        dump_cf(&dir, mtf, mtf_level, false);
        dump_cf(&dir, &out, mtf_level, true);
    }
    out
}

/// Write a `[Complex64]` as raw little-endian re/im f64 pairs, keyed by call
/// index and MTF level (see `compute_mtf_pow`). Enabled only by
/// `LD_DUMP_MTFPOW`, which takes a directory path ending in a separator.
fn dump_cf(dir: &str, v: &[Complex64], mtf_level: f64, out: bool) {
    use std::io::Write;
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let k = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed) / 2;
    let tag = if out { "pow" } else { "mtf" };
    let path = format!("{}{}{:03}.bin", dir, tag, k);
    if let Ok(mut f) = std::fs::File::create(&path) {
        let mut bytes = Vec::with_capacity(v.len() * 16);
        for c in v {
            bytes.extend_from_slice(&c.re.to_le_bytes());
            bytes.extend_from_slice(&c.im.to_le_bytes());
        }
        let _ = f.write_all(&bytes);
    }
    if out {
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("{}levels.txt", dir))
        {
            let _ = writeln!(f, "{:03} {:.17e} {}", k, mtf_level, v.len());
        }
    }
}

/// Demodulate one block (port of `demodblock_cpu`).
///
/// `data` must have at least `blocklen` samples (the caller guarantees it).
/// When `cut`, the channels are trimmed like the Python reference; `rfhpf` is
/// always trimmed. `mtf_pow` is the precomputed `MTF ** mtf_level` for this
/// pass (all blocks of a field share the same MTF); `None` skips the MTF
/// multiply entirely (mtf 0, e.g. the synthetic delay measurement).
#[allow(clippy::too_many_arguments)]
/// Cheap always-on profiling counters for the demod kernel: total calls and
/// total CPU nanoseconds spent inside them. Used by the LD_TIMING breakdown to
/// tell how much demod work each field actually triggers.
pub(crate) mod demod_prof {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(crate) static CALLS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static NANOS: AtomicU64 = AtomicU64::new(0);

    /// Stage labels for the `LD_DEMODTIME` breakdown, in `STAGE_NANOS` order.
    pub(crate) const STAGE_NAMES: [&str; 13] = [
        "indata_rfft",
        "rfhpf_cmul",
        "rfhpf_ifft",
        "efm_cmul",
        "efm_ifft",
        "audio",
        "video_cmul",
        "hilbert_ifft",
        "unwrap",
        "clip_rfft",
        "demod_raw",
        "fvideo",
        "cut",
    ];

    #[allow(clippy::declare_interior_mutable_const)]
    const ZERO: AtomicU64 = AtomicU64::new(0);
    pub(crate) static STAGE_NANOS: [AtomicU64; 13] = [
        ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO,
    ];

    /// `LD_DEMODTIME`: only then does the kernel pay for the stage timers.
    pub(crate) fn enabled() -> bool {
        static ON: crate::envflag::CachedFlag = crate::envflag::CachedFlag::new();
        ON.get("LD_DEMODTIME")
    }

    pub(crate) fn snapshot() -> (u64, u64) {
        (
            CALLS.load(Ordering::Relaxed),
            NANOS.load(Ordering::Relaxed),
        )
    }

    pub(crate) fn stage_snapshot() -> [u64; 13] {
        std::array::from_fn(|i| STAGE_NANOS[i].load(Ordering::Relaxed))
    }
}

/// Rolling stage timer for the `LD_DEMODTIME` breakdown. One instance is
/// created per demod block and `mark`ed at each stage boundary; the elapsed
/// time since the previous mark is charged to the stage that was current.
/// With the probe off (`on == false`) `mark` is a branch plus a move.
pub(crate) struct StageT {
    on: bool,
    stage: usize,
    at: std::time::Instant,
}

impl StageT {
    #[inline]
    pub(crate) fn new(stage: usize) -> Self {
        let on = demod_prof::enabled();
        StageT {
            on,
            stage,
            at: std::time::Instant::now(),
        }
    }

    /// Charge the time since the last mark to the current stage, then switch.
    #[inline]
    pub(crate) fn mark(&mut self, stage: usize) {
        if self.on {
            demod_prof::STAGE_NANOS[self.stage].fetch_add(
                self.at.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            self.at = std::time::Instant::now();
        }
        self.stage = stage;
    }
}

impl Drop for StageT {
    #[inline]
    fn drop(&mut self) {
        if self.on {
            demod_prof::STAGE_NANOS[self.stage].fetch_add(
                self.at.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }
}

/// Per-field deltas of the stage counters — summed over every worker thread,
/// so the total is the field's demod **CPU**, not its wall time.
pub(crate) fn stage_deltas() -> [u64; 13] {
    use std::sync::Mutex;
    static PREV: Mutex<[u64; 13]> = Mutex::new([0; 13]);
    let now = demod_prof::stage_snapshot();
    let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = [0u64; 13];
    for i in 0..13 {
        out[i] = now[i].saturating_sub(prev[i]);
        prev[i] = now[i];
    }
    out
}

pub(crate) struct DemodProf(std::time::Instant);

impl DemodProf {
    #[inline]
    pub(crate) fn start() -> Self {
        let _ = demod_prof::CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        DemodProf(std::time::Instant::now())
    }
}

impl Drop for DemodProf {
    #[inline]
    fn drop(&mut self) {
        demod_prof::NANOS.fetch_add(
            self.0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// Ranges `(lo, hi)` of the six PAL audio-carrier bands per carrier:
/// carrier, lower flank, upper flank. `nfft` is the block spectrum length
/// (`blocklen/2+1`). Exposed for the GPU path, which gathers these bands from
/// the spectrum instead of reading it on the host.
pub(crate) fn pal_band_ranges(spec: &DemodSpecRef, nfft: usize) -> Vec<(usize, usize)> {
    let fpb = spec.freq_hz / spec.blocklen as f64;
    let range = |f0: f64, width: f64| -> (usize, usize) {
        let lo = ((f0 - width) / fpb) as i64;
        let hi = ((f0 + width) / fpb) as i64 + 1;
        let lo = lo.clamp(0, nfft as i64) as usize;
        let hi = (hi.max(0) as usize).min(nfft).max(lo);
        (lo, hi)
    };
    let mut out = Vec::with_capacity(6);
    for fcarrier in spec.filters.audio_carrier_freqs {
        out.push(range(fcarrier, 40e3));
        out.push(range(fcarrier - 175e3, 75e3));
        out.push(range(fcarrier + 175e3, 75e3));
    }
    out
}

/// Mean bin power over a spectrum slice (NaN when empty).
pub(crate) fn bandpower(x: &[Complex64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    let vals: Vec<f64> = x
        .iter()
        .map(|c| {
            let mag = crate::spec::np_abs(*c);
            mag * mag
        })
        .collect();
    crate::decode::pairwise_sum_f64(&vals) / vals.len() as f64
}

/// Evaluate the PAL carrier threshold test from band powers in
/// `pal_band_ranges` order.
pub(crate) fn pal_bands_present(bandpowers: &[f64]) -> bool {
    let threshold = 5.0f64;
    for c in bandpowers.chunks_exact(3) {
        let carrier = c[0];
        let flank = (c[1] + c[2]) / 2.0;
        if carrier < threshold * flank {
            return false;
        }
    }
    true
}

/// PAL audio-carrier presence test (port of `pal_audio_carriers_present`).
fn pal_audio_carriers_present(indata_fft: &[Complex64], spec: &DemodSpecRef) -> bool {
    let powers: Vec<f64> = pal_band_ranges(spec, indata_fft.len())
        .into_iter()
        .map(|(lo, hi)| {
            if lo >= hi {
                f64::NAN
            } else {
                bandpower(&indata_fft[lo..hi])
            }
        })
        .collect();
    pal_bands_present(&powers)
}

fn cut_f32_slice(data: &[f32], spec: &DemodSpecRef, cut: bool) -> Vec<f32> {
    let (start, end) = kept_range(data.len(), spec, cut);
    if start >= end {
        Vec::new()
    } else {
        data[start..end].to_vec()
    }
}

/// Demodulate one block (port of ld-decode 8.0 `RFDecode.demodblock`, half-rate
/// chain). `data` must hold at least `blocklen` samples. `mtf_response` is the
/// precomputed half-spectrum MTF response for this decoder MTF level (`None`
/// skips the MTF multiply, i.e. level 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn demod_block_cpu(
    data: &[f32],
    mtf_level: f64,
    spec: &DemodSpecRef,
    cut: bool,
    mtf_response: Option<&[Complex64]>,
    rotdelay: i64,
    block_no: u64,
    extras: &DemodExtras,
) -> BlockDecode {
    let _prof = DemodProf::start();
    let _ = (mtf_level, block_no);
    let blocklen = spec.blocklen;
    let nrf = blocklen / 2 + 1;
    let demod_len = blocklen / 2;
    let freq_hz_demod = spec.freq_hz / 2.0;
    let filters = &spec.filters;

    // indata_fft = npfft.rfft(data[:blocklen]) -- f64 real transform.
    let samples: Vec<f64> = data[..blocklen].iter().map(|&v| f64::from(v)).collect();
    let mut indata_fft = ffi_ducc::rfft(&samples);
    debug_assert_eq!(indata_fft.len(), nrf);
    if let Some(echo) = &extras.echo {
        if let Some(corrected) = echo.lock().unwrap().apply(&indata_fft) {
            indata_fft = corrected;
        }
    }

    // rfhpf = irfft(indata_fft * Frfhpf_half, n=blocklen), cut with rotdelay.
    // The dropout highpass sees the echo-corrected input before the V4300D
    // spur subtractor (8.0 computes it above `apply_v4300d`).
    let rfhpf_full = ffi_ducc::irfft(
        &indata_fft
            .iter()
            .zip(&filters.frfhpf_half)
            .map(|(&a, &b)| np_cmul(a, b))
            .collect::<Vec<_>>(),
        blocklen,
    );
    let rfhpf: Vec<f32> = {
        let len = rfhpf_full.len() as i64;
        let start_raw = spec.blockcut as i64 - rotdelay;
        let stop_raw = -((spec.blockcut_end as i64) + rotdelay);
        let start = start_raw.clamp(0, len) as usize;
        let stop = if stop_raw < 0 {
            (len + stop_raw).clamp(0, len) as usize
        } else {
            stop_raw.clamp(0, len) as usize
        };
        if start >= stop {
            Vec::new()
        } else {
            rfhpf_full[start..stop].iter().map(|&v| v as f32).collect()
        }
    };

    // V4300D spur removal (PAL only): EFM, video, audio and image cancel all
    // see the corrected half spectrum from here on.
    if let Some(v) = &extras.v4300d {
        if let Some(corrected) = v.apply(&indata_fft) {
            indata_fft = corrected;
        }
    }

    // EFM inverse: one-sided half-spectrum filter product, clamped to i16
    // below. Computed from the post-V4300D spectrum.
    let efm_full = ffi_ducc::irfft(
        &indata_fft
            .iter()
            .zip(&filters.fefm_half)
            .map(|(&a, &b)| np_cmul(a, b))
            .collect::<Vec<_>>(),
        blocklen,
    );

    // indata_fft_filt = indata_fft * RFVideo_half; PAL carriers notch; MTF.
    let mut indata_filt: Vec<Complex64> = indata_fft
        .iter()
        .zip(&filters.rfvideo_half)
        .map(|(&a, &b)| np_cmul(a, b))
        .collect();
    if let Some(fc) = &filters.fcutpal_half {
        if pal_audio_carriers_present(&indata_fft, spec) {
            for (a, &b) in indata_filt.iter_mut().zip(fc) {
                *a = np_cmul(*a, b);
            }
        }
    }
    if let Some(resp) = mtf_response {
        for (a, &b) in indata_filt.iter_mut().zip(resp) {
            *a = np_cmul(*a, b);
        }
    }

    // Half-rate analytic signal: ifft of the positive bins below Nyquist.
    let hilbert = ffi_ducc::ifft(&indata_filt[..demod_len]);
    let mut demod = unwrap_hilbert(&hilbert, freq_hz_demod);

    // PAL audio image beat: fitted per block from the unclipped demod, beside
    // it (the servos and metrics keep reading the main demod).
    let image: Option<Option<Vec<f32>>> = extras.image_cancel.as_ref().map(|m| {
        let pic = m.lock().unwrap();
        pic.compute(&indata_fft, &hilbert, &demod)
    });

    // demod_raw: unfiltered demod written back over sample pairs.
    let mut raw_full = vec![0.0f32; blocklen];
    if demod_len > 0 {
        for m in 0..demod_len {
            raw_full[2 * m] = demod[m] as f32;
        }
        for m in 0..demod_len - 1 {
            raw_full[2 * m + 1] = demod[m + 1] as f32;
        }
        raw_full[blocklen - 1] = demod[demod_len - 1] as f32;
    }

    // Clip in place; centre on blanking and cast to f32; single-precision rfft.
    for v in demod.iter_mut() {
        *v = v.clamp(1_500_000.0, freq_hz_demod * 0.75);
    }
    let centre = filters.fvideo_rfft_centre;
    let centred: Vec<f32> = demod.iter().map(|&v| (v - centre) as f32).collect();
    let mut spectrum = ffi_ducc::rfft_f32(&centred);
    let nh = blocklen / 4 + 1;
    debug_assert_eq!(spectrum.len(), nh);
    if let Some(acc) = &extras.audio_carrier_cancel {
        acc.apply(&indata_fft, &mut spectrum, centre);
    }

    // Product of the single-precision spectrum with each stack row
    // (complex64 multiply with numpy's fmaf arithmetic), zero-padded to
    // blocklen/2+1 for the full-length inverse.
    let channels = filters.fvideo_rfft32.len();
    // NTSC has 3 video rows, one short of ducc's 4-float batch lane group, so
    // `f32_c2r_batch_rows` pads to 4 with a zero row (skipped via `channels`
    // below) and the real rows take the vectorised path.
    let batch_rows = ffi_ducc::f32_c2r_batch_rows(channels);
    let padded = blocklen / 2 + 1;
    let mut prod: Vec<Complex32> = vec![Complex32::new(0.0, 0.0); batch_rows * padded];
    for (c, row) in filters.fvideo_rfft32.iter().enumerate() {
        let base = c * padded;
        for k in 0..nh {
            let a = spectrum[k];
            let b = row[k];
            let re = a.re.mul_add(b.re, -(a.im * b.im));
            let im = a.re.mul_add(b.im, a.im * b.re);
            prod[base + k] = Complex32::new(re, im);
        }
    }
    let mut video_results = vec![0.0f32; batch_rows * blocklen];
    ffi_ducc::irfft_f32_batch_rows_strided(batch_rows, blocklen, &prod, padded, &mut video_results);
    for (c, &dc) in filters.fvideo_rfft_dc.iter().enumerate() {
        if dc != 0.0 {
            let base = c * blocklen;
            for v in &mut video_results[base..base + blocklen] {
                *v += dc;
            }
        }
    }
    let demod_out = cut_f32_slice(&video_results[..blocklen], spec, cut);
    let demod_05 = cut_f32_slice(&video_results[blocklen..2 * blocklen], spec, cut);
    let demod_burst = cut_f32_slice(&video_results[2 * blocklen..3 * blocklen], spec, cut);
    let demod_pilot = if channels > 3 {
        cut_f32_slice(&video_results[3 * blocklen..4 * blocklen], spec, cut)
    } else {
        Vec::new()
    };
    let demod_raw = cut_f32_slice(&raw_full, spec, cut);

    // PAL audio image channel: the beat as the demod channel's own filter
    // passes it; a block with no carriers reads zero.
    let demod_image_full: Vec<f32> = match (&extras.image_cancel, &image) {
        (Some(m), Some(img)) => {
            let pic = m.lock().unwrap();
            match img.as_deref() {
                Some(img) => {
                    pic.filter_image_channel(img, &filters.fvideo_rfft32[0], blocklen)
                }
                None => vec![0.0f32; blocklen],
            }
        }
        _ => Vec::new(),
    };
    let demod_image = cut_f32_slice(&demod_image_full, spec, cut);

    // EFM: clamped to i16.
    let (es, ee) = kept_range(efm_full.len(), spec, cut);
    let efm: Vec<i16> = if es >= ee {
        Vec::new()
    } else {
        efm_full[es..ee]
            .iter()
            .map(|&v| v.clamp(-32768.0, 32767.0) as i16)
            .collect()
    };

    // Analog audio stage 1: slice the rfft half via conjugate symmetry,
    // multiply by filt1, inverse c2c, unwrap, add low_freq, cast f32, cut/fdiv.
    let mut audio: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    for (ch, out) in audio.iter_mut().enumerate() {
        let af = &filters.audio[ch];
        let half = af.nbins / 2;
        let lowbin = af.lowbin;
        *out = audio_stage1_half(&indata_fft[lowbin..=lowbin + half], ch, spec, cut);
    }

    BlockDecode {
        video: VideoChannels {
            demod: demod_out,
            demod_raw,
            demod_05,
            demod_burst,
            demod_pilot,
            audio,
            efm,
            demod_image,
        },
        rfhpf,
    }
}

/// Analog audio stage 1 from the half-spectrum run starting at `lowbin`:
/// `x[j]` is bin `lowbin+j`, and at least `nbins/2+1` bins are required. Used
/// by the CPU kernel and by the GPU path, which gathers this run on device.
pub(crate) fn audio_stage1_half(x: &[Complex64], ch: usize, spec: &DemodSpecRef, cut: bool) -> Vec<f32> {
    let af = &spec.filters.audio[ch];
    let fdiv = spec.filters.audio_fdiv.max(1);
    let half = af.nbins / 2;
    let mut sliced: Vec<Complex64> = Vec::with_capacity(af.nbins);
    sliced.extend_from_slice(&x[..half]);
    for c in x[1..=half].iter().rev() {
        sliced.push(Complex64::new(c.re, -c.im));
    }
    let mut a1_in = Vec::with_capacity(af.nbins);
    for (&v, &f) in sliced.iter().zip(&af.filt1) {
        a1_in.push(np_cmul(v, f));
    }
    let a1 = ffi_ducc::ifft(&a1_in);
    let a1u = unwrap_hilbert(&a1, af.a1_freq);
    let a1u_f32: Vec<f32> = a1u.iter().map(|&v| (v + af.low_freq) as f32).collect();
    let cut_start = (spec.blockcut / fdiv).min(a1u_f32.len());
    let cut_end = a1u_f32.len().saturating_sub(spec.blockcut_end / fdiv);
    if cut && cut_start < cut_end {
        a1u_f32[cut_start..cut_end].to_vec()
    } else {
        a1u_f32
    }
}

/// Demodulate only the 0.5 MHz path (port of 8.0 `demodblock_sync`).
#[allow(dead_code)]
pub(crate) fn demod_block_sync(data: &[f32], spec: &DemodSpecRef, cut: bool) -> Vec<f32> {
    let blocklen = spec.blocklen;
    let demod_len = blocklen / 2;
    let freq_hz_demod = spec.freq_hz / 2.0;
    let filters = &spec.filters;
    let samples: Vec<f64> = data[..blocklen].iter().map(|&v| f64::from(v)).collect();
    let indata_fft = ffi_ducc::rfft(&samples);
    let filtered: Vec<Complex64> = indata_fft
        .iter()
        .zip(&filters.rfvideo_half)
        .map(|(&a, &b)| np_cmul(a, b))
        .collect();
    let hilbert = ffi_ducc::ifft(&filtered[..demod_len]);
    let demod = unwrap_hilbert(&hilbert, freq_hz_demod);
    let centre = filters.fvideo_rfft_centre;
    let clipped: Vec<f32> = demod
        .iter()
        .map(|&d| (d.clamp(1_500_000.0, freq_hz_demod * 0.75) - centre) as f32)
        .collect();
    let spectrum = ffi_ducc::rfft_f32(&clipped);
    let nh = blocklen / 4 + 1;
    let padded = blocklen / 2 + 1;
    let row = &filters.fvideo_rfft32[1];
    let mut prod: Vec<Complex32> = vec![Complex32::new(0.0, 0.0); padded];
    for k in 0..nh {
        let a = spectrum[k];
        let b = row[k];
        prod[k] = Complex32::new(
            a.re.mul_add(b.re, -(a.im * b.im)),
            a.re.mul_add(b.im, a.im * b.re),
        );
    }
    let mut out = vec![0.0f32; blocklen];
    ffi_ducc::irfft_f32_batch_rows_strided(1, blocklen, &prod, padded, &mut out);
    let dc = filters.fvideo_rfft_dc[1];
    if dc != 0.0 {
        for v in &mut out {
            *v += dc;
        }
    }
    if cut {
        out = cut_block(&out, spec);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe_data(len: usize, seed: u64) -> Vec<Complex64> {
        let mut s = seed | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        (0..len)
            .map(|_| Complex64::new(next(), next()))
            .collect()
    }    /// The scalar loop `unwrap_hilbert_into` ran before the 4-lane path — kept
    /// here as the oracle. The vector path must reproduce it bit for bit, which
    /// is what lets it be enabled without a second golden set.
    fn unwrap_scalar_ref(hilbert: &[Complex64], freq_hz: f64) -> Vec<f64> {
        use std::f64::consts::TAU;
        let len = hilbert.len();
        let mut out = vec![0.0f64; len];
        if len == 0 {
            return out;
        }
        let scale = freq_hz / TAU;
        for i in 1..len {
            let z = hilbert[i];
            let w = hilbert[i - 1];
            let (a, bb) = (z.re, z.im);
            let (c, dd) = (w.re, -w.im);
            let pre = a * c - bb * dd;
            let pim = a * dd + bb * c;
            let d = crate::spec::libm_atan2::call(pim, pre);
            out[i] = if d < 0.0 { (d + TAU) * scale } else { d * scale };
        }
        out
    }

    /// Differential test for the 4-lane `unwrap_hilbert_into`: decoder-shaped
    /// data, noise, declined classes, and the lengths around the vector/scalar
    /// split boundaries.
    #[test]
    fn unwrap_hilbert_matches_the_scalar_loop_bit_for_bit() {
        let freq_hz = 40_000_000.0;
        let mut seed = 0x0BAD_C0DE_1234_5678u64 | 1;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for len in [1usize, 2, 3, 4, 5, 7, 8, 9, 33, 100, 1001, 32768] {
            // Shape A: a ~3.58 MHz carrier sampled at 40 MHz with wow-like
            // phase jitter and amplitude noise — the class the demod kernel
            // actually sees, i.e. the vector path's accepted case.
            let mut phase = 0.0f64;
            let shaped: Vec<Complex64> = (0..len)
                .map(|_| {
                    phase += std::f64::consts::TAU * 3.579545 / 40.0 + 0.05 * next();
                    let amp = 1.0e6 * (1.0 + 0.3 * next());
                    Complex64::new(amp * phase.cos(), amp * phase.sin())
                })
                .collect();
            // Shape B: arbitrary magnitudes, a zero run (both operands zero →
            // the port declines) and huge/tiny exponents, i.e. the fallback
            // classes.
            let mixed: Vec<Complex64> = (0..len)
                .map(|i| {
                    if i % 97 == 0 {
                        Complex64::new(0.0, 0.0)
                    } else if i % 89 == 1 {
                        Complex64::new(1e-300, -1e300)
                    } else {
                        let mag = 10f64.powi((next() * 40.0) as i32);
                        Complex64::new(mag * next(), mag * next())
                    }
                })
                .collect();
            for (name, data) in [("shaped", &shaped), ("mixed", &mixed)] {
                let want = unwrap_scalar_ref(data, freq_hz);
                let mut got = Vec::new();
                unwrap_hilbert_into(data, freq_hz, &mut got);
                assert_eq!(want.len(), got.len(), "{name} len {len}");
                for i in 0..len {
                    assert_eq!(
                        want[i].to_bits(),
                        got[i].to_bits(),
                        "{name} len {len} idx {i}: {} vs {}",
                        want[i],
                        got[i]
                    );
                }
            }
        }
    }

    /// Reference implementation of the roll+cut gather: the single loop with
    /// the per-element wrap condition and bounds-checked indexing that the
    /// production split-range version replaced. Kept here as the semantics the
    /// production version must still reproduce exactly.
    fn rolled_reference(data: &[Complex64], offset: usize, start: usize, end: usize) -> Vec<f32> {
        let len = data.len();
        if len == 0 || start >= end {
            return Vec::new();
        }
        let off = offset % len;
        let mut out = Vec::with_capacity(end.min(len) - start);
        for i in start..end.min(len) {
            let s = i + off;
            let s = if s >= len { s - len } else { s };
            out.push(data[s].re as f32);
        }
        out
    }

    #[test]
    fn rolled_f32_range_matches_reference() {
        let len = 32768usize;
        let data = probe_data(len, 0x243F6A8885A308D3);
        for &(start, end) in &[
            (512usize, 32256usize),
            (0, 100),
            (30000, 32768),
            (10, 11),
            (0, 32768),
            (32767, 32768),
            // `start == end == len` (empty cut); `start` is always `<= len`
            // here, being `blockcut.min(len)` at the call site.
            (32768, 32768),
        ] {
            for &off in &[0usize, 1, 7, 511, 16384, 32767, 32768, 40000] {
                let want = rolled_reference(&data, off, start, end);
                let got = rolled_f32_range(&data, off, start, end);
                assert_eq!(got.len(), want.len(), "len off={off} {start}..{end}");
                for i in 0..want.len() {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "off={off} start={start} end={end} i={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn bench_rolled_gather() {
        use std::time::Instant;
        let len = 32768usize;
        let data = probe_data(len, 0x13198A2E03707344);
        let (start, end) = (512usize, 32256usize);
        let iters = 400;
        let mut sink = 0.0f32;
        let t0 = Instant::now();
        for _ in 0..iters {
            let o = rolled_reference(&data, 0, start, end);
            sink += o[3];
        }
        eprintln!(
            "PERF rolled reference (off=0)  : {:?}/call",
            t0.elapsed() / iters
        );
        let t0 = Instant::now();
        for _ in 0..iters {
            let o = rolled_reference(&data, 511, start, end);
            sink += o[3];
        }
        eprintln!(
            "PERF rolled reference (off=511): {:?}/call",
            t0.elapsed() / iters
        );
        let t0 = Instant::now();
        for _ in 0..iters {
            let o = rolled_f32_range(&data, 0, start, end);
            sink += o[3];
        }
        eprintln!("PERF rolled split (off=0)      : {:?}/call", t0.elapsed() / iters);
        let t0 = Instant::now();
        for _ in 0..iters {
            let o = rolled_f32_range(&data, 511, start, end);
            sink += o[3];
        }
        eprintln!("PERF rolled split (off=511)    : {:?}/call", t0.elapsed() / iters);
        // Allocation cost alone: allocate + touch one element only.
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut o: Vec<f32> = Vec::with_capacity(end - start);
            o.push(1.0);
            sink += o[0];
        }
        eprintln!("PERF empty alloc of that size : {:?}/call", t0.elapsed() / iters);
        eprintln!("PERF sink {sink}");
    }
}
