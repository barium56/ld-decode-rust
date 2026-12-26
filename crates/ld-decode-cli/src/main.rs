//! ld-decode command line interface, following the ld-decode 8.0 `main.py`
//! options and defaults. CVBS output is the default (like 8.0); `--tbc`
//! selects the legacy `.tbc`/`.tbc.db`/`.pcm`/`.efm` outputs.

mod async_db;
mod async_writer;
mod db;
mod interrupt;
mod ldf_out;
mod prefetch;
mod reader;
mod writer;

use std::fs::File;
use std::sync::Arc;

// The decode pipeline churns through hundreds of MB of transient FFT/scatter
// buffers per field; the Windows heap serializes large alloc/free bursts from
// the rayon workers. mimalloc handles that pattern much better. Pure allocator
// swap - arithmetic is untouched.
#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context as _, Result};
use clap::Parser;
use ld_decode::{
    ColorSystem, DecodeRequest, Decoder, DecoderSpec, EfmConfMode, EfmDemodKind,
    MtfServoReference, ScannedField, WowInterpolation, BLOCKSIZE,
};
use reader::DecodeReader;
use writer::DecodeWriter;

#[derive(Parser)]
#[command(
    name = "ld-decode",
    about = "Extracts audio and video from raw RF laserdisc captures (ld-decode 8.0 options)",
    disable_version_flag = true
)]
struct Args {
    /// Source file (.lds, .s16, .r16, .rf, .r30, .ldf, .flac); "-" reads
    /// stdin (needs --format; --start/--seek can only skip forward there)
    infile: String,
    /// Base name for the output files (<out>.cvbs/.meta/... by default,
    /// <out>.tbc/.tbc.db/.pcm/.efm with --tbc); "-" streams the .tbc picture
    /// to stdout (sidecar outputs are then disabled)
    outfile: String,
    /// print the version and exit
    #[arg(short = 'v', long = "version")]
    version: bool,
    /// Input sample format; default: inferred from the file extension
    #[arg(long, value_enum)]
    format: Option<reader::SampleFormat>,
    /// RF sampling frequency in source file (default is 40MHz); FREQ is MHz,
    /// or a number with suffix Hz/kHz/MHz/GHz/fSC/fSCPAL
    #[arg(
        long = "frequency",
        short = 'f',
        visible_alias = "inputfreq",
        value_parser = parse_frequency,
        value_name = "FREQ"
    )]
    inputfreq: Option<f64>,
    /// MTF compensation multiplier
    #[arg(long = "MTF", short = 'm', visible_alias = "mtf", default_value_t = 1.0)]
    mtf: f64,
    /// MTF compensation offset
    #[arg(
        long = "MTF_offset",
        visible_aliases = ["mtf-offset", "mtf_offset"],
        default_value_t = 0.0
    )]
    mtf_offset: f64,
    /// Do not adapt the MTF level from the 2T pulse (the readout MTF model)
    #[arg(long = "no_mtf_servo", alias = "no-mtf-servo")]
    no_mtf_servo: bool,
    /// What the PAL MTF level servo holds: 'staircase' or '2t' (default)
    #[arg(long = "mtf_servo_reference", alias = "mtf-servo-reference", value_enum)]
    mtf_servo_reference: Option<MtfServoReferenceArg>,
    /// Decode this many extra frames in a look-ahead pass to calibrate
    /// discardable warm-up fields (0 disables; default 0)
    #[arg(long = "calibration_frames", alias = "calibration-frames", default_value_t = 0)]
    calibration_frames: i64,
    /// Disable automatic gain control
    #[arg(long = "noAGC", visible_aliases = ["no-agc", "no_agc"])]
    no_agc: bool,
    /// Disable dropout detection
    #[arg(long = "noDOD", visible_aliases = ["no-dod", "no_dod"])]
    no_dod: bool,
    /// Write the legacy .tbc/.tbc.db video output instead of CVBS
    #[arg(long = "tbc", overrides_with = "cvbs")]
    tbc: bool,
    /// Write spec-compliant CVBS output (<out>.cvbs/.meta and spec WAV audio; this is the default)
    #[arg(long = "cvbs", overrides_with = "tbc")]
    cvbs: bool,
    /// Sample encoding preset for CVBS output (default: CVBS_U10_4FSC for PAL, CVBS_U16_4FSC for NTSC)
    #[arg(long = "cvbs-encoding", value_enum)]
    cvbs_encoding: Option<CvbsEncodingArg>,
    /// Keep the decoder's own line origin in CVBS output, as written before frames were 0H-aligned (NTSC 0H 0.3-1.9 samples after sample 0), for readers built to that layout; not spec compliant, and noted in the .meta capture_notes
    #[arg(long = "cvbs-legacy-origin")]
    cvbs_legacy_origin: bool,
    /// Notch filter on decoded video to reduce colour 'wobble' (NTSC only)
    #[arg(
        long = "NTSC_color_notch_filter",
        short = 'N',
        visible_aliases = ["ntsc-color-notch", "ntsc_color_notch"],
        hide = true
    )]
    ntsc_color_notch: bool,
    /// Use lower-bandwidth (lowband) decode settings
    #[arg(long)]
    lowband: bool,
    /// Run the FM demodulator on an OpenCL device (the driver's OpenCL
    /// runtime, loaded at start-up), with the reference's arithmetic: ducc's
    /// FFT plan and a port of the UCRT `atan2` run on the device, so the output
    /// is byte-identical to the CPU kernel -- and therefore to Python 8.0.
    #[arg(long)]
    gpu: bool,
    /// Source is in NTSC-J format (IRE 0 black): `black16bIre` stays at the
    /// 0 IRE level instead of NTSC's 7.5 IRE setup.
    #[arg(long = "NTSCJ", short = 'j', visible_aliases = ["ntscj", "ntsc-j"])]
    ntscj: bool,
    /// Source is PAL (625/25): pilot-based lineloc refinement, 312/313-line
    /// fields, burst-phase field numbering and the PAL filter bank.
    #[arg(long = "PAL", short = 'p', visible_aliases = ["pal"])]
    pal: bool,
    /// Source is NTSC (default; cannot be combined with --PAL)
    #[arg(long = "NTSC", short = 'n', visible_aliases = ["ntsc"])]
    ntsc: bool,
    /// De-emphasis strength multiplier (default: NTSC 0.96, PAL 1.0; giving
    /// one disarms the burst inverse-MTF chroma servo)
    #[arg(long = "deemp_strength", alias = "deemp-str")]
    deemp_strength: Option<f64>,
    /// De-emphasis low frequency (usec; default kept when omitted)
    #[arg(long = "deemp_low", default_value_t = 0.0)]
    deemp_low: f64,
    /// De-emphasis high frequency (usec; default kept when omitted)
    #[arg(long = "deemp_high", default_value_t = 0.0)]
    deemp_high: f64,
    /// Legacy alias: de-emphasis time constants as high,low (Rust 7.4 CLI)
    #[arg(long, value_delimiter = ',', num_args = 1..=2, hide = true)]
    deemp: Vec<f64>,
    /// Rough jump to frame n of capture (float; default 0)
    #[arg(long, short = 's', default_value_t = 0.0)]
    start: f64,
    /// Absolute input sample location to start decoding at (-1 = off)
    #[arg(long = "start_fileloc", default_value_t = -1.0)]
    start_fileloc: f64,
    /// Limit length to n frames (default 110000)
    #[arg(long, short = 'l', default_value_t = 110000)]
    length: u64,
    /// Seek to frame n of capture (-1 = off)
    #[arg(long, short = 'S', default_value_t = -1)]
    seek: i64,
    /// Keep decoding past the lead-out mark instead of stopping
    #[arg(long = "ignoreleadout", alias = "ignore-leadout")]
    ignoreleadout: bool,
    /// Disable EFM (digital audio) output
    #[arg(long = "noEFM", visible_aliases = ["no-efm", "no_efm"])]
    no_efm: bool,
    /// Write the raw pre-TBC EFM waveform to <outfile>.prefm
    #[arg(long = "preEFM", alias = "pre-efm")]
    pre_efm: bool,
    /// Time-base-correct the EFM waveform onto the video line grid
    #[arg(long = "tbc_efm", alias = "tbc-efm")]
    tbc_efm: bool,
    /// EFM demodulator: timing (default) or pll
    #[arg(long = "efm_demod", alias = "efm-demod", value_enum, default_value = "timing")]
    efm_demod: EfmDemodArg,
    /// EFM confidence packing: auto (default), on or off
    #[arg(long = "efm_conf", alias = "efm-conf", value_enum, default_value = "auto")]
    efm_conf: EfmConfArg,
    /// Adaptive equaliser tap count for the EFM timing demodulator
    #[arg(long = "efm_eq_taps", alias = "efm-eq-taps", default_value_t = 0)]
    efm_eq_taps: usize,
    /// Disable analog audio decoding
    #[arg(
        long = "disable_analog_audio",
        visible_aliases = ["disable-analogue-audio", "disable_analogue_audio", "daa"]
    )]
    disable_analog_audio: bool,
    /// Analog audio output sample rate in Hz (default 44100)
    #[arg(long = "analog_audio_frequency", default_value_t = 44100)]
    analog_audio_frequency: i64,
    /// NTSC only: lock analog audio to line timing (2.8 samples/line,
    /// ~44055.944 Hz); ignored with a warning on PAL
    #[arg(long = "ntsc_audio_rate")]
    ntsc_audio_rate: bool,
    /// Enable AC3 audio decoding (NTSC only; writes .ac3sym)
    #[arg(long = "AC3", alias = "ac3")]
    ac3: bool,
    /// Smoothing applied to the wow level adjustment (0 disables)
    #[arg(long = "wow_level_adjust_smoothing", default_value_t = 0.0)]
    wow_level_adjust_smoothing: f32,
    /// Wow interpolation method: linear (default), quadratic or cubic
    #[arg(long = "wow_interpolation_method", value_enum, default_value = "linear")]
    wow_interpolation_method: WowInterpArg,
    /// Video band-pass filter low edge (FREQ, converted to Hz)
    #[arg(long = "video_bpf_low", value_parser = parse_frequency, value_name = "FREQ")]
    video_bpf_low: Option<f64>,
    /// Video band-pass filter high edge (FREQ, converted to Hz)
    #[arg(long = "video_bpf_high", value_parser = parse_frequency, value_name = "FREQ")]
    video_bpf_high: Option<f64>,
    /// Video low-pass filter frequency (FREQ, converted to Hz)
    #[arg(long = "video_lpf", value_parser = parse_frequency, value_name = "FREQ")]
    video_lpf: Option<f64>,
    /// Video low-pass filter order (>= 1; -1 keeps the default)
    #[arg(long = "video_lpf_order", default_value_t = -1)]
    video_lpf_order: i64,
    /// Analog audio filter width (FREQ, converted to Hz)
    #[arg(long = "audio_filterwidth", value_parser = parse_frequency, value_name = "FREQ")]
    audio_filterwidth: Option<f64>,
    /// Do not let the burst set the inverse-MTF chroma strength (also disarms
    /// the auto de-emphasis strength servo)
    #[arg(long = "no_auto_chroma", alias = "no-auto-chroma")]
    no_auto_chroma: bool,
    /// Do not run the chroma differential-gain/phase servo
    #[arg(long = "no_chroma_dg", alias = "no-chroma-dg")]
    no_chroma_dg: bool,
    /// Scale luminance so the VITS white bar reads 100 IRE
    #[arg(long = "vits_white_level", alias = "vits-white-level")]
    vits_white_level: bool,
    /// Enable additional VITS metrics
    #[arg(long = "verboseVITS", alias = "verbose-vits")]
    verbose_vits: bool,
    /// Write the input portion being decoded to a .ldf
    #[arg(long = "write-test-ldf", value_name = "OUTPUT.LDF")]
    write_test_ldf: Option<String>,
    /// Write the intermediate RF TBC data to <outfile>.tbc.ldf
    #[arg(long = "RF_TBC", alias = "rf-tbc")]
    rf_tbc: bool,
    /// Automatic RF echo cancellation (forces serial demod)
    #[arg(long = "rf_echo_cancel")]
    rf_echo_cancel: bool,
    /// Manual RF echo taps as comma-separated delay:amplitude pairs
    #[arg(long = "rf_echo", default_value = "")]
    rf_echo: String,
    /// PAL V4300D coherent clock-spur subtract
    #[arg(long = "V4300D_coherent_subtract")]
    v4300d_coherent_subtract: bool,
    /// Legacy alias for --V4300D_coherent_subtract
    #[arg(long = "V4300D_notch_filter", short = 'V')]
    v4300d_notch_filter: bool,
    /// Obsolete no-video defer switch (accepted; no effect)
    #[arg(long = "V4300D_no_defer")]
    v4300d_no_defer: bool,
    /// NTSC AC3 carrier canceller
    #[arg(long = "audio_carrier_cancel")]
    audio_carrier_cancel: bool,
    /// PAL audio image canceller (PAL only; needs analog audio)
    #[arg(long = "pal_audio_image_cancel")]
    pal_audio_image_cancel: bool,
    /// Process demodulation on the worker threads only (disables speculative
    /// field jobs with -t > 1, matching rev8)
    #[arg(long = "demod-threads-only")]
    demod_threads_only: bool,
    /// Accepted for compatibility with the reference; Rust always uses exact
    /// parameter matches for speculative field work (no effect)
    #[arg(long = "exact-speculation")]
    exact_speculation: bool,
    /// Enable line_profiler (accepted; no effect)
    #[arg(long = "use_profiler")]
    use_profiler: bool,
    /// Number of demodulation worker threads (0 = auto from physical cores:
    /// min(max(cores - 2, 1), 10))
    #[arg(long, short = 't', default_value_t = 0)]
    threads: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum EfmDemodArg {
    #[value(name = "pll")]
    Pll,
    #[value(name = "timing")]
    Timing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum EfmConfArg {
    #[value(name = "auto")]
    Auto,
    #[value(name = "on")]
    On,
    #[value(name = "off")]
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum MtfServoReferenceArg {
    #[value(name = "staircase")]
    Staircase,
    #[value(name = "2t")]
    TwoT,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum WowInterpArg {
    Linear,
    Quadratic,
    Cubic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum CvbsEncodingArg {
    #[value(name = "CVBS_U10_4FSC")]
    U10,
    #[value(name = "CVBS_U16_4FSC")]
    U16,
}

/// Port of `fileio.parse_frequency`: a bare number is MHz; suffixes are
/// case-insensitive Hz/kHz/MHz/GHz/fSC/fSCPAL. Returns MHz.
fn parse_frequency(string: &str) -> std::result::Result<f64, String> {
    const SUFFIXES: [(&str, f64); 6] = [
        ("ghz", 1.0e9),
        ("mhz", 1.0e6),
        ("khz", 1.0e3),
        ("hz", 1.0),
        ("fsc", 315.0e6 / 88.0),
        ("fscpal", (283.75 * 15625.0) + 25.0),
    ];
    let lower = string.to_ascii_lowercase();
    let mut mult = 1.0e6;
    let mut num = string;
    for (suffix, m) in SUFFIXES {
        if lower.ends_with(suffix) {
            mult = m;
            num = &string[..string.len() - suffix.len()];
            break;
        }
    }
    let value: f64 = num
        .trim()
        .parse()
        .map_err(|_| format!("invalid frequency '{string}'"))?;
    Ok((mult * value) / 1.0e6)
}

/// Reference 8.0 default thread count: physical cores minus two (at least one,
/// at most ten). The logical count is the fallback when the topology is not
/// exposed, matching `physical_cpu_count` in the reference.
fn auto_threads() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let physical = physical_cpu_count().unwrap_or(logical);
    physical.saturating_sub(2).clamp(1, 10)
}

#[cfg(target_os = "windows")]
fn physical_cpu_count() -> Option<usize> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let mut len = 0u32;
    unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
        if len == 0 {
            return None;
        }
        let mut buf = vec![0u8; len as usize];
        if GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) == 0 {
            return None;
        }
        let mut count = 0usize;
        let mut off = 0usize;
        while off + 8 <= len as usize {
            let relationship = u32::from_ne_bytes(buf[off..off + 4].try_into().ok()?);
            let size = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().ok()?) as usize;
            if size < 8 || off + size > len as usize {
                return None;
            }
            if relationship == RELATION_PROCESSOR_CORE {
                count += 1;
            }
            off += size;
        }
        (count > 0).then_some(count)
    }
}

#[cfg(target_os = "linux")]
fn physical_cpu_count() -> Option<usize> {
    // Port of the reference `read_sibling_lists` / `count_cores`: distinct
    // `thread_siblings_list` sets under the CPU topology are physical cores.
    use std::collections::BTreeSet;
    let mut cores: BTreeSet<Vec<u32>> = BTreeSet::new();
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(suffix) = name.strip_prefix("cpu") else { continue };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(
            entry.path().join("topology/thread_siblings_list"),
        ) else {
            continue;
        };
        let mut cpus = Vec::new();
        for part in text.trim().split(',') {
            if part.is_empty() {
                continue;
            }
            if let Some((lo, hi)) = part.split_once('-') {
                let lo: u32 = lo.trim().parse().ok()?;
                let hi: u32 = hi.trim().parse().ok()?;
                cpus.extend(lo..=hi);
            } else {
                cpus.push(part.trim().parse().ok()?);
            }
        }
        if !cpus.is_empty() {
            cpus.sort_unstable();
            cpus.dedup();
            cores.insert(cpus);
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn physical_cpu_count() -> Option<usize> {
    None
}

/// tracing writer that appends every line to the installed `.log` file (see
/// `ld_decode::logging`), while the layer itself keeps writing to stdout.
struct LogFileWriter;

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogFileWriter {
    type Writer = LogFileSink;
    fn make_writer(&'a self) -> Self::Writer {
        LogFileSink
    }
}

struct LogFileSink;

impl std::io::Write for LogFileSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        Ok(ld_decode::logging::file_write(buf))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        ld_decode::logging::file_flush();
        Ok(())
    }
}

/// Local-time timestamp (`YYYY-MM-DD HH:MM:SS,mmm`) for the terminal and
/// `.log` layers, matching the reference Python `logging.Formatter`'s local
/// `%(asctime)s` (the default tracing timer prints UTC).
#[derive(Clone, Copy, Debug)]
struct LocalTimer;

impl tracing_subscriber::fmt::time::FormatTime for LocalTimer {
    fn format_time(
        &self,
        w: &mut tracing_subscriber::fmt::format::Writer<'_>,
    ) -> std::fmt::Result {
        let (year, month, day, hour, minute, second, millis) = local_clock();
        write!(
            w,
            "{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02},{millis:03}"
        )
    }
}

/// `(year, month, day, hour, minute, second, millisecond)` in local time.
#[cfg(target_os = "windows")]
fn local_clock() -> (i32, u32, u32, u32, u32, u32, u32) {
    #[repr(C)]
    struct SystemTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLocalTime(lp_system_time: *mut SystemTime);
    }
    let mut st = SystemTime {
        year: 0,
        month: 0,
        day_of_week: 0,
        day: 0,
        hour: 0,
        minute: 0,
        second: 0,
        milliseconds: 0,
    };
    unsafe {
        GetLocalTime(&mut st);
    }
    (
        st.year as i32,
        st.month as u32,
        st.day as u32,
        st.hour as u32,
        st.minute as u32,
        st.second as u32,
        st.milliseconds as u32,
    )
}

#[cfg(unix)]
fn local_clock() -> (i32, u32, u32, u32, u32, u32, u32) {
    use std::time::{SystemTime, UNIX_EPOCH};

    #[repr(C)]
    struct Tm {
        tm_sec: std::ffi::c_int,
        tm_min: std::ffi::c_int,
        tm_hour: std::ffi::c_int,
        tm_mday: std::ffi::c_int,
        tm_mon: std::ffi::c_int,
        tm_year: std::ffi::c_int,
        tm_wday: std::ffi::c_int,
        tm_yday: std::ffi::c_int,
        tm_isdst: std::ffi::c_int,
        tm_gmtoff: std::ffi::c_long,
        tm_zone: *const std::ffi::c_char,
    }
    extern "C" {
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as i64;
    let millis = now.subsec_millis();
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: std::ptr::null(),
    };
    if unsafe { localtime_r(&secs, &mut tm) }.is_null() {
        return utc_clock(secs, millis);
    }
    (
        tm.tm_year + 1900,
        (tm.tm_mon + 1) as u32,
        tm.tm_mday as u32,
        tm.tm_hour as u32,
        tm.tm_min as u32,
        tm.tm_sec as u32,
        millis,
    )
}

#[cfg(not(any(target_os = "windows", unix)))]
fn local_clock() -> (i32, u32, u32, u32, u32, u32, u32) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    utc_clock(now.as_secs() as i64, now.subsec_millis())
}

/// UTC fallback when the platform local-time lookup fails.
#[cfg(not(target_os = "windows"))]
fn utc_clock(secs: i64, millis: u32) -> (i32, u32, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (
        y as i32,
        m as u32,
        d as u32,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
        millis,
    )
}

fn main() -> Result<()> {
    // Reference main(): `-v`/`--version` answers before argparse so the
    // positionals are not demanded first (and it is listed in --help).
    let raw_args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if raw_args
        .iter()
        .skip(1)
        .any(|a| a == "--version" || a == "-v")
    {
        println!("8.0.0");
        return Ok(());
    }
    // With no positional arguments, show the same usage text as `--help`
    // instead of reporting missing required arguments.
    let args = if raw_args.len() <= 1 {
        let mut help_args: Vec<_> = std::env::args_os().take(1).collect();
        help_args.push("--help".into());
        Args::parse_from(help_args)
    } else {
        Args::parse_from(raw_args)
    };
    if args.version {
        println!("8.0.0");
        return Ok(());
    }

    // Reference build_options(): these checks run before the file is opened
    // or the log is created, and print the exact messages main.py prints.
    if args.pal && (args.ntsc || args.ntscj) {
        println!("ERROR: Can only be PAL or NTSC");
        std::process::exit(1);
    }
    if args.pal && args.ac3 {
        println!("ERROR: AC3 audio decoding is only supported for NTSC");
        std::process::exit(1);
    }
    let pal = args.pal;
    let mut analog_audio_freq = args.analog_audio_frequency as f64;
    if args.ntsc_audio_rate {
        if pal {
            eprintln!(
                "WARNING: --ntsc_audio_rate ignored for PAL (audio is already frame-locked at 44100hz)"
            );
        } else {
            analog_audio_freq = -2.8;
        }
    }
    // CVBS is the default output mode; `--tbc` selects the legacy
    // `.tbc`/`.tbc.db` format, and `outfile == "-"` keeps streaming TBC.
    // CVBS is the default; --cvbs is accepted for compatibility and --tbc
    // selects the legacy output.
    let output_cvbs = !args.tbc && args.outfile != "-";
    let _ = args.cvbs;
    let cvbs_black_level = if output_cvbs && args.ntscj { Some(240) } else { None };
    if output_cvbs && !args.disable_analog_audio && analog_audio_freq != 0.0 {
        analog_audio_freq = 48000.0;
    }
    let threads = if args.threads == 0 {
        auto_threads()
    } else {
        args.threads
    };

    // Reference main.py safety check: --write-test-ldf must not overwrite the
    // input file (lexical abspath comparison, before the input is opened).
    if let Some(wtl) = args.write_test_ldf.as_deref() {
        let input_abs = std::path::absolute(&args.infile)
            .unwrap_or_else(|_| std::path::PathBuf::from(&args.infile));
        let output_abs = std::path::absolute(wtl)
            .unwrap_or_else(|_| std::path::PathBuf::from(wtl));
        if input_abs == output_abs {
            eprintln!("ERROR: --write-test-ldf output file cannot be the same as input file");
            eprintln!("Input:  {}", args.infile);
            eprintln!("Output: {wtl}");
            std::process::exit(1);
        }
    }

    // Mirror the reference logging: terminal gets INFO+, `<outfile>.log`
    // gets DEBUG+ so calibration diagnostics are kept.
    let outfile = args.outfile.clone();
    // `-` means the picture goes to stdout: no `<outfile>.*` sidecars exist
    // then, and the console log has to go to stderr so it cannot interleave
    // with the binary picture bytes on stdout.
    let to_stdout = outfile == "-";
    if !to_stdout {
        if let Err(e) = ld_decode::logging::install(std::path::Path::new(&format!("{outfile}.log"))) {
            eprintln!("WARN: cannot create log file {outfile}.log: {e:#}");
        }
    }

    let terminal_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if to_stdout {
        tracing_subscriber::fmt()
            .with_timer(LocalTimer)
            .with_env_filter(terminal_filter)
            .with_target(false)
            .with_ansi(false)
            .with_writer(std::io::stderr)
            .init();
        ld_decode::teeprintln!(
            "NOTE: outfile is \"-\": streaming the .tbc picture to stdout; .pcm/.efm/.tbc.db and .log are disabled"
        );
    } else {
        use tracing_subscriber::layer::SubscriberExt;
        use tracing_subscriber::util::SubscriberInitExt;
        use tracing_subscriber::Layer;
        let terminal_layer = tracing_subscriber::fmt::layer()
            .with_timer(LocalTimer)
            .with_target(false)
            .with_ansi(false)
            .with_writer(std::io::stdout)
            .with_filter(terminal_filter);
        let file_layer = tracing_subscriber::fmt::layer()
            .with_timer(LocalTimer)
            .with_target(false)
            .with_ansi(false)
            .with_writer(LogFileWriter)
            .with_filter(tracing_subscriber::EnvFilter::new("debug"));
        tracing_subscriber::registry()
            .with(terminal_layer)
            .with(file_layer)
            .init();
    }
    tracing::debug!("ld-decode version {}", ld_decode::REFERENCE_VERSION);

    // Opened before the decoder spec is built: a .flac/.ldf header supplies
    // the input sample rate.
    let format = match args.format {
        Some(f) => f,
        None => reader::infer_format(&args.infile)?,
    };
    let input = reader::open_input(&args.infile, format)?;
    let inputfreq = match (args.inputfreq, input.container_rate_hz) {
        (Some(f), _) => f,
        (None, Some(hz)) => {
            // The container rate is the RF rate in kHz (`-ar 40k` = 40 MHz).
            let f = f64::from(hz) / 1000.0;
            tracing::info!("Input sample rate {f} MHz (from the FLAC metadata, {hz} Hz)");
            f
        }
        (None, None) => 40.0,
    };

    let mut request = DecodeRequest::default();
    request.inputfreq = inputfreq;
    request.system = if args.pal { ColorSystem::Pal } else { ColorSystem::Ntsc };
    request.mtf_level = args.mtf;
    request.mtf_offset = args.mtf_offset;
    request.demod_threads_only = args.demod_threads_only;
    request.use_agc = !args.no_agc;
    request.do_dod = !args.no_dod;
    request.ntsc_color_notch = args.ntsc_color_notch;
    request.lowband = args.lowband;
    request.deemp_str = args.deemp_strength;
    request.deemp_coeff = (args.deemp_low, args.deemp_high);
    if !args.deemp.is_empty() {
        // Legacy 7.4 Rust CLI: --deemp high,low
        if args.deemp_high == 0.0 {
            request.deemp_coeff.1 = args.deemp[0];
        }
        if args.deemp.len() >= 2 && args.deemp_low == 0.0 {
            request.deemp_coeff.0 = args.deemp[1];
        }
    }
    request.mtf_servo = !args.no_mtf_servo;
    request.mtf_servo_reference = args.mtf_servo_reference.map(|r| match r {
        MtfServoReferenceArg::Staircase => MtfServoReference::Staircase,
        MtfServoReferenceArg::TwoT => MtfServoReference::TwoT,
    });
    request.auto_chroma = !args.no_auto_chroma;
    request.auto_deemp = request.auto_chroma && args.deemp_strength.is_none();
    request.chroma_dg = !args.no_chroma_dg;
    request.calibration_frames = args.calibration_frames.max(0) as u64;
    request.vits_white_level = args.vits_white_level;
    request.verbose_vits = args.verbose_vits;
    request.ac3 = args.ac3;
    request.write_rf_tbc = args.rf_tbc;
    if !args.rf_echo.is_empty() {
        request.rf_echo_taps = parse_rf_echo_taps(&args.rf_echo)?;
        request.rf_echo_cancel = false;
    } else {
        request.rf_echo_cancel = args.rf_echo_cancel;
    }
    request.v4300d_coherent_subtract = args.v4300d_coherent_subtract;
    request.v4300d_notch_filter = args.v4300d_notch_filter;
    request.audio_carrier_cancel = args.audio_carrier_cancel;
    request.pal_audio_image_cancel = args.pal_audio_image_cancel;
    request.ntsc_color_notch = !pal && args.ntsc_color_notch;
    request.efm_demod = match args.efm_demod {
        EfmDemodArg::Pll => EfmDemodKind::Pll,
        EfmDemodArg::Timing => EfmDemodKind::Timing,
    };
    request.efm_conf = match args.efm_conf {
        EfmConfArg::Auto => EfmConfMode::Auto,
        EfmConfArg::On => EfmConfMode::On,
        EfmConfArg::Off => EfmConfMode::Off,
    };
    request.efm_eq_taps = args.efm_eq_taps;
    request.tbc_efm = args.tbc_efm;
    request.output_cvbs = output_cvbs;
    request.cvbs_encoding = if output_cvbs {
        args.cvbs_encoding.map(|e| match e {
            CvbsEncodingArg::U10 => ld_decode::CvbsEncoding::U10,
            CvbsEncodingArg::U16 => ld_decode::CvbsEncoding::U16,
        })
    } else {
        None
    };
    request.cvbs_legacy_origin = output_cvbs && args.cvbs_legacy_origin;
    request.wow_level_adjust_smoothing = args.wow_level_adjust_smoothing;
    request.wow_interpolation_method = match args.wow_interpolation_method {
        WowInterpArg::Linear => WowInterpolation::Linear,
        WowInterpArg::Quadratic => WowInterpolation::Quadratic,
        WowInterpArg::Cubic => WowInterpolation::Cubic,
    };
    if let Some(v) = args.video_bpf_low {
        request.decoder_params_override.insert("video_bpf_low".into(), v * 1.0e6);
    }
    if let Some(v) = args.video_bpf_high {
        request.decoder_params_override.insert("video_bpf_high".into(), v * 1.0e6);
    }
    if let Some(v) = args.video_lpf {
        request.decoder_params_override.insert("video_lpf_freq".into(), v * 1.0e6);
    }
    if args.video_lpf_order >= 1 {
        request
            .decoder_params_override
            .insert("video_lpf_order".into(), args.video_lpf_order as f64);
    }
    if let Some(v) = args.audio_filterwidth {
        request
            .decoder_params_override
            .insert("audio_filterwidth".into(), v * 1.0e6);
    }

    ld_decode::set_worker_threads_mode(threads, args.gpu);
    tracing::info!(
        "Worker threads: {} demod budget, {} tail pool (sinc gather / assembly)",
        threads,
        ld_decode::tail_pool_threads()
    );

    // Resolve the FFT engine before any transform runs. Default (no
    // LD_FFT_ENGINE) is the scipy-bit-exact sse2 build; the experimental
    // engines are opt-in and logged so no run is ever ambiguous.
    let engine = ld_decode::ffi_ducc::init_engine()
        .map_err(|e| anyhow::anyhow!(e))?;
    tracing::info!(
        "FFT engine: {}{}",
        engine.name(),
        if matches!(engine, ld_decode::ffi_ducc::FftEngine::Sse2) {
            " (scipy bit-exact default)"
        } else {
            " (EXPERIMENTAL — output will differ from the reference unless the engine is verified bit-exact)"
        }
    );

    let spec = Arc::new(DecoderSpec::new(&request)?);
    tracing::info!(
        "System {}, {} MHz input, {} samples/line, {} lines/field",
        request.system.as_str(),
        request.inputfreq,
        spec.linelen(),
        spec.output_lines()
    );

    let mut reader = DecodeReader::new(input.source);

    let outfile = args.outfile.clone();
    let pre_efm = if to_stdout || args.no_efm {
        None
    } else if args.pre_efm {
        Some(
            File::create(format!("{outfile}.prefm"))
                .with_context(|| format!("creating {outfile}.prefm"))?,
        )
    } else {
        std::env::var_os("LD_DUMP_PREFM").map(|p| {
            File::create(&p)
                .unwrap_or_else(|e| panic!("creating prefm dump {}: {e}", p.to_string_lossy()))
        })
    };
    // The writer's per-field file writes run on a dedicated thread (FIFO, so
    // the byte stream is identical to the inline loop) and overlap the decode
    // serial tail instead of extending it. EFM demodulation is stateful but
    // only depends on field order, so it runs on the same FIFO thread unless
    // the debug dump path is requested.
    let defer_efm = !args.no_efm && !to_stdout && std::env::var_os("LD_DUMP_PLL").is_none();
    let efm_processor = defer_efm.then(|| ld_decode::EfmProcessor::new(&spec));
    // `--RF_TBC` and `--AC3` sidecars (both output modes; none for stdout).
    let rftbc = if args.rf_tbc && !to_stdout {
        Some(ldf_out::LdfWriter::create(std::path::Path::new(&format!(
            "{outfile}.tbc.ldf"
        )))?)
    } else {
        None
    };
    let ac3sym = if args.ac3 && !to_stdout {
        Some(std::io::BufWriter::new(
            File::create(format!("{outfile}.ac3sym"))
                .with_context(|| format!("creating {outfile}.ac3sym"))?,
        ))
    } else {
        None
    };
    let mut writer = if output_cvbs {
        let opts = ld_decode::CvbsOptions {
            out_base: std::path::PathBuf::from(&outfile),
            pal,
            sample_encoding: request.cvbs_encoding,
            has_nonstandard_values: pal,
            black_level: cvbs_black_level,
            write_audio: !args.disable_analog_audio && analog_audio_freq != 0.0,
            write_efm: !args.no_efm,
            legacy_origin: request.cvbs_legacy_origin,
            system: if pal { "PAL" } else { "NTSC" },
            version: ld_decode::REFERENCE_VERSION.to_string(),
        };
        async_writer::AsyncDecodeWriter::new(
            DecodeWriter::new_cvbs(ld_decode::CvbsWriter::new(opts)?, pre_efm)?
                .with_efm_processor(efm_processor)
                .with_ldf_outputs(rftbc, ac3sym),
        )
    } else {
        let luma: Box<dyn std::io::Write + Send> = if to_stdout {
            Box::new(std::io::stdout())
        } else {
            Box::new(
                File::create(format!("{outfile}.tbc"))
                    .with_context(|| format!("creating {outfile}.tbc"))?,
            )
        };
        let audio = if args.disable_analog_audio || analog_audio_freq == 0.0 || to_stdout {
            None
        } else {
            Some(
                File::create(format!("{outfile}.pcm"))
                    .with_context(|| format!("creating {outfile}.pcm"))?,
            )
        };
        let efm = if args.no_efm || to_stdout {
            None
        } else {
            Some(
                File::create(format!("{outfile}.efm"))
                    .with_context(|| format!("creating {outfile}.efm"))?,
            )
        };
        // SQLite metadata sidecar, created fresh every run (like the reference,
        // which unlinks any pre-existing `<out>.tbc.db`).
        let db = if to_stdout {
            None
        } else {
            Some(async_db::AsyncDbWriter::create(std::path::Path::new(
                &format!("{outfile}.tbc.db"),
            ))?)
        };
        async_writer::AsyncDecodeWriter::new(
            DecodeWriter::new(luma, audio, efm, pre_efm, db)?
                .with_efm_processor(efm_processor)
                .with_ldf_outputs(rftbc, ac3sym),
        )
    };

    let mut decoder = Decoder::new(Arc::clone(&spec), 0);
    if args.gpu {
        match decoder.enable_gpu() {
            Ok(what) => tracing::info!("GPU demodulator: {what}"),
            Err(e) => anyhow::bail!("--gpu: {e}"),
        }
    }
    // Reference `main.py`: `ldd.blackIRE = 7.5` for NTSC unless `--NTSCJ`; the
    // decoder itself starts at 0, exactly like `LDdecode.__init__`.
    // PAL has no setup: black is blanking.
    decoder.set_black_ire(if args.ntscj || args.pal { 0.0 } else { 7.5 });
    decoder.set_analog_audio(if args.disable_analog_audio {
        0.0
    } else {
        analog_audio_freq
    });
    decoder.set_digital_audio(!args.no_efm);
    decoder.set_defer_efm(defer_efm);
    decoder.set_ac3_output(args.ac3 && !to_stdout);

    // Reference `main.py`: `roughseek(start_fileloc, False)` if given, else
    // `roughseek(firstframe * 2)`.
    if args.start_fileloc != -1.0 {
        decoder.set_position_samples_f64(args.start_fileloc);
    } else {
        decoder.rough_seek_frames(args.start * 2.0);
    }

    let mut start_base = 0u64;
    if args.seek != -1 {
        let target = args.seek;
        // Reference `ldd.seek(args.seek if firstframe == 0 else firstframe, args.seek)`:
        // the scan starts at the target frame's code location, or at the
        // fractional `--start` when one was given, over the roughseek above.
        let seek_start = if args.start == 0.0 { target as f64 } else { args.start };
        decoder.rough_seek_frames(seek_start * 2.0);
        if !run_seek(&mut reader, &spec, &mut decoder, target)? {
            ld_decode::teeprintln!("ERROR: Seeking failed");
            // The reference exits here before reading a field. TBC output
            // closes its `.tbc.db` cleanly; CVBS exits without a `.meta`
            // (the reference never reaches CVBSWriter.close() there).
            if !output_cvbs {
                let capture_notes = decoder.cvbs_capture_notes();
                if let Err(e) = writer.close(None, Vec::new(), capture_notes) {
                    tracing::warn!("closing the writer after a failed seek: {e:#}");
                }
            }
            std::process::exit(1);
        }
        // The decoder now sits at the target field; put the reader just before
        // its read begin so `decode_all` builds the same window a `--start` run
        // would (and labels it with the matching absolute base).
        start_base = read_start_for(&spec, decoder.position());
        reader.seek_samples(start_base)?;
    } else if args.start_fileloc != -1.0 {
        start_base = read_start_for(&spec, decoder.position());
        reader.seek_samples(start_base)?;
        tracing::info!("read start at sample {start_base}");
    } else if args.start > 0.0 {
        // Reference: `--start n` is a rough jump to frame n (`roughseek(n*2)`),
        // so position the reader just before the decoder's read begin (the
        // decoder skips straight to that field once decoding starts).
        if let Some(s) = std::env::var_os("LD_START_SAMPLE") {
            let target = s.to_string_lossy().parse::<u64>()?;
            // Treat `target` as the *read* position (like setup_start's
            // read_start) and place the decoder a margin ahead of it, so
            // the decode behaves exactly like a normal --start run.
            let blocksize = spec.blocksize() as u64;
            let margin = spec.blockcut() as u64 + 2 * blocksize;
            tracing::info!("LD_START_SAMPLE: reading from absolute sample {target}");
            reader.seek_samples(target)?;
            decoder.set_position_samples(target + margin);
            start_base = target;
        } else {
            let s = setup_start(&mut reader, &spec, &mut decoder, args.start)?;
            tracing::info!("read start at sample {s}");
            start_base = s;
        }
    }

    // Capture the starting sample position after all seeking/positioning
    // (reference main.py `--write-test-ldf`).
    let write_test_start = if args.write_test_ldf.is_some() {
        Some(decoder.position())
    } else {
        None
    };

    let max_frames = Some(args.length);
    let seekable = reader.is_seekable();
    // Reference `main.py`: install the SIGINT handler after setup, around the
    // field loop, so Ctrl-C is handled by the cleanup path (Gap 14).
    interrupt::install();
    let outcome = decode_all(
        &mut reader,
        &mut writer,
        spec,
        &mut decoder,
        max_frames,
        start_base,
        seekable,
        args.ignoreleadout,
    )?;
    if outcome.interrupted {
        // Reference KeyboardInterrupt handler: print the message, call
        // cleanup() (close outputs and finalize the capture row), report the
        // flushed database for TBC output, then exit 1. No "Completed" line
        // and no --write-test-ldf output.
        eprintln!("\nTerminated, exiting");
        let mut metadata = decoder.metadata();
        // A field decoded just before the interrupt may be in `fieldinfo`
        // without being written (we drop it with the loop); keep the capture
        // row's count equal to the fields actually written, like the
        // reference (which counts fields in writeout).
        if let Some(m) = metadata.as_mut() {
            m.number_of_sequential_fields = outcome.fields_written;
        }
        let capture_notes = decoder.cvbs_capture_notes();
        let efm_tail = decoder.flush_efm();
        if let Err(e) = writer.close(metadata, efm_tail, capture_notes) {
            tracing::error!("closing outputs after interrupt: {e:#}");
        }
        if !output_cvbs && outcome.fields_written > 0 {
            eprintln!(
                "{outfile}.tbc.db written and flushed to disk ({} fields).",
                outcome.fields_written
            );
        }
        ld_decode::logging::file_flush();
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let _ = std::io::Write::flush(&mut std::io::stderr());
        std::process::exit(1);
    }
    if let (Some(output_ldf), Some(start_sample)) =
        (args.write_test_ldf.as_deref(), write_test_start)
    {
        let end_sample = decoder.position() + ldf_out::WRITE_TEST_LDF_LOOKAHEAD_SAMPLES;
        if !ldf_out::write_input_ldf_file(
            &args.infile,
            format,
            output_ldf,
            start_sample,
            end_sample,
        ) {
            std::process::exit(1);
        }
    }
    Ok(())
}

/// Parse `--rf_echo` taps: comma-separated tokens; only tokens with ':' count,
/// and their first two ':'-separated fields are floats (reference main.py).
fn parse_rf_echo_taps(raw: &str) -> Result<Vec<(f64, f64)>> {
    let mut taps = Vec::new();
    for p in raw.split(',') {
        if !p.contains(':') {
            continue;
        }
        let mut it = p.split(':');
        let delay = it
            .next()
            .unwrap_or("")
            .trim()
            .parse::<f64>()
            .with_context(|| format!("invalid --rf_echo tap {p:?}"))?;
        let amp = it
            .next()
            .unwrap_or("")
            .trim()
            .parse::<f64>()
            .with_context(|| format!("invalid --rf_echo tap {p:?}"))?;
        taps.push((delay, amp));
    }
    Ok(taps)
}

/// Samples of rewind retained below the decoder's earliest need. MTF
/// calibration rewinds `fdoffset` by up to ~1 field before re-decoding, and
/// the demod cache can miss blocks there, so the window must still hold that
/// data. For raw files a backward re-seek is free, but for `.flac`/`.ldf`
/// (streaming decoders) every backward seek restarts the decoder and discards
/// from byte 0, costing seconds each. Keeping this band in the window turns
/// redo windows into in-memory hits.
fn decode_rewind(spec: &DecoderSpec) -> u64 {
    // MTF/AGC redos rewind to the current field's start, which can sit far
    // back in the lead-in junk (skip chains of tens of fields). Python serves
    // these from its raw-block cache (~126M samples); we keep a generous
    // sample band below the decoder's floor so junk-era redos hit the window
    // instead of forcing a reader re-seek. Anything beyond the band still
    // falls back to a backward re-seek in `decode_all`.
    24 * spec.bytes_per_field() as u64 + 4 * spec.blocksize() as u64
}

/// Sliding-window helper shared by `decode_all` and `run_seek`: read the next
/// chunk from `reader` into `window` (advancing `base`/`read_pos`/`final_chunk`).
/// Consume one prefetched read and append its samples to the window.
fn refill_take(
    pf: &mut prefetch::PrefetchReader,
    window: &mut Vec<f32>,
    chunk: usize,
    read_pos: &mut u64,
    final_chunk: &mut bool,
    initial_base: u64,
) -> Result<()> {
    if *final_chunk {
        return Ok(());
    }
    let (buf, read) = pf.take()?;
    window.extend_from_slice(&buf[..read]);
    *read_pos += read as u64;
    if read < chunk {
        *final_chunk = true;
    }
    let _ = initial_base;
    Ok(())
}

/// Drop the head of the window so it starts at `keep`, re-seeking the reader if
/// the window was fully drained. The drop is logical: the head is recorded as
/// a skip offset and the buffer is only compacted (memmoved) when the dead
/// prefix has grown at least as large as the live tail, so a steady-state
/// field loop moves a small fraction of the ~8M-sample window per field
/// instead of the whole thing.
fn keep_window(
    reader: &mut prefetch::PrefetchReader,
    window: &mut Vec<f32>,
    keep: u64,
    base: &mut u64,
    read_pos: &mut u64,
    skip: &mut usize,
) -> Result<()> {
    if std::env::var_os("LD_TRACE_KEEP").is_some() {
        ld_decode::teeprintln!("KEEP keep={keep} base={} read_pos={} wlen={}", *base, *read_pos, window.len());
    }
    if keep > *read_pos {
        if std::env::var_os("LD_TRACE_KEEP").is_some() {
            ld_decode::teeprintln!("KEEP RESEEK-FWD keep={keep} read_pos={}", *read_pos);
        }
        reader.seek_samples(keep)?;
        *read_pos = keep;
        window.clear();
        *skip = 0;
    } else if keep > *base {
        *skip += (keep - *base) as usize;
    } else {
        // `keep <= base`: the decoder has not consumed anything below `base`
        // (the head is `consumed - margin - rewind_band`, and the rewind band
        // already covers any MTF-redo backward step), so everything it could
        // still need is already in the window at or above `base`. Do NOT
        // re-seek the reader backward here: for streamed `.flac`/`.ldf` input
        // a backward seek restarts the decoder and discards from byte 0
        // (seconds each), and it is never necessary because the rewind band
        // keeps the needed data in the window.
    }
    *base = keep.max(*base);
    // Amortized compaction: only memmove when the dead prefix has grown at
    // least as large as the live tail. Nothing above `base` is ever read
    // again, so whenever to compact is free to choose.
    //
    // The memmove volume per field is `A / f` where `A` is the per-field
    // advance (~666k samples) and `f` the fraction of the window the dead
    // prefix must reach before a drain: each drain moves the whole live tail,
    // and drains happen every `f * live / A` fields. The old `f = 0.2`
    // therefore memmoved ~3.3M samples (13 MB) per field, which is real wall
    // time (`refill_take` + this are the ~1 ms/field the loop spends outside
    // `Decoder::decode`). `f = 0.5` cuts that to ~1.3M samples (5 MB) at the
    // cost of holding the dead prefix up to one extra window length (~34 MB
    // of f32 here) — memory we have, unlike samples/s.
    if *skip > 0 && *skip >= window.len() - *skip {
        window.drain(..*skip);
        *skip = 0;
    }
    Ok(())
}

/// Decode the whole input serially over a sliding window of f32 samples.
/// Apply `--start n` (frames): set the decoder to roughseek frame n and move
/// the reader just before its read begin so `decode_all` samples forward from
/// there. Returns the block-aligned sample position the reader now sits at.
fn setup_start(
    reader: &mut DecodeReader,
    spec: &DecoderSpec,
    decoder: &mut Decoder,
    start_frame: f64,
) -> Result<u64> {
    // Reference: `ldd.roughseek(firstframe * 2)` -> fdoffset = frame*2 fields.
    decoder.rough_seek_frames(start_frame * 2.0);
    let read_start = read_start_for(spec, decoder.position());
    reader.seek_samples(read_start)?;
    Ok(read_start)
}

/// Result of the field loop: whether Ctrl-C stopped it and how many fields
/// were written (the reference `ldd.fields_written`).
struct DecodeOutcome {
    interrupted: bool,
    fields_written: usize,
}

fn decode_all(
    reader: &mut DecodeReader,
    writer: &mut async_writer::AsyncDecodeWriter,
    spec: Arc<DecoderSpec>,
    decoder: &mut Decoder,
    max_frames: Option<u64>,
    initial_base: u64,
    seekable: bool,
    ignore_leadout: bool,
) -> Result<DecodeOutcome> {
    // Overlap the blocking sample reads with the decode: wrap the reader in
    // the prefetch worker. All reads are served FIFO by one thread, so the
    // sample stream the decoder sees is identical to the synchronous path.
    let prefetch_reader = prefetch::spawn_prefetch(DecodeReader::new(std::mem::replace(
        &mut reader.source,
        Box::new(reader::NullSource),
    )))?;
    let mut pf = prefetch_reader;

    let chunk = spec.readlen() + 4 * spec.blocksize();
    let mut window: Vec<f32> = Vec::new();
    let _read_buffer = vec![0.0f32; chunk];
    let mut base: u64 = initial_base;
    let mut read_pos: u64 = initial_base;
    let mut final_chunk = false;
    let blocksize = spec.blocksize() as u64;

    // Maximum number of fields to write (each frame is 2 fields).
    let max_fields = max_frames.map(|f| (f * 2) as usize);

    // Bound the retained window. `keep_window` trims to the decoder's
    // earliest need minus the rewind band, so the window must hold the band
    // PLUS the decoder's look-ahead (`readlen` + prefetch, ~119 demod blocks
    // ≈ 3.8M samples); otherwise the band alone exceeds the cap, refills
    // stop, the window end never advances, and the decode stalls on
    // NeedData forever (the read position must keep up with `consumed`).
    // For seekable raw input the band only needs to cover MTF/AGC redo
    // (~1-2 fields): a larger rewind falls back to the cheap in-file
    // RESEEK-BACK path. A smaller band shrinks the sliding window, which
    // keeps trim/refill memcpy traffic off the wall clock. Streamed FLAC/ldf
    // keeps the full 24-field band (a backward seek restarts the decoder).
    let rewind_band = if seekable {
        2 * spec.bytes_per_field() as u64 + 4 * spec.blocksize() as u64
    } else {
        decode_rewind(&spec)
    };
    let max_keep = rewind_band + spec.readlen() as u64 + 130 * spec.blocksize() as u64;

    let mut fields_written = 0usize;
    let mut last_consumed = 0u64;
    let mut stalled = false;
    // Logical head of the window: `window[skip..]` is the live data starting
    // at sample `base`. Trims only advance `skip`; the buffer is compacted
    // lazily in `keep_window` (amortized O(1) memmove per field).
    let mut skip: usize = 0;
    let t_start = std::time::Instant::now();
    loop {
        // Reference loops check for Ctrl-C between fields via
        // KeyboardInterrupt; the flag is checked at every loop boundary so an
        // interrupt leaves the outputs cleanly closed.
        if interrupt::interrupted() {
            break;
        }
        // 8.0's main loop checks the frame limit before reading the next
        // field (`while ... fields_written < req_frames * 2`).
        if max_fields.is_some_and(|m| fields_written >= m) {
            break;
        }
        // Refill while the window is below the target so the read-ahead cannot
        // outrun the decoder's need by more than `max_keep` (previously the
        // head was drained past the decoder floor to bound the window, but
        // that forced a reader re-seek whenever MTF redo rewound slightly --
        // catastrophic for streamed `.flac` input). When the decoder stalled
        // (no fields, consumed frozen) it needs data beyond the cap -- a
        // NeedData the cap-sized window cannot serve -- so refill past the
        // cap until it makes progress.
        // Refill to the cap (the trim eats one chunk per iteration, so a
        // single refill per loop can never grow the window past the band;
        // loop until the cap is reached or input ends).
        // Live window length (excluding the compacted-away prefix).
        let live_len = window.len() - skip;
        while !final_chunk
            && !interrupt::interrupted()
            && (stalled || ((window.len() - skip) as u64) < (max_keep as u64))
        {
            // Queue the read, then block on its data. The queue is two deep:
            // the reads issued here overlap with the decode+write below, so
            // the main thread's take() rarely waits on disk (the refills are
            // pure I/O and FIFO-ordered, so the sample stream is identical to
            // the synchronous path).
            while pf.outstanding_reads() < 2 {
                pf.prefetch(chunk);
            }
            refill_take(&mut pf, &mut window, chunk, &mut read_pos, &mut final_chunk, initial_base)?;
            // A stall is served one chunk past the cap, then the decoder runs
            // again (and the stall re-arms if that was not enough). Left set,
            // it kept this loop reading to the end of the input.
            stalled = false;
        }
        if interrupt::interrupted() {
            break;
        }
        let t_d0 = std::time::Instant::now();
        let (consumed, fields) = decoder.decode(&window[skip..], base, final_chunk)?;
        // Interrupt during decode: drop these fields and leave the loop
        // without writing them, like readfield() raising KeyboardInterrupt.
        if interrupt::interrupted() {
            break;
        }
        if std::env::var_os("LD_TIMING").is_some() {
            ld_decode::teeprintln!("DEC us={} fields={} consumed={} wlen={}", t_d0.elapsed().as_micros(), fields.len(), consumed, live_len);
        }
        if std::env::var_os("LD_TRACE_KEEP").is_some() {
            ld_decode::teeprintln!("DEC consumed={consumed} fields={} base={} wlen={}", fields.len(), base, live_len);
        }
        // A NeedData below the retained window (MTF/AGC redo rewound further
        // back than the rewind band; python's 40M-sample reader always serves
        // these from memory) can never be satisfied by refilling, which only
        // appends. Re-seek the reader backward to just before the needed
        // block: a plain file seek for raw captures, a decoder restart for
        // streamed input (rare, and correct).
        if !final_chunk && fields.is_empty() && consumed < base {
            let new_base = consumed
                .saturating_sub(2 * blocksize)
                .div_euclid(blocksize)
                * blocksize;
            if std::env::var_os("LD_TRACE_KEEP").is_some() {
                ld_decode::teeprintln!("KEEP RESEEK-BACK need={consumed} base={base} -> {new_base}");
            }
            pf.seek_samples(new_base)?;
            window.clear();
            skip = 0;
            base = new_base;
            read_pos = new_base;
            stalled = false;
            last_consumed = consumed;
            continue;
        }
        // `speculation_log` rows logged while producing these fields (8.0
        // inserts them through the output lane ahead of the field rows).
        writer.write_speculation(decoder.take_speculation_rows())?;
        // 8.0 builds the capture row (with its chroma-correction note over
        // every committed field) only on the first field write and at close;
        // the per-field snapshots here only refresh the field count.
        let metadata = decoder.metadata_for_step(fields_written == 0);
        let t_w0 = std::time::Instant::now();
        let nfields = fields.len();
        let no_fields = fields.is_empty();
        for field in fields {
            writer.write_writeable(field, metadata.as_ref())?;
        }
        if std::env::var_os("LD_TIMING").is_some() {
            ld_decode::teeprintln!("WRITE fields={} us={}", nfields, t_w0.elapsed().as_micros());
        }
        fields_written += nfields;
        if !ignore_leadout && decoder.lead_out() {
            // Python's main.py stops right after the lead-out frame's second
            // field is written (`ldd.leadOut`), decoding nothing further.
            break;
        }
        if std::env::var_os("LD_PROG").is_some() && fields_written % 100 == 0 {
            ld_decode::teeprintln!("PROG fields={} wall={:.1}s u64={} wlen={}", fields_written, t_start.elapsed().as_secs_f64(), consumed, live_len);
        }
        if max_fields.is_some_and(|m| fields_written >= m) {
            break;
        }

        if final_chunk {
            // Drain the rest of the window: each decode() call produces at
            // most one field, so keep calling it until it reports EOF (no
            // fields produced and the read position stops advancing).
            loop {
                if interrupt::interrupted() {
                    break;
                }
                let (consumed, fields) = decoder.decode(&window[skip..], base, true)?;
                if interrupt::interrupted() {
                    break;
                }
                writer.write_speculation(decoder.take_speculation_rows())?;
                let metadata = decoder.metadata_for_step(fields_written == 0);
                let nfields = fields.len();
                let no_fields = fields.is_empty();
                fields_written += nfields;
                for field in fields {
                    writer.write_writeable(field, metadata.as_ref())?;
                }
                if !ignore_leadout && decoder.lead_out() {
                    break;
                }
                if max_fields.is_some_and(|m| fields_written >= m) {
                    break;
                }
                if no_fields && consumed == last_consumed {
                    break;
                }
                last_consumed = consumed;
                if consumed >= read_pos {
                    break;
                }
            }
            break;
        }
        // The decoder reads whole demod blocks starting at a block-aligned
        // position just before `consumed - blockcut` (its read begin is
        // aligned to `blocklen` and then floored to the demod `blocksize`), so
        // keep an extra `blocklen` of margin below that in the window so the
        // next decode call sees every block it needs. Retain a rewind band
        // below the floor too (see `decode_rewind`) so MTF redo never forces
        // a backward reader re-seek.
        let keep_from = consumed
            .saturating_sub(spec.blockcut() as u64 + BLOCKSIZE as u64)
            .div_euclid(blocksize)
            * blocksize;
        let head = keep_from
            .saturating_sub(rewind_band)
            .div_euclid(blocksize)
            * blocksize;
        keep_window(&mut pf, &mut window, head, &mut base, &mut read_pos, &mut skip)?;
        stalled = no_fields && consumed == last_consumed;
        last_consumed = consumed;
    }

    if interrupt::interrupted() {
        // The caller prints the termination message and closes the outputs
        // (reference prints before cleanup() and exits 1 without "Completed").
        return Ok(DecodeOutcome {
            interrupted: true,
            fields_written,
        });
    }

    if fields_written != 0 {
        tracing::info!("Completed, exiting.");
    } else {
        tracing::info!("Completed without handling any frames.");
    }

    let metadata = decoder.metadata();
    let capture_notes = decoder.cvbs_capture_notes();
    let efm_tail = decoder.flush_efm();
    writer.close(metadata, efm_tail, capture_notes)?;
    Ok(DecodeOutcome {
        interrupted: false,
        fields_written,
    })
}

/// One `seek_getframenr` scan result.
struct SeekHit {
    /// VBI frame number read at the scan position.
    frame: i64,
    /// `readloc` of the field that completed the frame code (the reference's
    /// `f.readloc`).
    readloc: u64,
    /// Start field the scan really began at: the requested one, or 0 if a
    /// dead location made it fall back to the start of the file.
    startfield: f64,
}

/// Sample position the reader must start at to feed a decoder sitting at
/// `position`: behind its read begin by the block cut plus two demod blocks,
/// floored onto the demod (`blocksize`) grid. Shared by `--start` and the
/// post-seek setup so both build the same sliding window.
fn read_start_for(spec: &DecoderSpec, position: u64) -> u64 {
    let blocksize = spec.blocksize() as u64;
    let start = (position as i64 - (spec.blockcut() as i64 + 2 * blocksize as i64)).max(0) as u64;
    start.div_euclid(blocksize) * blocksize
}

/// Port of `seek_getframenr`: from `startfield`, decode up to ten fields over a
/// sliding read window and return the first VBI frame number seen. A `None`
/// scan means no readable frame code there; like the reference, a non-zero
/// start location falls back to the start of the file once before giving up.
fn seek_getframenr(
    reader: &mut DecodeReader,
    spec: &DecoderSpec,
    decoder: &mut Decoder,
    startfield: f64,
) -> Result<Option<SeekHit>> {
    let mut startfield = startfield;
    let chunk = spec.readlen() + 4 * spec.blocksize();
    // The window must cover the decoder's whole look-ahead: its read length,
    // the DemodCache prefetch range (~88 blocks: four fields), and a rewind
    // band. A smaller window makes every call return NeedData without decoding
    // anything, which is what used to make `--seek` fail on every input.
    let max_keep = decode_rewind(spec) + spec.readlen() as u64 + 130 * spec.blocksize() as u64;

    let mut window: Vec<f32> = Vec::new();
    let mut read_buffer = vec![0.0f32; chunk];

    decoder.rough_seek_frames(startfield);
    let mut base = read_start_for(spec, decoder.position());
    reader.seek_samples(base)?;
    let mut read_pos = base;
    let mut need_end = base + max_keep;
    let mut final_chunk = false;
    let mut fields_seen = 0usize;

    loop {
        while !final_chunk && read_pos < need_end {
            let read = reader.read(&mut read_buffer)?;
            window.extend_from_slice(&read_buffer[..read]);
            read_pos += read as u64;
            if read < chunk {
                final_chunk = true;
            }
        }

        let scanned = decoder.scan_field(&window, base, final_chunk)?;
        if std::env::var_os("LD_TRACE_SEEK").is_some() {
            let what = match &scanned {
                ScannedField::NeedData(n) => format!("need={n}"),
                ScannedField::Eof => "eof".to_string(),
                ScannedField::Field { valid, readloc, frame_number, .. } => format!(
                    "valid={valid} readloc={readloc} fnr={frame_number:?}"
                ),
            };
            ld_decode::teeprintln!(
                "SEEK {what} pos={} base={base} read_pos={read_pos} final={final_chunk} seen={fields_seen}",
                decoder.position()
            );
        }

        match scanned {
            ScannedField::Field { frame_number: Some(frame), readloc, early_clv, .. } => {
                if early_clv {
                    tracing::error!("Cannot seek in early CLV disks w/o timecode");
                    return Ok(None);
                }
                let rawloc = ((readloc as f64 / spec.bytes_per_field() as f64) / 2.0).floor() as i64;
                tracing::info!("seeking: file loc {} frame # {}", rawloc, frame);
                return Ok(Some(SeekHit { frame, readloc, startfield }));
            }
            ScannedField::Field { .. } => {
                // The reference scans ten fields per attempt and no more.
                fields_seen += 1;
                if fields_seen >= 10 {
                    return Ok(None);
                }
                need_end = decoder.position().saturating_add(max_keep);
            }
            ScannedField::NeedData(needed) => {
                if needed < base {
                    // A position behind the window: only reachable if a scan
                    // ever stepped backwards, but keep it correct and cheap.
                    base = read_start_for(spec, needed);
                    reader.seek_samples(base)?;
                    window.clear();
                    read_pos = base;
                    need_end = base + max_keep;
                    final_chunk = false;
                } else if final_chunk {
                    // Nothing more to read: `decodefield` would return None.
                    if startfield != 0.0 {
                        startfield = 0.0;
                        decoder.rough_seek_frames(0.0);
                        base = read_start_for(spec, 0);
                        reader.seek_samples(base)?;
                        window.clear();
                        read_pos = base;
                        need_end = base + max_keep;
                        final_chunk = false;
                        continue;
                    }
                    return Ok(None);
                } else {
                    need_end = needed.saturating_add(max_keep).max(read_pos);
                }
            }
            ScannedField::Eof => {
                if startfield != 0.0 {
                    // `seek_getframenr` retries a dead location at the start of
                    // the file once, continuing the same ten-field budget.
                    startfield = 0.0;
                    decoder.rough_seek_frames(0.0);
                    base = read_start_for(spec, 0);
                    reader.seek_samples(base)?;
                    window.clear();
                    read_pos = base;
                    need_end = base + max_keep;
                    final_chunk = false;
                    continue;
                }
                return Ok(None);
            }
        }
    }
}

/// Locate the disc frame `target` using VBI frame codes, mirroring ld-decode's
/// `seek` / `seek_getframenr`. On success the decoder is left positioned at the
/// start of the target frame (and true is returned); a false return means the
/// frame could not be found (e.g. the disc has no frame codes).
///
/// The scan starts at the decoder's current position, which the caller sets to
/// `roughseek(startframe * 2)` as the reference's `main.py` does.
fn run_seek(
    reader: &mut DecodeReader,
    spec: &DecoderSpec,
    decoder: &mut Decoder,
    target: i64,
) -> Result<bool> {
    tracing::info!("Beginning seek");
    let mut startfield = decoder.field_index_f64();

    for _retry in 0..3 {
        let Some(hit) = seek_getframenr(reader, spec, decoder, startfield)? else {
            // The reference's `seek` returns as soon as a scan finds no frame
            // code (it does not retry a dead location).
            return Ok(false);
        };

        if hit.frame == target {
            // Reference: `cur = int(readloc / bytes_per_field)` then
            // `roughseek(cur)`, i.e. the found field's own location, not the
            // decoder's position after it.
            let cur = (hit.readloc / spec.bytes_per_field() as u64) as i64;
            tracing::info!("Finished seek");
            tracing::info!("Finished seeking, starting at frame {}", hit.frame);
            decoder.rough_seek(cur);
            return Ok(true);
        }

        // Home in: two fields per frame. The reference advances from the start
        // field the scan was given (not the matched field): `curfield +=
        // ((target - fnr) * 2) - 1`. A negative result makes its next
        // `seek_getframenr` re-read the clamped head field and find no frame
        // (no log line), ending the seek; stop here with the same result.
        let next = hit.startfield + ((target - hit.frame) * 2) as f64 - 1.0;
        if next < 0.0 {
            return Ok(false);
        }
        startfield = next;
    }

    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Short flags follow the reference exactly: `-j` is `--NTSCJ` (a plain
    /// flag, no value) and `-t` is `--threads`. `-j 4` must therefore fail the
    /// way the reference's argparse fails it, instead of silently taking 4 as a
    /// thread count.
    #[test]
    fn ntscj_and_threads_short_flags_match_the_reference() {
        for flag in ["--NTSCJ", "--ntscj", "--ntsc-j"] {
            let args = Args::parse_from(["ld-decode", "in.s16", "out", flag]);
            assert!(args.ntscj, "{flag} should set ntscj");
        }
        assert!(Args::parse_from(["ld-decode", "in.s16", "out", "-j"]).ntscj);
        assert!(!Args::parse_from(["ld-decode", "in.s16", "out"]).ntscj);

        let short = Args::parse_from(["ld-decode", "in.s16", "out", "-t", "4"]);
        assert_eq!(short.threads, 4);
        assert!(!short.ntscj);
        assert!(Args::try_parse_from(["ld-decode", "in.s16", "out", "-j", "4"]).is_err());
    }

    #[test]
    fn speculation_flags_contract() {
        assert!(Args::try_parse_from([
            "ld-decode",
            "in.s16",
            "out",
            "--tolerant-speculation"
        ])
        .is_err());
        // --exact-speculation stays as a compatibility no-op.
        let args = Args::parse_from(["ld-decode", "in.s16", "out", "--exact-speculation"]);
        assert!(args.exact_speculation);
    }

    #[test]
    fn gpu_fast_and_precision_flags_are_removed() {
        for flag in ["--gpu-fast", "--gpu-precision"] {
            assert!(Args::try_parse_from(["ld-decode", "in.s16", "out", flag]).is_err());
        }
        let args = Args::parse_from(["ld-decode", "in.s16", "out", "--gpu"]);
        assert!(args.gpu);
    }
}
