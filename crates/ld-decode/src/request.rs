use serde::Deserialize;

/// Colour encoding standard. Only NTSC is implemented for now; PAL is kept as
/// a variant so profiles can carry the field, but decoding rejects it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize)]
pub enum ColorSystem {
    #[serde(rename = "NTSC")]
    Ntsc,
    #[serde(rename = "PAL")]
    Pal,
}

impl ColorSystem {
    pub fn as_str(self) -> &'static str {
        match self {
            ColorSystem::Ntsc => "NTSC",
            ColorSystem::Pal => "PAL",
        }
    }
}

/// Interpolation used by the wow level adjustment, mapped to a spline degree.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize)]
pub enum WowInterpolation {
    Linear,
    Quadratic,
    Cubic,
}

impl WowInterpolation {
    pub fn spline_degree(self) -> usize {
        match self {
            WowInterpolation::Linear => 1,
            WowInterpolation::Quadratic => 2,
            WowInterpolation::Cubic => 3,
        }
    }
}

impl Default for WowInterpolation {
    fn default() -> Self {
        WowInterpolation::Linear
    }
}

/// EFM demodulator selected by `--efm_demod`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EfmDemodKind {
    Timing,
    Pll,
}

/// Confidence-packing mode selected by `--efm_conf` (TBC output; `.efm`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EfmConfMode {
    Auto,
    On,
    Off,
}

/// MTF servo reference selected by `--mtf_servo_reference`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MtfServoReference {
    TwoT,
    Staircase,
}

/// CVBS sample encoding preset (`--cvbs-encoding`). None in the request means
/// the automatic choice: `U10` for PAL (pilot bursts need the headroom above
/// 1023), `U16` for NTSC.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CvbsEncoding {
    U10,
    U16,
}

impl CvbsEncoding {
    pub fn name(self) -> &'static str {
        match self {
            CvbsEncoding::U10 => "CVBS_U10_4FSC",
            CvbsEncoding::U16 => "CVBS_U16_4FSC",
        }
    }
}

/// Everything the decoder needs to know about a decode job. Mirrors the
/// relevant `RFDecode`/`LDdecode` constructor arguments from the Python
/// ld-decode (`main.py`).
#[derive(Clone, Debug)]
pub struct DecodeRequest {
    /// Input sample rate in MHz.
    pub inputfreq: f64,
    pub system: ColorSystem,

    // Video options.
    /// Substitute lower-bandwidth decode settings (FilterParams_*_lowband).
    pub lowband: bool,
    /// Notch filter on decoded video to reduce colour 'wobble'.
    pub ntsc_color_notch: bool,
    /// Custom de-emphasis time constants in usec (0 = keep defaults): (high, low).
    pub deemp_coeff: (f64, f64),
    /// De-emphasis strength multiplier.
    pub deemp_str: Option<f64>,
    /// MTF compensation multiplier (--MTF).
    pub mtf_level: f64,
    /// MTF compensation offset (--MTF_offset).
    pub mtf_offset: f64,
    /// Keep block demodulation on threads only (--demod-threads-only):
    /// disables speculative field jobs even with -t > 1.
    pub demod_threads_only: bool,
    /// Closed-loop 2T MTF servo (--no_mtf_servo disables).
    pub mtf_servo: bool,
    /// MTF servo reference (None = system default).
    pub mtf_servo_reference: Option<MtfServoReference>,
    /// Auto de-emphasis burst servo.
    pub auto_deemp: bool,
    /// Automatic inverse-MTF chroma level correction (--no_auto_chroma).
    pub auto_chroma: bool,
    /// Chroma differential-gain/phase servo (--no_chroma_dg).
    pub chroma_dg: bool,
    /// Calibration look-ahead pass length in frames (--calibration_frames).
    pub calibration_frames: u64,
    /// Scale luminance so the VITS white bar reads 100 IRE.
    pub vits_white_level: bool,
    /// Report the full set of VITS metrics in the TBC metadata.
    pub verbose_vits: bool,

    // 8.0 RF/audio feature flags.
    /// Enable AC3 RF symbol demodulation (NTSC only).
    pub ac3: bool,
    /// Write the intermediate RF TBC data (`.tbc.ldf`).
    pub write_rf_tbc: bool,
    /// Automatic RF echo cancellation from the RF cepstrum.
    pub rf_echo_cancel: bool,
    /// Manual RF echo taps as (delay_samples, amplitude); overrides auto.
    pub rf_echo_taps: Vec<(f64, f64)>,
    /// Remove the PAL LD-V4300D 8.4672 MHz digital-audio clock spur.
    pub v4300d_coherent_subtract: bool,
    /// Legacy alias for `v4300d_coherent_subtract`.
    pub v4300d_notch_filter: bool,
    /// Subtract the analog audio carriers' intermodulation (NTSC only).
    pub audio_carrier_cancel: bool,
    /// Remove the PAL analog audio carriers' image beat (PAL only).
    pub pal_audio_image_cancel: bool,

    /// Auto level control (AGC) on first fields (--noAGC disables).
    pub use_agc: bool,
    /// Enable dropout detection (--noDOD disables).
    pub do_dod: bool,

    /// EFM digital-audio demodulator (--efm_demod).
    pub efm_demod: EfmDemodKind,
    /// EFM confidence packing (--efm_conf).
    pub efm_conf: EfmConfMode,
    /// Adaptive equaliser tap count for the timing demodulator.
    pub efm_eq_taps: usize,
    /// Time-base-correct the EFM waveform onto the video line grid.
    pub tbc_efm: bool,

    /// Smoothing applied to the wow level adjustment (0 disables).
    pub wow_level_adjust_smoothing: f32,
    pub wow_interpolation_method: WowInterpolation,

    /// Overrides for DecoderParams (ire0/hz_ire/vsync_ire are carried
    /// separately as the mutable calibration levels).
    pub decoder_params_override: std::collections::HashMap<String, f64>,

    /// Write the raw (pre-TBC-conversion) luma as float instead of u16.
    pub rf_export_raw_tbc: bool,
    /// Adjust ire0 from the picture content (blanking-level tracking).
    pub rf_ire0_adjust: bool,

    /// Write CVBS output instead of the legacy `.tbc`/`.tbc.db` format.
    pub output_cvbs: bool,
    /// CVBS sample encoding preset (None = automatic: PAL U10, NTSC U16).
    pub cvbs_encoding: Option<CvbsEncoding>,
    /// Keep the decoder's own line origin in CVBS output (not 0H-aligned).
    pub cvbs_legacy_origin: bool,
}

impl Default for DecodeRequest {
    fn default() -> Self {
        Self {
            inputfreq: 40.0,
            system: ColorSystem::Ntsc,
            lowband: false,
            ntsc_color_notch: false,
            deemp_coeff: (0.0, 0.0),
            deemp_str: None,
            mtf_level: 1.0,
            mtf_offset: 0.0,
            demod_threads_only: false,
            mtf_servo: true,
            mtf_servo_reference: None,
            auto_deemp: true,
            auto_chroma: true,
            chroma_dg: true,
            calibration_frames: 0,
            vits_white_level: false,
            verbose_vits: false,
            ac3: false,
            write_rf_tbc: false,
            rf_echo_cancel: false,
            rf_echo_taps: Vec::new(),
            v4300d_coherent_subtract: false,
            v4300d_notch_filter: false,
            audio_carrier_cancel: false,
            pal_audio_image_cancel: false,
            use_agc: true,
            do_dod: true,
            efm_demod: EfmDemodKind::Timing,
            efm_conf: EfmConfMode::Auto,
            efm_eq_taps: 0,
            tbc_efm: false,
            wow_level_adjust_smoothing: 0.0,
            wow_interpolation_method: WowInterpolation::Linear,
            decoder_params_override: std::collections::HashMap::new(),
            rf_export_raw_tbc: false,
            rf_ire0_adjust: false,
            output_cvbs: false,
            cvbs_encoding: None,
            cvbs_legacy_origin: false,
        }
    }
}
