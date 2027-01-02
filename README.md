# ld-decode-rust

A from-scratch Rust port of the [ld-decode](https://github.com/happycube/ld-decode)
Laserdisc RF decoder, tracking the **8.0.0** Python reference. Currently pinned to commit [432b7e5](https://github.com/happycube/ld-decode/tree/432b7e57b54663eed6bfaa30040b10f430345b6e).

The port targets byte-identical files against the Windows Python 8.0 reference.
The `.log` file is excluded, and `.tbc.db` is byte-identical on runs with no
`speculation_log` rows.

Every numeric path reproduces what the reference's bundled library versions
compute — scipy 1.18.1 / numpy 2.5.5 / numba 0.68.1 arithmetic, not merely
mathematically equivalent code. A change that moves a single output byte is a
bug.

## Speed

The port decodes faster than the Python 8.0 reference and keeps
byte-identical outputs (see [Verifying parity](#verifying-parity) for the
`.tbc.db` speculation caveat). On a
Ryzen 7 5800X3D (8 cores, 16 threads) with a Radeon RX 9070 XT, `-t 10`, an NTSC GGV1069 capture and a PAL GGV1011 capture:

| Path | Output | NTSC | PAL |
| --- | --- | --- | --- |
| CPU | CVBS | ~54 frames/s | ~42 frames/s |
| CPU | `--tbc` | ~53 frames/s | ~44 frames/s |
| `--gpu` | CVBS | ~75 frames/s | ~40 frames/s |
| `--gpu` | `--tbc` | ~73 frames/s | ~59 frames/s |

The Python 8.0 reference runs at about 7-14 frames/s. Speed depends on
the CPU, GPU, storage, thread count (`-t`) and input format.

## What it does today

- **NTSC and PAL** are both supported and parity targets (`--PAL`/`-p`).
- **CVBS output is the default** like 8.0: `<out>.cvbs` (`CVBS_U16_4FSC` for
  NTSC, `CVBS_U10_4FSC` for PAL), `<out>.meta`, `<out>_audio_0.wav` (48 kHz
  24-bit stereo), `<out>.efm` with confidence bytes and its `.efm.meta`,
  `<out>.dropouts.meta` when dropouts exist, and `.prefm` with `--preEFM`.
  `--cvbs-encoding` and `--cvbs-legacy-origin` are supported; `--tbc` selects
  the legacy `.tbc`/`.tbc.db`/`.pcm`/`.efm` output (plus `.prefm` and `.log`).
  **8.0 emits no `.tbc.json`**, and neither does this port.
- Implements the 8.0 decoder changes: timing-recovery EFM demodulator by default
  (with confidence packing and `--tbc_efm`), legacy PLL with fast-reacquire
  gearshift (`--efm_demod pll`), auto de-emphasis / chroma / differential-gain
  servos, 2T MTF servo controls, optional calibration pass
  (`--calibration_frames`), fractional `--start` and `--start_fileloc`, and the
  8.0 audio rate options.
- Verified byte-identical on PAL and NTSC captures (`.tbc`, `.pcm`, `.efm`,
  `.prefm`, `.cvbs`, `_audio_0.wav`) and `ALL MATCH` on `.tbc.db` and the CVBS
  SQLite sidecars, including the 8.0 flag combinations
  `--efm_conf on`, `--efm_demod pll`, `--tbc_efm`, `--preEFM`,
  `--ntsc_audio_rate`, `--analog_audio_frequency`, `--start` (fractional),
  `--start_fileloc`, filter overrides, `--no_auto_chroma`, `--deemp_strength`,
  `--deemp_low`/`--deemp_high`, `--no_chroma_dg`, `--calibration_frames`,
  `--cvbs-encoding`, `--cvbs-legacy-origin`, `--NTSCJ`, `--noEFM`,
  `--disable_analog_audio` and `--tbc`.
- **GPU demodulation** (`--gpu`): the 8.0 demodulator runs on an OpenCL device
  with the reference arithmetic (ducc plans, numpy complex multiply, UCRT
  `atan2`), so the result is byte-identical to the CPU kernel. Verified on NTSC
  and PAL captures.

- Implements the 8.0 flag features: AC3-RF symbol output
  (`--AC3`), RF echo cancellation (`--rf_echo_cancel` auto, `--rf_echo`
  manual taps), `--RF_TBC` (`.tbc.ldf`), `--write-test-ldf`, PAL V4300D
  clock-spur filtering, NTSC analog audio carrier cancellation, PAL audio
  image cancellation, the VITS white-level servo (`--vits_white_level`),
  verbose VITS metrics (`--verboseVITS`), and `--mtf_servo_reference
  staircase`. Each is verified byte-identical to the reference in TBC and CVBS
  modes.
- **Ctrl-C cleanup**: a SIGINT / console Ctrl-C stops the decode between
  fields, closes all outputs, finalizes the `.tbc.db` capture row and exits
  with status 1, like the reference `KeyboardInterrupt` path.

## Downloads

Every [release](https://github.com/barium56/ld-decode-rust/releases) has
packages for Windows, Linux and macOS:

| | x86_64 (Intel / AMD) | ARM64 |
|---|---|---|
| Windows | installer (`_setup.exe`), portable `.zip` | installer, portable `.zip` |
| Linux | `.deb`, `.AppImage`, portable `.tar.gz` | `.deb`, `.AppImage`, portable `.tar.gz` |
| macOS | `.dmg`, portable `.tar.gz` | `.dmg`, portable `.tar.gz` |

Each package holds `ld-decode` and `ld-decode-update`, and all but the macOS
`.tar.gz` also hold the window, `ld-decode-gui` (see [The window](#the-window)):

- Windows: the installer adds a Start Menu entry for the window (a desktop
  icon if you tick it) and can add the program folder to `PATH`. The `.zip`
  holds the same files.
- Linux: the `.deb` puts the programs in `/usr/bin` and the window in the
  applications menu. The AppImage opens the window when it is run without
  arguments and runs `ld-decode` when it is given some
  (`./ld-decode-linux_<version>_<arch>.AppImage --PAL capture.ldf out`).
- macOS: the `.dmg` holds `ld-decode-rust.app` (macOS 13 or newer, which Qt
  6.11 needs); drag it to Applications. `ld-decode` and `ld-decode-update` are
  inside it, in `ld-decode-rust.app/Contents/MacOS`. The `.tar.gz` is the
  command-line programs alone, without Qt. The app is not notarized, so macOS
  blocks its first start:
  allow it under System Settings > Privacy & Security > *Open Anyway*.

The `.zip`, the `.tar.gz` folders and the AppImage run from wherever you put
them. `SHA256SUMS.txt` on the release page lists the SHA-256 of every file.

The x86_64 Windows and Linux builds are the verified configuration (see
[Platform support](#platform-support)); the x86_64 builds need a CPU with
AVX2 and FMA. The macOS and ARM64 packages are built and smoke-tested by CI
from the same sources; the macOS, Linux ARM64 and Windows ARM64 decodes
matched the x86_64 Linux output byte for byte in a manual check.

### Updating

`ld-decode-update` checks the GitHub releases for a newer version, shows its
release notes, downloads the file that matches the package you installed,
checks its SHA-256 (against `SHA256SUMS.txt`, else GitHub's asset digest; it
refuses a file it cannot check) and installs it:

```bash
ld-decode-update                  # check; in a terminal, offer to install
ld-decode-update check            # only report (add --json for scripts)
ld-decode-update install --yes    # install the newest release
ld-decode-update skip 0.9.0       # stop offering one version
ld-decode-update info             # what kind of package this copy is
```

On Windows the Start Menu has *Check for ld-decode updates*; the AppImage runs
the updater as `./ld-decode-linux_<version>_<arch>.AppImage update`. The window
uses the same updater: it checks once a day (Update > Check Automatically), and
Update > Check for Updates shows a new version's release notes with *Install
now*, *Skip this version* and *Later*. *Install now* installs the update,
closes the window and starts the new version; while a decode is running it
asks you to let it finish or stop it first.

| Package | How an update is installed |
|---|---|
| Windows installer | the new installer runs silently into the same folder, after a decode running from that folder has finished |
| Windows `.zip` | the new files are copied over the folder, after a running decode has finished |
| `.deb` | `apt-get install` of the new `.deb` (through `sudo`, or `pkexec` outside a terminal) |
| AppImage | the AppImage file is replaced |
| `.tar.gz` folder | the files in the folder are replaced |
| macOS app (`.dmg`) | `ld-decode-rust.app` is replaced by the one in the new `.dmg` |

Each package carries a small marker file, `ld-decode-package.json`, that tells
the updater which package it is. A copy built from source has none: it can
check for releases but does not install them. State (skipped versions, last
check) is kept in `%APPDATA%\ld-decode-rust`, `~/Library/Application
Support/ld-decode-rust` or `~/.config/ld-decode-rust`; `LD_DECODE_UPDATE_HOME`
moves it.

## The window

`ld-decode-gui` is a small Qt window (PyQt6) that runs `ld-decode` for you:

- **Decode** tab: the capture (Browse, or drop a file on the window), the
  output base name (it follows the capture until you change it), NTSC / PAL /
  NTSC-J, CVBS (as ld-decode writes it: 10-bit for PAL, 16-bit for NTSC) or
  TBC (16-bit) output, threads, start frame, length, the audio switches,
  other options as text, and the exact command line it will run.
- **Start / Pause / Stop** under the tabs; the status and speed sit at the
  right of the tab row. Progress is the size of the output file against the
  capture's length. **Stop** sends Ctrl-C, so `ld-decode` closes its files
  properly; a second Stop, or 15 seconds without an exit, ends it.
- **Log** tab: `ld-decode`'s output with Copy, Save and Clear. A failed decode
  brings it to the front.
- Dark by default (View > Dark Mode). Settings are kept in
  `ld-decode-rust/ld-decode-gui.ini` under `%APPDATA%` (Windows) or
  `~/.config` (Linux, macOS).

It runs the `ld-decode` and `ld-decode-update` next to it; `LD_DECODE_BIN` and
`LD_DECODE_UPDATE_BIN` point it elsewhere, and from a checkout it also finds a
cargo build or the programs on `PATH`:

```bash
python3 -m pip install -r gui/requirements.txt   # PyQt6 and PyInstaller, pinned by SHA-256
cargo build --release
python3 gui/ld_decode_gui.py
```

On Linux ARM64 the window needs glibc 2.38 or newer (Ubuntu 24.04, Debian 13,
Fedora 39 and later): PyQt6's ARM64 Qt is built on a newer system than the
decoder. The ARM64 `.deb` needs the same. `ld-decode` itself, from the
`.tar.gz` or the AppImage, still runs on glibc 2.35. `gui/tests` holds the window's tests
(`python3 -m unittest discover -s gui/tests`).

## Quick start

Building from source is supported on **Windows x86-64 and Linux x86-64**.

Prerequisites:

- Rust (the toolchain CI and release artifacts use).
- A C++17 compiler for the vendored ducc0 FFT (`build.rs`):
  - **Windows**: MSVC plus LLVM's `clang-cl` on `PATH`.
  - **Linux**: `clang++` (or `g++`) and the C++ standard library headers.
- `ffmpeg` on `PATH` for `.flac`/`.ldf` inputs (stdin always needs it); file
  inputs fall back to the in-process claxon decoder when `ffmpeg` is unavailable
  or with `LD_NO_FFMPEG=1`.
- An OpenCL runtime and device for `--gpu` (the decoder discovers the device
  and loads the driver at start-up).

```bash
cargo build --release

# PAL capture, 1000 frames from frame 1000
target/release/ld-decode --PAL -t 8 -s 1000 -l 1000 "capture.ddd.flac" out

# NTSC capture, 1000 frames from frame 1000
target/release/ld-decode -t 8 -s 1000 -l 1000 "capture.ddd.flac" out
```

The default output is CVBS, as in 8.0; add `--tbc` to write the legacy
`.tbc`/`.tbc.db` files. `-t 0` (the default) chooses worker count from physical cores as
`min(max(cores - 2, 1), 10)`; an explicit `-t N` overrides it.

## Command line

```
ld-decode [OPTIONS] <INFILE> <OUTFILE>
```

Running with no arguments prints `--help`. `INFILE` is a file or `-` for stdin
(needs `--format`). `OUTFILE` is the base name for outputs (`out` produces
`out.cvbs`, `out.meta`, `out_audio_0.wav`, `out.efm`, `out.efm.meta`,
optionally `out.dropouts.meta`, `out.prefm`, and `out.log`; with `--tbc`:
`out.tbc`, `out.tbc.db`, `out.pcm`, `out.efm`, optionally `out.prefm`, and
`out.log`). `OUTFILE` may be `-` to stream raw little-endian `uint16` `.tbc`
pixels to stdout with no sidecars.

| Option | Default | Meaning |
| --- | --- | --- |
| `-v`, `--version` | | Print the port version (`8.0.0`) and exit. |
| `-p`, `--PAL`, `--pal` | off | PAL (625/25) source. Cannot be combined with `--NTSC`/`--NTSCJ`. |
| `-n`, `--NTSC`, `--ntsc` | default | NTSC source. |
| `-j`, `--NTSCJ` | off | NTSC-J (0 IRE black). |
| `--tbc` / `--cvbs` | CVBS | Last one wins. `--cvbs` writes `<out>.cvbs`/`.meta`/`_audio_0.wav` (the 8.0 default); `--tbc` writes the legacy `.tbc`/`.tbc.db`/`.pcm` output. |
| `--cvbs-encoding <preset>` | auto | CVBS sample encoding: `CVBS_U10_4FSC` or `CVBS_U16_4FSC`. Auto: U10 for PAL (pilot bursts need headroom), U16 for NTSC. |
| `--cvbs-legacy-origin` | off | Keep the decoder's own line origin in CVBS frames instead of aligning them to 0H; noted in `.meta` capture_notes. |
| `-m`, `--MTF <f>` | `1.0` | MTF compensation multiplier. |
| `--MTF_offset <f>` | `0` | MTF compensation offset. |
| `--no_mtf_servo` | off | Disable the 2T MTF servo. |
| `--mtf_servo_reference <ref>` | `2t` | `staircase` (PAL only) or `2t`; `staircase` uses the PAL staircase-linearity servo. NTSC always uses `2t`. |
| `--calibration_frames <n>` | `0` | Extra look-ahead frames for the calibration pass. |
| `--no_auto_chroma` | off | Disable the inverse-MTF chroma correction and its burst servo. |
| `--no_chroma_dg` | off | Disable the chroma differential-gain/phase servo. |
| `--deemp_strength <f>` | system default | De-emphasis strength (NTSC 0.96, PAL 1.0); disarms the burst servo. |
| `--deemp_low <MHz>` / `--deemp_high <MHz>` | `0` / `0` | Custom de-emphasis low/high frequencies in MHz (0 keeps defaults). |
| `-f`, `--frequency <FREQ>` | FLAC/LDF header rate, else 40 MHz | RF sample rate; bare number is MHz, or suffix `Hz`/`kHz`/`MHz`/`GHz`/`fSC`/`fSCPAL`. |
| `--analog_audio_frequency <hz>` | `44100` | Analog audio output rate; `0` disables audio. CVBS output always uses 48 kHz (24-bit stereo WAV). |
| `--ntsc_audio_rate` | off | NTSC only: HSYNC-locked audio (2.8 samples/line); warns and is ignored for PAL. |
| `--disable_analog_audio`, `--disable-analogue-audio`, `--disable_analogue_audio`, `--daa` | off | Disable analog audio output. |
| `--noAGC` | off | Disable automatic gain control. |
| `--noDOD` | off | Disable dropout detection. |
| `-N`, `--NTSC_color_notch_filter` | off | NTSC video colour-notch filter. |
| `--lowband` | off | Lower-bandwidth (lowband) decode settings. |
| `-s`, `--start <frame>` | `0` | Rough jump to frame `n` (float accepted, 2 fields/frame). |
| `--start_fileloc <sample>` | off (`-1`) | Absolute input sample to start at. |
| `-l`, `--length <frames>` | `110000` | Limit decode to `n` frames (2 fields per frame). |
| `-S`, `--seek <frame>` | off (`-1`) | Seek to a VBI frame number. |
| `--ignoreleadout` | off | Keep decoding after the lead-out mark. |
| `--noEFM` | off | Disable EFM output. |
| `--preEFM` | off | Write the raw pre-TBC EFM waveform to `<out>.prefm`. |
| `--tbc_efm` | off | Time-base-correct the EFM waveform onto the video line grid. |
| `--efm_demod <mode>` | `timing` | EFM demodulator: `timing` or `pll`. |
| `--efm_conf <mode>` | `auto` | EFM confidence packing: `auto`, `on` or `off` (TBC output packs on `on`; CVBS `.efm` always packs confidence and warns on `off`). |
| `--efm_eq_taps <n>` | `0` | Adaptive equaliser taps for the timing demodulator. |
| `--wow_level_adjust_smoothing <f>` | `0` | Wow adjustment smoothing. |
| `--wow_interpolation_method <m>` | `linear` | `linear`, `quadratic` or `cubic`. |
| `--video_bpf_low <FREQ>` / `--video_bpf_high <FREQ>` | default | Video BPF edges (converted to Hz). |
| `--video_lpf <FREQ>` | default | Video low-pass frequency (converted to Hz). |
| `--video_lpf_order <n>` | `-1` | Video low-pass order (`>= 1`; `-1` keeps default). |
| `--audio_filterwidth <FREQ>` | default | Analog audio filter width (converted to Hz). |
| `--exact-speculation` | off | Accepted, no-op: Rust always uses exact parameter matches on speculative fields with `-t > 1`. Kept for compatibility with the reference. |
| `--demod-threads-only` | off | With `-t > 1`, keep block demodulation on threads and disable speculative field jobs. |
| `--AC3` | off | NTSC only: demodulate AC3-RF symbols and write `<out>.ac3sym`; `-p --AC3` exits with an error. |
| `--RF_TBC` | off | Write `<out>.tbc.ldf` (Ogg FLAC of the TBC'd RF) in both CVBS and TBC modes. |
| `--write-test-ldf <file>` | off | Write the decoded input sample slice to an Ogg FLAC `.ldf` test capture (40 kHz container rate, mono `int16`). |
| `--rf_echo_cancel` | off | Auto-detect and cancel RF echo (serial demodulation); `--rf_echo <taps>` takes manual `delay:amp,...` taps and overrides auto. |
| `--V4300D_coherent_subtract`, `--V4300D_notch_filter`, `-V` | off | PAL: coherent LD-V4300D HF clock-spur filter (both flags enable the same filter). |
| `--audio_carrier_cancel` | off | NTSC: cancel the analog audio carriers' beat from the demodulated video. |
| `--pal_audio_image_cancel` | off | PAL: cancel the analog audio carriers' image beat from the written picture. |
| `--vits_white_level` | off | VITS white-bar luma-level servo (`luma_level_gain`). |
| `--verboseVITS` | off | Record the full VITS metric set in `.tbc.db`. |
| `--V4300D_no_defer`, `--use_profiler` | off | Accepted; process/profiling options with no output effect. |
| `--gpu` | off | Run the 8.0 demodulator on an OpenCL device with the reference arithmetic; byte-identical to the CPU kernel. |
| `-t`, `--threads <n>` | `0` (auto) | Number of demodulation worker threads. `0` chooses `min(max(physical cores - 2, 1), 10)`. |
| `--format <fmt>` | inferred | Input sample format override (required for stdin). |

All 8.0 flags above are accepted. `-p` with `-n`/`-j` prints `ERROR: Can only
be PAL or NTSC` and exits with status 1. `-p --AC3` prints `ERROR: AC3 audio
decoding is only supported for NTSC` and exits with status 1.
`--write-test-ldf` refuses an output path equal to the input path with
status 1, like the reference.

## Input formats

The format is inferred from the file extension; `--format` overrides it and is
required for stdin (`INFILE` = `-`).

| Extension | Content |
| --- | --- |
| `.s16` | Raw signed 16-bit little-endian samples. |
| `.r16`, `.u16` | Raw unsigned 16-bit samples. |
| `.r8`, `.u8` | Raw unsigned 8-bit samples, kept raw (0..255, reference `uint8` view). |
| `.s8` | Signed 8-bit, scaled by 256 (`int8 * 256`). |
| `.rf` | Raw 32-bit float samples, multiplied by 32768 (`f32 * 32768`). |
| `.lds` | Packed 10-bit DdD format (4 samples in 5 bytes). |
| `.r30` | Packed 10-bit legacy format (3 samples in 4 bytes). |
| `.ldf` | FLAC capture (Ogg-wrapped or bare FLAC, decoded via `ffmpeg`; file inputs fall back to claxon when `ffmpeg` is unavailable or `LD_NO_FFMPEG=1`; stdin requires `ffmpeg`). |
| `.flac`, `.ddd.flac` | Raw FLAC capture decoded by an `ffmpeg` subprocess (file inputs fall back to claxon when `ffmpeg` is unavailable or `LD_NO_FFMPEG=1`; stdin requires `ffmpeg`). |

## Output files

CVBS mode (default):

| File | Contents |
| --- | --- |
| `<out>.cvbs` | 4fsc composite frames: `CVBS_U16_4FSC` (`uint16`, 10-bit value << 6) for NTSC, `CVBS_U10_4FSC` (`int16`, 10-bit with headroom) for PAL. |
| `<out>.meta` | CVBS SQLite core metadata (`user_version = 11`, `cvbs_file` + `audio_channel_pair`): byte-identical to the Windows 8.0 reference. |
| `<out>_audio_0.wav` | 48 kHz 24-bit stereo PCM, trimmed/zero-padded to the normative per-frame sample count (omitted when audio is disabled). |
| `<out>.efm` | Frame-indexed confidence-packed EFM bytes (omitted with `--noEFM`). |
| `<out>.efm.meta` | EFM extension index (`user_version = 1`), when `.efm` is written. |
| `<out>.dropouts.meta` | Dropout runs (`user_version = 5`), when dropouts exist. |
| `<out>.prefm` | Raw pre-TBC EFM waveform (`int16`), only with `--preEFM`. |
| `<out>.tbc.ldf` | TBC'd RF as Ogg FLAC (40 kHz container rate, mono `int16`), only with `--RF_TBC`. |
| `<out>.ac3sym` | AC3-RF symbols, only with `--AC3`. |
| `<out>.log` | Console log mirror. |

TBC mode (`--tbc`):

| File | Contents |
| --- | --- |
| `<out>.tbc` | Decoded luma field data (`uint16`, TBC'ed). |
| `<out>.pcm` | Analog audio, interleaved stereo (2 channels) of signed 16-bit samples (omitted when audio is disabled, rate is 0, or streaming to stdout). |
| `<out>.efm` | EFM T-values (or confidence-packed bytes with `--efm_conf on`). |
| `<out>.prefm` | Raw pre-TBC EFM waveform (`int16`), only with `--preEFM`. |
| `<out>.tbc.ldf` | TBC'd RF as Ogg FLAC (40 kHz container rate, mono `int16`), only with `--RF_TBC`. |
| `<out>.ac3sym` | AC3-RF symbols, only with `--AC3`. |
| `<out>.tbc.db` | SQLite field/capture metadata: byte-identical to the Windows 8.0 reference on runs with no `speculation_log` rows. |
| `<out>.log` | Console log mirror. |

8.0 does not produce `.tbc.json`.

[decode-orc](https://github.com/decode-orc/decode-orc) reads the CVBS output
(`.cvbs`, `.meta`, `.dropouts.meta`, the audio and the `.efm`).
[tbc-tools](https://github.com/harrypm/tbc-tools) newer than v3.3.4 reads the
`.cvbs` and `.meta` too; older versions read only the `--tbc` output (`.tbc` /
`.tbc.db`).

## Verifying parity

Compare `.tbc`, `.pcm`, `.efm`, `.cvbs`, `_audio_0.wav` (and `.prefm`)
byte-for-byte with the Python 8.0 outputs for the same invocation; the CVBS
`.meta` sidecars also compare byte-for-byte. `.tbc.db` compares byte-for-byte on
runs with no `speculation_log` rows (use a table-aware comparator for runs with
speculation events). Run both implementations with the same flags, `-s`, `-l`
and `-t`; a windowed (`-s` non-zero) run has different calibration history from
a from-zero run in both implementations.

## Environment variables

All `LD_*` switches are diagnostic hooks; with the environment clean, the
decoder runs in reference configuration.

| Variable | Effect |
| --- | --- |
| `LDDECODE_TBC_EFM=1` | Equivalent to `--tbc_efm`. |
| `LDDECODE_EFM_EMITCONF=1\|0` | Override `--efm_conf` confidence packing. |
| `LDDECODE_EFM_TIMING_EQTAPS=n` | Override the timing demodulator equaliser tap count. |
| `LDDECODE_EFM_TIMING_FN`, `_ZETA`, `_TED`, `_ACQBOOST` | Timing-loop constants. |
| `LDDECODE_EFM_RESTORE_SYNC=0` | Leave missed sync runs as read. |
| `LDDECODE_EFM_GEARSHIFT=0` | Disable PLL fast-reacquire gearshift (`--efm_demod pll`). |
| `LDDECODE_EFM_PHASEGAIN_ACQ`, `_FREQSTEPMUL`, `_LOCKERRFRAC`, `_LOCKTHRESH` | PLL acquisition overrides. |
| `LD_FFT_ENGINE=sse2\|avx2fma\|avx2` | ducc0 build selection. `sse2` is the default and only parity-safe choice. |
| `LD_NO_FFMPEG=1` | Decode file-based FLAC/`.ldf` with the in-process claxon decoder (stdin FLAC/`.ldf` still needs `ffmpeg`). |
| `LD_PF_POOL`, `LD_SIDE_POOL`, `LD_TAIL_THREADS` | Override internal pool sizes. |
| `LD_START_SAMPLE=n` | Diagnostic absolute sample start (used with `-s` non-zero). |
| `LD_NO_ASYNC_PREFETCH=1`, `LD_NO_DOD_PRE=1` | Disable async demod prefetch / dropout pre-pass. |
| `LD_TIMING=1`, `LD_TRACE_KEEP=1`, `LD_TRACE_SEEK=1`, etc. | Diagnostic timing and trace output. |
| `LD_DUMP_PREFM=<path>` | Diagnostic pre-EFM dump (the CLI flag `--preEFM` is preferred). |

## Tests and CI

```bash
cargo test --workspace --release
```

The library tests are hermetic: vendored FFT against stored scipy spectra,
numpy pairwise summation and `std`, filter construction, sinc LUT, EFM
PLL/timing goldens, and end-to-end construction fingerprints. Some `#[ignore]`d
probes read external dumps and are run only where those inputs exist. The CLI
LDF writer tests use `ffmpeg` when it is available and skip when it is missing.

`.github/workflows/ci.yml` has four jobs:

- `windows` and `linux`: release build, scipy golden verification/census, smoke
test, and debug + release `cargo test`.
- `functional` (Linux and Windows): `.github/scripts/functional.sh` ports the
8.0 reference's non-VITS CTest lane against a pinned
`happycube/ld-decode-testdata-ci` checkout (`8013c1a3`): decode/thread byte
identity, CVBS verification, VITS identification/conformance, EFM quality,
calibrated decode, raw input formats, a synthetic AC3 end-to-end decode and the
CVBS verifier CLI failure paths. The reference's `differential_phase.py`
pattern checks (they import Python `lddecode.metrics`), optional `decode-orc`
round-trip and tests of the unported ld-cut/ld-compress/ld-lds tools are not
ported.
- `vits-conformance` (Linux and Windows): `.github/scripts/vits.sh` ports the
reference's VITS lane (19 radius cuts, whole captures, EFM gates,
`--calibration_frames 10` decodes), writes a Markdown table to the job summary
with `analysis/vits_summary.py`, and uploads the `*.conformance.json` reports.

`analysis/` holds the reference verifier scripts (copied from ld-decode 8.0;
`efm_quality.py` imports the local `efm_score.py`). The jobs need `ffmpeg` and a
Python with numpy; `.github/scripts/scipy_venv.sh` provides the pinned one. To
run a lane locally, put the `ld-decode-testdata-ci` checkout at `testdata` and
run `bash .github/scripts/functional.sh target/release/ld-decode testdata
build/testout "$PY"` (or `vits.sh` for the VITS sweep).

## Platform support

Windows x86-64 and Linux x86-64 are supported. The parity-critical pieces are
platform-independent or bit-exact ports of the reference math library:

- Vendored ducc0 FFT at fixed 128-bit SSE2, single-threaded (scipy's
  configuration). AVX2 engines are linked for experiments via `LD_FFT_ENGINE`
  and are not bit-exact.
- UCRT math ports for `sin`/`cos`, `atan2`, `exp`/`log`/`log1p`, `cpow` and
  real-base `pow` are authoritative on both platforms, so output does not depend
  on the host C runtime revision.
- Rust code builds with `target-cpu=x86-64-v3` on x86-64 only.

The release workflow also builds macOS (x86_64 and Apple Silicon), Linux ARM64
and Windows ARM64 packages from the same sources. Three things keep them on the
same numbers: off x86 the ducc0 engines are compiled without FMA contraction
(`-ffp-contract=off`, spelled `/clang:-ffp-contract=off` for clang-cl; on
ARM64 the 128-bit build uses NEON instead of SSE2), ducc0's twiddles come
from bit-exact ports of the x64 UCRT's `cos`/`sin` everywhere except x86
Windows (whose libm is that UCRT), and the filter design's prewarp uses a
correctly rounded `tan`
(`optimized/tan_dd.rs`) everywhere except x86-64 Linux and Windows, which keep
the platform `tan` (macOS's is 1 ulp off on some of the prewarp arguments).
The macOS x86_64, macOS ARM64, Linux ARM64 and Windows ARM64 builds pass the
release-profile `cargo test`, and in a manual check (December 2026, not part
of CI) their decodes of the functional-test captures were byte-identical to
the Linux x86-64 build (6 decodes, 29 files; Windows ARM64 on a Windows 11 VM
on a Cortex-A72, ARMv8.0). See [docs/RELEASING.md](docs/RELEASING.md) for how
releases are built.

## Why the code looks strange

Every numeric path replicates what the reference's bundled libraries compute,
not what is mathematically equivalent. Do not "clean these up" without
measuring; each one is there because the alternative changed output bytes:
numpy FMA complex multiply with Smith division, numba's plain four-product
Hilbert unwrap, numpy pairwise summation, `f32` NEP 50 sync thresholds, `f32`
per-tap products in the sinc scaler, `uint16` wrap-around in IRE conversion,
Python's state machine including the one-field MTF lag and Python-truthy redo
targets, and the EFM PLL/timing arithmetic.

## Repository layout

```
crates/ld-decode/       decoder library
  spec.rs               decode spec and FFT filters
  ffi_ducc.rs           FFI to the vendored ducc0 (three engine builds)
  envflag.rs            cached env lookups for hot paths
  optimized/            sinc scaler, sosfiltfilt, fitpack deBoor, UCRT math ports
  decode/               demod block, field pipeline, VITS, dropouts, EFM, audio, calibration, CVBS writer,
                        8.0 DSP stages (AC3-RF, RF echo, V4300D/audio spur cancel, PAL image cancel)
crates/ld-decode-cli/   the `ld-decode` binary
  main.rs               argument parsing and window/refill loop
  reader.rs             input formats and seek behavior
  ldf_out.rs            `--RF_TBC` (`.tbc.ldf`) and `--write-test-ldf` writers
  interrupt.rs          SIGINT / console Ctrl-C flag for clean shutdown
  writer.rs, db.rs      `.tbc`/`.pcm`/`.efm`/`.prefm`, CVBS sidecars and `.tbc.db` writers
  async_writer.rs       background writer thread
  async_db.rs           background `.tbc.db` thread
  prefetch.rs           prefetch/window helpers
crates/ld-decode-update/ the `ld-decode-update` updater (release feed, SHA-256 check, per-package install)
gui/                    `ld-decode-gui`, the Qt window (PyQt6), its PyInstaller build and tests
vendor/ducc0/           vendored FFT library, built by build.rs
vendor/ducc_ffi.cc      C shim (compiled once per engine)
scripts/                Python reference generators and dev tools
  release/              release notes generator
packaging/              .deb / AppImage / Inno Setup / DMG scripts and the icon
```

`build.rs` compiles ducc0 three times (baseline, AVX2, AVX2 without FP
contraction). Only the baseline is used by default. `LD_SKIP_VENDOR_FFT=1` skips
that build for a check-only build on a host without a C++ toolchain.

## License

GPL-3.0-or-later, matching the ld-decode original it is ported from.
