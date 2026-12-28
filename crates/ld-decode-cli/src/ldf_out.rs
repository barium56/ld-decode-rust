//! LDF (Ogg FLAC) output writers: the `--RF_TBC` `.tbc.ldf` stream and
//! `--write-test-ldf`.
//!
//! Port of the 8.0 reference's `fileio.ldf_pipe` / `ffmpeg_command` and
//! `main.write_input_ldf_file`. Both outputs feed ffmpeg an s16le, 40 kHz,
//! mono stream on stdin and ask for lossless FLAC in an Ogg container. The
//! `40k` rate is the same container fiction the input `.ldf` files use: each
//! FLAC sample is one RF sample.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crate::reader::{self, SampleFormat};

/// `decoder.RFTBC_ENCODER_EXIT_TIMEOUT_S`: seconds to let the `.tbc.ldf`
/// encoder drain after its stdin is closed before it is killed.
pub(crate) const RFTBC_ENCODER_EXIT_TIMEOUT_S: u64 = 30;

/// `main.py` `--write-test-ldf` look-ahead: the end sample is the decoder's
/// final position plus this many 40 MHz samples (safe for NTSC and PAL).
pub(crate) const WRITE_TEST_LDF_LOOKAHEAD_SAMPLES: u64 = 1_100_000;

/// `fileio.ffmpeg_command` for an LDF: the argv that encodes s16le / 40 kHz /
/// mono samples on stdin into an Ogg-FLAC file.
pub(crate) fn ldf_command(outname: &Path, compression_level: u8) -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-y")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("quiet")
        .arg("-f")
        .arg("s16le")
        .arg("-ar")
        .arg("40k")
        .arg("-ac")
        .arg("1")
        .arg("-i")
        .arg("-")
        .arg("-acodec")
        .arg("flac")
        .arg("-f")
        .arg("ogg")
        .arg("-compression_level")
        .arg(compression_level.to_string())
        .arg(outname)
        .stdin(Stdio::piped());
    cmd
}

/// A running `ffmpeg` Ogg-FLAC encoder (reference `ldf_pipe`).
///
/// Drop closes the pipe and waits for the encoder the same way the reference
/// `LDdecode.close()` does for `.tbc.ldf`, so an early return still leaves a
/// complete file.
pub(crate) struct LdfWriter {
    child: Child,
    stdin: Option<ChildStdin>,
    finished: bool,
}

impl LdfWriter {
    /// Start the encoder for `path` with the reference default compression
    /// level 6.
    pub(crate) fn create(path: &Path) -> std::io::Result<Self> {
        Self::create_with_compression(path, 6)
    }

    /// Start the encoder with an explicit FLAC compression level.
    pub(crate) fn create_with_compression(
        path: &Path,
        compression_level: u8,
    ) -> std::io::Result<Self> {
        let mut child = ldf_command(path, compression_level).spawn()?;
        let stdin = child.stdin.take().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Other, "ffmpeg stdin was not piped")
        })?;
        Ok(Self {
            child,
            stdin: Some(stdin),
            finished: false,
        })
    }

    /// Write raw bytes to the encoder's stdin.
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        let stdin = self.stdin.as_mut().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "LDF encoder stdin is closed",
            )
        })?;
        stdin.write_all(bytes)
    }

    /// Write mono int16 samples (little-endian on the pipe), such as one
    /// `.tbc.ldf` field row from `Field::rf_tbc`.
    pub(crate) fn write_samples(&mut self, samples: &[i16]) -> std::io::Result<()> {
        const BATCH: usize = 8192;
        let mut buf = Vec::with_capacity(BATCH * 2);
        for chunk in samples.chunks(BATCH) {
            buf.clear();
            for &s in chunk {
                buf.extend_from_slice(&s.to_le_bytes());
            }
            self.write_bytes(&buf)?;
        }
        Ok(())
    }

    /// Close the pipe and reap ffmpeg, returning its exit status. Close
    /// errors are ignored, like `main.write_input_ldf_file`'s `finally` block
    /// (a broken pipe's cause is the ffmpeg status).
    pub(crate) fn close_and_wait(&mut self) -> std::io::Result<ExitStatus> {
        self.finished = true;
        // ChildStdin is unbuffered; dropping it closes the pipe (and any
        // close error is ignored, as the reference does).
        drop(self.stdin.take());
        self.child.wait()
    }

    /// Close the pipe and let the `.tbc.ldf` encoder flush: wait up to
    /// [`RFTBC_ENCODER_EXIT_TIMEOUT_S`], then log and kill it if it is still
    /// running. Mirrors `decoder._close_outputs` (errors are logged, not
    /// returned).
    pub(crate) fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        // ChildStdin is unbuffered; dropping it closes the pipe.
        drop(self.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(RFTBC_ENCODER_EXIT_TIMEOUT_S);
        loop {
            match self.child.try_wait() {
                Ok(Some(_status)) => return,
                Ok(None) => {
                    if Instant::now() >= deadline {
                        tracing::error!("RF TBC encoder did not exit; killing it");
                        let _ = self.child.kill();
                        let _ = self.child.wait();
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(e) => {
                    tracing::error!("RF TBC encoder did not exit; killing it");
                    tracing::debug!("waiting for RF TBC encoder: {e}");
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return;
                }
            }
        }
    }
}

impl Drop for LdfWriter {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Port of `fileio.samples_to_s16`: the input reader's sample values to the
/// s16le stream ffmpeg encodes.
///
/// The Rust readers hand back widened `f32` values: unsigned formats are raw
/// (u8 centred on 128, u16 centred on 32768), `.s8` and `.rf` are already
/// scaled, and signed/packed formats are on the int16 scale. The unsigned
/// formats are centred like ffmpeg's u8/u16 -> pcm_s16le conversion, and float
/// values are rounded half-to-even and limited to the int16 range like
/// ffmpeg's f32 -> s16 conversion (`av_clip_int16(lrintf(x))`).
pub(crate) fn samples_to_s16(format: SampleFormat, data: &[f32]) -> Vec<i16> {
    match format {
        SampleFormat::U8Le => data.iter().map(|&x| (((x as i32) - 128) * 256) as i16).collect(),
        SampleFormat::U16Le => data.iter().map(|&x| ((x as i32) - 32768) as i16).collect(),
        SampleFormat::F32Le => data
            .iter()
            .map(|&x| x.round_ties_even().clamp(-32768.0, 32767.0) as i16)
            .collect(),
        SampleFormat::S16Le
        | SampleFormat::S8Le
        | SampleFormat::Lds
        | SampleFormat::R30
        | SampleFormat::Ldf
        | SampleFormat::Flac => data.iter().map(|&x| x as i16).collect(),
    }
}

fn exit_status_code(status: ExitStatus) -> i64 {
    if let Some(code) = status.code() {
        #[cfg(windows)]
        {
            // Python's `Popen.returncode` on Windows is the raw DWORD exit
            // code: ffmpeg's negative AVERROR codes print unsigned (e.g. -22
            // is 4294967274), so match that in the message.
            return (code as u32) as i64;
        }
        #[cfg(not(windows))]
        {
            return code as i64;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return -i64::from(sig);
        }
    }
    -1
}

/// Port of `main.write_input_ldf_file`: write the input samples in
/// `[start_sample, end_sample)` to an Ogg-FLAC `.ldf` for bug reporting.
///
/// The reference reopens the source independently and encodes at 40 MHz. This
/// port reopens it through the same [`reader::open_input`] / `format` as the
/// decoder and writes the samples of that stream (sample positions are in the
/// decoder's input-sample units). The `.ldf` is encoded under a `.part` name
/// and moved into place only after every sample was read and ffmpeg exited
/// cleanly, so a failed run leaves nothing that looks like a valid capture.
/// Progress and errors go to stderr with the reference's wording. Returns
/// `true` on success.
pub(crate) fn write_input_ldf_file(
    input_path: &str,
    format: SampleFormat,
    output_filename: &str,
    start_sample: u64,
    end_sample: u64,
) -> bool {
    const CHUNK_SIZE: usize = 16384;

    eprintln!("\nWriting input samples to {output_filename}...");
    eprintln!("  Start sample: {start_sample}");
    eprintln!("  End sample: {end_sample}");

    if end_sample <= start_sample {
        eprintln!("WARNING: No samples to write");
        return true;
    }
    let sample_count = end_sample - start_sample;

    // The reference opens a second, independent loader for the input file; it
    // needs a real file (its stdin capture has already been consumed).
    if input_path == "-" {
        eprintln!(
            "ERROR: Cannot write {output_filename}: cannot reopen stdin (\"-\") for --write-test-ldf"
        );
        return false;
    }
    let mut source = match reader::open_input(input_path, format) {
        Ok(input) => input.source,
        Err(e) => {
            eprintln!("ERROR: Cannot open input file for writing .ldf: {e:#}");
            return false;
        }
    };

    let partial = format!("{output_filename}.part");
    let mut writer = match LdfWriter::create_with_compression(Path::new(&partial), 6) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("ERROR: Cannot write {output_filename}: {e}");
            return false;
        }
    };

    let mut failure: Option<String> = None;
    let mut ended_at: Option<u64> = None;
    let mut samples_written: u64 = 0;

    if let Err(e) = source.seek_samples(start_sample) {
        failure = Some(format!("{e:#}"));
    } else {
        let mut buf = vec![0f32; CHUNK_SIZE];
        let mut pos = start_sample;
        while pos < end_sample {
            let read_len = ((end_sample - pos) as usize).min(CHUNK_SIZE);
            let data = match source.read(&mut buf[..read_len]) {
                Ok(n) => n,
                Err(e) => {
                    failure = Some(format!(
                        "input could not be read past sample {pos} ({e:#})"
                    ));
                    break;
                }
            };
            if data != read_len {
                // The window runs past the end of the input (or the loader
                // failed): keep what was read and report where it ended.
                ended_at = Some(pos);
                break;
            }
            let s16 = samples_to_s16(format, &buf[..read_len]);
            match writer.write_samples(&s16) {
                Ok(()) => {
                    samples_written += read_len as u64;
                    pos += read_len as u64;
                }
                // ffmpeg has died, and its exit status says more.
                Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => break,
                Err(e) => {
                    failure = Some(e.to_string());
                    break;
                }
            }
        }
    }

    let status = match writer.close_and_wait() {
        Ok(s) => Some(s),
        Err(e) => {
            if failure.is_none() {
                failure = Some(e.to_string());
            }
            None
        }
    };
    if failure.is_none() {
        if let Some(s) = status {
            if !s.success() {
                failure = Some(format!("ffmpeg exited with status {}", exit_status_code(s)));
            }
        }
    }
    if failure.is_none() {
        if let Err(e) = fs::rename(&partial, output_filename) {
            failure = Some(format!("could not move it into place: {e}"));
        }
    }

    if let Some(f) = failure {
        eprintln!("ERROR: {output_filename} was not written: {f}");
        let _ = fs::remove_file(&partial);
        return false;
    }

    eprintln!("  Samples written: {samples_written}");
    if let Some(ended_at) = ended_at {
        eprintln!(
            "Wrote {output_filename}: the input ends at sample {ended_at}, so it holds {samples_written} of the {sample_count} samples requested"
        );
    } else {
        eprintln!("Successfully wrote {output_filename}");
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let mut p = std::env::temp_dir();
            p.push(format!("ldf_out_test_{name}_{}_{nanos}", std::process::id()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn ffmpeg_available() -> bool {
        Command::new("ffmpeg")
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn decode_ldf_to_s16(path: &Path) -> Vec<i16> {
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-f", "s16le", "-ac", "1", "-ar", "40000", "pipe:1"])
            .stdin(Stdio::null())
            .output()
            .expect("run ffmpeg decode");
        assert!(
            out.status.success(),
            "ffmpeg decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect()
    }

    #[test]
    fn samples_to_s16_matches_reference() {
        // Expected values from 8.0 `fileio.samples_to_s16` (numpy 2.5.5).
        let f = samples_to_s16(
            SampleFormat::F32Le,
            &[
                0.0, 0.4, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 32766.4, 32766.6, 32767.4, 32767.6,
                -32768.4, -32768.6, 1.0e6, -1.0e6, 123.5, 124.5,
            ],
        );
        assert_eq!(
            f,
            vec![
                0, 0, 0, 2, 2, 0, -2, -2, 32766, 32767, 32767, 32767, -32768, -32768, 32767,
                -32768, 124, 124
            ]
        );

        let u8: Vec<f32> = [0u8, 1, 127, 128, 255].iter().map(|&v| v as f32).collect();
        assert_eq!(
            samples_to_s16(SampleFormat::U8Le, &u8),
            vec![-32768, -32512, -256, 0, 32512]
        );

        let u16: Vec<f32> = [0u16, 1, 32767, 32768, 65535]
            .iter()
            .map(|&v| v as f32)
            .collect();
        assert_eq!(
            samples_to_s16(SampleFormat::U16Le, &u16),
            vec![-32768, -32767, -1, 0, 32767]
        );

        // `.rf` reader: float32 * 32768, then the float branch above.
        let raw: Vec<f32> = [0.0f32, 0.5 / 32768.0, 1.5 / 32768.0, -0.5 / 32768.0, 0.99999, -1.0, 1.00001]
            .iter()
            .map(|&x| x * 32768.0)
            .collect();
        assert_eq!(
            samples_to_s16(SampleFormat::F32Le, &raw),
            vec![0, 0, 2, 0, 32767, -32768, 32767]
        );

        // Signed and packed loaders are already on the int16 scale.
        assert_eq!(
            samples_to_s16(SampleFormat::S16Le, &[-32768.0, -1.0, 0.0, 32767.0]),
            vec![-32768, -1, 0, 32767]
        );
    }

    #[test]
    fn ldf_command_matches_reference_argv() {
        let cmd = ldf_command(Path::new("out.tbc.ldf"), 6);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            vec![
                "-y",
                "-hide_banner",
                "-loglevel",
                "quiet",
                "-f",
                "s16le",
                "-ar",
                "40k",
                "-ac",
                "1",
                "-i",
                "-",
                "-acodec",
                "flac",
                "-f",
                "ogg",
                "-compression_level",
                "6",
                "out.tbc.ldf",
            ]
        );
        assert_eq!(cmd.get_program(), "ffmpeg");
    }

    #[test]
    fn ldf_writer_roundtrips_rf_tbc_rows() {
        if !ffmpeg_available() {
            eprintln!("skipping: ffmpeg not on PATH");
            return;
        }
        let dir = TempDir::new("rf_tbc");
        let out = dir.0.join("out.tbc.ldf");
        let mut writer = LdfWriter::create(&out).expect("start LDF encoder");

        // Two simulated field rows, including int16 extremes.
        let row_a: Vec<i16> = (0..3000)
            .map(|i| match i {
                0 => i16::MIN,
                1 => i16::MAX,
                _ => (((i * 7919) % 65536) as i32 - 32768) as i16,
            })
            .collect();
        let row_b: Vec<i16> = (0..2048i32)
            .map(|i| ((i * 104729) % 65536).wrapping_sub(32768) as i16)
            .collect();
        writer.write_samples(&row_a).unwrap();
        writer.write_samples(&row_b).unwrap();
        writer.finish();

        let bytes = fs::read(&out).unwrap();
        assert!(bytes.starts_with(b"OggS"), "not an Ogg container");
        let decoded = decode_ldf_to_s16(&out);
        let mut expect = row_a.clone();
        expect.extend_from_slice(&row_b);
        assert_eq!(decoded, expect, "decoded .tbc.ldf differs from written rows");
    }

    #[test]
    fn write_input_ldf_writes_requested_slice() {
        if !ffmpeg_available() {
            eprintln!("skipping: ffmpeg not on PATH");
            return;
        }
        let dir = TempDir::new("test_ldf_s16");
        let input = dir.0.join("in.s16");
        let samples: Vec<i16> = (0..4000i64)
            .map(|i| (((i * 15485863) % 65536) as i32 - 32768) as i16)
            .collect();
        let mut raw = Vec::with_capacity(samples.len() * 2);
        for s in &samples {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(&input, &raw).unwrap();

        let out = dir.0.join("slice.ldf");
        let ok = write_input_ldf_file(
            input.to_str().unwrap(),
            SampleFormat::S16Le,
            out.to_str().unwrap(),
            500,
            2500,
        );
        assert!(ok, "write_input_ldf_file returned false");
        assert!(out.exists(), "output .ldf missing");
        assert!(
            !Path::new(&format!("{}.part", out.to_str().unwrap())).exists(),
            ".part left behind"
        );
        assert!(fs::read(&out).unwrap().starts_with(b"OggS"));
        assert_eq!(decode_ldf_to_s16(&out), samples[500..2500]);

        // Tail ending exactly at EOF: the last chunk is complete and written.
        let tail = dir.0.join("tail.ldf");
        let ok = write_input_ldf_file(
            input.to_str().unwrap(),
            SampleFormat::S16Le,
            tail.to_str().unwrap(),
            3000,
            4000,
        );
        assert!(ok, "tail write_input_ldf_file returned false");
        assert_eq!(decode_ldf_to_s16(&tail), samples[3000..4000]);

        // Window whose chunk runs past EOF: the reference loaders return
        // None for a short read, so the incomplete chunk is not written at
        // all and the call still succeeds (an Ogg-FLAC header only).
        let short = dir.0.join("short.ldf");
        let ok = write_input_ldf_file(
            input.to_str().unwrap(),
            SampleFormat::S16Le,
            short.to_str().unwrap(),
            3500,
            5000,
        );
        assert!(ok, "truncated write_input_ldf_file returned false");
        // With no samples ffmpeg writes only the two header packets (the
        // Ogg-FLAC identification packet and the FLAC comment block). Check
        // the packets, not a fixed byte count: the size depends on the
        // ffmpeg version's vendor string.
        let short_bytes = fs::read(&short).unwrap();
        let mut packets = ogg::PacketReader::new(std::io::Cursor::new(short_bytes));
        let ident = packets
            .read_packet()
            .unwrap()
            .expect("empty Ogg-FLAC has an identification packet");
        assert!(
            ident.data.starts_with(b"\x7fFLAC") && ident.data.windows(4).any(|w| w == b"fLaC"),
            "first packet is not an Ogg-FLAC identification header"
        );
        let comment = packets
            .read_packet()
            .unwrap()
            .expect("empty Ogg-FLAC has a comment packet");
        assert_eq!(
            comment.data.first().map(|b| b & 0x7f),
            Some(4),
            "second packet is not a FLAC comment block"
        );
        assert!(
            packets.read_packet().unwrap().is_none(),
            "a short read must not write audio packets"
        );

        // Empty window: warning only, no output file created.
        let empty = dir.0.join("empty.ldf");
        let ok = write_input_ldf_file(
            input.to_str().unwrap(),
            SampleFormat::S16Le,
            empty.to_str().unwrap(),
            100,
            100,
        );
        assert!(ok);
        assert!(!empty.exists());
        assert!(!Path::new(&format!("{}.part", empty.to_str().unwrap())).exists());
    }

    #[test]
    fn write_input_ldf_scales_unsigned_and_float_sources() {
        if !ffmpeg_available() {
            eprintln!("skipping: ffmpeg not on PATH");
            return;
        }
        let dir = TempDir::new("test_ldf_conv");

        // u16 source: samples are centred on 32768 by samples_to_s16.
        let u16_in = dir.0.join("in.r16");
        let words: Vec<u16> = (0..1024).map(|i| (i * 64) as u16).collect();
        let mut raw = Vec::with_capacity(words.len() * 2);
        for w in &words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(&u16_in, &raw).unwrap();
        let u16_out = dir.0.join("u16.ldf");
        assert!(write_input_ldf_file(
            u16_in.to_str().unwrap(),
            SampleFormat::U16Le,
            u16_out.to_str().unwrap(),
            0,
            1024,
        ));
        let expect_u16: Vec<i16> = words.iter().map(|&w| (w as i32 - 32768) as i16).collect();
        assert_eq!(decode_ldf_to_s16(&u16_out), expect_u16);

        // .rf source: float32 * 32768, rounded half-to-even and clipped.
        // The pattern is repeated so the stream is long enough for FLAC's
        // minimum block size.
        let rf_in = dir.0.join("in.rf");
        let pattern = [0.0f32, 0.5 / 32768.0, 1.5 / 32768.0, -0.5 / 32768.0, 0.99999, -1.0, 1.00001, 0.0];
        let rf: Vec<f32> = (0..512).map(|i| pattern[i % pattern.len()]).collect();
        let mut raw = Vec::with_capacity(rf.len() * 4);
        for x in &rf {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        fs::write(&rf_in, &raw).unwrap();
        let rf_out = dir.0.join("rf.ldf");
        assert!(write_input_ldf_file(
            rf_in.to_str().unwrap(),
            SampleFormat::F32Le,
            rf_out.to_str().unwrap(),
            0,
            512,
        ));
        let expect_pattern = [0i16, 0, 2, 0, 32767, -32768, 32767, 0];
        let expect: Vec<i16> = (0..512).map(|i| expect_pattern[i % expect_pattern.len()]).collect();
        assert_eq!(decode_ldf_to_s16(&rf_out), expect);
    }

    #[test]
    fn write_input_ldf_missing_input_fails_without_output() {
        let dir = TempDir::new("test_ldf_missing");
        let out = dir.0.join("missing.ldf");
        let ok = write_input_ldf_file(
            dir.0.join("does-not-exist.s16").to_str().unwrap(),
            SampleFormat::S16Le,
            out.to_str().unwrap(),
            0,
            100,
        );
        assert!(!ok);
        assert!(!out.exists());
        assert!(!Path::new(&format!("{}.part", out.to_str().unwrap())).exists());
    }
}
