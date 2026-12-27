//! Input sample reader for raw Laserdisc RF captures. Unlike the tape
//! decoder's reader, samples are *not* normalized: ld-decode demodulates on
//! the raw 16-bit sample values, so the widened stream keeps them (`.rf`
//! float captures are scaled by 32768 to match, exactly like
//! `load_unpacked_data_float32`).

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};

use anyhow::{bail, Context as _, Result};
use claxon::FlacReader;

/// Input encoding of a raw capture (the `--format` values).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum SampleFormat {
    /// Little-endian `i16`, one sample per word (`.s16`).
    #[value(name = "s16")]
    S16Le,
    /// Little-endian `u16`, one sample per word (`.r16` / `.u16`).
    #[value(name = "r16", alias = "u16")]
    U16Le,
    /// 8-bit unsigned, one byte per sample (`.r8` / `.u8`). The reference
    /// keeps these raw (`np.frombuffer(..., "uint8")`), with no scaling to
    /// the 16-bit range.
    #[value(name = "r8", alias = "u8")]
    U8Le,
    /// Signed 8-bit (`.s8`), scaled by 256 to the 16-bit range exactly as the
    /// reference (`int8 * 256`, the same values ffmpeg's `s8` -> `pcm_s16le`
    /// conversion yields).
    #[value(name = "s8")]
    S8Le,
    /// Little-endian `f32` * 32768 (`.rf`).
    #[value(name = "rf")]
    F32Le,
    /// Packed 10-bit DdD format (`.lds`): 4 samples per 5 bytes.
    #[value(name = "lds")]
    Lds,
    /// Packed 10-bit `.r30` format: 3 samples per 4 bytes (deprecated).
    #[value(name = "r30")]
    R30,
    /// FLAC-in-Ogg `.ldf` capture (lossless; see `LdfSource`).
    Ldf,
    /// Raw (non-Ogg) FLAC capture (`.flac`, the DdD `*.ddd.flac` files); the
    /// Python reference decodes these with PyAV resampled to s16, i.e. the
    /// raw 16-bit RF samples, so claxon's i32 samples stay unscaled.
    Flac,
}

/// Infer the sample format from the input filename extension.
pub fn infer_format(path: &str) -> Result<SampleFormat> {
    if path == "-" {
        bail!("cannot infer format from stdin; use --format");
    }
    let ext = path
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "s16" | "raw" => Ok(SampleFormat::S16Le),
        "r16" | "u16" => Ok(SampleFormat::U16Le),
        "rf" => Ok(SampleFormat::F32Le),
        "r8" | "u8" => Ok(SampleFormat::U8Le),
        "s8" => Ok(SampleFormat::S8Le),
        "lds" => Ok(SampleFormat::Lds),
        "r30" => Ok(SampleFormat::R30),
        "ldf" => Ok(SampleFormat::Ldf),
        "flac" => Ok(SampleFormat::Flac),
        other => bail!("cannot infer sample format from extension .{other}; use --format"),
    }
}

/// Container rate assumed for a FLAC capture whose STREAMINFO cannot be read.
/// ld-decode and the DdD tools write the capture with `-ar 40k`: the declared
/// rate in kHz *is* the RF sample rate in MHz.

/// An opened input: the sample stream plus the rate declared by the capture's
/// own metadata, when it has any.
pub struct Input {
    pub source: Box<dyn SampleSource>,
    /// FLAC STREAMINFO sample rate in Hz (`.flac` / `.ldf`). For RF captures
    /// this is the RF rate in kHz (the "40k fiction"), i.e. MHz * 1000.
    pub container_rate_hz: Option<u32>,
}

/// Open `path` (`-` = stdin) as `format`.
pub fn open_input(path: &str, format: SampleFormat) -> Result<Input> {
    if path == "-" {
        return open_stdin(format);
    }
    let mut file = File::open(path).with_context(|| format!("opening {path}"))?;
    let container_rate_hz = if matches!(format, SampleFormat::Ldf | SampleFormat::Flac) {
        let mut head = vec![0u8; PROBE_WINDOW];
        let n = read_fully(&mut file, &mut head)?;
        file.seek(SeekFrom::Start(0))
            .with_context(|| format!("seeking {path}"))?;
        flac_sample_rate(&head[..n])
    } else {
        None
    };
    let source = open_source(path, file, format)?;
    Ok(Input { source, container_rate_hz })
}

/// Open a raw sample source (regular file). `path` is used by the FLAC/`.ldf`
/// sources to reopen the file when seeking; `rate_hz` is the FLAC container
/// rate (ffmpeg seeks by stream time).
fn open_source(path: &str, file: File, format: SampleFormat) -> Result<Box<dyn SampleSource>> {
    Ok(match format {
        SampleFormat::S16Le => Box::new(RawSource::new(file, 2, widen_s16)),
        SampleFormat::U16Le => Box::new(RawSource::new(file, 2, widen_u16)),
        SampleFormat::U8Le => Box::new(RawSource::new(file, 1, widen_u8)),
        SampleFormat::S8Le => Box::new(RawSource::new(file, 1, widen_s8)),
        SampleFormat::F32Le => Box::new(RawSource::new(file, 4, widen_f32)),
        SampleFormat::Lds => Box::new(PackedSource::new(file, 4, 5, unpack_lds)),
        SampleFormat::R30 => Box::new(PackedSource::new(file, 3, 4, unpack_r30)),
        SampleFormat::Ldf => open_ldf(path, file)?,
        SampleFormat::Flac => open_raw_flac(path, file, 0)?,
    })
}

fn unpack_lds(b: &[u8], out: &mut [f32]) {
    out[..4].copy_from_slice(&unpack_lds_group(b));
}

fn unpack_r30(b: &[u8], out: &mut [f32]) {
    out[..3].copy_from_slice(&unpack_r30_group(b));
}

/// Open stdin. Raw formats are decoded in-process; FLAC/`.ldf` go through an
/// ffmpeg child (claxon and the Ogg reader both need a seekable file).
fn open_stdin(format: SampleFormat) -> Result<Input> {
    let raw = |bytes: usize, samples: usize, decode: fn(&[u8], &mut [f32])| -> Result<Input> {
        Ok(Input {
            source: Box::new(PipeSource::new(
                Box::new(DrainReader::spawn(Box::new(std::io::stdin()))),
                bytes,
                samples,
                decode,
            )),
            container_rate_hz: None,
        })
    };
    match format {
        SampleFormat::S16Le => raw(2, 1, widen_s16),
        SampleFormat::U16Le => raw(2, 1, widen_u16),
        SampleFormat::U8Le => raw(1, 1, widen_u8),
        SampleFormat::S8Le => raw(1, 1, widen_s8),
        SampleFormat::F32Le => raw(4, 1, widen_f32),
        SampleFormat::Lds => raw(5, 4, unpack_lds),
        SampleFormat::R30 => raw(4, 3, unpack_r30),
        SampleFormat::Ldf | SampleFormat::Flac => {
            let mut head = vec![0u8; PROBE_WINDOW];
            let n = read_fully(&mut std::io::stdin().lock(), &mut head)?;
            head.truncate(n);
            let rate = flac_sample_rate(&head);
            let source = FfmpegSource::spawn_stdin(head)
                .context("reading FLAC/.ldf from stdin needs ffmpeg on PATH")?;
            Ok(Input { source: Box::new(source), container_rate_hz: rate })
        }
    }
}

/// Sample rate (Hz) from the FLAC STREAMINFO block in `buf`, found by its
/// `fLaC` marker: bare FLAC has it at the start, Ogg-FLAC inside the first
/// packet.
fn flac_sample_rate(buf: &[u8]) -> Option<u32> {
    buf.windows(4)
        .enumerate()
        .filter(|(_, w)| *w == b"fLaC")
        .find_map(|(at, _)| {
            // Metadata block header (type 0 = STREAMINFO, length 34), then
            // STREAMINFO bytes 10..13 start with the 20-bit sample rate.
            let b = buf.get(at + 4..at + 4 + 4 + 13)?;
            if b[0] & 0x7f != 0 || b[1..4] != [0, 0, 34] {
                return None;
            }
            let si = &b[4..];
            let rate = (u32::from(si[10]) << 12) | (u32::from(si[11]) << 4) | u32::from(si[12] >> 4);
            (rate > 0).then_some(rate)
        })
}

/// Bytes per block the drain thread hands over.
const DRAIN_BLOCK: usize = 1 << 20;
/// Blocks the drain queue may hold before it stops reading (512 MiB, ~7 s of a
/// 75 MB/s live capture).
const DRAIN_QUEUE_BLOCKS: usize = 512;

/// Empties a live pipe on its own thread into a bounded queue of large blocks.
/// The decoder is bursty (MTF/AGC redos, lead-in); read on demand, the pipe's
/// small OS buffer fills during a stall and the writer drops blocks. The queue
/// absorbs those stalls and turns thousands of small reads into 1 MiB ones. Once
/// it is full the thread blocks, so the writer sees ordinary back-pressure.
struct DrainReader {
    rx: std::sync::mpsc::Receiver<std::io::Result<Vec<u8>>>,
    current: Vec<u8>,
    pos: usize,
}

impl DrainReader {
    fn spawn(mut input: Box<dyn Read + Send>) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel(DRAIN_QUEUE_BLOCKS);
        std::thread::spawn(move || loop {
            let mut block = vec![0u8; DRAIN_BLOCK];
            let mut filled = 0usize;
            while filled < block.len() {
                match input.read(&mut block[filled..]) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            }
            block.truncate(filled);
            let eof = filled < DRAIN_BLOCK;
            // A closed receiver means the decode is over: stop quietly.
            if (filled > 0 && tx.send(Ok(block)).is_err()) || eof {
                return;
            }
        });
        Self { rx, current: Vec::new(), pos: 0 }
    }
}

impl Read for DrainReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.current.len() {
            match self.rx.recv() {
                Ok(Ok(block)) => {
                    self.current = block;
                    self.pos = 0;
                }
                Ok(Err(e)) => return Err(e),
                // Sender gone: the pipe reached EOF.
                Err(_) => return Ok(0),
            }
        }
        let n = out.len().min(self.current.len() - self.pos);
        out[..n].copy_from_slice(&self.current[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Raw / packed capture read from a pipe: forward-only, so a seek can only
/// skip ahead (decoding and dropping the samples in between).
struct PipeSource {
    input: Box<dyn Read + Send>,
    group_bytes: usize,
    samples_per_group: usize,
    /// Decodes one `group_bytes` group into `samples_per_group` samples.
    decode: fn(&[u8], &mut [f32]),
    /// Tail of a group that did not fit the caller's buffer.
    pending: Vec<f32>,
    /// Absolute index of the next sample `read` will return.
    pos: u64,
}

impl PipeSource {
    fn new(
        input: Box<dyn Read + Send>,
        group_bytes: usize,
        samples_per_group: usize,
        decode: fn(&[u8], &mut [f32]),
    ) -> Self {
        Self {
            input,
            group_bytes,
            samples_per_group,
            decode,
            pending: Vec::new(),
            pos: 0,
        }
    }
}

impl SampleSource for PipeSource {
    fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        let mut written = 0usize;
        if !self.pending.is_empty() {
            let n = self.pending.len().min(out.len());
            out[..n].copy_from_slice(&self.pending[..n]);
            self.pending.drain(..n);
            written = n;
        }
        let spg = self.samples_per_group;
        let whole = (out.len() - written) / spg;
        let mut buf = vec![0u8; whole * self.group_bytes];
        let filled = read_fully(&mut self.input, &mut buf)?;
        let groups = filled / self.group_bytes;
        for g in 0..groups {
            (self.decode)(
                &buf[g * self.group_bytes..(g + 1) * self.group_bytes],
                &mut out[written + g * spg..],
            );
        }
        written += groups * spg;
        // Fill the sub-group remainder of `out` from one more group.
        if groups == whole && written < out.len() {
            let mut group = vec![0u8; self.group_bytes];
            if read_fully(&mut self.input, &mut group)? == self.group_bytes {
                let mut samples = vec![0f32; spg];
                (self.decode)(&group, &mut samples);
                let n = out.len() - written;
                out[written..].copy_from_slice(&samples[..n]);
                self.pending.extend_from_slice(&samples[n..]);
                written += n;
            }
        }
        self.pos += written as u64;
        Ok(written)
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        if sample < self.pos {
            bail!(
                "stdin is not seekable: cannot go back to sample {sample} (already at {})",
                self.pos
            );
        }
        let mut scratch = vec![0f32; 65536];
        let mut remaining = sample - self.pos;
        while remaining > 0 {
            let want = remaining.min(scratch.len() as u64) as usize;
            let n = self.read(&mut scratch[..want])?;
            if n == 0 {
                break;
            }
            remaining -= n as u64;
        }
        Ok(())
    }
}

/// Container of a FLAC capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    /// FLAC carried in an Ogg stream (`OggS` page header).
    Ogg,
    /// Bare FLAC bitstream (`fLaC` marker).
    Flac,
}

/// Bytes scanned for a container magic when the file does not start with one.
/// The Python reference reads `.ldf`/`.flac` through PyAV, which probes rather
/// than trusting offset 0, so a leading tag/header is transparent there.
const PROBE_WINDOW: usize = 64 * 1024;

/// First `OggS` or `fLaC` magic in `buf`, as `(container, byte offset)`.
fn find_container(buf: &[u8]) -> Option<(Container, usize)> {
    let find = |magic: &[u8]| buf.windows(magic.len()).position(|w| w == magic);
    match (find(b"OggS"), find(b"fLaC")) {
        (Some(o), Some(f)) if o <= f => Some((Container::Ogg, o)),
        (Some(_), Some(f)) => Some((Container::Flac, f)),
        (Some(o), None) => Some((Container::Ogg, o)),
        (None, Some(f)) => Some((Container::Flac, f)),
        (None, None) => None,
    }
}

/// Read as much of `file` as fits in `buf`, tolerating short reads.
fn read_fully(file: &mut impl Read, buf: &mut [u8]) -> Result<usize> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).context("probing input container"),
        }
    }
    Ok(filled)
}

/// Describe what a file that holds neither container actually looks like.
fn unrecognised(path: &str, head: &[u8], size: u64) -> String {
    let hex = head
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ");
    let hint = match head {
        [0x1f, 0x8b, ..] => " (looks gzip-compressed)",
        [0x50, 0x4b, ..] => " (looks like a zip archive)",
        [b'I', b'D', b'3', ..] => " (ID3 tag but no FLAC stream behind it)",
        [b'R', b'I', b'F', b'F', ..] => " (looks like a RIFF/WAV file)",
        _ => "",
    };
    let detail = if head.is_empty() {
        "file is empty (0 bytes)".to_string()
    } else {
        format!("file is {size} bytes, starts with: {hex}")
    };
    format!(
        "{path}: no FLAC capture found in the first {PROBE_WINDOW} bytes{hint}\n  \
         {detail}\n  .ldf inputs must be FLAC -- Ogg-wrapped (as the Domesday \
         Duplicator writes them) or a bare FLAC stream"
    )
}

/// `.ldf` input. The documented container is FLAC-in-Ogg (`LdfSource`), but the
/// Python reference decodes `.ldf` through PyAV, which detects the container
/// itself: a `.ldf` holding a bare FLAC stream (capture tools that skip the Ogg
/// wrapper, files re-encoded later) must decode here too. Assuming `OggS` at
/// offset 0 failed those files with "No Ogg capture pattern found".
///
/// Ogg-FLAC goes through the ffmpeg child first (the reference's own decoder,
/// and ~2.7x claxon's throughput on the GGV1069 capture -- claxon alone cannot
/// keep up with the demod pool and starves it); claxon stays the fallback for
/// `LD_NO_FFMPEG` and for shifted streams ffmpeg cannot probe.
fn open_ldf(path: &str, mut file: File) -> Result<Box<dyn SampleSource>> {
    let mut head = vec![0u8; PROBE_WINDOW];
    let n = read_fully(&mut file, &mut head)?;
    head.truncate(n);
    let (container, offset) = match find_container(&head) {
        Some(found) => found,
        None => {
            let size = file.metadata().map(|m| m.len()).unwrap_or(0);
            let shown = &head[..head.len().min(16)];
            bail!("{}", unrecognised(path, shown, size));
        }
    };
    let offset = offset as u64;
    file.seek(SeekFrom::Start(offset))
        .with_context(|| format!("seeking {path}"))?;
    match container {
        Container::Ogg if offset == 0 && std::env::var_os("LD_NO_FFMPEG").is_none() => {
            if let Ok(src) = FfmpegSource::spawn(path) {
                return Ok(Box::new(src));
            }
            Ok(Box::new(LdfSource::open(path, file, offset)?))
        }
        Container::Ogg => Ok(Box::new(LdfSource::open(path, file, offset)?)),
        // Bare FLAC follows the `.flac` route (ffmpeg first, claxon fallback),
        // but ffmpeg only probes the stream from offset 0 -- a shifted marker
        // goes straight to claxon positioned on it.
        Container::Flac if offset == 0 => open_raw_flac(path, file, 0),
        Container::Flac => Ok(Box::new(RawFlacSource::open(path, file, offset)?)),
    }
}

/// Open a bare-FLAC capture: ffmpeg child first (C-speed decode, s16 semantics
/// identical to the Python reference's PyAV resampler), claxon fallback at
/// `offset` when ffmpeg is unavailable or cannot probe the stream.
fn open_raw_flac(path: &str, mut file: File, offset: u64) -> Result<Box<dyn SampleSource>> {
    if offset == 0 && std::env::var_os("LD_NO_FFMPEG").is_none() {
        if let Ok(src) = FfmpegSource::spawn(path) {
            return Ok(Box::new(src));
        }
    }
    if offset > 0 {
        file.seek(SeekFrom::Start(offset))
            .with_context(|| format!("seeking {path}"))?;
    }
    Ok(Box::new(RawFlacSource::open(path, file, offset)?))
}

/// Streams input as raw `f32` samples and seeks by sample index.
pub trait SampleSource: Send {
    /// Read up to `out.len()` samples; fewer than that means EOF.
    fn read(&mut self, out: &mut [f32]) -> Result<usize>;
    /// Seek to absolute sample `sample`.
    fn seek_samples(&mut self, sample: u64) -> Result<()>;
    /// Whether `seek_samples` is a cheap in-file seek (raw captures) rather
    /// than a decoder restart (streamed FLAC/ldf). The window manager uses
    /// this to pick the rewind-band size; it never changes the sample stream.
    fn is_seekable(&self) -> bool {
        false
    }
}

/// Fixed-width raw samples.
struct RawSource {
    file: File,
    bytes_per_sample: usize,
    widen: fn(&[u8], &mut [f32]),
}

impl RawSource {
    fn new(file: File, bytes_per_sample: usize, widen: fn(&[u8], &mut [f32])) -> Self {
        Self {
            file,
            bytes_per_sample,
            widen,
        }
    }
}

impl SampleSource for RawSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        let want = out.len() * self.bytes_per_sample;
        let mut buf = vec![0u8; want];
        let mut filled = 0usize;
        while filled < want {
            let n = self.file.read(&mut buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        let samples = filled / self.bytes_per_sample;
        (self.widen)(&buf[..samples * self.bytes_per_sample], &mut out[..samples]);
        Ok(samples)
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        let target = sample
            .checked_mul(self.bytes_per_sample as u64)
            .context("seek offset too large")?;
        self.file.seek(SeekFrom::Start(target))?;
        Ok(())
    }
}

fn widen_s16(bytes: &[u8], out: &mut [f32]) {
    for (dst, word) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        *dst = f32::from(i16::from_le_bytes([word[0], word[1]]));
    }
}

fn widen_u16(bytes: &[u8], out: &mut [f32]) {
    for (dst, word) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        *dst = f32::from(u16::from_le_bytes([word[0], word[1]]));
    }
}

/// The reference reads 8-bit unsigned captures raw
/// (`np.frombuffer(_, "uint8")`), i.e. sample values 0..255 with no scaling
/// to the 16-bit range.
fn widen_u8(bytes: &[u8], out: &mut [f32]) {
    for (dst, byte) in out.iter_mut().zip(bytes.iter()) {
        *dst = f32::from(*byte);
    }
}

/// `.s8` is `int8 * 256` in the reference -- the same values ffmpeg's
/// `s8` -> `pcm_s16le` conversion produces.
fn widen_s8(bytes: &[u8], out: &mut [f32]) {
    for (dst, byte) in out.iter_mut().zip(bytes.iter()) {
        *dst = f32::from(i16::from(*byte as i8)) * 256.0;
    }
}

fn widen_f32(bytes: &[u8], out: &mut [f32]) {
    for (dst, word) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *dst = f32::from_le_bytes([word[0], word[1], word[2], word[3]]) * 32768.0;
    }
}

/// Unpack one 5-byte `.lds` group into four 10-bit samples.
fn unpack_lds_group(b: &[u8]) -> [f32; 4] {
    let tenbit = [
        ((u16::from(b[0]) << 2) | (u16::from(b[1]) >> 6)) as i32,
        (((u16::from(b[1]) & 0x3F) << 4) | (u16::from(b[2]) >> 4)) as i32,
        (((u16::from(b[2]) & 0x0F) << 6) | (u16::from(b[3]) >> 2)) as i32,
        (((u16::from(b[3]) & 0x03) << 8) | u16::from(b[4])) as i32,
    ];
    tenbit.map(|t| ((t - 512) << 6) as f32)
}

/// Unpack one 4-byte `.r30` group into three 10-bit samples.
fn unpack_r30_group(b: &[u8]) -> [f32; 3] {
    let word = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    [
        f32::from((word & 0x3FF) as i16),
        f32::from(((word >> 10) & 0x3FF) as i16),
        f32::from(((word >> 20) & 0x3FF) as i16),
    ]
}

/// Generic packed 10-bit source: `samples_per_group` samples per `group_bytes`
/// bytes. A `pending` buffer holds the tail of a partially consumed group so
/// seeks to non-group-aligned sample offsets stay byte-exact.
struct PackedSource {
    file: File,
    samples_per_group: usize,
    group_bytes: usize,
    unpack: fn(&[u8], &mut [f32]),
    pending: Vec<f32>,
}

impl PackedSource {
    fn new(file: File, samples_per_group: usize, group_bytes: usize, unpack: fn(&[u8], &mut [f32])) -> Self {
        Self {
            file,
            samples_per_group,
            group_bytes,
            unpack,
            pending: Vec::new(),
        }
    }

    fn read_raw(&mut self, out: &mut [f32]) -> Result<usize> {
        let groups = out.len() / self.samples_per_group;
        let mut buf = vec![0u8; groups * self.group_bytes];
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = self.file.read(&mut buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        let groups = filled / self.group_bytes;
        for g in 0..groups {
            (self.unpack)(&buf[g * self.group_bytes..(g + 1) * self.group_bytes], &mut out[g * self.samples_per_group..]);
        }
        Ok(groups * self.samples_per_group)
    }
}

impl SampleSource for PackedSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        let mut written = 0usize;
        // Serve any leftover samples from a non-aligned seek first.
        if !self.pending.is_empty() {
            let n = self.pending.len().min(out.len());
            out[..n].copy_from_slice(&self.pending[..n]);
            self.pending.drain(..n);
            written += n;
            if written == out.len() {
                return Ok(written);
            }
        }
        let got = self.read_raw(&mut out[written..])?;
        Ok(written + got)
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        self.pending.clear();
        let group = sample / self.samples_per_group as u64;
        let offset = (sample % self.samples_per_group as u64) as usize;
        let start = group
            .checked_mul(self.group_bytes as u64)
            .context("seek offset too large")?;
        self.file.seek(SeekFrom::Start(start))?;
        if offset != 0 {
            // Read the group and keep the tail so the next read continues
            // exactly where the seek landed.
            let mut buf = vec![0u8; self.group_bytes];
            let mut filled = 0usize;
            while filled < self.group_bytes {
                let n = self.file.read(&mut buf[filled..])?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            if filled == self.group_bytes {
                let mut samples = vec![0.0f32; self.samples_per_group];
                (self.unpack)(&buf, &mut samples);
                self.pending.extend_from_slice(&samples[offset..]);
            }
        }
        Ok(())
    }
}

/// Wraps a boxed [`SampleSource`], forwarding reads and seeks.
pub struct DecodeReader {
    pub(crate) source: Box<dyn SampleSource>,
    eof: bool,
    /// Cached `source.is_seekable()` (cheap in-file seek vs decoder restart).
    seekable: bool,
}

impl DecodeReader {
    pub fn new(source: Box<dyn SampleSource>) -> Self {
        let seekable = source.is_seekable();
        Self { source, eof: false, seekable }
    }

    /// Whether `seek_samples` is a cheap in-file seek (raw file backends).
    pub fn is_seekable(&self) -> bool {
        self.seekable
    }

    pub fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        if self.eof {
            return Ok(0);
        }
        match self.source.read(out) {
            Ok(n) => Ok(n),
            Err(e) => {
                tracing::error!("{e:#}");
                self.eof = true;
                Ok(0)
            }
        }
    }

    pub fn seek_samples(&mut self, sample: u64) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        if let Err(e) = self.source.seek_samples(sample) {
            tracing::error!("{e:#}");
            self.eof = true;
        }
        Ok(())
    }
}

/// `.ldf` input: an Ogg container holding the RF capture as a lossless mono
/// FLAC stream. ld-decode writes these with `-ar 40k` so FLAC accepts the
/// data, but each FLAC sample *is* one 40 MHz RF sample -- the declared rate
/// is just a container fiction. Ogg packets concatenate to a valid FLAC
/// bitstream (header packet, then one packet per frame), so we serve the
/// packet payloads to claxon as a plain byte stream.
struct LdfSource {
    path: String,
    /// Byte offset of the first Ogg page, from the container sniff (0 for the
    /// ordinary case; non-zero when the file has a leading tag/header).
    offset: u64,
    flac: FlacReader<PacketStream>,
    block: Vec<i32>,
    block_pos: usize,
    /// FLAC marker + metadata blocks, replayed before a seek's target page.
    meta: Vec<u8>,
    eof: bool,
}

/// Presents Ogg packet payloads as one continuous byte stream, dropping the
/// 9-byte Ogg-FLAC identification header (`0x7F "FLAC"` + version + header
/// packet count) that prefixes the first packet.
struct PacketStream {
    ogg: ogg::PacketReader<BufReader<File>>,
    current: Vec<u8>,
    pos: usize,
    skip: usize,
    /// FLAC metadata bytes replayed before the Ogg packets after a seek.
    prefix: Vec<u8>,
    prefix_pos: usize,
    /// After a seek: drop leading metadata packets until a FLAC frame starts.
    skip_to_audio: bool,
}

impl PacketStream {
    fn new(mut file: File, offset: u64) -> std::io::Result<Self> {
        if offset > 0 {
            file.seek(SeekFrom::Start(offset))?;
        }
        Ok(Self {
            ogg: ogg::PacketReader::new(BufReader::new(file)),
            current: Vec::new(),
            pos: 0,
            skip: 9,
            prefix: Vec::new(),
            prefix_pos: 0,
            skip_to_audio: false,
        })
    }

    /// Open a packet stream at the Ogg page boundary that `ogg::PacketReader`
    /// finds for sample `sample`, replaying `meta` (the FLAC stream marker and
    /// metadata blocks) before the pages so claxon can parse the stream.
    /// Returns `None` when `sample` is past the end of the stream.
    fn seek_to_page(path: &str, meta: &[u8], sample: u64) -> Result<Option<Self>> {
        let file = File::open(path).with_context(|| format!("reopening {path} for seek"))?;
        let mut ogg = ogg::PacketReader::new(BufReader::new(file));
        let found = ogg
            .seek_absgp(None, sample)
            .map_err(|e| anyhow::anyhow!("seeking {path}: {e}"))?;
        if !found {
            return Ok(None);
        }
        Ok(Some(Self {
            ogg,
            current: Vec::new(),
            pos: 0,
            skip: 0,
            prefix: meta.to_vec(),
            prefix_pos: 0,
            skip_to_audio: true,
        }))
    }
}

impl Read for PacketStream {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.prefix_pos < self.prefix.len() {
            let n = out.len().min(self.prefix.len() - self.prefix_pos);
            out[..n].copy_from_slice(&self.prefix[self.prefix_pos..self.prefix_pos + n]);
            self.prefix_pos += n;
            return Ok(n);
        }
        loop {
            if self.pos >= self.current.len() {
                match self.ogg.read_packet() {
                    Ok(Some(pkt)) => {
                        if self.skip_to_audio {
                            // A page-boundary seek can land on a FLAC metadata
                            // packet (e.g. the comment header before the first
                            // audio page); skip it until a frame sync appears.
                            let is_frame = pkt.data.len() >= 2
                                && pkt.data[0] == 0xFF
                                && (pkt.data[1] & 0xFE) == 0xF8;
                            if !is_frame {
                                self.current.clear();
                                self.pos = 0;
                                continue;
                            }
                            self.skip_to_audio = false;
                        }
                        self.current = pkt.data;
                        self.pos = 0;
                    }
                    Ok(None) => return Ok(0),
                    Err(e) => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::Other,
                            e.to_string(),
                        ))
                    }
                }
            }
            if self.skip > 0 {
                let take = self.skip.min(self.current.len() - self.pos);
                self.pos += take;
                self.skip -= take;
                if self.skip > 0 {
                    continue;
                }
            }
            if self.pos < self.current.len() {
                let n = out.len().min(self.current.len() - self.pos);
                out[..n].copy_from_slice(&self.current[self.pos..self.pos + n]);
                self.pos += n;
                return Ok(n);
            }
        }
    }
}

/// Read the FLAC stream marker and all metadata blocks (STREAMINFO, comment,
/// ...) from a fresh packet stream. A seek replays these bytes before the
/// packets from the target page, because the Ogg-FLAC metadata lives only in
/// the first pages of the file.
fn read_flac_metadata(ps: &mut PacketStream) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut marker = [0u8; 4];
    ps.read_exact(&mut marker)
        .context("reading .ldf FLAC marker")?;
    if &marker != b"fLaC" {
        bail!("unexpected .ldf FLAC marker {marker:02x?}");
    }
    out.extend_from_slice(&marker);
    loop {
        let mut header = [0u8; 4];
        ps.read_exact(&mut header)
            .context("reading .ldf FLAC metadata header")?;
        let last = header[0] & 0x80 != 0;
        let len = ((header[1] as usize) << 16) | ((header[2] as usize) << 8) | header[3] as usize;
        out.extend_from_slice(&header);
        let start = out.len();
        out.resize(start + len, 0);
        ps.read_exact(&mut out[start..])
            .context("reading .ldf FLAC metadata block")?;
        if last {
            break;
        }
    }
    Ok(out)
}

impl LdfSource {
    fn open(path: &str, file: File, offset: u64) -> Result<Self> {
        // Cache the FLAC metadata once: a page-boundary seek starts past the
        // pages that carry it on Ogg-FLAC, and claxon needs them to parse.
        let mut meta_stream = PacketStream::new(
            File::open(path).with_context(|| format!("opening {path}"))?,
            offset,
        )?;
        let meta = read_flac_metadata(&mut meta_stream)?;
        drop(meta_stream);
        let flac = FlacReader::new(PacketStream::new(file, offset)?)
            .context("opening .ldf FLAC stream")?;
        Ok(Self {
            path: path.to_string(),
            offset,
            flac,
            block: Vec::new(),
            block_pos: 0,
            meta,
            eof: false,
        })
    }

    /// Decode the next FLAC frame into `self.block`. Returns false at EOF.
    fn refill(&mut self) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        match self.flac.blocks().read_next_or_eof(std::mem::take(&mut self.block)) {
            Ok(Some(block)) => {
                self.block = block.into_buffer();
                self.block_pos = 0;
                Ok(true)
            }
            Ok(None) => {
                self.eof = true;
                Ok(false)
            }
            Err(e) => Err(anyhow::anyhow!("FLAC decode error: {e}")),
        }
    }

    /// Reopen at sample 0 with the ordinary sequential stream.
    fn reset_from_start(&mut self) -> Result<()> {
        let file = File::open(&self.path)
            .with_context(|| format!("reopening {} for seek", self.path))?;
        self.flac = FlacReader::new(PacketStream::new(file, self.offset)?)
            .context("reopening .ldf FLAC stream")?;
        self.block.clear();
        self.block_pos = 0;
        self.eof = false;
        Ok(())
    }

    /// Read and discard `sample` samples from the current stream position.
    fn discard_to(&mut self, sample: u64) -> Result<()> {
        let mut scratch = vec![0f32; 65536];
        let mut remaining = sample;
        while remaining > 0 {
            let want = remaining.min(scratch.len() as u64) as usize;
            let n = self.read(&mut scratch[..want])?;
            if n == 0 {
                break;
            }
            remaining -= n as u64;
        }
        Ok(())
    }
}

/// `.flac` input: a raw (non-Ogg) FLAC stream of the RF capture, decoded with
/// claxon exactly like the `.ldf` path (samples kept unscaled: the Python
/// reference resamples to s16, which for 16-bit RF captures preserves the
/// sample values).
struct RawFlacSource {
    path: String,
    /// Byte offset of the FLAC marker, from the container sniff (0 for ordinary
    /// `.flac` files; non-zero for a `.ldf` holding a shifted FLAC stream).
    offset: u64,
    flac: FlacReader<BufReader<File>>,
    block: Vec<i32>,
    block_pos: usize,
}

impl RawFlacSource {
    fn open(path: &str, mut file: File, offset: u64) -> Result<Self> {
        if offset > 0 {
            file.seek(SeekFrom::Start(offset))
                .with_context(|| format!("seeking {path}"))?;
        }
        let flac = FlacReader::new(BufReader::new(file)).context("opening .flac FLAC stream")?;
        Ok(Self {
            path: path.to_string(),
            offset,
            flac,
            block: Vec::new(),
            block_pos: 0,
        })
    }

    /// Decode the next FLAC frame into `self.block`. Returns false at EOF.
    fn refill(&mut self) -> Result<bool> {
        match self.flac.blocks().read_next_or_eof(std::mem::take(&mut self.block)) {
            Ok(Some(block)) => {
                self.block = block.into_buffer();
                self.block_pos = 0;
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(e) => Err(anyhow::anyhow!("FLAC decode error: {e}")),
        }
    }
}

/// Put the `ffmpeg` decode child below this process's priority.
///
/// The child only has to sustain the reader's ~137 MB/s of s16 and its decode
/// rate is ~234 MB/s (measured on the CLV capture: `-threads auto` 234,
/// `-threads 2` 231, `-threads 1` 123 MB/s against the 137 needed), so it has
/// headroom to lose the scheduling race and still keep the pipe full. That
/// matters because the demod pool is the binding constraint and everything it
/// loses to another runnable thread inflates `dcpu` directly: the `.flac` path
/// costs ~8 core-ms/field of demod inflation against s16, worth 9.6% FPS, and
/// the mechanism is visible in `LD_TIMING` (`dcpu` 80.6 -> 88.6, `asm`
/// 1.47 -> 1.58 — contention, not reader starvation).
///
/// Priority cannot change the decode's output: FLAC is lossless and ffmpeg's
/// sample values do not depend on when its threads run.
///
/// Unix uses `setpriority(PRIO_PROCESS, pid, 19)`; Windows
/// `SetPriorityClass(BELOW_NORMAL_PRIORITY_CLASS)`.
#[cfg(windows)]
fn demote_child_priority(child: &std::process::Child) {
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    use std::os::windows::io::AsRawHandle;
    extern "system" {
        fn SetPriorityClass(hprocess: *mut core::ffi::c_void, class: u32) -> i32;
    }
    // Best effort: a failure just leaves the child at normal priority.
    unsafe {
        SetPriorityClass(
            child.as_raw_handle() as *mut core::ffi::c_void,
            BELOW_NORMAL_PRIORITY_CLASS,
        );
    }
}

#[cfg(unix)]
fn demote_child_priority(child: &std::process::Child) {
    const PRIO_PROCESS: i32 = 0;
    const PRIO_LOWEST: i32 = 19;
    extern "C" {
        fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    }
    unsafe {
        setpriority(PRIO_PROCESS, child.id(), PRIO_LOWEST);
    }
}

/// `.flac`/`.ldf` input decoded by an `ffmpeg` child process (C-speed FLAC
/// decode, output as raw s16le mono on stdout — the same sample values the
/// Python reference gets from its PyAV s16 resampler). Falls back to claxon
/// (see `RawFlacSource`/`LdfSource`) if ffmpeg cannot be spawned. Forward
/// seeks read and discard the delta from the running child; backward seeks
/// restart the child at sample 0 and discard the exact sample count in the
/// reader: the 8.0 reference's LoadLDF delivers sample-exact positions for
/// both Ogg and bare FLAC, and ffmpeg's `-ss` rounds to microseconds.
struct FfmpegSource {
    path: String,
    child: std::process::Child,
    out: std::io::BufReader<std::process::ChildStdout>,
    out_bytes: Vec<u8>,
    out_pos: usize,
    /// Samples still to skip before the next sample `read` returns (the
    /// pending delta of a forward seek).
    discard: u64,
    /// Fed from stdin: forward-only, `seek_samples` can only skip ahead.
    from_stdin: bool,
    /// Absolute index of the next sample `read` returns.
    pos: u64,
}

impl FfmpegSource {
    /// Spawn `ffmpeg` decoding `path` from sample 0.
    fn spawn(path: &str) -> Result<Self> {
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.arg("-nostdin")
            .arg("-v")
            .arg("error")
            .arg("-i")
            .arg(path)
            .arg("-f")
            .arg("s16le")
            .arg("-ac")
            .arg("1")
            .arg("pipe:1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let mut child = cmd.spawn().context("spawning ffmpeg for .flac decode")?;
        demote_child_priority(&child);
        let stdout = child.stdout.take().context("ffmpeg stdout")?;
        Ok(Self {
            path: path.to_string(),
            child,
            out: std::io::BufReader::with_capacity(1 << 20, stdout),
            out_bytes: Vec::new(),
            out_pos: 0,
            discard: 0,
            from_stdin: false,
            pos: 0,
        })
    }

    /// Spawn `ffmpeg` decoding a FLAC / Ogg-FLAC stream arriving on our stdin.
    /// `head` is what was already consumed to probe the container; a pump
    /// thread replays it, then forwards the rest of stdin.
    fn spawn_stdin(head: Vec<u8>) -> Result<Self> {
        if std::env::var_os("LD_NO_FFMPEG").is_some() {
            bail!("LD_NO_FFMPEG is set");
        }
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.arg("-v")
            .arg("error")
            .arg("-i")
            .arg("pipe:0")
            .arg("-f")
            .arg("s16le")
            .arg("-ac")
            .arg("1")
            .arg("pipe:1")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let mut child = cmd.spawn().context("spawning ffmpeg for stdin decode")?;
        demote_child_priority(&child);
        let mut sink = child.stdin.take().context("ffmpeg stdin")?;
        std::thread::spawn(move || {
            if sink.write_all(&head).is_err() {
                return;
            }
            // Ends on stdin EOF or when ffmpeg exits; dropping `sink` then
            // closes ffmpeg's input.
            let _ = std::io::copy(&mut std::io::stdin().lock(), &mut sink);
        });
        let stdout = child.stdout.take().context("ffmpeg stdout")?;
        Ok(Self {
            path: "-".to_string(),
            child,
            out: std::io::BufReader::with_capacity(1 << 20, stdout),
            out_bytes: Vec::new(),
            out_pos: 0,
            discard: 0,
            from_stdin: true,
            pos: 0,
        })
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Pull the next raw s16 block from ffmpeg into `out_bytes`.
    fn refill(&mut self) -> std::io::Result<bool> {
        self.out_bytes.resize(1 << 20, 0);
        let mut got = 0usize;
        while got < self.out_bytes.len() {
            match self.out.read(&mut self.out_bytes[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        if std::env::var_os("LD_TRACE_SEEK").is_some() {
            ld_decode::teeprintln!("FFMPEG PIPE refill got={got}");
        }
        if got == 0 {
            // Drop the grown buffer: leaving it at `1 << 20` with `out_pos` at
            // a partial previous chunk would make a later read (e.g. after a
            // forward seek past EOF) hand out the zero fill as samples.
            self.out_bytes.clear();
            self.out_pos = 0;
            let _ = self.child.wait();
            return Ok(false);
        }
        self.out_bytes.truncate(got);
        self.out_pos = 0;
        Ok(true)
    }
}

impl SampleSource for FfmpegSource {
    fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        let mut written = 0usize;
        while written < out.len() {
            if self.out_pos >= self.out_bytes.len() && !self.refill()? {
                break;
            }
            if self.discard > 0 {
                let avail = (self.out_bytes.len() - self.out_pos) / 2;
                let skip = (avail as u64).min(self.discard) as usize;
                self.out_pos += skip * 2;
                self.discard -= skip as u64;
                continue;
            }
            let n = (out.len() - written).min((self.out_bytes.len() - self.out_pos) / 2);
            for i in 0..n {
                let lo = self.out_bytes[self.out_pos + i * 2];
                let hi = self.out_bytes[self.out_pos + i * 2 + 1];
                out[written + i] = f32::from(i16::from_le_bytes([lo, hi]));
            }
            written += n;
            self.out_pos += n * 2;
        }
        self.pos += written as u64;
        Ok(written)
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        if self.from_stdin && sample < self.pos {
            bail!(
                "stdin is not seekable: cannot go back to sample {sample} (already at {})",
                self.pos
            );
        }
        if sample >= self.pos {
            // Forward seeks (the lead-in one-second skips, `--start` moves to
            // a later position, window-cap jumps): decode and drop the delta
            // from the running child. Restarting it at sample 0 would re-read
            // everything before the current position on every jump.
            self.discard += sample - self.pos;
            self.pos = sample;
            return Ok(());
        }
        // Backward seek: restart from sample 0 and discard the exact count so
        // the landing sample is exact (ffmpeg's `-ss` rounds to microseconds).
        self.kill();
        *self = Self::spawn(&self.path)?;
        let mut scratch = vec![0f32; 65536];
        let mut remaining = sample;
        while remaining > 0 {
            let want = remaining.min(scratch.len() as u64) as usize;
            let n = self.read(&mut scratch[..want])?;
            if n == 0 {
                break;
            }
            remaining -= n as u64;
        }
        Ok(())
    }
}

impl Drop for FfmpegSource {
    fn drop(&mut self) {
        self.kill();
    }
}

impl SampleSource for RawFlacSource {
    fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        let mut written = 0usize;
        while written < out.len() {
            if self.block_pos >= self.block.len() && !self.refill()? {
                break;
            }
            let n = (out.len() - written).min(self.block.len() - self.block_pos);
            for i in 0..n {
                out[written + i] = self.block[self.block_pos + i] as f32;
            }
            written += n;
            self.block_pos += n;
        }
        Ok(written)
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        // Restart from sample 0 and discard to `sample`: this fallback reader
        // is a plain sequential FLAC stream (no Ogg granule index to seek on),
        // so there is no cheaper sample-exact seek here. The `.ldf` reader
        // uses Ogg page seeks instead (`LdfSource::seek_samples`).
        if std::env::var_os("LD_TRACE_SEEK").is_some() {
            ld_decode::teeprintln!("FLAC SEEK to {sample}");
        }
        let mut file = File::open(&self.path)
            .with_context(|| format!("reopening {} for seek", self.path))?;
        if self.offset > 0 {
            file.seek(SeekFrom::Start(self.offset))?;
        }
        self.flac = FlacReader::new(BufReader::new(file))
            .context("reopening .flac FLAC stream")?;
        self.block.clear();
        self.block_pos = 0;

        let mut scratch = vec![0f32; 65536];
        let mut remaining = sample;
        while remaining > 0 {
            let want = remaining.min(scratch.len() as u64) as usize;
            let n = self.read(&mut scratch[..want])?;
            if n == 0 {
                break;
            }
            remaining -= n as u64;
        }
        Ok(())
    }
}

impl SampleSource for LdfSource {
    fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        let mut written = 0usize;
        while written < out.len() {
            if self.block_pos >= self.block.len() && !self.refill()? {
                break;
            }
            let n = (out.len() - written).min(self.block.len() - self.block_pos);
            for i in 0..n {
                out[written + i] = self.block[self.block_pos + i] as f32;
            }
            written += n;
            self.block_pos += n;
        }
        Ok(written)
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        // Ogg-FLAC pages end on FLAC frame boundaries and carry a granule
        // position (the running sample count), so a seek can reopen the stream
        // at the page that reaches `sample` and discard only the samples left
        // inside that page. Restarting at sample 0 instead made every
        // one-second skip in a capture's lead-in re-read everything before it.
        if sample == 0 || self.offset != 0 {
            // `ogg::PacketReader::seek_absgp` seeks the file from byte 0, so a
            // shifted stream (rare) keeps the sequential restart.
            self.reset_from_start()?;
            self.discard_to(sample)?;
            return Ok(());
        }
        let Some(ps) = PacketStream::seek_to_page(&self.path, &self.meta, sample)? else {
            // Past the last Ogg granule: behave like skipping to the end.
            self.block.clear();
            self.block_pos = 0;
            self.eof = true;
            return Ok(());
        };
        let mut flac = FlacReader::new(ps).context("reopening .ldf FLAC stream")?;
        let mut block: Vec<i32> = Vec::new();
        let block_pos: usize;
        loop {
            match flac.blocks().read_next_or_eof(std::mem::take(&mut block)) {
                Ok(Some(b)) => {
                    let time = b.time();
                    let len = b.len() as u64;
                    let buf = b.into_buffer();
                    if time + len > sample {
                        if time > sample {
                            // The page started after the target (not expected
                            // with monotonic granules); use the exact restart.
                            self.reset_from_start()?;
                            self.discard_to(sample)?;
                            return Ok(());
                        }
                        block_pos = (sample - time) as usize;
                        block = buf;
                        break;
                    }
                }
                Ok(None) => {
                    self.block.clear();
                    self.block_pos = 0;
                    self.eof = true;
                    return Ok(());
                }
                Err(e) => return Err(anyhow::anyhow!("FLAC decode error: {e}")),
            }
        }
        self.flac = flac;
        self.block = block;
        self.block_pos = block_pos;
        self.eof = false;
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_container_detects_magic_at_offset_zero() {
        assert_eq!(find_container(b"OggS\x00\x02\0\0"), Some((Container::Ogg, 0)));
        assert_eq!(
            find_container(b"fLaC\x00\x00\x00\x22"),
            Some((Container::Flac, 0))
        );
    }

    #[test]
    fn find_container_tolerates_a_leading_tag() {
        let mut ogg = b"junk".to_vec();
        ogg.extend_from_slice(b"OggS");
        assert_eq!(find_container(&ogg), Some((Container::Ogg, 4)));

        let mut flac = b"ID3\x04\x00\x00".to_vec();
        flac.extend_from_slice(&[0u8; 64]);
        flac.extend_from_slice(b"fLaC");
        assert_eq!(find_container(&flac), Some((Container::Flac, 70)));
    }

    #[test]
    fn find_container_reports_nothing_for_other_data() {
        assert_eq!(find_container(b""), None);
        assert_eq!(find_container(&[0u8; 4096]), None);
        // Raw s16 RF samples: neither container.
        assert_eq!(find_container(&[0x11, 0x22, 0x33, 0x44, 0x55]), None);
    }

    #[test]
    fn unrecognised_names_the_container_it_sees() {
        let gz = unrecognised("x.ldf", &[0x1f, 0x8b, 0x08, 0x00], 1234);
        assert!(gz.contains("gzip"), "{gz}");
        assert!(gz.contains("1f 8b 08 00"), "{gz}");
        assert!(gz.contains("1234"), "{gz}");
        assert!(unrecognised("x.ldf", &[], 0).contains("empty"));
    }

    #[test]
    fn infers_raw_capture_extensions() {
        assert_eq!(infer_format("cap.s16").unwrap(), SampleFormat::S16Le);
        assert_eq!(infer_format("cap.raw").unwrap(), SampleFormat::S16Le);
        assert_eq!(infer_format("cap.r16").unwrap(), SampleFormat::U16Le);
        assert_eq!(infer_format("cap.u16").unwrap(), SampleFormat::U16Le);
        assert_eq!(infer_format("cap.rf").unwrap(), SampleFormat::F32Le);
        assert_eq!(infer_format("cap.lds").unwrap(), SampleFormat::Lds);
        assert_eq!(infer_format("cap.r30").unwrap(), SampleFormat::R30);
        assert_eq!(infer_format("cap.r8").unwrap(), SampleFormat::U8Le);
        assert_eq!(infer_format("cap.u8").unwrap(), SampleFormat::U8Le);
        assert_eq!(infer_format("cap.s8").unwrap(), SampleFormat::S8Le);
    }

    #[test]
    fn widens_u8_raw_and_s8_scaled() {
        let mut out = [0.0f32; 4];
        widen_u8(&[0, 1, 128, 255], &mut out);
        assert_eq!(out, [0.0, 1.0, 128.0, 255.0]);

        widen_s8(&[0x80, 0xff, 0x00, 0x7f], &mut out);
        assert_eq!(out, [-32768.0, -256.0, 0.0, 32512.0]);
    }
}

#[cfg(test)]
mod loader_tests {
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
            p.push(format!("reader_test_{name}_{}_{nanos}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    // 12 000 is a multiple of both packing groups (4 for .lds, 3 for .r30).
    const N: usize = 12_000;
    // Unaligned for both groups (mod 4 = 3, mod 3 = 1) with an odd length.
    const UNALIGNED_START: usize = 1_003;
    const UNALIGNED_LEN: usize = 5_537;

    fn u10_samples() -> Vec<u16> {
        (0..N).map(|i| ((i * 37 + 13) % 1024) as u16).collect()
    }

    fn s16_samples(u10: &[u16]) -> Vec<i16> {
        u10.iter()
            .map(|&u| ((i32::from(u) - 512) << 6) as i16)
            .collect()
    }

    fn pack_lds(u10: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(u10.len() / 4 * 5);
        for g in u10.chunks_exact(4) {
            out.push((g[0] >> 2) as u8);
            out.push((((g[0] & 0x03) << 6) | (g[1] >> 4)) as u8);
            out.push((((g[1] & 0x0F) << 4) | (g[2] >> 6)) as u8);
            out.push((((g[2] & 0x3F) << 2) | (g[3] >> 8)) as u8);
            out.push((g[3] & 0xFF) as u8);
        }
        out
    }

    fn pack_r30(u10: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(u10.len() / 3 * 4);
        for g in u10.chunks_exact(3) {
            let word =
                u32::from(g[0]) | (u32::from(g[1]) << 10) | (u32::from(g[2]) << 20);
            out.extend_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn read_n(source: &mut dyn SampleSource, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        let mut filled = 0usize;
        while filled < n {
            let got = source.read(&mut out[filled..]).unwrap();
            if got == 0 {
                break;
            }
            filled += got;
        }
        out.truncate(filled);
        out
    }

    fn check(ext: &str, payload: &[u8], expected: &[f32]) {
        let dir = TempDir::new(ext);
        let path = dir.0.join(format!("conv.{ext}"));
        std::fs::write(&path, payload).unwrap();
        let path_str = path.to_str().unwrap();
        let format = infer_format(path_str).unwrap();
        let mut input = open_input(path_str, format).unwrap();

        let full = read_n(input.source.as_mut(), expected.len());
        assert_eq!(
            full, expected,
            ".{ext} full read differs from what was written"
        );

        input.source.seek_samples(UNALIGNED_START as u64).unwrap();
        let part = read_n(input.source.as_mut(), UNALIGNED_LEN);
        assert_eq!(
            part,
            &expected[UNALIGNED_START..UNALIGNED_START + UNALIGNED_LEN],
            ".{ext} unaligned read differs from what was written"
        );
        drop(input);
    }

    #[test]
    fn raw_formats_roundtrip_including_unaligned_reads() {
        let u10 = u10_samples();
        let s16 = s16_samples(&u10);
        let expected_s16: Vec<f32> = s16.iter().map(|&v| f32::from(v)).collect();

        let s16_bytes: Vec<u8> = s16.iter().flat_map(|v| v.to_le_bytes()).collect();
        check("s16", &s16_bytes, &expected_s16);
        check("raw", &s16_bytes, &expected_s16);

        let u16s: Vec<u16> = s16
            .iter()
            .map(|&v| (i32::from(v) + 32768) as u16)
            .collect();
        let expected_u16: Vec<f32> = u16s.iter().map(|&v| f32::from(v)).collect();
        let u16_bytes: Vec<u8> = u16s.iter().flat_map(|v| v.to_le_bytes()).collect();
        check("u16", &u16_bytes, &expected_u16);

        let u8s: Vec<u8> = u10.iter().map(|&u| (u >> 2) as u8).collect();
        let expected_u8: Vec<f32> = u8s.iter().map(|&v| f32::from(v)).collect();
        check("u8", &u8s, &expected_u8);

        let rf: Vec<f32> = s16.iter().map(|&v| f32::from(v) / 32768.0).collect();
        let rf_bytes: Vec<u8> = rf.iter().flat_map(|v| v.to_le_bytes()).collect();
        check("rf", &rf_bytes, &expected_s16);

        check("lds", &pack_lds(&u10), &expected_s16);

        let expected_r30: Vec<f32> = u10.iter().map(|&u| f32::from(u)).collect();
        check("r30", &pack_r30(&u10), &expected_r30);
    }
}

/// No-op source used only for Send assertions in tests/prefetch wiring.
pub struct NullSource;

impl SampleSource for NullSource {
    fn read(&mut self, _out: &mut [f32]) -> anyhow::Result<usize> {
        Ok(0)
    }
    fn seek_samples(&mut self, _sample: u64) -> anyhow::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod sample_rate_tests {
    use super::*;

    /// `fLaC` + STREAMINFO header + a STREAMINFO body declaring `rate` Hz.
    fn header(prefix: &[u8], rate: u32) -> Vec<u8> {
        let mut v = prefix.to_vec();
        v.extend_from_slice(b"fLaC");
        v.extend_from_slice(&[0x80, 0, 0, 34]);
        let mut si = [0u8; 34];
        si[10] = (rate >> 12) as u8;
        si[11] = (rate >> 4) as u8;
        si[12] = ((rate & 0xf) << 4) as u8;
        v.extend_from_slice(&si);
        v
    }

    #[test]
    fn reads_rate_from_bare_flac() {
        assert_eq!(flac_sample_rate(&header(&[], 40_000)), Some(40_000));
    }

    #[test]
    fn reads_rate_behind_an_ogg_header() {
        let ogg = [b"OggS".as_slice(), &[0u8; 23], &[0x7f], b"FLAC", &[1, 0, 0, 2]].concat();
        assert_eq!(flac_sample_rate(&header(&ogg, 28_636)), Some(28_636));
    }

    #[test]
    fn rejects_garbage() {
        assert_eq!(flac_sample_rate(b"fLaC not a streaminfo block at all"), None);
        assert_eq!(flac_sample_rate(&[]), None);
    }
}
