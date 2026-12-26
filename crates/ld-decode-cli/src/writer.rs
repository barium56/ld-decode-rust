//! Output writer: the `.tbc` picture, `.pcm` audio, `.efm` T-values, `.prefm`
//! waveform and the SQLite `.tbc.db` metadata, or the CVBS outputs
//! (`.cvbs`, `.meta`, `_audio_0.wav`, `.efm` + extension `.meta` sidecars).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use ld_decode::{CvbsSummary, CvbsWriter, DecoderMetadata, LumaOutput, SpeculationRow, WriteableField};
use rusqlite::{params, Connection};

use crate::async_db::AsyncDbWriter;
use crate::ldf_out::LdfWriter;

struct TbcOutputs {
    /// The picture stream. Boxed so the CLI can point it at stdout (`outfile
    /// == "-"`) instead of a `.tbc` file without a second code path.
    outfile_video: BufWriter<Box<dyn Write + Send>>,
    outfile_audio: Option<BufWriter<File>>,
    outfile_efm: Option<BufWriter<File>>,
    /// Scratch for the i8->u8 EFM byte conversion (reused across fields).
    efm_bytes: Vec<u8>,
    /// SQLite metadata sidecar (`<out>.tbc.db`), written per field on a
    /// background thread (the db is derived data, off the critical path).
    db: Option<AsyncDbWriter>,
}

struct CvbsOutputs {
    writer: CvbsWriter,
}

enum WriterMode {
    Tbc(TbcOutputs),
    Cvbs(CvbsOutputs),
}

pub struct DecodeWriter {
    mode: WriterMode,
    /// Debug dump of the EFM samples fed to the PLL (mirrors ld-decode's
    /// --preEFM `.prefm` output), or LD_DUMP_PREFM.
    outfile_pre_efm: Option<BufWriter<File>>,
    field_count: usize,
    start_time: Instant,
    first_field_write: Option<Instant>,
    last_field_write: Option<Instant>,
    /// Deferred EFM demodulator (runs on the writer thread in field order).
    efm_processor: Option<ld_decode::EfmProcessor>,
    /// `--RF_TBC` `.tbc.ldf` encoder (both output modes).
    rftbc: Option<LdfWriter>,
    /// `--AC3` `.ac3sym` sidecar (both output modes).
    ac3sym: Option<BufWriter<File>>,
}

impl DecodeWriter {
    pub fn new(
        luma: Box<dyn Write + Send>,
        audio: Option<File>,
        efm: Option<File>,
        pre_efm: Option<File>,
        db: Option<AsyncDbWriter>,
    ) -> Result<Self> {
        // 8MB OS-bypass buffers: each field's luma/audio/efm payload is
        // written as one or two large sequential writes; without buffering
        // every field pays several unbuffered file writes (~1-2ms on HDD,
        // measurable on the serial tail).
        const WBUF: usize = 8 * 1024 * 1024;
        Ok(Self {
            mode: WriterMode::Tbc(TbcOutputs {
                outfile_video: BufWriter::with_capacity(WBUF, luma),
                outfile_audio: audio.map(|f| BufWriter::with_capacity(WBUF / 4, f)),
                outfile_efm: efm.map(|f| BufWriter::with_capacity(WBUF / 4, f)),
                efm_bytes: Vec::new(),
                db,
            }),
            outfile_pre_efm: pre_efm.map(|f| BufWriter::with_capacity(WBUF / 4, f)),
            field_count: 0,
            start_time: Instant::now(),
            first_field_write: None,
            last_field_write: None,
            efm_processor: None,
            rftbc: None,
            ac3sym: None,
        })
    }

    pub fn new_cvbs(writer: CvbsWriter, pre_efm: Option<File>) -> Result<Self> {
        Ok(Self {
            mode: WriterMode::Cvbs(CvbsOutputs { writer }),
            outfile_pre_efm: pre_efm.map(|f| BufWriter::with_capacity(2 * 1024 * 1024, f)),
            field_count: 0,
            start_time: Instant::now(),
            first_field_write: None,
            last_field_write: None,
            efm_processor: None,
            rftbc: None,
            ac3sym: None,
        })
    }

    pub fn with_efm_processor(mut self, processor: Option<ld_decode::EfmProcessor>) -> Self {
        self.efm_processor = processor;
        self
    }

    pub fn with_ldf_outputs(
        mut self,
        rftbc: Option<LdfWriter>,
        ac3sym: Option<BufWriter<File>>,
    ) -> Self {
        self.rftbc = rftbc;
        self.ac3sym = ac3sym;
        self
    }

    /// Queue `speculation_log` rows logged while decoding the current field
    /// (8.0 inserts them through the output lane, ahead of the field rows).
    /// CVBS output has no `.tbc.db`, so the rows are dropped.
    pub fn write_speculation(&self, rows: &[SpeculationRow]) {
        if let WriterMode::Tbc(t) = &self.mode {
            if let Some(db) = t.db.as_ref() {
                for row in rows {
                    db.write_speculation(row);
                }
            }
        }
    }

    pub fn write_writeable(
        &mut self,
        field: &WriteableField,
        metadata: Option<&DecoderMetadata>,
    ) -> Result<()> {
        // field_id for the database is the 0-based index of this field among
        // those written (the reference's `fields_written`, pre-increment).
        let field_id = self.field_count;
        let tbc = matches!(self.mode, WriterMode::Tbc(_));
        let mut computed_efm: Option<Vec<i8>> = None;
        let mut corrected: Option<Vec<u16>> = None;
        if tbc {
            if let (Some(dg), LumaOutput::Encoded(values)) = (field.chroma_dg_output, field.luma())
            {
                if let Some(ep) = self.efm_processor.as_mut() {
                    // The EFM demodulator and the chroma-DG correction are
                    // independent; run them concurrently and join before any
                    // output is written.
                    let (efm, corr) = std::thread::scope(|sc| {
                        let h = sc.spawn(move || dg.apply(values));
                        let efm = ep.process(&field.efm_raw);
                        (efm, h.join().expect("chroma DG thread panicked"))
                    });
                    computed_efm = Some(efm);
                    corrected = Some(corr);
                } else {
                    corrected = Some(dg.apply(values));
                }
            } else if let Some(ep) = self.efm_processor.as_mut() {
                computed_efm = Some(ep.process(&field.efm_raw));
            }
        } else if let Some(ep) = self.efm_processor.as_mut() {
            computed_efm = Some(ep.process(&field.efm_raw));
        }
        let deferred_info = computed_efm.as_ref().map(|efm| {
            let mut info = field.info.clone();
            info.audio_samples = field.audio.len() / 2;
            info.efm_t_values = efm.len();
            info
        });
        let info = deferred_info.as_ref().unwrap_or(&field.info);
        let efm_slice: &[i8] = computed_efm.as_deref().unwrap_or(&field.efm);
        match &mut self.mode {
            WriterMode::Tbc(t) => {
                if let (Some(db), Some(metadata)) = (&t.db, metadata) {
                    db.write_field(info, metadata, field_id);
                }

                if let Some(corr) = corrected.as_deref() {
                    write_u16_le(&mut t.outfile_video, corr)?;
                } else {
                    match field.luma() {
                        LumaOutput::Encoded(values) => {
                            write_u16_le(&mut t.outfile_video, values)?;
                        }
                        LumaOutput::Raw(values) => {
                            write_f32_slice(&mut t.outfile_video, values)?;
                        }
                    }
                }

                if let Some(audio_file) = t.outfile_audio.as_mut() {
                    if !field.audio.is_empty() {
                        write_i32_as_i16_slice(audio_file, &field.audio)?;
                    }
                }
                if let Some(efm_file) = t.outfile_efm.as_mut() {
                    if !efm_slice.is_empty() {
                        // Reuse the scratch buffer across fields (saves a ~15KB
                        // alloc+copy per field on the serial write path).
                        t.efm_bytes.clear();
                        t.efm_bytes.reserve(efm_slice.len());
                        for v in efm_slice {
                            t.efm_bytes.push(*v as u8);
                        }
                        efm_file.write_all(&t.efm_bytes)?;
                    }
                }
            }
            WriterMode::Cvbs(c) => {
                let cvbs = field
                    .cvbs
                    .as_ref()
                    .context("CVBS writer received a field without CVBS data")?;
                c.writer
                    .push_field(info, cvbs.clone(), efm_slice, &field.audio)?;
            }
        }
        if let Some(rftbc) = self.rftbc.as_mut() {
            rftbc.write_samples(&field.rf_tbc)?;
        }
        if let Some(ac3sym) = self.ac3sym.as_mut() {
            if !field.ac3_symbols.is_empty() {
                ac3sym.write_all(&field.ac3_symbols)?;
            }
        }
        if let Some(pre_efm_file) = self.outfile_pre_efm.as_mut() {
            if !field.efm_raw.is_empty() {
                write_i16_slice(pre_efm_file, &field.efm_raw)?;
            }
        }

        let now = Instant::now();
        let start = self.first_field_write.get_or_insert(now);
        self.last_field_write = Some(now);
        self.field_count += 1;

        const LOG_INTERVAL: usize = 500;
        let field_num = self.field_count;
        if field_num.is_multiple_of(LOG_INTERVAL) {
            let elapsed = now.duration_since(*start).as_secs_f64();
            let fps = if elapsed > 0.0 {
                field_num as f64 / (elapsed * 2.0)
            } else {
                0.0
            };
            tracing::info!("Decoded {} fields so far in {:.3}s ({:.2} FPS)", field_num, elapsed, fps);
        }
        Ok(())
    }

    pub fn close(
        &mut self,
        metadata: Option<DecoderMetadata>,
        efm_tail: &[i8],
        capture_notes: Option<String>,
    ) -> Result<()> {
        let owned_tail: Vec<i8>;
        let efm_tail: &[i8] = if let Some(p) = self.efm_processor.as_mut() {
            owned_tail = p.flush();
            &owned_tail
        } else {
            efm_tail
        };
        match &mut self.mode {
            WriterMode::Tbc(t) => {
                // Reference `_close_outputs`: the timing demodulator's pending tail lands
                // in `.efm` after the last field's bytes (and outside `efmTValues`).
                if let Some(efm_file) = t.outfile_efm.as_mut() {
                    if !efm_tail.is_empty() {
                        t.efm_bytes.clear();
                        t.efm_bytes.reserve(efm_tail.len());
                        for v in efm_tail {
                            t.efm_bytes.push(*v as u8);
                        }
                        efm_file.write_all(&t.efm_bytes)?;
                    }
                }
                // Flush the buffered writers before the process drops them.
                t.outfile_video.flush()?;
                if let Some(a) = t.outfile_audio.as_mut() {
                    a.flush()?;
                }
                if let Some(e) = t.outfile_efm.as_mut() {
                    e.flush()?;
                }
                // Final capture-row refresh + drain/join the background .tbc.db worker.
                if let Some(db) = t.db.as_mut() {
                    if let Some(m) = metadata.as_ref() {
                        db.finalize_capture(m);
                    }
                    db.finish()?;
                }
            }
            WriterMode::Cvbs(c) => {
                // CVBS output has no EFM tail (the extension format is
                // frame-indexed) and no `.tbc.db`.
                let summary = c.writer.close(capture_notes)?;
                write_cvbs_sidecars(
                    &c.writer.out_base().to_string_lossy().into_owned(),
                    &summary,
                )?;
            }
        }
        if let Some(mut w) = self.rftbc.take() {
            w.finish();
        }
        if let Some(mut a) = self.ac3sym.take() {
            a.flush()?;
        }
        if let Some(pe) = self.outfile_pre_efm.as_mut() {
            pe.flush()?;
        }
        let field_count = self.field_count;
        let elapsed = match (self.first_field_write, self.last_field_write) {
            (Some(first), Some(last)) => last.duration_since(first).as_secs_f64(),
            _ => 0.0,
        };
        let fps = if elapsed > 0.0 {
            field_count as f64 / (elapsed * 2.0)
        } else {
            0.0
        };
        tracing::info!(
            "Decode finished: {} fields in {:.3}s ({:.2} FPS)",
            field_count,
            elapsed,
            fps
        );
        if field_count > 0 {
            let now = Instant::now();
            let timeused = now.duration_since(self.start_time).as_secs_f64();
            let post_setup_start = self.first_field_write.unwrap_or(self.start_time);
            let timeused2 = now.duration_since(post_setup_start).as_secs_f64();
            let frames = field_count / 2;
            let post_fps = if timeused2 > 0.0 {
                frames as f64 / timeused2
            } else {
                0.0
            };
            tracing::info!(
                "Took {:.2} seconds to decode {} frames ({:.2} FPS post-setup)",
                timeused,
                frames,
                post_fps
            );
        }

        Ok(())
    }
}

fn write_u16_le(file: &mut dyn Write, values: &[u16]) -> Result<()> {
    // One write per field, not per sample: a per-element write_all is a
    // syscall per pixel and dominates the whole decode.
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    file.write_all(&bytes)?;
    Ok(())
}

fn write_f32_slice(file: &mut dyn Write, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    file.write_all(&bytes)?;
    Ok(())
}

fn write_i16_slice(file: &mut dyn Write, values: &[i16]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    file.write_all(&bytes)?;
    Ok(())
}

/// The legacy `.pcm` carries the low 16 bits of each audio value (the 16-bit
/// decode path stores exact int16 values widened to int32).
fn write_i32_as_i16_slice(file: &mut dyn Write, values: &[i32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for v in values {
        bytes.extend_from_slice(&(*v as i16).to_le_bytes());
    }
    file.write_all(&bytes)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// CVBS SQLite sidecars (`.meta`, `.dropouts.meta`, `.efm.meta`)
// ---------------------------------------------------------------------------

const CVBS_META_SCHEMA: &str = r#"
PRAGMA user_version = 11;

CREATE TABLE cvbs_file (
    cvbs_file_id                INTEGER PRIMARY KEY,
    preset                      TEXT    NOT NULL
        CHECK (preset IN ('NTSC', 'PAL', 'PAL_M')),
    sample_encoding_preset      TEXT    NOT NULL
        CHECK (sample_encoding_preset IN ('CVBS_U10_4FSC', 'CVBS_U16_4FSC', 'RAW_S16_28M', 'RAW_S16_40M', 'CVBS_TPG21_4FSC', 'CVBS_S16_4FSC')),
    signal_state_preset         TEXT    NOT NULL
        CHECK (signal_state_preset IN (
            'STANDARD_STABLE_LOCKED',
            'STANDARD_STABLE_UNLOCKED',
            'STANDARD_RAW',
            'NONSTANDARD_STABLE_LOCKED',
            'NONSTANDARD_STABLE_UNLOCKED',
            'NONSTANDARD_RAW'
        )),
    sequence_continuous         BOOLEAN,
    signal_type                 TEXT    NOT NULL
        CHECK (signal_type IN ('composite', 'yc')),
    decoder                     TEXT    NOT NULL,
    git_branch                  TEXT,
    git_commit                  TEXT,
    number_of_sequential_frames INTEGER
        CHECK (number_of_sequential_frames IS NULL OR number_of_sequential_frames >= 1),
    black_level                 INTEGER,
    has_nonstandard_values      BOOLEAN,
    capture_notes               TEXT
);

CREATE TABLE audio_channel_pair (
    channel_pair                INTEGER PRIMARY KEY
        CHECK (channel_pair BETWEEN 0 AND 7),
    description                 TEXT
);
"#;

const DROPOUTS_META_SCHEMA: &str = r#"
            PRAGMA user_version = 5;
            CREATE TABLE dropout_run (
                cvbs_file_id    INTEGER NOT NULL,
                frame_id        INTEGER NOT NULL CHECK (frame_id >= 0),
                sample_start    INTEGER NOT NULL CHECK (sample_start >= 0),
                sample_count    INTEGER NOT NULL CHECK (sample_count > 0),
                severity        INTEGER NOT NULL
                    CHECK (severity >= 0 AND severity <= 100),
                PRIMARY KEY (cvbs_file_id, frame_id, sample_start)
            );
            CREATE INDEX idx_dropout_run_frame
                ON dropout_run (cvbs_file_id, frame_id);
        "#;

const EFM_META_SCHEMA: &str = r#"
            PRAGMA user_version = 1;
            CREATE TABLE efm_frame (
                cvbs_file_id    INTEGER NOT NULL,
                frame_id        INTEGER NOT NULL CHECK (frame_id >= 0),
                t_value_offset  INTEGER NOT NULL CHECK (t_value_offset >= 0),
                t_value_count   INTEGER NOT NULL CHECK (t_value_count >= 0),
                PRIMARY KEY (cvbs_file_id, frame_id)
            );
            CREATE INDEX idx_efm_frame_frame
                ON efm_frame (cvbs_file_id, frame_id);
        "#;

fn open_sidecar(path: &str) -> Result<Connection> {
    if Path::new(path).exists() {
        std::fs::remove_file(path).with_context(|| format!("removing {path}"))?;
    }
    let con = Connection::open(path).with_context(|| format!("opening {path}"))?;
    con.execute_batch(
        "PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA locking_mode = EXCLUSIVE; PRAGMA temp_store = MEMORY;",
    )?;
    Ok(con)
}

/// Write the three CVBS SQLite sidecars. Like the reference (`executescript`,
/// then the inserts, then one `commit()`), the schema runs in autocommit and
/// every row insert of a sidecar goes into one transaction. Per-row autocommit
/// inserts let large tables (`.dropouts.meta`) dirty the header page many
/// times, which changes the file change counter and breaks byte parity with
/// the reference database.
fn write_cvbs_sidecars(base: &str, s: &CvbsSummary) -> Result<()> {
    let meta_path = format!("{base}.meta");
    let mut con = open_sidecar(&meta_path)?;
    con.execute_batch(CVBS_META_SCHEMA)?;
    let frames: Option<i64> = if s.frames_written > 0 {
        Some(s.frames_written as i64)
    } else {
        None
    };
    let tx = con.transaction()?;
    tx.execute(
        "INSERT INTO cvbs_file (
               preset, sample_encoding_preset, signal_state_preset,
               sequence_continuous, signal_type, decoder, git_branch,
               git_commit, number_of_sequential_frames, black_level,
               has_nonstandard_values, capture_notes
           ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        params![
            s.preset,
            s.sample_encoding,
            s.signal_state,
            s.sequence_continuous,
            "composite",
            "ld-decode",
            s.git_branch.as_deref(),
            s.git_commit.as_deref(),
            frames,
            s.black_level,
            s.has_nonstandard_values,
            s.capture_notes.as_deref()
        ],
    )?;
    if s.audio_present {
        tx.execute(
            "INSERT INTO audio_channel_pair (channel_pair, description) VALUES (0, ?1)",
            params!["Analogue stereo"],
        )?;
    }
    tx.commit()?;
    con.close().ok();

    if !s.dropout_rows.is_empty() {
        let path = format!("{base}.dropouts.meta");
        let mut con = open_sidecar(&path)?;
        con.execute_batch(DROPOUTS_META_SCHEMA)?;
        let tx = con.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO dropout_run (cvbs_file_id, frame_id, sample_start, sample_count, severity) VALUES (1, ?1, ?2, ?3, ?4)",
            )?;
            for &(frame_id, start, count, sev) in &s.dropout_rows {
                stmt.execute(params![frame_id, start, count, sev])?;
            }
        }
        tx.commit()?;
        con.close().ok();
    }

    if s.efm_written {
        let path = format!("{base}.efm.meta");
        let mut con = open_sidecar(&path)?;
        con.execute_batch(EFM_META_SCHEMA)?;
        let tx = con.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO efm_frame (cvbs_file_id, frame_id, t_value_offset, t_value_count) VALUES (1, ?1, ?2, ?3)",
            )?;
            for &(frame_id, offset, count) in &s.efm_index {
                stmt.execute(params![frame_id, offset, count])?;
            }
        }
        tx.commit()?;
        con.close().ok();
    }
    Ok(())
}
