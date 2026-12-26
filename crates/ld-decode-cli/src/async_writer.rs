//! Dedicated writer thread: `DecodeWriter` is fully self-contained state
//! (buffered output files, FPS counters), so per-field writes can run on their
//! own thread and overlap the decode's serial tail. Commands are consumed
//! strictly in FIFO order, so every byte written to the output files is
//! identical to the inline call sequence. Bounded channel: the writer applies
//! back-pressure instead of growing memory unboundedly; the close needs the
//! final metadata, so `close` carries it and `finish` reports errors that
//! happened on the thread.
//!
//! The per-field chroma-DG picture correction (a pair of full-field FFTs) is
//! independent across fields, so a small worker pool runs it ahead of the
//! ordered writer; results are still written strictly in field order.

use std::collections::VecDeque;
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::Result;

use ld_decode::{ChromaDgOutput, DecoderMetadata, LumaOutput, SpeculationRow, WriteableField};

use crate::writer::DecodeWriter;

enum Cmd {
    Write(Box<ld_decode::WriteableField>, Option<DecoderMetadata>),
    Speculation(Vec<SpeculationRow>),
    Close(Option<DecoderMetadata>, Vec<i8>, Option<String>),
}

struct DgJob {
    values: Arc<Vec<u16>>,
    dg: ChromaDgOutput,
    done: Sender<Vec<u16>>,
}

struct FieldItem {
    field: Box<WriteableField>,
    metadata: Option<DecoderMetadata>,
    pending: Option<Receiver<Vec<u16>>>,
}

enum Item {
    Field(FieldItem),
    Speculation(Vec<SpeculationRow>),
    Close(Option<DecoderMetadata>, Vec<i8>, Option<String>),
}

pub struct AsyncDecodeWriter {
    tx: Option<SyncSender<Cmd>>,
    handle: Option<JoinHandle<()>>,
    /// Fatal write error from the writer thread (broken pipe, full disk).
    /// Reported by `close` in place of the resulting channel disconnect.
    err: Arc<Mutex<Option<String>>>,
}

impl AsyncDecodeWriter {
    pub fn new(mut writer: DecodeWriter) -> Self {
        // Back-pressure bound: a handful of fields (~4.8MB luma each) is
        // enough to keep the writer busy without ballooning memory if the
        // decode ever outruns disk for a sustained stretch.
        const BOUND: usize = 4;
        let (tx, rx): (SyncSender<Cmd>, Receiver<Cmd>) = sync_channel(BOUND);
        let err = Arc::new(Mutex::new(None::<String>));
        let err_thread = Arc::clone(&err);
        let workers: usize = 2;
        let pool: Vec<Sender<DgJob>> = (0..workers)
            .map(|i| {
                let (job_tx, job_rx) = channel::<DgJob>();
                std::thread::Builder::new()
                    .name(format!("dg-worker{i}"))
                    .spawn(move || {
                        while let Ok(job) = job_rx.recv() {
                            let out = job.dg.apply(&job.values);
                            let _ = job.done.send(out);
                        }
                    })
                    .expect("failed to spawn chroma DG worker");
                job_tx
            })
            .collect();
        let handle = std::thread::Builder::new()
            .name("writer".into())
            .stack_size(4 * 1024 * 1024)
            .spawn(move || {
                let mut pending: VecDeque<Item> = VecDeque::new();
                let mut next_worker = 0usize;
                let cap = BOUND + pool.len();
                let mut push = |cmd: Cmd, pending: &mut VecDeque<Item>| match cmd {
                    Cmd::Write(mut field, metadata) => {
                        let mut pending_rx = None;
                        if let (Some(dg), LumaOutput::Encoded(values)) =
                            (field.chroma_dg_output, field.luma())
                        {
                            if !pool.is_empty() {
                                let (done_tx, done_rx) = channel::<Vec<u16>>();
                                let job = DgJob {
                                    values: Arc::clone(values),
                                    dg,
                                    done: done_tx,
                                };
                                let w = next_worker % pool.len();
                                next_worker += 1;
                                let _ = pool[w].send(job);
                                field.chroma_dg_output = None;
                                pending_rx = Some(done_rx);
                            }
                        }
                        pending.push_back(Item::Field(FieldItem {
                            field,
                            metadata,
                            pending: pending_rx,
                        }));
                    }
                    Cmd::Speculation(rows) => pending.push_back(Item::Speculation(rows)),
                    Cmd::Close(metadata, efm_tail, capture_notes) => {
                        pending.push_back(Item::Close(metadata, efm_tail, capture_notes));
                    }
                };
                let mut disconnected = false;
                loop {
                    while pending.len() < cap {
                        match rx.try_recv() {
                            Ok(cmd) => push(cmd, &mut pending),
                            Err(TryRecvError::Empty) => break,
                            Err(TryRecvError::Disconnected) => {
                                disconnected = true;
                                break;
                            }
                        }
                    }
                    // Write every ready item at the head, in order.
                    loop {
                        let ready = match pending.front_mut() {
                            None => break,
                            Some(Item::Speculation(_)) | Some(Item::Close(..)) => true,
                            Some(Item::Field(item)) => {
                                if let Some(res_rx) = &item.pending {
                                    match res_rx.try_recv() {
                                        Ok(values) => {
                                            item.field.luma =
                                                LumaOutput::Encoded(Arc::new(values));
                                            item.pending = None;
                                            true
                                        }
                                        Err(TryRecvError::Empty) => false,
                                        Err(TryRecvError::Disconnected) => {
                                            item.pending = None;
                                            true
                                        }
                                    }
                                } else {
                                    true
                                }
                            }
                        };
                        if !ready {
                            break;
                        }
                        match pending.pop_front().unwrap() {
                            Item::Speculation(rows) => writer.write_speculation(&rows),
                            Item::Close(metadata, efm_tail, capture_notes) => {
                                if let Err(e) =
                                    writer.close(metadata, &efm_tail, capture_notes)
                                {
                                    tracing::error!("writer close: {e:#}");
                                }
                                return;
                            }
                            Item::Field(item) => {
                                if let Err(e) =
                                    writer.write_writeable(&item.field, item.metadata.as_ref())
                                {
                                    // Stop consuming: whatever broke the output
                                    // (closed pipe, full disk) will break every
                                    // later field too, so let the decode abort
                                    // instead of running on with no output.
                                    tracing::error!("writer thread: {e:#}");
                                    *err_thread.lock().unwrap() = Some(format!("{e:#}"));
                                    return;
                                }
                            }
                        }
                    }
                    match pending.front_mut() {
                        None => {
                            if disconnected {
                                break;
                            }
                            match rx.recv() {
                                Ok(cmd) => push(cmd, &mut pending),
                                Err(_) => break,
                            }
                        }
                        Some(Item::Field(item)) if item.pending.is_some() => {
                            // The next field must be written before any later
                            // one; wait for its correction to finish.
                            let res_rx = item.pending.take().unwrap();
                            if let Ok(values) = res_rx.recv() {
                                item.field.luma = LumaOutput::Encoded(Arc::new(values));
                            }
                        }
                        Some(_) => {
                            // A non-field item at the head is always ready and
                            // was handled above.
                        }
                    }
                }
            })
            .expect("failed to spawn writer thread");
        Self {
            tx: Some(tx),
            handle: Some(handle),
            err,
        }
    }

    /// Send one command; prefer the writer's own error (broken pipe, disk
    /// full) over the channel disconnect it caused.
    fn send(&self, cmd: Cmd) -> Result<()> {
        let sent = self
            .tx
            .as_ref()
            .expect("writer thread already joined")
            .send(cmd);
        if let Err(e) = sent {
            if let Some(msg) = self.err.lock().unwrap().clone() {
                anyhow::bail!("writer: {msg}");
            }
            anyhow::bail!("writer thread gone: {e}");
        }
        Ok(())
    }

    /// Queue `speculation_log` rows; FIFO ahead of the fields decoded after
    /// they were logged, like the reference's output lane.
    #[inline]
    pub fn write_speculation(&self, rows: Vec<SpeculationRow>) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        self.send(Cmd::Speculation(rows))
    }

    #[inline]
    pub fn write_writeable(
        &self,
        field: ld_decode::WriteableField,
        metadata: Option<&DecoderMetadata>,
    ) -> Result<()> {
        // The metadata snapshot is small; clone it so each queued field keeps
        // exactly the value the inline path would have used.
        self.send(Cmd::Write(Box::new(field), metadata.cloned()))
    }

    /// Queue the close (flush outputs and database) and wait for the thread.
    pub fn close(
        &mut self,
        metadata: Option<DecoderMetadata>,
        efm_tail: Vec<i8>,
        capture_notes: Option<String>,
    ) -> Result<()> {
        if let Some(tx) = self.tx.take() {
            if let Err(e) = tx.send(Cmd::Close(metadata, efm_tail, capture_notes)) {
                // The thread stopped on its own (a write error leaves the
                // loop): surface that error, not the channel disconnect.
                if let Some(msg) = self.err.lock().unwrap().clone() {
                    anyhow::bail!("writer: {msg}");
                }
                anyhow::bail!("writer thread gone: {e}");
            }
        }
        if let Some(handle) = self.handle.take() {
            handle.join().expect("writer thread panicked");
        }
        Ok(())
    }
}
