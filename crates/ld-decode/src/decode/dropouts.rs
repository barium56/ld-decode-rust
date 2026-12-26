//! Dropout detection (port of `Field.dropout_detect` and friends from the
//! Python ld-decode). Dropouts are located on the RF highpass signal (large
//! excursions), cross-checked against absurd fluctuations of the demodulated
//! video, and reported in TBC picture coordinates.

use crate::decode::field::{Field, STATE_EQPL1, STATE_EQPL2, STATE_HSYNC, STATE_VSYNC};
use rayon::prelude::*;

fn inrange(a: f64, mi: f64, ma: f64) -> bool {
    a >= mi && a <= ma
}

/// Exact port of numba's `np.std` on a float32 array (`array_var_impl` in
/// numba's arraymath): mean accumulated in f32 (serial), then a float64
/// accumulator over f32 squared deviations. Any other accumulation differs in
/// the last ulp and can flip dropout boundary samples.
pub(crate) fn std_f32_slice(values: &[f32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let len = values.len() as f32;
    let mean = values.iter().fold(0.0f32, |acc, &v| acc + v) / len;
    let ssd = values.iter().fold(0.0f64, |acc, &v| {
        let d = v - mean; // f32
        let sq = d * d; // f32, matching numba's val*conj(val) in f32
        acc + sq as f64
    });
    (ssd / values.len() as f64).sqrt()
}

fn std_f32(values: &[f32]) -> f64 {
    std_f32_slice(values)
}

/// Port of `dropout_detect_demod`: a per-sample error map over the demodulated
/// window (8.0 `dropout_flags`).
fn dropout_detect_demod(field: &Field) -> Vec<bool> {
    let sub = std::env::var_os("LD_SUBTIME2").is_some();
    let s0 = std::time::Instant::now();
    let spec = &field.spec;
    let rfhpf = &field.data.rfhpf;
    let n = rfhpf.len();
    let rfstd = field
        .dropout_rf_std
        .unwrap_or_else(|| std_f32(rfhpf));
    let rf_lo = (-rfstd * 3.0) as f32;
    let rf_hi = (rfstd * 3.0) as f32;
    let rot_delay = spec.delays.video_rot.max(0) as usize;

    let iretohz = |ire: f64| field.levels.iretohz(ire);
    let pal = spec.sys.pal;
    let normal_min = iretohz(if pal { -70.0 } else { -50.0 });
    let normal_max = iretohz(if pal { 150.0 } else { 160.0 });
    let normal_min_05 = iretohz(-30.0);
    let normal_max_05 = iretohz(115.0);
    let hsync_len = field.lt.hsync.1 as i64;
    let vsync_ire = spec.sys.vsync_ire;
    let sync_min = iretohz(vsync_ire - if pal { 60.0 } else { 35.0 });
    let sync_min_05 = iretohz(vsync_ire - 10.0);
    let vsync_lines = field.get_vsync_lines();
    let demod = &field.data.video.demod;
    let demod_05 = &field.data.video.demod_05;
    let demod_raw = &field.data.video.demod_raw;
    let pilot: &[f32] = if pal { &field.data.video.demod_pilot } else { &[] };
    let absurd_hz = spec.freq_hz_half * 0.75;

    // Sync regions, in linelocs order (equivalent to argsort of starts).
    let mut ranges: Vec<(i64, i64)> = Vec::new();
    for line in 1..field.linelocs.len() {
        let start = field.linelocs[line] as i64;
        let end = if vsync_lines.contains(&line) {
            field.linelocs[line + 1] as i64
        } else {
            start + hsync_len
        };
        ranges.push((start, end));
    }
    ranges.sort_by_key(|r| r.0);
    let keep_start = field.linelocs.get(field.lineoffset + 1).copied().unwrap_or(0.0) as i64;
    let keep_end = field
        .linelocs
        .get(field.lineoffset + field.linecount.unwrap_or(0) + 1)
        .copied()
        .unwrap_or(n as f64) as i64;
    let lo = keep_start.max(0).min(n as i64) as usize;
    let hi = keep_end.max(lo as i64).min(n as i64) as usize;

    let mut iserr = vec![false; n];
    // Each sample's test only needs the sync range active at that sample, so
    // split the range into chunks and seed each chunk's cursor by advancing to
    // the first range whose end is past the chunk start (identical to the
    // serial cursor state at that position).
    let rf_lo64 = f64::from(rf_lo);
    let rf_hi64 = f64::from(rf_hi);
    iserr[lo..hi]
        .par_chunks_mut(1 << 15)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let base = lo + ci * (1 << 15);
            let mut ri = 0usize;
            while ri < ranges.len() && ranges[ri].1 <= base as i64 {
                ri += 1;
            }
            let eval = |i: usize, ri: &mut usize| -> bool {
                let ii = i as i64;
                let d = f64::from(demod[i]);
                let d5 = f64::from(demod_05[i]);
                let mut err = d < normal_min
                    || d > normal_max
                    || d5 < normal_min_05
                    || d5 > normal_max_05;
                if err {
                    let ds = if !pilot.is_empty() {
                        d - f64::from(pilot[i])
                    } else {
                        d
                    };
                    while *ri < ranges.len() && ranges[*ri].1 <= ii {
                        *ri += 1;
                    }
                    let in_sync = *ri < ranges.len()
                        && ranges[*ri].0 <= ii
                        && ii < ranges[*ri].1;
                    if in_sync
                        && sync_min <= ds
                        && ds <= normal_max
                        && sync_min_05 <= d5
                        && d5 <= normal_max_05
                    {
                        err = false;
                    }
                }
                let rf_err = if i >= rot_delay {
                    let x = f64::from(rfhpf[i - rot_delay]);
                    x < rf_lo64 || x > rf_hi64
                } else {
                    false
                };
                err || rf_err || f64::from(demod_raw[i]) > absurd_hz
            };
            let mut off = 0usize;
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            while off + 8 <= chunk.len() {
                use std::arch::x86_64::*;
                let block = base + off;
                if block < rot_delay {
                    for j in 0..8 {
                        chunk[off + j] = eval(block + j, &mut ri);
                    }
                    off += 8;
                    continue;
                }
                #[inline(always)]
                unsafe fn range_mask8(p: *const f32, lo: f64, hi: f64) -> u8 {
                    let v = _mm256_loadu_ps(p);
                    let lo_v = _mm256_set1_pd(lo);
                    let hi_v = _mm256_set1_pd(hi);
                    let fl = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                    let fh = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
                    let ml = _mm256_or_pd(
                        _mm256_cmp_pd(fl, lo_v, _CMP_LT_OQ),
                        _mm256_cmp_pd(fl, hi_v, _CMP_GT_OQ),
                    );
                    let mh = _mm256_or_pd(
                        _mm256_cmp_pd(fh, lo_v, _CMP_LT_OQ),
                        _mm256_cmp_pd(fh, hi_v, _CMP_GT_OQ),
                    );
                    ((_mm256_movemask_pd(ml) as u32 & 0xF)
                        | ((_mm256_movemask_pd(mh) as u32 & 0xF) << 4)) as u8
                }
                unsafe {
                    let base_mask = range_mask8(demod.as_ptr().add(block), normal_min, normal_max)
                        | range_mask8(
                            demod_05.as_ptr().add(block),
                            normal_min_05,
                            normal_max_05,
                        );
                    let hard_mask = range_mask8(
                        rfhpf.as_ptr().add(block - rot_delay),
                        rf_lo64,
                        rf_hi64,
                    ) | range_mask8(
                        demod_raw.as_ptr().add(block),
                        f64::NEG_INFINITY,
                        absurd_hz,
                    );
                    if base_mask == 0 {
                        if hard_mask == 0 {
                            std::ptr::write_bytes(chunk.as_mut_ptr().add(off), 0, 8);
                        } else {
                            for j in 0..8 {
                                chunk[off + j] = (hard_mask >> j) & 1 != 0;
                            }
                        }
                    } else {
                        for j in 0..8 {
                            chunk[off + j] = eval(block + j, &mut ri);
                        }
                    }
                }
                off += 8;
            }
            while off < chunk.len() {
                chunk[off] = eval(base + off, &mut ri);
                off += 1;
            }
        });
    if sub {
        eprintln!("SUBTIME2 total={:.3} ms", s0.elapsed().as_nanos() as f64 / 1e6);
    }
    iserr
}

/// Port of `build_errlist`: merge individual error samples into (start, end)
/// runs.
fn build_errlist(field: &Field, errmap: &[usize]) -> Vec<(f64, f64)> {
    let lineoffset_start = field.linelocs[field.lineoffset] as usize;

    // First error at/after the field start.
    let firsterr = match errmap.iter().find(|&&e| e >= lineoffset_start) {
        Some(&e) => e,
        None => return Vec::new(),
    };
    let mut errlist: Vec<(f64, f64)> = Vec::new();
    let mut curerr = (firsterr as f64, firsterr as f64);

    for &e in errmap {
        if e as f64 > curerr.0 && e as f64 <= curerr.1 + 20.0 {
            let mut pad = (e as f64 - curerr.0) * 1.7;
            pad = pad.min(spec_freq(field) * 12.0);
            let epad = curerr.0 + pad;
            curerr = (curerr.0, epad);
        } else if e as f64 > firsterr as f64 {
            errlist.push((curerr.0 - 8.0, curerr.1 + 4.0));
            curerr = (e as f64, e as f64);
        }
    }
    errlist.push((curerr.0 - 8.0, curerr.1 + 4.0));

    errlist
}

fn spec_freq(field: &Field) -> f64 {
    field.spec.freq
}

/// Port of `dropout_errlist_to_tbc`: convert raw-data coordinates to TBC
/// coordinates, splitting multi-line dropouts. Returns (line, startx, endx).
fn dropout_errlist_to_tbc(field: &Field, errlist: &[(f64, f64)]) -> Vec<(usize, f64, f64)> {
    let mut dropouts: Vec<(usize, f64, f64)> = Vec::new();
    if errlist.is_empty() {
        return dropouts;
    }

    let lineoffset = -(field.lineoffset as i64);
    let mut errlistc: Vec<(f64, f64)> = errlist.to_vec();
    let mut curerr = errlistc.remove(0);

    // Remove dropouts before the start of the frame so they don't cause the
    // rest to be skipped.
    let field_start = field.linelocs[field.lineoffset] as f64;
    while !errlistc.is_empty() && curerr.0 < field_start {
        curerr = errlistc.remove(0);
    }

    for line in field.lineoffset..field.lineoffset + field.linecount.unwrap_or(0) {
        let l0 = field.linelocs[line] as f64;
        let l1 = field.linelocs[line + 1] as f64;
        while inrange(curerr.0, l0, l1) {
            let start_rf_linepos = curerr.0 - l0;
            let mut start_linepos = start_rf_linepos / (l1 - l0);
            start_linepos = (start_linepos * field.outlinelen as f64).trunc();

            let end_rf_linepos = curerr.1 - l0;
            let mut end_linepos = end_rf_linepos / (l1 - l0);
            end_linepos = (end_linepos * field.outlinelen as f64).round();

            let first_line = line as i64 + 1 + lineoffset;

            if end_linepos > field.outlinelen as f64 {
                let num_lines = (end_linepos / field.outlinelen as f64).floor() as usize;

                // First line.
                dropouts.push((first_line as usize, start_linepos, field.outlinelen as f64));
                // Full lines in the middle.
                for n in 0..num_lines - 1 {
                    dropouts.push((
                        (first_line + n as i64 + 1) as usize,
                        0.0,
                        field.outlinelen as f64,
                    ));
                }
                // Leftover on the last line.
                dropouts.push((
                    (first_line + num_lines as i64) as usize,
                    0.0,
                    (end_linepos % field.outlinelen as f64).abs(),
                ));
            } else {
                dropouts.push((first_line as usize, start_linepos, end_linepos));
            }

            if !errlistc.is_empty() {
                curerr = errlistc.remove(0);
            } else {
                curerr = (f64::NAN, f64::NAN);
            }
        }
    }

    dropouts
}

/// Port of `dropout_detect`: returns (fieldLine, startx, endx) arrays, with
/// `fieldLine` 0-based like the JSON output.
pub(crate) fn detect_dropouts(field: &Field) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let s5 = std::time::Instant::now();
    let iserr = dropout_detect_demod(field);
    let s_demod = s5.elapsed().as_nanos() as u64;
    // Parallel, order-preserving index collection: per-chunk lists built from
    // the read-only flags and concatenated in chunk order, so the sequence is
    // the same one the serial filter produced.
    const ERR_CHUNK: usize = 1 << 16;
    let errmap: Vec<usize> = iserr
        .par_chunks(ERR_CHUNK)
        .enumerate()
        .map(|(ci, chunk)| {
            let base = ci * ERR_CHUNK;
            chunk
                .iter()
                .enumerate()
                .filter_map(|(i, &e)| if e { Some(base + i) } else { None })
                .collect::<Vec<usize>>()
        })
        .collect::<Vec<Vec<usize>>>()
        .into_iter()
        .flatten()
        .collect();

    let mut rv_lines = Vec::new();
    let mut rv_starts = Vec::new();
    let mut rv_ends = Vec::new();

    if !errmap.is_empty() && errmap[errmap.len() - 1] as f64 > field.linelocs[field.lineoffset] as f64 {
        let errlist = build_errlist(field, &errmap);
        for (line, start, end) in dropout_errlist_to_tbc(field, &errlist) {
            rv_lines.push(line.saturating_sub(1));
            rv_starts.push(start as usize);
            rv_ends.push(end as usize);
        }
    }

    if std::env::var_os("LD_SUBTIME2").is_some() {
        eprintln!("SUBTIME2 errmap+list={:.3} ms", (s5.elapsed().as_nanos() as u64 - s_demod) as f64 / 1e6);
    }
    (rv_lines, rv_starts, rv_ends)
}

/// The vblank state machine pulse types (re-exported for the decoder's
/// convenience).
#[allow(unused)]
pub(crate) const _STATE_HSYNC: u8 = STATE_HSYNC;
#[allow(unused)]
pub(crate) const _STATE_EQPL1: u8 = STATE_EQPL1;
#[allow(unused)]
pub(crate) const _STATE_VSYNC: u8 = STATE_VSYNC;
#[allow(unused)]
pub(crate) const _STATE_EQPL2: u8 = STATE_EQPL2;
