#![cfg_attr(nightly_portable_simd, feature(portable_simd))]

mod decode;
mod envflag;
pub mod ffi_ducc;
pub mod logging;
pub mod opencl;
mod optimized;
mod request;
mod spec;
mod vec_utils;

pub use decode::{
    parse_build_version, ChromaDgOutput, CvbsField, CvbsOptions, CvbsSummary, CvbsWriter, Decoder,
    DecoderMetadata, DropOuts, EfmProcessor, FieldInfoEntry, LumaOutput, ScannedField, SpeculationRow,
    VitsMetrics, WriteableField, BLOCKSIZE,
};
pub use request::{
    ColorSystem, CvbsEncoding, DecodeRequest, EfmConfMode, EfmDemodKind, MtfServoReference,
    WowInterpolation,
};
pub use spec::DecoderSpec;

/// 8.0 reference build version reported in `.log`, the `.tbc.db` `capture`
/// row and the CVBS `.meta` `cvbs_file` row (the newer Python 8.0 build used
/// for the 2026-12-23 comparison outputs; the bundled snapshot reports
/// `main:8.0.0pre1+git.d6055b30`).
pub const REFERENCE_VERSION: &str = "main:8.0.0pre1+git.432b7e57";
pub const REFERENCE_BRANCH: &str = "main";
pub const REFERENCE_COMMIT: &str = "432b7e57";

/// Demodulation thread budget set by [`set_worker_threads`] (0 = unset).
static DEMOD_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Configure the worker pools. `n` is the *demodulation* thread budget; the
/// global pool (which runs the serial tail's data-parallel sections: the sinc
/// gather, block assembly, split/filter stages) gets a quarter of it. The two
/// phases overlap, so the split matters more than the total: the demod pool
/// saturates its half of the machine, while the tail's sections are short and
/// lose more from oversubscription than they gain from extra threads (measured
/// on a 16-thread box: 12 demod + 3 tail beats 12 + 12 by ~7%).
///
/// Re-checked under the new balance (driver-binding after the MTF fix):
/// a sweep of 1/2/3/4/6 tail threads at `-t 9` was flat-to-worse (4/4 wins
/// 2, 3/4/6 all lose FPS because they steal physical cores from the demod pool,
/// causing SMT contention that inflates pffold). The split stays `n/4`.
/// Call before the first decode.
pub fn set_worker_threads(n: usize) {
    set_worker_threads_mode(n, false)
}

/// Like [`set_worker_threads`], with the tail pool default chosen for GPU
/// demodulation (`gpu = true`): the demod budget is no longer spent on CPU
/// demodulation, so the serial tail gets a larger share of it (measured +5%
/// at the 6-thread default with the offloaded demod). `LD_TAIL_THREADS`
/// still overrides the default.
pub fn set_worker_threads_mode(n: usize, gpu: bool) {
    let n = n.max(1);
    DEMOD_THREADS.store(n, std::sync::atomic::Ordering::Relaxed);
    // `LD_TAIL_THREADS` overrides the `n/4` split. Read once, before any decode
    // starts, so it costs nothing per field. It exists to re-sweep the split
    // whenever the balance of work changes -- which `--gpu` does, by taking the
    // demod late group off the pool -- instead of editing and rebuilding for
    // every point of the sweep.
    // At the default budget (physical cores - 2) `n / 4` rounds to one tail
    // worker; two keeps the serial tail's parallel sections fed while the
    // demod prefetch runs (measured +2-3% at the 6-thread default).
    let tail_default = if gpu {
        (n * 2 / 3).max(2)
    } else if n >= 6 {
        (n / 4).max(2)
    } else {
        (n / 4).max(1)
    };
    let tail = std::env::var("LD_TAIL_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(tail_default);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(tail)
        .build_global();
}

/// The tail (global rayon) pool size that [`set_worker_threads`] built.
pub fn tail_pool_threads() -> usize {
    rayon::current_num_threads()
}

/// The demodulation thread budget (the global pool size when unset).
pub(crate) fn demod_threads() -> usize {
    match DEMOD_THREADS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => rayon::current_num_threads(),
        n => n,
    }
}

pub type DeterministicHashMap<K, V> = std::collections::HashMap<
    K,
    V,
    std::hash::BuildHasherDefault<std::collections::hash_map::DefaultHasher>,
>;
