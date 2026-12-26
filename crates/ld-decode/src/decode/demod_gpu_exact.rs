//! `--gpu`: the ld-decode 8.0 FM demodulator on an OpenCL device, computing
//! **the reference's arithmetic** and so producing the CPU kernel's bytes.
//!
//! This is [`super::demodblock::demod_block_cpu`] moved onto the device
//! operation for operation:
//!
//! - every double transform runs ducc's own 1-D plan (`ducc_gpu`, from
//!   `ducc_plan`); the 8.0 half-rate chain's single-precision transforms run
//!   the same plans with float arithmetic (`ducc_gpu32`), matching
//!   `rfft_f32` / `irfft_f32_batch_rows_strided` bit for bit;
//! - every filter product is numpy's complex multiply (two rounded products
//!   and one FMA each), in double for the RF products and in float for the
//!   post-demod video stack;
//! - the discriminator calls a device port of `optimized::ucrt_atan2`, so the
//!   `atan2` bits are the ones the CPU's port produces;
//! - the PAL audio-carrier test and the analog-audio stage 1 stay on the host:
//!   the device gathers the required spectrum runs, and the host runs the same
//!   `pal_bands_present` / `audio_stage1_half` helpers as the CPU kernel.
//!
//! **Fallback.** The `atan2` port declines NaN/inf/subnormal operands. Rather
//! than approximate them, the discriminator sets a per-block flag and the host
//! recomputes that whole block with [`demod_block_cpu`] — so a declined
//! operand cannot change an output byte. `LD_GPU_EXACT_FALLBACK=1` reports how
//! many blocks took the path.

use anyhow::Result;
use rustfft::num_complex::{Complex32, Complex64};

use rayon::prelude::*;

use super::demodblock::{
    audio_stage1_half, kept_range, pal_band_ranges, BlockDecode,
    DemodSpecRef, VideoChannels,
};
use super::ducc_gpu::{self, DuccGpu, PlanDev, Scratch};
use super::ducc_gpu32::{self, DuccGpu32, PlanDev32, RootsFlat32, Scratch32};
use super::ducc_plan::{C2cPlan, UnityRoots};
use crate::opencl::{Arg, Buffer, Gpu, Kernel, Pinned};
use crate::optimized::ucrt_atan2::{ATAN_TBL_HI, ATAN_TBL_LO};

/// Blocks per submission. Bounds device memory and the number of launches.
const MAX_BATCH: usize = 32;

/// The demodulator's own kernels. The transforms come from `ducc_gpu` /
/// `ducc_gpu32`; these are the 8.0 products, extras and extractor.
const SOURCE: &str = r#"
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// --- UCRT atan2 (port of src/optimized/ucrt_atan2.rs) ----------------------
// Bit-exact reconstruction of ucrtbase.dll's atan2: the argument reduction
// (signs, a swap so the ratio is <= 1) and the polynomial/table atan core, with
// the value carried as a pair of doubles that are added at the end so the
// pi/2 and pi fix-ups keep their low bits. Every op sequence below is the CPU
// port's, in the same order -- an equivalent regrouping is a different answer
// (the table read order was once swapped and cost 1 ulp on 25% of samples).
// `*ok` is cleared for the operand classes the port declines (NaN/inf,
// subnormal operands, and the subnormal-scaled ratio branch); the caller then
// reruns the block on the CPU.
#define A_TINY 1e-08
#define PI_LO 3.178650954705639e-08
#define INV_256 0.00390625
#define SIXTEENTH 0.0625
#define C090 0.09002981028544979
#define C111 0.11110736283514526
#define C142 0.1428571356180717
#define C199A 0.19999918038989142
#define C199B 0.19999999999393223
#define C333A 0.33333333333224097
#define C333B 0.3333333333333317
#define PI_HI 3.1415926218032837
#define SCALE_256 256.0
#define PI2_LO 6.123233995736766e-17
#define HALF 0.5
#define PI2_HI 1.5707963267948966
#define PI 3.141592653589793

inline double ucrt_atan2(double y, double x, int *ok,
                         __global const double *tbl_hi, __global const double *tbl_lo)
{
  ulong bx = as_ulong(x), by = as_ulong(y);
  int sx = (int)(bx >> 63) != 0;
  int sy = (int)(by >> 63) != 0;
  ulong abs_x = bx & 0x7fffffffffffffffUL;
  ulong abs_y = by & 0x7fffffffffffffffUL;
  if (abs_x >= 0x7ff0000000000000UL || abs_y >= 0x7ff0000000000000UL) { *ok = 0; return 0.0; }
  if (abs_y == 0) return sx ? (sy ? -PI : PI) : y;
  if (abs_x == 0) return sy ? -PI2_HI : PI2_HI;
  int exp_x = (int)((bx >> 52) & 0x7ff);
  int exp_y = (int)((by >> 52) & 0x7ff);
  if (exp_x == 0 || exp_y == 0) { *ok = 0; return 0.0; }
  double vx = x, vy = y;
  if (exp_x < 0x3fd && exp_y < 0x3fd) {
    vx = x * 2.0;
    vy = y * 2.0;
    exp_x = (int)((as_ulong(vx) >> 52) & 0x7ff);
    exp_y = (int)((as_ulong(vy) >> 52) & 0x7ff);
  }
  int esi = exp_y - exp_x;
  if (esi > 56) return sy ? -PI2_HI : PI2_HI;
  if (esi < -28) {
    if (!sx) {
      if (esi >= -1074) {
        if (esi >= -1022) return vy / vx;
        *ok = 0;
        return 0.0;
      }
      return sy ? -0.0 : 0.0;
    }
  }
  if (esi < -56 && sx) return sy ? -PI : PI;
  double lg = sx ? -vx : vx;
  double sm = sy ? -vy : vy;
  int swapped = sm > lg;
  if (swapped) { double t = lg; lg = sm; sm = t; }
  double z = sm / lg;
  double lo, hi;
  if (z <= SIXTEENTH) {
    if (A_TINY > z) {
      lo = 0.0;
      hi = z;
    } else {
      double z2 = z * z;
      double lg_hi = as_double(as_ulong(lg) & 0xffffffff00000000UL);
      double z_hi = as_double(as_ulong(z) & 0xffffffff00000000UL);
      double t1 = lg - lg_hi;
      double acc = sm;
      t1 *= z_hi;
      acc -= z_hi * lg_hi;
      acc -= t1;
      double c = C111;
      acc -= (z - z_hi) * lg;
      acc /= lg;
      double t = z2 * C090;
      c -= t;
      t = C142;
      c *= z2;
      t -= c;
      double c2 = C199B;
      t *= z2;
      c2 -= t;
      double t2 = C333B;
      c2 *= z2;
      double z3 = z2 * z;
      t2 -= c2;
      t2 *= z3;
      acc -= t2;
      acc += z;
      lo = 0.0;
      hi = acc;
    }
  } else {
    int n = (int)(z * SCALE_256 + HALF);
    int idx = n - 16;
    // UCRT adds the split table the other way round: the high part becomes
    // the pair's `lo` and the low part is folded into the polynomial.
    double t_lo = tbl_hi[idx];
    double t_hi = tbl_lo[idx];
    double m = ((double)n) * INV_256;
    int d = 0x3ff - (int)((as_ulong(lg) >> 52) & 0x7ff);
    int e = d / 2;
    int f = d - e;
    double two_e = as_double(((ulong)(e + 0x3ff)) << 52);
    double two_f = as_double(((ulong)(f + 0x3ff)) << 52);
    double big = two_e * lg * two_f;
    double small = two_e * sm * two_f;
    double x_hi = as_double(as_ulong(big) & 0xfffffffff8000000UL);
    double p = big - x_hi;
    double acc = small;
    acc -= x_hi * m;
    p *= m;
    double msmall = m * small;
    acc -= p;
    msmall += big;
    acc /= msmall;
    double r = acc;
    double r2 = r * r;
    double poly = r + t_hi;
    double c = C333A;
    c -= r2 * C199A;
    c *= r2;
    c *= r;
    poly -= c;
    lo = t_lo;
    hi = poly;
  }
  if (swapped) { lo = PI2_HI - lo; hi = PI2_LO - hi; }
  if (sx) { lo = PI_HI - lo; hi = PI_LO - hi; }
  double v = lo + hi;
  if (sy) v = -v;
  return v;
}

// numpy's complex multiply (`fmaddsub`): one rounded product plus one FMA per
// component. NOT the 4-product form -- this is a rounding decision.
inline double2 npcmul(double2 a, double2 b)
{ return (double2)(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x)); }

// --- kernels ---------------------------------------------------------------

// 8.0 half-spectrum products: H(first demod_len bins) = X * RFVideo
// (* FcutPAL if PAL carriers are present) (* MTF response), E = X * Fefm,
// R = X * Frfhpf, all half spectra with row stride `w = blocklen/2+1`.
__kernel void products80(__global const double2 *x, __global const double2 *rfvideo,
                         __global const double2 *fcutpal, __global const int *pal_flag,
                         const int use_cutpal,
                         __global const double2 *mtf, const int use_mtf,
                         __global const double2 *fefm, __global const double2 *frfhpf,
                         const int n, const int w, const int demod_len,
                         __global double2 *hfil, __global double2 *rsp, __global double2 *esp)
{
  int k = get_global_id(0);
  int b = get_global_id(1);
  if (k >= w) return;
  double2 v = x[(size_t)b * n + k];
  rsp[(size_t)b * w + k] = npcmul(v, frfhpf[k]);
  esp[(size_t)b * w + k] = npcmul(v, fefm[k]);
  double2 h = npcmul(v, rfvideo[k]);
  if (use_cutpal && pal_flag[b] != 0) h = npcmul(h, fcutpal[k]);
  if (use_mtf) h = npcmul(h, mtf[k]);
  if (k < demod_len) hfil[(size_t)b * demod_len + k] = h;
}

// FM discriminator in absolute Hz, exactly as `unwrap_hilbert` computes it:
// plain 4-product conjugate multiply, UCRT atan2, `+2pi` on a negative phase,
// then `* freq_hz_demod/2pi`. `raw` keeps the unclipped value; `centred` is
// `(clamp(v, lo, hi) - centre)` cast to float, i.e. the rfft_f32 input.
__kernel void discriminate80(__global const double2 *hilb, __global double *raw,
                             __global float *centred,
                             __global const double *tbl_hi, __global const double *tbl_lo,
                             const double scale, const double lo, const double hi,
                             const double centre, const int n, __global int *flags)
{
  int i = get_global_id(0);
  int b = get_global_id(1);
  if (i >= n) return;
  size_t o = (size_t)b * n + i;
  double v;
  if (i == 0) {
    v = 0.0;
  } else {
    double2 z = hilb[o];
    double2 w = hilb[o - 1];
    double a = z.x, bb = z.y;
    double c = w.x, dd = -w.y;
    double pre = a * c - bb * dd;
    double pim = a * dd + bb * c;
    int ok = 1;
    double d = ucrt_atan2(pim, pre, &ok, tbl_hi, tbl_lo);
    if (!ok) flags[b] = 1;
    v = d < 0.0 ? (d + 6.283185307179586) * scale : d * scale;
  }
  raw[o] = v;
  centred[o] = (float)(clamp(v, lo, hi) - centre);
}

// Gather fixed-length runs from each block's block spectrum (row stride `n`
// complex, valid bins 0..w-1): `out[b*nruns*run + r*run + i] = x[b*n + starts[r]+i]`.
__kernel void gather_runs(__global const double2 *x, __global const int *starts,
                          const int nruns, const int run, const int n, const int w,
                          __global double2 *out)
{
  int j = get_global_id(0);
  int b = get_global_id(1);
  int total = nruns * run;
  if (j >= total) return;
  int r = j / run;
  int i = j - r * run;
  int idx = starts[r] + i;
  if (idx > w - 1) idx = w - 1;
  if (idx < 0) idx = 0;
  out[(size_t)b * total + j] = x[(size_t)b * n + idx];
}

// Add each channel's DC gain, cut and pack the batch, rebuild demod_raw from
// the unclipped f64 discriminator output, and clamp EFM from its f64 real row.
__kernel void extract80(__global const float *vreal, __global const float *dc,
                        const int channels, const int n, const int cstart, const int clen,
                        __global const double *rf, const int rstart, const int rlen,
                        __global const double *raw, const int demod_len,
                        __global const double *efm,
                        __global float *o_demod, __global float *o_05,
                        __global float *o_burst, __global float *o_pilot,
                        __global float *o_raw, __global float *o_rfhpf,
                        __global short *o_efm)
{
  int j = get_global_id(0);
  int b = get_global_id(1);
  if (j < clen) {
    int i = cstart + j;
    size_t o = (size_t)b * clen + j;
    size_t base = (size_t)b * channels * n;
    o_demod[o] = vreal[base + i] + dc[0];
    o_05[o] = vreal[base + n + i] + dc[1];
    o_burst[o] = vreal[base + 2 * n + i] + dc[2];
    if (channels > 3) o_pilot[o] = vreal[base + 3 * n + i] + dc[3];
    int m = (i & 1) ? ((i == n - 1) ? demod_len - 1 : (i >> 1) + 1) : (i >> 1);
    o_raw[o] = (float)raw[(size_t)b * demod_len + m];
    o_efm[o] = convert_short_rtz(clamp(efm[(size_t)b * n + i], -32768.0, 32767.0));
  }
  if (j < rlen) {
    o_rfhpf[(size_t)b * rlen + j] = (float)rf[(size_t)b * n + rstart + j];
  }
}

// Widen the uploaded f32 samples to f64 (f32 -> f64 is exact, as on the CPU).
__kernel void widen80(__global const float *in, __global double *out, const int total)
{
  int i = get_global_id(0);
  if (i >= total) return;
  out[i] = (double)in[i];
}

// Zero the per-block discriminator flags before a batch.
__kernel void clear_flags(__global int *flags, const int nb)
{
  int b = get_global_id(0);
  if (b < nb) flags[b] = 0;
}

// PAL audio-carrier presence test, the CPU path's arithmetic per block:
// np_abs -> mag*mag -> numpy pairwise sum / len, then the 5x carrier-vs-flank
// threshold over each group of three runs.
inline double palmag2(double2 z)
{
  double x = fabs(z.x);
  double y = fabs(z.y);
  double hi = x >= y ? x : y;
  double lo = x >= y ? y : x;
  if (hi == 0.0) return 0.0;
  if (isinf(hi)) return INFINITY;
  double q = lo / hi;
  double mag = hi * sqrt(fma(q, q, 1.0));
  return mag * mag;
}

inline double palpsumsmall(__global const double2 *x, const int base, const int start,
                           const int len, const int w)
{
  if (len < 8) {
    double res = -0.0;
    for (int i = 0; i < len; i++) {
      int idx = start + i;
      if (idx > w - 1) idx = w - 1;
      if (idx < 0) idx = 0;
      res += palmag2(x[base + idx]);
    }
    return res;
  }
  double r[8];
  for (int k = 0; k < 8; k++) {
    int idx = start + k;
    if (idx > w - 1) idx = w - 1;
    if (idx < 0) idx = 0;
    r[k] = palmag2(x[base + idx]);
  }
  int i = 8;
  int limit = len - (len % 8);
  for (; i < limit; i += 8) {
    for (int k = 0; k < 8; k++) {
      int idx = start + i + k;
      if (idx > w - 1) idx = w - 1;
      if (idx < 0) idx = 0;
      r[k] += palmag2(x[base + idx]);
    }
  }
  double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  for (; i < len; i++) {
    int idx = start + i;
    if (idx > w - 1) idx = w - 1;
    if (idx < 0) idx = 0;
    res += palmag2(x[base + idx]);
  }
  return res;
}

// numpy pairwise_sum_f64 over the band, split order preserved; an explicit
// stack because this OpenCL build rejects recursive calls.
inline double palpsumband(__global const double2 *x, const int base, const int start,
                          const int len, const int w)
{
  int ss[24];
  int sl[24];
  int st[24];
  double rs[24];
  int top = 0;
  int rtop = -1;
  ss[0] = start;
  sl[0] = len;
  st[0] = 0;
  while (top >= 0) {
    if (st[top] == 1) {
      top--;
      double right = rs[rtop--];
      double left = rs[rtop--];
      rs[++rtop] = left + right;
      continue;
    }
    int l = sl[top];
    if (l <= 128) {
      double v = palpsumsmall(x, base, ss[top], l, w);
      top--;
      rs[++rtop] = v;
    } else {
      int s = ss[top];
      st[top] = 1;
      int n2 = l / 2;
      n2 -= n2 % 8;
      top++;
      ss[top] = s + n2;
      sl[top] = l - n2;
      st[top] = 0;
      top++;
      ss[top] = s;
      sl[top] = n2;
      st[top] = 0;
    }
  }
  return rs[rtop];
}

__kernel void pal_power(__global const double2 *x, __global const int *starts,
                        __global const int *lens, const int nruns,
                        const int n, const int w, const int nb, __global int *flags)
{
  int b = get_global_id(0);
  if (b >= nb) return;
  int base = b * n;
  int ok = 1;
  for (int c = 0; c + 3 <= nruns; c += 3) {
    double pw[3];
    for (int r = 0; r < 3; r++) {
      int rr = c + r;
      int len = lens[rr];
      if (len <= 0) {
        pw[r] = NAN;
      } else {
        pw[r] = palpsumband(x, base, starts[rr], len, w) / (double)len;
      }
    }
    double carrier = pw[0];
    double flank = (pw[1] + pw[2]) / 2.0;
    if (carrier < 5.0 * flank) { ok = 0; break; }
  }
  flags[b] = ok;
}
"#;

/// Per-decoder device state.
struct State {
    // Double-precision transform harness and its buffers (indices into `dg`).
    dg: DuccGpu,
    plan_n: PlanDev,
    plan_h: PlanDev,
    sc: Scratch,
    smp32: usize,
    smp: usize,
    xs: usize,
    hfil: usize,
    rsp: usize,
    esp: usize,
    hilb: usize,
    raw: usize,
    cch: usize,
    rreal: usize,
    efmreal: usize,

    // Single-precision transform harness and its buffers (indices into `dg32`).
    dg32: DuccGpu32,
    plan32_spass: PlanDev32,
    plan32_vpass: PlanDev32,
    plan32_inv: PlanDev32,
    roots32_fwd: RootsFlat32,
    roots32_inv: RootsFlat32,
    sc32: Scratch32,
    centred32: usize,
    spec32: usize,
    prod32: usize,
    cch32: usize,
    vout32: usize,
    f_fvideo32: usize,
    dc: usize,

    // Plain buffers (same OpenCL context; passed directly to kernels).
    f_rfvideo: Buffer,
    f_mtfpow: Buffer,
    f_fefm: Buffer,
    f_frfhpf: Buffer,
    f_fcutpal: Buffer,
    tbl_hi: Buffer,
    tbl_lo: Buffer,
    flags: Buffer,
    starts_audio: Buffer,
    bins: Buffer,
    starts_pal: Buffer,
    pal_lens: Buffer,
    pal_flags: Buffer,
    out_f: [Buffer; 6],
    out_efm: Buffer,

    // Demod kernels (own program; launched on `dg.q`).
    k_products: Kernel,
    k_gather: Kernel,
    k_disc: Kernel,
    k_extract: Kernel,
    k_widen: Kernel,
    k_clear: Kernel,
    k_pal: Kernel,

    // Pinned transfer buffers.
    up: Pinned,
    down: Pinned,

    // Configuration derived from the filters.
    last_video32: Vec<Vec<Complex32>>,
    last_dc: [f32; 4],
    channels: usize,
    audio_half: [usize; 2],
    audio_run: usize,
    pal_nruns: usize,
    has_cutpal: bool,
    pow_level: Option<f64>,
}

pub(crate) struct GpuDemodExact {
    blocklen: usize,
    state: std::sync::Mutex<State>,
}

/// Complex f64 values as bytes, in the device's `double2` layout.
fn cplx_bytes(v: &[Complex64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 16);
    for c in v {
        out.extend_from_slice(&c.re.to_ne_bytes());
        out.extend_from_slice(&c.im.to_ne_bytes());
    }
    out
}

/// Complex f32 filter rows as bytes, in the device's `float2` layout.
fn cplx32_bytes(v: &[Vec<Complex32>]) -> Vec<u8> {
    let n: usize = v.iter().map(|r| r.len()).sum();
    let mut out = Vec::with_capacity(n * 8);
    for row in v {
        for c in row {
            out.extend_from_slice(&c.re.to_ne_bytes());
            out.extend_from_slice(&c.im.to_ne_bytes());
        }
    }
    out
}

/// Copy a byte run as `f32` (an aligned reinterpret + memcpy when the pinned
/// address allows it, the element-wise parse otherwise).
fn f32_vec(b: &[u8]) -> Vec<f32> {
    if b.len() % 4 == 0 && (b.as_ptr() as usize) % 4 == 0 {
        let src = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) };
        return src.to_vec();
    }
    parse_f32s(b)
}

fn i16_vec(b: &[u8]) -> Vec<i16> {
    if b.len() % 2 == 0 && (b.as_ptr() as usize) % 2 == 0 {
        let src = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const i16, b.len() / 2) };
        return src.to_vec();
    }
    parse_i16s(b)
}

fn c64_view(b: &[u8], n: usize) -> Option<&[Complex64]> {
    if b.len() >= n * 16 && (b.as_ptr() as usize) % 8 == 0 {
        Some(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const Complex64, n) })
    } else {
        None
    }
}

fn parse_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|w| f32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}

fn parse_i16s(b: &[u8]) -> Vec<i16> {
    b.chunks_exact(2)
        .map(|w| i16::from_ne_bytes([w[0], w[1]]))
        .collect()
}

fn parse_c64s(b: &[u8]) -> Vec<Complex64> {
    b.chunks_exact(16)
        .map(|w| {
            Complex64::new(
                f64::from_ne_bytes(w[..8].try_into().unwrap()),
                f64::from_ne_bytes(w[8..].try_into().unwrap()),
            )
        })
        .collect()
}

impl GpuDemodExact {
    pub(crate) fn new(spec: &DemodSpecRef) -> Result<Self> {
        let n = spec.blocklen;
        anyhow::ensure!(
            n % 32 == 0 && (n / 2).is_power_of_two(),
            "GPU demod needs blocklen/2 a power of two (got {n})"
        );
        let nh = n / 2;
        let w = nh + 1;
        let demod_len = n / 2;
        let kh = n / 4 + 1;
        let gpu = Gpu::get()?;

        let names = [
            "products80",
            "discriminate80",
            "gather_runs",
            "extract80",
            "widen80",
            "clear_flags",
            "pal_power",
        ];
        let mut ks = gpu
            .kernels(SOURCE, "", &names)?
            .into_iter();
        let mut k = || ks.next().expect("kernel count");
        let (k_products, k_disc, k_gather, k_extract, k_widen, k_clear, k_pal) =
            (k(), k(), k(), k(), k(), k(), k());

        let f = spec.filters;
        let channels = f.fvideo_rfft32.len();
        anyhow::ensure!(
            channels == 3 || channels == 4,
            "GPU demod expects 3 or 4 single-precision video filter rows (got {channels})"
        );
        anyhow::ensure!(
            f.frfhpf_half.len() == w && f.rfvideo_half.len() == w && f.fefm_half.len() == w,
            "8.0 half-spectrum filters must have blocklen/2+1 = {w} bins"
        );
        anyhow::ensure!(
            f.fvideo_rfft32.iter().all(|r| r.len() == kh),
            "single-precision video filters must have blocklen/4+1 = {kh} bins"
        );

        let mut dg = DuccGpu::new(&gpu)?;
        let plan_n = PlanDev::build(&mut dg, &C2cPlan::new(n))?;
        let plan_h = PlanDev::build(&mut dg, &C2cPlan::new(nh))?;
        let sc = Scratch::alloc(&mut dg, MAX_BATCH, nh)?;

        // Single- and double-precision kernels share one in-order queue, so
        // everything from the upload to the extract pipelines without host
        // waits.
        let mut dg32 = DuccGpu32::new_with_queue(&gpu, dg.q.clone())?;
        // rfft_f32 input length is demod_len (blocklen/2); its inner c2c is
        // half that.
        let (ps32, pv32) = C2cPlan::vecpass4(demod_len / 2);
        let plan32_spass = PlanDev32::build(&mut dg32, &ps32)?;
        let plan32_vpass = PlanDev32::build(&mut dg32, &pv32)?;
        let plan32_inv = PlanDev32::build(&mut dg32, &C2cPlan::new(n / 2))?;
        let roots32_fwd = RootsFlat32::upload(&mut dg32, &UnityRoots::new(n / 2))?;
        let roots32_inv = RootsFlat32::upload(&mut dg32, &UnityRoots::new(n))?;
        let sc32 = Scratch32::alloc(&mut dg32, MAX_BATCH * channels, nh)?;

        let bt = MAX_BATCH;
        let alloc = |dg: &mut DuccGpu, bytes: usize| dg.alloc(bytes);
        let smp32 = alloc(&mut dg, bt * n * 4)?;
        let smp = alloc(&mut dg, bt * n * 8)?;
        let xs = alloc(&mut dg, bt * n * 16)?;
        let hfil = alloc(&mut dg, bt * demod_len * 16)?;
        let rsp = alloc(&mut dg, bt * w * 16)?;
        let esp = alloc(&mut dg, bt * w * 16)?;
        let hilb = alloc(&mut dg, bt * demod_len * 16)?;
        let raw = alloc(&mut dg, bt * demod_len * 8)?;
        let cch = alloc(&mut dg, bt * nh * 16)?;
        let rreal = alloc(&mut dg, bt * n * 8)?;
        let efmreal = alloc(&mut dg, bt * n * 8)?;

        let centred32 = dg32.alloc(bt * demod_len * 4)?;
        let spec32 = dg32.alloc(bt * kh * 8)?;
        let prod32 = dg32.alloc(bt * channels * w * 8)?;
        let cch32 = dg32.alloc(bt * channels * nh * 8)?;
        let vout32 = dg32.alloc(bt * channels * n * 4)?;
        let f_fvideo32 = dg32.alloc(channels * kh * 8)?;
        let dc = dg32.alloc(16)?;

        let upload64 = |data: &[Complex64]| -> Result<Buffer> {
            let bytes = cplx_bytes(data);
            let b = gpu.buffer(bytes.len().max(16))?;
            if !bytes.is_empty() {
                dg.q.write(&b, 0, &bytes)?;
            }
            Ok(b)
        };
        let f_rfvideo = upload64(&f.rfvideo_half)?;
        let f_fefm = upload64(&f.fefm_half)?;
        let f_frfhpf = upload64(&f.frfhpf_half)?;
        let f_mtfpow = gpu.buffer(w * 16)?;
        let has_cutpal = f.fcutpal_half.is_some();
        let f_fcutpal = match &f.fcutpal_half {
            Some(fc) => upload64(fc)?,
            None => gpu.buffer(16)?,
        };
        let video32 = cplx32_bytes(&f.fvideo_rfft32);
        dg32.write(f_fvideo32, &video32)?;
        let last_video32 = f.fvideo_rfft32.clone();
        let mut dc_vals = [0.0f32; 4];
        for (i, &v) in f.fvideo_rfft_dc.iter().enumerate().take(4) {
            dc_vals[i] = v;
        }
        dg32.write(dc, &dc_vals)?;

        let tbl_hi = gpu.buffer(std::mem::size_of_val(&ATAN_TBL_HI))?;
        let tbl_lo = gpu.buffer(std::mem::size_of_val(&ATAN_TBL_LO))?;
        dg.q.write(&tbl_hi, 0, &ATAN_TBL_HI[..])?;
        dg.q.write(&tbl_lo, 0, &ATAN_TBL_LO[..])?;

        let audio_half = [f.audio[0].nbins / 2, f.audio[1].nbins / 2];
        let audio_run = audio_half[0].max(audio_half[1]) + 1;
        let starts_audio = gpu.buffer(8)?;
        let bins = gpu.buffer(bt * 2 * audio_run * 16)?;

        let pal_ranges = pal_band_ranges(spec, w);
        let pal_nruns = pal_ranges.len();
        let starts_pal = gpu.buffer((pal_nruns * 4).max(16))?;
        let pal_lens = gpu.buffer((pal_nruns * 4).max(16))?;
        if pal_nruns > 0 {
            let starts: Vec<i32> = pal_ranges.iter().map(|&(lo, _)| lo as i32).collect();
            let lens: Vec<i32> = pal_ranges.iter().map(|&(lo, hi)| (hi - lo) as i32).collect();
            dg.q.write(&starts_pal, 0, &starts)?;
            dg.q.write(&pal_lens, 0, &lens)?;
        }
        let audio_starts_v = [f.audio[0].lowbin as i32, f.audio[1].lowbin as i32];
        dg.q.write(&starts_audio, 0, &audio_starts_v[..])?;
        let pal_flags = gpu.buffer((bt * 4).max(16))?;

        let flags = gpu.buffer(bt * 4)?;
        let out_f = [
            gpu.buffer(bt * n * 4)?,
            gpu.buffer(bt * n * 4)?,
            gpu.buffer(bt * n * 4)?,
            gpu.buffer(bt * n * 4)?,
            gpu.buffer(bt * n * 4)?,
            gpu.buffer(bt * n * 4)?,
        ];
        let out_efm = gpu.buffer(bt * n * 2)?;

        let state = State {
            dg,
            plan_n,
            plan_h,
            sc,
            smp32,
            smp,
            xs,
            hfil,
            rsp,
            esp,
            hilb,
            raw,
            cch,
            rreal,
            efmreal,
            dg32,
            plan32_spass,
            plan32_vpass,
            plan32_inv,
            roots32_fwd,
            roots32_inv,
            sc32,
            centred32,
            spec32,
            prod32,
            cch32,
            vout32,
            f_fvideo32,
            dc,
            f_rfvideo,
            f_mtfpow,
            f_fefm,
            f_frfhpf,
            f_fcutpal,
            tbl_hi,
            tbl_lo,
            flags,
            starts_audio,
            bins,
            starts_pal,
            pal_lens,
            pal_flags,
            out_f,
            out_efm,
            k_products,
            k_gather,
            k_disc,
            k_extract,
            k_widen,
            k_clear,
            k_pal,
            up: gpu.pinned(4)?,
            down: gpu.pinned(4)?,
            last_video32,
            last_dc: dc_vals,
            channels,
            audio_half,
            audio_run,
            pal_nruns,
            has_cutpal,
            pow_level: None,
        };
        Ok(Self {
            blocklen: n,
            state: std::sync::Mutex::new(state),
        })
    }

    /// Demodulate `blocks` (each `blocklen` samples), cut as the CPU kernel
    /// does.
    pub(crate) fn demod(
        &self,
        blocks: &[(u64, &[f32])],
        mtf_level: f64,
        mtf_pow: Option<&[Complex64]>,
        rotdelay: i64,
        spec: &DemodSpecRef,
    ) -> Result<Vec<BlockDecode>> {
        let mut out = Vec::with_capacity(blocks.len());
        for (i, chunk) in blocks.chunks(MAX_BATCH).enumerate() {
            out.extend(self.batch(chunk, mtf_level, mtf_pow, rotdelay, spec, i * MAX_BATCH)?);
        }
        Ok(out)
    }

    fn batch(
        &self,
        blocks: &[(u64, &[f32])],
        mtf_level: f64,
        mtf_pow: Option<&[Complex64]>,
        rotdelay: i64,
        spec: &DemodSpecRef,
        first: usize,
    ) -> Result<Vec<BlockDecode>> {
        let n = self.blocklen;
        let nh = n / 2;
        let w = nh + 1;
        let demod_len = n / 2;
        let kh = n / 4 + 1;
        let nb = blocks.len();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let st = &mut *guard;
        // Calibration can rebuild the video filter stack between fields;
        // keep the device copy in step with the spec this batch uses.
        if st.last_video32 != spec.filters.fvideo_rfft32 {
            let video32 = cplx32_bytes(&spec.filters.fvideo_rfft32);
            st.dg32.write(st.f_fvideo32, &video32)?;
            st.last_video32.clone_from(&spec.filters.fvideo_rfft32);
        }
        let mut dc_vals = [0.0f32; 4];
        for (i, &v) in spec.filters.fvideo_rfft_dc.iter().enumerate().take(4) {
            dc_vals[i] = v;
        }
        if st.last_dc != dc_vals {
            st.dg32.write(st.dc, &dc_vals)?;
            st.last_dc = dc_vals;
        }
        // The MTF spectrum is written before the queue has any work.
        let use_pow = mtf_pow.is_some();
        if let Some(p) = mtf_pow {
            if st.pow_level != Some(mtf_level) {
                st.dg.q.write(&st.f_mtfpow, 0, &cplx_bytes(p))?;
                st.pow_level = Some(mtf_level);
            }
        }
        let q = &st.dg.q;

        // The block samples go up as f32 in the pinned buffer and widen to f64
        // on the device (f32 -> f64 is exact, as on the CPU).
        st.up.ensure(nb * n * 4)?;
        {
            let dst = st.up.slice_mut::<f32>(nb * n);
            for (row, b) in dst.chunks_exact_mut(n).zip(blocks) {
                row.copy_from_slice(&b.1[..n]);
            }
        }
        q.upload(st.dg.buf(st.smp32), 0, &st.up, 0, nb * n * 4)?;
        st.k_widen.args(&[
            Arg::Buf(st.dg.buf(st.smp32)),
            Arg::Buf(st.dg.buf(st.smp)),
            Arg::I32((nb * n) as i32),
        ])?;
        q.launch_exact(&st.k_widen, &[nb * n])?;

        // 1. X = rfft(samples) (half spectrum; only bins 0..w are read).
        ducc_gpu::r2c(
            &st.dg,
            &st.plan_h,
            st.plan_n.roots(),
            &st.sc,
            nb,
            n,
            st.smp,
            st.xs,
            false,
        )?;

        // PAL audio-carrier test on the device: the per-block band powers and
        // the threshold write `pal_flag`, read later by `products80`.
        let use_cutpal = st.has_cutpal;
        if use_cutpal {
            st.k_pal.args(&[
                Arg::Buf(st.dg.buf(st.xs)),
                Arg::Buf(&st.starts_pal),
                Arg::Buf(&st.pal_lens),
                Arg::I32(st.pal_nruns as i32),
                Arg::I32(n as i32),
                Arg::I32(w as i32),
                Arg::I32(nb as i32),
                Arg::Buf(&st.pal_flags),
            ])?;
            q.launch(&st.k_pal, &[nb], 64)?;
        }

        // 2. Analog-audio half-spectrum runs from X (gather only; stage 1 is
        // on the host with the CPU kernel's helper).
        st.k_gather.args(&[
            Arg::Buf(st.dg.buf(st.xs)),
            Arg::Buf(&st.starts_audio),
            Arg::I32(2),
            Arg::I32(st.audio_run as i32),
            Arg::I32(n as i32),
            Arg::I32(w as i32),
            Arg::Buf(&st.bins),
        ])?;
        q.launch_exact(&st.k_gather, &[2 * st.audio_run, nb])?;

        // 3. H / EFM / rfhpf products.
        st.k_products.args(&[
            Arg::Buf(st.dg.buf(st.xs)),
            Arg::Buf(&st.f_rfvideo),
            Arg::Buf(&st.f_fcutpal),
            Arg::Buf(&st.pal_flags),
            Arg::I32(use_cutpal as i32),
            Arg::Buf(&st.f_mtfpow),
            Arg::I32(use_pow as i32),
            Arg::Buf(&st.f_fefm),
            Arg::Buf(&st.f_frfhpf),
            Arg::I32(n as i32),
            Arg::I32(w as i32),
            Arg::I32(demod_len as i32),
            Arg::Buf(st.dg.buf(st.hfil)),
            Arg::Buf(st.dg.buf(st.rsp)),
            Arg::Buf(st.dg.buf(st.esp)),
        ])?;
        q.launch(&st.k_products, &[w, nb], 128)?;

        // 4. hilbert = ifft(H[:demod_len]) (n = demod_len complex).
        ducc_gpu::c2c_inverse(
            &st.dg,
            &st.plan_h,
            &st.sc,
            nb,
            demod_len,
            st.hfil,
            st.hilb,
        )?;

        // 5. rfhpf and EFM real inverses of length n (full half spectra).
        ducc_gpu::c2r(
            &st.dg,
            &st.plan_h,
            st.plan_n.roots(),
            &st.sc,
            st.cch,
            nb,
            n,
            st.rsp,
            st.rreal,
        )?;
        ducc_gpu::c2r(
            &st.dg,
            &st.plan_h,
            st.plan_n.roots(),
            &st.sc,
            st.cch,
            nb,
            n,
            st.esp,
            st.efmreal,
        )?;

        // 6. Discriminator (UCRT atan2), clamp and blanking centre -> f32.
        st.k_clear.args(&[Arg::Buf(&st.flags), Arg::I32(nb as i32)])?;
        q.launch(&st.k_clear, &[nb], 64)?;
        let freq_hz_demod = spec.freq_hz / 2.0;
        let scale = freq_hz_demod / std::f64::consts::TAU;
        let lo = 1_500_000.0;
        let hi = freq_hz_demod * 0.75;
        let centre = spec.filters.fvideo_rfft_centre;
        st.k_disc.args(&[
            Arg::Buf(st.dg.buf(st.hilb)),
            Arg::Buf(st.dg.buf(st.raw)),
            Arg::Buf(st.dg32.buf(st.centred32)),
            Arg::Buf(&st.tbl_hi),
            Arg::Buf(&st.tbl_lo),
            Arg::F64(scale),
            Arg::F64(lo),
            Arg::F64(hi),
            Arg::F64(centre),
            Arg::I32(demod_len as i32),
            Arg::Buf(&st.flags),
        ])?;
        q.launch(&st.k_disc, &[demod_len, nb], 128)?;

        // 7. Single-precision stack: rfft_f32 -> product rows -> batched
        // single-precision real inverse, on the same queue.
        ducc_gpu32::r2c_f32_vec(
            &st.dg32,
            &st.plan32_spass,
            &st.plan32_vpass,
            &st.roots32_fwd,
            &st.sc32,
            nb,
            demod_len,
            st.centred32,
            st.prod32,
            st.spec32,
        )?;
        {
            let k = st.dg32.kernel("video_products32")?;
            k.args(&[
                Arg::Buf(st.dg32.buf(st.spec32)),
                Arg::Buf(st.dg32.buf(st.f_fvideo32)),
                Arg::I32(kh as i32),
                Arg::I32(w as i32),
                Arg::I32(st.channels as i32),
                Arg::Buf(st.dg32.buf(st.prod32)),
            ])?;
            st.dg32.q.launch(k, &[w, nb * st.channels], 128)?;
        }
        ducc_gpu32::c2r_f32(
            &st.dg32,
            &st.plan32_inv,
            &st.roots32_inv,
            &st.sc32,
            st.cch32,
            nb * st.channels,
            n,
            st.prod32,
            st.vout32,
        )?;

        // 8. Cut ranges, as the CPU kernel.
        let (cstart, cend) = kept_range(n, spec, true);
        let clen = cend.saturating_sub(cstart);
        let rstart = (spec.blockcut as i64 - rotdelay).clamp(0, n as i64) as usize;
        let rstop_raw = -((spec.blockcut_end as i64) + rotdelay);
        let rstop = if rstop_raw < 0 {
            (n as i64 + rstop_raw).clamp(0, n as i64)
        } else {
            rstop_raw.clamp(0, n as i64)
        } as usize;
        let rlen = rstop.saturating_sub(rstart);
        st.k_extract.args(&[
            Arg::Buf(st.dg32.buf(st.vout32)),
            Arg::Buf(st.dg32.buf(st.dc)),
            Arg::I32(st.channels as i32),
            Arg::I32(n as i32),
            Arg::I32(cstart as i32),
            Arg::I32(clen as i32),
            Arg::Buf(st.dg.buf(st.rreal)),
            Arg::I32(rstart as i32),
            Arg::I32(rlen as i32),
            Arg::Buf(st.dg.buf(st.raw)),
            Arg::I32(demod_len as i32),
            Arg::Buf(st.dg.buf(st.efmreal)),
            Arg::Buf(&st.out_f[0]),
            Arg::Buf(&st.out_f[1]),
            Arg::Buf(&st.out_f[2]),
            Arg::Buf(&st.out_f[3]),
            Arg::Buf(&st.out_f[4]),
            Arg::Buf(&st.out_f[5]),
            Arg::Buf(&st.out_efm),
        ])?;
        let extract_width = clen.max(rlen);
        if extract_width > 0 {
            q.launch(&st.k_extract, &[extract_width, nb], 128)?;
        }
        // 9. Everything back through the pinned buffer; the flags read below is
        // a blocking read on the same queue, so it also orders the downloads.
        let out_sizes: [usize; 6] = [
            nb * clen * 4,
            nb * clen * 4,
            nb * clen * 4,
            nb * clen * 4,
            nb * clen * 4,
            nb * rlen * 4,
        ];
        let efm_bytes = nb * clen * 2;
        let bin_bytes = nb * 2 * st.audio_run * 16;
        let total: usize = out_sizes.iter().sum::<usize>() + efm_bytes + bin_bytes;
        let mut off_ch = [0usize; 6];
        st.down.ensure(total)?;
        let mut off = 0usize;
        for (i, &sz) in out_sizes.iter().enumerate() {
            off_ch[i] = off;
            q.download(&st.out_f[i], 0, &mut st.down, off, sz)?;
            off += sz;
        }
        let off_efm = off_ch[5] + out_sizes[5];
        let off_bins = off_efm + efm_bytes;
        q.download(&st.out_efm, 0, &mut st.down, off_efm, efm_bytes)?;
        q.download(&st.bins, 0, &mut st.down, off_bins, bin_bytes)?;

        let mut flags = vec![0i32; nb];
        q.read(&st.flags, 0, &mut flags)?;
        let declined: Vec<usize> = flags
            .iter()
            .enumerate()
            .filter(|(_, &f)| f != 0)
            .map(|(i, _)| i)
            .collect();

        let audio_run = st.audio_run;
        let audio_half = st.audio_half;
        let channels = st.channels;
        let bytes: &[u8] = st.down.slice::<u8>(total);

        if !declined.is_empty() && std::env::var_os("LD_GPU_EXACT_FALLBACK").is_some() {
            crate::teeprintln!(
                "GPUFALLBACK blocks {:?} of batch at {}: an atan2 operand the port declines",
                declined.iter().map(|&i| first + i).collect::<Vec<_>>(),
                first
            );
        }

        // One pass over the pinned bytes per block: each channel is decoded
        // (and its audio stage 1 computed) straight into its own Vec, in
        // parallel across the batch.
        let mut res: Vec<BlockDecode> = (0..nb)
            .into_par_iter()
            .map(|b| {
                let f32_ch = |i: usize, len: usize| -> Vec<f32> {
                    let start = off_ch[i] + b * len * 4;
                    f32_vec(&bytes[start..start + len * 4])
                };
                let audio = [0usize, 1].map(|a| {
                    let start = off_bins + (b * 2 + a) * audio_run * 16;
                    let need = audio_half[a] + 1;
                    let raw = &bytes[start..start + need * 16];
                    let owned;
                    let bins: &[Complex64] = match c64_view(raw, need) {
                        Some(v) => v,
                        None => {
                            owned = parse_c64s(raw);
                            &owned[..]
                        }
                    };
                    audio_stage1_half(bins, a, spec, true)
                });
                let e0 = off_efm + b * clen * 2;
                let out = BlockDecode {
                    video: VideoChannels {
                        demod: f32_ch(0, clen),
                        demod_05: f32_ch(1, clen),
                        demod_burst: f32_ch(2, clen),
                        demod_pilot: if channels > 3 {
                            f32_ch(3, clen)
                        } else {
                            Vec::new()
                        },
                        demod_raw: f32_ch(4, clen),
                        audio,
                        efm: i16_vec(&bytes[e0..e0 + clen * 2]),
                        demod_image: Vec::new(),
                    },
                    rfhpf: f32_ch(5, rlen),
                };
                out
            })
            .collect();

        // A declined operand is not approximated: rerun that block on the CPU
        // kernel, which is the reference itself.
        for &i in &declined {
            res[i] = super::demodblock::demod_block_cpu(
                blocks[i].1,
                mtf_level,
                spec,
                true,
                mtf_pow,
                rotdelay,
                blocks[i].0,
                &super::demodblock::DemodExtras::default(),
            );
        }
        Ok(res)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimized::ucrt_atan2;

    /// The device's discriminator must reproduce the CPU's `atan2` bits.
    ///
    /// `LD_GPU_PROBE=1` runs it (there is no GPU on CI).
    #[test]
    #[ignore]
    fn device_discriminator_matches_ucrt_atan2() {
        if std::env::var_os("LD_GPU_PROBE").is_none() {
            return;
        }
        let n = 16384usize;
        let gpu = Gpu::get().expect("OpenCL device");
        let mut dg = DuccGpu::new(&gpu).expect("harness");
        let ks = gpu
            .kernels(SOURCE, "", &["discriminate80"])
            .expect("discriminate kernel");
        let k = &ks[0];
        let mut dg32 = DuccGpu32::new(&gpu).expect("f32 harness");
        let centred = dg32.alloc(n * 4).expect("centred");

        let mut s = 0x0ddc_0ffe_e123_4567u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut row: Vec<Complex64> = Vec::with_capacity(n);
        for i in 0..n {
            let mag = if i % 4 == 3 { 1e-7 } else { 1e-2 } * (0.5 + next());
            let phase = next() * std::f64::consts::TAU;
            row.push(Complex64::new(mag * phase.cos(), mag * phase.sin()));
        }

        let hilb = dg.alloc(n * 16).expect("hilb");
        let hilb_bad = dg.alloc(n * 16).expect("hilb_bad");
        let raw = dg.alloc(n * 8).expect("raw");
        let flags = gpu.buffer(4).expect("flags");
        let tbl_hi = gpu.buffer(std::mem::size_of_val(&ATAN_TBL_HI)).expect("tbl_hi");
        let tbl_lo = gpu.buffer(std::mem::size_of_val(&ATAN_TBL_LO)).expect("tbl_lo");
        let q = &dg.q;
        q.write(&tbl_hi, 0, &ATAN_TBL_HI[..]).expect("write tbl_hi");
        q.write(&tbl_lo, 0, &ATAN_TBL_LO[..]).expect("write tbl_lo");
        q.write(&flags, 0, &[0i32]).expect("write flags");
        dg.write(hilb, &row[..]).expect("write hilb");

        let scale = 20_000_000.0 / std::f64::consts::TAU;
        let (lo, hi) = (1_500_000.0, 20_000_000.0 * 0.75);
        let centre = 8_000_000.0;
        k.args(&[
            Arg::Buf(dg.buf(hilb)),
            Arg::Buf(dg.buf(raw)),
            Arg::Buf(dg32.buf(centred)),
            Arg::Buf(&tbl_hi),
            Arg::Buf(&tbl_lo),
            Arg::F64(scale),
            Arg::F64(lo),
            Arg::F64(hi),
            Arg::F64(centre),
            Arg::I32(n as i32),
            Arg::Buf(&flags),
        ])
        .expect("args");
        q.launch(k, &[n, 1], 128).expect("launch");
        let mut got = vec![0.0f64; n];
        dg.read(raw, &mut got).expect("read raw");
        let mut got_f = vec![0.0f32; n];
        q.read(dg32.buf(centred), 0, &mut got_f).expect("read centred");
        let mut fl = [0i32; 1];
        q.read(&flags, 0, &mut fl[..]).expect("read flags");
        q.finish().expect("finish");
        assert_eq!(fl[0], 0, "the operand set left the port's covered class");

        let mut bad = 0usize;
        let mut first_bad = None;
        for i in 1..n {
            let (a, b) = (row[i].re, row[i].im);
            let (c, d) = (row[i - 1].re, -row[i - 1].im);
            let pre = a * c - b * d;
            let pim = a * d + b * c;
            let r = ucrt_atan2::atan2(pim, pre).expect("declined on the CPU");
            let v = if r < 0.0 {
                (r + std::f64::consts::TAU) * scale
            } else {
                r * scale
            };
            let want = v;
            let want_f = (v.clamp(lo, hi) - centre) as f32;
            if got[i].to_bits() != want.to_bits() || got_f[i].to_bits() != want_f.to_bits() {
                bad += 1;
                first_bad.get_or_insert(i);
            }
        }
        assert_eq!(got[0].to_bits(), 0.0f64.to_bits(), "demod[0] must stay 0");
        assert_eq!(
            got_f[0].to_bits(),
            ((0.0f64.clamp(lo, hi) - centre) as f32).to_bits(),
            "centred[0] must be (0 - centre) as f32"
        );
        assert_eq!(
            bad, 0,
            "device discriminator differs at {bad} of {n} samples (first {first_bad:?})"
        );

        // A NaN operand is outside the UCRT port's covered class: the kernel
        // must set the block's declined flag so `batch` reruns it on the CPU.
        let mut bad_row = row.clone();
        bad_row[1] = Complex64::new(f64::NAN, 0.0);
        q.write(&flags, 0, &[0i32]).expect("reset flags");
        dg.write(hilb_bad, &bad_row[..]).expect("write hilb_bad");
        k.args(&[
            Arg::Buf(dg.buf(hilb_bad)),
            Arg::Buf(dg.buf(raw)),
            Arg::Buf(dg32.buf(centred)),
            Arg::Buf(&tbl_hi),
            Arg::Buf(&tbl_lo),
            Arg::F64(scale),
            Arg::F64(lo),
            Arg::F64(hi),
            Arg::F64(centre),
            Arg::I32(n as i32),
            Arg::Buf(&flags),
        ])
        .expect("args bad");
        q.launch(k, &[n, 1], 128).expect("launch bad");
        let mut fl_bad = [0i32; 1];
        q.read(&flags, 0, &mut fl_bad[..]).expect("read flags bad");
        q.finish().expect("finish bad");
        assert_ne!(fl_bad[0], 0, "a declined atan2 operand must set the block flag");
        assert!(ucrt_atan2::atan2(f64::NAN, 1.0).is_none());
    }
}
