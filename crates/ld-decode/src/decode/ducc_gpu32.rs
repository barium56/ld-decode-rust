//! Single-precision ducc transform replica for `--gpu` (ld-decode 8.0).
//!
//! The 8.0 demodulator keeps the second-stage video filter stack in single
//! precision: `rfft_f32` of the half-rate, blanking-centred demod and a batched
//! single-precision real inverse for the video channels. These are ducc float
//! plans (`rfftp_complexify<float>`), whose structure is the same as the double
//! plans in [`super::ducc_plan`] but with every twiddle rounded to `float` and
//! every butterfly operation done in single precision.
//!
//! Two consequences make this a separate device harness rather than a flag on
//! `ducc_gpu`:
//!
//! * twiddles: `UnityRoots<float>` evaluates its two table factors in double
//!   and casts the product to float, so a pass's `wa` table is simply the
//!   double plan's twiddle cast to `f32`; the outer `rfftp_complexify` roots are
//!   likewise `UnityRoots(n)` values cast to `f32`;
//! * arithmetic: the kernels must use `float`/`float2` with no double promotion
//!   (all constants carry an `f` suffix) and `FP_CONTRACT OFF`, matching the
//!   baseline-SSE2 scalar ducc build bit for bit.
//!
//! The plan shapes the 8.0 kernel issues are `c2c(8192)` (the inner transform
//! of `rfft_f32` at 16384) and `c2c(16384)` (the inner transform of the
//! 32768-point single-precision real inverse). Both are covered by the same
//! generic pass/packet kernels as the double harness.

use anyhow::{bail, Result};

use super::ducc_plan::{Body, C2cPlan, Kind, Node, UnityRoots};
use crate::opencl::{Arg, Buffer, Gpu, Kernel, Queue};

const SOURCE: &str = r#"
#pragma OPENCL FP_CONTRACT OFF

#define HSQT2F 0.707106781186547524400844362104849f

inline float2 fadd(float2 a, float2 b) { return (float2)(a.x+b.x, a.y+b.y); }
inline float2 fsub(float2 a, float2 b) { return (float2)(a.x-b.x, a.y-b.y); }
inline float2 fmul(float2 a, float2 b)
{ return (float2)(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }

inline void rot90f(float2 *a, int fwd)
{ float t = a->x; if (fwd) { a->x = a->y; a->y = -t; } else { a->x = -a->y; a->y = t; } }

inline void rot45f(float2 *a, int fwd)
{
  float t = a->x;
  if (fwd) { a->x = HSQT2F*(a->x + a->y); a->y = HSQT2F*(a->y - t); }
  else     { a->x = HSQT2F*(a->x - a->y); a->y = HSQT2F*(a->y + t); }
}

inline void rot135f(float2 *a, int fwd)
{
  float t = a->x;
  if (fwd) { a->x = HSQT2F*(a->y - a->x); a->y = HSQT2F*(-t - a->y); }
  else     { a->x = HSQT2F*(-a->x - a->y); a->y = HSQT2F*(t - a->y); }
}

inline void pmif(float2 *a, float2 *b)
{ float2 t = *a; *a = fadd(t, *b); *b = fsub(t, *b); }

inline float2 smulf(float2 v, float2 w, int fwd)
{
  if (fwd) return (float2)(v.x*w.x + v.y*w.y, v.y*w.x - v.x*w.y);
  return (float2)(v.x*w.x - v.y*w.y, v.x*w.y + v.y*w.x);
}

inline void bf8(float2 *v, float2 *o, int fwd, __global const float2 *wa)
{
  float2 a0, a1, a2, a3, a4, a5, a6, a7;
  a1 = fadd(v[1], v[5]);
  a5 = fsub(v[1], v[5]);
  a3 = fadd(v[3], v[7]);
  a7 = fsub(v[3], v[7]);
  rot90f(&a7, fwd);
  pmif(&a1, &a3);
  rot90f(&a3, fwd);
  pmif(&a5, &a7);
  rot45f(&a5, fwd);
  rot135f(&a7, fwd);
  a0 = fadd(v[0], v[4]);
  a4 = fsub(v[0], v[4]);
  a2 = fadd(v[2], v[6]);
  a6 = fsub(v[2], v[6]);
  if (wa == 0)
  {
    o[0] = fadd(fadd(a0, a2), a1);
    o[4] = fsub(fadd(a0, a2), a1);
    o[2] = fadd(fsub(a0, a2), a3);
    o[6] = fsub(fsub(a0, a2), a3);
    rot90f(&a6, fwd);
    o[1] = fadd(fadd(a4, a6), a5);
    o[5] = fsub(fadd(a4, a6), a5);
    o[3] = fadd(fsub(a4, a6), a7);
    o[7] = fsub(fsub(a4, a6), a7);
  }
  else
  {
    pmif(&a0, &a2);
    o[0] = fadd(a0, a1);
    o[4] = smulf(fsub(a0, a1), wa[3], fwd);
    o[2] = smulf(fadd(a2, a3), wa[1], fwd);
    o[6] = smulf(fsub(a2, a3), wa[5], fwd);
    rot90f(&a6, fwd);
    pmif(&a4, &a6);
    o[1] = smulf(fadd(a4, a5), wa[0], fwd);
    o[5] = smulf(fsub(a4, a5), wa[4], fwd);
    o[3] = smulf(fadd(a6, a7), wa[2], fwd);
    o[7] = smulf(fsub(a6, a7), wa[6], fwd);
  }
}

inline void bf4(float2 *v, float2 *o, int fwd, __global const float2 *wa)
{
  float2 t2 = fadd(v[0], v[2]);
  float2 t1 = fsub(v[0], v[2]);
  float2 t3 = fadd(v[1], v[3]);
  float2 t4 = fsub(v[1], v[3]);
  rot90f(&t4, fwd);
  if (wa == 0)
  {
    o[0] = fadd(t2, t3);
    o[1] = fadd(t1, t4);
    o[2] = fsub(t2, t3);
    o[3] = fsub(t1, t4);
  }
  else
  {
    o[0] = fadd(t2, t3);
    o[1] = smulf(fadd(t1, t4), wa[0], fwd);
    o[2] = smulf(fsub(t2, t3), wa[1], fwd);
    o[3] = smulf(fsub(t1, t4), wa[2], fwd);
  }
}

#define PASS_BODY(RADIX, BF)                                                  \
  int t = get_global_id(0);                                                   \
  int blk = t / per_block;                                                    \
  int u = t - blk * per_block;                                                \
  int base = blk * ip;                                                        \
  float2 v[RADIX];                                                            \
  float2 o[RADIX];                                                            \
  int b;                                                                      \
  if (l1 == 1) {                                                              \
    int i = u;                                                                \
    for (b = 0; b < RADIX; b++) v[b] = src[base + i + ido*b];                 \
    BF(v, o, fwd, i == 0 ? 0 : wa + (i-1)*(RADIX-1));                         \
    for (b = 0; b < RADIX; b++) dst[base + i + ido*b] = o[b];                 \
  } else if (ido == 1) {                                                      \
    int k = u;                                                                \
    for (b = 0; b < RADIX; b++) v[b] = src[base + b + RADIX*k];               \
    BF(v, o, fwd, 0);                                                         \
    for (b = 0; b < RADIX; b++) dst[base + k + l1*b] = o[b];                  \
  } else {                                                                    \
    int i = u % ido;                                                          \
    int k = u / ido;                                                          \
    for (b = 0; b < RADIX; b++) v[b] = src[base + i + ido*(b + RADIX*k)];     \
    BF(v, o, fwd, i == 0 ? 0 : wa + (i-1)*(RADIX-1));                         \
    for (b = 0; b < RADIX; b++) dst[base + i + ido*(k + l1*b)] = o[b];        \
  }

__kernel void fft_pass8(__global const float2 *src, __global float2 *dst,
                        __global const float2 *wa, int ip, int l1, int ido,
                        int fwd, int per_block)
{ PASS_BODY(8, bf8) }

__kernel void fft_pass4(__global const float2 *src, __global float2 *dst,
                        __global const float2 *wa, int ip, int l1, int ido,
                        int fwd, int per_block)
{ PASS_BODY(4, bf4) }

__kernel void fft_pass2(__global const float2 *src, __global float2 *dst,
                        __global const float2 *wa, int ip, int l1, int ido,
                        int fwd, int per_block)
{
  int t = get_global_id(0);
  int blk = t / per_block;
  int u = t - blk * per_block;
  int base = blk * ip;
  if (l1 == 1) {
    int i = u;
    float2 x0 = src[base + i];
    float2 x1 = src[base + i + ido];
    dst[base + i] = fadd(x0, x1);
    dst[base + i + ido] = (i == 0) ? fsub(x0, x1) : smulf(fsub(x0, x1), wa[i-1], fwd);
  } else if (ido == 1) {
    int k = u;
    float2 x0 = src[base + 2*k];
    float2 x1 = src[base + 2*k + 1];
    dst[base + k] = fadd(x0, x1);
    dst[base + k + l1] = fsub(x0, x1);
  } else {
    int i = u % ido;
    int k = u / ido;
    int at = base + i + ido*2*k;
    float2 x0 = src[at];
    float2 x1 = src[at + ido];
    int ot = base + i + ido*k;
    dst[ot] = fadd(x0, x1);
    dst[ot + ido*l1] = (i == 0) ? fsub(x0, x1) : smulf(fsub(x0, x1), wa[i-1], fwd);
  }
}

__kernel void node_gather(__global const float2 *src, __global float2 *dst,
                          int ip, int ido, int stride)
{
  int per = ido * ip;
  int g = get_global_id(0);
  int blk = g / per;
  int t = g - blk * per;
  int i = t / ip;
  int m = t - i * ip;
  dst[blk*stride + i*ip + m] = src[blk*stride + i + ido*m];
}

// Outer twiddles use the flat `roots[idx]` table (UnityRoots<n>::operator[]
// cast to float), so no two-table product is needed here.
__kernel void node_scatter(__global const float2 *src, __global float2 *dst,
                           __global const float2 *roots,
                           int rfct, int ip, int ido, int fwd, int stride)
{
  int per = ido * ip;
  int g = get_global_id(0);
  int blk = g / per;
  int t = g - blk * per;
  int i = t / ip;
  int m = t - i * ip;
  float2 val = src[blk*stride + i*ip + m];
  if (i != 0 && m != 0)
    val = smulf(val, roots[rfct*m*i], fwd);
  dst[blk*stride + i + ido*m] = val;
}

__kernel void node_transpose(__global const float2 *src, __global float2 *dst,
                             int ip, int l1, int stride)
{
  int per = l1 * ip;
  int g = get_global_id(0);
  int blk = g / per;
  int t = g - blk * per;
  int n = t / ip;
  int m = t - n * ip;
  dst[blk*stride + n + m*l1] = src[blk*stride + n*ip + m];
}

// rfftp_complexify<float>, inverse: half spectrum rows (n/2+1) -> half-length
// complex rows (n/2).
__kernel void c2r_pre_r_f32(__global const float2 *sp, __global float2 *cch,
                            __global const float2 *roots, int n)
{
  int nh = n >> 1;
  int w = nh + 1;
  int g = get_global_id(0);
  int blk = g / nh;
  int i = g - blk * nh;
  int sb = blk * w;
  int cb = blk * nh;
  if (i == 0)
  {
    cch[cb] = (float2)(sp[sb].x + sp[sb + nh].x, sp[sb].x - sp[sb + nh].x);
    return;
  }
  int xi = nh - i;
  if (i > xi) return;
  float2 t1 = sp[sb + i];
  float2 t2 = (float2)(sp[sb + xi].x, -sp[sb + xi].y);
  float2 xe = fadd(t1, t2);
  float2 xo = fmul(fsub(t1, t2), roots[i]);
  cch[cb + i] = (float2)(xe.x - xo.y, xe.y + xo.x);
  cch[cb + xi] = (float2)(xe.x + xo.y, -xe.y + xo.x);
}

__kernel void c2r_scale_f32(__global const float2 *src, __global float2 *dst,
                            int count, float fct)
{
  int t = get_global_id(0);
  if (t >= count) return;
  float2 v = src[t];
  dst[t] = (float2)(v.x*fct, v.y*fct);
}

// Single-precision complex multiply with numpy's FMA arithmetic (one rounded
// product plus one fused multiply-add per component).
inline float2 npcmul32(float2 a, float2 b)
{ return (float2)(fma(a.x, b.x, -(a.y*b.y)), fma(a.x, b.y, a.y*b.x)); }

// The post-demod video product for one channel row: padded half spectrum
// (rows stride `padded`) = spectrum * filter, zero padded past `kh` bins.
__kernel void video_products32(__global const float2 *spec, __global const float2 *f,
                               int kh, int padded, int channels,
                               __global float2 *prod)
{
  int i = get_global_id(0);
  int bc = get_global_id(1);
  if (i >= padded) return;
  int b = bc / channels;
  int c = bc - b * channels;
  size_t o = (size_t)bc * padded + i;
  if (i < kh)
    prod[o] = npcmul32(spec[(size_t)b * kh + i], f[(size_t)c * kh + i]);
  else
    prod[o] = (float2)(0.0f, 0.0f);
}

// cfftp_vecpass<4,float> de-SIMDify: `src` has four contiguous rows of
// `ip/4` complex values per block (one row per SIMD lane); write lane `j` of
// position `i` to position `i*4+j` of the block's `ip`-point row.
__kernel void vec_untranspose_f32(__global const float2 *src, __global float2 *dst,
                                  int ip)
{
  int g = get_global_id(0);
  int blk = g / ip;
  int t = g - blk * ip;
  int i = t >> 2;
  int j = t & 3;
  int len = ip >> 2;
  dst[(size_t)blk * ip + t] = src[(size_t)(blk * 4 + j) * len + i];
}

// rfftp_complexify<float>, forward: half-length complex rows (n/2) ->
// half spectrum rows (n/2+1) written with row stride n/2+1.
__kernel void r2c_post_f32(__global const float2 *res, __global float2 *sp,
                           __global const float2 *roots, int n)
{
  int nh = n >> 1;
  int w = nh + 1;
  int g = get_global_id(0);
  int blk = g / w;
  int i = g - blk * w;
  int rb = blk * nh;
  int sb = blk * w;
  if (i == 0)
  {
    sp[sb] = (float2)(res[rb].x + res[rb].y, 0.0f);
    return;
  }
  if (i == nh)
  {
    sp[sb + nh] = (float2)(res[rb].x - res[rb].y, 0.0f);
    return;
  }
  int xi = nh - i;
  if (i > xi) return;
  float2 ri = res[rb + i];
  float2 rxi = res[rb + xi];
  float2 xe = (float2)(ri.x + rxi.x, ri.y - rxi.y);
  float2 tw = roots[i];
  float2 t = (float2)(ri.y + rxi.y, rxi.x - ri.x);
  float2 xo = (float2)(t.x*tw.x + t.y*tw.y, t.x*(-tw.y) + t.y*tw.x);
  sp[sb + i] = (float2)(0.5f*(xe.x + xo.x), 0.5f*(xe.y + xo.y));
  sp[sb + xi] = (float2)(0.5f*(xe.x - xo.x), 0.5f*(xo.y - xe.y));
}
"#;

/// One kernel argument for the single-precision harness.
pub(super) enum A {
    Buf(usize),
    Int(i32),
    Flt(f32),
}

/// The single-precision transform harness (own OpenCL queue and buffers).
pub(super) struct DuccGpu32 {
    pub q: Queue,
    kernels: Vec<(&'static str, Kernel)>,
    mems: Vec<Buffer>,
    _gpu: std::sync::Arc<Gpu>,
}

impl DuccGpu32 {
    #[cfg(test)]
    pub fn new(gpu: &std::sync::Arc<Gpu>) -> Result<Self> {
        Self::new_with_queue(gpu, gpu.queue()?)
    }

    /// Build the harness on a caller-supplied queue (e.g. the f64 harness's),
    /// so single- and double-precision kernels run in order on one queue.
    pub fn new_with_queue(gpu: &std::sync::Arc<Gpu>, q: Queue) -> Result<Self> {
        let names = [
            "fft_pass8",
            "fft_pass4",
            "fft_pass2",
            "node_gather",
            "node_scatter",
            "node_transpose",
            "c2r_pre_r_f32",
            "c2r_scale_f32",
            "r2c_post_f32",
            "vec_untranspose_f32",
            "video_products32",
        ];
        let kernels = gpu
            .kernels(SOURCE, "", &names)?
            .into_iter()
            .zip(names)
            .map(|(k, n)| (n, k))
            .collect();
        Ok(Self {
            q,
            kernels,
            mems: Vec::new(),
            _gpu: std::sync::Arc::clone(gpu),
        })
    }

    pub(super) fn kernel(&self, name: &str) -> Result<&Kernel> {
        match self.kernels.iter().find(|(n, _)| *n == name) {
            Some((_, k)) => Ok(k),
            None => bail!("no f32 kernel `{name}`"),
        }
    }

    pub fn alloc(&mut self, bytes: usize) -> Result<usize> {
        let b = self._gpu.buffer(bytes)?;
        self.mems.push(b);
        Ok(self.mems.len() - 1)
    }

    pub fn buf(&self, idx: usize) -> &Buffer {
        &self.mems[idx]
    }

    pub fn write<T: Copy>(&mut self, idx: usize, data: &[T]) -> Result<()> {
        self.q.write(&self.mems[idx], 0, data)
    }

    pub fn dispatch(&self, name: &str, global: usize, args: &[A]) -> Result<()> {
        let k = self.kernel(name)?;
        let mut bound = Vec::with_capacity(args.len());
        for a in args {
            bound.push(match a {
                A::Buf(i) => Arg::Buf(&self.mems[*i]),
                A::Int(v) => Arg::I32(*v),
                A::Flt(v) => Arg::F32(*v),
            });
        }
        k.args(&bound)?;
        self.q.launch_exact(k, &[global])
    }
}

/// Flat `UnityRoots<n>` values cast to float, as `UnityRoots<float>::operator[]`
/// returns them (the two-factor product is evaluated in double, then cast).
pub(super) struct RootsFlat32 {
    pub buf: usize,
}

impl RootsFlat32 {
    pub fn upload(dg: &mut DuccGpu32, roots: &UnityRoots) -> Result<Self> {
        let mut vals: Vec<[f32; 2]> = Vec::with_capacity(roots.len() + 1);
        for i in 0..=roots.len() {
            let c = roots.get(i);
            vals.push([c.0 as f32, c.1 as f32]);
        }
        let buf = dg.alloc(vals.len() * 8)?;
        dg.write(buf, &vals)?;
        Ok(Self { buf })
    }
}

struct PassDev32 {
    radix: usize,
    l1: usize,
    ido: usize,
    wa: usize,
}

struct NodeDev32 {
    ip: usize,
    l1: usize,
    ido: usize,
    rfct: usize,
    passes: Vec<PassDev32>,
    children: Option<(usize, usize)>,
}

fn build_dev(dg: &mut DuccGpu32, nodes: &mut Vec<NodeDev32>, node: &Node) -> Result<usize> {
    let slot = nodes.len();
    nodes.push(NodeDev32 {
        ip: node.ip,
        l1: node.l1,
        ido: node.ido,
        rfct: node.rfct,
        passes: Vec::new(),
        children: None,
    });
    match &node.body {
        Body::Chain(passes) => {
            let mut pd = Vec::with_capacity(passes.len());
            for p in passes {
                let radix = match p.kind {
                    Kind::P8 => 8,
                    Kind::P4 => 4,
                    Kind::P2 => 2,
                };
                let wa_bytes = p.wa.len().max(1) * 8;
                let wa = dg.alloc(wa_bytes)?;
                if !p.wa.is_empty() {
                    let vals: Vec<[f32; 2]> =
                        p.wa.iter().map(|&(re, im)| [re as f32, im as f32]).collect();
                    dg.write(wa, &vals)?;
                }
                pd.push(PassDev32 {
                    radix,
                    l1: p.l1,
                    ido: p.ido,
                    wa,
                });
            }
            nodes[slot].passes = pd;
        }
        Body::Packets(a, b) => {
            let ia = build_dev(dg, nodes, a)?;
            let ib = build_dev(dg, nodes, b)?;
            nodes[slot].children = Some((ia, ib));
        }
    }
    Ok(slot)
}

/// A single-precision complex plan resident on the device.
pub(super) struct PlanDev32 {
    nodes: Vec<NodeDev32>,
    pub roots: RootsFlat32,
    root: usize,
    n: usize,
}

impl PlanDev32 {
    pub fn build(dg: &mut DuccGpu32, plan: &C2cPlan) -> Result<Self> {
        let roots = RootsFlat32::upload(dg, plan.roots())?;
        let mut nodes = Vec::new();
        let root = build_dev(dg, &mut nodes, &plan.root)?;
        Ok(Self {
            nodes,
            roots,
            root,
            n: plan.n,
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }
}

/// Scratch buffers for the single-precision plan harness (complex<float>
/// elements, 8 bytes each).
pub(super) struct Scratch32 {
    pub g: usize,
    pub h: usize,
    pub i: usize,
    pub o: usize,
}

impl Scratch32 {
    pub fn alloc(dg: &mut DuccGpu32, rows_max: usize, n: usize) -> Result<Self> {
        let bytes = rows_max * n * 8;
        Ok(Self {
            g: dg.alloc(bytes)?,
            h: dg.alloc(bytes)?,
            i: dg.alloc(bytes)?,
            o: dg.alloc(bytes)?,
        })
    }
}

fn dev_chain(
    dg: &DuccGpu32,
    nodes: &[NodeDev32],
    sc: &Scratch32,
    slot: usize,
    bt: usize,
    fwd: bool,
    src: usize,
) -> Result<usize> {
    let node = &nodes[slot];
    let mut cur = src;
    // Keep the ping-pong partner distinct from the source even when the
    // source lives in scratch (the vecpass `vpass` runs over `spass`'s result
    // and starts with an in-place radix-8 pass).
    let mut other = if src == sc.h { sc.i } else { sc.h };
    for p in &node.passes {
        let in_place = p.radix == 8 && p.l1 == 1;
        let out = if in_place { cur } else { other };
        let name = match p.radix {
            8 => "fft_pass8",
            4 => "fft_pass4",
            _ => "fft_pass2",
        };
        let global = bt * (node.ip / p.radix);
        dg.dispatch(
            name,
            global,
            &[
                A::Buf(cur),
                A::Buf(out),
                A::Buf(p.wa),
                A::Int(node.ip as i32),
                A::Int(p.l1 as i32),
                A::Int(p.ido as i32),
                A::Int(if fwd { 1 } else { 0 }),
                A::Int((p.l1 * p.ido) as i32),
            ],
        )?;
        if !in_place {
            cur = out;
            other = if other == sc.h { sc.i } else { sc.h };
        } else if cur == sc.h {
            // In-place pass leaves the buffer where it is.
        }
    }
    Ok(cur)
}

fn dev_node(
    dg: &DuccGpu32,
    plan: &PlanDev32,
    sc: &Scratch32,
    bt: usize,
    fwd: bool,
    src: usize,
) -> Result<usize> {
    dev_node_at(dg, &plan.nodes, &plan.roots, sc, plan.root, bt, fwd, src)
}

fn dev_node_at(
    dg: &DuccGpu32,
    nodes: &[NodeDev32],
    roots: &RootsFlat32,
    sc: &Scratch32,
    slot: usize,
    bt: usize,
    fwd: bool,
    src: usize,
) -> Result<usize> {
    let node = &nodes[slot];
    let Some((ia, ib)) = node.children else {
        return dev_chain(dg, nodes, sc, slot, bt, fwd, src);
    };
    let (a, b) = (&nodes[ia], &nodes[ib]);
    if a.l1 != 1 || b.ido != 1 {
        bail!("unexpected f32 packet layout ({} / {})", a.l1, b.ido);
    }
    dg.dispatch(
        "node_gather",
        bt * a.ido * a.ip,
        &[
            A::Buf(src),
            A::Buf(sc.g),
            A::Int(a.ip as i32),
            A::Int(a.ido as i32),
            A::Int(node.ip as i32),
        ],
    )?;
    let res_a = dev_chain(dg, nodes, sc, ia, bt * a.ido, fwd, sc.g)?;
    // A child chain with an even number of passes can end in `sc.i`; scatter
    // into the other scratch slot so source and destination never alias.
    let scatter = if res_a == sc.i { sc.o } else { sc.i };
    dg.dispatch(
        "node_scatter",
        bt * a.ido * a.ip,
        &[
            A::Buf(res_a),
            A::Buf(scatter),
            A::Buf(roots.buf),
            A::Int(node.rfct as i32),
            A::Int(a.ip as i32),
            A::Int(a.ido as i32),
            A::Int(if fwd { 1 } else { 0 }),
            A::Int(node.ip as i32),
        ],
    )?;
    let res_b = dev_chain(dg, nodes, sc, ib, bt * b.l1, fwd, scatter)?;
    // Keep the transpose output distinct from its source as well; `scatter`
    // has been consumed by now, so either scratch slot is free for the result.
    let out = if res_b == sc.i { sc.o } else { sc.i };
    dg.dispatch(
        "node_transpose",
        bt * b.l1 * b.ip,
        &[
            A::Buf(res_b),
            A::Buf(out),
            A::Int(b.ip as i32),
            A::Int(b.l1 as i32),
            A::Int(node.ip as i32),
        ],
    )?;
    Ok(out)
}

/// `rfft_f32` as the 1-D ducc entry actually computes it: the inner c2c has
/// `vectorize=true`, so it takes `cfftp_vecpass<4,float>` (`spass` radix-4
/// stride pass over the whole length, then the `vpass` sub-transform on four
/// lanes) rather than the scalar multipass chain. `tmp` must hold at least
/// `rows*(n/2)` complex values and is used for the de-SIMDified result.
#[allow(clippy::too_many_arguments)]
pub(super) fn r2c_f32_vec(
    dg: &DuccGpu32,
    plan_spass: &PlanDev32,
    plan_vpass: &PlanDev32,
    outer: &RootsFlat32,
    sc: &Scratch32,
    rows: usize,
    n: usize,
    src: usize,
    tmp: usize,
    dst: usize,
) -> Result<()> {
    let nh = n / 2;
    let w = nh + 1;
    let sp = dev_node(dg, plan_spass, sc, rows, true, src)?;
    let vp = dev_node(dg, plan_vpass, sc, rows * 4, true, sp)?;
    dg.dispatch(
        "vec_untranspose_f32",
        rows * nh,
        &[A::Buf(vp), A::Buf(tmp), A::Int(nh as i32)],
    )?;
    dg.dispatch(
        "r2c_post_f32",
        rows * w,
        &[
            A::Buf(tmp),
            A::Buf(dst),
            A::Buf(outer.buf),
            A::Int(n as i32),
        ],
    )
}

/// Batched `irfft_f32` (ducc `c2r<float>`): `rows` half spectra of `n/2+1`
/// complex<float> -> `rows` real rows of `n` floats, scaled by `1/n` in float.
#[allow(clippy::too_many_arguments)]
pub(super) fn c2r_f32(
    dg: &DuccGpu32,
    plan_half: &PlanDev32,
    outer: &RootsFlat32,
    sc: &Scratch32,
    cch: usize,
    rows: usize,
    n: usize,
    sp: usize,
    dst: usize,
) -> Result<()> {
    let nh = n / 2;
    if plan_half.n() != nh {
        bail!("f32 c2r plan is for n={}, expected {nh}", plan_half.n());
    }
    dg.dispatch(
        "c2r_pre_r_f32",
        rows * nh,
        &[
            A::Buf(sp),
            A::Buf(cch),
            A::Buf(outer.buf),
            A::Int(n as i32),
        ],
    )?;
    let res = dev_node(dg, plan_half, sc, rows, false, cch)?;
    let total = rows * nh;
    dg.dispatch(
        "c2r_scale_f32",
        total,
        &[
            A::Buf(res),
            A::Buf(dst),
            A::Int(total as i32),
            A::Flt(1.0f32 / n as f32),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_ducc;
    use crate::opencl::Gpu;
    use rustfft::num_complex::Complex32;

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed | 1;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        }
    }

    /// Device `rfft_f32` (16384 real -> 8193 complex) must match ducc's CPU
    /// transform bit for bit. `LD_GPU_PROBE=1` runs it (no GPU on CI).
    #[test]
    fn device_rfft_f32_matches_ffi_ducc() {
        if std::env::var_os("LD_GPU_PROBE").is_none() {
            return;
        }
        let n = 16384usize;
        let w = n / 2 + 1;
        let gpu = Gpu::get().expect("OpenCL device");
        let mut dg = DuccGpu32::new(&gpu).expect("f32 harness");
        let (ps, pv) = C2cPlan::vecpass4(n / 2);
        let plan_s = PlanDev32::build(&mut dg, &ps).expect("spass plan");
        let plan_v = PlanDev32::build(&mut dg, &pv).expect("vpass plan");
        let outer = RootsFlat32::upload(&mut dg, &UnityRoots::new(n)).expect("roots");
        let sc = Scratch32::alloc(&mut dg, 2, n / 2).expect("scratch");
        let src = dg.alloc(2 * n * 4).expect("src");
        let tmp = dg.alloc(2 * w * 8).expect("tmp");
        let dst = dg.alloc(2 * w * 8).expect("dst");

        let mut next = lcg(0x1234_5678);
        let x0: Vec<f32> = (0..n).map(|_| next()).collect();
        let x1: Vec<f32> = (0..n).map(|_| next()).collect();
        let mut both = Vec::with_capacity(2 * n);
        both.extend_from_slice(&x0);
        both.extend_from_slice(&x1);
        dg.write(src, &both).expect("write src");
        r2c_f32_vec(&dg, &plan_s, &plan_v, &outer, &sc, 2, n, src, tmp, dst).expect("r2c_f32_vec");
        let mut got = vec![[0.0f32; 2]; 2 * w];
        dg.q.read(dg.buf(dst), 0, &mut got).expect("read dst");
        dg.q.finish().expect("finish");
        for (ri, x) in [&x0, &x1].into_iter().enumerate() {
            let want = ffi_ducc::rfft_f32(x);
            let mut bad = 0usize;
            for k in 0..w {
                let g = Complex32::new(got[ri * w + k][0], got[ri * w + k][1]);
                if g.re.to_bits() != want[k].re.to_bits() || g.im.to_bits() != want[k].im.to_bits() {
                    if bad < 3 {
                        eprintln!("rfft_f32 row {ri} bin {k}: got {g:?} want {:?}", want[k]);
                    }
                    bad += 1;
                }
            }
            assert_eq!(bad, 0, "rfft_f32 row {ri}: {bad}/{w} bins differ");
        }
    }

    /// Device `irfft_f32` batch (32768, padded half spectrum) must match ducc's
    /// CPU `c2r<float>` bit for bit.
    #[test]
    fn device_irfft_f32_matches_ffi_ducc() {
        if std::env::var_os("LD_GPU_PROBE").is_none() {
            return;
        }
        let n = 32768usize;
        let nh = n / 2;
        let w = nh + 1;
        let kh = n / 4 + 1;
        let gpu = Gpu::get().expect("OpenCL device");
        let mut dg = DuccGpu32::new(&gpu).expect("f32 harness");
        let plan = PlanDev32::build(&mut dg, &C2cPlan::new(nh)).expect("plan");
        let outer = RootsFlat32::upload(&mut dg, &UnityRoots::new(n)).expect("roots");
        let sc = Scratch32::alloc(&mut dg, 2, nh).expect("scratch");
        let src = dg.alloc(2 * w * 8).expect("src");
        let cch = dg.alloc(2 * nh * 8).expect("cch");
        let dst = dg.alloc(2 * n * 4).expect("dst");

        let mut next = lcg(0xabcd_ef01);
        let mut rows: Vec<Complex32> = Vec::with_capacity(2 * w);
        for r in 0..2 {
            for k in 0..w {
                if k < kh {
                    rows.push(Complex32::new(next(), next()));
                } else {
                    rows.push(Complex32::new(0.0, 0.0));
                }
            }
            let _ = r;
        }
        let flat: Vec<[f32; 2]> = rows.iter().map(|c| [c.re, c.im]).collect();
        dg.write(src, &flat).expect("write src");
        c2r_f32(&dg, &plan, &outer, &sc, cch, 2, n, src, dst).expect("c2r_f32");
        let mut got = vec![0.0f32; 2 * n];
        dg.q.read(dg.buf(dst), 0, &mut got).expect("read dst");
        dg.q.finish().expect("finish");
        for r in 0..2 {
            let row = &rows[r * w..(r + 1) * w];
            let mut want = vec![0.0f32; n];
            ffi_ducc::irfft_f32_batch_rows_strided(1, n, row, w, &mut want);
            let gotrow = &got[r * n..(r + 1) * n];
            let bad = gotrow
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(bad, 0, "irfft_f32 row {r}: {bad}/{n} samples differ");
        }
    }
}
