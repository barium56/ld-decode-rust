//! Bit-exact replica of numpy's 1-D complex FFT (`np.fft.fft` / `np.fft.ifft`)
//! for power-of-two lengths.
//!
//! numpy 2.5.5 evaluates a 1-D complex transform through pocketfft's scalar
//! `pocketfft_c<double>` plan (`cfftp<double>`): radix-8/4/2 passes with
//! twiddles from `sincos_2pibyn`, computed with the C runtime's `cos`/`sin`
//! (UCRT on Windows). ducc0 -- what `scipy.fft` uses -- descends from pocketfft
//! but evaluates the passes differently and rounds differently, so the 2T
//! peak-gain helpers, which call `np.fft.fft`/`np.fft.ifft`, need this replica
//! to reproduce numpy's last bits.
//!
//! Source: numpy 2.5.5 `numpy/fft/pocketfft/pocketfft_hdronly.h` (pocketfft
//! submodule 33ae5dc), `pass2`/`pass4`/`pass8` and `sincos_2pibyn`. Every
//! operation keeps the C++ order with no fused multiply-add. Twiddles use the
//! project's UCRT `cos`/`sin` ports, so Windows and Linux compute identical
//! values. Only power-of-two sizes are ported (the decoder's block length is
//! always a power of two); other sizes fall back to ducc0.

use rustfft::num_complex::Complex64;

use super::ucrt_math::{cos_or_libm, sin_or_libm};

#[inline]
fn cadd(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re + b.re, a.im + b.im)
}

#[inline]
fn csub(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re - b.re, a.im - b.im)
}

/// pocketfft's `special_mul<fwd>(v1, v2)`.
#[inline]
fn special_mul<const FWD: bool>(v1: Complex64, v2: Complex64) -> Complex64 {
    if FWD {
        Complex64::new(
            v1.re * v2.re + v1.im * v2.im,
            v1.im * v2.re - v1.re * v2.im,
        )
    } else {
        Complex64::new(
            v1.re * v2.re - v1.im * v2.im,
            v1.re * v2.im + v1.im * v2.re,
        )
    }
}

/// pocketfft's `PM(a, b, c, d)`: `a = c + d`, `b = c - d`.
#[inline]
fn pm(c: Complex64, d: Complex64) -> (Complex64, Complex64) {
    (cadd(c, d), csub(c, d))
}

#[inline]
fn store_pm(buf: &mut [Complex64], ia: usize, ib: usize, c: Complex64, d: Complex64) {
    let (a, b) = pm(c, d);
    buf[ia] = a;
    buf[ib] = b;
}

/// pocketfft's `PMINPLACE(a, b)`.
#[inline]
fn pminplace(a: &mut Complex64, b: &mut Complex64) {
    let t = *a;
    *a = cadd(*a, *b);
    *b = csub(t, *b);
}

/// pocketfft's `ROTX90<fwd>`.
#[inline]
fn rotx90<const FWD: bool>(a: &mut Complex64) {
    if FWD {
        let tmp = -a.re;
        a.re = a.im;
        a.im = tmp;
    } else {
        let tmp = a.re;
        a.re = -a.im;
        a.im = tmp;
    }
}

const HSQT2: f64 = 0.707106781186547524400844362104849;

/// pocketfft's `ROTX45<fwd>`.
#[inline]
fn rotx45<const FWD: bool>(a: &mut Complex64) {
    if FWD {
        let tmp = a.re;
        a.re = HSQT2 * (a.re + a.im);
        a.im = HSQT2 * (a.im - tmp);
    } else {
        let tmp = a.re;
        a.re = HSQT2 * (a.re - a.im);
        a.im = HSQT2 * (a.im + tmp);
    }
}

/// pocketfft's `ROTX135<fwd>`.
#[inline]
fn rotx135<const FWD: bool>(a: &mut Complex64) {
    if FWD {
        let tmp = a.re;
        a.re = HSQT2 * (a.im - a.re);
        a.im = HSQT2 * (-tmp - a.im);
    } else {
        let tmp = a.re;
        a.re = HSQT2 * (-a.re - a.im);
        a.im = HSQT2 * (tmp - a.im);
    }
}

#[inline]
fn cc_idx(ido: usize, a: usize, b: usize, c: usize, ip: usize) -> usize {
    a + ido * (b + ip * c)
}

#[inline]
fn ch_idx(ido: usize, l1: usize, a: usize, b: usize, c: usize) -> usize {
    a + ido * (b + l1 * c)
}

#[inline]
fn wa_idx(ido: usize, x: usize, i: usize) -> usize {
    (i - 1) + x * (ido - 1)
}

fn pass2<const FWD: bool>(
    ido: usize,
    l1: usize,
    cc: &[Complex64],
    ch: &mut [Complex64],
    wa: &[Complex64],
) {
    if ido == 1 {
        for k in 0..l1 {
            let c0 = cc[cc_idx(1, 0, 0, k, 2)];
            let c1 = cc[cc_idx(1, 0, 1, k, 2)];
            store_pm(ch, ch_idx(1, l1, 0, k, 0), ch_idx(1, l1, 0, k, 1), c0, c1);
        }
    } else {
        for k in 0..l1 {
            let c0 = cc[cc_idx(ido, 0, 0, k, 2)];
            let c1 = cc[cc_idx(ido, 0, 1, k, 2)];
            store_pm(
                ch,
                ch_idx(ido, l1, 0, k, 0),
                ch_idx(ido, l1, 0, k, 1),
                c0,
                c1,
            );
            for i in 1..ido {
                let a = cc[cc_idx(ido, i, 0, k, 2)];
                let b = cc[cc_idx(ido, i, 1, k, 2)];
                ch[ch_idx(ido, l1, i, k, 0)] = cadd(a, b);
                ch[ch_idx(ido, l1, i, k, 1)] =
                    special_mul::<FWD>(csub(a, b), wa[wa_idx(ido, 0, i)]);
            }
        }
    }
}

fn pass4_k0<const FWD: bool>(
    ido: usize,
    l1: usize,
    k: usize,
    cc: &[Complex64],
    ch: &mut [Complex64],
) {
    let (t2, t1) = pm(
        cc[cc_idx(ido, 0, 0, k, 4)],
        cc[cc_idx(ido, 0, 2, k, 4)],
    );
    let (t3, mut t4) = pm(
        cc[cc_idx(ido, 0, 1, k, 4)],
        cc[cc_idx(ido, 0, 3, k, 4)],
    );
    rotx90::<FWD>(&mut t4);
    store_pm(
        ch,
        ch_idx(ido, l1, 0, k, 0),
        ch_idx(ido, l1, 0, k, 2),
        t2,
        t3,
    );
    store_pm(
        ch,
        ch_idx(ido, l1, 0, k, 1),
        ch_idx(ido, l1, 0, k, 3),
        t1,
        t4,
    );
}

fn pass4<const FWD: bool>(
    ido: usize,
    l1: usize,
    cc: &[Complex64],
    ch: &mut [Complex64],
    wa: &[Complex64],
) {
    if ido == 1 {
        for k in 0..l1 {
            pass4_k0::<FWD>(ido, l1, k, cc, ch);
        }
    } else {
        for k in 0..l1 {
            pass4_k0::<FWD>(ido, l1, k, cc, ch);
            for i in 1..ido {
                let cc0 = cc[cc_idx(ido, i, 0, k, 4)];
                let cc1 = cc[cc_idx(ido, i, 1, k, 4)];
                let cc2 = cc[cc_idx(ido, i, 2, k, 4)];
                let cc3 = cc[cc_idx(ido, i, 3, k, 4)];
                let (t2, t1) = pm(cc0, cc2);
                let (t3, mut t4) = pm(cc1, cc3);
                rotx90::<FWD>(&mut t4);
                ch[ch_idx(ido, l1, i, k, 0)] = cadd(t2, t3);
                ch[ch_idx(ido, l1, i, k, 1)] =
                    special_mul::<FWD>(cadd(t1, t4), wa[wa_idx(ido, 0, i)]);
                ch[ch_idx(ido, l1, i, k, 2)] =
                    special_mul::<FWD>(csub(t2, t3), wa[wa_idx(ido, 1, i)]);
                ch[ch_idx(ido, l1, i, k, 3)] =
                    special_mul::<FWD>(csub(t1, t4), wa[wa_idx(ido, 2, i)]);
            }
        }
    }
}

/// The `i == 0` block of `pass8`, shared by the `ido == 1` loop and the first
/// iteration of every `k` in the `ido > 1` loop.
fn pass8_k0<const FWD: bool>(
    ido: usize,
    l1: usize,
    k: usize,
    cc: &[Complex64],
    ch: &mut [Complex64],
) {
    let cc_at = |b: usize, c: usize| cc[cc_idx(ido, 0, b, c, 8)];
    let (mut a1, mut a5) = pm(cc_at(1, k), cc_at(5, k));
    let (mut a3, mut a7) = pm(cc_at(3, k), cc_at(7, k));
    pminplace(&mut a1, &mut a3);
    rotx90::<FWD>(&mut a3);
    rotx90::<FWD>(&mut a7);
    pminplace(&mut a5, &mut a7);
    rotx45::<FWD>(&mut a5);
    rotx135::<FWD>(&mut a7);
    let (a0, a4) = pm(cc_at(0, k), cc_at(4, k));
    let (a2, mut a6) = pm(cc_at(2, k), cc_at(6, k));
    store_pm(
        ch,
        ch_idx(ido, l1, 0, k, 0),
        ch_idx(ido, l1, 0, k, 4),
        cadd(a0, a2),
        a1,
    );
    store_pm(
        ch,
        ch_idx(ido, l1, 0, k, 2),
        ch_idx(ido, l1, 0, k, 6),
        csub(a0, a2),
        a3,
    );
    rotx90::<FWD>(&mut a6);
    store_pm(
        ch,
        ch_idx(ido, l1, 0, k, 1),
        ch_idx(ido, l1, 0, k, 5),
        cadd(a4, a6),
        a5,
    );
    store_pm(
        ch,
        ch_idx(ido, l1, 0, k, 3),
        ch_idx(ido, l1, 0, k, 7),
        csub(a4, a6),
        a7,
    );
}

fn pass8<const FWD: bool>(
    ido: usize,
    l1: usize,
    cc: &[Complex64],
    ch: &mut [Complex64],
    wa: &[Complex64],
) {
    if ido == 1 {
        for k in 0..l1 {
            pass8_k0::<FWD>(ido, l1, k, cc, ch);
        }
        return;
    }
    for k in 0..l1 {
        pass8_k0::<FWD>(ido, l1, k, cc, ch);
        for i in 1..ido {
            let (mut a1, mut a5) = pm(
                cc[cc_idx(ido, i, 1, k, 8)],
                cc[cc_idx(ido, i, 5, k, 8)],
            );
            let (mut a3, mut a7) = pm(
                cc[cc_idx(ido, i, 3, k, 8)],
                cc[cc_idx(ido, i, 7, k, 8)],
            );
            rotx90::<FWD>(&mut a7);
            pminplace(&mut a1, &mut a3);
            rotx90::<FWD>(&mut a3);
            pminplace(&mut a5, &mut a7);
            rotx45::<FWD>(&mut a5);
            rotx135::<FWD>(&mut a7);
            let (mut a0, mut a4) = pm(
                cc[cc_idx(ido, i, 0, k, 8)],
                cc[cc_idx(ido, i, 4, k, 8)],
            );
            let (mut a2, mut a6) = pm(
                cc[cc_idx(ido, i, 2, k, 8)],
                cc[cc_idx(ido, i, 6, k, 8)],
            );
            pminplace(&mut a0, &mut a2);
            ch[ch_idx(ido, l1, i, k, 0)] = cadd(a0, a1);
            ch[ch_idx(ido, l1, i, k, 4)] =
                special_mul::<FWD>(csub(a0, a1), wa[wa_idx(ido, 3, i)]);
            ch[ch_idx(ido, l1, i, k, 2)] =
                special_mul::<FWD>(cadd(a2, a3), wa[wa_idx(ido, 1, i)]);
            ch[ch_idx(ido, l1, i, k, 6)] =
                special_mul::<FWD>(csub(a2, a3), wa[wa_idx(ido, 5, i)]);
            rotx90::<FWD>(&mut a6);
            pminplace(&mut a4, &mut a6);
            ch[ch_idx(ido, l1, i, k, 1)] =
                special_mul::<FWD>(cadd(a4, a5), wa[wa_idx(ido, 0, i)]);
            ch[ch_idx(ido, l1, i, k, 5)] =
                special_mul::<FWD>(csub(a4, a5), wa[wa_idx(ido, 4, i)]);
            ch[ch_idx(ido, l1, i, k, 3)] =
                special_mul::<FWD>(cadd(a6, a7), wa[wa_idx(ido, 2, i)]);
            ch[ch_idx(ido, l1, i, k, 7)] =
                special_mul::<FWD>(csub(a6, a7), wa[wa_idx(ido, 6, i)]);
        }
    }
}

/// pocketfft's `sincos_2pibyn<double>` twiddle table.
struct SinCos2PiByN {
    n: usize,
    mask: usize,
    shift: u32,
    v1: Vec<Complex64>,
    v2: Vec<Complex64>,
}

impl SinCos2PiByN {
    fn calc(x0: usize, n: usize, ang: f64) -> Complex64 {
        let mut x = x0 << 3;
        if x < 4 * n {
            if x < 2 * n {
                if x < n {
                    let a = x as f64 * ang;
                    Complex64::new(cos_or_libm(a), sin_or_libm(a))
                } else {
                    let a = (2 * n - x) as f64 * ang;
                    Complex64::new(sin_or_libm(a), cos_or_libm(a))
                }
            } else {
                x -= 2 * n;
                if x < n {
                    let a = x as f64 * ang;
                    Complex64::new(-sin_or_libm(a), cos_or_libm(a))
                } else {
                    let a = (2 * n - x) as f64 * ang;
                    Complex64::new(-cos_or_libm(a), sin_or_libm(a))
                }
            }
        } else {
            x = 8 * n - x;
            if x < 2 * n {
                if x < n {
                    let a = x as f64 * ang;
                    Complex64::new(cos_or_libm(a), -sin_or_libm(a))
                } else {
                    let a = (2 * n - x) as f64 * ang;
                    Complex64::new(sin_or_libm(a), -cos_or_libm(a))
                }
            } else {
                x -= 2 * n;
                if x < n {
                    let a = x as f64 * ang;
                    Complex64::new(-sin_or_libm(a), -cos_or_libm(a))
                } else {
                    let a = (2 * n - x) as f64 * ang;
                    Complex64::new(-cos_or_libm(a), -sin_or_libm(a))
                }
            }
        }
    }

    fn new(n: usize) -> SinCos2PiByN {
        // MSVC evaluates `(long double)0.25*pi/n` in double (long double ==
        // double there); Rust does the same, so both platforms get the same
        // angle numpy's Windows wheel uses.
        let ang = 0.25 * std::f64::consts::PI / n as f64;
        let nval = (n + 2) / 2;
        let mut shift = 1u32;
        while ((1usize << shift) * (1usize << shift)) < nval {
            shift += 1;
        }
        let mask = (1usize << shift) - 1;
        let mut v1 = vec![Complex64::new(0.0, 0.0); mask + 1];
        v1[0] = Complex64::new(1.0, 0.0);
        for (i, slot) in v1.iter_mut().enumerate().skip(1) {
            *slot = Self::calc(i, n, ang);
        }
        let v2len = (nval + mask) / (mask + 1);
        let mut v2 = vec![Complex64::new(0.0, 0.0); v2len];
        v2[0] = Complex64::new(1.0, 0.0);
        for (i, slot) in v2.iter_mut().enumerate().skip(1) {
            *slot = Self::calc(i * (mask + 1), n, ang);
        }
        SinCos2PiByN {
            n,
            mask,
            shift,
            v1,
            v2,
        }
    }

    fn get(&self, idx: usize) -> Complex64 {
        if 2 * idx <= self.n {
            let x1 = self.v1[idx & self.mask];
            let x2 = self.v2[idx >> self.shift];
            Complex64::new(
                x1.re * x2.re - x1.im * x2.im,
                x1.re * x2.im + x1.im * x2.re,
            )
        } else {
            let idx = self.n - idx;
            let x1 = self.v1[idx & self.mask];
            let x2 = self.v2[idx >> self.shift];
            Complex64::new(
                x1.re * x2.re - x1.im * x2.im,
                -(x1.re * x2.im + x1.im * x2.re),
            )
        }
    }
}

struct Factor {
    ip: usize,
    tw: Vec<Complex64>,
}

/// pocketfft's `cfftp<double>` plan for a power-of-two length.
struct Plan {
    n: usize,
    factors: Vec<Factor>,
}

impl Plan {
    fn new(n: usize) -> Plan {
        let mut facts: Vec<usize> = Vec::new();
        let mut len = n;
        while len % 8 == 0 {
            facts.push(8);
            len >>= 3;
        }
        while len % 4 == 0 {
            facts.push(4);
            len >>= 2;
        }
        if len % 2 == 0 {
            len >>= 1;
            facts.push(2);
            let last = facts.len() - 1;
            facts.swap(0, last);
        }
        debug_assert_eq!(len, 1);
        let twiddle = SinCos2PiByN::new(n);
        let mut l1 = 1usize;
        let mut factors = Vec::with_capacity(facts.len());
        for ip in facts {
            let ido = n / (l1 * ip);
            let mut tw = vec![Complex64::new(0.0, 0.0); (ip - 1) * (ido - 1)];
            for j in 1..ip {
                for i in 1..ido {
                    tw[(j - 1) * (ido - 1) + i - 1] = twiddle.get(j * l1 * i);
                }
            }
            factors.push(Factor { ip, tw });
            l1 *= ip;
        }
        Plan { n, factors }
    }

    /// pocketfft's `cfftp::pass_all`.
    fn exec(&self, buf: &mut [Complex64], fwd: bool, fct: f64) {
        let mut cur = buf.to_vec();
        let mut scratch = vec![Complex64::new(0.0, 0.0); self.n];
        let mut l1 = 1usize;
        for f in &self.factors {
            let ip = f.ip;
            let l2 = ip * l1;
            let ido = self.n / l2;
            match (ip, fwd) {
                (2, true) => pass2::<true>(ido, l1, &cur, &mut scratch, &f.tw),
                (2, false) => pass2::<false>(ido, l1, &cur, &mut scratch, &f.tw),
                (4, true) => pass4::<true>(ido, l1, &cur, &mut scratch, &f.tw),
                (4, false) => pass4::<false>(ido, l1, &cur, &mut scratch, &f.tw),
                (8, true) => pass8::<true>(ido, l1, &cur, &mut scratch, &f.tw),
                (8, false) => pass8::<false>(ido, l1, &cur, &mut scratch, &f.tw),
                _ => unreachable!("power-of-two factor"),
            }
            std::mem::swap(&mut cur, &mut scratch);
            l1 = l2;
        }
        if fct != 1.0 {
            for (o, &v) in buf.iter_mut().zip(cur.iter()) {
                *o = Complex64::new(v.re * fct, v.im * fct);
            }
        } else {
            buf.copy_from_slice(&cur);
        }
    }
}

/// `MULPM` of pocketfft's `rfftp`: `(a, b) = (c*e + d*f, c*f - d*e)`.
#[inline]
fn mulpm(c: f64, d: f64, e: f64, f: f64) -> (f64, f64) {
    (c * e + d * f, c * f - d * e)
}

/// `rfftp::radfg` for `ido = 1, ip = 11, l1 = 4` (the 44-point real
/// transform's last pass).  Reads `cc`, uses `ch` as scratch, writes the
/// result back into `cc`.
fn radfg_11_4(cc: &mut [f64; 44], ch: &mut [f64; 44], cs: &[f64]) {
    const IP: usize = 11;
    const IPPH: usize = 6;
    const L1: usize = 4;
    for j in 1..IPPH {
        let jc = IP - j;
        for k in 0..L1 {
            let ia = k + L1 * jc;
            let ib = k + L1 * j;
            let t = cc[ia];
            cc[ia] = cc[ia] - cc[ib];
            cc[ib] = t + cc[ib];
        }
    }
    for l in 1..IPPH {
        let lc = IP - l;
        for ik in 0..L1 {
            let c0 = cc[ik];
            let c1 = cc[ik + L1];
            let c2 = cc[ik + 2 * L1];
            ch[ik + L1 * l] = (c0 + cs[2 * l] * c1) + cs[4 * l] * c2;
            let cp1 = cc[ik + L1 * (IP - 1)];
            let cp2 = cc[ik + L1 * (IP - 2)];
            ch[ik + L1 * lc] = cs[2 * l + 1] * cp1 + cs[4 * l + 1] * cp2;
        }
        let mut iang = 2 * l;
        let mut j = 3usize;
        let mut jc = IP - 3;
        while j < IPPH - 1 {
            iang += l;
            if iang >= IP {
                iang -= IP;
            }
            let (ar1, ai1) = (cs[2 * iang], cs[2 * iang + 1]);
            iang += l;
            if iang >= IP {
                iang -= IP;
            }
            let (ar2, ai2) = (cs[2 * iang], cs[2 * iang + 1]);
            for ik in 0..L1 {
                ch[ik + L1 * l] +=
                    ar1 * cc[ik + L1 * j] + ar2 * cc[ik + L1 * (j + 1)];
                ch[ik + L1 * lc] +=
                    ai1 * cc[ik + L1 * jc] + ai2 * cc[ik + L1 * (jc - 1)];
            }
            j += 2;
            jc -= 2;
        }
        while j < IPPH {
            iang += l;
            if iang >= IP {
                iang -= IP;
            }
            let (ar, ai) = (cs[2 * iang], cs[2 * iang + 1]);
            for ik in 0..L1 {
                ch[ik + L1 * l] += ar * cc[ik + L1 * j];
                ch[ik + L1 * lc] += ai * cc[ik + L1 * jc];
            }
            j += 1;
            jc -= 1;
        }
    }
    for ik in 0..L1 {
        ch[ik] = cc[ik];
    }
    for j in 1..IPPH {
        for ik in 0..L1 {
            ch[ik] += cc[ik + L1 * j];
        }
    }
    for k in 0..L1 {
        cc[IP * k] = ch[k];
    }
    for j in 1..IPPH {
        let jc = IP - j;
        let j2 = 2 * j - 1;
        for k in 0..L1 {
            cc[j2 + IP * k] = ch[k + L1 * j];
            cc[j2 + 1 + IP * k] = ch[k + L1 * jc];
        }
    }
}

/// `rfftp::radf4` for `ido = 11, l1 = 1` (the 44-point real transform's
/// first pass).
fn radf4_11(cc: &[f64; 44], ch: &mut [f64; 44], wa: &[f64]) {
    const IDO: usize = 11;
    {
        let (cc3, cc1) = (cc[33], cc[11]);
        let tr1 = cc3 + cc1;
        ch[22] = cc3 - cc1;
        let (cc0, cc2) = (cc[0], cc[22]);
        let tr2 = cc0 + cc2;
        ch[10 + 11] = cc0 - cc2;
        ch[0] = tr2 + tr1;
        ch[10 + 33] = tr2 - tr1;
    }
    let mut i = 2usize;
    while i < IDO {
        let ic = IDO - i;
        let (cr2, ci2) = mulpm(wa[i - 2], wa[i - 1], cc[i - 1 + 11], cc[i + 11]);
        let (cr3, ci3) = mulpm(
            wa[i - 2 + 10],
            wa[i - 1 + 10],
            cc[i - 1 + 22],
            cc[i + 22],
        );
        let (cr4, ci4) = mulpm(
            wa[i - 2 + 20],
            wa[i - 1 + 20],
            cc[i - 1 + 33],
            cc[i + 33],
        );
        let tr1 = cr4 + cr2;
        let tr4 = cr4 - cr2;
        let ti1 = ci2 + ci4;
        let ti4 = ci2 - ci4;
        let tr2 = cc[i - 1] + cr3;
        let tr3 = cc[i - 1] - cr3;
        let ti2 = cc[i] + ci3;
        let ti3 = cc[i] - ci3;
        ch[i - 1] = tr2 + tr1;
        ch[ic - 1 + 33] = tr2 - tr1;
        ch[i] = ti1 + ti2;
        ch[ic + 33] = ti1 - ti2;
        ch[i - 1 + 22] = tr3 + ti4;
        ch[ic - 1 + 11] = tr3 - ti4;
        ch[i + 22] = tr4 + ti3;
        ch[ic + 11] = tr4 - ti3;
        i += 2;
    }
}

/// `np.fft.rfft` of a real length-44 row through pocketfft's `rfftp`
/// (factors 4 and 11).  Length 44 is the multiburst window; other lengths
/// do not use this function.
pub(crate) fn rfft_real_44(x: &[f64]) -> Vec<Complex64> {
    assert_eq!(x.len(), 44);
    let twid = SinCos2PiByN::new(44);
    let mut tw4 = vec![0.0f64; 30];
    for j in 1..=3usize {
        for i in 1..=5usize {
            let v = twid.get(j * i);
            tw4[(j - 1) * 10 + 2 * i - 2] = v.re;
            tw4[(j - 1) * 10 + 2 * i - 1] = v.im;
        }
    }
    let mut cs = vec![0.0f64; 22];
    cs[0] = 1.0;
    cs[1] = 0.0;
    let mut i = 2usize;
    let mut ic = 20usize;
    while i <= ic {
        let v = twid.get((i / 2) * 4);
        cs[i] = v.re;
        cs[i + 1] = v.im;
        cs[ic] = v.re;
        cs[ic + 1] = -v.im;
        i += 2;
        ic -= 2;
    }
    let mut a = [0.0f64; 44];
    a.copy_from_slice(x);
    let mut b = [0.0f64; 44];
    radfg_11_4(&mut a, &mut b, &cs);
    radf4_11(&a, &mut b, &tw4);
    let mut out = Vec::with_capacity(23);
    out.push(Complex64::new(b[0], 0.0));
    for k in 1..=21usize {
        out.push(Complex64::new(b[2 * k - 1], b[2 * k]));
    }
    out.push(Complex64::new(b[43], 0.0));
    out
}

/// Forward complex FFT, `np.fft.fft` (no normalization).
pub(crate) fn fft(x: &[Complex64]) -> Vec<Complex64> {
    if x.len() <= 1 || !x.len().is_power_of_two() {
        return crate::ffi_ducc::fft(x);
    }
    let mut buf = x.to_vec();
    Plan::new(x.len()).exec(&mut buf, true, 1.0);
    buf
}

/// Inverse complex FFT, `np.fft.ifft` (normalized by 1/n).
pub(crate) fn ifft(x: &[Complex64]) -> Vec<Complex64> {
    if x.len() <= 1 || !x.len().is_power_of_two() {
        return crate::ffi_ducc::ifft(x);
    }
    let mut buf = x.to_vec();
    let fct = 1.0 / x.len() as f64;
    Plan::new(x.len()).exec(&mut buf, false, fct);
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(c: Complex64) -> (u64, u64) {
        (c.re.to_bits(), c.im.to_bits())
    }

    /// Pinned `np.fft.fft` / `np.fft.ifft` words (numpy 2.5.5) for
    /// `x[k] = (0.125 k - 3) + i (1 - 0.0625 k)`, as
    /// `[fft 0, 1, n-1; ifft 0, 1, n-1]`.
    #[test]
    fn matches_numpy_rounding() {
        let cases: &[(usize, [(u64, u64); 6])] = &[
            (
                2,
                [
                    (0xc017800000000000, 0x3fff000000000000),
                    (0xbfc0000000000000, 0x3fb0000000000000),
                    (0xbfc0000000000000, 0x3fb0000000000000),
                    (0xc008000000000000, 0x3ff0000000000000),
                    (0xc007000000000000, 0x3fee000000000000),
                    (0xc007000000000000, 0x3fee000000000000),
                ],
            ),
            (
                8,
                [
                    (0xc034800000000000, 0x4019000000000000),
                    (0x3fba827999fcef34, 0x3ff7504f333f9de6),
                    (0xbff1a827999fcef3, 0xbfeea09e667f3bcd),
                    (0xc008000000000000, 0x3ff0000000000000),
                    (0xc007000000000000, 0x3fee000000000000),
                    (0xc001000000000000, 0x3fe2000000000000),
                ],
            ),
            (
                16,
                [
                    (0xc040800000000000, 0x4021000000000000),
                    (0x3ff837fdc4848ee3, 0x40161bfee2424770),
                    (0xc00c1bfee2424772, 0xc0121bfee2424771),
                    (0xc008000000000000, 0x3ff0000000000000),
                    (0xc007000000000000, 0x3fee000000000000),
                    (0xbff2000000000000, 0x3faffffffffffff8),
                ],
            ),
            (
                32,
                [
                    (0xc041000000000000, 0x3ff0000000000000),
                    (0x40204e6c595afdcc, 0x40354e6c595afdcc),
                    (0xc0284e6c595afdcc, 0xc0334e6c595afdcc),
                    (0xc008000000000000, 0x3ff0000000000000),
                    (0xc007000000000000, 0x3fee000000000000),
                    (0x3febfffffffffffd, 0xbfee000000000001),
                ],
            ),
            (
                64,
                [
                    (0x404e000000000000, 0xc04f000000000000),
                    (0x40425affed201b55, 0x4054daffed201b54),
                    (0xc0465affed201b54, 0xc053daffed201b55),
                    (0xc008000000000000, 0x3feffffffffffffe),
                    (0xc007000000000000, 0x3fedfffffffffffa),
                    (0x4013800000000000, 0xc007800000000002),
                ],
            ),
        ];
        for &(n, exp) in cases {
            let x: Vec<Complex64> = (0..n)
                .map(|k| Complex64::new(k as f64 * 0.125 - 3.0, 1.0 - k as f64 * 0.0625))
                .collect();
            let f = fft(&x);
            let inv = ifft(&f);
            let got = [
                bits(f[0]),
                bits(f[1]),
                bits(f[n - 1]),
                bits(inv[0]),
                bits(inv[1]),
                bits(inv[n - 1]),
            ];
            assert_eq!(got, exp, "n={n}");
        }
    }
}
