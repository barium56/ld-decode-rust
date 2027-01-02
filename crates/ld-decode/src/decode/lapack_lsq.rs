//! Bit-exact emulation of the OpenBLAS/LAPACK `DGELSD` path used by NumPy's
//! `np.linalg.lstsq` for m x 3 systems (NRHS = 1) on the reference build
//! (numpy 2.5.5 / scipy-openblas64 OpenBLAS 0.3.34, Haswell kernels,
//! unblocked LAPACK routines for N = 3).  The BLAS kernels use FMA and a
//! specific x87 stack summation order in DNRM2; those details are reproduced
//! so that the least-squares coefficients are bit-identical to Python.

const EPS: f64 = 1.1102230246251565e-16;
const SFMIN: f64 = 2.2250738585072014e-308;
const HUGE: f64 = 1.7976931348623157e+308;

#[inline]
fn sign_f(a: f64, b: f64) -> f64 {
    if b >= 0.0 {
        a.abs()
    } else {
        -a.abs()
    }
}

// ---------------------------------------------------------------- BLAS kernels

/// DNRM2: x87 stack summation order, 53-bit precision, scaled sum of squares.
fn dnrm2(x: &[f64], idx: usize, n: usize, incx: usize) -> f64 {
    if n == 0 || incx == 0 {
        return 0.0;
    }
    fn push(s: &mut Vec<f64>, v: f64) {
        s.insert(0, v);
    }
    fn faddp_to(s: &mut Vec<f64>, k: usize) {
        let val = s[k] + s[0];
        s.remove(0);
        s[k - 1] = val;
    }
    let mut stack: Vec<f64> = vec![0.0; 4];
    let mut pos = idx;
    for _ in 0..(n >> 3) {
        for j in 0..4 {
            let v = x[pos + j * incx];
            push(&mut stack, v * v);
        }
        faddp_to(&mut stack, 7);
        faddp_to(&mut stack, 5);
        faddp_to(&mut stack, 3);
        faddp_to(&mut stack, 1);
        for j in 4..8 {
            let v = x[pos + j * incx];
            push(&mut stack, v * v);
        }
        faddp_to(&mut stack, 7);
        faddp_to(&mut stack, 5);
        faddp_to(&mut stack, 3);
        faddp_to(&mut stack, 1);
        pos += 8 * incx;
    }
    for _ in 0..(n & 7) {
        let v = x[pos];
        push(&mut stack, v * v);
        faddp_to(&mut stack, 1);
        pos += incx;
    }
    faddp_to(&mut stack, 2);
    faddp_to(&mut stack, 1);
    faddp_to(&mut stack, 1);
    stack[0].sqrt()
}

fn dscal(n: usize, da: f64, x: &mut [f64], idx: usize, incx: usize) {
    if n == 0 {
        return;
    }
    if incx == 1 {
        for i in 0..n {
            x[idx + i] = da * x[idx + i];
        }
    } else {
        let n1 = n & !3usize;
        let mut i = 0usize;
        let mut ix = idx;
        while i < n1 {
            x[ix] = da * x[ix];
            x[ix + incx] = da * x[ix + incx];
            x[ix + 2 * incx] = da * x[ix + 2 * incx];
            x[ix + 3 * incx] = da * x[ix + 3 * incx];
            ix += 4 * incx;
            i += 4;
        }
        while i < n {
            x[ix] = da * x[ix];
            ix += incx;
            i += 1;
        }
    }
}

fn daxpy(
    n: usize,
    da: f64,
    x: &[f64],
    xi: usize,
    incx: usize,
    y: &mut [f64],
    yi: usize,
    incy: usize,
) {
    if n == 0 {
        return;
    }
    if incx == 1 && incy == 1 {
        let n1 = n & !15usize;
        for i in 0..n1 {
            y[yi + i] = da.mul_add(x[xi + i], y[yi + i]);
        }
        for i in n1..n {
            y[yi + i] = y[yi + i] + da * x[xi + i];
        }
    } else {
        let n1 = n & !3usize;
        let mut i = 0usize;
        let mut ix = xi;
        let mut iy = yi;
        while i < n1 {
            for _ in 0..4 {
                y[iy] = y[iy] + da * x[ix];
                ix += incx;
                iy += incy;
            }
            i += 4;
        }
        while i < n {
            y[iy] = y[iy] + da * x[ix];
            ix += incx;
            iy += incy;
            i += 1;
        }
    }
}

fn drot_same(
    n: usize,
    x: &mut [f64],
    xi: usize,
    incx: usize,
    yi: usize,
    incy: usize,
    c: f64,
    s: f64,
) {
    if n == 0 {
        return;
    }
    if incx == 1 && incy == 1 {
        for i in 0..n {
            let xv = x[xi + i];
            let yv = x[yi + i];
            let t = s * yv;
            let xn = c.mul_add(xv, t);
            let t2 = s * xv;
            let yn = c.mul_add(yv, -t2);
            x[xi + i] = xn;
            x[yi + i] = yn;
        }
    } else {
        let mut ix = xi;
        let mut iy = yi;
        for _ in 0..n {
            let xv = x[ix];
            let yv = x[iy];
            let temp = c.mul_add(xv, s * yv);
            let yn = c.mul_add(yv, -(s * xv));
            x[iy] = yn;
            x[ix] = temp;
            ix += incx;
            iy += incy;
        }
    }
}

fn dswap_same(
    n: usize,
    x: &mut [f64],
    xi: usize,
    incx: usize,
    yi: usize,
    incy: usize,
) {
    let mut ix = xi;
    let mut iy = yi;
    for _ in 0..n {
        let t = x[ix];
        x[ix] = x[iy];
        x[iy] = t;
        ix += incx;
        iy += incy;
    }
}

/// DGEMV('T'): OpenBLAS dgemv_t_4.c (Haswell).
fn dgemv_t(
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    a0: usize,
    lda: usize,
    x: &[f64],
    x0: usize,
    incx: usize,
    beta: f64,
    y: &mut [f64],
    y0: usize,
    incy: usize,
) {
    if m < 1 || n < 1 {
        return;
    }
    if beta != 1.0 {
        dscal(n, beta, y, y0, incy);
    }
    if alpha == 0.0 {
        return;
    }
    let m3 = m & 3;
    let m2 = m - m3;
    let n1 = (n % 2048) >> 2;
    let n2 = n & 3;
    if m2 != 0 {
        let nb = m2;
        let xb: Vec<f64> = if incx == 1 {
            Vec::new()
        } else {
            (0..nb).map(|i| x[x0 + i * incx]).collect()
        };
        let getx = |row: usize| -> f64 {
            if incx == 1 {
                x[x0 + row]
            } else {
                xb[row]
            }
        };
        for g in 0..n1 {
            let cols = 4 * g;
            let mut acc = [[0.0f64; 4]; 4];
            for row in 0..nb {
                let xv = getx(row);
                let lane = row & 3;
                for c in 0..4 {
                    let av = a[a0 + (cols + c) * lda + row];
                    acc[c][lane] = av.mul_add(xv, acc[c][lane]);
                }
            }
            for c in 0..4 {
                let val = (acc[c][0] + acc[c][2]) + (acc[c][1] + acc[c][3]);
                let yi = y0 + (cols + c) * incy;
                y[yi] = y[yi] + val * alpha;
            }
        }
        let mut col = 4 * n1;
        if n2 & 2 != 0 {
            for cc in 0..2 {
                let c = col + cc;
                let mut se = 0.0;
                let mut so = 0.0;
                for row in 0..nb {
                    let t = a[a0 + c * lda + row] * getx(row);
                    if row & 1 != 0 {
                        so += t;
                    } else {
                        se += t;
                    }
                }
                let yi = y0 + c * incy;
                y[yi] = (se + so).mul_add(alpha, y[yi]);
            }
            col += 2;
        }
        if n2 & 1 != 0 {
            let c = col;
            let mut s10 = [0.0f64; 2];
            let mut s9 = [0.0f64; 2];
            for row in 0..nb {
                let t = a[a0 + c * lda + row] * getx(row);
                match row & 3 {
                    0 => s10[0] += t,
                    1 => s10[1] += t,
                    2 => s9[0] += t,
                    _ => s9[1] += t,
                }
            }
            let yi = y0 + c * incy;
            y[yi] = ((s10[0] + s9[0]) + (s10[1] + s9[1])).mul_add(alpha, y[yi]);
        }
    }
    if m3 > 0 {
        let row0 = m2;
        let mut xt = [0.0f64; 3];
        for r in 0..m3 {
            xt[r] = x[x0 + (row0 + r) * incx] * alpha;
        }
        for c in 0..n {
            let bp = a0 + c * lda + row0;
            let mut aa = [0.0f64; 3];
            for r in 0..m3 {
                aa[r] = a[bp + r];
            }
            let yi = y0 + c * incy;
            if m3 == 1 {
                y[yi] = aa[0].mul_add(xt[0], y[yi]);
            } else if m3 == 2 {
                let mut s = aa[1] * xt[1];
                s = aa[0].mul_add(xt[0], s);
                y[yi] = y[yi] + s;
            } else {
                let mut s = aa[1] * xt[1];
                s = aa[0].mul_add(xt[0], s);
                s = aa[2].mul_add(xt[2], s);
                y[yi] = y[yi] + s;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gvn_k4x4(
    a: &[f64],
    a0: usize,
    lda: usize,
    cols: usize,
    xv: &[f64; 4],
    alpha: f64,
    y: &mut [f64],
    y0: usize,
    incy: usize,
    row: usize,
) {
    let s0 = a[a0 + (cols) * lda + row] * xv[0];
    let s1 = a[a0 + (cols + 1) * lda + row] * xv[1];
    let t2 = a[a0 + (cols + 2) * lda + row].mul_add(xv[2], s0);
    let t3 = a[a0 + (cols + 3) * lda + row].mul_add(xv[3], s1);
    let s = t2 + t3;
    let yi = y0 + row * incy;
    y[yi] = alpha.mul_add(s, y[yi]);
}

#[allow(clippy::too_many_arguments)]
fn gvn_k4x2(
    a: &[f64],
    a0: usize,
    lda: usize,
    cols: usize,
    xv: &[f64; 2],
    alpha: f64,
    y: &mut [f64],
    y0: usize,
    incy: usize,
    row: usize,
) {
    let s0 = a[a0 + (cols) * lda + row] * xv[0];
    let s1 = a[a0 + (cols + 1) * lda + row] * xv[1];
    let s = s0 + s1;
    let yi = y0 + row * incy;
    y[yi] = alpha.mul_add(s, y[yi]);
}

#[allow(clippy::too_many_arguments)]
fn gvn_k4x1(
    a: &[f64],
    a0: usize,
    lda: usize,
    col: usize,
    xv0: f64,
    alpha: f64,
    y: &mut [f64],
    y0: usize,
    incy: usize,
    row: usize,
) {
    let xa = alpha * xv0;
    let t = a[a0 + col * lda + row] * xa;
    let yi = y0 + row * incy;
    y[yi] = y[yi] + t;
}

/// DGEMV('N'): OpenBLAS dgemv_n_4.c (Haswell).
#[allow(clippy::too_many_arguments)]
fn dgemv_n(
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    a0: usize,
    lda: usize,
    x: &[f64],
    x0: usize,
    incx: usize,
    beta: f64,
    y: &mut [f64],
    y0: usize,
    incy: usize,
) {
    if m < 1 || n < 1 {
        return;
    }
    if beta != 1.0 {
        dscal(m, beta, y, y0, incy);
    }
    if alpha == 0.0 {
        return;
    }
    let m3 = m & 3;
    let m2 = m - m3;
    let n1 = n >> 2;
    let n2 = n & 3;
    if m2 != 0 {
        let nb = m2;
        let mut col = 0usize;
        if incx == 1 {
            for _ in 0..n1 {
                let xv = [x[x0 + col], x[x0 + col + 1], x[x0 + col + 2], x[x0 + col + 3]];
                for row in 0..nb {
                    gvn_k4x4(a, a0, lda, col, &xv, alpha, y, y0, incy, row);
                }
                col += 4;
            }
            if n2 & 2 != 0 {
                let xv = [x[x0 + col], x[x0 + col + 1]];
                for row in 0..nb {
                    gvn_k4x2(a, a0, lda, col, &xv, alpha, y, y0, incy, row);
                }
                col += 2;
            }
            if n2 & 1 != 0 {
                for row in 0..nb {
                    gvn_k4x1(a, a0, lda, col, x[x0 + col], alpha, y, y0, incy, row);
                }
            }
        } else {
            let mut xp = x0;
            for _ in 0..n1 {
                let xv = [x[xp], x[xp + incx], x[xp + 2 * incx], x[xp + 3 * incx]];
                xp += 4 * incx;
                for row in 0..nb {
                    gvn_k4x4(a, a0, lda, col, &xv, alpha, y, y0, incy, row);
                }
                col += 4;
            }
            for _ in 0..n2 {
                let xv0 = x[xp];
                xp += incx;
                for row in 0..nb {
                    gvn_k4x1(a, a0, lda, col, xv0, alpha, y, y0, incy, row);
                }
                col += 1;
            }
        }
    }
    if m3 > 0 {
        let row0 = m2;
        if m3 == 3 {
            if lda == 3 && incx == 1 {
                let mut t0 = 0.0f64;
                let mut t1 = 0.0f64;
                let mut t2 = 0.0f64;
                let mut j = 0usize;
                let mut nn = n;
                while nn >= 4 {
                    t0 = (t0 + a[a0 + j * 3] * x[x0 + j]) + a[a0 + (j + 1) * 3] * x[x0 + j + 1];
                    t1 = (t1 + a[a0 + j * 3 + 1] * x[x0 + j]) + a[a0 + (j + 1) * 3 + 1] * x[x0 + j + 1];
                    t2 = (t2 + a[a0 + j * 3 + 2] * x[x0 + j]) + a[a0 + (j + 1) * 3 + 2] * x[x0 + j + 1];
                    t0 = (t0 + a[a0 + (j + 2) * 3] * x[x0 + j + 2]) + a[a0 + (j + 3) * 3] * x[x0 + j + 3];
                    t1 = (t1 + a[a0 + (j + 2) * 3 + 1] * x[x0 + j + 2]) + a[a0 + (j + 3) * 3 + 1] * x[x0 + j + 3];
                    t2 = (t2 + a[a0 + (j + 2) * 3 + 2] * x[x0 + j + 2]) + a[a0 + (j + 3) * 3 + 2] * x[x0 + j + 3];
                    j += 4;
                    nn -= 4;
                }
                while nn > 0 {
                    t0 = t0 + a[a0 + j * 3] * x[x0 + j];
                    t1 = t1 + a[a0 + j * 3 + 1] * x[x0 + j];
                    t2 = t2 + a[a0 + j * 3 + 2] * x[x0 + j];
                    j += 1;
                    nn -= 1;
                }
                y[y0 + row0 * incy] = y[y0 + row0 * incy] + alpha * t0;
                y[y0 + (row0 + 1) * incy] = y[y0 + (row0 + 1) * incy] + alpha * t1;
                y[y0 + (row0 + 2) * incy] = y[y0 + (row0 + 2) * incy] + alpha * t2;
            } else {
                let mut t0 = 0.0f64;
                let mut t1 = 0.0f64;
                let mut t2 = 0.0f64;
                for j in 0..n {
                    let xv = x[x0 + j * incx];
                    t0 = t0 + a[a0 + j * lda + row0] * xv;
                    t1 = t1 + a[a0 + j * lda + row0 + 1] * xv;
                    t2 = t2 + a[a0 + j * lda + row0 + 2] * xv;
                }
                y[y0 + row0 * incy] = y[y0 + row0 * incy] + alpha * t0;
                y[y0 + (row0 + 1) * incy] = y[y0 + (row0 + 1) * incy] + alpha * t1;
                y[y0 + (row0 + 2) * incy] = y[y0 + (row0 + 2) * incy] + alpha * t2;
            }
        } else if m3 == 2 {
            if lda == 2 && incx == 1 {
                let mut t0 = 0.0f64;
                let mut t1 = 0.0f64;
                let mut j = 0usize;
                let mut nn = n;
                while nn >= 4 {
                    t0 = (t0 + a[a0 + j * 2] * x[x0 + j]) + a[a0 + (j + 1) * 2] * x[x0 + j + 1];
                    t1 = (t1 + a[a0 + j * 2 + 1] * x[x0 + j]) + a[a0 + (j + 1) * 2 + 1] * x[x0 + j + 1];
                    t0 = (t0 + a[a0 + (j + 2) * 2] * x[x0 + j + 2]) + a[a0 + (j + 3) * 2] * x[x0 + j + 3];
                    t1 = (t1 + a[a0 + (j + 2) * 2 + 1] * x[x0 + j + 2]) + a[a0 + (j + 3) * 2 + 1] * x[x0 + j + 3];
                    j += 4;
                    nn -= 4;
                }
                while nn > 0 {
                    t0 = t0 + a[a0 + j * 2] * x[x0 + j];
                    t1 = t1 + a[a0 + j * 2 + 1] * x[x0 + j];
                    j += 1;
                    nn -= 1;
                }
                y[y0 + row0 * incy] = y[y0 + row0 * incy] + alpha * t0;
                y[y0 + (row0 + 1) * incy] = y[y0 + (row0 + 1) * incy] + alpha * t1;
            } else {
                let mut t0 = 0.0f64;
                let mut t1 = 0.0f64;
                for j in 0..n {
                    let xv = x[x0 + j * incx];
                    t0 = t0 + a[a0 + j * lda + row0] * xv;
                    t1 = t1 + a[a0 + j * lda + row0 + 1] * xv;
                }
                y[y0 + row0 * incy] = y[y0 + row0 * incy] + alpha * t0;
                y[y0 + (row0 + 1) * incy] = y[y0 + (row0 + 1) * incy] + alpha * t1;
            }
        } else {
            let temp;
            if lda == 1 && incx == 1 {
                let mut t = 0.0f64;
                let mut j = 0usize;
                let mut nn = n;
                while nn >= 4 {
                    t = ((t + a[a0 + j] * x[x0 + j]) + a[a0 + j + 1] * x[x0 + j + 1])
                        + a[a0 + j + 2] * x[x0 + j + 2]
                        + a[a0 + j + 3] * x[x0 + j + 3];
                    j += 4;
                    nn -= 4;
                }
                while nn > 0 {
                    t = t + a[a0 + j] * x[x0 + j];
                    j += 1;
                    nn -= 1;
                }
                temp = t;
            } else {
                let mut t = 0.0f64;
                for j in 0..n {
                    t = t + a[a0 + j * lda + row0] * x[x0 + j * incx];
                }
                temp = t;
            }
            y[y0 + row0 * incy] = y[y0 + row0 * incy] + alpha * temp;
        }
    }
}

/// DGER: OpenBLAS dger.c (AXPYU_K kernel + non-FMA tail). `x` is a contiguous
/// copy of the X vector, `y` is read at `yi + j * incy`.
fn dger(
    m: usize,
    n: usize,
    alpha: f64,
    x: &[f64],
    y: &[f64],
    yi: usize,
    incy: usize,
    a: &mut [f64],
    a0: usize,
    lda: usize,
) {
    if m < 1 || n < 1 || alpha == 0.0 {
        return;
    }
    let m1 = m & !15usize;
    for j in 0..n {
        let y0 = alpha * y[yi + j * incy];
        let abase = a0 + j * lda;
        for i in 0..m1 {
            a[abase + i] = y0.mul_add(x[i], a[abase + i]);
        }
        for i in m1..m {
            a[abase + i] = a[abase + i] + y0 * x[i];
        }
    }
}

// ---------------------------------------------------------------- LAPACK aux

fn dlapy2(x: f64, y: f64) -> f64 {
    let xabs = x.abs();
    let yabs = y.abs();
    let w = xabs.max(yabs);
    let z = xabs.min(yabs);
    if z == 0.0 || w > HUGE {
        return w;
    }
    let t = z / w;
    let s = 1.0 + (t * t);
    w * s.sqrt()
}

fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        return (1.0, 0.0, f);
    }
    if f == 0.0 {
        return (0.0, if g > 0.0 { 1.0 } else { -1.0 }, g.abs());
    }
    let f1 = f.abs();
    let d = (f * f + g * g).sqrt();
    let c = f1 / d;
    let r = if f >= 0.0 { d } else { -d };
    let s = g / r;
    (c, s, r)
}

/// DLAS2: returns (ssmin, ssmax).
fn dlas2(f: f64, g: f64, h: f64) -> (f64, f64) {
    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let fhmn = fa.min(ha);
    let fhmx = fa.max(ha);
    let mut ssmin;
    let ssmax;
    if fhmn == 0.0 {
        ssmin = 0.0;
        if fhmx == 0.0 {
            ssmax = ga;
        } else {
            let t = fhmx.min(ga) / fhmx.max(ga);
            ssmax = fhmx.max(ga) * (1.0 + t * t).sqrt();
        }
    } else if ga < fhmx {
        let as_ = 1.0 + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let au = (ga / fhmx) * (ga / fhmx);
        let c = 2.0 / ((as_ * as_ + au).sqrt() + (at * at + au).sqrt());
        ssmin = fhmn * c;
        ssmax = fhmx / c;
    } else {
        let au = fhmx / ga;
        if au == 0.0 {
            ssmin = (fhmn * fhmx) / ga;
            ssmax = ga;
        } else {
            let as_ = 1.0 + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let c = 1.0 / ((1.0 + (as_ * au) * (as_ * au)).sqrt() + (1.0 + (at * au) * (at * au)).sqrt());
            ssmin = (fhmn * c) * au;
            ssmin = ssmin + ssmin;
            ssmax = ga / (c + c);
        }
    }
    (ssmin, ssmax)
}

/// DLASV2: returns (ssmin, ssmax, snr, csr, snl, csl).
fn dlasv2(f: f64, g: f64, h: f64) -> (f64, f64, f64, f64, f64, f64) {
    let mut ft = f;
    let mut fa = ft.abs();
    let mut ht = h;
    let mut ha = ht.abs();
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = gt.abs();
    let mut ssmin = 0.0f64;
    let mut ssmax = 0.0f64;
    let mut clt = 1.0f64;
    let mut crt = 1.0f64;
    let mut slt = 0.0f64;
    let mut srt = 0.0f64;
    if ga == 0.0 {
        ssmin = ha;
        ssmax = fa;
    } else {
        let mut gasmal = true;
        if ga > fa {
            pmax = 2;
            if (fa / ga) < EPS {
                gasmal = false;
                ssmax = ga;
                if ha > 1.0 {
                    ssmin = fa / (ga / ha);
                } else {
                    ssmin = (fa / ga) * ha;
                }
                clt = 1.0;
                slt = ht / gt;
                srt = 1.0;
                crt = ft / gt;
            }
        }
        if gasmal {
            let d = fa - ha;
            let l = if d == fa { 1.0 } else { d / fa };
            let m = gt / ft;
            let mut t = 2.0 - l;
            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            let r = if l == 0.0 {
                m.abs()
            } else {
                (l * l + mm).sqrt()
            };
            let a = 0.5 * (s + r);
            let smn = ha / a;
            let smx = fa * a;
            if mm == 0.0 {
                if l == 0.0 {
                    t = sign_f(2.0, ft) * sign_f(1.0, gt);
                } else {
                    t = gt / sign_f(d, ft) + m / t;
                }
            } else {
                t = (m / (s + t) + m / (r + l)) * (1.0 + a);
            }
            let l2 = (t * t + 4.0).sqrt();
            crt = 2.0 / l2;
            srt = t / l2;
            clt = (crt + srt * m) / a;
            slt = (ht / ft) * srt / a;
            ssmin = smn;
            ssmax = smx;
        }
    }
    let (csl, snl, csr, snr) = if swap {
        (srt, crt, slt, clt)
    } else {
        (clt, slt, crt, srt)
    };
    let tsign = if pmax == 1 {
        sign_f(1.0, csr) * sign_f(1.0, csl) * sign_f(1.0, f)
    } else if pmax == 2 {
        sign_f(1.0, snr) * sign_f(1.0, csl) * sign_f(1.0, g)
    } else {
        sign_f(1.0, snr) * sign_f(1.0, snl) * sign_f(1.0, h)
    };
    let ssmax = sign_f(ssmax, tsign);
    let ssmin = sign_f(ssmin, tsign * sign_f(1.0, f) * sign_f(1.0, h));
    (ssmin, ssmax, snr, csr, snl, csl)
}

/// DLASR with PIVOT = 'V'.
#[allow(clippy::too_many_arguments)]
fn dlasr(
    side_left: bool,
    direct_fwd: bool,
    m: usize,
    n: usize,
    c: &[f64],
    ci: usize,
    s: &[f64],
    si: usize,
    a: &mut [f64],
    a0: usize,
    lda: usize,
) {
    if side_left {
        let rng: Vec<usize> = if direct_fwd {
            (0..m.saturating_sub(1)).collect()
        } else {
            (0..m.saturating_sub(1)).rev().collect()
        };
        for j in rng {
            let ctemp = c[ci + j];
            let stemp = s[si + j];
            if ctemp != 1.0 || stemp != 0.0 {
                for i in 0..n {
                    let temp = a[a0 + i * lda + j + 1];
                    let aji = a[a0 + i * lda + j];
                    a[a0 + i * lda + j + 1] = ctemp * temp - stemp * aji;
                    a[a0 + i * lda + j] = stemp * temp + ctemp * aji;
                }
            }
        }
    } else {
        let rng: Vec<usize> = if direct_fwd {
            (0..n.saturating_sub(1)).collect()
        } else {
            (0..n.saturating_sub(1)).rev().collect()
        };
        for j in rng {
            let ctemp = c[ci + j];
            let stemp = s[si + j];
            if ctemp != 1.0 || stemp != 0.0 {
                for i in 0..m {
                    let temp = a[a0 + (j + 1) * lda + i];
                    let aij = a[a0 + j * lda + i];
                    a[a0 + (j + 1) * lda + i] = ctemp * temp - stemp * aij;
                    a[a0 + j * lda + i] = stemp * temp + ctemp * aij;
                }
            }
        }
    }
}

/// DLASCL with TYPE = 'G' (normal scaling path).
fn dlascl(cf: f64, ct: f64, m: usize, n: usize, a: &mut [f64], a0: usize, lda: usize) {
    let mul = ct / cf;
    if mul == 1.0 {
        return;
    }
    for j in 0..n {
        for i in 0..m {
            a[a0 + j * lda + i] = a[a0 + j * lda + i] * mul;
        }
    }
}

/// DLASRT('D'): insertion sort for small N (OpenBLAS DLASRT, SELECT = 20).
fn dlasrt_d(n: usize, d: &mut [f64], di: usize) {
    for i in 1..n {
        let mut j = i;
        while j > 0 {
            if d[di + j] > d[di + j - 1] {
                d.swap(di + j, di + j - 1);
                j -= 1;
            } else {
                break;
            }
        }
    }
}

/// DLANST('M'): max abs of a bidiagonal matrix (D length n, E length n-1).
fn dlanst_m(n: usize, d: &[f64], di: usize, e: &[f64], ei: usize) -> f64 {
    let mut anorm = 0.0f64;
    for i in 0..n {
        anorm = anorm.max(d[di + i].abs());
    }
    for i in 0..n.saturating_sub(1) {
        anorm = anorm.max(e[ei + i].abs());
    }
    anorm
}

fn idamax(n: usize, x: &[f64], xi: usize, incx: usize) -> usize {
    if n < 1 || incx == 0 {
        return 0;
    }
    let mut best = 0usize;
    let mut bestv = x[xi].abs();
    let mut ix = xi + incx;
    for i in 1..n {
        let v = x[ix].abs();
        if v > bestv {
            bestv = v;
            best = i;
        }
        ix += incx;
    }
    best
}

// ---------------------------------------------------------------- DLARFG / DLARF1F

fn dlarfg(n: usize, a: &mut [f64], ai: usize, xi: usize, incx: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let mut xnorm = dnrm2(a, xi, n - 1, incx);
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut alpha = a[ai];
    let mut beta = -sign_f(dlapy2(alpha, xnorm), alpha);
    let safmin = SFMIN / EPS;
    let mut knt = 0usize;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            dscal(n - 1, rsafmn, a, xi, incx);
            beta = beta * rsafmn;
            alpha = alpha * rsafmn;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = dnrm2(a, xi, n - 1, incx);
        beta = -sign_f(dlapy2(alpha, xnorm), alpha);
    }
    let tau = (beta - alpha) / beta;
    dscal(n - 1, 1.0 / (alpha - beta), a, xi, incx);
    let mut beta = beta;
    for _ in 0..knt {
        beta = beta * safmin;
    }
    a[ai] = beta;
    tau
}

fn iladlc(m: usize, n: usize, a: &[f64], a0: usize, lda: usize) -> usize {
    let mut lastc = n;
    while lastc > 0 {
        let col = a0 + (lastc - 1) * lda;
        let mut nonzero = false;
        for i in 0..m {
            if a[col + i] != 0.0 {
                nonzero = true;
                break;
            }
        }
        if nonzero {
            break;
        }
        lastc -= 1;
    }
    lastc
}

fn iladlr(m: usize, n: usize, a: &[f64], a0: usize, lda: usize) -> usize {
    let mut lastr = m;
    while lastr > 0 {
        let r = lastr - 1;
        let mut nonzero = false;
        for j in 0..n {
            if a[a0 + j * lda + r] != 0.0 {
                nonzero = true;
                break;
            }
        }
        if nonzero {
            break;
        }
        lastr -= 1;
    }
    lastr
}

/// DLARF1F: applies a real elementary reflector.  `vmem` holds the reflector
/// V at `vi` with stride `incv` (read-only); the matrix C (at `c_off`, leading
/// dimension `ldc`) is in `cbuf` and is updated in place.  V and C may be the
/// same matrix (caller passes a snapshot copy for `vmem` in that case).
#[allow(clippy::too_many_arguments)]
fn dlarf1f(
    apply_left: bool,
    m: usize,
    n: usize,
    vmem: &[f64],
    vi: usize,
    incv: usize,
    tau: f64,
    cbuf: &mut [f64],
    c_off: usize,
    ldc: usize,
) {
    let mut lastv = 1usize;
    let mut lastc = 0usize;
    if tau != 0.0 {
        lastv = if apply_left { m } else { n };
        while lastv > 1 && vmem[vi + (lastv - 1) * incv] == 0.0 {
            lastv -= 1;
        }
        if apply_left {
            lastc = iladlc(lastv, n, cbuf, c_off, ldc);
        } else {
            lastc = iladlr(m, lastv, cbuf, c_off, ldc);
        }
    }
    if lastc == 0 {
        return;
    }
    // strided copy of V(1..lastv): element k (1-based) at vloc[(k-1) * incv]
    let mut vloc = vec![0.0f64; (lastv + 1) * incv + 1];
    for k in 0..lastv {
        vloc[k * incv] = vmem[vi + k * incv];
    }
    if apply_left {
        if lastv == 1 {
            dscal(lastc, 1.0 - tau, cbuf, c_off, ldc);
        } else {
            let mut work = vec![0.0f64; lastv.max(lastc) + 1];
            dgemv_t(
                lastv - 1,
                lastc,
                1.0,
                cbuf,
                c_off + 1,
                ldc,
                &vloc,
                incv,
                incv,
                0.0,
                &mut work,
                0,
                1,
            );
            daxpy(lastc, 1.0, cbuf, c_off, ldc, &mut work, 0, 1);
            daxpy(lastc, -tau, &work, 0, 1, cbuf, c_off, ldc);
            let mut xcopy = vec![0.0f64; lastv - 1];
            for k in 0..lastv - 1 {
                xcopy[k] = vloc[(k + 1) * incv];
            }
            dger(lastv - 1, lastc, -tau, &xcopy, &work, 0, 1, cbuf, c_off + 1, ldc);
        }
    } else if lastv == 1 {
        dscal(lastc, 1.0 - tau, cbuf, c_off, 1);
    } else {
        let mut work = vec![0.0f64; lastv.max(lastc) + 1];
        dgemv_n(
            lastc,
            lastv - 1,
            1.0,
            cbuf,
            c_off + ldc,
            ldc,
            &vloc,
            incv,
            incv,
            0.0,
            &mut work,
            0,
            1,
        );
        daxpy(lastc, 1.0, cbuf, c_off, 1, &mut work, 0, 1);
        daxpy(lastc, -tau, &work, 0, 1, cbuf, c_off, 1);
        dger(lastc, lastv - 1, -tau, &work, &vloc, incv, incv, cbuf, c_off + ldc, ldc);
    }
}

// ---------------------------------------------------------------- QR

fn dgeqr2(m: usize, n: usize, a: &mut [f64], a0: usize, lda: usize, tau: &mut [f64], ti: usize) {
    let k = m.min(n);
    for i in 0..k {
        let t = dlarfg(m - i, a, a0 + i + i * lda, a0 + (i + 1) + i * lda, 1);
        tau[ti + i] = t;
        if i < n - 1 {
            let acopy = a.to_vec();
            dlarf1f(
                true,
                m - i,
                n - i - 1,
                &acopy,
                a0 + i + i * lda,
                1,
                t,
                a,
                a0 + i + (i + 1) * lda,
                lda,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dorm2r(
    side_left: bool,
    trans_n: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    a0: usize,
    lda: usize,
    tau: &[f64],
    ti: usize,
    c: &mut [f64],
    ci: usize,
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let forward = (side_left && !trans_n) || (!side_left && trans_n);
    let idxs: Vec<usize> = if forward {
        (0..k).collect()
    } else {
        (0..k).rev().collect()
    };
    for i in idxs {
        let (mi, ni, ic, jc) = if side_left {
            (m - i, n, i, 0usize)
        } else {
            (m, n - i, 0usize, i)
        };
        dlarf1f(side_left, mi, ni, a, a0 + i + i * lda, 1, tau[ti + i], c, ci + ic + jc * ldc, ldc);
    }
}

#[allow(clippy::too_many_arguments)]
fn dorml2(
    side_left: bool,
    trans_n: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    a0: usize,
    lda: usize,
    tau: &[f64],
    ti: usize,
    c: &mut [f64],
    ci: usize,
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let forward = (side_left && trans_n) || (!side_left && !trans_n);
    let idxs: Vec<usize> = if forward {
        (0..k).collect()
    } else {
        (0..k).rev().collect()
    };
    for i in idxs {
        let (mi, ni, ic, jc) = if side_left {
            (m - i, n, i, 0usize)
        } else {
            (m, n - i, 0usize, i)
        };
        dlarf1f(side_left, mi, ni, a, a0 + i + i * lda, lda, tau[ti + i], c, ci + ic + jc * ldc, ldc);
    }
}

// ---------------------------------------------------------------- DGEBD2 / DORMBR

#[allow(clippy::too_many_arguments)]
fn dgebd2(
    m: usize,
    n: usize,
    a: &mut [f64],
    a0: usize,
    lda: usize,
    d: &mut [f64],
    di: usize,
    e: &mut [f64],
    ei: usize,
    tauq: &mut [f64],
    tqi: usize,
    taup: &mut [f64],
    tpi: usize,
) {
    if m >= n {
        for i in 0..n {
            let t = dlarfg(
                m - i,
                a,
                a0 + i + i * lda,
                a0 + (i + 1).min(m - 1) + i * lda,
                1,
            );
            tauq[tqi + i] = t;
            d[di + i] = a[a0 + i + i * lda];
            if i < n - 1 {
                let acopy = a.to_vec();
                dlarf1f(
                    true,
                    m - i,
                    n - i - 1,
                    &acopy,
                    a0 + i + i * lda,
                    1,
                    t,
                    a,
                    a0 + i + (i + 1) * lda,
                    lda,
                );
                let t2 = dlarfg(
                    n - i - 1,
                    a,
                    a0 + i + (i + 1) * lda,
                    a0 + i + (i + 2).min(n - 1) * lda,
                    lda,
                );
                taup[tpi + i] = t2;
                e[ei + i] = a[a0 + i + (i + 1) * lda];
                let acopy = a.to_vec();
                dlarf1f(
                    false,
                    m - i - 1,
                    n - i - 1,
                    &acopy,
                    a0 + i + (i + 1) * lda,
                    lda,
                    t2,
                    a,
                    a0 + (i + 1) + (i + 1) * lda,
                    lda,
                );
            } else {
                taup[tpi + i] = 0.0;
            }
        }
    } else {
        for i in 0..m {
            let t = dlarfg(
                n - i,
                a,
                a0 + i + i * lda,
                a0 + i + (i + 1).min(n - 1) * lda,
                lda,
            );
            taup[tpi + i] = t;
            d[di + i] = a[a0 + i + i * lda];
            if i < m - 1 {
                let acopy = a.to_vec();
                dlarf1f(
                    false,
                    m - i - 1,
                    n - i,
                    &acopy,
                    a0 + i + i * lda,
                    lda,
                    t,
                    a,
                    a0 + (i + 1) + i * lda,
                    lda,
                );
                let t2 = dlarfg(
                    m - i - 1,
                    a,
                    a0 + (i + 1) + i * lda,
                    a0 + (i + 2).min(m - 1) + i * lda,
                    1,
                );
                tauq[tqi + i] = t2;
                e[ei + i] = a[a0 + (i + 1) + i * lda];
                let acopy = a.to_vec();
                dlarf1f(
                    true,
                    m - i - 1,
                    n - i - 1,
                    &acopy,
                    a0 + (i + 1) + i * lda,
                    1,
                    t2,
                    a,
                    a0 + (i + 1) + (i + 1) * lda,
                    lda,
                );
            } else {
                tauq[tqi + i] = 0.0;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dormbr(
    vect_q: bool,
    side_left: bool,
    trans_n: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    a0: usize,
    lda: usize,
    tau: &[f64],
    ti: usize,
    c: &mut [f64],
    ci: usize,
    ldc: usize,
) {
    let nq = if side_left { m } else { n };
    if vect_q {
        if nq >= k {
            dorm2r(side_left, trans_n, m, n, k, a, a0, lda, tau, ti, c, ci, ldc);
        } else if nq > 1 {
            let (mi, ni, i1, i2) = if side_left {
                (m - 1, n, 1usize, 0usize)
            } else {
                (m, n - 1, 0usize, 1usize)
            };
            dorm2r(
                side_left,
                trans_n,
                mi,
                ni,
                nq - 1,
                a,
                a0 + 1,
                lda,
                tau,
                ti,
                c,
                ci + i1 + i2 * ldc,
                ldc,
            );
        }
    } else {
        let transt_n = !trans_n;
        if nq > k {
            dorml2(side_left, transt_n, m, n, k, a, a0, lda, tau, ti, c, ci, ldc);
        } else if nq > 1 {
            let (mi, ni, i1, i2) = if side_left {
                (m - 1, n, 1usize, 0usize)
            } else {
                (m, n - 1, 0usize, 1usize)
            };
            dorml2(
                side_left,
                transt_n,
                mi,
                ni,
                nq - 1,
                a,
                a0 + lda,
                lda,
                tau,
                ti,
                c,
                ci + i1 + i2 * ldc,
                ldc,
            );
        }
    }
}

// ---------------------------------------------------------------- DBDSQR

#[allow(clippy::too_many_arguments)]
fn dbdsqr(
    n: usize,
    ncvt: usize,
    nru: usize,
    ncc: usize,
    d: &mut [f64],
    di: usize,
    e: &mut [f64],
    ei: usize,
    vt: &mut [f64],
    vti: usize,
    ldvt: usize,
    u: &mut [f64],
    ui: usize,
    ldu: usize,
    c: &mut [f64],
    ci: usize,
    ldc: usize,
) {
    let _ = ldu;
    macro_rules! dg {
        ($i:expr) => {
            d[di + ($i as usize) - 1]
        };
    }
    macro_rules! set_d {
        ($i:expr, $v:expr) => {
            d[di + ($i as usize) - 1] = $v;
        };
    }
    macro_rules! eg {
        ($i:expr) => {
            e[ei + ($i as usize) - 1]
        };
    }
    macro_rules! set_e {
        ($i:expr, $v:expr) => {
            e[ei + ($i as usize) - 1] = $v;
        };
    }
    macro_rules! vtr {
        ($i:expr, $j:expr) => {
            vti + (($i as usize) - 1) + (($j as usize) - 1) * ldvt
        };
    }
    let nm1 = (n - 1) as i64;
    let nm12 = nm1 + nm1;
    let nm13 = nm12 + nm1;
    let mut idir: i64 = 0;
    let eps = EPS;
    let unfl = SFMIN;
    let tolmul = 98.70149282610821f64;
    let tol = tolmul * eps;
    let mut smax = 0.0f64;
    for i in 1..=(n as i64) {
        smax = smax.max(dg!(i).abs());
    }
    for i in 1..(n as i64) {
        smax = smax.max(eg!(i).abs());
    }
    let thresh;
    if tol >= 0.0 {
        let mut sminoa = dg!(1).abs();
        if sminoa != 0.0 {
            let mut mu = sminoa;
            for i in 2..=(n as i64) {
                mu = dg!(i).abs() * (mu / (mu + eg!(i - 1).abs()));
                sminoa = sminoa.min(mu);
                if sminoa == 0.0 {
                    break;
                }
            }
        }
        sminoa = sminoa / (n as f64).sqrt();
        thresh = (tol * sminoa).max(6.0 * ((n as f64) * ((n as f64) * unfl)));
    } else {
        thresh = (tol.abs() * smax).max(6.0 * ((n as f64) * ((n as f64) * unfl)));
    }
    let maxitdivn = 6 * n as i64;
    let mut iterdivn: i64 = 0;
    let mut it: i64 = -1;
    let mut oldll: i64 = -1;
    let mut oldm: i64 = -1;
    let mut m: i64 = n as i64;
    let mut smin: f64 = 0.0;
    let mut work = vec![0.0f64; 4 * n + 8];
    let mut state = 60;
    loop {
        if state == 60 {
            if m <= 1 {
                state = 160;
                continue;
            }
            if it >= n as i64 {
                it -= n as i64;
                iterdivn += 1;
                if iterdivn >= maxitdivn {
                    state = 200;
                    continue;
                }
            }
            if tol < 0.0 && dg!(m).abs() <= thresh {
                set_d!(m, 0.0);
            }
            smax = dg!(m).abs();
            let mut ll: i64 = 0;
            let mut found = false;
            for lll in 1..m {
                let llx = m - lll;
                let abss = dg!(llx).abs();
                let abse = eg!(llx).abs();
                if tol < 0.0 && abss <= thresh {
                    set_d!(llx, 0.0);
                }
                if abse <= thresh {
                    found = true;
                    ll = llx;
                    break;
                }
                smax = smax.max(abss).max(abse);
            }
            if !found {
                ll = 0;
            } else {
                set_e!(ll, 0.0);
                if ll == m - 1 {
                    m -= 1;
                    state = 60;
                    continue;
                }
            }
            ll += 1;
            if ll == m - 1 {
                let (sigmn, sigmx, sinr, cosr, sinl, cosl) = dlasv2(dg!(m - 1), eg!(m - 1), dg!(m));
                set_d!(m - 1, sigmx);
                set_e!(m - 1, 0.0);
                set_d!(m, sigmn);
                if ncvt > 0 {
                    drot_same(
                        ncvt,
                        vt,
                        vtr!(m - 1, 1),
                        ldvt,
                        vtr!(m, 1),
                        ldvt,
                        cosr,
                        sinr,
                    );
                }
                if nru > 0 {
                    drot_same(
                        nru,
                        u,
                        ui + (m as usize) - 2,
                        1,
                        ui + (m as usize) - 1,
                        1,
                        cosl,
                        sinl,
                    );
                }
                if ncc > 0 {
                    drot_same(
                        ncc,
                        c,
                        ci + (m as usize) - 2,
                        ldc,
                        ci + (m as usize) - 1,
                        ldc,
                        cosl,
                        sinl,
                    );
                }
                m -= 2;
                state = 60;
                continue;
            }
            if ll > oldm || m < oldll {
                idir = if dg!(ll).abs() >= dg!(m).abs() { 1 } else { 2 };
            }
            if idir == 1 {
                if eg!(m - 1).abs() <= tol.abs() * dg!(m).abs()
                    || (tol < 0.0 && eg!(m - 1).abs() <= thresh)
                {
                    set_e!(m - 1, 0.0);
                    state = 60;
                    continue;
                }
                if tol >= 0.0 {
                    let mut mu = dg!(ll).abs();
                    smin = mu;
                    let mut jump = false;
                    for lll in ll..m {
                        if eg!(lll).abs() <= tol * mu {
                            set_e!(lll, 0.0);
                            jump = true;
                            break;
                        }
                        mu = dg!(lll + 1).abs() * (mu / (mu + eg!(lll).abs()));
                        smin = smin.min(mu);
                    }
                    if jump {
                        state = 60;
                        continue;
                    }
                }
            } else {
                if eg!(ll).abs() <= tol.abs() * dg!(ll).abs()
                    || (tol < 0.0 && eg!(ll).abs() <= thresh)
                {
                    set_e!(ll, 0.0);
                    state = 60;
                    continue;
                }
                if tol >= 0.0 {
                    let mut mu = dg!(m).abs();
                    smin = mu;
                    let mut jump = false;
                    let mut lll = m - 1;
                    while lll >= ll {
                        if eg!(lll).abs() <= tol * mu {
                            set_e!(lll, 0.0);
                            jump = true;
                            break;
                        }
                        mu = dg!(lll).abs() * (mu / (mu + eg!(lll).abs()));
                        smin = smin.min(mu);
                        lll -= 1;
                    }
                    if jump {
                        state = 60;
                        continue;
                    }
                }
            }
            oldll = ll;
            oldm = m;
            let shift;
            if tol >= 0.0 && (n as f64) * tol * (smin / smax) <= eps.max(tol * 0.01) {
                shift = 0.0;
            } else {
                let mut sh;
                let sll;
                if idir == 1 {
                    sll = dg!(ll).abs();
                    sh = dlas2(dg!(m - 1), eg!(m - 1), dg!(m)).0;
                } else {
                    sll = dg!(m).abs();
                    sh = dlas2(dg!(ll), eg!(ll), dg!(ll + 1)).0;
                }
                if sll > 0.0 {
                    let t = sh / sll;
                    if t * t < eps {
                        sh = 0.0;
                    }
                }
                shift = sh;
            }
            it += m - ll;
            if shift == 0.0 {
                if idir == 1 {
                    let mut cs = 1.0f64;
                    let mut oldcs = 1.0f64;
                    let mut oldsn = 0.0f64;
                    for i in ll..m {
                        let (c1, sn, r) = dlartg(dg!(i) * cs, eg!(i));
                        cs = c1;
                        if i > ll {
                            set_e!(i - 1, oldsn * r);
                        }
                        let (c2, s2, dnew) = dlartg(oldcs * r, dg!(i + 1) * sn);
                        oldcs = c2;
                        oldsn = s2;
                        set_d!(i, dnew);
                        let w = (i - ll) as usize;
                        work[w] = cs;
                        work[w + nm1 as usize] = sn;
                        work[w + nm12 as usize] = oldcs;
                        work[w + nm13 as usize] = oldsn;
                    }
                    let h = dg!(m) * cs;
                    set_d!(m, h * oldcs);
                    set_e!(m - 1, h * oldsn);
                    if ncvt > 0 {
                        dlasr(
                            true,
                            true,
                            (m - ll + 1) as usize,
                            ncvt,
                            &work,
                            0,
                            &work,
                            nm1 as usize,
                            vt,
                            vtr!(ll, 1),
                            ldvt,
                        );
                    }
                    if ncc > 0 {
                        dlasr(
                            true,
                            true,
                            (m - ll + 1) as usize,
                            ncc,
                            &work,
                            nm12 as usize,
                            &work,
                            nm13 as usize,
                            c,
                            ci + (ll as usize) - 1,
                            ldc,
                        );
                    }
                    if eg!(m - 1).abs() <= thresh {
                        set_e!(m - 1, 0.0);
                    }
                } else {
                    let mut cs = 1.0f64;
                    let mut oldcs = 1.0f64;
                    let mut oldsn = 0.0f64;
                    let mut i = m;
                    while i >= ll + 1 {
                        let (c1, sn, r) = dlartg(dg!(i) * cs, eg!(i - 1));
                        cs = c1;
                        if i < m {
                            set_e!(i, oldsn * r);
                        }
                        let (c2, s2, dnew) = dlartg(oldcs * r, dg!(i - 1) * sn);
                        oldcs = c2;
                        oldsn = s2;
                        set_d!(i, dnew);
                        let w = (i - ll - 1) as usize;
                        work[w] = cs;
                        work[w + nm1 as usize] = -sn;
                        work[w + nm12 as usize] = oldcs;
                        work[w + nm13 as usize] = -oldsn;
                        i -= 1;
                    }
                    let h = dg!(ll) * cs;
                    set_d!(ll, h * oldcs);
                    set_e!(ll, h * oldsn);
                    if ncvt > 0 {
                        dlasr(
                            true,
                            false,
                            (m - ll + 1) as usize,
                            ncvt,
                            &work,
                            nm12 as usize,
                            &work,
                            nm13 as usize,
                            vt,
                            vtr!(ll, 1),
                            ldvt,
                        );
                    }
                    if ncc > 0 {
                        dlasr(
                            true,
                            false,
                            (m - ll + 1) as usize,
                            ncc,
                            &work,
                            0,
                            &work,
                            nm1 as usize,
                            c,
                            ci + (ll as usize) - 1,
                            ldc,
                        );
                    }
                    if eg!(ll).abs() <= thresh {
                        set_e!(ll, 0.0);
                    }
                }
            } else if idir == 1 {
                let mut f = (dg!(ll).abs() - shift) * (sign_f(1.0, dg!(ll)) + shift / dg!(ll));
                let mut g = eg!(ll);
                for i in ll..m {
                    let (cosr, sinr, r) = dlartg(f, g);
                    if i > ll {
                        set_e!(i - 1, r);
                    }
                    f = cosr * dg!(i) + sinr * eg!(i);
                    let ei_new = cosr * eg!(i) - sinr * dg!(i);
                    set_e!(i, ei_new);
                    g = sinr * dg!(i + 1);
                    let dnext = cosr * dg!(i + 1);
                    set_d!(i + 1, dnext);
                    let (cosl, sinl, r2) = dlartg(f, g);
                    set_d!(i, r2);
                    f = cosl * eg!(i) + sinl * dg!(i + 1);
                    let dnext2 = cosl * dg!(i + 1) - sinl * eg!(i);
                    set_d!(i + 1, dnext2);
                    if i < m - 1 {
                        g = sinl * eg!(i + 1);
                        let enext = cosl * eg!(i + 1);
                        set_e!(i + 1, enext);
                    }
                    let w = (i - ll) as usize;
                    work[w] = cosr;
                    work[w + nm1 as usize] = sinr;
                    work[w + nm12 as usize] = cosl;
                    work[w + nm13 as usize] = sinl;
                }
                set_e!(m - 1, f);
                if ncvt > 0 {
                    dlasr(
                        true,
                        true,
                        (m - ll + 1) as usize,
                        ncvt,
                        &work,
                        0,
                        &work,
                        nm1 as usize,
                        vt,
                        vtr!(ll, 1),
                        ldvt,
                    );
                }
                if ncc > 0 {
                    dlasr(
                        true,
                        true,
                        (m - ll + 1) as usize,
                        ncc,
                        &work,
                        nm12 as usize,
                        &work,
                        nm13 as usize,
                        c,
                        ci + (ll as usize) - 1,
                        ldc,
                    );
                }
                if eg!(m - 1).abs() <= thresh {
                    set_e!(m - 1, 0.0);
                }
            } else {
                let mut f = (dg!(m).abs() - shift) * (sign_f(1.0, dg!(m)) + shift / dg!(m));
                let mut g = eg!(m - 1);
                let mut i = m;
                while i >= ll + 1 {
                    let (cosr, sinr, r) = dlartg(f, g);
                    if i < m {
                        set_e!(i, r);
                    }
                    f = cosr * dg!(i) + sinr * eg!(i - 1);
                    let enew = cosr * eg!(i - 1) - sinr * dg!(i);
                    set_e!(i - 1, enew);
                    g = sinr * dg!(i - 1);
                    let dprev = cosr * dg!(i - 1);
                    set_d!(i - 1, dprev);
                    let (cosl, sinl, r2) = dlartg(f, g);
                    set_d!(i, r2);
                    f = cosl * eg!(i - 1) + sinl * dg!(i - 1);
                    let dprev2 = cosl * dg!(i - 1) - sinl * eg!(i - 1);
                    set_d!(i - 1, dprev2);
                    if i > ll + 1 {
                        g = sinl * eg!(i - 2);
                        let eprev = cosl * eg!(i - 2);
                        set_e!(i - 2, eprev);
                    }
                    let w = (i - ll - 1) as usize;
                    work[w] = cosr;
                    work[w + nm1 as usize] = -sinr;
                    work[w + nm12 as usize] = cosl;
                    work[w + nm13 as usize] = -sinl;
                    i -= 1;
                }
                set_e!(ll, f);
                if eg!(ll).abs() <= thresh {
                    set_e!(ll, 0.0);
                }
                if ncvt > 0 {
                    dlasr(
                        true,
                        false,
                        (m - ll + 1) as usize,
                        ncvt,
                        &work,
                        nm12 as usize,
                        &work,
                        nm13 as usize,
                        vt,
                        vtr!(ll, 1),
                        ldvt,
                    );
                }
                if ncc > 0 {
                    dlasr(
                        true,
                        false,
                        (m - ll + 1) as usize,
                        ncc,
                        &work,
                        0,
                        &work,
                        nm1 as usize,
                        c,
                        ci + (ll as usize) - 1,
                        ldc,
                    );
                }
            }
            state = 60;
            continue;
        } else if state == 160 {
            break;
        } else {
            break;
        }
    }
    for i in 1..=(n as i64) {
        if dg!(i) == 0.0 {
            set_d!(i, 0.0);
        }
        if dg!(i) < 0.0 {
            let v = -dg!(i);
            set_d!(i, v);
            if ncvt > 0 {
                dscal(ncvt, -1.0, vt, vtr!(i, 1), ldvt);
            }
        }
    }
    for i in 1..(n as i64) {
        let mut isub: i64 = 1;
        let mut sminv = dg!(1);
        for j in 2..=(n as i64 + 1 - i) {
            if dg!(j) <= sminv {
                isub = j;
                sminv = dg!(j);
            }
        }
        let last = n as i64 + 1 - i;
        if isub != last {
            let tmp = dg!(last);
            set_d!(isub, tmp);
            set_d!(last, sminv);
            if ncvt > 0 {
                dswap_same(ncvt, vt, vtr!(isub, 1), ldvt, vtr!(last, 1), ldvt);
            }
            if nru > 0 {
                dswap_same(nru, u, ui + (isub as usize) - 1, 1, ui + (last as usize) - 1, 1);
            }
            if ncc > 0 {
                dswap_same(ncc, c, ci + (isub as usize) - 1, ldc, ci + (last as usize) - 1, ldc);
            }
        }
    }
}

/// DLASDQ with UPLO = 'U', SQRE = 0 (the small path in DLALSD).
#[allow(clippy::too_many_arguments)]
fn dlasdq(
    n: usize,
    ncvt: usize,
    nru: usize,
    ncc: usize,
    d: &mut [f64],
    e: &mut [f64],
    vt: &mut [f64],
    ldvt: usize,
    u: &mut [f64],
    ldu: usize,
    c: &mut [f64],
    ldc: usize,
) {
    dbdsqr(n, ncvt, nru, ncc, d, 0, e, 0, vt, 0, ldvt, u, 0, ldu, c, 0, ldc);
    // sort singular values into ascending order
    for i in 0..n {
        let mut isub = i;
        let mut smin = d[i];
        for j in i + 1..n {
            if d[j] < smin {
                isub = j;
                smin = d[j];
            }
        }
        if isub != i {
            d[isub] = d[i];
            d[i] = smin;
            if ncvt > 0 {
                dswap_same(ncvt, vt, isub, ldvt, i, ldvt);
            }
            if nru > 0 {
                dswap_same(nru, u, isub, 1, i, 1);
            }
            if ncc > 0 {
                dswap_same(ncc, c, isub, ldc, i, ldc);
            }
        }
    }
}

/// DLALSD small path (N <= SMLSIZ = 25), RCOND = -1, NRHS = 1.
fn dlalsd(n: usize, d: &mut [f64], e: &mut [f64], b: &mut [f64], ldb: usize) -> usize {
    let mut rank = 0usize;
    if n == 0 {
        return rank;
    }
    let orgnrm = dlanst_m(n, d, 0, e, 0);
    if orgnrm == 0.0 {
        for i in 0..n {
            b[i] = 0.0;
        }
        return rank;
    }
    dlascl(orgnrm, 1.0, n, 1, d, 0, n);
    dlascl(orgnrm, 1.0, n - 1, 1, e, 0, n - 1);
    let mut vt = vec![0.0f64; n * n];
    for i in 0..n {
        vt[i + i * n] = 1.0;
    }
    let mut u = vec![0.0f64; 1];
    dlasdq(n, n, 0, 1, d, e, &mut vt, n, &mut u, n, b, ldb);
    let imax = idamax(n, d, 0, 1);
    let tol = EPS * d[imax].abs();
    for i in 0..n {
        if d[i] <= tol {
            b[i] = 0.0;
        } else {
            dlascl(d[i], 1.0, 1, 1, b, i, ldb);
            rank += 1;
        }
    }
    // DGEMM('T','N',N,1,N,1,VT,N,B,LDB,0,out,N): 4x8 kernel sequential FMA.
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for k in 0..n {
            acc = vt[i * n + k].mul_add(b[k], acc);
        }
        out[i] = acc;
    }
    for i in 0..n {
        b[i] = out[i];
    }
    dlascl(1.0, orgnrm, n, 1, d, 0, n);
    dlasrt_d(n, d, 0);
    dlascl(orgnrm, 1.0, n, 1, b, 0, ldb);
    rank
}

// ---------------------------------------------------------------- DGELSD (m x 2, m x 3)

fn lstsq_small(a_col: &[f64], b_in: &[f64], m: usize, n: usize) -> Vec<f64> {
    let ldb = m.max(n);
    let mut a = a_col.to_vec();
    let mut b = vec![0.0f64; ldb];
    for i in 0..m {
        b[i] = b_in[i];
    }
    let mut tau = vec![0.0f64; n];
    dgeqr2(m, n, &mut a, 0, m, &mut tau, 0);
    dorm2r(true, false, m, 1, n, &a, 0, m, &tau, 0, &mut b, 0, ldb);
    for j in 0..n - 1 {
        for i in j..n - 1 {
            a[1 + i + j * m] = 0.0;
        }
    }
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    let mut tauq = vec![0.0f64; n];
    let mut taup = vec![0.0f64; n];
    dgebd2(
        n,
        n,
        &mut a,
        0,
        m,
        &mut d,
        0,
        &mut e,
        0,
        &mut tauq,
        0,
        &mut taup,
        0,
    );
    dormbr(true, true, false, n, 1, n, &a, 0, m, &tauq, 0, &mut b, 0, ldb);
    dlalsd(n, &mut d, &mut e, &mut b, ldb);
    dormbr(false, true, true, n, 1, n, &a, 0, m, &taup, 0, &mut b, 0, ldb);
    b[..n].to_vec()
}

/// Solve min ||A x - b||_2 for an m x 3 matrix A given column-major in `a_col`
/// (length 3*m: column 0, 1, 2) and right-hand side `b` (length m), matching
/// NumPy's `np.linalg.lstsq(A, b, rcond=None)[0]` bit for bit.
pub(crate) fn lstsq_m3(a_col: &[f64], b_in: &[f64], m: usize) -> [f64; 3] {
    let v = lstsq_small(a_col, b_in, m, 3);
    [v[0], v[1], v[2]]
}

/// Solve min ||A x - b||_2 for an m x 2 matrix A given column-major in `a_col`
/// (length 2*m: column 0, 1) and right-hand side `b` (length m), matching
/// NumPy's `np.linalg.lstsq(A, b, rcond=None)[0]` bit for bit.
pub(crate) fn lstsq_m2(a_col: &[f64], b_in: &[f64], m: usize) -> [f64; 2] {
    let v = lstsq_small(a_col, b_in, m, 2);
    [v[0], v[1]]
}
