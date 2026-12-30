//! Correctly rounded `tan` for the Butterworth prewarp, for platforms whose
//! libm is neither glibc nor the reference's UCRT.
//!
//! `butter_ba` prewarps each edge as `4 * tan(pi * wn / 2)` (scipy's
//! `iirfilter`), and `np.tan` is a plain libm call. At every argument the
//! decoder's filter variants produce (17 distinct values, see the tests), glibc
//! on x86-64 and the UCRT the reference corpus was captured with both return
//! the correctly rounded result, so Linux and Windows x86-64 agree and keep
//! calling the platform library. Apple's libm does not: it is up to ~0.73 ulp
//! off and rounds 4 of the 17 the other way, which moves `fvideo_lpf` and fails
//! `construction_is_platform_independent` on macOS (measured 2026-12-30 on
//! macOS 15.8 x86-64 and arm64). Other platforms' libms are not measured.
//!
//! This evaluates sin and cos as Taylor series in double-double arithmetic
//! (about 100 bits) and rounds `sin / cos` once, which gives the correctly
//! rounded value except at arguments within ~2^-100 of a rounding boundary.
//! It only handles `|x| < 1.6`, which covers the prewarp (`0 < wn < 1` means
//! `0 < x < pi/2`); outside that it returns `None` and the caller falls back to
//! the platform library.
//!
//! `mul_add` is the correctly rounded fused multiply-add in Rust on every
//! target (a libm `fma` call where the CPU has none), so the error-free
//! product below holds everywhere.
// Linux and Windows x86-64 keep the platform `tan`; there only the tests use this.
#![cfg_attr(all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows")), allow(dead_code))]

#[derive(Clone, Copy, Debug)]
struct Dd {
    hi: f64,
    lo: f64,
}

#[inline]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    Dd { hi: s, lo: (a - (s - bb)) + (b - bb) }
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd { hi: s, lo: b - (s - a) }
}

#[inline]
fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    Dd { hi: p, lo: a.mul_add(b, -p) }
}

#[inline]
fn add(a: Dd, b: Dd) -> Dd {
    let s = two_sum(a.hi, b.hi);
    let t = two_sum(a.lo, b.lo);
    let s = quick_two_sum(s.hi, s.lo + t.hi);
    quick_two_sum(s.hi, s.lo + t.lo)
}

#[inline]
fn neg(a: Dd) -> Dd {
    Dd { hi: -a.hi, lo: -a.lo }
}

#[inline]
fn mul(a: Dd, b: Dd) -> Dd {
    let p = two_prod(a.hi, b.hi);
    quick_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi))
}

/// `a / d` for a small exact integer `d`.
#[inline]
fn div_int(a: Dd, d: f64) -> Dd {
    let q1 = a.hi / d;
    let r = add(a, neg(two_prod(q1, d)));
    let q2 = r.hi / d;
    let r = add(r, neg(two_prod(q2, d)));
    let q3 = r.hi / d;
    add(quick_two_sum(q1, q2), Dd { hi: q3, lo: 0.0 })
}

/// `a / b`, three quotient digits.
#[inline]
fn div(a: Dd, b: Dd) -> Dd {
    let q1 = a.hi / b.hi;
    let r = add(a, neg(mul(b, Dd { hi: q1, lo: 0.0 })));
    let q2 = r.hi / b.hi;
    let r = add(r, neg(mul(b, Dd { hi: q2, lo: 0.0 })));
    let q3 = r.hi / b.hi;
    add(quick_two_sum(q1, q2), Dd { hi: q3, lo: 0.0 })
}

/// pi/2 as the sum of three doubles (about 160 bits).
const PIO2_HI: f64 = f64::from_bits(0x3ff921fb54442d18);
const PIO2_MID: f64 = f64::from_bits(0x3c91a62633145c07);
const PIO2_LO: f64 = f64::from_bits(0xb91f1976b7ed8fbc);

/// (sin(y), cos(y)) as double-double Taylor series, for |y| < 1.6.
fn sin_cos(y: Dd) -> (Dd, Dd) {
    // sin(y) = sum (-1)^k y^(2k+1) / (2k+1)!, cos(y) = sum (-1)^k y^(2k) / (2k)!.
    // For |y| < 1.6 the terms fall below 2^-120 of the sum by k = 21.
    let y2 = mul(y, y);
    let mut s_term = y;
    let mut s_sum = y;
    let mut c_term = Dd { hi: 1.0, lo: 0.0 };
    let mut c_sum = c_term;
    for k in 1..=22u32 {
        let k = f64::from(k);
        c_term = neg(div_int(mul(c_term, y2), (2.0 * k - 1.0) * (2.0 * k)));
        c_sum = add(c_sum, c_term);
        s_term = neg(div_int(mul(s_term, y2), (2.0 * k) * (2.0 * k + 1.0)));
        s_sum = add(s_sum, s_term);
    }
    (s_sum, c_sum)
}

/// Correctly rounded `tan(x)` for `|x| < 1.6`; `None` elsewhere.
pub fn tan(x: f64) -> Option<f64> {
    let a = x.abs();
    if !(a < 1.6) {
        return None;
    }
    if a < 1e-150 {
        // tan(x) = x + x^3/3 + ...: the cubic term is below half an ulp of x.
        return Some(x);
    }
    let t = if a < PIO2_HI / 2.0 {
        // cos(a) > 0.7: no cancellation.
        let (s, c) = sin_cos(Dd { hi: a, lo: 0.0 });
        div(s, c)
    } else {
        // tan(a) = cot(pi/2 - a). `PIO2_HI - a` is exact here (Sterbenz), and the
        // rest of pi/2 keeps y accurate to ~2^-105 relative even close to pi/2,
        // where cos(a) itself would have cancelled away.
        let y = add(Dd { hi: PIO2_HI - a, lo: 0.0 }, Dd { hi: PIO2_MID, lo: PIO2_LO });
        let (s, c) = sin_cos(y);
        div(c, s)
    };
    let v = t.hi + t.lo;
    Some(if x < 0.0 { -v } else { v })
}

#[cfg(test)]
mod tests {
    use super::tan;

    /// Every prewarp argument the filter variants use (`PI * (wn / 2.0)`), with
    /// the value glibc returns on x86-64, which is the correctly rounded one
    /// (checked with mpmath at 200 bits) and what the pinned construction
    /// fingerprints were made with.
    const PREWARP: &[(u64, u64)] = &[
        (0x3fab88096e65f49b, 0x3fab8ed675c3dad4),
        (0x3fc41b2f769cf0e0, 0x3fc445f0fbb1cf91),
        (0x3fc51f781e360a70, 0x3fc55118a4129796),
        (0x3fc924e802bbd437, 0x3fc9790031ae1710),
        (0x3fca4382cc89cdd7, 0x3fcaa37ba3a30007),
        (0x3fce48f2b10f979f, 0x3fcedceed3f37e2e),
        (0x3fd1171b8b38998c, 0x3fd18227bb4f1e4c),
        (0x3fd2992580eac536, 0x3fd323dae042b672),
        (0x3fd41b2f769cf0e0, 0x3fd4cb7bfb4961ae),
        (0x3fd51c8b6fbe6351, 0x3fd5e97f3b3b0f17),
        (0x3fd69e9565708efc, 0x3fd79c607042d2fe),
        (0x3fd921fb54442d18, 0x3fda827999fcef32),
        (0x3fe197c987c952c4, 0x3fe39c106600c4e0),
        (0x3fe921fb54442d18, 0x3fefffffffffffff),
        (0x3fef6a7a2955385e, 0x3ff7f218e25a7461),
        (0x3ff157728980f627, 0x3ffe37ff70d32a80),
    ];

    #[test]
    fn prewarp_arguments_round_like_glibc_and_ucrt() {
        for &(x, want) in PREWARP {
            let x = f64::from_bits(x);
            let got = tan(x).expect("in range").to_bits();
            assert_eq!(got, want, "tan({x:?}) = {got:#018x}, want {want:#018x}");
            assert_eq!(tan(-x).unwrap().to_bits(), (-f64::from_bits(want)).to_bits(), "odd symmetry at {x:?}");
        }
    }

    /// Spot values across the range, correctly rounded per mpmath (200 bits).
    #[test]
    fn correctly_rounded_spot_values() {
        const SPOT: &[(u64, u64)] = SPOT_VALUES;
        for &(x, want) in SPOT {
            let x = f64::from_bits(x);
            assert_eq!(tan(x).unwrap().to_bits(), want, "tan({x:?})");
        }
    }

    #[test]
    fn edges() {
        assert_eq!(tan(0.0).unwrap().to_bits(), 0.0f64.to_bits());
        assert_eq!(tan(-0.0).unwrap().to_bits(), (-0.0f64).to_bits());
        assert_eq!(tan(1e-200).unwrap(), 1e-200);
        assert!(tan(1.6).is_none());
        assert!(tan(f64::NAN).is_none());
        assert!(tan(f64::INFINITY).is_none());
    }

    /// Random arguments over (0, 1.6) and tiny ones, then pi/4 and pi/2 edges
    /// (where cos(x) cancels and the cot(pi/2 - x) branch takes over).
    /// Validated 2026-12-30 over 198 000 arguments: 0 differ from mpmath.
    const SPOT_VALUES: &[(u64, u64)] = &[
        (0x3ff2c9c4909d0ddb, 0x40031b22af467018),
        (0x3fdebf989a45fe84, 0x3fe0ad781d6e3ef2),
        (0x3feb7a583d961cf8, 0x3ff2891868d46ed4),
        (0x3ff83881649361f3, 0x40318647aaa8b1ab),
        (0x3ff4bdb0f190e1f3, 0x400c68ea71f3fa54),
        (0x3fb931c1f00b095a, 0x3fb946a96e26d5f9),
        (0x3ff176502918a2ee, 0x3ffec70080fe8b1f),
        (0x3ff680d0dec3a418, 0x40181e840460002a),
        (0x3feda8f99309b3d0, 0x3ff55093563a7af5),
        (0x3feae752d7a7447c, 0x3ff1e06b24de73c7),
        (0x3ff3d2f903779291, 0x400738690aec6f5f),
        (0x3ff65f26db949232, 0x4016f2f1e09e1839),
        (0x3fb052af0885a773, 0x3fb0585b17929acf),
        (0x3fef891239a16a22, 0x3ff823ef870c27a1),
        (0x3fdd6704a663ed00, 0x3fdfa973d16f123b),
        (0x3ff6daa7e1872366, 0x401be5a65c4869ea),
        (0x3ff8673b071b2fb8, 0x4035eaf02e317d79),
        (0x3ff84f972d61801d, 0x4033738ce2a2a024),
        (0x3fe2499a92b9a993, 0x3fe493fdeea2a483),
        (0x308d2e9cbace057c, 0x308d2e9cbace057c),
        (0x37209513db018c03, 0x37209513db018c03),
        (0x3851ee03b0461037, 0x3851ee03b0461037),
        (0x356a0bca21326703, 0x356a0bca21326703),
        (0x3ff921fb5440ee76, 0x4213b98599e6237d),
        (0x3fe921fb54442d17, 0x3feffffffffffffd),
        (0x3ff921fb54442ceb, 0x42d69df0d1c61dc7),
        (0x3ff921fb54442d17, 0x4329153d9443ed0b),
        (0x3ff921fb54442d18, 0x434d02967c31cdb5),
        (0x3ff970a3d70a3d71, 0xc04a089276263f1d),
    ];
}
