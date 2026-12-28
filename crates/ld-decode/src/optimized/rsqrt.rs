//! AMD's `rsqrtss` reciprocal-square-root estimate, pinned bit-for-bit.
//!
//! `image_cancel_project` is a port of a numba `fastmath` kernel whose
//! `np.float32(1.0) / np.sqrt(x)` LLVM expands to `rsqrtss` followed by one
//! Newton step. `rsqrtss` is only specified to 1.5 * 2^-12 relative error:
//! AMD and Intel CPUs return different last bits for the same input. The
//! reference goldens were captured on an AMD machine (numba 0.68.1, Windows
//! x64), so calling the instruction made the pinned hashes depend on the CPU
//! that ran the test. The Windows CI run on an Intel Xeon runner returned
//! Intel's table (its hash matches the Intel table exactly), while the Linux
//! CI run on an AMD EPYC runner and the local AMD machine matched.
//!
//! This module replaces the instruction with AMD Zen's result table. The
//! estimate depends only on the sign, the exponent and the top 12 mantissa
//! bits (the low 11 mantissa bits are ignored); the 4096-entry 12-bit
//! mantissa table is stored per exponent parity (odd exponents first, then
//! even) in `data/rsqrtss_amd.bin`. The table was read from `_mm_rsqrt_ss` on
//! an AMD Ryzen 7 5800X3D, and the model below was checked against the
//! instruction on all 2^32 inputs with 0 mismatches, specials included.

static TABLE_BYTES: &[u8] = include_bytes!("data/rsqrtss_amd.bin");
const _: () = assert!(TABLE_BYTES.len() == 8192 * 2);

/// Bit-exact model of AMD Zen's `rsqrtss` on `x`.
#[inline]
pub(crate) fn rsqrt_amd(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = bits >> 31;
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x007f_ffff;
    if exp == 0 {
        // Zero and subnormal inputs give a signed infinity.
        return f32::from_bits((sign << 31) | 0x7f80_0000);
    }
    if exp == 0xff {
        if mant == 0 {
            // rsqrt(+inf) = +0, rsqrt(-inf) = default NaN.
            return if sign != 0 {
                f32::from_bits(0xffc0_0000)
            } else {
                0.0
            };
        }
        // NaN keeps its payload and is quieted.
        return f32::from_bits(bits | 0x0040_0000);
    }
    if sign != 0 {
        return f32::from_bits(0xffc0_0000);
    }
    // Odd biased exponents use the first half of the table, even the second.
    let parity = ((exp & 1) ^ 1) as usize;
    let idx = parity * 4096 + (mant >> 11) as usize;
    let off = idx * 2;
    let entry = u16::from_le_bytes([TABLE_BYTES[off], TABLE_BYTES[off + 1]]) as u32;
    let result_exp = (380 - exp) >> 1;
    f32::from_bits((result_exp << 23) | (entry << 11))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(i: usize) -> u16 {
        u16::from_le_bytes([TABLE_BYTES[2 * i], TABLE_BYTES[2 * i + 1]])
    }

    #[test]
    fn matches_amd_rsqrtss_bit_patterns() {
        assert_eq!(TABLE_BYTES.len(), 8192 * 2);
        let mut h = 0xcbf29ce484222325u64;
        for &b in TABLE_BYTES {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        assert_eq!(h, 0x25b71bce5c8f0816, "table content");
        assert_eq!(entry(0), 0x0fff);
        assert_eq!(entry(4095), 0x06a1);
        assert_eq!(entry(4096), 0x06a0);
        assert_eq!(entry(8191), 0x0000);

        let cases: &[(f32, u32)] = &[
            (0.5, 0x3fb5_0000),
            (1.0, 0x3f7f_f800),
            (2.0, 0x3f35_0000),
            (3.0, 0x3f13_c800),
            (4.0, 0x3eff_f800),
            (1e-6, 0x447a_0000),
            (1e6, 0x3a83_1000),
            (f32::from_bits(0x0080_0000), 0x5eff_f800),
            (f32::from_bits(0x7f7f_ffff), 0x1f80_0000),
            (0.0, 0x7f80_0000),
            (-0.0, 0xff80_0000),
            (f32::from_bits(0x0000_0001), 0x7f80_0000),
            (f32::INFINITY, 0x0000_0000),
            (f32::NEG_INFINITY, 0xffc0_0000),
            (-1.0, 0xffc0_0000),
            (f32::from_bits(0x7f80_0001), 0x7fc0_0001),
            (f32::from_bits(0xff80_1234), 0xffc0_1234),
        ];
        for &(x, want) in cases {
            assert_eq!(
                rsqrt_amd(x).to_bits(),
                want,
                "rsqrt_amd({:#010x})",
                x.to_bits()
            );
        }
        // The low 11 mantissa bits do not change the estimate.
        assert_eq!(
            rsqrt_amd(f32::from_bits(0x3f80_07ff)).to_bits(),
            rsqrt_amd(1.0).to_bits()
        );
    }
}
