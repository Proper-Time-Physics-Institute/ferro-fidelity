// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The exact kernels behind every operation, over a run-time [`Format`].
//!
//! Values are carried as an [`Exact`] integer (sign, magnitude modulo 2¹²⁸ and a flag for
//! magnitudes of at least 2¹²⁸) that counts LSBs of some scale 2⁻ᶠ. Every operation first forms
//! the exact result as such an integer or as an exact quotient, rounds it once to the target
//! scale ([`shr_round`], [`div_round`]), and then fits it into the target format ([`fit`]).
//! The typed API ([`crate::FixedPoint`]) calls these functions with constant formats.

use crate::Rounding;
use core::cmp::Ordering;

/// A Q format at run time: `width` bits in total, `frac` of them fractional, two's complement
/// when `signed`. The value of raw integer `r` is `r · 2^-frac`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Format {
    pub(crate) width: u32,
    pub(crate) frac: u32,
    pub(crate) signed: bool,
}

impl Format {
    /// The smallest raw integer of the format.
    pub(crate) const fn min_raw(self) -> i128 {
        if self.signed {
            -(1_i128 << (self.width - 1))
        } else {
            0
        }
    }

    /// The largest raw integer of the format.
    pub(crate) const fn max_raw(self) -> i128 {
        if self.signed {
            (1_i128 << (self.width - 1)) - 1
        } else {
            (1_i128 << self.width) - 1
        }
    }
}

/// An exact integer: `(-1)^neg · (mag + k · 2^128)` for some `k ≥ 1` when `big`, `k = 0`
/// otherwise. `mag` is the magnitude modulo 2¹²⁸, which is all that wrapping needs (2^width
/// divides 2¹²⁸).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Exact {
    pub(crate) neg: bool,
    pub(crate) mag: u128,
    pub(crate) big: bool,
}

impl Exact {
    /// The integer `v`.
    pub(crate) const fn from_i128(v: i128) -> Self {
        Self {
            neg: v < 0,
            mag: v.unsigned_abs(),
            big: false,
        }
    }

    /// `±mag` (never big).
    pub(crate) const fn from_parts(neg: bool, mag: u128) -> Self {
        Self {
            neg: neg && mag != 0,
            mag,
            big: false,
        }
    }
}

/// `mag · 2^k` with the sign `neg`, exact (flagged big when it reaches 2¹²⁸).
pub(crate) const fn shl(neg: bool, mag: u128, k: u32) -> Exact {
    if mag == 0 {
        return Exact::from_parts(false, 0);
    }
    let big = k >= 128 || mag.leading_zeros() < k;
    let low = if k >= 128 { 0 } else { mag << k };
    Exact { neg, mag: low, big }
}

/// Whether to add one LSB to the truncated magnitude `q`, given the sign of the exact value,
/// whether the discarded part is non-zero and how it compares with one half LSB.
const fn round_up(mode: Rounding, neg: bool, q: u128, rest_nonzero: bool, half: Ordering) -> bool {
    match mode {
        Rounding::Floor => neg && rest_nonzero,
        Rounding::TowardZero => false,
        Rounding::HalfEven => match half {
            Ordering::Greater => true,
            Ordering::Equal => q & 1 == 1,
            Ordering::Less => false,
        },
        Rounding::HalfAwayFromZero => !matches!(half, Ordering::Less),
    }
}

/// `R(±mag / 2^s)` as a magnitude (the sign is `neg`, or zero), for `mag < 2^128`.
///
/// Truncates the magnitude, then adds one LSB as [`round_up`] decides. The result is at most
/// 2¹²⁷ + 1 when `s ≥ 1`, so it never overflows.
pub(crate) const fn shr_round(neg: bool, mag: u128, s: u32, mode: Rounding) -> u128 {
    if s == 0 {
        return mag;
    }
    // q = ⌊mag / 2^s⌋, rest = mag mod 2^s, and rest compared with the half LSB 2^(s-1).
    let (q, rest, half) = if s >= 129 {
        // 2^(s-1) ≥ 2^128 > rest.
        (0, mag, Ordering::Less)
    } else {
        let (q, rest) = if s == 128 {
            (0, mag)
        } else {
            (mag >> s, mag & ((1_u128 << s) - 1))
        };
        (q, rest, cmp_u128(rest, 1_u128 << (s - 1)))
    };
    if round_up(mode, neg, q, rest != 0, half) {
        q + 1
    } else {
        q
    }
}

/// `a.cmp(&b)` in a const fn.
const fn cmp_u128(a: u128, b: u128) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a == b {
        Ordering::Equal
    } else {
        Ordering::Greater
    }
}

/// `R(±n / d)` as a magnitude, for `d ≠ 0`.
pub(crate) const fn div_round(neg: bool, n: u128, d: u128, mode: Rounding) -> u128 {
    let q = n / d;
    let r = n % d;
    // 2r compared with d without overflow: r against d - r.
    if round_up(mode, neg, q, r != 0, cmp_u128(r, d - r)) {
        q + 1
    } else {
        q
    }
}

/// The exact value `±mag · 2^-from`, rounded once to the scale `2^-to`.
pub(crate) const fn rescale(neg: bool, mag: u128, from: u32, to: u32, mode: Rounding) -> Exact {
    if to >= from {
        shl(neg, mag, to - from)
    } else {
        Exact::from_parts(neg, shr_round(neg, mag, from - to, mode))
    }
}

/// An exact integer placed in a format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fit {
    /// Representable: the raw integer.
    InRange(i128),
    /// Not representable. `wrapped` is the raw integer congruent to the value modulo
    /// 2^width; `positive` tells which end saturation goes to.
    Overflow { wrapped: i128, positive: bool },
}

/// Place `e` (in LSBs of the format) in `fmt`.
pub(crate) const fn fit(fmt: Format, e: Exact) -> Fit {
    let neg = e.neg && (e.mag != 0 || e.big);
    let in_range = !e.big
        && if neg {
            // -mag ≥ min_raw  ⇔  mag ≤ -min_raw
            fmt.signed && e.mag <= fmt.min_raw().unsigned_abs()
        } else {
            e.mag <= fmt.max_raw().unsigned_abs()
        };
    if in_range {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "mag ≤ 2^64 here, so the conversion is exact"
        )]
        let m = e.mag as i128;
        return Fit::InRange(if neg { -m } else { m });
    }
    Fit::Overflow {
        wrapped: wrap(fmt, neg, e.mag),
        positive: !neg,
    }
}

/// The raw integer congruent to `±mag` modulo 2^width.
const fn wrap(fmt: Format, neg: bool, mag: u128) -> i128 {
    let modulus_mask = if fmt.width >= 128 {
        u128::MAX
    } else {
        (1_u128 << fmt.width) - 1
    };
    let low = if neg { mag.wrapping_neg() } else { mag } & modulus_mask;
    #[expect(
        clippy::cast_possible_wrap,
        reason = "low < 2^width ≤ 2^64: exact in i128"
    )]
    let v = low as i128;
    if fmt.signed && v > fmt.max_raw() {
        v - (1_i128 << fmt.width)
    } else {
        v
    }
}

/// `x · 2^frac` for a finite `x`, rounded once, as an exact integer; `None` for NaN, and the
/// sign of an infinity as `Err`.
pub(crate) fn from_f64(x: f64, frac: u32, mode: Rounding) -> Result<Exact, Option<bool>> {
    if x.is_nan() {
        return Err(None);
    }
    if x.is_infinite() {
        return Err(Some(x > 0.0));
    }
    let bits = x.to_bits();
    let neg = bits >> 63 == 1;
    let biased = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
    let fraction = u128::from(bits & ((1_u64 << 52) - 1));
    // x = ±m · 2^e exactly.
    let (m, e) = if biased == 0 {
        (fraction, -1074_i32)
    } else {
        (fraction | (1_u128 << 52), biased - 1075)
    };
    // frac ≤ 128, so the sum cannot overflow i32.
    let k = e + i32::try_from(frac).unwrap_or(0);
    Ok(if k >= 0 {
        shl(neg, m, k.unsigned_abs())
    } else {
        Exact::from_parts(neg, shr_round(neg, m, k.unsigned_abs(), mode))
    })
}

/// The binary64 number `R(±mag · 2^-frac)`, rounded once with `mode`, for `mag < 2^128` and
/// `frac ≤ 128` (every such value lies in the normal range of binary64, so the only rounding is
/// to 53 significant bits).
pub(crate) const fn to_f64(neg: bool, mag: u128, frac: u32, mode: Rounding) -> f64 {
    if mag == 0 {
        return 0.0;
    }
    let len = 128 - mag.leading_zeros();
    let (q, s) = if len <= 53 {
        (mag, 0)
    } else {
        (shr_round(neg, mag, len - 53, mode), len - 53)
    };
    // q ≤ 2^53; the value is ±q · 2^(s - frac), an exact binary64 number.
    let qlen = 128 - q.leading_zeros();
    // Normalise q to 53 bits: an exact shift (q = 2^53 is the only q of 54 bits).
    let mant = if qlen <= 53 { q << (53 - qlen) } else { q >> 1 };
    // Exponent of the leading bit: (qlen - 1) + s - frac, within [-128, 128].
    #[expect(
        clippy::cast_possible_wrap,
        reason = "qlen ≤ 54, s ≤ 75 and frac ≤ 128"
    )]
    let exp = (qlen as i32 - 1) + (s as i32) - (frac as i32);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "mant < 2^53 and exp + 1023 lies in [895, 1151]: both fit their bit fields"
    )]
    let bits =
        ((neg as u64) << 63) | (((exp + 1023) as u64) << 52) | ((mant as u64) & ((1 << 52) - 1));
    f64::from_bits(bits)
}

#[cfg(test)]
mod tests;
