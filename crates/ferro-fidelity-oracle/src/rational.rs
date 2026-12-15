// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Exact rationals on the copied 320-bit integer reference (ADR-0014, D1).

use core::cmp::Ordering;

use ferro_fidelity_fixed::FixedPoint;

use crate::exact::Int;

/// The largest numerator magnitude a constructor accepts is below `2^NUM_BITS`, and the largest
/// denominator is at most 2¹²⁸. Every intermediate of the LSB measures then stays below 2²⁵⁶,
/// inside the 320-bit integers.
const NUM_BITS: u32 = 190;

/// An exact rational number `num / den`, always in lowest terms with `den > 0`, so that two equal
/// values compare equal with `==`.
///
/// Constructors accept numerators below 2¹⁹⁰ in magnitude and denominators up to 2¹²⁸, which
/// covers every value of every fixed-point format of up to 64 bits, every product of two raw
/// integers and every binary64 number from 2⁻¹²⁸ to 2¹⁸⁹ (with its fractional bits); they return
/// `None` outside that range rather than lose exactness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    pub(crate) num: Int,
    pub(crate) den: Int,
}

impl Rational {
    /// Zero.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            num: Int::ZERO,
            den: Int::ONE,
        }
    }

    /// `num / den`, or `None` when `den` is 0.
    #[must_use]
    pub fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (n, d) = (Int::from_i128(num), Int::from_i128(den));
        Some(if d.is_neg() {
            Self::reduced(n.neg(), d.neg())
        } else {
            Self::reduced(n, d)
        })
    }

    /// `num · 2^exp`, or `None` when the result leaves the constructors' range (numerator below
    /// 2¹⁹⁰, denominator at most 2¹²⁸).
    #[must_use]
    pub fn dyadic(num: i128, exp: i32) -> Option<Self> {
        let n = Int::from_i128(num);
        if exp >= 0 {
            let e = u32::try_from(exp).ok()?;
            if e >= NUM_BITS || bit_length(n.abs()) + e > NUM_BITS {
                return None;
            }
            Some(Self::reduced(n.shl(e), Int::ONE))
        } else {
            let e = exp.unsigned_abs();
            if e > 128 {
                return None;
            }
            Some(Self::reduced(n, Int::pow2(e)))
        }
    }

    /// The exact value of a fixed-point number: its raw integer over `2^F`.
    #[must_use]
    pub fn from_fixed<T: FixedPoint>(x: T) -> Self {
        Self::reduced(Int::from_i128(x.to_raw()), Int::pow2(T::FRAC_BITS))
    }

    /// The exact value of a finite binary64 number, or `None` for NaN, ±∞ and values outside the
    /// constructors' range.
    #[must_use]
    pub fn from_f64(x: f64) -> Option<Self> {
        if !x.is_finite() {
            return None;
        }
        let bits = x.to_bits();
        let biased = (bits >> 52) & 0x7ff;
        let fraction = i128::from(bits & ((1_u64 << 52) - 1));
        let (m, e) = if biased == 0 {
            (fraction, -1074)
        } else {
            (
                fraction | (1 << 52),
                i32::from(u16::try_from(biased).unwrap_or(0)) - 1075,
            )
        };
        let m = if bits >> 63 == 1 { -m } else { m };
        if m == 0 {
            return Some(Self::zero());
        }
        Self::dyadic(m, e)
    }

    /// `n / d` in lowest terms, for `d > 0`.
    pub(crate) fn reduced(n: Int, d: Int) -> Self {
        if n.is_zero() {
            return Self::zero();
        }
        let g = gcd(n.abs(), d);
        let (num, _) = Int::div_euclid(n, g);
        let (den, _) = Int::div_euclid(d, g);
        Self { num, den }
    }

    /// Whether the value is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.num.is_neg()
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// The absolute value.
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            num: self.num.abs(),
            den: self.den,
        }
    }

    /// The numerator and the denominator (positive, lowest terms), when both fit in an `i128`.
    #[must_use]
    pub fn to_i128_parts(&self) -> Option<(i128, i128)> {
        Some((self.num.to_i128()?, self.den.to_i128()?))
    }

    /// The value rounded toward +∞ to a binary64: the smallest binary64 not below it. Every value
    /// the oracle produces lies well inside the normal range, so the result is finite.
    #[must_use]
    pub fn to_f64_up(&self) -> f64 {
        if self.is_negative() {
            -magnitude(self.num.abs(), self.den, false)
        } else {
            magnitude(self.num, self.den, true)
        }
    }

    /// The value rounded toward −∞ to a binary64: the largest binary64 not above it.
    #[must_use]
    pub fn to_f64_down(&self) -> f64 {
        if self.is_negative() {
            -magnitude(self.num.abs(), self.den, true)
        } else {
            magnitude(self.num, self.den, false)
        }
    }
}

/// The greatest common divisor of `a ≥ 0` and `b > 0` (Euclid).
fn gcd(a: Int, b: Int) -> Int {
    let (mut a, mut b) = (b, a);
    while !b.is_zero() {
        let (_, r) = Int::div_euclid(a, b);
        a = b;
        b = r;
    }
    a
}

/// The bit length of `x ≥ 0` (0 for zero), by binary search over powers of two. Values at or
/// above 2³¹⁸ report 319.
fn bit_length(x: Int) -> u32 {
    let (mut lo, mut hi) = (0_u32, 318_u32);
    if x.cmp(Int::pow2(hi)) != Ordering::Less {
        return hi + 1;
    }
    // Invariant: x < 2^hi, and x ≥ 2^(lo−1) (vacuous for lo = 0).
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if x.cmp(Int::pow2(mid)) == Ordering::Less {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// `n / d` (`n ≥ 0`, `d > 0`) rounded to a binary64 toward +∞ (`up`) or toward 0.
///
/// The quotient is formed as an integer of 53 or 54 bits with a remainder flag; the one directed
/// rounding of that integer to 53 bits is exact, because rounding toward +∞ (or toward 0) twice,
/// first to an integer and then to 53 bits, equals rounding once to 53 bits.
fn magnitude(n: Int, d: Int, up: bool) -> f64 {
    if n.is_zero() {
        return 0.0;
    }
    let (bn, bd) = (i64::from(bit_length(n)), i64::from(bit_length(d)));
    // Choose s so that n · 2^s / d lies in [2^52, 2^54).
    let s = 53 - (bn - bd);
    let (num, den) = if s >= 0 {
        (n.shl(u32::try_from(s).unwrap_or(0)), d)
    } else {
        (n, d.shl(u32::try_from(-s).unwrap_or(0)))
    };
    let (q, r) = Int::div_euclid(num, den);
    let mut inexact = !r.is_zero();
    let Some(mut q) = q.to_i128().and_then(|v| u64::try_from(v).ok()) else {
        return f64::NAN;
    };
    let mut s = s;
    if q >= 1_u64 << 53 {
        inexact |= q & 1 == 1;
        q >>= 1;
        s -= 1;
    }
    if up && inexact {
        q += 1;
    }
    // The value is q · 2^(−s), q ≤ 2^53, exactly representable; the power of two is normal.
    let Some(q) = u32::try_from(q >> 32).ok().map(|hi| {
        f64::from(hi).mul_add(
            pow2(32),
            f64::from(u32::try_from(q & 0xffff_ffff).unwrap_or(0)),
        )
    }) else {
        return f64::NAN;
    };
    q * pow2(-s)
}

/// 2^k as a binary64, for `−1022 ≤ k ≤ 1023` (exact); out of that range 0 or +∞.
fn pow2(k: i64) -> f64 {
    if k < -1022 {
        return 0.0;
    }
    if k > 1023 {
        return f64::INFINITY;
    }
    let biased = u64::try_from(k + 1023).unwrap_or(0);
    f64::from_bits(biased << 52)
}
