// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Shared pieces of the solvers: the sign test, the half width, and the halving count N̂ of the
//! guaranteed bounds, computed from binary exponents (ADR-0009, NUM-014, NUM-015).

use crate::types::Tolerance;
use ferro_fidelity_real::Real;

/// The class of a function value for the sign test (ADR-0009): NaN first, then zero (either
/// signed zero), then the sign. Values are compared with zero one at a time; no solver multiplies
/// function values (a product of two tiny values underflows and loses the sign).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Class {
    Nan,
    Zero,
    Positive,
    Negative,
}

/// Classify `v`. For double-double the trait's ordering compares the leading word and, when it is
/// zero, the trailing word.
pub(crate) fn classify<T: Real>(v: T) -> Class {
    if Real::is_nan(v) {
        Class::Nan
    } else if v == T::ZERO {
        Class::Zero
    } else if v > T::ZERO {
        Class::Positive
    } else {
        Class::Negative
    }
}

/// `hi/2 − lo/2`, half the width of `[lo, hi]`, which cannot overflow for finite ends (the width
/// `hi − lo` itself overflows for `[−MAX, MAX]`). The halvings are exact unless they underflow.
pub(crate) fn half_width<T: Real>(lo: T, hi: T) -> T {
    Real::scale(hi, 0.5) - Real::scale(lo, 0.5)
}

/// `lo/2 + hi/2`, the midpoint, without overflow and with at most one rounding (ADR-0009).
pub(crate) fn midpoint<T: Real>(lo: T, hi: T) -> T {
    Real::scale(lo, 0.5) + Real::scale(hi, 0.5)
}

/// Number of fraction bits of a binary64 number.
const FRACTION_BITS: u32 = 52;
/// Mask of the fraction field.
const FRACTION_MASK: u64 = (1 << FRACTION_BITS) - 1;
/// The implicit leading bit of a normal binary64 significand.
const IMPLICIT_BIT: u64 = 1 << FRACTION_BITS;
/// Exponent bias of binary64.
const EXPONENT_BIAS: i32 = 1023;
/// Unbiased exponent of the smallest positive normal binary64 number, `2⁻¹⁰²²`: no δ is smaller.
const MIN_NORMAL_EXP: i32 = -1022;
/// Unbiased exponent of the largest finite binary64 number: no half width is larger.
const MAX_FINITE_EXP: i32 = 1023;
/// Exponent of the unit of a subnormal significand, `2⁻¹⁰⁷⁴`.
const SUBNORMAL_UNIT_EXP: i32 = -1074;
/// Relative slack, in units of `2⁻⁵²`, for the rounding of the computed half width and `δ_min` and
/// of their leading words (each below `2⁻⁵¹` relative; see [`halvings`]).
const SLACK_ULPS: u64 = 4;
/// Bit length below which a product of two significands with the slack factor always lies:
/// `(2⁵³ − 1)(2⁵² + 4) < 2¹⁰⁶`.
const PRODUCT_BITS: u32 = 106;

/// `(m, e)` with `|x| = m · 2ᵉ` exactly, for a finite non-zero binary64 `x` (subnormals
/// included); `None` for zero and non-finite values.
fn significand_and_exponent(x: f64) -> Option<(u64, i32)> {
    if !x.is_finite() || x == 0.0 {
        return None;
    }
    let bits = x.to_bits();
    let fraction = bits & FRACTION_MASK;
    let biased = i32::try_from((bits >> FRACTION_BITS) & 0x7ff).ok()?;
    if biased == 0 {
        Some((fraction, SUBNORMAL_UNIT_EXP))
    } else {
        let shift = i32::try_from(FRACTION_BITS).ok()?;
        Some((fraction | IMPLICIT_BIT, biased - EXPONENT_BIAS - shift))
    }
}

/// Bit length of a non-zero `u128` as an exponent offset.
fn bit_length(x: u128) -> i32 {
    i32::try_from(u128::BITS - x.leading_zeros()).unwrap_or(0)
}

/// `l · 2^el ≤ r · 2^er` for `0 < l, r < 2¹⁰⁶`, exactly (no shift overflows: a shift that would
/// carry a value past `2¹⁰⁶` decides the comparison by itself).
fn scaled_le(l: u128, el: i32, r: u128, er: i32) -> bool {
    let limit = i32::try_from(PRODUCT_BITS).unwrap_or(0);
    let d = er - el;
    if d >= 0 {
        if bit_length(r) + d > limit {
            return true;
        }
        l <= r << d.unsigned_abs()
    } else {
        if bit_length(l) - d > limit {
            return false;
        }
        l << d.unsigned_abs() <= r
    }
}

/// N̂, a conservative estimate of `N = ⌈log₂((b − a)/(2δ_min))⌉` (at least 0) from the binary
/// significands and exponents of the computed values, with
/// `δ_min = max(abs, 2⁻¹⁰²²) + max(rel, EPSILON)·min over [lo, hi] of |x|` (ADR-0009, NUM-014,
/// NUM-015: integer arithmetic only, no platform logarithm). `N ≤ N̂ ≤ N + 1` and `N̂ ≤ 2046` for
/// every finite bracket.
///
/// With `h = hi/2 − lo/2`, `N = ⌈log₂(h/δ_min)⌉`. The computed `h` and `δ_min`, and the leading
/// binary64 words `h_w`, `δ_w` read here, are within `2⁻⁵¹` relative of the exact values (one
/// rounding for `h`, two for `δ_min` in f64, and for double-double the leading word is the
/// double-word value rounded to nearest; a subnormal `h_w` is within `1.5·2⁻¹⁰⁷⁴` of `h`, which is
/// below `2⁻⁵¹` relative whenever `h > 2⁻¹⁰²²`, and otherwise `h ≤ δ_min` and `N = 0`). So `h ≤ h_w (1 + 4·2⁻⁵²)` and `δ_min ≥ δ_w (1 − 4·2⁻⁵²)`, and N̂, the smallest
/// `n ≥ 0` with `h_w (2⁵² + 4) ≤ δ_w (2⁵² − 4) 2ⁿ` (compared exactly on the integer significands),
/// satisfies `h ≤ δ_min 2^N̂`, so `N̂ ≥ N`. The slack factor is below 2, so `N̂ ≤ N + 1`. Since
/// `N ≤ log₂(2¹⁰²⁴/2⁻¹⁰²²) = 2046` for every finite bracket, N̂ is capped at 2046 without falling
/// below N. A zero width gives 0, and so does an infinite `δ_min` (an overflowing `rel·|x|`).
pub(crate) fn halvings<T: Real>(lo: T, hi: T, tol: &Tolerance<T>) -> u32 {
    let h = half_width(lo, hi);
    let nearest = if lo <= T::ZERO && hi >= T::ZERO {
        T::ZERO
    } else {
        Real::min(Real::abs(lo), Real::abs(hi))
    };
    let delta = tol.delta(nearest);
    let (Some((mh, eh)), Some((md, ed))) = (
        significand_and_exponent(h.to_parts().0),
        significand_and_exponent(delta.to_parts().0),
    ) else {
        // h = 0, or δ_min infinite (h finite): N ≤ 0. (δ_min is never zero or NaN: it is at least
        // the floor 2⁻¹⁰²² with finite parts in force.)
        return 0;
    };
    let unit = u128::from(IMPLICIT_BIT);
    let slack = u128::from(SLACK_ULPS);
    let l = u128::from(mh) * (unit + slack);
    let r = u128::from(md) * (unit - slack);
    // Start from a lower bound of the answer: the condition fails for every smaller n.
    let mut n = ((bit_length(l) + eh) - (bit_length(r) + ed) - 1).max(0);
    let cap = i32::try_from(halvings_upper_bound()).unwrap_or(i32::MAX);
    while n < cap && !scaled_le(l, eh, r, ed + n) {
        n += 1;
    }
    n.min(cap).unsigned_abs()
}

/// The largest N of any finite bracket, `⌈log₂(2¹⁰²⁴/2⁻¹⁰²²)⌉ = 2046`.
pub(crate) const fn halvings_upper_bound() -> u32 {
    (MAX_FINITE_EXP + 1 - MIN_NORMAL_EXP).unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn significands_of_normals_and_subnormals() {
        let shift = i32::try_from(FRACTION_BITS).unwrap();
        assert_eq!(significand_and_exponent(1.0), Some((IMPLICIT_BIT, -shift)));
        assert_eq!(
            significand_and_exponent(-3.0),
            Some((3 * IMPLICIT_BIT / 2, 1 - shift))
        );
        assert_eq!(
            significand_and_exponent(f64::from_bits(1)),
            Some((1, SUBNORMAL_UNIT_EXP))
        );
        assert_eq!(significand_and_exponent(0.0), None);
        assert_eq!(significand_and_exponent(f64::INFINITY), None);
        assert_eq!(significand_and_exponent(f64::NAN), None);
    }

    #[test]
    fn scaled_comparison() {
        assert!(scaled_le(1, 0, 1, 0));
        assert!(scaled_le(3, 0, 1, 2));
        assert!(!scaled_le(5, 0, 1, 2));
        assert!(scaled_le(1, 0, 1, 500));
        assert!(!scaled_le(1, 500, 1, 0));
    }

    #[test]
    fn widest_bracket_gives_the_largest_count() {
        let tol = Tolerance::<f64>::default();
        assert_eq!(halvings(-f64::MAX, f64::MAX, &tol), halvings_upper_bound());
        assert_eq!(halvings_upper_bound(), 2046); // lint: allow-literal(N <= 2046, ADR-0009 caps)
        assert_eq!(halvings(1.0, 1.0, &tol), 0);
    }

    #[test]
    fn classes() {
        assert_eq!(classify(f64::NAN), Class::Nan);
        assert_eq!(classify(-0.0_f64), Class::Zero);
        assert_eq!(classify(f64::INFINITY), Class::Positive);
        assert_eq!(classify(-f64::MIN_POSITIVE), Class::Negative);
    }
}
