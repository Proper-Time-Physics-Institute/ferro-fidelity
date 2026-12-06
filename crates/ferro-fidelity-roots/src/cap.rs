// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Shared pieces of the solvers: the sign test, the half width, and the halving count N̂ of the
//! guaranteed bounds, computed from binary exponents (ADR-0009, NUM-014, NUM-015).

use crate::types::Tolerance;
use core::cmp::Ordering;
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
/// Exponent bias of binary64.
const EXPONENT_BIAS: i32 = 1023;
/// Unbiased exponent of the smallest positive normal binary64 number, `2⁻¹⁰²²`: no δ is smaller.
const MIN_NORMAL_EXP: i32 = -1022;
/// Unbiased exponent of the largest finite binary64 number: no half width is larger.
const MAX_FINITE_EXP: i32 = 1023;
/// Exponent of the smallest subnormal binary64 number, `2⁻¹⁰⁷⁴`.
const MIN_SUBNORMAL_EXP: i32 = -1074;
/// A δ whose leading word is at most this many units in the last place above a power of two
/// `2ᵉ` is treated as possibly below `2ᵉ` (see [`halvings`]).
const NEAR_POWER_OF_TWO_ULPS: u64 = 4;

/// `(e, f)` with `2ᵉ ≤ |x| < 2ᵉ⁺¹` and `f` the fraction field, for a finite non-zero binary64 `x`
/// (subnormals included); `None` for zero and non-finite values.
fn exponent_and_fraction(x: f64) -> Option<(i32, u64)> {
    if !x.is_finite() || x == 0.0 {
        return None;
    }
    let bits = x.to_bits();
    let fraction = bits & FRACTION_MASK;
    let biased = i32::try_from((bits >> FRACTION_BITS) & 0x7ff).ok()?;
    if biased == 0 {
        // Subnormal: |x| = fraction · 2⁻¹⁰⁷⁴, fraction ≠ 0.
        let top = i32::try_from(u64::BITS - 1 - fraction.leading_zeros()).ok()?;
        Some((MIN_SUBNORMAL_EXP + top, fraction))
    } else {
        Some((biased - EXPONENT_BIAS, fraction))
    }
}

/// N̂, the over-estimate of `N = ⌈log₂((b − a)/(2δ_min))⌉` from binary exponents, with
/// `δ_min = max(abs, 2⁻¹⁰²²) + max(rel, EPSILON)·min over [lo, hi] of |x|` (ADR-0009, NUM-014,
/// NUM-015: no platform logarithm). `0 ≤ N̂ ≤ 2046` for every finite bracket.
///
/// With `h = hi/2 − lo/2`, `N = ⌈log₂(h/δ_min)⌉`. If `2^e_h ≤ h < 2^(e_h + 1)` and
/// `2^e_δ ≤ δ_min`, then `h/δ_min < 2^(e_h − e_δ + 1)`, so `N̂ = e_h − e_δ + 1 ≥ N` (and 0 when
/// `h ≤ δ_min`, where `N ≤ 0`). The exponents are read from the leading binary64 word of each value.
/// For `h`, rounding to nearest never takes a value at or above a power of two below it, so the
/// computed exponent is never too small. For `δ_min`, which is formed with a product and a sum,
/// rounding can carry a value just below `2^e` up to or slightly above `2^e`; so a leading word
/// within [`NEAR_POWER_OF_TWO_ULPS`] ulps above a power of two counts as the power below (and
/// `e_δ ≥ −1022` always, since `δ_min ≥ 2⁻¹⁰²²`). Hence `N ≤ N̂ ≤ N + 1`, and `N + 2` in that narrow
/// band just above a power of two.
pub(crate) fn halvings<T: Real>(lo: T, hi: T, tol: &Tolerance<T>) -> u32 {
    let h = half_width(lo, hi);
    let nearest = if lo <= T::ZERO && hi >= T::ZERO {
        T::ZERO
    } else {
        Real::min(Real::abs(lo), Real::abs(hi))
    };
    let delta = tol.delta(nearest);
    if h.partial_cmp(&delta) != Some(Ordering::Greater) {
        return 0;
    }
    let (Some((e_h, _)), Some((e_d, frac_d))) = (
        exponent_and_fraction(h.to_parts().0),
        exponent_and_fraction(delta.to_parts().0),
    ) else {
        // h > δ ≥ 2⁻¹⁰²² with h finite: both exponents exist. Unreachable; the largest N̂.
        return halvings_upper_bound();
    };
    let e_d = if frac_d <= NEAR_POWER_OF_TWO_ULPS {
        e_d - 1
    } else {
        e_d
    };
    let e_d = e_d.max(MIN_NORMAL_EXP);
    let n = (e_h.min(MAX_FINITE_EXP) - e_d + 1).max(0);
    n.unsigned_abs()
}

/// The largest N̂ of any finite bracket, `1023 + 1022 + 1 = 2046`.
pub(crate) const fn halvings_upper_bound() -> u32 {
    (MAX_FINITE_EXP - MIN_NORMAL_EXP + 1).unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponents_of_normals_and_subnormals() {
        assert_eq!(exponent_and_fraction(1.0), Some((0, 0)));
        assert_eq!(exponent_and_fraction(-3.0).map(|p| p.0), Some(1));
        assert_eq!(
            exponent_and_fraction(f64::MIN_POSITIVE),
            Some((MIN_NORMAL_EXP, 0))
        );
        assert_eq!(
            exponent_and_fraction(f64::from_bits(1)).map(|p| p.0),
            Some(MIN_SUBNORMAL_EXP)
        );
        assert_eq!(exponent_and_fraction(0.0), None);
        assert_eq!(exponent_and_fraction(f64::INFINITY), None);
        assert_eq!(exponent_and_fraction(f64::NAN), None);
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
