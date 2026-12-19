// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The error measures of ADR-0014 (NUM-037). Definitions and edge cases are in the crate
//! documentation and on each function.

use astro_float::{BigFloat, RoundingMode};
use ferro_fidelity_fixed::FixedPoint;
use ferro_fidelity_real::{DoubleDouble, Real};

use crate::PRECISION;
use crate::convert::{exact_f64, to_f64_nearest_scaled};
use crate::exact::Int;
use crate::rational::Rational;

const RM: RoundingMode = RoundingMode::ToEven;
/// The binary64 significand width.
const SIGNIFICAND: i64 = 53;
/// The exponent of the subnormal spacing, 2⁻¹⁰⁷⁴.
const SUBNORMAL_EXP: i64 = -1074;
/// The spacing of the top binade `[2^1023, 2^1024)` is 2⁹⁷¹.
const TOP_SPACING_EXP: i64 = 971;
/// `|exact| < 2^1024` exactly when its astro-float exponent is at most 1024.
const RANGE_EXP: i64 = 1024;
/// u² = 2⁻¹⁰⁶.
const U2_EXP: i64 = 106;

/// The outcome of the common part of the f64 measures: either a final value (an edge case) or the
/// difference `computed − exact` (at [`PRECISION`] bits) and the exact value's exponent `e`, with
/// `|exact| ∈ [2^(e−1), 2^e)`.
enum Diff {
    Final(f64),
    Value(BigFloat, i64),
}

/// A signed infinity with the sign of `d`.
fn signed_inf(negative: bool) -> f64 {
    if negative {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    }
}

fn diff_f64(computed: f64, exact: &BigFloat) -> Diff {
    if computed.is_nan() || exact.is_nan() || exact.is_inf() {
        return Diff::Final(f64::NAN);
    }
    if computed.is_infinite() {
        return Diff::Final(computed);
    }
    let d = exact_f64(computed).sub(exact, PRECISION, RM);
    finish(d, exact)
}

fn finish(d: BigFloat, exact: &BigFloat) -> Diff {
    if d.is_nan() {
        return Diff::Final(f64::NAN);
    }
    if d.is_zero() {
        return Diff::Final(0.0);
    }
    if d.is_inf() || exact.is_zero() {
        return Diff::Final(signed_inf(d.is_negative()));
    }
    match exact.exponent() {
        Some(e) => Diff::Value(d, i64::from(e)),
        None => Diff::Final(f64::NAN),
    }
}

/// `computed − exact` in ulps of the exact value's binade, with its sign: positive when the
/// computed value is above the exact one. See [`ulps_binade`] for the definition; the edge cases
/// keep their sign (±∞ for an infinite error or an exact zero), NaN stays NaN.
#[must_use]
pub fn signed_ulps_binade(computed: f64, exact: &BigFloat) -> f64 {
    match diff_f64(computed, exact) {
        Diff::Final(v) => v,
        Diff::Value(d, e) => to_f64_nearest_scaled(&d, SIGNIFICAND - e),
    }
}

/// `|computed − exact| / 2^(e−53)`, where `|exact| ∈ [2^(e−1), 2^e)` is the binade of the **exact**
/// value and the exponent `e` is unbounded (ADR-0014, A1, the default measure).
///
/// **This is not the IEEE spacing.** Below 2⁻¹⁰²² it divides by less than the subnormal spacing and
/// so reports more ulps than [`ulps_spacing`]; for `|exact| ≥ 2^1024` it divides by more than the
/// top binade's spacing 2⁹⁷¹ and reports fewer. It is the definition the registered ulp bounds
/// of the other crates were measured with.
///
/// The difference is computed at [`PRECISION`] bits (exact when it fits, else within a relative
/// 2⁻³⁸⁴), and the final conversion to binary64 rounds once, to nearest with ties to even. Edge
/// cases: NaN in gives NaN; an exact error of 0 gives 0; an exact zero with a nonzero error gives
/// +∞; an infinite computed value with a finite exact value gives +∞; a finite exact value beyond
/// the binary64 range uses the formula; an infinite exact value gives NaN. Never negative.
#[must_use]
pub fn ulps_binade(computed: f64, exact: &BigFloat) -> f64 {
    signed_ulps_binade(computed, exact).abs()
}

/// `|computed − exact| / 2^max(e−53, −1074)`, the error over the IEEE spacing of binary64 at the
/// exact value (ADR-0014, A2); for `|exact| ≥ 2^1024` the divisor is 2⁹⁷¹, the spacing of the top
/// binade. It equals [`ulps_binade`] wherever `2^−1022 ≤ |exact| < 2^1024`. Edge cases as for
/// [`ulps_binade`].
#[must_use]
pub fn ulps_spacing(computed: f64, exact: &BigFloat) -> f64 {
    match diff_f64(computed, exact) {
        Diff::Final(v) => v.abs(),
        Diff::Value(d, e) => {
            let unit = if e <= RANGE_EXP {
                (e - SIGNIFICAND).max(SUBNORMAL_EXP)
            } else {
                TOP_SPACING_EXP
            };
            to_f64_nearest_scaled(&d, -unit).abs()
        }
    }
}

/// The relative error of a double-double result in units of u² = 2⁻¹⁰⁶, with its sign: positive
/// when `hi + lo` is above the exact value. See [`rel_u2`].
#[must_use]
pub fn signed_rel_u2(computed: DoubleDouble, exact: &BigFloat) -> f64 {
    let (hi, lo) = computed.to_parts();
    // An infinite leading word decides before the trailing one: a double-double that overflowed
    // carries (±∞, NaN) from its error-free transformation.
    if hi.is_nan() || exact.is_nan() || exact.is_inf() {
        return f64::NAN;
    }
    if hi.is_infinite() {
        return hi;
    }
    if lo.is_nan() {
        return f64::NAN;
    }
    if lo.is_infinite() {
        return lo;
    }
    let (h, l) = (exact_f64(hi), exact_f64(lo));
    // hi + lo exactly: wide enough for the whole span of the two words, at least PRECISION.
    let span = match (h.exponent(), l.exponent()) {
        (Some(a), Some(b)) if !h.is_zero() && !l.is_zero() => {
            usize::try_from((i64::from(a) - i64::from(b)).unsigned_abs()).unwrap_or(usize::MAX)
        }
        _ => 0,
    };
    let wide = span.saturating_add(2 * PRECISION);
    let sum = h.add(&l, wide, RM);
    let d = sum.sub(exact, PRECISION, RM);
    match finish(d, exact) {
        Diff::Final(v) => v,
        Diff::Value(d, _) => {
            let ratio = d.div(&exact.abs(), PRECISION, RM);
            to_f64_nearest_scaled(&ratio, U2_EXP)
        }
    }
}

/// `|hi + lo − exact| / |exact| / 2⁻¹⁰⁶`, the relative error of a double-double result in units of
/// u² (ADR-0014), as the existing `rel_u2` helpers define it. `hi + lo` is formed exactly; the
/// difference and the ratio are computed at [`PRECISION`] bits (each within a relative 2⁻³⁸⁴),
/// and the final conversion to binary64 rounds once, to nearest with ties to even. Edge cases: NaN
/// in `hi` or `exact` gives NaN; an infinite `hi` with a finite exact value gives +∞, whatever `lo`
/// is (an overflowed double-double carries `(±∞, NaN)`, so the infinite `hi` is checked before a
/// NaN `lo`); otherwise NaN in `lo` gives NaN; an infinite `lo` with a finite `hi` gives +∞; an
/// error of exactly 0 gives 0; an exact zero with a nonzero error gives +∞; an infinite exact
/// value gives NaN. Never negative.
#[must_use]
pub fn rel_u2(computed: DoubleDouble, exact: &BigFloat) -> f64 {
    signed_rel_u2(computed, exact).abs()
}

/// `raw − exact · 2^F`, exactly: the signed error of a fixed-point result in LSBs of its format
/// (positive when the computed value is above the exact one).
#[must_use]
pub fn signed_lsb_error<T: FixedPoint>(computed: T, exact: &Rational) -> Rational {
    let raw = Int::from_i128(computed.to_raw());
    let n = raw.mul(exact.den).sub(exact.num.shl(T::FRAC_BITS));
    Rational::reduced(n, exact.den)
}

/// `|raw − exact · 2^F|`, exactly: the error of a fixed-point result in least-significant bits of
/// its format, as a rational (ADR-0014). The caller passes the representable result it got
/// (checked, saturated or wrapped); the oracle does not judge overflow.
#[must_use]
pub fn lsb_error<T: FixedPoint>(computed: T, exact: &Rational) -> Rational {
    signed_lsb_error(computed, exact).abs()
}

/// [`lsb_error`] rounded **toward +∞** to a binary64, so a reported LSB error never understates
/// (ADR-0014: fixed-point bounds are small exact numbers that a correct result can meet with no
/// slack, and every such bound is a binary64, so rounding up cannot fail a correct result).
#[must_use]
pub fn lsb_error_f64<T: FixedPoint>(computed: T, exact: &Rational) -> f64 {
    lsb_error(computed, exact).to_f64_up()
}
