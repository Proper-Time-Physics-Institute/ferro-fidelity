// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Double-double ("double-word") arithmetic.
//!
//! A [`DoubleDouble`] is the unevaluated sum `hi + lo` of two binary64 numbers with
//! `hi = RN(hi + lo)`. Algorithms and their proved relative error bounds, with `u = 2⁻⁵³`:
//!
//! | operation | algorithm | bound |
//! |---|---|---|
//! | `+`, `−` | `AccurateDWPlusDW`, JMP 2017 Alg. 6 | `3u² + 13u³` (Thm 3.1) |
//! | `×` | `DWTimesDW3` (FMA), JMP 2017 Alg. 12 | `5u²` (Thm 5.4) |
//! | `×` binary64 ([`Real::scale`]) | `DWTimesFP3` (FMA), JMP 2017 Alg. 9 | `2u²` (Thm 4.3) |
//! | `÷`, [`Real::recip`] | `DWDivDW3` (FMA), JMP 2017 Alg. 18 | `9.8u²` (Thm 7.2) |
//! | [`Real::sqrt`] | `SQRTDWtoDW`, Lefèvre et al. 2023 Alg. 8 | `3.125u²` (Thm 3.6) |
//!
//! JMP 2017 = Joldes, Muller & Popescu, "Tight and rigorous error bounds for basic building blocks
//! of double-word arithmetic", ACM TOMS 44(2), 15res (HAL hal-01351529v3). Lefèvre, Louvet,
//! Muller, Picot & Rideau 2023, "Accurate calculation of Euclidean norms using double-word
//! arithmetic", ACM TOMS 49(1) (HAL hal-03482567v2). The bounds hold barring overflow and
//! underflow. Elementary functions (`exp`, `ln`, `sin`, …) are this crate's own and carry the
//! engineering bounds documented in `dd_math` and pre-registered in `tests/vectors`.
//!
//! Non-finite values and signed zeros (ADR-0002, amendment 2026-12-20; issue #26): on operands
//! with a zero trailing word, `+`, `−`, `×`, `÷`, [`Real::recip`], [`Real::sqrt`], negation and
//! [`Real::abs`] give the IEEE 754 class and sign of the binary64 operation: a division by a
//! signed zero gives a correctly signed infinity, an overflow gives a correctly signed infinity
//! (never NaN), an infinite operand propagates as in IEEE 754, and signed zeros follow IEEE 754.
//! A non-finite result has a zero trailing word. When the exact result is finite, with magnitude
//! at most `MAX` less about one ulp and in the normal range, no intermediate overflows (for a
//! quotient: also by a divisor near the ends of the range, which is scaled into `[1/2, 1)`), so the
//! result is finite and meets the bound above in either operand order. A result within about one
//! ulp of the overflow threshold may round to either side of it. [`Real::powf`] follows the special cases of IEEE 754
//! `pow` and ISO C Annex F.10.4.4 (a negative base with an integral exponent included).

use crate::eft::{fast_two_sum, two_prod, two_sum};

/// `2^1022`: at or above it Knuth's 2Sum may overflow in an intermediate (see [`two_sum_safe`]).
const TWO_SUM_LIMIT: f64 = f64::from_bits(0x7fd0_0000_0000_0000);
/// `2^-1021`: from it up, halving a binary64 is exact.
const HALVE_EXACT: f64 = f64::from_bits(0x0020_0000_0000_0000);
/// `2^-900` and `2^900`: outside them a reciprocal is formed on a divisor scaled to near 1, so
/// that the reciprocal neither overflows nor has a correction term (about `2^-106` of it) below
/// the normal range.
const RECIP_SMALL: f64 = f64::from_bits(0x07b0_0000_0000_0000);
const RECIP_LARGE: f64 = f64::from_bits(0x7830_0000_0000_0000);
/// `2^54`: lifts a subnormal into the normal range exactly.
const SUBNORMAL_LIFT: f64 = f64::from_bits(0x4350_0000_0000_0000);

/// Knuth's 2Sum without spurious overflow, still error-free. For finite `a`, `b` whose sum does
/// not overflow, 2Sum can still overflow in the intermediate `s − b` when an operand is near the
/// overflow threshold (Boldo, Graillat & Muller 2017, "On the robustness of the 2Sum and
/// `Fast2Sum` algorithms", ACM TOMS 44(1), article 4). That needs the smaller operand to be at
/// least half an ulp of the larger, so at least `2^969` when the larger is at least `2^1022`.
/// When the larger operand is at least `2^1022` and the smaller at least `2^-1021` (so both are
/// normal and their halves exact), both are halved, 2Sum runs on the halves, whose sum and
/// intermediates are below `2^1023` in magnitude (each intermediate is a half plus at most half an
/// ulp of the rounded sum), and both results are doubled (exact): the pair equals 2Sum's. When the
/// smaller operand is below `2^-1021`, it is below half an ulp of the larger, so `s` is the larger
/// operand, `s − b` rounds back to it, and plain 2Sum neither overflows nor loses a bit.
#[inline]
fn two_sum_safe(a: f64, b: f64) -> (f64, f64) {
    let (big, small) = if a.abs() >= b.abs() {
        (a.abs(), b.abs())
    } else {
        (b.abs(), a.abs())
    };
    if big < TWO_SUM_LIMIT || small < HALVE_EXACT {
        two_sum(a, b)
    } else {
        let (s, e) = two_sum(a * 0.5, b * 0.5);
        (s * 2.0, e * 2.0)
    }
}

/// The unbiased binary exponent of a finite non-zero `x`, subnormals included.
fn exponent_of(x: f64) -> i32 {
    if x.abs() < f64::MIN_POSITIVE {
        binary_exponent(x * SUBNORMAL_LIFT) - 54
    } else {
        binary_exponent(x)
    }
}

/// Whether the integral binary64 `f` is odd (`f·½` is exact for every integral `f ≠ 0`).
#[expect(clippy::float_cmp, reason = "exact integrality test of a binary64")]
fn is_odd_integral(f: f64) -> bool {
    let half = f * 0.5;
    m::floor(half) != half
}

use crate::{Real, dd_math, f64_math as m};
use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A double-double number `hi + lo` (≈ 106-bit significand, the binary64 exponent range).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DoubleDouble {
    hi: f64,
    lo: f64,
}

impl DoubleDouble {
    /// Build from a pair that is already normalised (`hi = RN(hi + lo)`); used for constants.
    pub(crate) const fn from_normalized(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// The leading word (the nearest binary64 to the value).
    #[must_use]
    pub const fn hi(self) -> f64 {
        self.hi
    }

    /// The trailing word.
    #[must_use]
    pub const fn lo(self) -> f64 {
        self.lo
    }

    /// Multiply by `2^n` (exact barring overflow and underflow).
    #[must_use]
    pub fn ldexp(self, n: i32) -> Self {
        Self {
            hi: m::ldexp(self.hi, n),
            lo: m::ldexp(self.lo, n),
        }
    }

    /// `DWPlusFP` (JMP 2017 Alg. 4, bound `2u²`).
    #[must_use]
    pub(crate) fn add_f64(self, y: f64) -> Self {
        let s = self.hi + y;
        if !s.is_finite() {
            return Self::word(s);
        }
        let (sh, sl) = two_sum_safe(self.hi, y);
        let v = self.lo + sl;
        let (hi, lo) = fast_two_sum(sh, v);
        Self::sum_result(hi, lo, s)
    }

    /// `DWTimesFP3` (JMP 2017 Alg. 9, bound `2u²`).
    #[must_use]
    pub(crate) fn mul_f64(self, y: f64) -> Self {
        let p = self.hi * y;
        if !p.is_finite() || p == 0.0 {
            return Self::word(p);
        }
        let (ch, cl1) = two_prod(self.hi, y);
        let cl3 = m::fma(self.lo, y, cl1);
        let (hi, lo) = fast_two_sum(ch, cl3);
        Self::finished(hi, lo)
    }

    /// The single word `x` with a zero trailing word (a non-finite or zero result).
    #[inline]
    const fn word(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    /// A result whose leading word may have overflowed in the last renormalisation: a
    /// non-finite leading word gets a zero trailing word.
    #[inline]
    fn finished(hi: f64, lo: f64) -> Self {
        if hi.is_finite() {
            Self { hi, lo }
        } else {
            Self::word(hi)
        }
    }

    /// A sum's result, with `s` the binary64 sum of the leading words: a zero result takes the
    /// sign IEEE 754 gives `s` when `s` is zero (`−0` only for `−0 + −0`) and `+0` otherwise.
    #[inline]
    fn sum_result(hi: f64, lo: f64, s: f64) -> Self {
        if hi == 0.0 {
            Self::word(if s == 0.0 { s } else { 0.0 })
        } else {
            Self::finished(hi, lo)
        }
    }
}

impl Add for DoubleDouble {
    type Output = Self;
    /// `AccurateDWPlusDW` (JMP 2017 Alg. 6), with IEEE 754 infinities, NaN, overflow and signed
    /// zeros (module documentation).
    #[inline]
    fn add(self, y: Self) -> Self {
        let s = self.hi + y.hi;
        if !s.is_finite() {
            // An infinite or NaN operand, or a sum beyond the binary64 range.
            return Self::word(s);
        }
        let (sh, sl) = two_sum_safe(self.hi, y.hi);
        let (th, tl) = two_sum(self.lo, y.lo);
        let c = sl + th;
        let (vh, vl) = fast_two_sum(sh, c);
        if !vh.is_finite() {
            // The trailing words carried the sum beyond the binary64 range.
            return Self::word(vh);
        }
        let w = tl + vl;
        let (hi, lo) = fast_two_sum(vh, w);
        Self::sum_result(hi, lo, s)
    }
}

impl Neg for DoubleDouble {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for DoubleDouble {
    type Output = Self;
    #[inline]
    fn sub(self, y: Self) -> Self {
        self + (-y)
    }
}

impl Mul for DoubleDouble {
    type Output = Self;
    /// `DWTimesDW3` (JMP 2017 Alg. 12), with IEEE 754 infinities, NaN, overflow and signed
    /// zeros (module documentation).
    #[inline]
    fn mul(self, y: Self) -> Self {
        let p = self.hi * y.hi;
        if !p.is_finite() || p == 0.0 {
            // An infinite, NaN or zero operand, an overflow, or a product below the binary64
            // range: the binary64 product of the leading words has the IEEE 754 class and sign.
            return Self::word(p);
        }
        let (ch, cl1) = two_prod(self.hi, y.hi);
        let tl0 = self.lo * y.lo;
        let tl1 = m::fma(self.hi, y.lo, tl0);
        let cl2 = m::fma(self.lo, y.hi, tl1);
        let cl3 = cl1 + cl2;
        let (hi, lo) = fast_two_sum(ch, cl3);
        Self::finished(hi, lo)
    }
}

impl Div for DoubleDouble {
    type Output = Self;
    /// `DWDivDW3` (JMP 2017 Alg. 18): the reciprocal of lines 1–6 times the dividend (line 7),
    /// with IEEE 754 division by a signed zero, infinities, NaN and overflow (module
    /// documentation). A divisor outside `[2^-900, 2^900]` in magnitude is first scaled together
    /// with the dividend by `2^-(k+1)`, `k` the divisor's binary exponent, so that its
    /// reciprocal neither overflows nor loses bits: `x/y = (x·2^-(k+1))/(y·2^-(k+1))`. The
    /// scaled divisor lies in `[1/2, 1)`, so the scaled dividend is the quotient times a factor
    /// below 1 in magnitude: it is finite whenever the quotient is (with the shift `2^-k` the
    /// factor lay in `[1, 2)` and quotients above `MAX/2` overflowed, review of PR #87), and it
    /// is at least half the quotient, so it underflows only for a quotient below `2^-960`,
    /// where the division bound does not apply anyway. Scaling by a power of two leaves
    /// every intermediate of the algorithm exact (barring underflow), so the quotient's bits do
    /// not depend on the shift.
    #[inline]
    fn div(self, y: Self) -> Self {
        let q = self.hi / y.hi;
        if !q.is_finite() || q == 0.0 {
            // A zero, infinite or NaN operand, an overflow or a quotient below the binary64
            // range: the binary64 quotient of the leading words has the IEEE 754 class and sign.
            return Self::word(q);
        }
        let ay = y.hi.abs();
        if (RECIP_SMALL..=RECIP_LARGE).contains(&ay) {
            self * y.recip_core()
        } else {
            let k = exponent_of(y.hi) + 1;
            self.ldexp(-k) * y.ldexp(-k).recip_core()
        }
    }
}

impl DoubleDouble {
    /// `1/y` with IEEE 754 special values: `1/(±0) = ±∞`, `1/(±∞) = ±0`, NaN propagates.
    #[inline]
    fn recip_dd(self) -> Self {
        let th = 1.0 / self.hi;
        if !th.is_finite() || th == 0.0 {
            // ±0, a divisor whose reciprocal overflows, ±∞ and NaN: the binary64 reciprocal of
            // the leading word has the IEEE 754 class and sign.
            return Self::word(th);
        }
        self.recip_core()
    }

    /// Lines 1–6 of `DWDivDW3` (JMP 2017 Alg. 18): a double-word approximation to `1/y` for a
    /// finite non-zero `y` whose reciprocal is normal; the division multiplies it by the
    /// dividend (line 7).
    #[inline]
    fn recip_core(self) -> Self {
        let th = 1.0 / self.hi;
        let rh = m::fma(-self.hi, th, 1.0); // exact (line 2)
        let rl = -(self.lo * th);
        let (eh, el) = fast_two_sum(rh, rl);
        let d = Self { hi: eh, lo: el }.mul_f64(th);
        d.add_f64(th)
    }
}

macro_rules! assign_ops {
    ($($tr:ident $f:ident $op:tt;)*) => {$(
        impl $tr for DoubleDouble {
            #[inline]
            fn $f(&mut self, rhs: Self) {
                *self = *self $op rhs;
            }
        }
    )*};
}
assign_ops! {
    AddAssign add_assign +;
    SubAssign sub_assign -;
    MulAssign mul_assign *;
    DivAssign div_assign /;
}

impl PartialOrd for DoubleDouble {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.hi.partial_cmp(&other.hi)? {
            Ordering::Equal => self.lo.partial_cmp(&other.lo),
            o => Some(o),
        }
    }
}

/// The unbiased binary exponent of a finite non-zero normal `x` (`x = ±1.m · 2^e`); subnormals
/// return −1022, which only makes the hypot scaling less tight.
fn binary_exponent(x: f64) -> i32 {
    let biased = i32::try_from((x.to_bits() >> 52) & 0x7ff).unwrap_or(1023);
    biased.max(1) - 1023
}

/// `x^n` by binary powering (shared by the f64 and double-double backends).
pub(crate) fn powi_by_squaring<R: Real>(x: R, n: i32) -> R {
    let mut base = x;
    let mut k = n.unsigned_abs();
    let mut acc = R::ONE;
    while k > 0 {
        if k & 1 == 1 {
            acc *= base;
        }
        k >>= 1;
        if k > 0 {
            base *= base;
        }
    }
    if n < 0 { acc.recip() } else { acc }
}

/// `π/2` as three binary64 words `[c₀, c₁, c₂]`, `π/2 ≈ c₀ + c₁ + c₂` to about 160 bits: `c₀` is
/// the binary64 nearest `π/2` (just below it), `c₁` the binary64 nearest `π/2 − c₀`, and `c₂` the
/// binary64 nearest `π/2 − c₀ − c₁`; the words do not overlap, and `(c₀, c₁)` is
/// `DoubleDouble::FRAC_PI_2`. Used for argument reduction, `x − k·π/2` formed as
/// `((x − k·c₀) − k·c₁) − k·c₂` with each product exact, and public so that higher layers form
/// `π/2 − φ` the same way (ADR-0008: `cos φ = sin(π/2 − φ)` near `π/2` in ferro-fidelity-special).
///
/// **The value is fixed.** The sine, cosine and tangent of `DoubleDouble` and the Legendre
/// integrals of ferro-fidelity-special depend on its exact bits, so changing it changes pinned
/// results and reproducibility digests: it is a golden change (TST-003, NUM-006).
pub const FRAC_PI_2_3: [f64; 3] = [
    core::f64::consts::FRAC_PI_2,
    6.123_233_995_736_766e-17,
    -1.497_384_904_859_169_8e-33,
];
/// `ln 2` to three binary64 words (for argument reduction).
pub(crate) const LN_2_3: [f64; 3] = [
    core::f64::consts::LN_2,
    2.319_046_813_846_299_6e-17,
    5.707_708_438_416_212e-34,
];

/// The `pow` of [`Real::powf`] for double-double (its documentation lists the cases).
#[expect(
    clippy::float_cmp,
    reason = "exact special-value tests on binary64 words"
)]
fn dd_powf(x: DoubleDouble, y: DoubleDouble) -> DoubleDouble {
    let one = DoubleDouble::ONE;
    if y.hi == 0.0 || (x.hi == 1.0 && x.lo == 0.0) {
        return one;
    }
    if y == one {
        // pow(x, 1) = x exactly (exp(ln x) would overflow early near the top of the range).
        return x;
    }
    if x.is_nan() || y.is_nan() {
        return DoubleDouble::word(f64::NAN);
    }
    let y_integral = y.hi.is_finite() && m::floor(y.hi) == y.hi && m::floor(y.lo) == y.lo;
    let y_odd = y_integral && (is_odd_integral(y.hi) != (y.lo != 0.0 && is_odd_integral(y.lo)));
    let y_neg = y.hi < 0.0;
    if !y.hi.is_finite() {
        // y = ±∞: pow(−1, ±∞) = 1; otherwise by |x| against 1.
        if x.hi == -1.0 && x.lo == 0.0 {
            return one;
        }
        let big = x.abs() > one;
        return DoubleDouble::word(if big == y_neg { 0.0 } else { f64::INFINITY });
    }
    if x.hi == 0.0 {
        // pow(±0, y): odd integral y keeps the sign of the zero.
        let sign = if y_odd { x.hi } else { 0.0 };
        let mag = if y_neg { f64::INFINITY } else { 0.0 };
        return DoubleDouble::word(if sign.is_sign_negative() { -mag } else { mag });
    }
    if !x.hi.is_finite() {
        // pow(±∞, y): +∞ for y > 0, +0 for y < 0, negative for −∞ and odd integral y.
        let mag = if y_neg { 0.0 } else { f64::INFINITY };
        let neg = x.hi < 0.0 && y_odd;
        return DoubleDouble::word(if neg { -mag } else { mag });
    }
    if x.hi < 0.0 {
        if !y_integral {
            return DoubleDouble::word(f64::NAN);
        }
        let mag = (y * (-x).ln()).exp();
        return if y_odd { -mag } else { mag };
    }
    (y * x.ln()).exp()
}

impl Real for DoubleDouble {
    const NAME: &'static str = "double-double";
    const ZERO: Self = Self::from_normalized(0.0, 0.0);
    const ONE: Self = Self::from_normalized(1.0, 0.0);
    const TWO: Self = Self::from_normalized(2.0, 0.0);
    const HALF: Self = Self::from_normalized(0.5, 0.0);
    const PI: Self = Self::from_normalized(core::f64::consts::PI, 1.224_646_799_147_353_2e-16);
    const TAU: Self = Self::from_normalized(core::f64::consts::TAU, 2.449_293_598_294_706_4e-16);
    const FRAC_PI_2: Self = Self::from_normalized(FRAC_PI_2_3[0], FRAC_PI_2_3[1]);
    const LN_2: Self = Self::from_normalized(LN_2_3[0], LN_2_3[1]);
    // 2^-104
    const EPSILON: Self = Self::from_normalized(f64::EPSILON * f64::EPSILON, 0.0);

    #[inline]
    fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }
    #[inline]
    fn from_parts(hi: f64, lo: f64) -> Self {
        let (hi, lo) = two_sum(hi, lo);
        Self { hi, lo }
    }
    #[inline]
    fn from_i32(n: i32) -> Self {
        Self::from_f64(f64::from(n))
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
    #[inline]
    fn to_parts(self) -> (f64, f64) {
        (self.hi, self.lo)
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    #[inline]
    fn scale(self, k: f64) -> Self {
        self.mul_f64(k)
    }
    /// `SQRTDWtoDW` (Lefèvre et al. 2023 Alg. 8).
    #[inline]
    fn sqrt(self) -> Self {
        if self.hi <= 0.0 || !self.hi.is_finite() {
            // ±0, negative, ±∞ and NaN as IEEE 754: √(±0) = ±0, √(+∞) = +∞, otherwise NaN.
            return Self::word(m::sqrt(self.hi));
        }
        let sh = m::sqrt(self.hi);
        let rho1 = m::fma(-sh, sh, self.hi);
        let rho2 = self.lo + rho1;
        let sl = rho2 / (2.0 * sh);
        let (hi, lo) = fast_two_sum(sh, sl);
        Self { hi, lo }
    }
    /// `√(x'² + y'²)·2ᵏ` with `x' = x·2⁻ᵏ`, `y' = y·2⁻ᵏ` scaled exactly so the larger is near 1.
    fn hypot(self, other: Self) -> Self {
        let (a, b) = (self.abs(), other.abs());
        if a.hi == f64::INFINITY || b.hi == f64::INFINITY {
            // hypot(±∞, y) = +∞ even for a NaN y (ISO C F.10.4.3; issue #85).
            return Self::word(f64::INFINITY);
        }
        let big = if a > b { a } else { b };
        if big.hi == 0.0 || !big.is_finite() || b.is_nan() || a.is_nan() {
            return if a.is_nan() || b.is_nan() { a + b } else { big };
        }
        let k = binary_exponent(big.hi);
        let (x, y) = (a.ldexp(-k), b.ldexp(-k));
        let r = (x * x + y * y).sqrt().ldexp(k);
        if r.hi.is_finite() {
            r
        } else {
            // An overflowing result is +∞ with a zero trailing word (ADR-0002, 2026-12-20).
            Self::word(f64::INFINITY)
        }
    }
    #[inline]
    fn recip(self) -> Self {
        self.recip_dd()
    }
    #[inline]
    fn abs(self) -> Self {
        if self.hi == 0.0 {
            // |±0| = +0 (IEEE 754).
            Self::ZERO
        } else if self.hi < 0.0 {
            -self
        } else {
            self
        }
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        // NaN-ignoring; of two equal values, a leading −0 loses to +0 (as for f64).
        if self.is_nan() || other > self || (other == self && self.hi.is_sign_negative()) {
            other
        } else {
            self
        }
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        // NaN-ignoring; of two equal values, a leading −0 wins over +0 (as for f64).
        if self.is_nan() || other < self || (other == self && other.hi.is_sign_negative()) {
            other
        } else {
            self
        }
    }
    #[inline]
    fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }
    #[inline]
    fn is_nan(self) -> bool {
        self.hi.is_nan() || self.lo.is_nan()
    }
    fn total_cmp(&self, other: &Self) -> Ordering {
        self.hi
            .total_cmp(&other.hi)
            .then_with(|| self.lo.total_cmp(&other.lo))
    }
    #[expect(
        clippy::float_cmp,
        reason = "exact integrality and half-integer tests on binary64 words"
    )]
    fn floor(self) -> Self {
        if self.hi == 0.0 || !self.hi.is_finite() {
            // ±0, ±∞ and NaN are their own floor, with a zero trailing word (issue #85).
            return Self::word(self.hi);
        }
        let fh = m::floor(self.hi);
        if fh == self.hi {
            let (hi, lo) = fast_two_sum(fh, m::floor(self.lo));
            Self { hi, lo }
        } else {
            Self::from_f64(fh)
        }
    }
    #[expect(
        clippy::float_cmp,
        reason = "exact integrality and half-integer tests on binary64 words"
    )]
    fn round(self) -> Self {
        if self.hi == 0.0 || !self.hi.is_finite() {
            // ±0, ±∞ and NaN round to themselves, with a zero trailing word (issue #85).
            return Self::word(self.hi);
        }
        let rh = m::round(self.hi);
        if rh == self.hi {
            // hi is an integer: the trailing word decides (|lo| <= ulp(hi)/2).
            let half_up = self.lo.abs() == 0.5 && (self.lo > 0.0) == (self.hi >= 0.0);
            let rl = if self.lo.abs() == 0.5 && !half_up {
                0.0
            } else {
                m::round(self.lo)
            };
            let (hi, lo) = fast_two_sum(rh, rl);
            Self { hi, lo }
        } else if (rh - self.hi).abs() == 0.5 {
            // hi is a half-integer: lo breaks the apparent tie.
            let d = rh - self.hi;
            let r = if d > 0.0 && self.lo < 0.0 {
                rh - 1.0
            } else if d < 0.0 && self.lo > 0.0 {
                rh + 1.0
            } else {
                rh
            };
            Self::from_f64(r)
        } else {
            Self::from_f64(rh)
        }
    }
    fn rem_euclid(self, rhs: Self) -> Self {
        // The f64 backend's definition, r = fmod(x, y) (ISO C F.10.7.1) plus |y| when r < 0, at the
        // special operands (issue #85, ADR-0002 amendment 2026-12-23).
        if self.is_nan() || rhs.is_nan() || !self.is_finite() || rhs.hi == 0.0 {
            return Self::word(f64::NAN);
        }
        if self.hi == 0.0 {
            // fmod(±0, y) = ±0, which needs no adjustment.
            return Self::word(self.hi);
        }
        if !rhs.is_finite() {
            // fmod(x, ±∞) = x for a finite x; a negative x then gains |y| = +∞.
            return if self.hi > 0.0 {
                self
            } else {
                Self::word(f64::INFINITY)
            };
        }
        let q = self / rhs;
        if !q.is_finite() {
            if self.lo == 0.0 && rhs.lo == 0.0 {
                // Single-word operands with a quotient beyond the binary64 range: fmod is exact,
                // and so is the adjustment as a double-word sum.
                let r = m::fmod(self.hi, rhs.hi);
                return if r < 0.0 {
                    Self::from_f64(r) + rhs.abs()
                } else {
                    Self::word(r)
                };
            }
            // Double-word operands with such a quotient (outside the stated domain): NaN.
            return Self::word(f64::NAN);
        }
        let mut r = self - rhs * q.floor();
        if r < Self::ZERO {
            r += rhs.abs();
        }
        if r >= rhs.abs() {
            r -= rhs.abs();
        }
        if r.hi == 0.0 {
            // An exact zero remainder has the sign of x, as fmod gives it (issue #85).
            return Self::word(if self.hi < 0.0 { -0.0 } else { 0.0 });
        }
        r
    }
    fn powi(self, n: i32) -> Self {
        powi_by_squaring(self, n)
    }
    fn sin(self) -> Self {
        dd_math::sin_cos(self).0
    }
    fn cos(self) -> Self {
        dd_math::sin_cos(self).1
    }
    fn sin_cos(self) -> (Self, Self) {
        dd_math::sin_cos(self)
    }
    fn atan2(self, x: Self) -> Self {
        dd_math::atan2(self, x)
    }
    fn acos(self) -> Self {
        dd_math::acos(self)
    }
    fn asin(self) -> Self {
        dd_math::asin(self)
    }
    fn exp(self) -> Self {
        dd_math::exp(self)
    }
    fn exp_m1(self) -> Self {
        dd_math::exp_m1(self)
    }
    fn ln(self) -> Self {
        dd_math::ln(self)
    }
    fn ln_1p(self) -> Self {
        dd_math::ln_1p(self)
    }
    /// `exp(y·ln x)` for a finite `x > 0`, with the special cases of IEEE 754 `pow` and ISO C
    /// Annex F.10.4.4 (ADR-0002, amendment 2026-12-20): `pow(x, ±0) = 1` and `pow(+1, y) = 1`
    /// for any `x`, `y` (NaN included); a negative base with an integral exponent is
    /// `(−1)^y·|x|^y` and with a finite non-integral one NaN; zeros, infinities and infinite
    /// exponents by sign and parity.
    fn powf(self, y: Self) -> Self {
        dd_powf(self, y)
    }
    fn tan(self) -> Self {
        dd_math::tan(self)
    }
    fn atan(self) -> Self {
        dd_math::atan(self)
    }
    fn sinh(self) -> Self {
        dd_math::sinh(self)
    }
    fn cosh(self) -> Self {
        dd_math::cosh(self)
    }
    fn tanh(self) -> Self {
        dd_math::tanh(self)
    }
    fn asinh(self) -> Self {
        dd_math::asinh(self)
    }
    fn acosh(self) -> Self {
        dd_math::acosh(self)
    }
    fn atanh(self) -> Self {
        dd_math::atanh(self)
    }
    fn cbrt(self) -> Self {
        dd_math::cbrt(self)
    }
    fn exp2(self) -> Self {
        dd_math::exp2(self)
    }
    fn log2(self) -> Self {
        dd_math::log2(self)
    }
    fn log10(self) -> Self {
        dd_math::log10(self)
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "error-free transformations and special values have exact expected results"
)]
mod tests {
    use super::*;

    /// Constants are normalised and the arithmetic round-trips simple identities exactly.
    ///
    /// Verifies: NUM-003
    #[test]
    fn constants_are_normalised_and_identities_hold() {
        for c in [
            DoubleDouble::PI,
            DoubleDouble::TAU,
            DoubleDouble::FRAC_PI_2,
            DoubleDouble::LN_2,
        ] {
            assert_eq!(c.hi + c.lo, c.hi, "{c:?} not normalised");
        }
        let three = DoubleDouble::from_f64(3.0);
        let third = DoubleDouble::ONE / three;
        assert!(third.lo != 0.0);
        let back = third * three - DoubleDouble::ONE;
        assert!(back.abs() <= DoubleDouble::EPSILON);
        assert_eq!(DoubleDouble::TAU, DoubleDouble::PI * DoubleDouble::TWO);
        assert_eq!(
            DoubleDouble::from_parts(1.0, f64::EPSILON / 4.0).to_parts(),
            (1.0, f64::EPSILON / 4.0)
        );
        assert_eq!(DoubleDouble::from_f64(2.0).powi(-2).to_f64(), 0.25);
        assert_eq!(DoubleDouble::from_f64(-2.5).round().to_f64(), -3.0); // lint: allow-literal(a half-integer tie, not a physical value)
        assert_eq!(DoubleDouble::from_parts(2.5, -1e-20).round().to_f64(), 2.0); // lint: allow-literal(sub-ulp perturbation of a tie)
        assert_eq!(DoubleDouble::from_f64(-0.5).floor().to_f64(), -1.0);
        let r = DoubleDouble::from_f64(-1.0).rem_euclid(DoubleDouble::TAU);
        assert!((r - (DoubleDouble::TAU - DoubleDouble::ONE)).abs() <= DoubleDouble::EPSILON);
        assert!(!DoubleDouble::from_f64(f64::NAN).is_finite());
        assert!(DoubleDouble::from_f64(-1.0).sqrt().is_nan());
    }
}
