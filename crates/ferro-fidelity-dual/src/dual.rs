// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The type [`Dual`] and its [`Real`] implementation (ADR-0013; NUM-034, NUM-035, API-007).
//!
//! Every operation computes its value with exactly `R`'s operation on the value parts and then,
//! for each derivative component, the sum of the rule's terms whose direction component is nonzero
//! (zero-direction terms are skipped and never formed). The formulas follow
//! `tools/vectors_gen/dual_model.py` (`RULES`), on which the registered bounds were calibrated,
//! term for term and in the same order.

use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use ferro_fidelity_real::Real;

/// ln 2 as a double word `(hi, lo)`: hi = ln 2 rounded to nearest binary64, lo = (ln 2 − hi)
/// rounded (rows DUAL-F64-LN2, DUAL-DD-LN2-HI, DUAL-DD-LN2-LO; ADR-0013 finding 6). The rules of
/// `exp2` and `log2` use `R::from_parts(hi, lo)`, which is ln 2 correctly rounded in f64 and in
/// double-double.
pub const LN_2_PARTS: (f64, f64) = (
    core::f64::consts::LN_2,
    f64::from_bits(0x3C7A_BC9E_3B39_803F),
);

/// ln 10 as a double word `(hi, lo)`, as [`LN_2_PARTS`] (rows DUAL-F64-LN10, DUAL-DD-LN10-HI,
/// DUAL-DD-LN10-LO): the constant of the `log10` rule, not computed by `ln` at run time.
pub const LN_10_PARTS: (f64, f64) = (
    core::f64::consts::LN_10,
    f64::from_bits(0xBCAF_48AD_494E_A3E9),
);

/// A dual number: a value `v` of the base backend `R` and `N` derivative components `d`, the
/// directional derivatives of `v` along `N` directions (ADR-0013 A1).
///
/// `Copy`, on the stack, no allocation. `N = 0` is allowed and behaves exactly like `R`. Arithmetic
/// and every [`Real`] method propagate the derivatives by the rules of the crate documentation;
/// comparisons, predicates and conversions out of `Real` see the value only.
#[derive(Clone, Copy, Debug)]
pub struct Dual<R: Real, const N: usize> {
    v: R,
    d: [R; N],
}

#[inline]
fn zero<R: Real>(d: R) -> bool {
    // +0 and −0 (a NaN component is not zero: its terms are evaluated).
    d == R::ZERO
}

#[inline]
fn any_nonzero<R: Real, const N: usize>(d: &[R; N]) -> bool {
    d.iter().any(|&x| !zero(x))
}

/// The left-to-right sum of the terms that were not skipped; +0 when all were.
#[inline]
fn sum2<R: Real>(a: Option<R>, b: Option<R>) -> R {
    match (a, b) {
        (None, None) => R::ZERO,
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (Some(a), Some(b)) => a + b,
    }
}

#[inline]
fn map1<R: Real, const N: usize>(d: &[R; N], mut f: impl FnMut(R) -> R) -> [R; N] {
    let mut out = [R::ZERO; N];
    for (o, &x) in out.iter_mut().zip(d.iter()) {
        *o = f(x);
    }
    out
}

#[inline]
fn map2<R: Real, const N: usize>(a: &[R; N], b: &[R; N], mut f: impl FnMut(R, R) -> R) -> [R; N] {
    let mut out = [R::ZERO; N];
    for (o, (&x, &y)) in out.iter_mut().zip(a.iter().zip(b.iter())) {
        *o = f(x, y);
    }
    out
}

#[inline]
fn map3<R: Real, const N: usize>(
    a: &[R; N],
    b: &[R; N],
    c: &[R; N],
    mut f: impl FnMut(R, R, R) -> R,
) -> [R; N] {
    let mut out = [R::ZERO; N];
    for (o, ((&x, &y), &z)) in out.iter_mut().zip(a.iter().zip(b.iter()).zip(c.iter())) {
        *o = f(x, y, z);
    }
    out
}

impl<R: Real, const N: usize> Dual<R, N> {
    /// A constant: value `v`, every derivative component zero.
    #[must_use]
    pub const fn constant(v: R) -> Self {
        Self { v, d: [R::ZERO; N] }
    }

    /// The independent variable of direction `j`: value `v`, derivative 1 along `j` and 0 along the
    /// others. A `j ≥ N` gives a constant (no direction is seeded; no panic).
    #[must_use]
    pub fn variable(v: R, j: usize) -> Self {
        let mut d = [R::ZERO; N];
        if let Some(dj) = d.get_mut(j) {
            *dj = R::ONE;
        }
        Self { v, d }
    }

    /// A dual with value `v` and derivative components `d`.
    #[must_use]
    pub const fn new(v: R, d: [R; N]) -> Self {
        Self { v, d }
    }

    /// The value part.
    #[must_use]
    pub const fn value(&self) -> R {
        self.v
    }

    /// The derivative components.
    #[must_use]
    pub const fn derivative(&self) -> &[R; N] {
        &self.d
    }

    /// A one-term rule `coef(v, f(v))·dx` with the coefficient formed only when a component is
    /// nonzero (then once, for all components).
    #[inline]
    fn unary(self, val: R, coef: impl FnOnce(R, R) -> R) -> Self {
        let d = if any_nonzero(&self.d) {
            let c = coef(self.v, val);
            map1(&self.d, |dx| if zero(dx) { R::ZERO } else { c * dx })
        } else {
            [R::ZERO; N]
        };
        Self { v: val, d }
    }

    /// A one-term rule `dx/den(v, f(v))`, the denominator formed only when a component is nonzero.
    #[inline]
    fn over(self, val: R, den: impl FnOnce(R, R) -> R) -> Self {
        let d = if any_nonzero(&self.d) {
            let q = den(self.v, val);
            map1(&self.d, |dx| if zero(dx) { R::ZERO } else { dx / q })
        } else {
            [R::ZERO; N]
        };
        Self { v: val, d }
    }

    /// The `n·x^(n−1)` coefficient of `powi`, `p` the computed `powi(x, n)`.
    #[inline]
    fn powi_coef(x: R, p: R, n: i32) -> R {
        if n == i32::MIN {
            // n − 1 does not fit in i32: x^(n−1) as powi(x, n)/x (DUAL-CONV-POWI-MIN).
            R::from_i32(n) * (p / x)
        } else {
            R::from_i32(n) * x.powi(n - 1)
        }
    }
}

impl<R: Real, const N: usize> Default for Dual<R, N> {
    /// The constant 0.
    fn default() -> Self {
        Self::constant(R::ZERO)
    }
}

impl<R: Real, const N: usize> PartialEq for Dual<R, N> {
    /// Equality of the value parts only (ADR-0013 C1): derivatives are ignored.
    fn eq(&self, other: &Self) -> bool {
        self.v == other.v
    }
}

impl<R: Real, const N: usize> PartialOrd for Dual<R, N> {
    /// The order of the value parts only (ADR-0013 C1).
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.v.partial_cmp(&other.v)
    }
}

impl<R: Real, const N: usize> Neg for Dual<R, N> {
    type Output = Self;
    /// −x; derivative −dx.
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: map1(&self.d, |dx| if zero(dx) { R::ZERO } else { -dx }),
        }
    }
}

impl<R: Real, const N: usize> Add for Dual<R, N> {
    type Output = Self;
    /// x + y; derivative dx + dy.
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: map2(&self.d, &rhs.d, |dx, dy| {
                sum2((!zero(dx)).then_some(dx), (!zero(dy)).then_some(dy))
            }),
        }
    }
}

impl<R: Real, const N: usize> Sub for Dual<R, N> {
    type Output = Self;
    /// x − y; derivative dx − dy.
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: map2(&self.d, &rhs.d, |dx, dy| match (zero(dx), zero(dy)) {
                (true, true) => R::ZERO,
                (true, false) => -dy,
                (false, true) => dx,
                (false, false) => dx - dy,
            }),
        }
    }
}

impl<R: Real, const N: usize> Mul for Dual<R, N> {
    type Output = Self;
    /// x·y; derivative x·dy + y·dx.
    fn mul(self, rhs: Self) -> Self {
        let (x, y) = (self.v, rhs.v);
        Self {
            v: x * y,
            d: map2(&self.d, &rhs.d, |dx, dy| {
                sum2((!zero(dy)).then(|| x * dy), (!zero(dx)).then(|| y * dx))
            }),
        }
    }
}

#[allow(
    clippy::suspicious_arithmetic_impl,
    reason = "the quotient rule (dx − (x/y)·dy)/y multiplies and subtracts in a Div impl"
)]
impl<R: Real, const N: usize> Div for Dual<R, N> {
    type Output = Self;
    /// x/y; derivative (dx − (x/y)·dy)/y, the computed quotient reused.
    fn div(self, rhs: Self) -> Self {
        let y = rhs.v;
        let q = self.v / y;
        Self {
            v: q,
            d: map2(&self.d, &rhs.d, |dx, dy| {
                if zero(dx) && zero(dy) {
                    return R::ZERO;
                }
                let num = if zero(dy) {
                    dx
                } else {
                    let t = q * dy;
                    if zero(dx) { -t } else { dx - t }
                };
                num / y
            }),
        }
    }
}

impl<R: Real, const N: usize> AddAssign for Dual<R, N> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<R: Real, const N: usize> SubAssign for Dual<R, N> {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<R: Real, const N: usize> MulAssign for Dual<R, N> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<R: Real, const N: usize> DivAssign for Dual<R, N> {
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<R: Real, const N: usize> Real for Dual<R, N> {
    /// `"dual"`.
    const NAME: &'static str = "dual";
    const ZERO: Self = Self::constant(R::ZERO);
    const ONE: Self = Self::constant(R::ONE);
    const TWO: Self = Self::constant(R::TWO);
    const HALF: Self = Self::constant(R::HALF);
    const PI: Self = Self::constant(R::PI);
    const TAU: Self = Self::constant(R::TAU);
    const FRAC_PI_2: Self = Self::constant(R::FRAC_PI_2);
    const LN_2: Self = Self::constant(R::LN_2);
    /// `R`'s `EPSILON` (the value's precision), with zero derivatives.
    const EPSILON: Self = Self::constant(R::EPSILON);

    fn from_f64(x: f64) -> Self {
        Self::constant(R::from_f64(x))
    }
    fn from_parts(hi: f64, lo: f64) -> Self {
        Self::constant(R::from_parts(hi, lo))
    }
    fn from_i32(n: i32) -> Self {
        Self::constant(R::from_i32(n))
    }
    /// The value part's conversion; the derivatives are dropped.
    fn to_f64(self) -> f64 {
        self.v.to_f64()
    }
    /// The value part's conversion; the derivatives are dropped.
    fn to_parts(self) -> (f64, f64) {
        self.v.to_parts()
    }

    /// `x·a + b` by `R::mul_add`; derivative (a·dx + x·da) + db.
    fn mul_add(self, a: Self, b: Self) -> Self {
        let (x, av) = (self.v, a.v);
        Self {
            v: x.mul_add(av, b.v),
            d: map3(&self.d, &a.d, &b.d, |dx, da, db| {
                let s = sum2((!zero(dx)).then(|| av * dx), (!zero(da)).then(|| x * da));
                if zero(db) {
                    s
                } else if zero(dx) && zero(da) {
                    db
                } else {
                    s + db
                }
            }),
        }
    }
    /// `R::scale`; derivative `dx.scale(k)` (the same binary64 factor).
    fn scale(self, k: f64) -> Self {
        Self {
            v: self.v.scale(k),
            d: map1(&self.d, |dx| if zero(dx) { R::ZERO } else { dx.scale(k) }),
        }
    }
    /// √x; derivative dx/(2√x), √x reused; at ±0 the denominator is +0 (−0 treated as +0), so a
    /// nonzero dx gives ±∞ with its sign.
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        self.over(s, |_, s| if zero(s) { R::ZERO } else { s + s })
    }
    /// hypot(x, y); derivative (x·dx + y·dy)/hypot(x, y); 0 at (0, 0).
    fn hypot(self, other: Self) -> Self {
        let (x, y) = (self.v, other.v);
        let h = x.hypot(y);
        let origin = zero(x) && zero(y);
        Self {
            v: h,
            d: map2(&self.d, &other.d, |dx, dy| {
                if (zero(dx) && zero(dy)) || origin {
                    return R::ZERO;
                }
                sum2((!zero(dx)).then(|| x * dx), (!zero(dy)).then(|| y * dy)) / h
            }),
        }
    }
    /// 1/x; derivative −((1/x)·dx)/x, 1/x reused.
    fn recip(self) -> Self {
        let x = self.v;
        let r = x.recip();
        Self {
            v: r,
            d: map1(
                &self.d,
                |dx| if zero(dx) { R::ZERO } else { -((r * dx) / x) },
            ),
        }
    }
    /// |x|; derivative sign(x)·dx with sign(±0) = +1 (D1); IEEE arithmetic for a NaN value.
    fn abs(self) -> Self {
        let x = self.v;
        Self {
            v: x.abs(),
            d: map1(&self.d, |dx| {
                if zero(dx) {
                    R::ZERO
                } else if x.is_nan() {
                    x * dx
                } else if x < R::ZERO {
                    -dx
                } else {
                    dx
                }
            }),
        }
    }
    /// `R::max`; the derivatives of the selected argument, of `self` on a tie (D1), of the
    /// argument `R` returns when one value is NaN.
    fn max(self, other: Self) -> Self {
        let (a, b) = (self.v, other.v);
        let second = if a.is_nan() || b.is_nan() {
            a.is_nan()
        } else {
            b > a
        };
        Self {
            v: a.max(b),
            d: if second { other.d } else { self.d },
        }
    }
    /// `R::min`; as [`max`](Self::max) with the smaller argument selected.
    fn min(self, other: Self) -> Self {
        let (a, b) = (self.v, other.v);
        let second = if a.is_nan() || b.is_nan() {
            a.is_nan()
        } else {
            b < a
        };
        Self {
            v: a.min(b),
            d: if second { other.d } else { self.d },
        }
    }
    /// The value part's.
    fn is_finite(self) -> bool {
        self.v.is_finite()
    }
    /// The value part's.
    fn is_nan(self) -> bool {
        self.v.is_nan()
    }
    /// The value parts' `total_cmp`.
    fn total_cmp(&self, other: &Self) -> Ordering {
        self.v.total_cmp(&other.v)
    }
    /// `R::floor`; derivative 0 (D1).
    fn floor(self) -> Self {
        Self::constant(self.v.floor())
    }
    /// `R::round`; derivative 0 (D1).
    fn round(self) -> Self {
        Self::constant(self.v.round())
    }
    /// `R::rem_euclid(x, y)` (y > 0); derivative dx − n·dy (D1), n the integer quotient of the
    /// value, recomputed as round((x − r)/y) from the computed remainder r (exact for |x/y| ≤ 2⁴⁰,
    /// where the bound is stated; ADR-0013 finding 7).
    fn rem_euclid(self, rhs: Self) -> Self {
        let (x, y) = (self.v, rhs.v);
        let r = x.rem_euclid(y);
        let n = if rhs.d.iter().any(|&dy| !zero(dy)) {
            ((x - r) / y).round()
        } else {
            R::ZERO
        };
        Self {
            v: r,
            d: map2(&self.d, &rhs.d, |dx, dy| {
                if zero(dy) {
                    if zero(dx) { R::ZERO } else { dx }
                } else {
                    let t = n * dy;
                    if zero(dx) { -t } else { dx - t }
                }
            }),
        }
    }
    /// `R::powi(x, n)`; derivative (n·x^(n−1))·dx with n converted exactly; 0 for n = 0 (x⁰ ≡ 1);
    /// for n = `i32::MIN` the factor is powi(x, n)/x (no integer overflow).
    fn powi(self, n: i32) -> Self {
        let x = self.v;
        let p = x.powi(n);
        if n == 0 {
            return Self::constant(p);
        }
        self.unary(p, |x, p| Self::powi_coef(x, p, n))
    }

    /// sin x; derivative cos(x)·dx.
    fn sin(self) -> Self {
        let s = self.v.sin();
        self.unary(s, |x, _| x.cos())
    }
    /// cos x; derivative (−sin x)·dx.
    fn cos(self) -> Self {
        let c = self.v.cos();
        self.unary(c, |x, _| -x.sin())
    }
    /// `R::sin_cos`; each part's derivative from the other part of the pair: (cos x·dx,
    /// (−sin x)·dx).
    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.v.sin_cos();
        let any = any_nonzero(&self.d);
        let ds = map1(&self.d, |dx| if zero(dx) { R::ZERO } else { c * dx });
        let ns = -s;
        let dc = map1(&self.d, |dx| if zero(dx) { R::ZERO } else { ns * dx });
        if any {
            (Self { v: s, d: ds }, Self { v: c, d: dc })
        } else {
            (Self::constant(s), Self::constant(c))
        }
    }
    /// atan2(y, x) with `self` = y; derivative ((x/h)·dy − (y/h)·dx)/h, h = hypot(x, y) (x² + y²
    /// never formed); 0 at (0, 0) (D1).
    fn atan2(self, x: Self) -> Self {
        let (yv, xv) = (self.v, x.v);
        let a = yv.atan2(xv);
        let origin = zero(yv) && zero(xv);
        let h = if !origin && (any_nonzero(&self.d) || any_nonzero(&x.d)) {
            xv.hypot(yv)
        } else {
            R::ZERO
        };
        Self {
            v: a,
            d: map2(&self.d, &x.d, |dy, dx| {
                if (zero(dy) && zero(dx)) || origin {
                    return R::ZERO;
                }
                let t1 = (!zero(dy)).then(|| (xv / h) * dy);
                let t2 = (!zero(dx)).then(|| (yv / h) * dx);
                let num = match (t1, t2) {
                    (None, Some(t2)) => -t2,
                    (Some(t1), None) => t1,
                    (Some(t1), Some(t2)) => t1 - t2,
                    (None, None) => R::ZERO,
                };
                num / h
            }),
        }
    }
    /// acos x; derivative −dx/√((1 − x)(1 + x)); ∓∞ at ±1 by the formula (D1).
    fn acos(self) -> Self {
        let a = self.v.acos();
        let d = if any_nonzero(&self.d) {
            let x = self.v;
            let den = ((R::ONE - x) * (R::ONE + x)).sqrt();
            map1(&self.d, |dx| if zero(dx) { R::ZERO } else { -(dx / den) })
        } else {
            [R::ZERO; N]
        };
        Self { v: a, d }
    }
    /// asin x; derivative dx/√((1 − x)(1 + x)); ±∞ at ±1 by the formula (D1).
    fn asin(self) -> Self {
        let a = self.v.asin();
        self.over(a, |x, _| ((R::ONE - x) * (R::ONE + x)).sqrt())
    }
    /// exp x; derivative exp(x)·dx, exp(x) reused.
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.unary(e, |_, e| e)
    }
    /// exp(x) − 1; derivative exp(x)·dx (no cancellation).
    fn exp_m1(self) -> Self {
        let e = self.v.exp_m1();
        self.unary(e, |x, _| x.exp())
    }
    /// ln x; derivative dx/x; ±∞ at +0 by the formula (D1).
    fn ln(self) -> Self {
        let l = self.v.ln();
        self.over(l, |x, _| x)
    }
    /// ln(1 + x); derivative dx/(1 + x); ±∞ at −1 by the formula (D1).
    fn ln_1p(self) -> Self {
        let l = self.v.ln_1p();
        self.over(l, |x, _| R::ONE + x)
    }
    /// xʸ by `R::powf`; derivative (y·(xʸ/x))·dx + (ln(x)·xʸ)·dy with the computed xʸ reused
    /// (ADR-0013 as amended 2026-12-20). The dx-term is 0 for y = 0; at x = 0 it follows the
    /// formula's limits (dx for y = 1, else (y·powf(0, y − 1))·dx: 0 for y > 1, ±∞ for y < 1). The
    /// dy-term is 0 for x = 0 and y > 0, NaN for x < 0.
    fn powf(self, y: Self) -> Self {
        let (xv, yv) = (self.v, y.v);
        let p = xv.powf(yv);
        let need_x = !zero(yv) && any_nonzero(&self.d);
        let need_y = any_nonzero(&y.d);
        // The dx-coefficient: None for the formula's dx itself (x = 0, y = 1).
        let cx = if need_x && !(zero(xv) && yv == R::ONE) {
            Some(if zero(xv) {
                yv * xv.powf(yv - R::ONE)
            } else {
                yv * (p / xv)
            })
        } else {
            None
        };
        // The dy-coefficient: None when the dy-term is 0 (x = 0, y > 0).
        let cy = if need_y && !(zero(xv) && yv > R::ZERO) {
            Some(if xv < R::ZERO {
                R::from_f64(f64::NAN)
            } else {
                xv.ln() * p
            })
        } else {
            None
        };
        Self {
            v: p,
            d: map2(&self.d, &y.d, |dx, dy| {
                let t1 = if zero(dx) || zero(yv) {
                    None
                } else {
                    Some(match cx {
                        Some(c) => c * dx,
                        None => dx,
                    })
                };
                let t2 = if zero(dy) {
                    None
                } else {
                    match cy {
                        Some(c) if xv < R::ZERO => Some(c),
                        Some(c) => Some(c * dy),
                        None => None,
                    }
                };
                sum2(t1, t2)
            }),
        }
    }

    /// tan x; derivative (1 + t·t)·dx, t = tan(x) reused.
    fn tan(self) -> Self {
        let t = self.v.tan();
        self.unary(t, |_, t| R::ONE + t * t)
    }
    /// atan x; derivative dx/(1 + x·x).
    fn atan(self) -> Self {
        let a = self.v.atan();
        self.over(a, |x, _| R::ONE + x * x)
    }
    /// sinh x; derivative cosh(x)·dx.
    fn sinh(self) -> Self {
        let s = self.v.sinh();
        self.unary(s, |x, _| x.cosh())
    }
    /// cosh x; derivative sinh(x)·dx.
    fn cosh(self) -> Self {
        let c = self.v.cosh();
        self.unary(c, |x, _| x.sinh())
    }
    /// tanh x; derivative dx/(c·c), c = cosh(x).
    fn tanh(self) -> Self {
        let t = self.v.tanh();
        self.over(t, |x, _| {
            let c = x.cosh();
            c * c
        })
    }
    /// asinh x; derivative dx/hypot(1, x).
    fn asinh(self) -> Self {
        let a = self.v.asinh();
        self.over(a, |x, _| R::ONE.hypot(x))
    }
    /// acosh x; derivative dx/(√(x − 1)·√(x + 1)); ±∞ at 1 by the formula (D1).
    fn acosh(self) -> Self {
        let a = self.v.acosh();
        self.over(a, |x, _| (x - R::ONE).sqrt() * (x + R::ONE).sqrt())
    }
    /// atanh x; derivative dx/((1 − x)(1 + x)); ±∞ at ±1 by the formula (D1).
    fn atanh(self) -> Self {
        let a = self.v.atanh();
        self.over(a, |x, _| (R::ONE - x) * (R::ONE + x))
    }
    /// ∛x; derivative dx/(3·(c·c)), c = ∛x reused.
    fn cbrt(self) -> Self {
        let c = self.v.cbrt();
        self.over(c, |_, c| R::from_i32(3) * (c * c))
    }
    /// 2ˣ; derivative (2ˣ·ln 2)·dx, 2ˣ reused, ln 2 of [`LN_2_PARTS`].
    fn exp2(self) -> Self {
        let e = self.v.exp2();
        self.unary(e, |_, e| e * R::from_parts(LN_2_PARTS.0, LN_2_PARTS.1))
    }
    /// log₂ x; derivative dx/(x·ln 2), ln 2 of [`LN_2_PARTS`]; ±∞ at +0 (D1).
    fn log2(self) -> Self {
        let l = self.v.log2();
        self.over(l, |x, _| x * R::from_parts(LN_2_PARTS.0, LN_2_PARTS.1))
    }
    /// log₁₀ x; derivative dx/(x·ln 10), ln 10 of [`LN_10_PARTS`]; ±∞ at +0 (D1).
    fn log10(self) -> Self {
        let l = self.v.log10();
        self.over(l, |x, _| x * R::from_parts(LN_10_PARTS.0, LN_10_PARTS.1))
    }
}
