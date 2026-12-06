// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! `Real` for IEEE binary64. The basic operations (+, −, ×, ÷) are the hardware operations, so
//! monomorphising at `f64` adds no cost there (NUM-003); every other rounding operation (`sqrt`,
//! `mul_add`, `hypot`, `floor`, `round`, `rem_euclid` and the elementary functions) goes through
//! [`crate::f64_math`], that is the pinned pure-Rust `libm` crate, under every feature set
//! (ADR-0008 option B2, NUM-004). The remaining inherent calls (`abs`, `is_finite`,
//! `is_nan`, `is_sign_negative`, `total_cmp`) only inspect or copy bits and never round; `max`
//! and `min` are written out so that signed zeros are ordered the same on every target.

use crate::Real;
use crate::f64_math as m;
use core::cmp::Ordering;

impl Real for f64 {
    const NAME: &'static str = "f64";
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;
    const PI: Self = core::f64::consts::PI;
    const TAU: Self = core::f64::consts::TAU;
    const FRAC_PI_2: Self = core::f64::consts::FRAC_PI_2;
    const LN_2: Self = core::f64::consts::LN_2;
    const EPSILON: Self = f64::EPSILON;

    #[inline]
    fn from_f64(x: f64) -> Self {
        x
    }
    #[inline]
    fn from_parts(hi: f64, lo: f64) -> Self {
        hi + lo
    }
    #[inline]
    fn from_i32(n: i32) -> Self {
        f64::from(n)
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn to_parts(self) -> (f64, f64) {
        (self, 0.0)
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        m::fma(self, a, b)
    }
    #[inline]
    fn scale(self, k: f64) -> Self {
        self * k
    }
    #[inline]
    fn sqrt(self) -> Self {
        m::sqrt(self)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        m::hypot(self, other)
    }
    #[inline]
    fn recip(self) -> Self {
        1.0 / self
    }
    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        // Written out rather than `f64::max`, whose result for (+0, −0) is platform-defined
        // (NUM-006): NaN-ignoring, and +0 above −0.
        if self.is_nan() || other > self || (self == 0.0 && other == 0.0 && self.is_sign_negative())
        {
            other
        } else {
            self
        }
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        // As `max`: NaN-ignoring, and −0 below +0.
        if self.is_nan()
            || other < self
            || (self == 0.0 && other == 0.0 && other.is_sign_negative())
        {
            other
        } else {
            self
        }
    }
    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    #[inline]
    fn total_cmp(&self, other: &Self) -> Ordering {
        f64::total_cmp(self, other)
    }
    #[inline]
    fn floor(self) -> Self {
        m::floor(self)
    }
    #[inline]
    fn round(self) -> Self {
        m::round(self)
    }
    #[inline]
    fn rem_euclid(self, rhs: Self) -> Self {
        let r = m::fmod(self, rhs);
        if r < 0.0 { r + rhs.abs() } else { r }
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        crate::dd::powi_by_squaring(self, n)
    }
    #[inline]
    fn sin(self) -> Self {
        m::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        m::cos(self)
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        (m::sin(self), m::cos(self))
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        m::atan2(self, x)
    }
    #[inline]
    fn acos(self) -> Self {
        m::acos(self)
    }
    #[inline]
    fn asin(self) -> Self {
        m::asin(self)
    }
    #[inline]
    fn exp(self) -> Self {
        m::exp(self)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        m::exp_m1(self)
    }
    #[inline]
    fn ln(self) -> Self {
        m::ln(self)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        m::ln_1p(self)
    }
    #[inline]
    fn powf(self, y: Self) -> Self {
        m::powf(self, y)
    }
    #[inline]
    fn tan(self) -> Self {
        m::tan(self)
    }
    #[inline]
    fn atan(self) -> Self {
        m::atan(self)
    }
    #[inline]
    fn sinh(self) -> Self {
        m::sinh(self)
    }
    #[inline]
    fn cosh(self) -> Self {
        m::cosh(self)
    }
    #[inline]
    fn tanh(self) -> Self {
        m::tanh(self)
    }
    #[inline]
    fn asinh(self) -> Self {
        m::asinh(self)
    }
    #[inline]
    fn acosh(self) -> Self {
        m::acosh(self)
    }
    #[inline]
    fn atanh(self) -> Self {
        m::atanh(self)
    }
    #[inline]
    fn cbrt(self) -> Self {
        m::cbrt(self)
    }
    #[inline]
    fn exp2(self) -> Self {
        m::exp2(self)
    }
    #[inline]
    fn log2(self) -> Self {
        m::log2(self)
    }
    #[inline]
    fn log10(self) -> Self {
        m::log10(self)
    }
}

#[cfg(test)]
mod tests {
    use crate::Real;

    /// `max`/`min` ignore NaN and order −0 below +0, whatever the argument order (f64 and
    /// double-double).
    ///
    /// Verifies: NUM-006
    #[test]
    fn max_min_order_signed_zeros_and_ignore_nan() {
        let (p, n) = (0.0_f64, -0.0_f64);
        for (a, b) in [(p, n), (n, p)] {
            assert!(Real::max(a, b).is_sign_positive());
            assert!(Real::min(a, b).is_sign_negative());
        }
        assert!(Real::max(n, n).is_sign_negative());
        assert!(Real::min(p, p).is_sign_positive());
        assert_eq!(Real::max(f64::NAN, 1.0), 1.0);
        assert_eq!(Real::max(1.0, f64::NAN), 1.0);
        assert_eq!(Real::min(f64::NAN, -1.0), -1.0);
        assert_eq!(Real::min(-1.0, f64::NAN), -1.0);
        assert!(Real::max(f64::NAN, f64::NAN).is_nan());
        assert_eq!(Real::max(-1.0, 2.0), 2.0);
        assert_eq!(Real::min(-1.0, 2.0), -1.0);
        // The double-double backend orders a leading signed zero the same way.
        let (dp, dn) = (crate::DoubleDouble::ZERO, -crate::DoubleDouble::ZERO);
        for (a, b) in [(dp, dn), (dn, dp)] {
            assert!(a.max(b).hi().is_sign_positive());
            assert!(a.min(b).hi().is_sign_negative());
        }
    }
}
