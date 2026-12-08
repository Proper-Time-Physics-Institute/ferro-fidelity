// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The test-only counting backend of the -OPS rows (ADR-0011 Evidence, `-OPS`): f64 with every
//! `+`, `−`, `×`, `÷` and `√` counted (multiplications by a power of two included, as the
//! calibration model counts them; `mul_add` counts two, `scale`, `recip` and `hypot` one;
//! comparisons, `|x|`, negation and conversions are free; the elementary functions, unused by the
//! solver, are delegated uncounted). It returns the f64 results bit for bit.

use core::cell::Cell;
use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use ferro_fidelity_lsq::Real;

thread_local! {
    static OPS: Cell<u64> = const { Cell::new(0) };
}

/// Count `k` operations.
fn count(k: u64) {
    OPS.with(|c| c.set(c.get() + k));
}

/// Reset the counter and return its previous value.
pub fn take() -> u64 {
    OPS.with(|c| c.replace(0))
}

/// An f64 that counts its operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd)]
pub struct Counted(pub f64);

macro_rules! binop {
    ($tr:ident, $f:ident, $tra:ident, $fa:ident, $op:tt) => {
        impl $tr for Counted {
            type Output = Self;
            fn $f(self, o: Self) -> Self {
                count(1);
                Self(self.0 $op o.0)
            }
        }
        impl $tra for Counted {
            fn $fa(&mut self, o: Self) {
                *self = $tr::$f(*self, o);
            }
        }
    };
}
binop!(Add, add, AddAssign, add_assign, +);
binop!(Sub, sub, SubAssign, sub_assign, -);
binop!(Mul, mul, MulAssign, mul_assign, *);
binop!(Div, div, DivAssign, div_assign, /);

impl Neg for Counted {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

/// Uncounted delegation of a unary function (not used by the solver).
macro_rules! unary {
    ($($f:ident),*) => {
        $(fn $f(self) -> Self { Self(Real::$f(self.0)) })*
    };
}

impl Real for Counted {
    const NAME: &'static str = "counted f64";
    const ZERO: Self = Self(<f64 as Real>::ZERO);
    const ONE: Self = Self(<f64 as Real>::ONE);
    const TWO: Self = Self(<f64 as Real>::TWO);
    const HALF: Self = Self(<f64 as Real>::HALF);
    const PI: Self = Self(<f64 as Real>::PI);
    const TAU: Self = Self(<f64 as Real>::TAU);
    const FRAC_PI_2: Self = Self(<f64 as Real>::FRAC_PI_2);
    const LN_2: Self = Self(<f64 as Real>::LN_2);
    const EPSILON: Self = Self(<f64 as Real>::EPSILON);

    fn from_f64(x: f64) -> Self {
        Self(x)
    }
    fn from_parts(hi: f64, lo: f64) -> Self {
        Self(<f64 as Real>::from_parts(hi, lo))
    }
    fn from_i32(n: i32) -> Self {
        Self(f64::from(n))
    }
    fn to_f64(self) -> f64 {
        self.0
    }
    fn to_parts(self) -> (f64, f64) {
        Real::to_parts(self.0)
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        count(2);
        Self(Real::mul_add(self.0, a.0, b.0))
    }
    fn scale(self, k: f64) -> Self {
        count(1);
        Self(self.0 * k)
    }
    fn sqrt(self) -> Self {
        count(1);
        Self(Real::sqrt(self.0))
    }
    fn hypot(self, other: Self) -> Self {
        count(1);
        Self(Real::hypot(self.0, other.0))
    }
    fn recip(self) -> Self {
        count(1);
        Self(Real::recip(self.0))
    }
    fn abs(self) -> Self {
        Self(Real::abs(self.0))
    }
    fn max(self, other: Self) -> Self {
        Self(Real::max(self.0, other.0))
    }
    fn min(self, other: Self) -> Self {
        Self(Real::min(self.0, other.0))
    }
    fn is_finite(self) -> bool {
        Real::is_finite(self.0)
    }
    fn is_nan(self) -> bool {
        Real::is_nan(self.0)
    }
    fn total_cmp(&self, other: &Self) -> Ordering {
        Real::total_cmp(&self.0, &other.0)
    }
    fn rem_euclid(self, rhs: Self) -> Self {
        Self(Real::rem_euclid(self.0, rhs.0))
    }
    fn powi(self, n: i32) -> Self {
        Self(Real::powi(self.0, n))
    }
    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = Real::sin_cos(self.0);
        (Self(s), Self(c))
    }
    fn atan2(self, x: Self) -> Self {
        Self(Real::atan2(self.0, x.0))
    }
    fn powf(self, y: Self) -> Self {
        Self(Real::powf(self.0, y.0))
    }
    unary!(
        floor, round, sin, cos, acos, asin, exp, exp_m1, ln, ln_1p, tan, atan, sinh, cosh, tanh,
        asinh, acosh, atanh, cbrt, exp2, log2, log10
    );
}
