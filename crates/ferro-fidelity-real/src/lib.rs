// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The crate-owned scalar trait [`Real`] and its backends (ADR-0002, NUM-003, DEP-007, NUM-002).
//!
//! * `f64`: IEEE binary64. The basic operations (+, −, ×, ÷) are the hardware operations, so
//!   generic code monomorphised at `f64` runs them as a non-generic `f64` implementation would
//!   (NUM-003 "zero-cost f64"); `sqrt`, `mul_add` and every elementary function come from the
//!   pure-Rust `libm` crate pinned to an exact version, under every feature set, so their results
//!   are bit-identical across supported targets (ADR-0008 option B2, NUM-004, NUM-006; see
//!   [`f64_math`]).
//! * [`DoubleDouble`]: an unevaluated sum `hi + lo` of two binary64 numbers (≈ 106-bit
//!   significand), built on FMA error-free transformations. Addition, multiplication, division and
//!   square root follow the algorithms whose relative error bounds are proved in Joldes, Muller &
//!   Popescu 2017 (ACM TOMS 44(2), 15res) and Lefèvre et al. 2023 (ACM TOMS 49(1)); the bounds are
//!   the oracles of the NUM-002 property tests (`tests/vectors/real-backends.toml`).
//! * `f128` (feature `f128`, nightly toolchains only): IEEE binary128. On a stable compiler the
//!   feature compiles to nothing ([`F128_AVAILABLE`] is `false`).
//!
//! Precision is a type parameter resolved by monomorphisation, never a runtime switch, and nothing
//! uses x87 80-bit arithmetic (NUM-003).
//!
//! [`Neumaier`] is a compensated accumulator generic over [`Real`].
//!
//! The crate is `no_std` and builds for wasm32. Its features do not change any result: `std`
//! (default) only links the standard library and gates no item today, `libm` is kept empty so
//! that the `--no-default-features --features libm` builds keep working (the `libm` crate is
//! always a dependency), and `f128` adds the nightly backend.
//!
//! ```
//! use ferro_fidelity_real::{DoubleDouble, Real};
//!
//! /// One generic function, two monomorphised backends.
//! fn third<R: Real>() -> R {
//!     R::ONE / R::from_f64(3.0)
//! }
//! let f: f64 = third();
//! let dd: DoubleDouble = third();
//! // The double-double keeps the binary64 rounding error of 1/3 in its low word.
//! assert_eq!(dd.hi(), f);
//! assert!((dd * DoubleDouble::from_f64(3.0) - DoubleDouble::ONE).abs().to_f64() < 1e-31);
//! ```

#![no_std]
#![cfg_attr(all(feature = "f128", ff_nightly), feature(f128))]

#[cfg(feature = "std")]
extern crate std;

mod compensated;
mod dd;
mod dd_math;
pub mod eft;
#[cfg(all(feature = "f128", ff_nightly))]
mod f128_impl;
mod f64_impl;
pub mod f64_math;

pub use compensated::Neumaier;
pub use dd::{DoubleDouble, FRAC_PI_2_3};

use core::cmp::Ordering;
use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// True when this build contains the nightly-only `f128` backend (feature `f128` on a nightly
/// compiler).
pub const F128_AVAILABLE: bool = cfg!(all(feature = "f128", ff_nightly));

/// A real scalar backend.
///
/// Arithmetic is the usual operator set. Elementary functions follow the `f64` method names. For
/// [`DoubleDouble`] each documented operation has a relative error bound in units of
/// `u² = 2⁻¹⁰⁶` (see the type's documentation); for `f64` the basic operations, `sqrt` and
/// `mul_add` are correctly rounded and the elementary functions are those of the pinned `libm`
/// crate, with the ulp bounds stated in [`f64_math`].
///
/// An implementation may carry more than a value: the dual-number backend `Dual<R, N>` of
/// `ferro-fidelity-dual` (ADR-0013) carries derivative components besides a value of a base
/// backend `R`. Operations that leave `Real` (`to_f64`, `to_parts`, the comparisons, `total_cmp`
/// and the `is_*` predicates) see the value only, and the stated bounds of a backend apply to its
/// value (ADR-0002, amendment of 2026-12-13). No method is added for it and no existing backend
/// changes.
pub trait Real:
    Copy
    + Debug
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// Short backend name for reports (`"f64"`, `"double-double"`, `"f128"`).
    const NAME: &'static str;
    /// 0.
    const ZERO: Self;
    /// 1.
    const ONE: Self;
    /// 2.
    const TWO: Self;
    /// ½.
    const HALF: Self;
    /// π, correctly rounded to the backend's precision.
    const PI: Self;
    /// 2π.
    const TAU: Self;
    /// π/2.
    const FRAC_PI_2: Self;
    /// ln 2.
    const LN_2: Self;
    /// The backend's machine epsilon (`2⁻⁵²` for f64, `2⁻¹⁰⁴` for double-double).
    const EPSILON: Self;

    /// The nearest value of this backend to `x` (exact for every backend at least as precise as f64).
    fn from_f64(x: f64) -> Self;
    /// The value `hi + lo` (exact for double-double and wider, rounded once for f64).
    fn from_parts(hi: f64, lo: f64) -> Self;
    /// Exact conversion of an integer.
    fn from_i32(n: i32) -> Self;
    /// The nearest `f64`.
    fn to_f64(self) -> f64;
    /// A leading/trailing binary64 pair whose exact sum approximates `self` (`(x, 0)` for f64).
    fn to_parts(self) -> (f64, f64);

    /// `self · a + b` (one rounding for f64; for double-double the product and sum each carry
    /// their own bound).
    #[must_use]
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// Multiply by a binary64 number (cheaper than a full product for double-double).
    #[must_use]
    fn scale(self, k: f64) -> Self;
    /// Square root.
    #[must_use]
    fn sqrt(self) -> Self;
    /// `√(self² + other²)` without undue overflow or underflow.
    #[must_use]
    fn hypot(self, other: Self) -> Self;
    /// `1/self`.
    #[must_use]
    fn recip(self) -> Self;
    /// Absolute value.
    #[must_use]
    fn abs(self) -> Self;
    /// The larger of two values, NaN-ignoring like `f64::max` (one NaN argument returns the
    /// other; two return NaN). For f64 and double-double, +0 is larger than −0 (the ordering of
    /// zeros of IEEE 754-2019 `maximum`), so the result is the same on every target (NUM-006).
    #[must_use]
    fn max(self, other: Self) -> Self;
    /// The smaller of two values, NaN-ignoring like `f64::min`. For f64 and double-double, −0 is
    /// smaller than +0 (IEEE 754-2019 `minimum`).
    #[must_use]
    fn min(self, other: Self) -> Self;
    /// True unless NaN or infinite.
    fn is_finite(self) -> bool;
    /// True for NaN.
    fn is_nan(self) -> bool;
    /// IEEE 754 `totalOrder` (on the leading word, then the trailing word).
    fn total_cmp(&self, other: &Self) -> Ordering;
    /// Largest integer ≤ `self`.
    #[must_use]
    fn floor(self) -> Self;
    /// Nearest integer, ties away from zero.
    #[must_use]
    fn round(self) -> Self;
    /// Least non-negative remainder of `self` modulo `rhs` (`rhs > 0`).
    #[must_use]
    fn rem_euclid(self, rhs: Self) -> Self;
    /// Integer power by repeated squaring.
    #[must_use]
    fn powi(self, n: i32) -> Self;

    /// Sine.
    #[must_use]
    fn sin(self) -> Self;
    /// Cosine.
    #[must_use]
    fn cos(self) -> Self;
    /// `(sin, cos)`.
    fn sin_cos(self) -> (Self, Self);
    /// Four-quadrant arc tangent of `self / x`.
    #[must_use]
    fn atan2(self, x: Self) -> Self;
    /// Arc cosine.
    #[must_use]
    fn acos(self) -> Self;
    /// Arc sine.
    #[must_use]
    fn asin(self) -> Self;
    /// Exponential.
    #[must_use]
    fn exp(self) -> Self;
    /// `exp(self) − 1`, accurate for small arguments.
    #[must_use]
    fn exp_m1(self) -> Self;
    /// Natural logarithm.
    #[must_use]
    fn ln(self) -> Self;
    /// `ln(1 + self)`, accurate for small arguments.
    #[must_use]
    fn ln_1p(self) -> Self;
    /// `self^y` for `self > 0`.
    #[must_use]
    fn powf(self, y: Self) -> Self;

    /// Tangent.
    ///
    /// Special values: `tan(±0) = ±0`; NaN for NaN and ±∞.
    ///
    /// Bounds (engineering targets, `tests/vectors/elementary-functions.toml`): f64 within 1 ulp
    /// on all finite `x` (`REAL-F64-TAN-ULP`); double-double absolute error within
    /// `256 u² · (1 + tan² x)` on `|x| ≤ 10⁴` (`REAL-DD-TAN-NORM-ERR`; `sin/cos` from one
    /// three-word `π/2` reduction). Outside `|x| ≤ 10⁴` the double-double result is that of the
    /// same algorithm with **no stated bound** (no large-argument reduction).
    #[must_use]
    fn tan(self) -> Self;
    /// Arc tangent, in `[−π/2, π/2]`.
    ///
    /// Special values: `atan(±0) = ±0`, `atan(±∞) = ±π/2`, NaN for NaN.
    ///
    /// Bounds: f64 within 2 ulp on all finite `x` (`REAL-F64-ATAN-ULP`); double-double relative
    /// error within 256 u² for `x = 0` or `2⁻⁹⁰⁰ ≤ |x|` (`REAL-DD-ATAN-REL-ERR`). Above `2⁵⁰⁰`
    /// the double-double `atan` scales both arguments of its `atan2` by `2⁻⁶⁰⁰` (exact, so the
    /// angle is unchanged) to keep the norm from overflowing; this choice is not in ADR-0008's
    /// text and is covered by the same bound, which the property test samples up to max finite.
    #[must_use]
    fn atan(self) -> Self;

    /// Hyperbolic sine.
    ///
    /// Special values: `sinh(±0) = ±0`, `sinh(±∞) = ±∞`, NaN for NaN; overflows to ±∞.
    ///
    /// Bounds: f64 within 2 ulp on `|x| ≤ 709` (`REAL-F64-SINH-ULP`); double-double relative
    /// error within 256 u² on `2⁻⁹⁰⁰ ≤ |x| ≤ 600` (`REAL-DD-SINH-REL-ERR`). Outside that domain
    /// the double-double result has **no stated bound**; above `|x| = 700` it is `±e^|x|/2`,
    /// formed as `(e^(|x|/2)/2)·e^(|x|/2)`, and `±∞` once that overflows.
    #[must_use]
    fn sinh(self) -> Self;
    /// Hyperbolic cosine.
    ///
    /// Special values: `cosh(±0) = 1`, `cosh(±∞) = +∞`, NaN for NaN; overflows to +∞.
    ///
    /// Bounds: f64 within 2 ulp on `|x| ≤ 709` (`REAL-F64-COSH-ULP`); double-double relative
    /// error within 256 u² on `|x| ≤ 600` (`REAL-DD-COSH-REL-ERR`). Outside that domain the
    /// double-double result has **no stated bound**; above `|x| = 700` it is `e^|x|/2`, formed as
    /// `(e^(|x|/2)/2)·e^(|x|/2)`, and `+∞` once that overflows.
    #[must_use]
    fn cosh(self) -> Self;
    /// Hyperbolic tangent.
    ///
    /// Special values: `tanh(±0) = ±0`, `tanh(±∞) = ±1`, NaN for NaN.
    ///
    /// Bounds: f64 within 2 ulp on all finite `x` (`REAL-F64-TANH-ULP`); double-double relative
    /// error within 256 u² for `x = 0` or `2⁻⁹⁰⁰ ≤ |x|` (`REAL-DD-TANH-REL-ERR`). Above `|x| = 40`
    /// the double-double result is exactly `±1` (the true value differs from it by less than
    /// `2⁻¹¹⁴` relative); this saturation is not in ADR-0008's text and is covered by the same
    /// bound.
    #[must_use]
    fn tanh(self) -> Self;
    /// Inverse hyperbolic sine.
    ///
    /// Special values: `asinh(±0) = ±0`, `asinh(±∞) = ±∞`, NaN for NaN.
    ///
    /// Bounds: f64 within 2 ulp on all finite `x` (`REAL-F64-ASINH-ULP`); double-double relative
    /// error within 256 u² on `2⁻⁹⁰⁰ ≤ |x| ≤ 2¹⁰⁰⁰` (`REAL-DD-ASINH-REL-ERR`).
    #[must_use]
    fn asinh(self) -> Self;
    /// Inverse hyperbolic cosine.
    ///
    /// Special values: `acosh(1) = +0`, `acosh(+∞) = +∞`; NaN for `x < 1` (domain error) and NaN.
    ///
    /// Bounds: f64 within 2 ulp on `[1, max finite]` (`REAL-F64-ACOSH-ULP`); double-double
    /// relative error within 256 u² on `1 ≤ x ≤ 2¹⁰⁰⁰` (`REAL-DD-ACOSH-REL-ERR`).
    #[must_use]
    fn acosh(self) -> Self;
    /// Inverse hyperbolic tangent.
    ///
    /// Special values: `atanh(±0) = ±0`, `atanh(±1) = ±∞`; NaN for `|x| > 1` (domain error) and
    /// NaN.
    ///
    /// Bounds: f64 within 2 ulp on `(−1, 1)` (`REAL-F64-ATANH-ULP`); double-double relative error
    /// within 256 u² on `2⁻⁹⁰⁰ ≤ |x|`, `1 − |x| ≥ 2⁻¹⁰⁰` (`REAL-DD-ATANH-REL-ERR`).
    #[must_use]
    fn atanh(self) -> Self;

    /// Cube root (real, odd: `cbrt(−x) = −cbrt(x)`).
    ///
    /// Special values: `cbrt(±0) = ±0`, `cbrt(±∞) = ±∞`, NaN for NaN.
    ///
    /// Bounds: f64 within 1 ulp on all finite `x` (`REAL-F64-CBRT-ULP`); double-double relative
    /// error within 64 u² on `2⁻⁹⁰⁰ ≤ |x| ≤ 2¹⁰⁰⁰` (`REAL-DD-CBRT-REL-ERR`).
    #[must_use]
    fn cbrt(self) -> Self;
    /// `2^self`.
    ///
    /// Special values: `exp2(±0) = 1`, `exp2(+∞) = +∞`, `exp2(−∞) = +0`, NaN for NaN; overflows
    /// to `+∞` and underflows to `+0`.
    ///
    /// Bounds: f64 within 1 ulp on `[−1022, 1023.9]` (`REAL-F64-EXP2-ULP`); double-double
    /// relative error within 256 u² on `−900 ≤ x ≤ 1023` (`REAL-DD-EXP2-REL-ERR`; below −900 the
    /// result's trailing word approaches the subnormal range and holds fewer bits).
    #[must_use]
    fn exp2(self) -> Self;
    /// Base-2 logarithm.
    ///
    /// Special values: `log2(±0) = −∞`, `log2(+∞) = +∞`, `log2(1) = +0`, exact integers at
    /// powers of two; NaN for `x < 0` (domain error) and NaN.
    ///
    /// Bounds: f64 within 2 ulp on normal positive `x` (`REAL-F64-LOG2-ULP`); double-double
    /// relative error within 256 u² for `x = m·2ᵏ`, `k ∈ [−900, 1000]`, including `x = 1 + d`
    /// with `|d| ∈ [2⁻⁶⁰, 0.1]` (`REAL-DD-LOG2-REL-ERR`).
    #[must_use]
    fn log2(self) -> Self;
    /// Base-10 logarithm.
    ///
    /// Special values: `log10(±0) = −∞`, `log10(+∞) = +∞`, `log10(1) = +0`; NaN for `x < 0`
    /// (domain error) and NaN.
    ///
    /// Bounds: f64 within 2 ulp on normal positive `x` (`REAL-F64-LOG10-ULP`); double-double
    /// relative error within 256 u² on the domain of `log2` (`REAL-DD-LOG10-REL-ERR`).
    #[must_use]
    fn log10(self) -> Self;
}
