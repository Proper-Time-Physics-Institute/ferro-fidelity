// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! binary64 functions beyond `+ − × ÷`, every one taken from the pure-Rust `libm` crate (rust-lang,
//! MIT), pinned to an exact version in the workspace `Cargo.toml`, under every feature set
//! (ADR-0008 option B2, NUM-004). Nothing here calls the platform's libm or an inherent `f64`
//! method that rounds, so the same inputs give the same bits on every supported target (NUM-006:
//! IEEE binary64 without excess precision; 32-bit x86 without SSE2 is not supported).
//!
//! `sqrt` and `fma` are correctly rounded (IEEE 754 §5.4.1), so their results are the same as the
//! inherent `f64` methods'; `libm` maps them to the hardware instruction where one exists. A
//! change of the pinned `libm` version is reviewed like a golden change (NUM-004 notes).
//!
//! The error bounds of the elementary functions are the engineering targets pre-registered in
//! `tests/vectors/elementary-functions.toml` (vectors `REAL-F64-*-ULP`, 1 or 2 ulp of the exact
//! result on the domain each vector states), checked against an arbitrary-precision oracle; they
//! are not proofs.

macro_rules! unary {
    ($($(#[$m:meta])* $name:ident => $libm:ident;)*) => {$(
        $(#[$m])*
        #[inline]
        #[must_use]
        pub fn $name(x: f64) -> f64 {
            libm::$libm(x)
        }
    )*};
}

unary! {
    /// Square root (correctly rounded, IEEE 754 §5.4.1).
    sqrt => sqrt;
    /// Sine (within 1 ulp on all finite x, vector `REAL-F64-SIN-ULP`).
    sin => sin;
    /// Cosine (within 1 ulp on all finite x, vector `REAL-F64-COS-ULP`).
    cos => cos;
    /// Arc cosine (within 2 ulp on [−1, 1], vector `REAL-F64-ACOS-ULP`).
    acos => acos;
    /// Arc sine (within 2 ulp on [−1, 1], vector `REAL-F64-ASIN-ULP`).
    asin => asin;
    /// Exponential (within 1 ulp on [−708, 709.7], vector `REAL-F64-EXP-ULP`).
    exp => exp;
    /// `exp(x) − 1` (within 2 ulp on [−40, 709.7], vector `REAL-F64-EXPM1-ULP`).
    exp_m1 => expm1;
    /// Natural logarithm (within 1 ulp on normal positive x, vector `REAL-F64-LN-ULP`).
    ln => log;
    /// `ln(1 + x)` (within 1 ulp on (−1, 2¹⁰⁰⁰], vector `REAL-F64-LN1P-ULP`).
    ln_1p => log1p;
    /// Tangent (within 1 ulp on all finite x, vector `REAL-F64-TAN-ULP`).
    tan => tan;
    /// Arc tangent (within 2 ulp on all finite x, vector `REAL-F64-ATAN-ULP`).
    atan => atan;
    /// Hyperbolic sine (within 2 ulp on |x| ≤ 709, vector `REAL-F64-SINH-ULP`).
    sinh => sinh;
    /// Hyperbolic cosine (within 2 ulp on |x| ≤ 709, vector `REAL-F64-COSH-ULP`).
    cosh => cosh;
    /// Hyperbolic tangent (within 2 ulp on all finite x, vector `REAL-F64-TANH-ULP`).
    tanh => tanh;
    /// Inverse hyperbolic sine (within 2 ulp on all finite x, vector `REAL-F64-ASINH-ULP`).
    asinh => asinh;
    /// Inverse hyperbolic cosine (within 2 ulp on [1, max finite], vector `REAL-F64-ACOSH-ULP`).
    acosh => acosh;
    /// Inverse hyperbolic tangent (within 2 ulp on (−1, 1), vector `REAL-F64-ATANH-ULP`).
    atanh => atanh;
    /// Cube root (within 1 ulp on all finite x, vector `REAL-F64-CBRT-ULP`).
    cbrt => cbrt;
    /// `2^x` (within 1 ulp on [−1022, 1023.9], vector `REAL-F64-EXP2-ULP`).
    exp2 => exp2;
    /// Base-2 logarithm (within 2 ulp on normal positive x, vector `REAL-F64-LOG2-ULP`).
    log2 => log2;
    /// Base-10 logarithm (within 2 ulp on normal positive x, vector `REAL-F64-LOG10-ULP`).
    log10 => log10;
    /// Largest integer ≤ x (exact).
    floor => floor;
    /// Nearest integer, ties away from zero (exact).
    round => round;
}

/// Fused multiply-add `a·b + c` with a single rounding (IEEE 754 §5.4.1).
#[inline]
#[must_use]
pub fn fma(a: f64, b: f64, c: f64) -> f64 {
    libm::fma(a, b, c)
}

/// Four-quadrant arc tangent of `y/x` (within 2 ulp on finite `(y, x)` not both zero, vector
/// `REAL-F64-ATAN2-ULP`).
#[inline]
#[must_use]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

/// `√(x² + y²)` without undue overflow (within 2 ulp where the result does not overflow, vector
/// `REAL-F64-HYPOT-ULP`).
#[inline]
#[must_use]
pub fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

/// `x^y` (within 1 ulp for x in [2⁻²⁰, 2²⁰], y in [−50, 50], vector `REAL-F64-POWF-ULP`).
#[inline]
#[must_use]
pub fn powf(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

/// `x · 2^n` (exact barring overflow and underflow; a subnormal result is rounded once).
#[inline]
#[must_use]
pub fn ldexp(x: f64, n: i32) -> f64 {
    libm::ldexp(x, n)
}

/// Remainder of `x / y` with the sign of `x`, as C `fmod` (exact: the result is representable).
#[inline]
#[must_use]
pub fn fmod(x: f64, y: f64) -> f64 {
    libm::fmod(x, y)
}
