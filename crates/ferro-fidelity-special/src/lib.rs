// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Special functions with stated, tested error bounds, in `f64` and double-double (layer L1,
//! ADR-0008, DEP-008).
//!
//! This release holds Carlson's symmetric elliptic integrals of real arguments (NUM-007):
//! [`rf`] = R_F(x, y, z), [`rc`] = R_C(x, y), [`rd`] = R_D(x, y, z) and [`rj`] = R_J(x, y, z, p)
//! (DLMF 19.16.1, 19.2.17, 19.16.5, 19.16.2), by the duplication algorithms of Carlson 1995
//! (arXiv:math/9409227). Legendre's integrals, erf, Φ and Γ follow in later releases.
//!
//! **One trait, two precisions (API-002).** Every function is a method of the sealed trait
//! [`Special`], implemented for `f64` and [`DoubleDouble`], and a free generic function that calls
//! it, so `rf(x, y, z)` works for either type. The algorithms are crate-private functions generic
//! over [`Real`] and run in double-double; **every `f64` result is the double-double result
//! rounded once to nearest** (ADR-0008 option C1), so the f64 bound of 1 ulp follows from the
//! double-double bound.
//!
//! **Bounds** are pre-registered engineering targets (`tests/vectors/special-functions.toml`,
//! `kind = "defined"`): Carlson 1995 bounds the truncation error for real variables but assumes
//! roundoff negligible, which double-double arithmetic at `r = u²/16` is not, so no published
//! bound covers the rounding. `u = 2⁻⁵³`, so `u² = 2⁻¹⁰⁶`.
//!
//! | Function | Double-double, relative | f64 | Domain of the bound |
//! |---|---|---|---|
//! | [`rf`] | 256 u² | 1 ulp | x, y, z ∈ {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰], at most one zero |
//! | [`rc`] | 256 u² | 1 ulp | x ∈ {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰], y ∈ [2⁻¹⁰⁰, 2¹⁰⁰] |
//! | [`rd`] | 512 u² | 1 ulp | x, y ∈ {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰] with at most one zero, z ∈ [2⁻¹⁰⁰, 2¹⁰⁰] |
//! | [`rj`] | 512 u² | 1 ulp | x, y, z ∈ {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰] with at most one zero, p ∈ [2⁻¹⁰⁰, 2¹⁰⁰] |
//!
//! Outside these domains, but inside the mathematical domain (non-negative arguments, the integral
//! convergent), a result carries **no stated bound**; NaN and infinity behaviour stays as
//! documented. **Special values:** a NaN or negative argument gives NaN (Cauchy principal values
//! are out of scope, ADR-0008); a divergent integral (for example R_F with two zero arguments)
//! gives `+∞`; an infinite argument otherwise gives `+0`; an infinite argument together with a
//! divergence gives NaN. Nothing panics.
//!
//! The crate is `no_std` with the same `std` and `libm` features as `ferro-fidelity-real`, neither
//! of which changes a result, and builds for wasm32 (DEP-003, DEP-008).
//!
//! ```
//! use ferro_fidelity_special::{DoubleDouble, Real, rc};
//!
//! // R_C(0, 1/4) = π (Carlson 1995, Section 3), in either precision.
//! let f: f64 = rc(0.0, 0.25);
//! assert!((f - core::f64::consts::PI).abs() <= f64::EPSILON * 4.0);
//! let dd = rc(DoubleDouble::ZERO, DoubleDouble::from_f64(0.25));
//! assert!((dd - DoubleDouble::PI).abs().to_f64() <= 1e-30);
//! ```

#![no_std]
#![allow(
    clippy::doc_markdown,
    reason = "the mathematical names R_F, R_C, R_D, R_J, A_m, e_m are notation, not code"
)]

#[cfg(feature = "std")]
extern crate std;

mod carlson;

pub use ferro_fidelity_real::{DoubleDouble, Real};

mod sealed {
    /// Prevents implementations of [`super::Special`] outside this crate, so that methods can be
    /// added to it without a breaking change.
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for super::DoubleDouble {}
}

/// The special functions of this crate for one scalar type (`f64` or [`DoubleDouble`]).
///
/// Sealed: implemented only for `f64` and [`DoubleDouble`]. Each `f64` method returns the
/// [`DoubleDouble`] result rounded once to nearest (API-002). The free functions [`rf`], [`rc`],
/// [`rd`] and [`rj`] call these methods; their documentation states each bound and domain.
pub trait Special: Real + sealed::Sealed {
    /// Carlson's R_F(x, y, z); see [`rf`].
    #[must_use]
    fn carlson_rf(x: Self, y: Self, z: Self) -> Self;
    /// Carlson's R_C(x, y); see [`rc`].
    #[must_use]
    fn carlson_rc(x: Self, y: Self) -> Self;
    /// Carlson's R_D(x, y, z); see [`rd`].
    #[must_use]
    fn carlson_rd(x: Self, y: Self, z: Self) -> Self;
    /// Carlson's R_J(x, y, z, p); see [`rj`].
    #[must_use]
    fn carlson_rj(x: Self, y: Self, z: Self, p: Self) -> Self;
}

impl Special for DoubleDouble {
    fn carlson_rf(x: Self, y: Self, z: Self) -> Self {
        carlson::rf(x, y, z)
    }
    fn carlson_rc(x: Self, y: Self) -> Self {
        carlson::rc(x, y)
    }
    fn carlson_rd(x: Self, y: Self, z: Self) -> Self {
        carlson::rd(x, y, z)
    }
    fn carlson_rj(x: Self, y: Self, z: Self, p: Self) -> Self {
        carlson::rj(x, y, z, p)
    }
}

/// The exact double-double value of a binary64 argument.
fn dd(x: f64) -> DoubleDouble {
    DoubleDouble::from_f64(x)
}

impl Special for f64 {
    fn carlson_rf(x: Self, y: Self, z: Self) -> Self {
        carlson::rf(dd(x), dd(y), dd(z)).to_f64()
    }
    fn carlson_rc(x: Self, y: Self) -> Self {
        carlson::rc(dd(x), dd(y)).to_f64()
    }
    fn carlson_rd(x: Self, y: Self, z: Self) -> Self {
        carlson::rd(dd(x), dd(y), dd(z)).to_f64()
    }
    fn carlson_rj(x: Self, y: Self, z: Self, p: Self) -> Self {
        carlson::rj(dd(x), dd(y), dd(z), dd(p)).to_f64()
    }
}

/// Carlson's symmetric elliptic integral of the first kind,
/// R_F(x, y, z) = ½ ∫₀^∞ [(t + x)(t + y)(t + z)]^(−1/2) dt (DLMF 19.16.1).
///
/// Algorithm: Carlson 1995, (9)–(14), truncation tolerance `r = u²/16`, in double-double.
///
/// **Bound** (engineering target, NUM-007): double-double relative error at most **256 u²**
/// (`SPECIAL-DD-RF-REL-ERR`); f64 at most **1 ulp** of the exact result, results in the normal
/// range (`SPECIAL-F64-RF-ULP`), the double-double result rounded once. **Domain** of the bound:
/// x, y, z ∈ {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰], at most one of them zero. Other non-negative arguments with at
/// most one zero give a result with **no stated bound**.
///
/// Special values: two or three zero arguments give `+∞`; an infinite argument gives `+0` (NaN
/// if two arguments are also zero); a NaN or negative argument gives NaN.
///
/// ```
/// use ferro_fidelity_special::rf;
/// // R_F(x, x, x) = x^(−1/2) (DLMF 19.20.1).
/// assert!((rf(4.0, 4.0, 4.0) - 0.5_f64).abs() <= f64::EPSILON);
/// assert_eq!(rf(0.0, 0.0, 1.0), f64::INFINITY);
/// assert!(rf(-1.0, 1.0, 1.0).is_nan());
/// ```
#[must_use]
pub fn rf<T: Special>(x: T, y: T, z: T) -> T {
    T::carlson_rf(x, y, z)
}

/// Carlson's degenerate integral R_C(x, y) = ½ ∫₀^∞ (t + x)^(−1/2) (t + y)^(−1) dt = R_F(x, y, y)
/// (DLMF 19.2.17).
///
/// Algorithm: Carlson 1995, (16)–(20), truncation tolerance `r = u²/16`, in double-double.
///
/// **Bound** (engineering target, NUM-007): double-double relative error at most **256 u²**
/// (`SPECIAL-DD-RC-REL-ERR`); f64 at most **1 ulp** of the exact result, results in the normal
/// range (`SPECIAL-F64-RC-ULP`). **Domain** of the bound: x ∈ {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰],
/// y ∈ [2⁻¹⁰⁰, 2¹⁰⁰]. Other arguments with x ≥ 0, y > 0 give a result with **no stated bound**.
/// R_C(x, x) = x^(−1/2).
///
/// Special values: `y = 0` gives `+∞`; an infinite argument gives `+0` (NaN if `y = 0`); a NaN or
/// negative argument gives NaN (the Cauchy principal value for `y < 0` is out of scope).
///
/// ```
/// use ferro_fidelity_special::rc;
/// // R_C(9/4, 2) = ln 2 (Carlson 1995, Section 3).
/// assert!((rc(9.0 / 4.0, 2.0) - core::f64::consts::LN_2).abs() <= f64::EPSILON);
/// assert_eq!(rc(1.0, 0.0), f64::INFINITY);
/// assert!(rc(1.0, -2.0).is_nan());
/// ```
#[must_use]
pub fn rc<T: Special>(x: T, y: T) -> T {
    T::carlson_rc(x, y)
}

/// Carlson's symmetric elliptic integral of the second kind,
/// R_D(x, y, z) = (3/2) ∫₀^∞ [(t + x)(t + y)]^(−1/2) (t + z)^(−3/2) dt (DLMF 19.16.5).
///
/// Algorithm: Carlson 1995, (34)–(41), truncation tolerance `r = u²/16`, in double-double.
///
/// **Bound** (engineering target, NUM-007): double-double relative error at most **512 u²**
/// (`SPECIAL-DD-RD-REL-ERR`); f64 at most **1 ulp** of the exact result, results in the normal
/// range (`SPECIAL-F64-RD-ULP`). **Domain** of the bound: x, y ∈ {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰] with at most
/// one zero, z ∈ [2⁻¹⁰⁰, 2¹⁰⁰]. Other arguments with x, y ≥ 0 (at most one zero) and z > 0 give a
/// result with **no stated bound**.
///
/// Special values: `z = 0` or `x = y = 0` gives `+∞`; an infinite argument gives `+0` (NaN if the
/// integral also diverges); a NaN or negative argument gives NaN.
///
/// ```
/// use ferro_fidelity_special::rd;
/// // R_D(x, x, x) = x^(−3/2) (DLMF 19.20.18).
/// assert!((rd(4.0, 4.0, 4.0) - 0.125_f64).abs() <= f64::EPSILON);
/// assert_eq!(rd(1.0, 1.0, 0.0), f64::INFINITY);
/// ```
#[must_use]
pub fn rd<T: Special>(x: T, y: T, z: T) -> T {
    T::carlson_rd(x, y, z)
}

/// Carlson's symmetric elliptic integral of the third kind,
/// R_J(x, y, z, p) = (3/2) ∫₀^∞ [(t + x)(t + y)(t + z)]^(−1/2) (t + p)^(−1) dt (DLMF 19.16.2).
///
/// Algorithm: Carlson 1995, (24)–(32), truncation tolerance `r = u²/16`, in double-double, with
/// the argument `1 + e_m` of the R_C terms formed as `2√p_m (p_m + λ_m)/d_m` (positive terms; never
/// `1 + e_m` by addition, which cancels as `e_m → −1`).
///
/// **Bound** (engineering target, NUM-007): double-double relative error at most **512 u²**
/// (`SPECIAL-DD-RJ-REL-ERR`); f64 at most **1 ulp** of the exact result, results in the normal
/// range (`SPECIAL-F64-RJ-ULP`). **Domain** of the bound: x, y, z ∈ {0} ∪ [2⁻¹⁰⁰, 2¹⁰⁰] with at
/// most one zero, p ∈ [2⁻¹⁰⁰, 2¹⁰⁰]. Other arguments with x, y, z ≥ 0 (at most one zero) and
/// p > 0 give a result with **no stated bound**.
///
/// Special values: `p = 0` or two zeros among x, y, z give `+∞`; an infinite argument gives `+0`
/// (NaN if the integral also diverges); a NaN or negative argument gives NaN (the Cauchy
/// principal value for `p < 0` is out of scope).
///
/// ```
/// use ferro_fidelity_special::{rd, rj};
/// // R_J(x, y, z, z) = R_D(x, y, z) (Carlson 1995, (4)).
/// let (a, b) = (rj(2.0, 3.0, 4.0, 4.0), rd(2.0, 3.0, 4.0));
/// assert!((a - b).abs() <= f64::EPSILON * b);
/// assert!(rj(1.0, 1.0, 1.0, -1.0).is_nan());
/// ```
#[must_use]
pub fn rj<T: Special>(x: T, y: T, z: T, p: T) -> T {
    T::carlson_rj(x, y, z, p)
}
