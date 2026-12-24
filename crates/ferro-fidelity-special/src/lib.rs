// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Special functions with stated, tested error bounds, in `f64` and double-double (layer L1,
//! ADR-0008, DEP-008).
//!
//! This release holds Carlson's symmetric elliptic integrals of real arguments (NUM-007):
//! [`rf`] = R_F(x, y, z), [`rc`] = R_C(x, y), [`rd`] = R_D(x, y, z) and [`rj`] = R_J(x, y, z, p)
//! (DLMF 19.16.1, 19.2.17, 19.16.5, 19.16.2), by the duplication algorithms of Carlson 1995
//! (arXiv:math/9409227); and Legendre's elliptic integrals built on them (NUM-008):
//! [`ellipk`] = K(k), [`ellipe`] = E(k), [`ellipf`] = F(φ, k), [`ellipeinc`] = E(φ, k) and
//! [`ellippi`] = Π(φ, α², k), with modulus `k` and characteristic `α²` as in DLMF 19.2(ii)
//! (DLMF 19.25.1, 19.25.2, 19.25.5, 19.25.9, 19.25.14; ADR-0008); and the error functions and
//! the normal distribution (NUM-009, NUM-010): [`erf`], [`erfc`] (DLMF 7.2.1, 7.2.2; series
//! DLMF 7.6.2 and continued fraction DLMF 7.9.2), [`norm_cdf`] = Φ(x) = ½ erfc(−x/√2) and
//! [`norm_inv`] = Φ⁻¹(p) by Newton's method; and the gamma function (NUM-011): [`ln_gamma`] =
//! ln |Γ(x)|, [`ln_gamma_signed`] = (ln |Γ(x)|, sign of Γ(x)) and [`gamma`] = Γ(x) (DLMF 5.2.1; series
//! DLMF 5.7.3, recurrence DLMF 5.5.1, Stirling series DLMF 5.11.1, reflection DLMF 5.5.3).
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
//! | [`ellipk`] | 512 u² | 1 ulp | k² ≤ 1 − 2⁻¹⁰⁰ |
//! | [`ellipe`] | 1024 u² | 1 ulp | k² ≤ 1 − 2⁻¹⁰⁰, and k² = 1 |
//! | [`ellipf`] | 1024 u² | 1 ulp | 0 ≤ φ ≤ π/2, k² ≤ 1 − 2⁻¹⁰⁰ |
//! | [`ellipeinc`] | 2048 u², error / F(φ, k) | 1 ulp | 0 ≤ φ ≤ π/2, k² ≤ 1 − 2⁻¹⁰⁰ |
//! | [`ellippi`] | 2048 u² (−½ ≤ α² ≤ 1 − 2⁻²⁰), 4096 u² (−1 ≤ α² < −½) | 1 ulp | 0 ≤ φ ≤ π/2, k² ≤ 1 − 2⁻¹⁰⁰ |
//! | [`erf`] | 256 u² | 1 ulp | x = 0 or \|x\| ≥ 2⁻⁹⁰⁰ |
//! | [`erfc`] | 512 u² (x ≤ 6), 8192 u² (6 < x ≤ 25) | 1 ulp | x ≤ 25 |
//! | [`norm_cdf`] | 2048 u² (x ≥ −8), 32768 u² (−35 ≤ x < −8) | 1 ulp | x ≥ −35 |
//! | [`norm_inv`] | 4096 u², relative in x | 1 ulp | min(p, 1 − p) ≥ 2⁻⁸⁹⁰ |
//! | [`ln_gamma`] | error / max(1, \|ln \|Γ\|\|) ≤ 256 u² (x > 0), 1024 u² (x < 0) | 1 ulp of max(1, \|ln \|Γ\|\|) | 2⁻¹⁰⁰⁰ ≤ x ≤ 2¹⁰⁰⁰; −1000 ≤ x < 0, ≥ 2⁻³⁰ from an integer |
//! | [`gamma`] | relative / (1 + \|ln Γ(x)\|) ≤ 512 u² (x > 0); relative / (1 + \|ln Γ(1 − x)\|) ≤ 2048 u² (x < 0) | 1 ulp | 2⁻¹⁰⁰⁰ ≤ x ≤ 169; −150 ≤ x < 0, ≥ 2⁻³⁰ from an integer |
//!
//! (For binary64 inputs the f64 domains read |k| < 1, and |k| ≤ 1 for E(k).) Outside these
//! domains, but inside the mathematical domain (for Carlson's integrals: non-negative arguments,
//! the integral convergent; for Legendre's: any finite φ, |k| ≤ 1, α² ≤ 1), a result carries
//! **no stated bound**; NaN and infinity behaviour stays as documented. **Special values of
//! Carlson's integrals:** a NaN or negative argument gives NaN (Cauchy principal values are out of
//! scope, ADR-0008); a divergent integral (for example R_F with two zero arguments) gives `+∞`; an
//! infinite argument otherwise gives `+0`; an infinite argument together with a divergence gives
//! NaN. **Of Legendre's integrals, the error functions and the normal distribution:** see each
//! function; a NaN argument gives NaN. Nothing panics.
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

// No `extern crate std`: nothing in this crate needs the standard library, and the `std` feature
// only forwards to `ferro-fidelity-real/std`, changing no result. This alone does not hide the
// inherent `f64` math methods (the platform's libm): they belong to `std`, and `std` is in the
// crate graph whenever `ferro-fidelity-real` links it (its `std` feature, on by default), so
// `tests/num006_source_scan.rs` enforces the rule instead: every rounding method is called with
// path syntax (`Real::ln(x)`), which always means the trait method (NUM-006).

mod carlson;
mod erf;
mod gamma;
#[rustfmt::skip]
mod gamma_coeffs;
mod legendre;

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
/// [`rd`], [`rj`], [`ellipk`], [`ellipe`], [`ellipf`], [`ellipeinc`], [`ellippi`], [`erf`],
/// [`erfc`], [`norm_cdf`], [`norm_inv`], [`ln_gamma`], [`ln_gamma_signed`] and [`gamma`] call
/// these methods; their documentation states each bound and domain. (The methods of the error
/// and gamma functions are named `error_fn`, `error_fn_c`, `ln_gamma_fn`, `ln_gamma_signed_fn` and
/// `gamma_fn` so that they cannot collide with inherent `f64` methods.)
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
    /// Legendre's complete integral of the first kind K(k); see [`ellipk`].
    #[must_use]
    fn ellip_k(k: Self) -> Self;
    /// Legendre's complete integral of the second kind E(k); see [`ellipe`].
    #[must_use]
    fn ellip_e(k: Self) -> Self;
    /// Legendre's incomplete integral of the first kind F(φ, k); see [`ellipf`].
    #[must_use]
    fn ellip_f(phi: Self, k: Self) -> Self;
    /// Legendre's incomplete integral of the second kind E(φ, k); see [`ellipeinc`].
    #[must_use]
    fn ellip_einc(phi: Self, k: Self) -> Self;
    /// Legendre's incomplete integral of the third kind Π(φ, α², k); see [`ellippi`].
    #[must_use]
    fn ellip_pi(phi: Self, alpha2: Self, k: Self) -> Self;
    /// The error function erf(x); see [`erf`].
    #[must_use]
    fn error_fn(x: Self) -> Self;
    /// The complementary error function erfc(x); see [`erfc`].
    #[must_use]
    fn error_fn_c(x: Self) -> Self;
    /// The standard normal distribution function Φ(x); see [`norm_cdf`].
    #[must_use]
    fn normal_cdf(x: Self) -> Self;
    /// The inverse Φ⁻¹(p) of the standard normal distribution function; see [`norm_inv`].
    #[must_use]
    fn normal_inv(p: Self) -> Self;
    /// ln |Γ(x)|; see [`ln_gamma`].
    #[must_use]
    fn ln_gamma_fn(x: Self) -> Self;
    /// (ln |Γ(x)|, sign of Γ(x)); see [`ln_gamma_signed`].
    #[must_use]
    fn ln_gamma_signed_fn(x: Self) -> (Self, Self);
    /// The gamma function Γ(x); see [`gamma`].
    #[must_use]
    fn gamma_fn(x: Self) -> Self;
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
    fn ellip_k(k: Self) -> Self {
        legendre::ellip_k(k)
    }
    fn ellip_e(k: Self) -> Self {
        legendre::ellip_e(k)
    }
    fn ellip_f(phi: Self, k: Self) -> Self {
        legendre::ellip_f(phi, k)
    }
    fn ellip_einc(phi: Self, k: Self) -> Self {
        legendre::ellip_einc(phi, k)
    }
    fn ellip_pi(phi: Self, alpha2: Self, k: Self) -> Self {
        legendre::ellip_pi(phi, alpha2, k)
    }
    fn error_fn(x: Self) -> Self {
        erf::erf(x)
    }
    fn error_fn_c(x: Self) -> Self {
        erf::erfc(x)
    }
    fn normal_cdf(x: Self) -> Self {
        erf::norm_cdf(x)
    }
    fn normal_inv(p: Self) -> Self {
        erf::norm_inv(p)
    }
    fn ln_gamma_fn(x: Self) -> Self {
        gamma::ln_gamma(x)
    }
    fn ln_gamma_signed_fn(x: Self) -> (Self, Self) {
        gamma::ln_gamma_signed(x)
    }
    fn gamma_fn(x: Self) -> Self {
        gamma::gamma(x)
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
    fn ellip_k(k: Self) -> Self {
        legendre::ellip_k(dd(k)).to_f64()
    }
    fn ellip_e(k: Self) -> Self {
        legendre::ellip_e(dd(k)).to_f64()
    }
    fn ellip_f(phi: Self, k: Self) -> Self {
        legendre::ellip_f(dd(phi), dd(k)).to_f64()
    }
    fn ellip_einc(phi: Self, k: Self) -> Self {
        legendre::ellip_einc(dd(phi), dd(k)).to_f64()
    }
    fn ellip_pi(phi: Self, alpha2: Self, k: Self) -> Self {
        legendre::ellip_pi(dd(phi), dd(alpha2), dd(k)).to_f64()
    }
    fn error_fn(x: Self) -> Self {
        erf::erf(dd(x)).to_f64()
    }
    fn error_fn_c(x: Self) -> Self {
        erf::erfc(dd(x)).to_f64()
    }
    fn normal_cdf(x: Self) -> Self {
        erf::norm_cdf(dd(x)).to_f64()
    }
    fn normal_inv(p: Self) -> Self {
        erf::norm_inv(dd(p)).to_f64()
    }
    fn ln_gamma_fn(x: Self) -> Self {
        gamma::ln_gamma(dd(x)).to_f64()
    }
    fn ln_gamma_signed_fn(x: Self) -> (Self, Self) {
        let (v, s) = gamma::ln_gamma_signed(dd(x));
        (v.to_f64(), s.to_f64())
    }
    fn gamma_fn(x: Self) -> Self {
        gamma::gamma(dd(x)).to_f64()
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
/// result with **no stated bound**; where an argument is so small against the largest that it
/// underflows in the internal scaling and the computation reaches `+∞`, the result is NaN.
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
/// p > 0 give a result with **no stated bound**; where an argument is so small against the
/// largest that it underflows in the internal scaling and the computation reaches `+∞`, the result
/// is NaN.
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

/// Legendre's complete elliptic integral of the first kind,
/// K(k) = ∫₀^{π/2} (1 − k² sin²θ)^(−1/2) dθ (DLMF 19.2(ii)), modulus `k`.
///
/// Algorithm: K(k) = R_F(0, k′², 1) (DLMF 19.25.1) with k′² = (1 − |k|)(1 + |k|) from the exact
/// input, R_F as in [`rf`].
///
/// **Bound** (engineering target, NUM-008): double-double relative error at most **512 u²**
/// (`SPECIAL-DD-ELLIPK-REL-ERR`); f64 at most **1 ulp** of the exact result
/// (`SPECIAL-F64-ELLIPK-ULP`). **Domain** of the bound: k² ≤ 1 − 2⁻¹⁰⁰ (every binary64 |k| < 1).
/// Other k with k² < 1 give a result with **no stated bound**.
///
/// Special values: K(0) = π/2 (the double-double π/2); K(±1) = +∞; |k| > 1 (not provided) or
/// NaN gives NaN.
///
/// ```
/// use ferro_fidelity_special::ellipk;
/// // K(0) = π/2, K(1) = +∞.
/// assert_eq!(ellipk(0.0), core::f64::consts::FRAC_PI_2);
/// assert_eq!(ellipk(1.0_f64), f64::INFINITY);
/// assert!(ellipk(1.5_f64).is_nan());
/// ```
#[must_use]
pub fn ellipk<T: Special>(k: T) -> T {
    T::ellip_k(k)
}

/// Legendre's complete elliptic integral of the second kind,
/// E(k) = ∫₀^{π/2} (1 − k² sin²θ)^(1/2) dθ (DLMF 19.2(ii)), modulus `k`.
///
/// Algorithm: E(k) = k′² [R_F(0, 1, k′²) + (k²/3) R_D(0, 1, k′²)] (Carlson 1995 eq. (7) with the
/// arguments permuted; all terms non-negative, so no cancellation as k² → 1), with
/// k′² = (1 − |k|)(1 + |k|) from the exact input.
///
/// **Bound** (engineering target, NUM-008): double-double relative error at most **1024 u²**
/// (`SPECIAL-DD-ELLIPE-REL-ERR`); f64 at most **1 ulp** of the exact result
/// (`SPECIAL-F64-ELLIPE-ULP`). **Domain** of the bound: k² ≤ 1 − 2⁻¹⁰⁰, and k² = 1 (every
/// binary64 |k| ≤ 1). Other k with k² < 1 give a result with **no stated bound**.
///
/// Special values: E(0) = π/2 (the double-double π/2); E(±1) = 1; |k| > 1 (not provided) or
/// NaN gives NaN.
///
/// ```
/// use ferro_fidelity_special::ellipe;
/// assert_eq!(ellipe(0.0), core::f64::consts::FRAC_PI_2);
/// assert_eq!(ellipe(-1.0_f64), 1.0);
/// // E(k) lies between 1 and π/2.
/// let e: f64 = ellipe(0.5);
/// assert!(e > 1.0 && e < core::f64::consts::FRAC_PI_2);
/// ```
#[must_use]
pub fn ellipe<T: Special>(k: T) -> T {
    T::ellip_e(k)
}

/// Legendre's incomplete elliptic integral of the first kind,
/// F(φ, k) = ∫₀^φ (1 − k² sin²θ)^(−1/2) dθ (DLMF 19.2.4), modulus `k`.
///
/// Algorithm: F(φ, k) = sin φ · R_F(cos²φ, cos²φ + k′² sin²φ, 1) (DLMF 19.25.5 by the homogeneity
/// of R_F), the second argument formed without subtraction, k′² = (1 − |k|)(1 + |k|) from the
/// exact input; sin φ and cos φ each accurate in the relative sense (cos φ = sin(π/2 − φ) for
/// φ > π/4, with π/2 − φ formed from the three words of
/// [`ferro_fidelity_real::FRAC_PI_2_3`]).
///
/// **Bound** (engineering target, NUM-008): double-double relative error at most **1024 u²**
/// (`SPECIAL-DD-ELLIPF-REL-ERR`); f64 at most **1 ulp** of the exact result
/// (`SPECIAL-F64-ELLIPF-ULP`). **Domain** of the bound: 0 ≤ φ ≤ π/2, k² ≤ 1 − 2⁻¹⁰⁰ (binary64:
/// |k| < 1). Other finite φ (F is odd, and F(φ + mπ, k) = 2mK(k) + F(φ, k), DLMF 19.2.10) and
/// |k| ≤ 1 give a result with **no stated bound**.
///
/// Special values: F(±0, k) = ±0; an infinite φ, |k| > 1 (not provided) or NaN gives NaN.
///
/// ```
/// use ferro_fidelity_special::{ellipf, ellipk};
/// // F(φ, 0) = φ; F(φ, k) ≤ K(k) on [0, π/2].
/// assert!((ellipf(0.5, 0.0) - 0.5_f64).abs() <= f64::EPSILON);
/// assert!(ellipf(1.5, 0.9) < ellipk(0.9_f64));
/// assert!(ellipf(f64::INFINITY, 0.5).is_nan());
/// ```
#[must_use]
pub fn ellipf<T: Special>(phi: T, k: T) -> T {
    T::ellip_f(phi, k)
}

/// Legendre's incomplete elliptic integral of the second kind,
/// E(φ, k) = ∫₀^φ (1 − k² sin²θ)^(1/2) dθ (DLMF 19.2.5), modulus `k`.
///
/// Algorithm: E(φ, k) = F(φ, k) − (k²/3) sin³φ · R_D(cos²φ, cos²φ + k′² sin²φ, 1) (DLMF 19.25.9
/// by homogeneity), with the arguments, sin φ and cos φ formed as for [`ellipf`].
///
/// **Bound** (engineering target, NUM-008): the double-double error **divided by F(φ, k)** is at
/// most **2048 u²** (`SPECIAL-DD-ELLIPEINC-ERR`; the subtraction cancels as φ → π/2 and k² → 1,
/// where E ≈ 1 while F ≈ ln(4/k′)); f64 at most **1 ulp** of the exact result
/// (`SPECIAL-F64-ELLIPEINC-ULP`). **Domain** of the bound: 0 ≤ φ ≤ π/2, k² ≤ 1 − 2⁻¹⁰⁰
/// (binary64: |k| < 1). Other finite φ (E(φ + mπ, k) = 2mE(k) + E(φ, k), DLMF 19.2.10) and
/// |k| ≤ 1 give a result with **no stated bound**.
///
/// Special values: E(±0, k) = ±0; an infinite φ, |k| > 1 (not provided) or NaN gives NaN.
///
/// ```
/// use ferro_fidelity_special::{ellipe, ellipeinc};
/// // E(φ, 0) = φ; E(φ, k) ≤ E(k) on [0, π/2].
/// assert!((ellipeinc(0.5, 0.0) - 0.5_f64).abs() <= f64::EPSILON);
/// assert!(ellipeinc(1.5, 0.9) < ellipe(0.9_f64));
/// ```
#[must_use]
pub fn ellipeinc<T: Special>(phi: T, k: T) -> T {
    T::ellip_einc(phi, k)
}

/// Legendre's incomplete elliptic integral of the third kind,
/// Π(φ, α², k) = ∫₀^φ (1 − k² sin²θ)^(−1/2) (1 − α² sin²θ)^(−1) dθ (DLMF 19.2.7), modulus `k`,
/// characteristic `α²`.
///
/// Algorithm: Π(φ, α², k) = F(φ, k) + (α²/3) sin³φ · R_J(cos²φ, cos²φ + k′² sin²φ, 1,
/// cos²φ + (1 − α²) sin²φ) (DLMF 19.25.14 by homogeneity). The fourth argument is a sum of
/// non-negative terms with 1 − α² formed from the exact input, never 1 − α² sin²φ (which would
/// amplify the error of α² sin²φ by up to 2²⁰ at α² = 1 − 2⁻²⁰); the other arguments, sin φ and
/// cos φ are formed as for [`ellipf`].
///
/// **Bound** (engineering target, NUM-008): double-double relative error at most **2048 u²** for
/// −½ ≤ α² ≤ 1 − 2⁻²⁰ (`SPECIAL-DD-ELLIPPI-REL-ERR`) and **4096 u²** for −1 ≤ α² < −½
/// (`SPECIAL-DD-ELLIPPI-NEG-REL-ERR`, where the two terms have opposite signs); f64 at most
/// **1 ulp** of the exact result (`SPECIAL-F64-ELLIPPI-ULP`). **Domain** of the bound:
/// 0 ≤ φ ≤ π/2, k² ≤ 1 − 2⁻¹⁰⁰ (binary64: |k| < 1), −1 ≤ α² ≤ 1 − 2⁻²⁰. Other finite φ (odd, and
/// π-quasi-periodic with the complete Π(α², k) = K(k) + (α²/3) R_J(0, k′², 1, 1 − α²), DLMF
/// 19.25.2), |k| ≤ 1 and finite α² ≤ 1 give a result with **no stated bound**.
///
/// Special values: Π(±0, α², k) = ±0; Π(φ, 0, k) = F(φ, k) exactly; α² > 1 (the Cauchy principal
/// value is out of scope, ADR-0008), an infinite φ or α², |k| > 1 or NaN gives NaN.
///
/// ```
/// use ferro_fidelity_special::{ellipf, ellippi};
/// assert_eq!(ellippi(1.0, 0.0, 0.5), ellipf(1.0, 0.5));
/// // Π(φ, α², 0) = atan(√(1 − α²) tan φ)/√(1 − α²) (DLMF 19.2.7 with k = 0); here α² = 3/4.
/// let exact = (0.5 * 1.0_f64.tan()).atan() / 0.5;
/// assert!((ellippi(1.0, 0.75, 0.0) - exact).abs() <= 4.0 * f64::EPSILON * exact);
/// assert!(ellippi(1.0, 1.5, 0.5).is_nan());
/// ```
#[must_use]
pub fn ellippi<T: Special>(phi: T, alpha2: T, k: T) -> T {
    T::ellip_pi(phi, alpha2, k)
}

/// The error function erf(x) = (2/√π) ∫₀ˣ e^(−t²) dt (DLMF 7.2.1).
///
/// Algorithm (ADR-0008): for |x| ≤ 2 the series DLMF 7.6.2 (positive terms, no cancellation),
/// truncated below 2⁻¹¹⁰ relative; for |x| > 2, sign(x)(1 − erfc|x|), with erfc as in [`erfc`]
/// (erfc/erf ≤ 0.0047 there, so the error of erfc is damped). e^(−x²) is formed from the exact
/// square of the leading word, so the rounding of x² is not amplified.
///
/// **Bound** (engineering target, NUM-009): double-double relative error at most **256 u²**
/// (`SPECIAL-DD-ERF-REL-ERR`); f64 at most **1 ulp** of the exact result, results in the normal
/// range (`SPECIAL-F64-ERF-ULP`), the double-double result rounded once. **Domain** of the bound:
/// x = 0 or 2⁻⁹⁰⁰ ≤ |x| (every finite x up to the largest binary64). Smaller nonzero |x| give a
/// result with **no stated bound**.
///
/// Special values: erf(±0) = ±0, erf(±∞) = ±1 (and ±1 for |x| ≥ 27.3), NaN gives NaN.
///
/// ```
/// use ferro_fidelity_special::erf;
/// assert_eq!(erf(0.0_f64), 0.0);
/// assert_eq!(erf(f64::NEG_INFINITY), -1.0);
/// // erf is odd (DLMF 7.4.1).
/// assert_eq!(erf(-0.5_f64), -erf(0.5_f64));
/// ```
#[must_use]
pub fn erf<T: Special>(x: T) -> T {
    T::error_fn(x)
}

/// The complementary error function erfc(x) = 1 − erf(x) = (2/√π) ∫ₓ^∞ e^(−t²) dt (DLMF 7.2.2).
///
/// Algorithm (ADR-0008): never 1 − erf where erfc < ½. For x < 0, 1 + erf|x| (positive terms;
/// 2 − erfc|x| for x < −2); for 0 ≤ x ≤ 0.476936 (where erfc ≥ ½), 1 − erf(x) with erf by the
/// series DLMF 7.6.2; for x > 0.476936 the continued fraction DLMF 7.9.2 directly, evaluated
/// backwards with as many terms as its truncation below 2⁻¹¹⁰ relative needs (1764 terms just
/// above 0.476936, 402 at x = 1, 21 at x = 6). Run time, measured once on x86_64 (release
/// build): up to about 90 µs near x = 0.477, under 4 µs from x = 3 on.
///
/// **Bound** (engineering target, NUM-009): double-double relative error at most **512 u²** for
/// x ≤ 6 (`SPECIAL-DD-ERFC-REL-ERR`) and **8192 u²** for 6 < x ≤ 25
/// (`SPECIAL-DD-ERFC-TAIL-REL-ERR`); f64 at most **1 ulp** of the exact result, results in the
/// normal range (`SPECIAL-F64-ERFC-ULP`). **Domain** of the bound: x ≤ 25 (erfc(25.25) ≈ 2⁻⁹¹⁶ is
/// where the trailing word of a double word becomes subnormal). Larger x give a result with **no
/// stated bound**; the result underflows to `+0` from x = 27.3 on (erfc(27.3) < 2⁻¹⁰⁸⁰).
///
/// Special values: erfc(−∞) = 2, erfc(+∞) = +0, erfc(±0) = 1, NaN gives NaN.
///
/// ```
/// use ferro_fidelity_special::{erf, erfc};
/// assert_eq!(erfc(0.0_f64), 1.0);
/// assert_eq!(erfc(f64::NEG_INFINITY), 2.0);
/// assert_eq!(erfc(30.0_f64), 0.0);
/// // erf + erfc = 1 (DLMF 7.2.2).
/// assert!((erf(0.3_f64) + erfc(0.3_f64) - 1.0).abs() <= f64::EPSILON);
/// ```
#[must_use]
pub fn erfc<T: Special>(x: T) -> T {
    T::error_fn_c(x)
}

/// The standard normal distribution function Φ(x) = (2π)^(−1/2) ∫₋∞ˣ e^(−s²/2) ds.
///
/// Algorithm (ADR-0008): Φ(x) = ½ erfc(−x/√2), which follows from the definition and DLMF 7.2.2 by
/// the substitution s = −√2 t, with −x/√2 formed as x times a double-word 1/√2 and erfc as in
/// [`erfc`].
///
/// **Bound** (engineering target, NUM-010): double-double relative error at most **2048 u²** for
/// x ≥ −8 (`SPECIAL-DD-NCDF-REL-ERR`) and **32768 u²** for −35 ≤ x < −8
/// (`SPECIAL-DD-NCDF-TAIL-REL-ERR`; the error of −x/√2 is amplified by the condition number
/// ≤ 2t² + 1 of erfc at t = −x/√2); f64 at most **1 ulp** of the exact result, results in the
/// normal range (`SPECIAL-F64-NCDF-ULP`). **Domain** of the bound: x ≥ −35 (Φ(−35.5) ≈ 2⁻⁹¹⁶).
/// Smaller x give a result with **no stated bound**; Φ is `+0` for x < −64 and 1 for x > 64.
///
/// Special values: Φ(−∞) = 0, Φ(0) = ½, Φ(+∞) = 1, NaN gives NaN.
///
/// ```
/// use ferro_fidelity_special::norm_cdf;
/// assert_eq!(norm_cdf(0.0_f64), 0.5);
/// assert_eq!(norm_cdf(f64::INFINITY), 1.0);
/// // Φ(x) + Φ(−x) = 1.
/// assert!((norm_cdf(1.5_f64) + norm_cdf(-1.5_f64) - 1.0).abs() <= f64::EPSILON);
/// ```
#[must_use]
pub fn norm_cdf<T: Special>(x: T) -> T {
    T::normal_cdf(x)
}

/// The inverse Φ⁻¹(p) of the standard normal distribution function [`norm_cdf`], for
/// 0 ≤ p ≤ 1.
///
/// Algorithm (ADR-0008): with q = min(p, 1 − p) (1 − p formed from the exact input), Newton's
/// method on ½ erf(x/√2) = p − ½ (p − ½ formed from the exact input) for q ≥ 1/8, and on
/// Φ(x) = q in the tails, q < 1/8, with Φ⁻¹(1 − q) = −Φ⁻¹(q); the iteration starts from a
/// binary64 root of the same equation and runs until a step is at most 2⁻⁹⁰ of |x|, so the seed
/// does not enter the bound. Run time, measured once on x86_64 (release build): up to about
/// 45 µs (for min(p, 1 − p) just below 1/8), 3 to 15 µs elsewhere.
///
/// **Bound** (engineering target, NUM-010): double-double relative error in x at most
/// **4096 u²** (`SPECIAL-DD-NCDFINV-REL-ERR`); f64 at most **1 ulp** of the exact result, results
/// in the normal range (`SPECIAL-F64-NCDFINV-ULP`). **Domain** of the bound: min(p, 1 − p) ≥ 2⁻⁸⁹⁰
/// (roots in |x| ≤ 35, inside the domain of [`norm_cdf`]). Smaller nonzero min(p, 1 − p) give a
/// result with **no stated bound**.
///
/// Special values: Φ⁻¹(0) = −∞, Φ⁻¹(½) = 0 exactly, Φ⁻¹(1) = +∞; p outside [0, 1] or NaN gives
/// NaN.
///
/// ```
/// use ferro_fidelity_special::{norm_cdf, norm_inv};
/// assert_eq!(norm_inv(0.5_f64), 0.0);
/// assert_eq!(norm_inv(0.0_f64), f64::NEG_INFINITY);
/// assert!(norm_inv(1.5_f64).is_nan());
/// let x: f64 = norm_inv(0.975);
/// assert!((norm_cdf(x) - 0.975).abs() <= f64::EPSILON);
/// ```
#[must_use]
pub fn norm_inv<T: Special>(p: T) -> T {
    T::normal_inv(p)
}

/// The logarithm of the modulus of the gamma function, ln |Γ(x)| (DLMF 5.2.1).
///
/// Algorithm (ADR-0008): no step subtracts two large terms to obtain a small ln Γ. The series
/// DLMF 5.7.3 (52 terms, coefficients ζ(k) − 1 from a generated constant table) around 1 for
/// x ∈ [1, 3/2] and, with DLMF 5.5.1 (`ln Γ(2 + z) = ln(1 + z) + ln Γ(1 + z)`, the logarithms
/// cancelling exactly), around 2 for x ∈ (3/2, 2]; minus ln x for x ∈ (0, 1); downward
/// recurrence DLMF 5.5.1 for x ∈ (2, 20) with one logarithm of the product; the unshifted
/// Stirling series DLMF 5.11.1 (15 terms) for x ≥ 20; for negative x the upward recurrence
/// DLMF 5.5.1 on [−20, 0) and the reflection formula DLMF 5.5.3 only below −20, with sin πx from
/// the exact reduction of x to the nearest integer.
///
/// **Bound** (engineering target, NUM-011): the double-double **absolute** error divided by
/// max(1, |ln |Γ(x)||) is at most **256 u²** for x > 0 (`SPECIAL-DD-LNGAMMA-ERR`) and **1024 u²**
/// for x < 0 (`SPECIAL-DD-LNGAMMA-NEG-ERR`); f64 at most **1 ulp of max(1, |ln |Γ(x)||)**
/// (`SPECIAL-F64-LNGAMMA-ULP`: absolute near the zeros of ln Γ at 1 and 2, relative elsewhere),
/// the double-double result rounded once. **Domain** of the bound: 2⁻¹⁰⁰⁰ ≤ x ≤ 2¹⁰⁰⁰, and
/// −1000 ≤ x < 0 at distance at least 2⁻³⁰ from an integer. Other finite x give a result with
/// **no stated bound**; ln Γ overflows to `+∞` from about x = 2.5·10³⁰⁵.
///
/// Special values: `+∞` at ±0, at the negative integers and at `+∞`; NaN at `−∞` and for NaN.
///
/// ```
/// use ferro_fidelity_special::ln_gamma;
/// // ln Γ(1) = ln Γ(2) = 0 exactly; Γ(1/2) = √π (DLMF 5.4.6).
/// assert_eq!(ln_gamma(1.0_f64), 0.0);
/// assert_eq!(ln_gamma(2.0_f64), 0.0);
/// let half_ln_pi = 0.5 * core::f64::consts::PI.ln();
/// assert!((ln_gamma(0.5_f64) - half_ln_pi).abs() <= f64::EPSILON);
/// assert_eq!(ln_gamma(-3.0_f64), f64::INFINITY);
/// ```
#[must_use]
pub fn ln_gamma<T: Special>(x: T) -> T {
    T::ln_gamma_fn(x)
}

/// ln |Γ(x)| together with the sign of Γ(x): `(ln |Γ(x)|, ±1)`.
///
/// The first component is [`ln_gamma`] (same algorithm, bound and domain); the second is `1` for
/// x > 0 and `+0`, `−1` for `−0`, and `(−1)^⌈−x⌉` for non-integer x < 0 (the sign of Γ, DLMF 5.2.1
/// and 5.5.1); it is NaN where Γ is NaN (the negative integers, `−∞`, NaN).
///
/// ```
/// use ferro_fidelity_special::{ln_gamma, ln_gamma_signed};
/// // Γ(−1/2) = −2√π < 0, Γ(−3/2) = 4√π/3 > 0 (DLMF 5.5.1, 5.4.6).
/// let (v, s) = ln_gamma_signed(-0.5_f64);
/// assert_eq!((v, s), (ln_gamma(-0.5_f64), -1.0));
/// assert_eq!(ln_gamma_signed(-1.5_f64).1, 1.0);
/// assert!(ln_gamma_signed(-2.0_f64).1.is_nan());
/// ```
#[must_use]
pub fn ln_gamma_signed<T: Special>(x: T) -> (T, T) {
    T::ln_gamma_signed_fn(x)
}

/// The gamma function Γ(x) (DLMF 5.2.1) for real x.
///
/// Algorithm (ADR-0008): Γ(n) = (n − 1)! exactly for the integers 1 ≤ n ≤ 23; otherwise
/// Γ(x) = exp(ln Γ(x)) for x > 0 with ln Γ as in [`ln_gamma`], and for x < 0 the reflection
/// formula DLMF 5.5.3, Γ(x) = π/(sin(πx) Γ(1 − x)), with sin πx from the exact reduction of x
/// to the nearest integer (the double-double sine or cosine kernel on arguments of at most π/4).
///
/// **Bound** (engineering target, NUM-011): the double-double relative error divided by
/// 1 + |ln Γ(x)| is at most **512 u²** for x > 0 (`SPECIAL-DD-GAMMA-NORM-ERR`), and divided by
/// 1 + |ln Γ(1 − x)| at most **2048 u²** for x < 0 (`SPECIAL-DD-GAMMA-NEG-NORM-ERR`); f64 at most
/// **1 ulp** of the exact result, results in the normal range (`SPECIAL-F64-GAMMA-ULP`). The
/// normalisation is needed because exp turns an absolute error of ln Γ into a relative error of
/// Γ. **Domain** of the bound: 2⁻¹⁰⁰⁰ ≤ x ≤ 169, and −150 ≤ x < 0 at distance at least 2⁻³⁰ from
/// an integer. Other finite x give a result with **no stated bound**; Γ overflows to `+∞` from
/// about x = 171.62 and for 0 < x < 1/`f64::MAX`, and below x = −150 it is ±exp(ln |Γ(x)|),
/// underflowing to ±0.
///
/// Special values: Γ(±0) = ±∞, Γ(+∞) = +∞; NaN at the negative integers, at `−∞` and for NaN.
///
/// ```
/// use ferro_fidelity_special::gamma;
/// // Γ(n) = (n − 1)! exactly (DLMF 5.4.1).
/// assert_eq!(gamma(5.0_f64), 24.0);
/// assert_eq!(gamma(-0.0_f64), f64::NEG_INFINITY);
/// assert!(gamma(-1.0_f64).is_nan());
/// // Γ(1/2)² = π (DLMF 5.4.6).
/// let g: f64 = gamma(0.5);
/// assert!((g * g - core::f64::consts::PI).abs() <= 4.0 * f64::EPSILON);
/// ```
#[must_use]
pub fn gamma<T: Special>(x: T) -> T {
    T::gamma_fn(x)
}
