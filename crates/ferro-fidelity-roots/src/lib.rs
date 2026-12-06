// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Generic root finding over [`Real`] (layer L2, ADR-0009, DEP-009).
//!
//! A real root of a scalar function `f: ℝ → ℝ` on a bracket `[a, b]` across which the computed
//! `f` changes sign. **Every solver returns a [`RootResult`] for every input**: the estimate x̂
//! and `f(x̂)`, the [`Bracket`] reached with its end values, the evaluations used, the cap in
//! force, the last point evaluated and the [`Termination`] reason. Nothing panics, nothing
//! allocates, and an iteration cap is never silent: the default cap is the solver's guaranteed
//! bound, so reaching it means that bound failed, and a caller's lower cap is reported as
//! [`Termination::IterationCap`] with the bracket reached (NUM-014, API-003).
//!
//! This release holds **bisection** ([`bisect`]; ROADMAP sub-step 5.2), **TOMS 748**
//! ([`toms748`], Alefeld, Potra & Shi 1995, Algorithm 4.2), the default solver [`find_root`]
//! (sub-step 5.3), and **Brent's method** ([`brent`], the procedure `zero` of Brent 1971;
//! sub-step 5.4), and **safeguarded Newton on a bracket** ([`newton_bracketed`], ADR-0009's
//! design; sub-step 5.5), which takes a closure returning `(f(x), f′(x))`.
//!
//! **Tolerance** ([`Tolerance`]): `δ(x) = max(abs, 2⁻¹⁰²²) + max(rel, EPSILON)·|x|`, with
//! `EPSILON` = [`Real::EPSILON`] (`2⁻⁵²` for `f64`, `2⁻¹⁰⁴` for double-double); a run converges by
//! width when its bracket is at most `2δ(x̂)` wide, tested as `hi/2 − lo/2 ≤ δ(x̂)` (no overflow).
//! The floors keep `2δ` at least two units of the backend's resolution at x̂.
//!
//! **Sign test**: each value is checked for NaN, then compared with zero (`v == 0` for both signed
//! zeros, an exact zero), then by `v > 0`; for double-double the trait's ordering compares the
//! leading word and, when it is zero, the trailing word. No solver multiplies function values
//! (a product of two tiny values underflows to zero and would reject a valid bracket).
//!
//! **Error bound** (ADR-0009): on [`Termination::BracketWidth`], `|x̂ − x*| ≤ 2δ(x̂) + w` with
//! `w = E_f/|f′(x*)|`, where `E_f` bounds the absolute evaluation error of the caller's `f` near the
//! root `x*`. The pre-registered bounds per test problem are in `tests/vectors/root-finding.toml`.
//!
//! **Determinism** (NUM-015): the solvers follow the reproducibility rules of NUM-006 and compute
//! their caps from binary exponents, not a platform logarithm, so the same inputs and a
//! deterministic `f` give the same evaluation points and bit-identical results on every target.
//!
//! The crate is `no_std` without `alloc`, with the same `std` and `libm` features as
//! `ferro-fidelity-real`, neither of which changes a result, and builds for wasm32 (DEP-009).
//!
//! ```
//! use ferro_fidelity_roots::{DoubleDouble, Options, Real, Termination, bisect};
//!
//! // cos x = x in double-double, at full resolution.
//! let r = bisect(
//!     |x: DoubleDouble| Real::cos(x) - x,
//!     DoubleDouble::ZERO,
//!     DoubleDouble::ONE,
//!     &Options::default(),
//! );
//! assert_eq!(r.termination, Termination::BracketWidth);
//! assert!(r.evaluations <= r.cap);
//! let width = r.bracket.hi - r.bracket.lo;
//! assert!(width <= DoubleDouble::TWO * Options::default().tol.delta(r.root));
//! ```

#![no_std]

// No `extern crate std`: nothing in this crate needs the standard library, and the `std` feature
// only forwards to `ferro-fidelity-real/std`, changing no result. As in ferro-fidelity-special,
// `tests/num006_num015_source_scan.rs` enforces that every rounding method is called with path syntax
// (`Real::abs(x)`), which always means the trait method, never an inherent `f64` method
// (NUM-006, NUM-015).

mod bisect;
mod brent;
mod cap;
mod newton;
mod toms748;
mod types;

pub use bisect::bisect;
pub use brent::brent;
pub use ferro_fidelity_real::{DoubleDouble, Real};
pub use newton::newton_bracketed;
pub use toms748::{find_root, toms748};
pub use types::{ABS_TOL_FLOOR, Bracket, Options, RootResult, TOL_MAX, Termination, Tolerance};
