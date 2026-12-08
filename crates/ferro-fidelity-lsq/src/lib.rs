// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Dense least squares, Cholesky and a small symmetric eigen-solver over [`Real`] (layer L2,
//! ADR-0011, DEP-011).
//!
//! This release (ROADMAP sub-step 7.3) holds:
//!
//! * **Cholesky** ([`cholesky`]; NUM-024): unpivoted `A = RᵀR` in place on the upper triangle of a
//!   column-major slice, column by column with every inner product in increasing index, stopping
//!   at the first pivot that is not positive and reporting its column and value
//!   ([`CholeskyResult`]), with the smallest pivot ratio `r_jj²/a_jj` and a condition estimate.
//!   Stated bounds (Higham 2002, Thms 10.3 and 10.7, cited): `|R̂ᵀR̂ − A| ≤ γ_(n+1)|R̂ᵀ||R̂|`
//!   componentwise, and completion whenever `λ_min(D⁻¹AD⁻¹) > nγ_(n+1)/(1 − γ_(n+1))`.
//! * **The Cholesky solve** ([`cholesky_solve`]; NUM-024): `R̂ᵀy = b`, `R̂x = y`, with
//!   `|b − Ax̂| ≤ γ_(3n+1)|R̂ᵀ||R̂||x̂|` componentwise (Higham 2002, Thm 10.4, cited).
//! * **The Hager–Higham condition estimate** (ADR-0011, D1; NUM-022, NUM-024): Hager's 1-norm
//!   estimator in Higham's form, at most 5 iterations plus Higham's alternative vector, giving
//!   `κ̂₁(A) = ‖A‖₁·est(‖A⁻¹‖₁)`, reported by [`cholesky`] with its iteration count. It is a lower
//!   estimate of `κ₁` in exact arithmetic, an engineering quantity and not a bound.
//! * **The types of the least-squares solver** of sub-step 7.4 ([`Weights`], [`LsqOptions`] with
//!   the rank tolerance in force, [`LsqOutputs`], [`LsqWorkspace`], [`lsq_workspace_len`],
//!   [`LsqStatus`], [`LsqResult`]) and of the eigen-solver of sub-step 7.6 ([`EigenOptions`],
//!   [`EigenStatus`], [`EigenResult`]), fixed now so that those sub-steps extend them.
//!
//! Here `γ_k = ku/(1 − ku)` with `u = 2⁻⁵³` for f64 and `u = 10·2⁻¹⁰⁶` for double-double (the
//! proved bounds of its basic operations, ADR-0011 "Arithmetic model"), barring underflow and
//! overflow; the double-double bounds are stated for data whose nonzero entries lie in
//! `[2⁻⁴⁰⁰, 2⁴⁰⁰]`. f128 builds, without stated bounds. The pre-registered rows are in
//! `tests/vectors/least-squares.toml`; the Higham theorem numbers are to be verified against the
//! 2nd edition (ADR-0011).
//!
//! **API** (ADR-0011, H1; API-005): every entry point is generic over `T: Real`, takes
//! column-major caller slices with their dimensions and a caller workspace sized by a public
//! function, and returns a `#[must_use]` result (or status) with a `#[non_exhaustive]` status enum
//! for every input: nothing panics, nothing allocates, nothing returns a `Result`. Invalid,
//! non-finite and too-short inputs are statuses; so is an overflow from finite inputs, and no
//! [`CholeskyStatus::Factored`] or [`SolveStatus::Solved`] result carries a non-finite value.
//!
//! **Determinism** (NUM-026): the reproducibility rules of NUM-006 (round to nearest, no fused
//! operation that is not written, a fixed order of every sum, ties of the estimator's index to
//! the lowest index), so the same inputs give bit-identical outputs on every target.
//!
//! The crate is `no_std` without `alloc`, with the same `std` and `libm` features as
//! `ferro-fidelity-real`, neither of which changes a result, and builds for wasm32 (DEP-011).
//!
//! ```
//! use ferro_fidelity_lsq::{
//!     CholeskyStatus, DoubleDouble, Real, SolveStatus, cholesky, cholesky_solve,
//!     cholesky_work_len,
//! };
//!
//! // The 3 × 3 Pascal matrix [[1, 1, 1], [1, 2, 3], [1, 3, 6]] in double-double.
//! let v = |x: i32| DoubleDouble::from_i32(x);
//! let mut a = [v(1), v(0), v(0), v(1), v(2), v(0), v(1), v(3), v(6)];
//! let mut work = [DoubleDouble::ZERO; 6];
//! assert_eq!(cholesky_work_len(3), work.len());
//! let res = cholesky(&mut a, 3, &mut work);
//! assert_eq!(res.status, CholeskyStatus::Factored);
//! // Solve A x = (3, 6, 10), whose solution is (1, 1, 1).
//! let mut b = [v(3), v(6), v(10)];
//! assert_eq!(cholesky_solve(&a, 3, &mut b), SolveStatus::Solved);
//! assert!(b.iter().all(|&x| Real::abs(x - v(1)) < Real::scale(DoubleDouble::EPSILON, 64.0)));
//! ```

#![no_std]

// No `extern crate std`: nothing in this crate needs the standard library, and the `std` feature
// only forwards to `ferro-fidelity-real/std`, changing no result. As in ferro-fidelity-quad,
// `tests/num026_source_scan.rs` enforces that every rounding method is called with path syntax
// (`Real::sqrt(x)`), which always means the trait method, never an inherent `f64` method
// (NUM-006, NUM-026).

mod cholesky;
mod eigen_types;
mod estimator;
mod lsq_types;

pub use cholesky::{
    CholeskyResult, CholeskyStatus, SolveStatus, cholesky, cholesky_solve, cholesky_work_len,
};
pub use eigen_types::{
    DEFAULT_MAX_SWEEPS, EigenOptions, EigenResult, EigenStatus, MAX_EIGEN_ORDER,
};
pub use estimator::ESTIMATOR_MAX_ITERATIONS;
pub use ferro_fidelity_real::{DoubleDouble, Real};
pub use lsq_types::{
    LsqOptions, LsqOutputs, LsqResult, LsqStatus, LsqWorkspace, Weights, WeightsKind,
    lsq_workspace_len,
};
