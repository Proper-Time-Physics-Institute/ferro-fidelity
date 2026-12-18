// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Dense least squares, Cholesky and a small symmetric eigen-solver over [`Real`] (layer L2,
//! ADR-0011, DEP-011).
//!
//! This release (ROADMAP sub-steps 7.3 to 7.6) holds:
//!
//! * **Least squares** ([`solve_least_squares`]; NUM-021, NUM-022): `min ‖W^(1/2)(b − Ax)‖₂` by
//!   Householder QR with column pivoting (Businger & Golub 1965; norms recomputed at every step,
//!   lowest index on ties) on the design with every column scaled exactly by a power of two to a
//!   computed norm in `[3/4, 3/2)`, with diagonal weights applied as row scaling by `√w_i` and the
//!   rows sorted by decreasing `∞`-norm, or a full observation covariance `V` applied by whitening
//!   with its Cholesky factor, `R_Vᵀ[Ã, b̃] = [A, b]` (ADR-0011, B1), the rank test
//!   `|r_kk| > τ_r·|r_11|` (default `τ_r = max(m_used, n)·EPSILON`), the basic solution when
//!   rank-deficient, the raw residuals of every row from the original data (and the whitened
//!   residuals with `V`), `rss`, the degrees of freedom, `κ̂₁(R_s)` (and `κ̂₁(R_V)`), and, when
//!   requested, the unscaled covariance `(AᵀWA)⁻¹ = P D (R_sᵀR_s)⁻¹ D Pᵀ` from the triangular
//!   inverse of the factor (ADR-0011, E1; NUM-023); statuses `FullRank`, `IllConditioned`
//!   (`κ̂₁·ε_T ≥ 1/2`), `RankDeficient` and `CovarianceNotPositiveDefinite` (a Cholesky breakdown
//!   of `V`, its column and pivot reported). Stated bound (ADR-0011, Theorem A7 of Appendix A,
//!   proved): the computed scaled solution solves exactly a problem perturbed by at most
//!   `γ_(N_T)` per column, `N_T = n(5m + 32) + 2`; forward and residual errors through Wedin's
//!   theorem (cited). The whitening adds `ε_W` per column and the covariance is within `W_C`, both
//!   first-order engineering targets (ADR-0011, B1 and E1).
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
//! * **The symmetric eigen-solver** ([`symmetric_eigen`]; NUM-025): cyclic two-sided Jacobi by
//!   rows with Rutishauser's rotation and Demmel & Veselić's relative stopping test
//!   `|h_ij| ≤ EPSILON·√|h_ii|·√|h_jj|` (Demmel & Veselić 1992, Algorithm 3.1), for `n ≤ 64`
//!   (`DimensionTooLarge` above), with a default cap of 50 sweeps, the eigenvalues sorted ascending
//!   (stable) and the eigenvectors optional; statuses `Converged`, `SweepLimit`, `NonFiniteInput`,
//!   `InvalidInput`, `DimensionTooLarge` and `Overflow`. Stated bound for positive definite
//!   matrices (Demmel & Veselić 1992, Thm 3.2 and Cor. 3.4, proved to first order):
//!   `|λ_j − λ̂_j|/λ_j ≤ (u·M·(182·√(2n − 4) + 104) + n·EPSILON)·max_m κ(A_m)` after `M`
//!   rotations, `A_m` the iterates scaled to unit diagonal (the rows use `8·κ(A_0)`, an empirical
//!   factor); for any symmetric matrix, absolute errors of `S·n·u·‖H‖₂` after `S` sweeps
//!   (engineering targets).
//! * **The types of the least-squares solver** ([`Weights`], [`LsqOptions`] with the rank
//!   tolerance in force, [`LsqOutputs`], [`LsqWorkspace`], [`lsq_workspace_len`], [`LsqStatus`],
//!   [`LsqResult`]) and of the eigen-solver ([`EigenOptions`], [`EigenStatus`], [`EigenResult`]),
//!   fixed in 7.3 so that the later sub-steps extend them.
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
//! [`CholeskyStatus::Factored`], [`SolveStatus::Solved`] or [`EigenStatus::Converged`] result
//! carries a non-finite value, nor does a [`LsqStatus::FullRank`], [`LsqStatus::IllConditioned`]
//! or [`LsqStatus::RankDeficient`] result (apart from the documented NaN of `s²` when `dof = 0` and the `+∞` estimate at rank 0).
//!
//! **Determinism** (NUM-026): the reproducibility rules of NUM-006 (round to nearest, no fused
//! operation that is not written, a fixed order of every sum, ties of the estimator's index, the
//! pivot and the row sort to the lowest index), so the same inputs give bit-identical outputs on
//! every target.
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
mod eigen;
mod eigen_types;
mod estimator;
mod lsq;
mod lsq_types;

pub use cholesky::{
    CholeskyResult, CholeskyStatus, SolveStatus, cholesky, cholesky_solve, cholesky_work_len,
};
pub use eigen::symmetric_eigen;
pub use eigen_types::{
    DEFAULT_MAX_SWEEPS, EigenOptions, EigenResult, EigenStatus, MAX_EIGEN_ORDER,
};
pub use estimator::ESTIMATOR_MAX_ITERATIONS;
pub use ferro_fidelity_real::{DoubleDouble, Real};
pub use lsq::solve_least_squares;
pub use lsq_types::{
    LsqOptions, LsqOutputs, LsqResult, LsqStatus, LsqWorkspace, Weights, WeightsKind,
    lsq_workspace_len,
};
