// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The behaviour of `solve_least_squares` (ROADMAP sub-steps 7.4 and 7.5; API-005, NUM-021,
//! NUM-022, NUM-023), in f64 and double-double: the least-squares behaviour rows of
//! `tests/vectors/least-squares.toml` and the guarantees of ADR-0011 (Rank and statuses, Weights
//! and whitening, Covariance, Overflow, API, Error model) that no row states with a number.
//!
//! Rows evaluated in full here: `LSQ-BEHAV-NONFINITE-LSQ-MISMATCHES` (including its `V` runs,
//! which are rejected before any work), `LSQ-BEHAV-NEGATIVE-WEIGHT-MISMATCHES`,
//! `LSQ-BEHAV-SQUARE-MISMATCHES`, `LSQ-BEHAV-WIDE-MISMATCHES`,
//! `LSQ-BEHAV-WAMPLER1-DOF-MISMATCHES`, `LSQ-BEHAV-RANK-TOL-MISMATCHES`,
//! `LSQ-BEHAV-OVERFLOW-WEIGHTS-MISMATCHES`, `LSQ-BEHAV-OVERFLOW-RSS-MISMATCHES`, (7.5)
//! `LSQ-BEHAV-OVERFLOW-WHITENING-MISMATCHES` and `LSQ-BEHAV-ZERO-DESIGN-MISMATCHES`, which 7.4
//! evaluated without its clause "covariance NaN" and 7.5 evaluates whole. The least-squares runs
//! of `LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES`, `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES` (whose runs with
//! `V`, the whitened residuals and the covariance short are no longer vacuous in 7.5) and
//! `LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES` are added to their tests in
//! `api005_num024_cholesky_behaviour.rs` through the helpers of `common::lsq`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::Bound;
use common::lsq::{Call, LsqProblem, lsq_table, problem, with_trendharm_design};
use ferro_fidelity_lsq::{DoubleDouble, LsqOptions, LsqStatus, Real};
use proptest::prelude::*;

fn non_finite<R: Real>() -> [R; 3] {
    [
        R::from_f64(f64::NAN),
        R::from_f64(f64::INFINITY),
        R::from_f64(f64::NEG_INFINITY),
    ]
}

fn all_nan<R: Real>(v: &[R]) -> bool {
    v.iter().all(|&x| Real::is_nan(x))
}

/// A failure result: the given status, rank 0, `x` and every requested output NaN.
fn is_failure<R: Real>(c: &common::lsq::Called<R>, status: LsqStatus) -> bool {
    c.res.status == status
        && c.res.rank == 0
        && all_nan(&c.x)
        && c.residuals.as_deref().is_none_or(all_nan)
        && c.whitened.as_deref().is_none_or(all_nan)
        && c.covariance.as_deref().is_none_or(all_nan)
}

/// The mismatches of `LSQ-BEHAV-NONFINITE-LSQ-MISMATCHES` in backend `R`.
fn nonfinite_mismatches<R: Real>() -> usize {
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let graded = problem("lsq_graded", "GRADED-20X5-K1E4-ROWS-SORTED", R::NAME);
    let gls = problem("lsq_gls", "GLS-RHO0.5", R::NAME);
    let mut mismatches = 0;
    let (m, n) = (well.m, well.n);
    for v in non_finite::<R>() {
        // A[0, 0], A[m - 1, n - 1], b[0] of WELL.
        for k in [0, m * n - 1, m * n] {
            let mut c = Call::<R>::from_problem(&well).all_outputs();
            if k < m * n {
                c.a[k] = v;
            } else {
                c.b[0] = v;
            }
            mismatches += usize::from(!is_failure(&c.run(), LsqStatus::NonFiniteInput));
        }
        // w[0] of GRADED.
        let mut c = Call::<R>::from_problem(&graded).all_outputs();
        c.w.as_mut().unwrap()[0] = v;
        mismatches += usize::from(!is_failure(&c.run(), LsqStatus::NonFiniteInput));
        // V[0, 0], then V[0, 1] with V[1, 0], of GLS.
        for (i, j) in [(0, 0), (0, 1)] {
            let mut c = Call::<R>::from_problem(&gls).all_outputs();
            let mg = gls.m;
            let vm = c.v.as_mut().unwrap();
            vm[i + j * mg] = v;
            vm[j + i * mg] = v;
            mismatches += usize::from(!is_failure(&c.run(), LsqStatus::NonFiniteInput));
        }
    }
    mismatches
}

/// LSQ-BEHAV-NONFINITE-LSQ-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-021
#[test]
fn nonfinite_least_squares_inputs() {
    let row = Bound::load("LSQ-BEHAV-NONFINITE-LSQ-MISMATCHES");
    let m = nonfinite_mismatches::<f64>() + nonfinite_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatches of `LSQ-BEHAV-NEGATIVE-WEIGHT-MISMATCHES` in backend `R`: `w[0] = −1`, then the
/// negative number of least magnitude.
fn negative_weight_mismatches<R: Real>() -> usize {
    let graded = problem("lsq_graded", "GRADED-20X5-K1E4-ROWS-SORTED", R::NAME);
    let tiny = -f64::from_bits(1);
    [-R::ONE, R::from_f64(tiny)]
        .into_iter()
        .filter(|&v| {
            let mut c = Call::<R>::from_problem(&graded).all_outputs();
            c.covariance_len = None;
            c.w.as_mut().unwrap()[0] = v;
            !is_failure(&c.run(), LsqStatus::InvalidInput)
        })
        .count()
}

/// LSQ-BEHAV-NEGATIVE-WEIGHT-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-021
#[test]
fn negative_weights_are_invalid() {
    let row = Bound::load("LSQ-BEHAV-NEGATIVE-WEIGHT-MISMATCHES");
    let m = negative_weight_mismatches::<f64>() + negative_weight_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatch of `LSQ-BEHAV-ZERO-DESIGN-MISMATCHES` in backend `R`: `A = 0` (20 × 5) with the
/// `b` of WELL-20X5-K1E1-R1E-3, the residuals and the covariance requested, reports
/// `RankDeficient`, rank 0, `x = 0`, residuals equal to `b` (bitwise) and every covariance entry
/// NaN (the clause "covariance NaN", which ROADMAP 7.4 could not evaluate and 7.5 adds).
fn zero_design_mismatches<R: Real>() -> usize {
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let mut c = Call::<R>::from_problem(&well);
    c.a.fill(R::ZERO);
    c.covariance_len = Some(c.n * c.n);
    let b = c.b.clone();
    let out = c.run();
    usize::from(
        out.res.status != LsqStatus::RankDeficient
            || out.res.rank != 0
            || out.x.iter().any(|&v| v != R::ZERO)
            || !all_nan(out.covariance.as_ref().unwrap())
            || out
                .residuals
                .as_ref()
                .unwrap()
                .iter()
                .zip(&b)
                .any(|(&r, &y)| {
                    r.to_parts().0.to_bits() != y.to_parts().0.to_bits()
                        || r.to_parts().1.to_bits() != y.to_parts().1.to_bits()
                }),
    )
}

/// LSQ-BEHAV-ZERO-DESIGN-MISMATCHES with its covariance clause (added in ROADMAP 7.5), f64 and
/// double-double.
///
/// Verifies: API-005, NUM-022, NUM-023
#[test]
fn zero_design_is_rank_zero() {
    let row = Bound::load("LSQ-BEHAV-ZERO-DESIGN-MISMATCHES");
    let m = zero_design_mismatches::<f64>() + zero_design_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatch of `LSQ-BEHAV-SQUARE-MISMATCHES` in backend `R`: KAHAN-N30 (m = n = 30) reports
/// dof 0 and `residual_variance` NaN.
fn square_mismatches<R: Real>() -> usize {
    let kahan = problem("lsq_kahan", "KAHAN-N30", R::NAME);
    let out = Call::<R>::from_problem(&kahan).run();
    usize::from(out.res.dof != 0 || !Real::is_nan(out.res.residual_variance))
}

/// LSQ-BEHAV-SQUARE-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-022
#[test]
fn square_design_has_no_degree_of_freedom() {
    let row = Bound::load("LSQ-BEHAV-SQUARE-MISMATCHES");
    let m = square_mismatches::<f64>() + square_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatch of `LSQ-BEHAV-WIDE-MISMATCHES` in backend `R`: the first three rows of the `A` and
/// `b` of WELL-20X5-K1E1-R1E-3 (m = 3 < n = 5) report `RankDeficient` with rank at most 3 and the
/// set-aside coefficients 0.
fn wide_mismatches<R: Real>() -> usize {
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let full = Call::<R>::from_problem(&well);
    // The number of rows the row names ("with m = 3 < n = 5").
    let q = common::vector("LSQ-BEHAV-WIDE-MISMATCHES")["quantity"]
        .as_str()
        .unwrap();
    let rows: usize = q
        .split("with m = ")
        .nth(1)
        .unwrap()
        .split(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(rows < full.n);
    let mut c = full.clone();
    c.m = rows;
    c.a = (0..full.n)
        .flat_map(|j| (0..rows).map(move |i| (i, j)))
        .map(|(i, j)| full.a[i + j * full.m])
        .collect();
    c.b.truncate(rows);
    let out = c.run();
    let set_aside_zero = out.pivots[out.res.rank..]
        .iter()
        .all(|&j| out.x[j] == R::ZERO);
    usize::from(
        out.res.status != LsqStatus::RankDeficient || out.res.rank > rows || !set_aside_zero,
    )
}

/// LSQ-BEHAV-WIDE-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-022
#[test]
fn wide_design_is_rank_deficient() {
    let row = Bound::load("LSQ-BEHAV-WIDE-MISMATCHES");
    let m = wide_mismatches::<f64>() + wide_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatch of `LSQ-BEHAV-WAMPLER1-DOF-MISMATCHES` in backend `R`: rows used 21, rank 6, dof
/// 15 on NIST-WAMPLER1 (the sizes from the table's problem line).
fn wampler1_mismatches<R: Real>() -> usize {
    let w1 = problem("lsq_nist", "NIST-WAMPLER1", R::NAME);
    let out = Call::<R>::from_problem(&w1).run();
    usize::from(out.res.rows_used != w1.m || out.res.rank != w1.n || out.res.dof != w1.m - w1.n)
}

/// LSQ-BEHAV-WAMPLER1-DOF-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-021
#[test]
fn wampler1_degrees_of_freedom() {
    let row = Bound::load("LSQ-BEHAV-WAMPLER1-DOF-MISMATCHES");
    let m = wampler1_mismatches::<f64>() + wampler1_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatches of `LSQ-BEHAV-RANK-TOL-MISMATCHES` in backend `R` on WELL-20X5-K1E1-R1E-3:
/// `rank_tol` NaN and −1 report the default tolerance `max(m, n)·EPSILON` and the result of the
/// default options (bitwise); `+∞` reports `RankDeficient`, rank 0.
fn rank_tol_mismatches<R: Real>() -> usize {
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let base = Call::<R>::from_problem(&well);
    let default = base.clone().run();
    let tau = LsqOptions::<R>::default_rank_tol(well.m, well.n);
    let mut mismatches = 0;
    for t in [R::from_f64(f64::NAN), -R::ONE] {
        let mut c = base.clone();
        c.options = LsqOptions { rank_tol: Some(t) };
        let out = c.run();
        let same = common::lsq::same_result(&out.res, &default.res)
            && out.res.rank_tolerance == tau
            && common::lsq::same_bits(&out.x, &default.x)
            && common::lsq::same_bits(
                out.residuals.as_ref().unwrap(),
                default.residuals.as_ref().unwrap(),
            );
        mismatches += usize::from(!same);
    }
    let mut c = base;
    c.options = LsqOptions {
        rank_tol: Some(R::from_f64(f64::INFINITY)),
    };
    let out = c.run();
    mismatches += usize::from(out.res.status != LsqStatus::RankDeficient || out.res.rank != 0);
    mismatches
}

/// LSQ-BEHAV-RANK-TOL-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-022
#[test]
fn rank_tolerance_options() {
    let row = Bound::load("LSQ-BEHAV-RANK-TOL-MISMATCHES");
    let m = rank_tol_mismatches::<f64>() + rank_tol_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The exponent `k` of the scalings `2^k` named by an overflow row's quantity, in order.
fn powers_of_two(id: &str) -> Vec<i32> {
    let q = common::vector(id)["quantity"].as_str().unwrap();
    q.split("2^")
        .skip(1)
        .map(|s| {
            let digits: String = s
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '-')
                .collect();
            digits.parse().unwrap()
        })
        .collect()
}

/// The mismatch of `LSQ-BEHAV-OVERFLOW-WEIGHTS-MISMATCHES` in backend `R`: WELL-20X5-K1E1-R1E-3
/// with column 0 of `A` times `2¹⁰⁰⁰` and every weight `2¹⁰⁰` reports `Overflow`, rank 0, outputs
/// NaN.
fn overflow_weights_mismatches<R: Real>() -> usize {
    let id = "LSQ-BEHAV-OVERFLOW-WEIGHTS-MISMATCHES";
    let k = powers_of_two(id);
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let mut c = Call::<R>::from_problem(&well);
    let col = Real::powi(R::TWO, k[0]);
    for i in 0..c.m {
        c.a[i] *= col;
    }
    c.w = Some(vec![Real::powi(R::TWO, k[1]); c.m]);
    usize::from(!is_failure(&c.run(), LsqStatus::Overflow))
}

/// LSQ-BEHAV-OVERFLOW-WEIGHTS-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-021
#[test]
fn overflow_in_the_weighted_rows() {
    let row = Bound::load("LSQ-BEHAV-OVERFLOW-WEIGHTS-MISMATCHES");
    let m = overflow_weights_mismatches::<f64>() + overflow_weights_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatch of `LSQ-BEHAV-OVERFLOW-RSS-MISMATCHES` in backend `R`: WELL-20X5-K1E1-R5E-1 with
/// `b` times `2⁵²⁰` (`rss` overflows) reports `Overflow`, rank 0, outputs NaN.
fn overflow_rss_mismatches<R: Real>() -> usize {
    let id = "LSQ-BEHAV-OVERFLOW-RSS-MISMATCHES";
    let k = powers_of_two(id);
    let well = problem("lsq_well", "WELL-20X5-K1E1-R5E-1", R::NAME);
    let mut c = Call::<R>::from_problem(&well);
    let s = Real::powi(R::TWO, k[0]);
    for v in &mut c.b {
        *v *= s;
    }
    usize::from(!is_failure(&c.run(), LsqStatus::Overflow))
}

/// LSQ-BEHAV-OVERFLOW-RSS-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-021
#[test]
fn overflow_of_the_residual_sum_of_squares() {
    let row = Bound::load("LSQ-BEHAV-OVERFLOW-RSS-MISMATCHES");
    let m = overflow_rss_mismatches::<f64>() + overflow_rss_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatch of `LSQ-BEHAV-OVERFLOW-WHITENING-MISMATCHES` in backend `R`: GLS-RHO0.5 with `V`
/// times `2⁻⁶⁰⁰` and `A` and `b` times `2⁸⁰⁰` (the whitened columns overflow) reports `Overflow`,
/// rank 0, outputs NaN (every output requested: the residuals, the whitened residuals, the
/// covariance).
fn overflow_whitening_mismatches<R: Real>() -> usize {
    let id = "LSQ-BEHAV-OVERFLOW-WHITENING-MISMATCHES";
    let k = powers_of_two(id);
    let gls = problem("lsq_gls", "GLS-RHO0.5", R::NAME);
    let mut c = Call::<R>::from_problem(&gls).all_outputs();
    let (sv, sab) = (Real::powi(R::TWO, k[0]), Real::powi(R::TWO, k[1]));
    for v in c.v.as_mut().unwrap() {
        *v *= sv;
    }
    for v in c.a.iter_mut().chain(c.b.iter_mut()) {
        *v *= sab;
    }
    // The scaled inputs are finite: the overflow is the whitening's.
    assert!(
        c.a.iter()
            .chain(&c.b)
            .chain(c.v.as_ref().unwrap())
            .all(|&v| Real::is_finite(v))
    );
    usize::from(!is_failure(&c.run(), LsqStatus::Overflow))
}

/// LSQ-BEHAV-OVERFLOW-WHITENING-MISMATCHES, f64 and double-double.
///
/// Verifies: API-005, NUM-021
#[test]
fn overflow_in_the_whitening() {
    let row = Bound::load("LSQ-BEHAV-OVERFLOW-WHITENING-MISMATCHES");
    let m =
        overflow_whitening_mismatches::<f64>() + overflow_whitening_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

// --- guarantees without a numeric row (ADR-0011: Rank and statuses, Weights, API) -------------

/// Zero-weight rows: excluded from the fit (the same solution as the problem without them), their
/// raw residuals reported as prediction residuals `b_i − (Ax̂)_i`; RANKDEF-ZW (`m_used = 3 < n`)
/// is `RankDeficient` with `rows_used` 3.
fn zero_weight_rows<R: Real>() {
    let zw = problem("lsq_rankdef", "RANKDEF-ZW", R::NAME);
    let c = Call::<R>::from_problem(&zw);
    let out = c.clone().run();
    let used =
        c.w.as_ref()
            .unwrap()
            .iter()
            .filter(|&&w| w > R::ZERO)
            .count();
    assert_eq!(out.res.rows_used, used);
    assert_eq!(out.res.status, LsqStatus::RankDeficient);
    // Every residual, zero-weight rows included, is b_i − (A x̂)_i as the solver computes it.
    let res = out.residuals.as_ref().unwrap();
    for i in 0..c.m {
        let mut s = c.b[i];
        for j in 0..c.n {
            s -= c.a[i + j * c.m] * out.x[j];
        }
        assert_eq!(s.to_parts(), res[i].to_parts(), "row {i}");
    }
    // Dropping the zero-weight rows gives the same solution, bit for bit.
    let keep: Vec<usize> = (0..c.m)
        .filter(|&i| c.w.as_ref().unwrap()[i] > R::ZERO)
        .collect();
    let mut d = c.clone();
    d.m = keep.len();
    d.a = (0..c.n)
        .flat_map(|j| keep.iter().map(move |&i| (i, j)))
        .map(|(i, j)| c.a[i + j * c.m])
        .collect();
    d.b = keep.iter().map(|&i| c.b[i]).collect();
    d.w = Some(keep.iter().map(|&i| c.w.as_ref().unwrap()[i]).collect());
    let out2 = d.run();
    assert!(common::lsq::same_bits(&out.x, &out2.x));
    assert_eq!(out.res.rank, out2.res.rank);
}

/// Verifies: NUM-021, API-005
#[test]
fn zero_weight_rows_are_prediction_residuals() {
    zero_weight_rows::<f64>();
    zero_weight_rows::<DoubleDouble>();
}

/// Row sorting makes the solution independent of the row order of a diagonally weighted problem:
/// GRADED ROWS-SORTED and ROWS-REVERSED are the same rows, so the same x̂ bit for bit.
fn row_order_invariance<R: Real>() {
    for size in ["20X5", "100X10"] {
        for k in ["K1E4", "K1E8"] {
            let s = problem(
                "lsq_graded",
                &format!("GRADED-{size}-{k}-ROWS-SORTED"),
                R::NAME,
            );
            let r = problem(
                "lsq_graded",
                &format!("GRADED-{size}-{k}-ROWS-REVERSED"),
                R::NAME,
            );
            let (xs, xr) = (
                Call::<R>::from_problem(&s).run(),
                Call::<R>::from_problem(&r).run(),
            );
            // The same x̂, rank, status and estimate; rss and s² sum the weighted residuals in the
            // original row order, so they may differ in the last bits.
            assert!(common::lsq::same_bits(&xs.x, &xr.x), "{size} {k}");
            assert_eq!((xs.res.status, xs.res.rank), (xr.res.status, xr.res.rank));
            assert_eq!(
                common::lsq::bits(xs.res.cond_estimate),
                common::lsq::bits(xr.res.cond_estimate)
            );
        }
    }
}

/// Verifies: NUM-021, NUM-026
#[test]
fn diagonal_weights_sort_the_rows() {
    row_order_invariance::<f64>();
    row_order_invariance::<DoubleDouble>();
}

/// The release limit that remains after ROADMAP 7.5: whitened residuals requested without `V`
/// (without weights, and with diagonal weights) are `InvalidInput`. Until 7.5 this test also
/// required `Weights::Covariance` and a requested covariance to be `InvalidInput`, the
/// placeholders of 7.4 that 7.5 removes; the covariance and the whitening are now checked by
/// `covariance_outputs`, `whitening_by_a_multiple_of_the_identity` and the registered runs.
fn not_yet_available<R: Real>() {
    let well = problem("lsq_well", "WELL-20X5-K1E1-R1E-3", R::NAME);
    let mut c = Call::<R>::from_problem(&well);
    c.whitened_len = Some(c.m);
    assert!(is_failure(&c.run(), LsqStatus::InvalidInput));
    let graded = problem("lsq_graded", "GRADED-20X5-K1E4-ROWS-SORTED", R::NAME);
    let mut c = Call::<R>::from_problem(&graded).all_outputs();
    c.whitened_len = Some(c.m);
    assert!(is_failure(&c.run(), LsqStatus::InvalidInput));
}

/// Verifies: API-005
#[test]
fn covariance_and_whitening_are_not_in_this_release() {
    not_yet_available::<f64>();
    not_yet_available::<DoubleDouble>();
}

/// The result invariants of a normal status: pivots a permutation, the accepted rank, the
/// set-aside coefficients 0, `dof = rows_used − rank`, finite outputs (s² NaN only when dof = 0,
/// κ̂₁ = +∞ only at rank 0), `rank_tolerance` the one in force; (7.5) `cov_cond_estimate` finite
/// and at least 1 with `V` (`κ̂₁` of a triangular factor: `est ≥ ‖R_V⁻¹e_j‖₁` for some `j`, and
/// `‖R_V‖₁‖R_V⁻¹e_j‖₁ ≥ 1`) and NaN without it, finite whitened residuals, and a requested
/// covariance finite and symmetric (bit for bit) on the accepted columns, with a positive
/// diagonal, and NaN on every row and column of a set-aside column. A
/// `CovarianceNotPositiveDefinite` result reports a failure, the breakdown column (1-based, at
/// most `m`) and a pivot that is not positive.
fn check_result<R: Real>(c: &Call<R>, out: &common::lsq::Called<R>) {
    match out.res.status {
        LsqStatus::FullRank | LsqStatus::IllConditioned | LsqStatus::RankDeficient => {
            let mut seen = out.pivots.clone();
            seen.sort_unstable();
            assert_eq!(seen, (0..c.n).collect::<Vec<_>>());
            let k = out.res.rank;
            assert_eq!(k == c.n, out.res.status != LsqStatus::RankDeficient);
            assert!(out.pivots[k..].iter().all(|&j| out.x[j] == R::ZERO));
            assert_eq!(out.res.dof, out.res.rows_used - k);
            assert!(out.x.iter().all(|&v| Real::is_finite(v)));
            assert!(
                out.residuals
                    .as_ref()
                    .unwrap()
                    .iter()
                    .all(|&v| Real::is_finite(v))
            );
            assert!(Real::is_finite(out.res.rss));
            assert_eq!(out.res.dof == 0, Real::is_nan(out.res.residual_variance));
            assert_eq!(k == 0, !Real::is_finite(out.res.cond_estimate));
            assert_eq!(k == 0, out.res.estimator_iterations == 0);
            assert_eq!(
                out.res.rank_tolerance,
                c.options.rank_tol_in_force(out.res.rows_used, c.n)
            );
            if c.v.is_some() {
                assert!(Real::is_finite(out.res.cov_cond_estimate));
                assert!(out.res.cov_cond_estimate >= R::ONE);
            } else {
                assert!(Real::is_nan(out.res.cov_cond_estimate));
            }
            assert_eq!(out.res.v_breakdown_column, 0);
            assert!(Real::is_nan(out.res.v_breakdown_pivot));
            if let Some(w) = &out.whitened {
                assert!(w.iter().all(|&v| Real::is_finite(v)));
            }
            if let Some(cov) = &out.covariance {
                let n = c.n;
                let accepted: Vec<bool> = (0..n).map(|j| out.pivots[..k].contains(&j)).collect();
                for i in 0..n {
                    for j in 0..n {
                        let v = cov[i + j * n];
                        if accepted[i] && accepted[j] {
                            assert!(Real::is_finite(v), "covariance ({i}, {j}) not finite");
                            assert_eq!(common::lsq::bits(v), common::lsq::bits(cov[j + i * n]));
                        } else {
                            assert!(
                                Real::is_nan(v),
                                "covariance ({i}, {j}) of a set-aside column"
                            );
                        }
                    }
                    if accepted[i] {
                        assert!(cov[i + i * n] > R::ZERO);
                    }
                }
            }
        }
        LsqStatus::Overflow => assert!(is_failure(out, LsqStatus::Overflow)),
        LsqStatus::CovarianceNotPositiveDefinite => {
            assert!(c.v.is_some());
            assert!(is_failure(out, LsqStatus::CovarianceNotPositiveDefinite));
            assert!((1..=c.m).contains(&out.res.v_breakdown_column));
            assert!(
                out.res.v_breakdown_pivot <= R::ZERO || !Real::is_finite(out.res.v_breakdown_pivot)
            );
            assert_eq!((out.res.rows_used, out.res.dof), (0, 0));
            assert!(Real::is_nan(out.res.cov_cond_estimate));
        }
        other => panic!("unexpected status {other:?}"),
    }
}

/// The covariance and the whitening (ROADMAP 7.5): every output requested on WELL, a GRADED run
/// with diagonal weights, the RANKDEF runs (set-aside columns) and the GLS runs (including the
/// `V` that is not positive definite), in f64 and double-double, meets the invariants of
/// `check_result`.
fn covariance_outputs_in<R: Real>() {
    for (table, base) in [
        ("lsq_well", "WELL-20X5-K1E1-R1E-3"),
        ("lsq_graded", "GRADED-20X5-K1E4-ROWS-SORTED"),
        ("lsq_rankdef", "RANKDEF-SUM"),
        ("lsq_rankdef", "RANKDEF-DUP"),
        ("lsq_rankdef", "RANKDEF-ZERO"),
        ("lsq_rankdef", "RANKDEF-ZW"),
        ("lsq_gls", "GLS-RHO0.5"),
        ("lsq_gls", "GLS-RHO0.9"),
        ("lsq_gls", "GLS-RHO0.999"),
        ("lsq_gls", "GLS-NOTPD"),
    ] {
        let c = Call::<R>::from_problem(&problem(table, base, R::NAME)).all_outputs();
        check_result(&c, &c.clone().run());
    }
}

/// Verifies: NUM-023, API-005
#[test]
fn covariance_outputs() {
    covariance_outputs_in::<f64>();
    covariance_outputs_in::<DoubleDouble>();
}

/// Whitening by `V = I` and `V = 4I` (self-consistency, exact): `R_V` is `I` or `2I` exactly, so
/// the whitened problem is `[A, b]` or `[A, b]/2` exactly, the equilibration absorbs the power of
/// two, and the solve must equal the unweighted one bit for bit: the same status, rank, pivots,
/// `x̂`, raw residuals and condition estimate; whitened residuals equal to the raw ones (halved
/// for `4I`), `rss` equal (divided by 4) and the covariance equal (times 4). On
/// WELL-20X5-K1E1-R1E-3 (full rank) and RANKDEF-SUM (rank deficient).
fn whitening_by_identity<R: Real>() {
    for (table, base) in [
        ("lsq_well", "WELL-20X5-K1E1-R1E-3"),
        ("lsq_rankdef", "RANKDEF-SUM"),
    ] {
        let plain = Call::<R>::from_problem(&problem(table, base, R::NAME)).all_outputs();
        let m = plain.m;
        let none = plain.clone().run();
        let none_cov = none.covariance.as_ref().unwrap();
        let none_res = none.residuals.as_ref().unwrap();
        for (scale, half) in [(R::ONE, R::ONE), (R::TWO * R::TWO, R::HALF)] {
            let mut c = plain.clone();
            c.v = Some(
                (0..m * m)
                    .map(|k| if k % m == k / m { scale } else { R::ZERO })
                    .collect(),
            );
            let c = c.all_outputs();
            let out = c.clone().run();
            check_result(&c, &out);
            assert_eq!(
                (out.res.status, out.res.rank, out.res.rows_used, out.res.dof),
                (
                    none.res.status,
                    none.res.rank,
                    none.res.rows_used,
                    none.res.dof
                ),
                "{base}"
            );
            assert_eq!(out.pivots, none.pivots, "{base}");
            assert!(common::lsq::same_bits(&out.x, &none.x), "{base}: x");
            assert!(
                common::lsq::same_bits(out.residuals.as_ref().unwrap(), none_res),
                "{base}: residuals"
            );
            let halved: Vec<R> = none_res.iter().map(|&r| r * half).collect();
            assert!(
                common::lsq::same_bits(out.whitened.as_ref().unwrap(), &halved),
                "{base}: whitened residuals"
            );
            let quarter = half * half;
            assert_eq!(
                common::lsq::bits(out.res.rss),
                common::lsq::bits(none.res.rss * quarter),
                "{base}: rss"
            );
            assert_eq!(
                common::lsq::bits(out.res.cond_estimate),
                common::lsq::bits(none.res.cond_estimate),
                "{base}: condition estimate"
            );
            // The covariance times the scale, bit for bit; the NaN entries of the set-aside
            // columns NaN in both (a product does not keep a NaN's bits in every backend).
            let cov = out.covariance.as_ref().unwrap();
            assert!(
                cov.iter().zip(none_cov).all(|(&v, &w)| {
                    if Real::is_nan(w) {
                        Real::is_nan(v)
                    } else {
                        common::lsq::bits(v) == common::lsq::bits(w * scale)
                    }
                }),
                "{base}: covariance"
            );
        }
    }
}

/// Verifies: NUM-021, NUM-023, NUM-026
#[test]
fn whitening_by_a_multiple_of_the_identity() {
    whitening_by_identity::<f64>();
    whitening_by_identity::<DoubleDouble>();
}

/// The TRENDHARM m = 512 run of `num021_num022_least_squares.rs` meets the invariants too (a
/// large, weighted-free run).
///
/// Verifies: NUM-022, API-005
#[test]
fn trendharm_result_invariants() {
    let p = lsq_table("lsq_trendharm")
        .into_iter()
        .find(LsqProblem::has_residual)
        .unwrap();
    let p = with_trendharm_design(p);
    let c = Call::<f64>::from_problem(&p).all_outputs();
    check_result(&c, &c.clone().run());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Any finite input gets a status and the invariants of its status (no panic), with and
    /// without diagonal weights (some of them zero), in f64 and double-double; since ROADMAP 7.5
    /// with the covariance requested.
    ///
    /// Verifies: API-005, NUM-022
    #[test]
    fn any_input_gets_a_status(
        m in 1_usize..9,
        n in 1_usize..6,
        entries in proptest::collection::vec(
            (-8.0..8.0_f64, -60_i32..60).prop_map(|(x, e)| x * Real::powi(2.0, e)),
            48,
        ),
        rhs in proptest::collection::vec(-8.0..8.0_f64, 8),
        weights in proptest::option::of(proptest::collection::vec(
            prop_oneof![Just(0.0_f64), (0.0..8.0_f64)], 8)),
        zero_column in proptest::option::of(0_usize..6),
    ) {
        let mut a: Vec<f64> = entries[..m * n].to_vec();
        if let Some(j) = zero_column.filter(|&j| j < n) {
            for i in 0..m {
                a[i + j * m] = 0.0;
            }
        }
        let b = rhs[..m].to_vec();
        let w = weights.map(|w| w[..m].to_vec());
        for_backend::<f64>(&a, m, n, &b, w.as_deref());
        for_backend::<DoubleDouble>(&a, m, n, &b, w.as_deref());
    }
}

fn for_backend<R: Real>(a: &[f64], m: usize, n: usize, b: &[f64], w: Option<&[f64]>) {
    let conv = |v: &[f64]| v.iter().map(|&x| R::from_f64(x)).collect::<Vec<R>>();
    let c = Call::<R> {
        a: conv(a),
        m,
        n,
        b: conv(b),
        w: w.map(conv),
        v: None,
        options: LsqOptions::default(),
        x_len: n,
        pivots_len: n,
        residuals_len: Some(m),
        whitened_len: None,
        covariance_len: Some(n * n),
        reals_short: 0,
        indices_short: 0,
    };
    let out = c.clone().run();
    check_result(&c, &out);
}
