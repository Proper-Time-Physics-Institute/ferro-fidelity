// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The behaviour of `cholesky` and `cholesky_solve` (ROADMAP sub-step 7.3; API-005, NUM-024), in
//! f64 and double-double: the Cholesky parts of the exact behaviour rows of
//! `tests/vectors/least-squares.toml`, and the guarantees of ADR-0011 (Error model, Overflow, API)
//! that no row states with a number.
//!
//! Rows evaluated in full here: `LSQ-BEHAV-NONFINITE-CHOL-MISMATCHES`,
//! `LSQ-BEHAV-OVERFLOW-SOLVE-MISMATCHES` and, with the least-squares runs added by ROADMAP 7.4,
//! `LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES`; and, with the least-squares runs of 7.4 and the eigen
//! runs of 7.6, `LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES` and `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{Bound, CholProblem, chol_problems, matrix};
use ferro_fidelity_lsq::{
    CholeskyResult, CholeskyStatus, DoubleDouble, Real, SolveStatus, cholesky, cholesky_solve,
    cholesky_work_len,
};
use proptest::prelude::*;

/// The bits of a backend value (both words), NaN payloads included.
fn bits<R: Real>(x: R) -> (u64, u64) {
    let (h, l) = x.to_parts();
    (h.to_bits(), l.to_bits())
}

fn same_bits<R: Real>(a: &[R], b: &[R]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| bits(x) == bits(y))
}

/// The problem `name` (with its precision suffix) of `lsq_chol.csv`.
fn problem(name: &str) -> CholProblem {
    chol_problems()
        .into_iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no problem {name}"))
}

/// The Pascal problem of order 4 named by the behaviour rows (`CHOL-PASCAL-N4`, precision BOTH).
fn pascal4() -> CholProblem {
    problem("CHOL-PASCAL-N4-BOTH")
}

/// The factor of a problem, and the problem's `b`, in backend `R`.
fn factor<R: Real>(p: &CholProblem) -> (Vec<R>, Vec<R>) {
    let mut a = matrix::<R>(p);
    let mut work = vec![R::ZERO; cholesky_work_len(p.n)];
    let res = cholesky(&mut a, p.n, &mut work);
    assert_eq!(res.status, CholeskyStatus::Factored);
    let b = p.b.iter().map(|&v| common::input::<R>(v)).collect();
    (a, b)
}

fn non_finite<R: Real>() -> [R; 3] {
    [
        R::from_f64(f64::NAN),
        R::from_f64(f64::INFINITY),
        R::from_f64(f64::NEG_INFINITY),
    ]
}

/// The mismatches of `LSQ-BEHAV-NONFINITE-CHOL-MISMATCHES` in backend `R`.
fn nonfinite_mismatches<R: Real>() -> usize {
    let p = pascal4();
    let n = p.n;
    let mut mismatches = 0;
    // cholesky with a[0, 0], then a[0, 3], replaced in turn by NaN, +inf and -inf.
    for (i, j) in [(0, 0), (0, n - 1)] {
        for v in non_finite::<R>() {
            let mut a = matrix::<R>(&p);
            a[i + j * n] = v;
            let before = a.clone();
            let mut work = vec![R::ZERO; cholesky_work_len(n)];
            let res = cholesky(&mut a, n, &mut work);
            if res.status != CholeskyStatus::NonFiniteInput || !same_bits(&a, &before) {
                mismatches += 1;
            }
        }
    }
    // cholesky_solve with the factor of CHOL-PASCAL-N4 and b[0] = NaN, +inf, -inf.
    let (r, b) = factor::<R>(&p);
    for v in non_finite::<R>() {
        let mut x = b.clone();
        x[0] = v;
        let before = x.clone();
        if cholesky_solve(&r, n, &mut x) != SolveStatus::NonFiniteInput || !same_bits(&x, &before) {
            mismatches += 1;
        }
    }
    mismatches
}

/// LSQ-BEHAV-NONFINITE-CHOL-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-024, API-005
#[test]
fn nonfinite_cholesky_inputs() {
    let row = Bound::load("LSQ-BEHAV-NONFINITE-CHOL-MISMATCHES");
    let m = nonfinite_mismatches::<f64>() + nonfinite_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The Cholesky mismatches of LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES in backend `R`: `cholesky` and
/// `cholesky_solve` with `n = 0` report `InvalidInput`.
fn zero_dimension_mismatches<R: Real>() -> usize {
    let mut mismatches = 0;
    let mut a: Vec<R> = Vec::new();
    let mut work: Vec<R> = Vec::new();
    if cholesky(&mut a, 0, &mut work).status != CholeskyStatus::InvalidInput {
        mismatches += 1;
    }
    let mut b: Vec<R> = Vec::new();
    if cholesky_solve(&a, 0, &mut b) != SolveStatus::InvalidInput {
        mismatches += 1;
    }
    mismatches
}

/// LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES, every run of the row: the Cholesky runs, (ROADMAP 7.4)
/// the least-squares runs and (ROADMAP 7.6) the eigen runs, f64 and double-double.
///
/// Verifies: NUM-024, NUM-021, NUM-025, API-005
#[test]
fn zero_dimension_cholesky_runs() {
    let row = Bound::load("LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES");
    let m = zero_dimension_mismatches::<f64>()
        + zero_dimension_mismatches::<DoubleDouble>()
        + common::lsq::zero_dimension_lsq_mismatches::<f64>()
        + common::lsq::zero_dimension_lsq_mismatches::<DoubleDouble>()
        + common::eig::zero_dimension_eig_mismatches::<f64>()
        + common::eig::zero_dimension_eig_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The Cholesky mismatches of LSQ-BEHAV-WRONG-LENGTH-MISMATCHES in backend `R`, on
/// CHOL-PASCAL-N4: `cholesky` with `a.len() = n² − 1`, `cholesky_solve` with `r.len() = n² − 1`
/// or `b.len() = n − 1` report `InvalidInput` (no panic) and leave the slices untouched.
fn wrong_length_mismatches<R: Real>() -> usize {
    let p = pascal4();
    let n = p.n;
    let mut mismatches = 0;
    let mut a = matrix::<R>(&p);
    a.pop();
    let before = a.clone();
    let mut work = vec![R::ZERO; cholesky_work_len(n)];
    if cholesky(&mut a, n, &mut work).status != CholeskyStatus::InvalidInput
        || !same_bits(&a, &before)
    {
        mismatches += 1;
    }
    let (r, b) = factor::<R>(&p);
    let mut short_r = r.clone();
    short_r.pop();
    let mut x = b.clone();
    if cholesky_solve(&short_r, n, &mut x) != SolveStatus::InvalidInput || !same_bits(&x, &b) {
        mismatches += 1;
    }
    let mut short_b = b.clone();
    short_b.pop();
    let before = short_b.clone();
    if cholesky_solve(&r, n, &mut short_b) != SolveStatus::InvalidInput
        || !same_bits(&short_b, &before)
    {
        mismatches += 1;
    }
    mismatches
}

/// LSQ-BEHAV-WRONG-LENGTH-MISMATCHES, every run of the row: the Cholesky runs, (ROADMAP 7.4 and
/// 7.5) the least-squares runs and (ROADMAP 7.6) the eigen runs, f64 and double-double.
///
/// Verifies: NUM-024, NUM-021, NUM-025, API-005
#[test]
fn wrong_length_cholesky_runs() {
    let row = Bound::load("LSQ-BEHAV-WRONG-LENGTH-MISMATCHES");
    let m = wrong_length_mismatches::<f64>()
        + wrong_length_mismatches::<DoubleDouble>()
        + common::lsq::wrong_length_lsq_mismatches::<f64>()
        + common::lsq::wrong_length_lsq_mismatches::<DoubleDouble>()
        + common::eig::wrong_length_eig_mismatches::<f64>()
        + common::eig::wrong_length_eig_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The Cholesky mismatch of LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES in backend `R`: `cholesky` on
/// CHOL-PASCAL-N4 with `work.len() = cholesky_work_len(n) − 1` reports `WorkspaceTooSmall` with
/// `a` untouched.
fn workspace_short_mismatches<R: Real>() -> usize {
    let p = pascal4();
    let n = p.n;
    let mut a = matrix::<R>(&p);
    let before = a.clone();
    let mut work = vec![R::ZERO; cholesky_work_len(n) - 1];
    let res = cholesky(&mut a, n, &mut work);
    usize::from(res.status != CholeskyStatus::WorkspaceTooSmall || !same_bits(&a, &before))
}

/// LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES, every run of the row: the Cholesky runs and (ROADMAP
/// 7.4) the least-squares runs, f64 and double-double.
///
/// Verifies: NUM-024, NUM-021, API-005
#[test]
fn workspace_short_cholesky_runs() {
    let row = Bound::load("LSQ-BEHAV-WORKSPACE-SHORT-MISMATCHES");
    let m = workspace_short_mismatches::<f64>()
        + workspace_short_mismatches::<DoubleDouble>()
        + common::lsq::workspace_short_lsq_mismatches::<f64>()
        + common::lsq::workspace_short_lsq_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// The mismatch of LSQ-BEHAV-OVERFLOW-SOLVE-MISMATCHES in backend `R`: `cholesky_solve` with the
/// factor of diag(2⁻¹⁰²², 1) and b = (2⁶⁰⁰, 1) (`y_1 = 2¹¹¹¹` overflows) reports `Overflow` with
/// `b` NaN.
fn overflow_solve_mismatches<R: Real>() -> usize {
    let mut a = [R::from_f64(f64::MIN_POSITIVE), R::ZERO, R::ZERO, R::ONE];
    let mut work = [R::ZERO; 4];
    let res = cholesky(&mut a, 2, &mut work);
    let mut b = [Real::powi(R::TWO, 600), R::ONE];
    let st = cholesky_solve(&a, 2, &mut b);
    usize::from(
        res.status != CholeskyStatus::Factored
            || st != SolveStatus::Overflow
            || !b.iter().all(|&v| Real::is_nan(v)),
    )
}

/// LSQ-BEHAV-OVERFLOW-SOLVE-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-024, API-005
#[test]
fn overflow_in_solve() {
    let row = Bound::load("LSQ-BEHAV-OVERFLOW-SOLVE-MISMATCHES");
    let m = overflow_solve_mismatches::<f64>() + overflow_solve_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

// --- guarantees without a numeric row (ADR-0011: Error model, Overflow, API) --------------------

/// A breakdown leaves the diagonal entry of the failing column and every later column untouched,
/// and the earlier columns hold the factor of the leading block (CHOL-INDEF-N6: column 4).
fn breakdown_leaves_later_columns<R: Real>() {
    let p = problem("CHOL-INDEF-N6-BOTH");
    let n = p.n;
    let mut a = matrix::<R>(&p);
    let before = a.clone();
    let mut work = vec![R::ZERO; cholesky_work_len(n)];
    let res = cholesky(&mut a, n, &mut work);
    assert_eq!(res.status, CholeskyStatus::NotPositiveDefinite);
    let j = res.column - 1;
    assert_eq!(bits(a[j + j * n]), bits(before[j + j * n]));
    assert!(same_bits(&a[(j + 1) * n..], &before[(j + 1) * n..]));
    assert!(res.min_pivot_ratio.is_nan() && res.cond_estimate.is_nan());
    assert_eq!(res.estimator_iterations, 0);
    // The factor of the leading block solves its own systems.
    let mut x = vec![R::ONE; j];
    let mut lead = vec![R::ZERO; j * j];
    for c in 0..j {
        for r in 0..=c {
            lead[r + c * j] = a[r + c * n];
        }
    }
    assert_eq!(cholesky_solve(&lead, j, &mut x), SolveStatus::Solved);
}

/// Verifies: NUM-024, API-005
#[test]
fn breakdown_leaves_later_columns_untouched() {
    breakdown_leaves_later_columns::<f64>();
    breakdown_leaves_later_columns::<DoubleDouble>();
}

/// A pivot that is not finite: A = [[2⁻¹⁰⁰⁰, 2¹⁰⁰⁰], [·, 1]] (determinant negative, so not
/// positive definite) gives `r_11 = 2⁻⁵⁰⁰`, `r_12 = 2¹⁵⁰⁰ = ∞` and a non-finite `d_2`, which
/// ADR-0011 F1 reports as `NotPositiveDefinite` at column 2 with that pivot (never `Overflow`).
fn non_finite_pivot<R: Real>() {
    let big = Real::powi(R::TWO, 1000);
    let mut a = [R::ONE / big, R::from_f64(f64::NAN), big, R::ONE];
    let mut work = [R::ZERO; 4];
    let res = cholesky(&mut a, 2, &mut work);
    assert_eq!(res.status, CholeskyStatus::NotPositiveDefinite);
    assert_eq!(res.column, 2);
    assert!(!Real::is_finite(res.pivot));
    assert!(res.cond_estimate.is_nan() && res.min_pivot_ratio.is_nan());
    assert_eq!(res.estimator_iterations, 0);
}

/// A non-finite pivot `d_j` stops the factorization with `NotPositiveDefinite`, reporting `j` and
/// `d_j` (ADR-0011 F1).
///
/// Verifies: NUM-024, API-005
#[test]
fn non_finite_pivot_is_not_positive_definite() {
    non_finite_pivot::<f64>();
    non_finite_pivot::<DoubleDouble>();
}

/// An overflow of the condition estimate after a completed factorization:
/// A = diag(2¹⁰⁰⁰, 2⁻³⁰), ‖A‖₁‖A⁻¹‖₁ = 2¹⁰³⁰, is `Overflow` with column 0 (never a `Factored`
/// result with a non-finite field), and `a` holds the factor.
fn overflow_in_estimate<R: Real>() {
    let mut a = [
        Real::powi(R::TWO, 1000),
        R::ZERO,
        R::ZERO,
        Real::powi(R::TWO, -30),
    ];
    let mut work = [R::ZERO; 4];
    let res = cholesky(&mut a, 2, &mut work);
    assert_eq!(res.status, CholeskyStatus::Overflow);
    assert_eq!(res.column, 0);
    assert!(res.pivot.is_nan() && res.cond_estimate.is_nan());
    assert_eq!(a[0], Real::powi(R::TWO, 500));
    assert_eq!(a[3], Real::powi(R::TWO, -15));
}

/// Verifies: NUM-024, API-005
#[test]
fn overflow_in_the_condition_estimate_is_reported() {
    overflow_in_estimate::<f64>();
    overflow_in_estimate::<DoubleDouble>();
}

/// `cholesky_solve` rejects a factor that no `Factored` run returns: a zero, negative or
/// non-finite diagonal entry, or a non-finite entry above the diagonal; `b` untouched.
fn solve_rejects_bad_factors<R: Real>() {
    let (r, b) = factor::<R>(&pascal4());
    let n = 4;
    let bad: [(usize, R); 6] = [
        (0, R::ZERO),
        (n + 1, -R::ONE),
        (2 * n + 2, R::from_f64(f64::NAN)),
        (3 * n + 3, R::from_f64(f64::INFINITY)),
        (n, R::from_f64(f64::NAN)),
        (3 * n + 1, R::from_f64(f64::NEG_INFINITY)),
    ];
    for (k, v) in bad {
        let mut rr = r.clone();
        rr[k] = v;
        let mut x = b.clone();
        assert_eq!(
            cholesky_solve(&rr, n, &mut x),
            SolveStatus::InvalidInput,
            "entry {k}"
        );
        assert!(same_bits(&x, &b));
    }
    // The strict lower triangle is not read.
    let mut rr = r.clone();
    rr[1] = R::from_f64(f64::NAN);
    let mut x = b.clone();
    assert_eq!(cholesky_solve(&rr, n, &mut x), SolveStatus::Solved);
}

/// Verifies: NUM-024, API-005
#[test]
fn solve_rejects_factors_no_factored_run_returns() {
    solve_rejects_bad_factors::<f64>();
    solve_rejects_bad_factors::<DoubleDouble>();
}

/// The guaranteed behaviour on an arbitrary input: a status for every input, no panic; a
/// `Factored` result has finite fields, a finite upper triangle and the strict lower triangle
/// untouched; `NotPositiveDefinite` reports a finite pivot `≤ 0` (in this domain) and a column in
/// `1..=n`; a solve
/// with the factor is `Solved` with a finite `b` or `Overflow` with `b` NaN.
fn check_any<R: Real>(n: usize, entries: &[f64], rhs: &[f64], spoil: Option<usize>) {
    let mut a: Vec<R> = entries.iter().map(|&v| R::from_f64(v)).collect();
    if let Some(k) = spoil {
        a[k % (n * n)] = R::from_f64(f64::NAN);
    }
    let before = a.clone();
    let mut work = vec![R::ZERO; cholesky_work_len(n)];
    let res: CholeskyResult<R> = cholesky(&mut a, n, &mut work);
    for j in 0..n {
        for i in j + 1..n {
            assert_eq!(bits(a[i + j * n]), bits(before[i + j * n]));
        }
    }
    match res.status {
        CholeskyStatus::Factored => {
            assert_eq!(res.column, 0);
            assert!(Real::is_finite(res.min_pivot_ratio) && Real::is_finite(res.cond_estimate));
            assert!((1..=5).contains(&res.estimator_iterations));
            for j in 0..n {
                for i in 0..=j {
                    assert!(Real::is_finite(a[i + j * n]));
                }
            }
            let mut b: Vec<R> = rhs.iter().take(n).map(|&v| R::from_f64(v)).collect();
            match cholesky_solve(&a, n, &mut b) {
                SolveStatus::Solved => assert!(b.iter().all(|&v| Real::is_finite(v))),
                SolveStatus::Overflow => assert!(b.iter().all(|&v| Real::is_nan(v))),
                other => panic!("solve status {other:?} with a Factored factor"),
            }
        }
        CholeskyStatus::NotPositiveDefinite => {
            assert!((1..=n).contains(&res.column));
            // Within this test's domain (|entries| < 8·2⁶⁰, n ≤ 6) no sum of r_pj² can overflow, so
            // the pivot is finite and ≤ 0; a NaN or infinite pivot here would be a defect. The
            // non-finite case is covered by `non_finite_pivot_is_not_positive_definite`.
            assert!(Real::is_finite(res.pivot) && res.pivot <= R::ZERO);
        }
        CholeskyStatus::NonFiniteInput => {
            assert!(spoil.is_some());
            assert!(same_bits(&a, &before));
        }
        CholeskyStatus::Overflow => {
            assert!(res.cond_estimate.is_nan());
        }
        other => panic!("unexpected status {other:?}"),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Verifies: API-005, NUM-024
    #[test]
    fn any_input_gets_a_status(
        n in 1_usize..7,
        entries in proptest::collection::vec(
            (-8.0..8.0_f64, -60_i32..60).prop_map(|(x, e)| x * Real::powi(2.0, e)),
            36,
        ),
        rhs in proptest::collection::vec(-8.0..8.0_f64, 6),
        spoil in proptest::option::of(0_usize..36),
    ) {
        let entries = &entries[..n * n];
        // A symmetric diagonal shift makes most draws positive definite.
        let mut e = entries.to_vec();
        for i in 0..n {
            e[i + i * n] = e[i + i * n].abs() * 8.0;
        }
        check_any::<f64>(n, &e, &rhs, spoil);
        check_any::<DoubleDouble>(n, &e, &rhs, spoil);
        check_any::<f64>(n, entries, &rhs, spoil);
        check_any::<DoubleDouble>(n, entries, &rhs, spoil);
    }
}
