// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The behaviour of `symmetric_eigen` (ROADMAP sub-step 7.6; API-005, NUM-025), in f64 and
//! double-double: the eigen behaviour rows of `tests/vectors/least-squares.toml` and the
//! guarantees of ADR-0011 (G1, Error model, Overflow, API) that no row states with a number.
//!
//! Rows evaluated in full here: `LSQ-BEHAV-EIG-TOO-LARGE-MISMATCHES`,
//! `LSQ-BEHAV-EIG-SWEEP-CAP-MISMATCHES`, `LSQ-BEHAV-EIG-DIAGONAL-MISMATCHES`,
//! `LSQ-BEHAV-EIG-N1-MISMATCHES`, `LSQ-BEHAV-EIG-ZETA-INF-MISMATCHES`,
//! `LSQ-BEHAV-NONFINITE-EIG-MISMATCHES` and `LSQ-BEHAV-OVERFLOW-JACOBI-MISMATCHES`. The eigen runs
//! of `LSQ-BEHAV-ZERO-DIMENSION-MISMATCHES` and `LSQ-BEHAV-WRONG-LENGTH-MISMATCHES` are counted
//! with the rest of those rows in `api005_num024_cholesky_behaviour.rs`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::Bound;
use common::eig::{EigProblem, eig_problem, eig_problems, same_bits};
use ferro_fidelity_lsq::{
    DoubleDouble, EigenOptions, EigenResult, EigenStatus, MAX_EIGEN_ORDER, Real, symmetric_eigen,
};
use proptest::prelude::*;

/// A run on `a` (order `n`) with eigenvectors and the given options; returns the result, the
/// values, the vectors and the matrix after the run.
fn eig<R: Real>(a: &[R], n: usize, o: EigenOptions) -> (EigenResult<R>, Vec<R>, Vec<R>, Vec<R>) {
    let mut a = a.to_vec();
    let mut values = vec![R::ZERO; n];
    let mut vectors = vec![R::ZERO; n * n];
    let res = symmetric_eigen(&mut a, n, &mut values, Some(&mut vectors), &o);
    (res, values, vectors, a)
}

fn default_run<R: Real>(p: &EigProblem) -> (EigenResult<R>, Vec<R>, Vec<R>, Vec<R>) {
    eig(&p.matrix::<R>(), p.n, EigenOptions::default())
}

/// The identity of order `n` as backend values.
fn identity<R: Real>(n: usize) -> Vec<R> {
    (0..n * n)
        .map(|k| {
            if k / n == k - (k / n) * n {
                R::ONE
            } else {
                R::ZERO
            }
        })
        .collect()
}

/// `LSQ-BEHAV-EIG-TOO-LARGE-MISMATCHES` in backend `R`: the 65 × 65 identity reports
/// `DimensionTooLarge` with every slice untouched.
fn too_large_mismatches<R: Real>() -> usize {
    let n = MAX_EIGEN_ORDER + 1;
    let mut a = identity::<R>(n);
    let mut values = vec![R::from_f64(f64::NAN); n];
    let mut vectors = vec![R::from_f64(f64::NAN); n * n];
    let (a0, v0, w0) = (a.clone(), values.clone(), vectors.clone());
    let res = symmetric_eigen(
        &mut a,
        n,
        &mut values,
        Some(&mut vectors),
        &EigenOptions::default(),
    );
    usize::from(
        res.status != EigenStatus::DimensionTooLarge
            || !same_bits(&a, &a0)
            || !same_bits(&values, &v0)
            || !same_bits(&vectors, &w0),
    )
}

/// LSQ-BEHAV-EIG-TOO-LARGE-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-025, API-005
#[test]
fn order_above_the_cap_is_too_large() {
    let row = Bound::load("LSQ-BEHAV-EIG-TOO-LARGE-MISMATCHES");
    let m = too_large_mismatches::<f64>() + too_large_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// `LSQ-BEHAV-EIG-SWEEP-CAP-MISMATCHES` in backend `R`: EIG-TRIDIAG121-N8 with a cap of 1 sweep
/// reports `SweepLimit` with 1 sweep.
fn sweep_cap_mismatches<R: Real>() -> usize {
    let p = eig_problem("EIG-TRIDIAG121-N8-BOTH");
    let o = EigenOptions {
        max_sweeps: Some(1),
    };
    let (res, ..) = eig(&p.matrix::<R>(), p.n, o);
    usize::from(res.status != EigenStatus::SweepLimit || res.sweeps != 1)
}

/// LSQ-BEHAV-EIG-SWEEP-CAP-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-025, API-005
#[test]
fn sweep_cap_of_one() {
    let row = Bound::load("LSQ-BEHAV-EIG-SWEEP-CAP-MISMATCHES");
    let m = sweep_cap_mismatches::<f64>() + sweep_cap_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// `LSQ-BEHAV-EIG-DIAGONAL-MISMATCHES` in backend `R`: EIG-DIAG-N6 reports `Converged`, 0
/// rotations, 1 sweep, the diagonal sorted ascending (bitwise) and the permuted identity.
fn diagonal_mismatches<R: Real>() -> usize {
    let p = eig_problem("EIG-DIAG-N6-BOTH");
    let n = p.n;
    let a = p.matrix::<R>();
    let (res, values, vectors, _) = default_run::<R>(&p);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i + i * n].total_cmp(&a[j + j * n]));
    let want_values: Vec<R> = order.iter().map(|&i| a[i + i * n]).collect();
    let mut want_vectors = vec![R::ZERO; n * n];
    for (k, &i) in order.iter().enumerate() {
        want_vectors[i + k * n] = R::ONE;
    }
    usize::from(
        res.status != EigenStatus::Converged
            || res.rotations != 0
            || res.sweeps != 1
            || !same_bits(&values, &want_values)
            || !same_bits(&vectors, &want_vectors),
    )
}

/// LSQ-BEHAV-EIG-DIAGONAL-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-025, API-005
#[test]
fn diagonal_matrix_needs_no_rotation() {
    let row = Bound::load("LSQ-BEHAV-EIG-DIAGONAL-MISMATCHES");
    let m = diagonal_mismatches::<f64>() + diagonal_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// `LSQ-BEHAV-EIG-N1-MISMATCHES` in backend `R`: EIG-N1 reports `Converged`, 0 rotations, the
/// eigenvalue equal to the input bitwise and the eigenvector (1).
fn n1_mismatches<R: Real>() -> usize {
    let p = eig_problem("EIG-N1-BOTH");
    let a = p.matrix::<R>();
    let (res, values, vectors, _) = default_run::<R>(&p);
    usize::from(
        res.status != EigenStatus::Converged
            || res.rotations != 0
            || !same_bits(&values, &a)
            || !same_bits(&vectors, &[R::ONE]),
    )
}

/// LSQ-BEHAV-EIG-N1-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-025, API-005
#[test]
fn order_one() {
    let row = Bound::load("LSQ-BEHAV-EIG-N1-MISMATCHES");
    let m = n1_mismatches::<f64>() + n1_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// `LSQ-BEHAV-EIG-ZETA-INF-MISMATCHES` in backend `R`: H = [[0, 2⁻¹⁰⁰⁰], [2⁻¹⁰⁰⁰, 2¹⁰⁰⁰]]
/// (ζ = 2¹⁰⁰⁰/(2·2⁻¹⁰⁰⁰) overflows) reports `Converged` (not `Overflow`) with t = 0: the
/// eigenvalues exactly 0 and 2¹⁰⁰⁰, the eigenvectors the identity.
fn zeta_inf_mismatches<R: Real>() -> usize {
    let big = Real::powi(R::TWO, 1000);
    let tiny = Real::powi(R::TWO, -1000);
    let a = [R::ZERO, R::from_f64(f64::NAN), tiny, big];
    let (res, values, vectors, _) = eig(&a, 2, EigenOptions::default());
    usize::from(
        res.status != EigenStatus::Converged
            || !same_bits(&values, &[R::ZERO, big])
            || !same_bits(&vectors, &identity::<R>(2)),
    )
}

/// LSQ-BEHAV-EIG-ZETA-INF-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-025, API-005
#[test]
fn infinite_zeta_gives_no_rotation_angle() {
    let row = Bound::load("LSQ-BEHAV-EIG-ZETA-INF-MISMATCHES");
    let m = zeta_inf_mismatches::<f64>() + zeta_inf_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// `LSQ-BEHAV-NONFINITE-EIG-MISMATCHES` in backend `R`: EIG-N2 with h[0, 0], then h[0, 1],
/// replaced in turn by NaN, +∞ and −∞ reports `NonFiniteInput` (and, by the documented contract,
/// leaves every slice untouched).
fn nonfinite_mismatches<R: Real>() -> usize {
    let p = eig_problem("EIG-N2-BOTH");
    let n = p.n;
    let mut mismatches = 0;
    for k in [0, n] {
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut a = p.matrix::<R>();
            a[k] = R::from_f64(v);
            let mut values = vec![R::ZERO; n];
            let mut vectors = vec![R::ZERO; n * n];
            let a0 = a.clone();
            let res = symmetric_eigen(
                &mut a,
                n,
                &mut values,
                Some(&mut vectors),
                &EigenOptions::default(),
            );
            mismatches += usize::from(
                res.status != EigenStatus::NonFiniteInput
                    || !same_bits(&a, &a0)
                    || !same_bits(&values, &[R::ZERO; 2])
                    || !same_bits(&vectors, &[R::ZERO; 4]),
            );
        }
    }
    mismatches
}

/// LSQ-BEHAV-NONFINITE-EIG-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-025, API-005
#[test]
fn nonfinite_eigen_inputs() {
    let row = Bound::load("LSQ-BEHAV-NONFINITE-EIG-MISMATCHES");
    let m = nonfinite_mismatches::<f64>() + nonfinite_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

/// `LSQ-BEHAV-OVERFLOW-JACOBI-MISMATCHES` in backend `R`: H = [[2¹⁰²³, 2¹⁰²³], [2¹⁰²³, 2¹⁰²³]]
/// (ζ = 0, t = 1, `h_jj + t·h_ij = 2¹⁰²⁴` overflows) reports `Overflow` (and, by the documented
/// contract, NaN values and vectors).
fn overflow_mismatches<R: Real>() -> usize {
    let e = Real::powi(R::TWO, 1023); // lint: allow-literal(the input 2^1023 stated in the row's quantity)
    let a = [e, R::from_f64(f64::NAN), e, e];
    let (res, values, vectors, _) = eig(&a, 2, EigenOptions::default());
    usize::from(
        res.status != EigenStatus::Overflow
            || !values.iter().chain(&vectors).all(|&x| Real::is_nan(x))
            || !Real::is_nan(res.off_measure),
    )
}

/// LSQ-BEHAV-OVERFLOW-JACOBI-MISMATCHES, f64 and double-double.
///
/// Verifies: NUM-025, API-005
#[test]
fn overflow_in_a_rotation() {
    let row = Bound::load("LSQ-BEHAV-OVERFLOW-JACOBI-MISMATCHES");
    let m = overflow_mismatches::<f64>() + overflow_mismatches::<DoubleDouble>();
    assert_eq!(m, row.exact_integer(), "{}", row.id);
}

// --- guarantees without a numeric row (ADR-0011: G1, Error model, API) -------------------------

/// Without eigenvectors the run is the same: the same status, sweeps, rotations, off-diagonal
/// measure and values, bitwise (the eigenvector update never feeds back into `H`), on every
/// problem of the table; and an eigenvector slice shorter than `n²` is `InvalidInput` with every
/// slice untouched.
fn vectors_are_optional<R: Real>() {
    let tag = if R::NAME == "f64" { "F64" } else { "DD" };
    for p in eig_problems().into_iter().filter(|p| p.runs_in(tag)) {
        let n = p.n;
        let (res, values, _, a_after) = default_run::<R>(&p);
        let mut a = p.matrix::<R>();
        let mut v2 = vec![R::ZERO; n];
        let res2 = symmetric_eigen(&mut a, n, &mut v2, None, &EigenOptions::default());
        assert_eq!(res.status, res2.status, "{}", p.name);
        assert_eq!(
            (res.sweeps, res.rotations),
            (res2.sweeps, res2.rotations),
            "{}",
            p.name
        );
        assert!(
            same_bits(&[res.off_measure], &[res2.off_measure]),
            "{}",
            p.name
        );
        assert!(same_bits(&values, &v2), "{}", p.name);
        assert!(same_bits(&a, &a_after), "{}", p.name);

        let mut a = p.matrix::<R>();
        let mut values = vec![R::ZERO; n];
        let mut short = vec![R::ZERO; n * n - 1];
        let (a0, w0) = (a.clone(), short.clone());
        let res = symmetric_eigen(
            &mut a,
            n,
            &mut values,
            Some(&mut short),
            &EigenOptions::default(),
        );
        assert_eq!(res.status, EigenStatus::InvalidInput, "{}", p.name);
        assert!(same_bits(&a, &a0) && same_bits(&short, &w0), "{}", p.name);
        assert!(values.iter().all(|&x| x == R::ZERO), "{}", p.name);
    }
}

/// Verifies: NUM-025, API-005
#[test]
fn eigenvectors_are_optional() {
    vectors_are_optional::<f64>();
    vectors_are_optional::<DoubleDouble>();
}

/// A subnormal off-diagonal entry whose true `ζ` is moderate is rotated, never taken for an
/// overflowing `ζ` (ADR-0011, Overflow and G1): in double-double `1/(2h_ij)` overflows for
/// `|2h_ij| < 2⁻¹⁰²⁴` whatever `ζ`, and the run must not silently report `t = 0`.
///
/// * H = [[0, 2⁻¹⁰⁷⁴], [2⁻¹⁰⁷⁴, 0]]: ζ = 0, t = 1, c = s = 1/√2, so `Converged` with the
///   eigenvalues exactly ∓2⁻¹⁰⁷⁴ and the eigenvector matrix [[c, c], [−c, c]] (column-major
///   `[c, −c, c, c]`), exactly;
/// * H = [[0, 2⁻¹⁰⁶⁰], [2⁻¹⁰⁶⁰, 2·2⁻¹⁰⁶⁰]]: ζ = 1, eigenvalues (1 ∓ √2)·2⁻¹⁰⁶⁰, so `Converged`
///   with one negative eigenvalue, one above 2·2⁻¹⁰⁶⁰, and no eigenvector equal to a unit vector.
fn subnormal_off_diagonal<R: Real>() {
    let tiny = R::from_f64(f64::from_bits(1)); // 2^-1074, the least positive subnormal
    let nan = R::from_f64(f64::NAN);
    let (res, values, vectors, _) = eig(&[R::ZERO, nan, tiny, R::ZERO], 2, EigenOptions::default());
    assert_eq!(res.status, EigenStatus::Converged, "{}", R::NAME);
    assert!(values == [-tiny, tiny], "{}: {values:?}", R::NAME);
    let c = R::ONE / Real::sqrt(R::TWO);
    assert!(vectors == [c, -c, c, c], "{}: {vectors:?}", R::NAME);

    let h = R::from_f64(f64::from_bits(1 << 14)); // 2^-1060 = 2^14 · 2^-1074
    let (res, values, vectors, _) = eig(&[R::ZERO, nan, h, R::TWO * h], 2, EigenOptions::default());
    assert_eq!(res.status, EigenStatus::Converged, "{}", R::NAME);
    assert_eq!(res.rotations, 1, "{}", R::NAME);
    assert!(
        values[0] < R::ZERO && values[1] > R::TWO * h,
        "{}: {values:?}",
        R::NAME
    );
    assert!(
        vectors.iter().all(|&x| x != R::ZERO),
        "{}: {vectors:?}",
        R::NAME
    );
}

/// Verifies: NUM-025, API-005
#[test]
fn subnormal_off_diagonal_is_rotated() {
    subnormal_off_diagonal::<f64>();
    subnormal_off_diagonal::<DoubleDouble>();
}

/// Any finite symmetric input of order 1 to 8 (with NaN in the strict lower triangle, which must be
/// neither read nor written) gets a status; a `Converged` result has finite, ascending values, a
/// finite off-diagonal measure and finite eigenvectors.
fn check_any<R: Real>(n: usize, entries: &[f64], cap: u32) {
    let mut a = vec![R::from_f64(f64::NAN); n * n];
    let mut k = 0;
    for j in 0..n {
        for i in 0..=j {
            a[i + j * n] = R::from_f64(entries[k]);
            k += 1;
        }
    }
    let o = EigenOptions {
        max_sweeps: Some(cap),
    };
    let (res, values, vectors, after) = eig(&a, n, o);
    for j in 0..n {
        for i in j + 1..n {
            assert!(Real::is_nan(after[i + j * n]), "lower triangle written");
        }
    }
    assert!(res.sweeps <= cap);
    match res.status {
        EigenStatus::Converged => {
            assert!(Real::is_finite(res.off_measure));
            assert!(values.iter().chain(&vectors).all(|&x| Real::is_finite(x)));
            assert!(values.windows(2).all(|w| w[0] <= w[1]));
        }
        EigenStatus::SweepLimit | EigenStatus::Overflow => {}
        other => panic!("unexpected status {other:?}"),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Verifies: API-005, NUM-025
    #[test]
    fn any_input_gets_a_status(
        n in 1_usize..=8,
        entries in proptest::collection::vec(
            (-8.0..8.0_f64, -1000_i32..1000).prop_map(|(x, e)| x * Real::powi(2.0, e)),
            36,
        ),
        cap in 1_u32..=4,
    ) {
        check_any::<f64>(n, &entries, cap);
        check_any::<DoubleDouble>(n, &entries, cap);
    }
}
