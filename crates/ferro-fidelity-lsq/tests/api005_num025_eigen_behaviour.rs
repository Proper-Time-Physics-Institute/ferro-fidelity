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

/// The exact eigenvalues `[λ₋, λ₊]` of the symmetric 2 × 2 matrix [[a, b], [b, c]], rounded to `R`,
/// by the closed form `λ± = m ± r`, `m = (a + c)/2`, `r = √(((c − a)/2)² + b²)`, evaluated
/// independently of the Jacobi rotation. The entries are first scaled by the exact power of two
/// `2⁻¹⁰⁰⁰` (for the inputs used here, of magnitude 0 or above 2⁹⁹⁶, exact and leaving every
/// intermediate near 1, also clear of the subnormal reciprocals of a double-double division by a
/// number near the overflow threshold) and the root by the larger of its two terms; the final
/// rescaling by `2¹⁰⁰⁰` is exact, or not finite exactly when an eigenvalue is beyond the range.
fn closed_form_2x2<R: Real>(a: R, b: R, c: R) -> [R; 2] {
    let k = 1000;
    let (down, up) = (2.0_f64.powi(-k), 2.0_f64.powi(k));
    let (a, b, c) = (a.scale(down), b.scale(down), c.scale(down));
    let mid = a.scale(0.5) + c.scale(0.5);
    let half_diff = c.scale(0.5) - a.scale(0.5);
    let big = Real::max(Real::abs(half_diff), Real::abs(b));
    let r = if big == R::ZERO {
        R::ZERO
    } else {
        let (x, y) = (half_diff / big, b / big);
        big * Real::sqrt(x * x + y * y)
    };
    [(mid - r).scale(up), (mid + r).scale(up)]
}

/// `None` when the run on [[a, b], [b, c]] (upper triangle `[a, b, c]`, f64 inputs converted to
/// `R`) agrees with [`closed_form_2x2`], otherwise a description of the mismatch (ADR-0011,
/// Overflow and Error model): if both exact eigenvalues are representable, `Converged` with
/// `max |λ̂ − λ| ≤ 16·EPSILON·max |λ|` (the engineering target `S·n·u·‖H‖₂` with `S = 2` sweeps,
/// `n = 2`, `u ≤ 2.5·EPSILON`, plus the closed form's own rounding); otherwise `Overflow` with NaN
/// values and vectors, never `Converged`.
fn closed_form_mismatch<R: Real>(upper: [f64; 3]) -> Option<String> {
    let [a, b, c] = upper.map(R::from_f64);
    let want = closed_form_2x2(a, b, c);
    let (res, values, vectors, _) = eig(
        &[a, R::from_f64(f64::NAN), b, c],
        2,
        EigenOptions::default(),
    );
    let tag = format!(
        "{} {upper:?}: {res:?} {values:?}, closed form {want:?}",
        R::NAME
    );
    if want.iter().all(|&x| Real::is_finite(x)) {
        let norm = Real::max(Real::abs(want[0]), Real::abs(want[1]));
        let err = Real::max(
            Real::abs(values[0] - want[0]),
            Real::abs(values[1] - want[1]),
        );
        let tol = Real::powi(R::TWO, 4) * R::EPSILON;
        let within = err <= tol * norm; // false for a NaN error
        (res.status != EigenStatus::Converged || !within).then(|| format!("{tag}: error {err:?}"))
    } else {
        (res.status != EigenStatus::Overflow
            || !values.iter().chain(&vectors).all(|&x| Real::is_nan(x)))
        .then_some(tag)
    }
}

/// Finite entries whose `h_jj − h_ii` or `2h_ij` overflows (ADR-0011, Overflow and G1; the
/// review of PR #67): the rotation must still use the true `ζ`, and an eigenvalue beyond the range
/// must give `Overflow`, never a `Converged` run with wrong eigenvalues. Every input is checked
/// by [`closed_form_mismatch`] and every mismatch is reported.
///
/// * [0, 9.5e307, 1e307]: `2h_ij` overflows; the eigenvalues ≈ −9.01e307 and 1.0013e308 are
///   finite;
/// * [−1e308, 8e307, 1e308]: `h_jj − h_ii` overflows; the eigenvalues ≈ ±1.28e308 are finite;
/// * [0, 1e308, 1e300]: `2h_ij` overflows; the eigenvalues ≈ 5e299 ∓ 1e308 are finite;
/// * [−1.7e308, 1e300, 1.7e308]: `h_jj − h_ii` overflows; the eigenvalues ≈ ±1.7e308 are finite;
/// * [−1.6e308, 8.5e307, 1.6e308]: `h_jj − h_ii` overflows and the eigenvalues ≈ ±1.81e308 are
///   beyond the range: `Overflow`;
/// * [MAX, 1, MAX] and [−MAX, 1, MAX] (MAX the largest finite f64): the pair is skipped, the
///   eigenvalues are the diagonal, but the product of the roots of the diagonal in the
///   off-diagonal measure overflows (in double-double to NaN).
fn overflowing_rotation_operands<R: Real>() -> Vec<String> {
    [
        [0.0, 9.5e307, 1e307],  // lint: allow-literal(the review's first probe input)
        [-1e308, 8e307, 1e308], // lint: allow-literal(the review's second probe input)
        [0.0, 1e308, 1e300],    // lint: allow-literal(the review's third probe input)
        [-1.7e308, 1e300, 1.7e308], // lint: allow-literal(the review's double-double edge input)
        [-1.6e308, 8.5e307, 1.6e308], // lint: allow-literal(an input whose eigenvalues overflow)
        [f64::MAX, 1.0, f64::MAX],
        [-f64::MAX, 1.0, f64::MAX],
    ]
    .into_iter()
    .filter_map(closed_form_mismatch::<R>)
    .collect()
}

/// Verifies: NUM-025, API-005
#[test]
fn overflowing_rotation_operands_are_rescaled() {
    let mut failures = overflowing_rotation_operands::<f64>();
    failures.extend(overflowing_rotation_operands::<DoubleDouble>());
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The sort is stable on ties (ADR-0011, G1): H = diag(2, 1, 1) needs no rotation and gives the
/// values [1, 1, 2] with the eigenvector columns e₁, e₂, e₀ in that order (the two equal values
/// keep their original order).
fn tied_values_keep_their_order<R: Real>() {
    let n = 3;
    let mut a = vec![R::ZERO; n * n];
    a[0] = R::TWO;
    a[1 + n] = R::ONE;
    a[2 + 2 * n] = R::ONE;
    let (res, values, vectors, _) = eig(&a, n, EigenOptions::default());
    assert_eq!(res.status, EigenStatus::Converged, "{}", R::NAME);
    assert_eq!(res.rotations, 0, "{}", R::NAME);
    assert!(same_bits(&values, &[R::ONE, R::ONE, R::TWO]), "{}", R::NAME);
    let mut want = vec![R::ZERO; n * n];
    want[1] = R::ONE; // column 0 is e₁
    want[2 + n] = R::ONE; // column 1 is e₂
    want[2 * n] = R::ONE; // column 2 is e₀
    assert!(same_bits(&vectors, &want), "{}: {vectors:?}", R::NAME);
}

/// Verifies: NUM-025, API-005
#[test]
fn sort_is_stable_on_ties() {
    tied_values_keep_their_order::<f64>();
    tied_values_keep_their_order::<DoubleDouble>();
}

/// The pair-skip test is `|h_ij| ≤ tol·√|h_ii|·√|h_jj|`, inclusive (ADR-0011, G1): for
/// H = [[1, EPSILON], [EPSILON, 1]] the quantity equals the threshold exactly (`tol = EPSILON`),
/// so the pair is skipped: `Converged` after 1 sweep with 0 rotations and the input unchanged.
fn pair_at_the_threshold<R: Real>() {
    let e = R::EPSILON;
    let (res, values, vectors, after) = eig(
        &[R::ONE, R::from_f64(f64::NAN), e, R::ONE],
        2,
        EigenOptions::default(),
    );
    assert_eq!(res.status, EigenStatus::Converged, "{}", R::NAME);
    assert_eq!((res.sweeps, res.rotations), (1, 0), "{}", R::NAME);
    assert!(same_bits(&values, &[R::ONE, R::ONE]), "{}", R::NAME);
    assert!(same_bits(&vectors, &identity::<R>(2)), "{}", R::NAME);
    assert!(same_bits(&[after[2]], &[e]), "{}", R::NAME);
}

/// Verifies: NUM-025, API-005
#[test]
fn pair_at_the_threshold_is_skipped() {
    pair_at_the_threshold::<f64>();
    pair_at_the_threshold::<DoubleDouble>();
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
