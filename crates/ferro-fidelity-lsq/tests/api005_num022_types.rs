// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The least-squares and eigen types fixed in ROADMAP sub-step 7.3 for the solvers of 7.4 and 7.6
//! (ADR-0011, C1, G1 and H1; API-005, NUM-022): the workspace sizing formula, the rank tolerance in
//! force and the defaults. The behaviour rows that run through `solve_least_squares` and
//! `symmetric_eigen` (for example LSQ-BEHAV-RANK-TOL-MISMATCHES) come with those solvers.

use ferro_fidelity_lsq::{
    DEFAULT_MAX_SWEEPS, DoubleDouble, EigenOptions, LsqOptions, MAX_EIGEN_ORDER, Real, Weights,
    WeightsKind, lsq_workspace_len,
};

/// The workspace of ADR-0011 H1: `m·n + 2m + 4n` reals and `m + n` indices without `V`,
/// `m² + m·n + 2m + 4n` reals with `V`; saturating for sizes that are not representable.
///
/// Verifies: API-005
#[test]
fn workspace_lengths_follow_adr_0011() {
    for (m, n) in [(1, 1), (20, 5), (3, 5), (64, 4), (512, 31)] {
        let base = m * n + 2 * m + 4 * n;
        assert_eq!(lsq_workspace_len(m, n, WeightsKind::None), (base, m + n));
        assert_eq!(
            lsq_workspace_len(m, n, WeightsKind::Diagonal),
            (base, m + n)
        );
        assert_eq!(
            lsq_workspace_len(m, n, WeightsKind::Covariance),
            (m * m + base, m + n)
        );
    }
    assert_eq!(
        lsq_workspace_len(usize::MAX, 2, WeightsKind::None).0,
        usize::MAX
    );
    assert_eq!(
        lsq_workspace_len(usize::MAX / 2, 2, WeightsKind::Covariance).0,
        usize::MAX
    );
}

/// The kind of each [`Weights`] value.
///
/// Verifies: API-005
#[test]
fn weights_report_their_kind() {
    let w = [1.0_f64; 3];
    assert_eq!(Weights::<f64>::None.kind(), WeightsKind::None);
    assert_eq!(Weights::Diagonal(&w).kind(), WeightsKind::Diagonal);
    assert_eq!(Weights::Covariance(&w).kind(), WeightsKind::Covariance);
}

fn rank_tol_in_force<R: Real>() {
    let (m, n) = (20, 5);
    let default = R::from_i32(20) * R::EPSILON;
    assert_eq!(LsqOptions::<R>::default_rank_tol(m, n), default);
    assert_eq!(LsqOptions::<R>::default_rank_tol(n, m), default);
    let with = |t: Option<R>| LsqOptions { rank_tol: t }.rank_tol_in_force(m, n);
    assert_eq!(with(None), default);
    assert_eq!(with(Some(R::from_f64(f64::NAN))), default);
    assert_eq!(with(Some(-R::ONE)), default);
    assert_eq!(with(Some(R::from_f64(-0.0))), R::ZERO);
    assert_eq!(with(Some(R::ZERO)), R::ZERO);
    assert_eq!(with(Some(R::HALF)), R::HALF);
    let inf = R::from_f64(f64::INFINITY);
    assert_eq!(with(Some(inf)), inf);
    assert!(LsqOptions::<R>::default().rank_tol.is_none());
}

/// The rank tolerance in force (ADR-0011 C1, NUM-022): the default `max(m, n)·EPSILON` for
/// `None`, NaN and negative values; zero, positive values and `+∞` as given.
///
/// Verifies: NUM-022, API-005
#[test]
fn rank_tolerance_in_force() {
    rank_tol_in_force::<f64>();
    rank_tol_in_force::<DoubleDouble>();
}

/// The eigen-solver defaults of ADR-0011 G1: `N = 64`, a cap of 50 sweeps.
///
/// Verifies: API-005
#[test]
fn eigen_defaults() {
    assert_eq!(MAX_EIGEN_ORDER, 64);
    assert_eq!(DEFAULT_MAX_SWEEPS, 50);
    assert_eq!(EigenOptions::default().max_sweeps, None);
}
