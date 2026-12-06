// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-012, NUM-014: the bisection runs of `tests/vectors/root-finding.toml` in f64 and
//! double-double, at the pre-registered bounds.
//!
//! Each `-ERR` row bounds the largest error over the bisection, Brent and TOMS 748 runs (and the
//! safeguarded-Newton run where named) of one problem; this release has only bisection (ROADMAP
//! 5.2), so the bisection run must meet the row's bound on its own; the other solvers' runs join
//! the same maximum in later sub-steps. References: the closed forms of the `ROOTS-APS-*-ROOT` rows
//! and the golden table `tests/vectors/golden/aps_roots.csv` (problems 1, 2, 6, 8, 9, 10, 14;
//! TST-006). Errors are measured exactly with astro-float, in units of δ(x*) = abs_tol +
//! rel_tol·|x*| (the run's requested tolerance) or absolutely where the row says so.
//!
//! Every run also counts towards ROOTS-BOUND-BISECT-EVALS (evaluations ≤ N + 4 with the exact N of
//! ADR-0009) and ROOTS-TERMINATION-MISMATCHES (the termination reason as registered), and a run
//! that ends by bracket width must report end values of opposite signs that are f at the reported
//! ends (NUM-012).
//!
//! Brackets and tolerances are those stated in each row's quantity; the f64 APS rows use the
//! paper's criterion (25), abs_tol = 1e-15 and rel_tol = 2 × 1.9073486328e-16.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap is a test failure; the case lists are data tables"
)]

mod common;

use common::{Bound, Case, Outcome, Worst, dd_cases, f64_cases, measure, summary};
use ferro_fidelity_roots::{DoubleDouble, Real, RootResult, bisect};

type Dd = DoubleDouble;

/// Bisection's guaranteed bound and default cap, `N + 4` (ROOTS-BOUND-BISECT-EVALS).
fn bisect_bound(n: u32) -> u32 {
    n + 4
}

/// Run `case` with bisection and the default cap.
fn run<R: Real>(case: &Case<R>) -> (Outcome, RootResult<R>) {
    measure(case, bisect::<R, fn(R) -> R>, bisect_bound)
}

/// Every bisection run of the vector file, in f64 and double-double.
fn all_runs() -> Vec<Outcome> {
    let mut out: Vec<Outcome> = f64_cases().iter().map(|c| run(c).0).collect();
    out.extend(dd_cases().iter().map(|c| run(c).0));
    out
}

/// Each `-ERR` row's bisection run is within the row's bound (ROOTS-F64-APS-*-ERR,
/// ROOTS-DD-APS-*-ERR and the stress rows ROOTS-*-CUBIC-*, -POLE-, -TINY-SCALE-, -RESOLUTION-ERR).
///
/// Verifies: NUM-012
#[test]
fn bisection_errors_within_the_registered_bounds() {
    for o in all_runs() {
        let mut w = Worst::default();
        w.see(o.err, || o.result.clone());
        w.assert_within(o.id);
    }
}

/// ROOTS-BOUND-BISECT-EVALS: no bisection run with the default cap uses more than N + 4
/// evaluations, with the exact N of ADR-0009.
///
/// Verifies: NUM-014, NUM-012
#[test]
fn bisection_evaluations_within_the_guaranteed_bound() {
    let runs = all_runs();
    let worst = runs.iter().max_by_key(|o| o.excess).unwrap();
    let excess = runs.iter().map(|o| o.excess).max().unwrap().max(0);
    println!(
        "largest excess over N + 4: {} at {} ({})",
        worst.excess, worst.id, worst.result
    );
    Bound::load("ROOTS-BOUND-BISECT-EVALS").check(f64::from(u32::try_from(excess).unwrap()));
}

/// ROOTS-TERMINATION-MISMATCHES: every bisection run ends with a reason its row accepts (never
/// by residual with the default residual tolerance 0, never at the cap).
///
/// Verifies: NUM-014
#[test]
fn bisection_terminations_as_registered() {
    let runs = all_runs();
    let bad: Vec<String> = runs
        .iter()
        .filter(|o| !o.termination_ok)
        .map(|o| format!("{}: {}", o.id, o.result))
        .collect();
    println!("{} runs, mismatches: {bad:#?}", runs.len());
    Bound::load("ROOTS-TERMINATION-MISMATCHES").check(f64::from(u32::try_from(bad.len()).unwrap()));
}

/// ROOTS-*-POLE-ERR: the sign change at the pole is reported with a residual of at least
/// 1/(2δ(1)), which is how the caller tells a pole from a root.
///
/// Verifies: NUM-012
#[test]
fn pole_reports_a_large_residual() {
    let f = f64_cases()
        .into_iter()
        .find(|c| c.id == "ROOTS-F64-POLE-ERR")
        .unwrap();
    let (_, r) = run(&f);
    let delta1 = f.tol.abs + f.tol.rel;
    assert!(
        Real::abs(r.f_root) >= 1.0 / (2.0 * delta1),
        "{}",
        summary(&r)
    );
    let d = dd_cases()
        .into_iter()
        .find(|c| c.id == "ROOTS-DD-POLE-ERR")
        .unwrap();
    let (_, r) = run(&d);
    let delta1 = d.tol.abs + d.tol.rel;
    assert!(
        Real::abs(r.f_root) >= Dd::ONE / (Dd::TWO * delta1),
        "{}",
        summary(&r)
    );
}
