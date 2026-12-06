// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-012, NUM-014: the TOMS 748 runs of `tests/vectors/root-finding.toml` in f64 and
//! double-double, at the pre-registered bounds.
//!
//! Each `-ERR` row bounds the largest error over the bisection, Brent and TOMS 748 runs of one
//! problem; the TOMS 748 run must meet the row's bound on its own (the bisection runs are checked
//! in `num012_num014_bisection.rs`; Brent's join in a later sub-step). Each APS case with a
//! `-EVALS-TOMS748` row must also use at most `value + tolerance.abs` evaluations: in f64 the
//! published count of APS 1995 Tables IV-VI under the paper's criterion (25) plus the registered
//! margin, in double-double the engineering target 2c + 8. The f64 APS cases run with the paper's
//! criterion as the rows state it: abs_tol = 1e-15 and rel_tol = 2 × 1.9073486328e-16, for which
//! δ(x̂) = abs_tol + rel_tol·|x̂| is the paper's `tole` (ADR-0009), so no separate test mode is
//! needed.
//!
//! Every run also counts towards ROOTS-BOUND-TOMS748-EVALS (evaluations ≤ 4(N + 2) + 3 with the
//! exact N of ADR-0009) and ROOTS-TERMINATION-MISMATCHES, and a run that ends by bracket width
//! must report end values of opposite signs that are f at the reported ends (NUM-012). The two
//! tiny-scale runs end with an exact zero at the first secant point (the number nearest 1/3, where
//! 2⁻⁷⁰⁰(3x − 1) evaluates to 0); their rows accept bracket width or exact zero (post-hoc
//! correction of 2026-12-06, maintainer decision).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap is a test failure"
)]

mod common;

use common::{Bound, Case, Outcome, Worst, dd_cases, f64_cases, measure, summary, try_vector};
use ferro_fidelity_roots::{DoubleDouble, Real, RootResult, find_root, toms748};

type Dd = DoubleDouble;

/// The guaranteed bound and default cap of TOMS 748, `4(N + 2) + 3` (ROOTS-BOUND-TOMS748-EVALS).
fn toms_bound(n: u32) -> u32 {
    4 * (n + 2) + 3
}

/// Run `case` with TOMS 748 and the default cap.
fn run<R: Real>(case: &Case<R>) -> (Outcome, RootResult<R>) {
    measure(case, toms748::<R, fn(R) -> R>, toms_bound)
}

/// Every TOMS 748 run of the vector file, in f64 and double-double.
fn all_runs() -> Vec<Outcome> {
    let mut out: Vec<Outcome> = f64_cases().iter().map(|c| run(c).0).collect();
    out.extend(dd_cases().iter().map(|c| run(c).0));
    out
}

/// The `-EVALS-TOMS748` row of an `-ERR` row, if the vector file registers one.
fn evals_row(err_id: &str) -> Option<String> {
    let id = err_id.strip_suffix("-ERR")?.to_owned() + "-EVALS-TOMS748";
    try_vector(&id).map(|_| id)
}

/// Each `-ERR` row's TOMS 748 run is within the row's bound (ROOTS-F64-APS-*-ERR,
/// ROOTS-DD-APS-*-ERR and the stress rows ROOTS-*-CUBIC-*, -POLE-, -TINY-SCALE-, -RESOLUTION-ERR).
///
/// Verifies: NUM-012
#[test]
fn toms748_errors_within_the_registered_bounds() {
    for o in all_runs() {
        let mut w = Worst::default();
        w.see(o.err, || o.result.clone());
        w.assert_within(o.id);
    }
}

/// ROOTS-F64-APS-*-EVALS-TOMS748 (published count plus margin, one-sided) and
/// ROOTS-DD-APS-*-EVALS-TOMS748 (2c + 8, one-sided): every APS case with a registered TOMS 748
/// count stays within it.
///
/// Verifies: NUM-012, NUM-014
#[test]
fn toms748_evaluations_within_the_registered_counts() {
    let mut checked = 0;
    let mut failures = Vec::new();
    for o in all_runs() {
        let Some(id) = evals_row(o.id) else {
            continue;
        };
        let b = Bound::load(&id);
        let limit = b.value + b.abs;
        println!(
            "{id}: {} evaluations (published/base {}, limit {limit})",
            o.evaluations, b.value
        );
        if f64::from(o.evaluations) > limit {
            failures.push(format!("{id}: {} > {limit} ({})", o.evaluations, o.result));
        }
        checked += 1;
    }
    assert!(checked > 0);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// ROOTS-BOUND-TOMS748-EVALS: no TOMS 748 run with the default cap uses more than 4(N + 2) + 3
/// evaluations, with the exact N of ADR-0009.
///
/// Verifies: NUM-014, NUM-012
#[test]
fn toms748_evaluations_within_the_guaranteed_bound() {
    let runs = all_runs();
    let worst = runs.iter().max_by_key(|o| o.excess).unwrap();
    let excess = runs.iter().map(|o| o.excess).max().unwrap().max(0);
    println!(
        "largest excess over 4(N + 2) + 3: {} at {} ({})",
        worst.excess, worst.id, worst.result
    );
    Bound::load("ROOTS-BOUND-TOMS748-EVALS").check(f64::from(u32::try_from(excess).unwrap()));
}

/// ROOTS-TERMINATION-MISMATCHES: every TOMS 748 run ends with a reason its row accepts (never by
/// residual with the default residual tolerance 0, never at the cap).
///
/// Verifies: NUM-014
#[test]
fn toms748_terminations_as_registered() {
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
fn toms748_pole_reports_a_large_residual() {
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

/// `find_root` is TOMS 748: the same result, bit for bit, on every run of the vector file.
///
/// Verifies: NUM-012
#[test]
fn find_root_is_toms748() {
    for c in f64_cases() {
        let opts = ferro_fidelity_roots::Options {
            tol: c.tol,
            ..Default::default()
        };
        assert_eq!(
            find_root(c.f, c.a, c.b, &opts),
            toms748(c.f, c.a, c.b, &opts),
            "{}",
            c.id
        );
    }
    for c in dd_cases() {
        let opts = ferro_fidelity_roots::Options {
            tol: c.tol,
            ..Default::default()
        };
        let (x, y) = (
            find_root(c.f, c.a, c.b, &opts),
            toms748(c.f, c.a, c.b, &opts),
        );
        assert_eq!(
            (x.root.to_parts(), x.evaluations, x.termination),
            (y.root.to_parts(), y.evaluations, y.termination),
            "{}",
            c.id
        );
    }
}
