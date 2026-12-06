// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-012, NUM-014: the Brent runs of `tests/vectors/root-finding.toml` in f64 and
//! double-double, at the pre-registered bounds.
//!
//! Each `-ERR` row bounds the largest error over the bisection, Brent and TOMS 748 runs of one
//! problem; the Brent run must meet the row's bound on its own (the other solvers' runs are
//! checked in `num012_num014_bisection.rs` and `num012_num014_toms748.rs`). Each APS case with an
//! `-EVALS-BRENT` row must also use at most `value + tolerance.abs` evaluations: in f64 the
//! published count of APS 1995 Tables IV-VI (column BR) under the paper's criterion (25) plus the
//! registered margin, in double-double the engineering target 2c + 8. The f64 APS cases run with
//! the paper's criterion as the rows state it: abs_tol = 1e-15 and rel_tol = 2 × 1.9073486328e-16,
//! for which δ(x̂) = abs_tol + rel_tol·|x̂| is Brent's `tol = 2·macheps·|b| + t` with t = abs_tol
//! (Brent 1971 Section 6) and the width test is APS criterion (25) (ADR-0009).
//!
//! Every run also counts towards ROOTS-BOUND-BRENT-EVALS (evaluations ≤ 2(N + 1)² + 2 with the
//! exact N of ADR-0009) and ROOTS-TERMINATION-MISMATCHES (apart from the two tiny-scale runs, which
//! end with an exact zero where their rows register bracket width only; that registration awaits a
//! decision), and a run that ends by bracket width must
//! report end values of opposite signs that are f at the reported ends (NUM-012).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap is a test failure"
)]

mod common;

use common::{Bound, Case, Outcome, Worst, dd_cases, f64_cases, measure, summary, try_vector};
use ferro_fidelity_roots::{DoubleDouble, Real, RootResult, brent};

type Dd = DoubleDouble;

/// The guaranteed bound and default cap of Brent's method, `2(N + 1)² + 2`
/// (ROOTS-BOUND-BRENT-EVALS).
fn brent_bound(n: u32) -> u32 {
    2 * (n + 1) * (n + 1) + 2
}

/// Run `case` with Brent and the default cap.
fn run<R: Real>(case: &Case<R>) -> (Outcome, RootResult<R>) {
    measure(case, brent::<R, fn(R) -> R>, brent_bound)
}

/// Every Brent run of the vector file, in f64 and double-double.
fn all_runs() -> Vec<Outcome> {
    let mut out: Vec<Outcome> = f64_cases().iter().map(|c| run(c).0).collect();
    out.extend(dd_cases().iter().map(|c| run(c).0));
    out
}

/// The `-EVALS-BRENT` row of an `-ERR` row, if the vector file registers one.
fn evals_row(err_id: &str) -> Option<String> {
    let id = err_id.strip_suffix("-ERR")?.to_owned() + "-EVALS-BRENT";
    try_vector(&id).map(|_| id)
}

/// Each `-ERR` row's Brent run is within the row's bound (ROOTS-F64-APS-*-ERR,
/// ROOTS-DD-APS-*-ERR and the stress rows ROOTS-*-CUBIC-*, -POLE-, -TINY-SCALE-, -RESOLUTION-ERR).
///
/// Verifies: NUM-012
#[test]
fn brent_errors_within_the_registered_bounds() {
    for o in all_runs() {
        let mut w = Worst::default();
        w.see(o.err, || o.result.clone());
        w.assert_within(o.id);
    }
}

/// ROOTS-F64-APS-*-EVALS-BRENT (published count plus margin, one-sided) and
/// ROOTS-DD-APS-*-EVALS-BRENT (2c + 8, one-sided): every APS case with a registered Brent
/// count stays within it.
///
/// Verifies: NUM-012, NUM-014
#[test]
fn brent_evaluations_within_the_registered_counts() {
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

/// ROOTS-BOUND-BRENT-EVALS: no Brent run with the default cap uses more than 2(N + 1)² + 2
/// evaluations, with the exact N of ADR-0009.
///
/// Verifies: NUM-014, NUM-012
#[test]
fn brent_evaluations_within_the_guaranteed_bound() {
    let runs = all_runs();
    let worst = runs.iter().max_by_key(|o| o.excess).unwrap();
    let excess = runs.iter().map(|o| o.excess).max().unwrap().max(0);
    println!(
        "largest excess over 2(N + 1)² + 2: {} at {} ({})",
        worst.excess, worst.id, worst.result
    );
    Bound::load("ROOTS-BOUND-BRENT-EVALS").check(f64::from(u32::try_from(excess).unwrap()));
}

/// ROOTS-*-POLE-ERR: the sign change at the pole is reported with a residual of at least
/// 1/(2δ(1)), which is how the caller tells a pole from a root.
///
/// Verifies: NUM-012
#[test]
fn brent_pole_reports_a_large_residual() {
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

/// The two tiny-scale rows, whose registration (bracket width only) awaits a maintainer decision:
/// Brent's first secant point is the binary64 (or double-double) number nearest 1/3, at which the
/// computed 2⁻⁷⁰⁰(3x − 1) is exactly zero, so these runs end with an exact zero after 3
/// evaluations. They are left out of the check below until the rows are decided (as for TOMS 748).
const TINY_SCALE: &[&str] = &["ROOTS-F64-TINY-SCALE-ERR", "ROOTS-DD-TINY-SCALE-ERR"];

/// ROOTS-TERMINATION-MISMATCHES: every Brent run apart from the two tiny-scale runs ends with a
/// reason its row accepts (never by residual with the default residual tolerance 0, never at the
/// cap).
///
/// Verifies: NUM-014
#[test]
fn brent_terminations_as_registered_apart_from_tiny_scale() {
    let runs = all_runs();
    let bad: Vec<String> = runs
        .iter()
        .filter(|o| !TINY_SCALE.contains(&o.id) && !o.termination_ok)
        .map(|o| format!("{}: {}", o.id, o.result))
        .collect();
    println!("{} runs, mismatches: {bad:#?}", runs.len());
    Bound::load("ROOTS-TERMINATION-MISMATCHES").check(f64::from(u32::try_from(bad.len()).unwrap()));
}
