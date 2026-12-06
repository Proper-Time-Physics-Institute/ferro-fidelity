// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-013, NUM-014: the safeguarded-Newton runs of `tests/vectors/root-finding.toml` in f64 and
//! double-double, at the pre-registered bounds.
//!
//! The runs are those of the `-ERR` rows whose quantity names the safeguarded-Newton run (APS 1995
//! problems 4, 5, 7, 11, 12 and 15 with n = 30, and the stress rows CUBIC-FACTORED and POLE, in
//! f64 and double-double), with the rows' bracket and tolerance and no seed (the run starts from
//! the best end), plus the two seeded double-double runs of ROOTS-DD-APS-P05-EVALS-NEWTON and
//! ROOTS-DD-APS-P04N4-EVALS-NEWTON (the seed is read from the row's quantity), which also count
//! for their problems' `-ERR` rows. Each run must meet its `-ERR` row's bound on its own (the
//! other solvers' runs are checked in their own files).
//!
//! **Derivatives.** The vector file states f′ for problems 4 (4x³) and 5 (cos x) and for the stress
//! rows (3t², −1/(x − 1)²); for problems 7, 11, 12 and 15 it states none, so f′ is derived here
//! analytically from the functions of `tests/common/mod.rs` (code, not values):
//! * problem 7, f = [1 + (1 − n)²] x − (1 − nx)²: f′ = 1 + (1 − n)² + 2n(1 − nx);
//! * problem 11, f = (nx − 1)/((n − 1)x) = n/(n − 1) − 1/((n − 1)x): f′ = 1/((n − 1)x²);
//! * problem 12, f = x^(1/3) − 3^(1/3): f′ = 1/(3 x^(2/3)), formed as 1/(3 cbrt(x)²);
//! * problem 15, f = e^(kx) − 1.859 on [0, 2e-3/(1 + n)] with k = (n + 1)·10³/2, constant
//!   elsewhere: f′ = k e^(kx) there and 0 elsewhere (a zero derivative is a bisection).
//!
//! Every run also counts towards ROOTS-BOUND-NEWTON-EVALS (evaluations ≤ 5(N + 2) + 4 with the
//! exact N of ADR-0009) and ROOTS-TERMINATION-MISMATCHES, and a run that ends by bracket width
//! must report end values of opposite signs that are f at the reported ends (NUM-012). One call of
//! the closure returning (f, f′) is one evaluation (the unit of the -EVALS-NEWTON rows).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    reason = "test file: a failed unwrap or a missing derivative is a test failure"
)]

mod common;

use common::{
    Bound, Case, Outcome, WIDTH_ONLY, WIDTH_OR_ZERO, Worst, dd_cases, f64_cases, measure_with,
    summary, vector,
};
use ferro_fidelity_roots::{DoubleDouble, Real, RootResult, Termination, newton_bracketed};

type Dd = DoubleDouble;

/// The guaranteed bound and default cap of safeguarded Newton, `5(N + 2) + 4`
/// (ROOTS-BOUND-NEWTON-EVALS).
fn newton_bound(n: u32) -> u32 {
    5 * (n + 2) + 4
}

fn int<R: Real>(n: i32) -> R {
    R::from_i32(n)
}

/// f′ of APS 1995 problem 4 with n = 4: 4x³ (ROOTS-DD-APS-P04N4-EVALS-NEWTON).
fn d_p04n4<R: Real>(x: R) -> R {
    int::<R>(4) * x * x * x
}

/// f′ of problem 5: cos x (ROOTS-DD-APS-P05-EVALS-NEWTON).
fn d_p05<R: Real>(x: R) -> R {
    Real::cos(x)
}

/// f′ of problem 7 with n = 10: 1 + (1 − n)² + 2n(1 − nx) (derived here).
fn d_p07n10<R: Real>(x: R) -> R {
    let n = int::<R>(10);
    let c = R::ONE - n;
    R::ONE + c * c + R::TWO * n * (R::ONE - n * x)
}

/// f′ of problem 11 with n = 20: 1/((n − 1)x²) (derived here).
fn d_p11n20<R: Real>(x: R) -> R {
    let n = int::<R>(20);
    R::ONE / ((n - R::ONE) * x * x)
}

/// f′ of problem 12 with n = 3: 1/(3 cbrt(x)²) (derived here).
fn d_p12n3<R: Real>(x: R) -> R {
    let c = Real::cbrt(x);
    R::ONE / (int::<R>(3) * c * c)
}

/// f′ of problem 15 with n = 30: k e^(kx) on [0, 2e-3/(1 + n)], k = (n + 1)·10³/2, else 0
/// (derived here from `common::p15`, with the same branch point and exponent).
fn d_p15n30<R: Real>(x: R) -> R {
    let n = 30;
    let branch = R::from_f64(2e-3) / int::<R>(n + 1); // lint: allow-literal(the branch point 2e-3/(1 + n) of APS 1995 Table I problem 15, as in common::p15)
    if x < R::ZERO || x > branch {
        R::ZERO
    } else {
        let k = int::<R>(n + 1) * R::HALF * int::<R>(1000);
        k * Real::exp(int::<R>(n + 1) * x * R::HALF * int::<R>(1000))
    }
}

/// f′ of t³, t = x − 1: 3t² (ROOTS-*-CUBIC-FACTORED-ERR).
fn d_cubic_factored<R: Real>(x: R) -> R {
    let t = x - R::ONE;
    int::<R>(3) * t * t
}

/// f′ of 1/(x − 1): −1/(x − 1)² (ROOTS-*-POLE-ERR).
fn d_pole<R: Real>(x: R) -> R {
    let t = x - R::ONE;
    -(R::ONE / (t * t))
}

/// The derivative of the case of `-ERR` row `id`.
fn derivative<R: Real>(id: &str) -> fn(R) -> R {
    let key = id
        .strip_prefix("ROOTS-F64-")
        .or_else(|| id.strip_prefix("ROOTS-DD-"))
        .unwrap();
    match key {
        "APS-P04N4-ERR" => d_p04n4,
        "APS-P05-ERR" => d_p05,
        "APS-P07N10-ERR" => d_p07n10,
        "APS-P11N20-ERR" => d_p11n20,
        "APS-P12N3-ERR" => d_p12n3,
        "APS-P15N30-ERR" => d_p15n30,
        "CUBIC-FACTORED-ERR" => d_cubic_factored,
        "POLE-ERR" => d_pole,
        other => panic!("no derivative for {other}"),
    }
}

/// The row's quantity names the safeguarded-Newton run.
fn names_newton(id: &str) -> bool {
    vector(id)["quantity"]
        .as_str()
        .unwrap()
        .contains("safeguarded-Newton")
}

/// The seed `x0` stated in the quantity of an `-EVALS-NEWTON` row (`seed x0 = 0.5,`).
fn seed_of(evals_id: &str) -> f64 {
    let q = vector(evals_id)["quantity"].as_str().unwrap().to_owned();
    let rest = q.split("seed x0 = ").nth(1).unwrap();
    let text = rest.split(',').next().unwrap().trim();
    let x: f64 = text.parse().unwrap();
    assert_eq!(
        format!("{x}"),
        text,
        "{evals_id}: seed not a binary64 number"
    );
    x
}

/// The seeded double-double runs: the `-EVALS-NEWTON` row and its `-ERR` row.
const SEEDED: &[(&str, &str)] = &[
    ("ROOTS-DD-APS-P05-EVALS-NEWTON", "ROOTS-DD-APS-P05-ERR"),
    ("ROOTS-DD-APS-P04N4-EVALS-NEWTON", "ROOTS-DD-APS-P04N4-ERR"),
];

/// Run `case` with safeguarded Newton, the derivative of its row, the default cap and `seed`.
fn run<R: Real>(case: &Case<R>, seed: Option<R>) -> (Outcome, RootResult<R>) {
    let f = case.f;
    let df = derivative::<R>(case.id);
    measure_with(
        case,
        |opts| newton_bracketed(|x: R| (f(x), df(x)), case.a, case.b, seed, opts),
        newton_bound,
    )
}

/// A run of the vector file: the outcome and the `-EVALS-NEWTON` row it answers, if any.
struct NewtonRun {
    outcome: Outcome,
    termination: Termination,
    evals_row: Option<&'static str>,
}

/// Every safeguarded-Newton run of the vector file, in f64 and double-double.
fn all_runs() -> Vec<NewtonRun> {
    fn unseeded<R: Real>((outcome, r): (Outcome, RootResult<R>)) -> NewtonRun {
        NewtonRun {
            outcome,
            termination: r.termination,
            evals_row: None,
        }
    }
    let mut out: Vec<NewtonRun> = f64_cases()
        .iter()
        .filter(|c| names_newton(c.id))
        .map(|c| unseeded(run(c, None)))
        .collect();
    let dd = dd_cases();
    out.extend(
        dd.iter()
            .filter(|c| names_newton(c.id))
            .map(|c| unseeded(run(c, None))),
    );
    for &(evals, err) in SEEDED {
        let case = dd.iter().find(|c| c.id == err).unwrap();
        let seed = Dd::from_f64(seed_of(evals));
        let (outcome, r) = run(case, Some(seed));
        out.push(NewtonRun {
            outcome,
            termination: r.termination,
            evals_row: Some(evals),
        });
    }
    out
}

/// Each `-ERR` row that names the safeguarded-Newton run is met by every Newton run of its case
/// (ROOTS-F64-APS-*-ERR and ROOTS-DD-APS-*-ERR for problems 4, 5, 7, 11, 12, 15 with n = 30,
/// ROOTS-*-CUBIC-FACTORED-ERR, ROOTS-*-POLE-ERR).
///
/// Verifies: NUM-013, NUM-012
#[test]
fn newton_errors_within_the_registered_bounds() {
    let runs = all_runs();
    assert_eq!(
        runs.iter().filter(|r| r.evals_row.is_none()).count(),
        16,
        "16 -ERR rows name the safeguarded-Newton run"
    );
    for r in &runs {
        let o = &r.outcome;
        let mut w = Worst::default();
        w.see(o.err, || o.result.clone());
        w.assert_within(o.id);
    }
}

/// ROOTS-DD-APS-P05-EVALS-NEWTON (at most 12 evaluations from the seed 0.5) and
/// ROOTS-DD-APS-P04N4-EVALS-NEWTON (at most 15 from the seed 1.25), one-sided.
///
/// Verifies: NUM-013, NUM-014
#[test]
fn newton_evaluations_within_the_registered_counts() {
    let mut checked = 0;
    for r in all_runs() {
        let Some(id) = r.evals_row else {
            continue;
        };
        let o = &r.outcome;
        let b = Bound::load(id);
        let limit = b.value + b.abs;
        println!(
            "{id}: {} evaluations (limit {limit}): {}",
            o.evaluations, o.result
        );
        assert!(
            f64::from(o.evaluations) <= limit,
            "{id}: {} > {limit} ({})",
            o.evaluations,
            o.result
        );
        checked += 1;
    }
    assert_eq!(checked, SEEDED.len());
}

/// ROOTS-BOUND-NEWTON-EVALS: no Newton run with the default cap uses more than 5(N + 2) + 4
/// evaluations, with the exact N of ADR-0009.
///
/// Verifies: NUM-014, NUM-013
#[test]
fn newton_evaluations_within_the_guaranteed_bound() {
    let runs = all_runs();
    let worst = runs.iter().max_by_key(|r| r.outcome.excess).unwrap();
    let excess = runs.iter().map(|r| r.outcome.excess).max().unwrap().max(0);
    println!(
        "largest excess over 5(N + 2) + 4: {} at {} ({})",
        worst.outcome.excess, worst.outcome.id, worst.outcome.result
    );
    Bound::load("ROOTS-BOUND-NEWTON-EVALS").check(f64::from(u32::try_from(excess).unwrap()));
}

/// ROOTS-TERMINATION-MISMATCHES: every Newton run ends with a reason its `-ERR` row accepts (never
/// by residual with the default residual tolerance 0, never at the cap).
///
/// Verifies: NUM-014
#[test]
fn newton_terminations_as_registered() {
    let runs = all_runs();
    let bad: Vec<String> = runs
        .iter()
        .filter(|r| !r.outcome.termination_ok)
        .map(|r| format!("{}: {}", r.outcome.id, r.outcome.result))
        .collect();
    println!("{} runs, mismatches: {bad:#?}", runs.len());
    Bound::load("ROOTS-TERMINATION-MISMATCHES").check(f64::from(u32::try_from(bad.len()).unwrap()));
}

/// The `-EVALS-NEWTON` rows whose expected termination is bracket width or exact zero. The seeded
/// run of ROOTS-DD-APS-P05-EVALS-NEWTON lands on a point at which the computed sin x − 0.5 is
/// exactly zero and ends with an exact zero after 7 evaluations; the row accepts that (post-hoc
/// correction of 2026-12-06, maintainer decision). Every other `-EVALS-NEWTON` row states bracket
/// width only.
const WIDTH_OR_ZERO_COUNT_ROWS: &[&str] = &["ROOTS-DD-APS-P05-EVALS-NEWTON"];

/// The seeded runs of the `-EVALS-NEWTON` rows end as those rows state: bracket width, or bracket
/// width or exact zero for the rows of [`WIDTH_OR_ZERO_COUNT_ROWS`].
///
/// Verifies: NUM-013, NUM-014
#[test]
fn newton_seeded_runs_end_as_their_count_rows_state() {
    let mut checked = 0;
    for r in all_runs() {
        let Some(id) = r.evals_row else {
            continue;
        };
        let expected = if WIDTH_OR_ZERO_COUNT_ROWS.contains(&id) {
            WIDTH_OR_ZERO
        } else {
            WIDTH_ONLY
        };
        assert!(
            expected.contains(&r.termination),
            "{id}: {:?} not in {expected:?}: {}",
            r.termination,
            r.outcome.result
        );
        checked += 1;
    }
    assert!(checked > 0);
}

/// ROOTS-*-POLE-ERR: the sign change at the pole is reported with a residual of at least
/// 1/(2δ(1)), which is how the caller tells a pole from a root; Newton's steps from either side
/// point away from the pole, so every iteration is a bisection.
///
/// Verifies: NUM-013, NUM-012
#[test]
fn newton_pole_reports_a_large_residual() {
    let f = f64_cases()
        .into_iter()
        .find(|c| c.id == "ROOTS-F64-POLE-ERR")
        .unwrap();
    let (_, r) = run(&f, None);
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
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
    let (_, r) = run(&d, None);
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
    let delta1 = d.tol.abs + d.tol.rel;
    assert!(
        Real::abs(r.f_root) >= Dd::ONE / (Dd::TWO * delta1),
        "{}",
        summary(&r)
    );
}
