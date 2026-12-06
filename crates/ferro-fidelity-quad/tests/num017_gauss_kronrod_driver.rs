// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The registered runs of the adaptive Gauss–Kronrod driver (ROADMAP sub-step 6.3; NUM-017,
//! NUM-019): every GK, GKPLAIN and GK256 row of `tests/vectors/quadrature.toml` in f64 and
//! double-double. For each run: `|Î − I|/τ` against the -ERR row, `|Î − I|/Ê` against the -EST
//! row (the estimate must cover the true error), the evaluations against the -EVALS row, the
//! termination against the one stated in the -EVALS row (QUAD-TERMINATION-MISMATCHES), and the
//! guaranteed bound `m(2C − p)` (QUAD-BOUND-GK-EVALS). `I` is the closed form of the case's
//! -VALUE row, measured with astro-float at 384 bits.
//!
//! Every run is measured and printed before any assertion, so one failure reports the whole
//! table (`cargo nextest run --no-capture` shows it).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    Bound, Case, big, cases, closed_form, consts, expected_termination, has, requested_rel, to_f64,
};
use ferro_fidelity_quad::{
    DoubleDouble, KronrodPair, Options, QuadResult, Real, Segment, Termination, WithDistances,
    integrate, integrate_with_workspace,
};

/// The cases whose double-double runs pass a 1024-segment workspace (ADR-0010).
const SINGULAR: [&str; 10] = [
    "BJL05", "BJL06", "BJL07", "BJL08", "BJL09", "BJL10", "BJL12", "APSIDAL1", "APSIDAL2",
    "APSIDAL3",
];

/// The caller-supplied capacity of those runs.
const CALLER_CAPACITY: usize = 1024; // lint: allow-literal(the 1024-segment workspace stated in the rows' quantities)

/// One run of the driver: the result and the capacity used.
fn run<R: Real>(case: &Case<R>, use_point: bool, capacity: Option<usize>) -> QuadResult<R> {
    let o = Options::with_tol(R::ZERO, requested_rel::<R>());
    match (capacity, use_point, case.point) {
        (None, true, Some(p)) => integrate(WithDistances(p), case.a, case.b, &o),
        (None, _, _) => integrate(case.plain, case.a, case.b, &o),
        (Some(c), true, Some(p)) => {
            let mut ws = vec![Segment::EMPTY; c];
            integrate_with_workspace(WithDistances(p), case.a, case.b, &o, &mut ws)
        }
        (Some(c), _, _) => {
            let mut ws = vec![Segment::EMPTY; c];
            integrate_with_workspace(case.plain, case.a, case.b, &o, &mut ws)
        }
    }
}

/// The measures of one run.
struct Measured {
    id: String,
    err_over_tau: f64,
    err_over_est: f64,
    evaluations: u32,
    termination: Termination,
    subintervals: u32,
    failures: Vec<String>,
    termination_mismatch: bool,
    bound_excess: i64,
}

/// Run and check the rows with prefix `QUAD-{tag}-{case}-{kind}`.
fn measure<R: Real>(
    tag: &str,
    case: &Case<R>,
    kind: &str,
    use_point: bool,
    capacity: Option<usize>,
) -> Measured {
    let id = format!("QUAD-{tag}-{}-{kind}", case.name);
    let r = run(case, use_point, capacity);
    let mut cc = consts();
    let exact = closed_form(&format!("QUAD-{}-VALUE", case.name), &mut cc);
    let mut failures = Vec::new();
    let finite = Real::is_finite(r.value);
    let (err_over_tau, err_over_est) = if finite {
        let err = big(r.value).sub(&exact, common::P, common::RM).abs();
        let tau = to_f64(&err.div(&big(r.tolerance), common::P, common::RM));
        let est = if r.error_estimate > R::ZERO {
            to_f64(&err.div(&big(r.error_estimate), common::P, common::RM))
        } else if err.is_zero() {
            0.0
        } else {
            f64::INFINITY
        };
        (tau, est)
    } else {
        (f64::NAN, f64::NAN)
    };
    // Which rows a run must have (no silent skip): an -ERR row for every run registered as
    // converging, an -EST row for every run except DISC (no estimate cover at a jump, Gonnet 2010).
    let evals_id = format!("{id}-EVALS");
    let expected = expected_termination(&evals_id);
    let err_id = format!("{id}-ERR");
    let need_err = expected == Termination::Converged;
    if has(&err_id) != need_err {
        failures.push(format!(
            "{err_id}: row present = {}, expected {need_err}",
            has(&err_id)
        ));
    }
    if has(&err_id) {
        let b = Bound::load(&err_id);
        if err_over_tau.is_nan() || err_over_tau > b.abs {
            failures.push(format!("{err_id}: err/tau {err_over_tau:.3} > {}", b.abs));
        }
    }
    let est_id = format!("{id}-EST");
    let need_est = case.name != "DISC";
    if has(&est_id) != need_est {
        failures.push(format!(
            "{est_id}: row present = {}, expected {need_est}",
            has(&est_id)
        ));
    }
    if has(&est_id) {
        let b = Bound::load(&est_id);
        if err_over_est.is_nan() || err_over_est > b.abs {
            failures.push(format!("{est_id}: err/est {err_over_est:.3} > {}", b.abs));
        }
    }
    let b = Bound::load(&evals_id);
    if b.abs == 0.0 && b.rel == 0.0 {
        if r.evaluations != b.count() {
            failures.push(format!("{evals_id}: {} != {}", r.evaluations, b.value));
        }
    } else if f64::from(r.evaluations) > b.abs {
        failures.push(format!("{evals_id}: {} > {}", r.evaluations, b.abs));
    }
    let termination_mismatch = r.termination != expected;
    if termination_mismatch {
        failures.push(format!(
            "{evals_id}: termination {:?}, registered {expected:?}",
            r.termination
        ));
    }
    let pair = Options::<R>::default().pair_in_force();
    let m = i64::try_from(pair.kronrod_points()).unwrap();
    let c = i64::try_from(capacity.unwrap_or(ferro_fidelity_quad::DEFAULT_CAPACITY)).unwrap();
    let p = if Real::is_finite(case.a) || Real::is_finite(case.b) {
        1
    } else {
        2
    };
    let bound_excess = i64::from(r.evaluations) - m * (2 * c - p);
    Measured {
        id,
        err_over_tau,
        err_over_est,
        evaluations: r.evaluations,
        termination: r.termination,
        subintervals: r.subintervals,
        failures,
        termination_mismatch,
        bound_excess,
    }
}

/// Every registered GK, GKPLAIN and GK256 run of one precision.
fn check_all<R: Real>(tag: &str) {
    let mut all = Vec::new();
    let dd = tag == "DD";
    for case in cases::<R>() {
        let cap = (dd && SINGULAR.contains(&case.name)).then_some(CALLER_CAPACITY);
        all.push(measure(tag, &case, "GK", case.point.is_some(), cap));
        if case.name == "APSIDAL1" || case.name == "BJL07" {
            let cap = dd.then_some(CALLER_CAPACITY);
            all.push(measure(tag, &case, "GKPLAIN", false, cap));
        }
        if dd && case.name == "APSIDAL1" {
            all.push(measure(tag, &case, "GK256", true, None));
        }
    }
    let mut failures = Vec::new();
    let mut mismatches = 0_u32;
    let mut excess = i64::MIN;
    for m in &all {
        eprintln!(
            "{} termination={:?} evaluations={} segments={} err/tau={:.3} err/est={:.3e}",
            m.id, m.termination, m.evaluations, m.subintervals, m.err_over_tau, m.err_over_est
        );
        failures.extend(m.failures.iter().cloned());
        mismatches += u32::from(m.termination_mismatch);
        excess = excess.max(m.bound_excess);
    }
    assert!(failures.is_empty(), "{tag}: {failures:#?}");
    assert_eq!(
        mismatches,
        Bound::load("QUAD-TERMINATION-MISMATCHES").count()
    );
    let bound = i64::from(Bound::load("QUAD-BOUND-GK-EVALS").count());
    assert!(
        excess <= bound,
        "{tag}: evaluations exceed m(2C - p) by {excess}"
    );
}

/// The f64 runs (G7K15, rel = 1e-12).
///
/// Verifies: NUM-017, NUM-019
#[test]
fn f64_gauss_kronrod_rows() {
    assert_eq!(
        Options::<f64>::default().pair_in_force(),
        KronrodPair::G7K15
    );
    check_all::<f64>("F64");
}

/// The double-double runs (G15K31, rel = 1e-28; 1024 segments for the endpoint-singular
/// cases, 256 for APSIDAL1-GK256).
///
/// Verifies: NUM-017, NUM-019
#[test]
fn dd_gauss_kronrod_rows() {
    assert_eq!(
        Options::<DoubleDouble>::default().pair_in_force(),
        KronrodPair::G15K31
    );
    check_all::<DoubleDouble>("DD");
}
