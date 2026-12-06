// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The registered runs of tanh–sinh (ROADMAP sub-step 6.4; NUM-018, NUM-019): every TS and
//! TSPLAIN row of `tests/vectors/quadrature.toml` in f64 and double-double. For each run:
//! `|Î − I|/τ` against the -ERR row, `|Î − I|/Ê` against the -EST row (the estimate must cover
//! the true error), the evaluations against the -EVALS row, the termination against the one
//! stated in the -EVALS row (QUAD-TERMINATION-MISMATCHES), and the guaranteed bound, the node
//! count of the last level reached per piece (QUAD-BOUND-TS-EVALS). `I` is the closed form of the
//! case's -VALUE row, measured with astro-float at 384 bits.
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
    DoubleDouble, Options, QuadResult, Real, Termination, WithDistances, tanh_sinh,
    tanh_sinh_node_count,
};

/// The cases whose TS runs have no -EST row: tanh–sinh is not adaptive in x, so on an interior
/// peak or jump its estimate need not cover the error (ADR-0010).
const NO_ESTIMATE_COVER: [&str; 2] = ["PEAK", "DISC"];

/// One run of tanh–sinh with the default options and the rows' tolerance.
fn run<R: Real>(case: &Case<R>, use_point: bool) -> QuadResult<R> {
    let o = Options::with_tol(R::ZERO, requested_rel::<R>());
    match (use_point, case.point) {
        (true, Some(p)) => tanh_sinh(WithDistances(p), case.a, case.b, &o),
        _ => tanh_sinh(case.plain, case.a, case.b, &o),
    }
}

/// The measures of one run.
struct Measured {
    id: String,
    err_over_tau: f64,
    err_over_est: f64,
    evaluations: u32,
    termination: Termination,
    level: u32,
    failures: Vec<String>,
    termination_mismatch: bool,
    bound_excess: i64,
}

/// Run and check the rows with prefix `QUAD-{tag}-{case}-{kind}`.
fn measure<R: Real>(tag: &str, case: &Case<R>, kind: &str, use_point: bool) -> Measured {
    let id = format!("QUAD-{tag}-{}-{kind}", case.name);
    let r = run(case, use_point);
    let mut cc = consts();
    let exact = closed_form(&format!("QUAD-{}-VALUE", case.name), &mut cc);
    let mut failures = Vec::new();
    let (err_over_tau, err_over_est) = if Real::is_finite(r.value) {
        let err = big(r.value).sub(&exact, common::P, common::RM).abs();
        let tau = to_f64(&err.div(&big(r.tolerance), common::P, common::RM));
        let est = if r.error_estimate > R::ZERO && Real::is_finite(r.error_estimate) {
            to_f64(&err.div(&big(r.error_estimate), common::P, common::RM))
        } else if err.is_zero() {
            0.0
        } else if Real::is_finite(r.error_estimate) {
            f64::INFINITY
        } else {
            0.0
        };
        (tau, est)
    } else {
        (f64::NAN, f64::NAN)
    };
    // Which rows a run must have (no silent skip): an -ERR row for every run registered as
    // converging; an -EST row for every TS run except PEAK and DISC, none for TSPLAIN.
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
    let need_est = kind == "TS" && !NO_ESTIMATE_COVER.contains(&case.name);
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
    let pieces = if Real::is_finite(case.a) || Real::is_finite(case.b) {
        1
    } else {
        2
    };
    let bound_excess =
        i64::from(r.evaluations) - pieces * i64::from(tanh_sinh_node_count::<R>(r.level));
    Measured {
        id,
        err_over_tau,
        err_over_est,
        evaluations: r.evaluations,
        termination: r.termination,
        level: r.level,
        failures,
        termination_mismatch,
        bound_excess,
    }
}

/// Every registered TS and TSPLAIN run of one precision.
fn check_all<R: Real>(tag: &str) {
    let mut all = Vec::new();
    for case in cases::<R>() {
        all.push(measure(tag, &case, "TS", case.point.is_some()));
        if case.name == "APSIDAL1" || case.name == "BJL07" {
            all.push(measure(tag, &case, "TSPLAIN", false));
        }
    }
    let mut failures = Vec::new();
    let mut mismatches = 0_u32;
    let mut excess = i64::MIN;
    for m in &all {
        eprintln!(
            "{} termination={:?} evaluations={} level={} err/tau={:.3e} err/est={:.3e}",
            m.id, m.termination, m.evaluations, m.level, m.err_over_tau, m.err_over_est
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
    let bound = i64::from(Bound::load("QUAD-BOUND-TS-EVALS").count());
    assert!(
        excess <= bound,
        "{tag}: evaluations exceed the node count of the last level by {excess}"
    );
}

/// The node count of the default maximum level is the guaranteed bound registered as the
/// targets of the PEAK and DISC rows ("the node count of level 8", 10 in double-double).
///
/// Verifies: NUM-018, NUM-019
#[test]
fn node_count_of_the_maximum_level_is_the_registered_bound() {
    fn check<R: Real>(tag: &str) {
        let level = Options::<R>::default().max_level_in_force();
        let count = tanh_sinh_node_count::<R>(level);
        for case in ["PEAK", "DISC"] {
            let b = Bound::load(&format!("QUAD-{tag}-{case}-TS-EVALS"));
            assert_eq!(f64::from(count), b.abs, "{tag} {case}");
        }
        // Levels nest: each count is 2·(the previous) − 1 or one more node pair.
        for m in 1..=level {
            let (prev, next) = (
                tanh_sinh_node_count::<R>(m - 1),
                tanh_sinh_node_count::<R>(m),
            );
            assert!(next == 2 * prev - 1 || next == 2 * prev + 1, "{tag} {m}");
        }
    }
    check::<f64>("F64");
    check::<DoubleDouble>("DD");
}

/// The f64 runs (maximum level 8, rel = 1e-12).
///
/// Verifies: NUM-018, NUM-019
#[test]
fn f64_tanh_sinh_rows() {
    check_all::<f64>("F64");
}

/// The double-double runs (maximum level 10, rel = 1e-28).
///
/// Verifies: NUM-018, NUM-019
#[test]
fn dd_tanh_sinh_rows() {
    check_all::<DoubleDouble>("DD");
}
