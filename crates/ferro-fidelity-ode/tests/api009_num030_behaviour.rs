// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Behaviour rows of `tests/vectors/ode.toml` that ROADMAP 10.3 covers (API-009, NUM-030): the
//! exact terminations of the step budget, the rejection limit, step-size underflow (and
//! `h_min`), NaN and `±∞` from `f`, a failing right-hand side, invalid tolerances, wrong slice
//! lengths and non-finite inputs, `t_end = t0`, backward integration and the last step an ulp
//! long, in f64 and double-double. Each row counts the runs that miss its specification
//! (`-MISMATCHES`, exact) or bounds an error (`-ERR`). The parameters of each run are read from
//! its row's text. The rows on events, the Jacobian, `Phi`/`S` lengths and invariance belong to
//! ROADMAP 10.4 and 10.5.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::{
    Bound, P, RM, Seen, Sys, big, consts, counts_differ, number_after, problem, quantity,
    run_system,
};
use ferro_fidelity_ode::{
    AcceptedStep, DoubleDouble, Method, OdeResult, Options, Real, RhsStatus, StepObserver,
    Termination, Tol, Tolerance, from_fn, integrate, workspace_len,
};

/// The method a row's text names (`, DOPRI5,` or `, DOP853,`).
fn method_in(q: &str) -> Method {
    if q.contains(", DOP853,") {
        Method::Dop853
    } else {
        assert!(q.contains(", DOPRI5,"), "no method in `{q}`");
        Method::Dopri5
    }
}

/// Assert that a `-MISMATCHES` row's count is the registered one, listing the misses.
fn check_mismatches(id: &str, misses: &[String]) {
    let want = Bound::load(id).count();
    for m in misses {
        println!("{id}: {m}");
    }
    assert_eq!(
        u32::try_from(misses.len()).unwrap(),
        want,
        "{id}: {}",
        misses.join("; ")
    );
}

/// Assert that a run's accepted, rejected and evaluation counts are the model's in its row's
/// notes (when the notes give them).
fn check_counts<R: Real>(id: &str, r: &OdeResult<R>) {
    let d = counts_differ(id, r);
    assert!(d.is_none(), "{}", d.unwrap_or_default());
}

/// The options of a row: its method and `rtol = atol = <base>` (the first such statement).
fn base_options<'a, R: Real>(q: &str) -> Options<'a, R> {
    let tol = R::from_f64(number_after(q, "rtol = atol = "));
    Options::new(method_in(q), Tolerance::scalar(tol, tol))
}

/// `y′ = −y` on `[0, 1]` whose `f` is `bad` (NaN, ±∞) for `t > 1/2`, or reports failure.
fn decay_run<R: Real>(
    opts: &Options<'_, R>,
    bad: Option<R>,
) -> (OdeResult<R>, Vec<R>, Vec<Seen>, u32) {
    let half = R::HALF;
    let mut evals = 0;
    let mut sys = from_fn(1, |t: R, y: &[R], dy: &mut [R]| {
        evals += 1;
        if t > half {
            match bad {
                Some(v) => dy[0] = v,
                None => return RhsStatus::Failed,
            }
        } else {
            dy[0] = -y[0];
        }
        RhsStatus::Ok
    });
    let (r, y, s) = run_system(&mut sys, R::ZERO, &[R::ONE], R::ONE, opts);
    (r, y, s, evals)
}

/// `y′ = y²`, `y(0) = 1` (singular at `t = 1`) on `[0, 2]`.
fn square_run<R: Real>(opts: &Options<'_, R>) -> (OdeResult<R>, Vec<R>, Vec<Seen>) {
    let mut sys = from_fn(1, |_t: R, y: &[R], dy: &mut [R]| {
        dy[0] = y[0] * y[0];
        RhsStatus::Ok
    });
    run_system(&mut sys, R::ZERO, &[R::ONE], R::TWO, opts)
}

/// An HO run over its span `[0, 10]` (or to `t_end`).
fn ho_run<R: Real>(opts: &Options<'_, R>, t_end: R) -> (OdeResult<R>, Vec<R>, Vec<Seen>, u32) {
    let p = problem("HO");
    let mut sys = Sys { p, evals: 0 };
    let (r, y, s) = run_system(&mut sys, R::ZERO, &p.y0(), t_end, opts);
    (r, y, s, sys.evals)
}

/// The rows `ODE-<backend>-BEHAV-*` on `R`.
fn backend_rows<R: Real>(backend: &str) {
    let ho_end = R::from_i32(problem("HO").t_end);
    let id = |s: &str| format!("ODE-{backend}-BEHAV-{s}");

    // Step budget.
    let i = id("BUDGET-MISMATCHES");
    let q = quantity(&i);
    let mut o = base_options::<R>(&q);
    let budget: u32 = format!("{}", number_after(&q, "max_steps = "))
        .parse()
        .unwrap();
    o.max_steps = Some(budget);
    let (r, ..) = ho_run(&o, ho_end);
    let mut miss = Vec::new();
    if !(r.termination == Termination::StepBudget && r.steps_accepted == budget && r.t < ho_end) {
        miss.push(format!("{r:?}"));
    }
    check_counts(&i, &r);
    check_mismatches(&i, &miss);

    // Rejection limit.
    let i = id("REJECTION-LIMIT-MISMATCHES");
    let q = quantity(&i);
    let mut o = base_options::<R>(&q);
    o.h0 = Some(number_after(&q, "h0 = "));
    let limit: u32 = format!("{}", number_after(&q, "max_consecutive_rejections = "))
        .parse()
        .unwrap();
    o.max_consecutive_rejections = Some(limit);
    let (r, ..) = ho_run(&o, ho_end);
    let mut miss = Vec::new();
    if !(r.termination == Termination::RejectionLimit
        && r.steps_accepted == 0
        && r.steps_rejected == limit)
    {
        miss.push(format!("{r:?}"));
    }
    check_counts(&i, &r);
    check_mismatches(&i, &miss);

    // Step-size underflow at the singularity of y' = y^2.
    let i = id("UNDERFLOW-MISMATCHES");
    let q = quantity(&i);
    assert!(q.contains("y' = y^2, y(0) = 1") && q.contains("on [0, 2]"));
    let (r, ..) = square_run(&base_options::<R>(&q));
    let mut miss = Vec::new();
    if !(r.termination == Termination::StepSizeUnderflow && r.t < R::TWO) {
        miss.push(format!("{r:?}"));
    }
    check_counts(&i, &r);
    check_mismatches(&i, &miss);

    // NaN and +-inf from f.
    for (tag, bad, want) in [
        ("NAN", R::from_f64(f64::NAN), Termination::NanEncountered),
        (
            "POSINF",
            R::from_f64(f64::INFINITY),
            Termination::NonFiniteValue,
        ),
        (
            "NEGINF",
            R::from_f64(f64::NEG_INFINITY),
            Termination::NonFiniteValue,
        ),
    ] {
        let i = id(&format!("{tag}-MISMATCHES"));
        let q = quantity(&i);
        assert!(q.contains("y' = -y on [0, 1]") && q.contains("for t > 1/2"));
        let (r, y, steps, _) = decay_run(&base_options::<R>(&q), Some(bad));
        let mut miss = Vec::new();
        let last_ok = steps
            .iter()
            .rev()
            .find(|s| s.accepted)
            .map_or(r.t == R::ZERO, |s| s.end == r.t.to_parts());
        if !(r.termination == want
            && r.t <= R::HALF
            && last_ok
            && y.iter().all(|v| Real::is_finite(*v)))
        {
            miss.push(format!("{r:?}"));
        }
        check_counts(&i, &r);
        check_mismatches(&i, &miss);
    }

    // Invalid tolerances.
    for tag in ["RTOL-NEGATIVE", "ATOL-NEGATIVE", "RTOL-NAN", "ATOL-NAN"] {
        let i = id(&format!("{tag}-MISMATCHES"));
        let q = quantity(&i);
        let mut o = base_options::<R>(&q);
        if tag.starts_with("RTOL") {
            o.tol.rel = Tol::Scalar(R::from_f64(number_after(&q, "rtol = ")));
        } else {
            o.tol.abs = Tol::Scalar(R::from_f64(number_after(&q, "atol = ")));
        }
        let (r, _, _, evals) = ho_run(&o, ho_end);
        let mut miss = Vec::new();
        if !(r.termination == Termination::InvalidInput && evals == 0 && r.rhs_evaluations == 0) {
            miss.push(format!("{r:?}"));
        }
        check_counts(&i, &r);
        check_mismatches(&i, &miss);
    }

    // t_end = t0.
    let i = id("EQUAL-ENDS-MISMATCHES");
    let q = quantity(&i);
    let (r, y, steps, evals) = ho_run(&base_options::<R>(&q), R::ZERO);
    let y0: Vec<R> = problem("HO").y0();
    let mut miss = Vec::new();
    if !(r.termination == Termination::Reached
        && evals == 0
        && r.rhs_evaluations == 0
        && r.steps_accepted + r.steps_rejected == 0
        && steps.is_empty()
        && y.iter().zip(&y0).all(|(a, b)| a.to_parts() == b.to_parts()))
    {
        miss.push(format!("{r:?}"));
    }
    check_counts(&i, &r);
    check_mismatches(&i, &miss);

    // Backward LOGI from y(10) rounded to binary64.
    let mut cc = consts();
    let y10 = common::vector("ODE-REF-LOGI-Y0")["value"]
        .as_str()
        .unwrap()
        .parse::<f64>()
        .unwrap();
    // y_ref(0) = 1/(1 + C), C = (1/y10 − 1)·e^10: the logistic through (10, y10).
    let one = BigFloat::from_f64(1.0, P);
    let ten = BigFloat::from_f64(f64::from(problem("LOGI").t_end), P);
    let c = one
        .div(&BigFloat::from_f64(y10, P), P, RM)
        .sub(&one, P, RM)
        .mul(&ten.exp(P, RM, &mut cc), P, RM);
    let yref0 = one.div(&one.add(&c, P, RM), P, RM);
    for name in ["DOPRI5", "DOP853"] {
        let i = id(&format!("BACKWARD-{name}-MISMATCHES"));
        let q = quantity(&i);
        assert!(q.contains("LOGI backward from t = 10 (y(10) rounded to binary64) to 0"));
        let o = base_options::<R>(&q);
        let p = problem("LOGI");
        let mut sys = Sys { p, evals: 0 };
        let start = R::from_i32(p.t_end);
        let (r, y, steps) = run_system(&mut sys, start, &[R::from_f64(y10)], R::ZERO, &o);
        let mut miss = Vec::new();
        if !(r.termination == Termination::Reached
            && r.t == R::ZERO
            && !steps.is_empty()
            && steps.iter().all(|s| s.h < 0.0))
        {
            miss.push(format!("{r:?}"));
        }
        check_counts(&i, &r);
        check_mismatches(&i, &miss);
        let e = id(&format!("BACKWARD-{name}-ERR"));
        let tol = number_after(&quantity(&e), "rtol = atol = ");
        let err = common::to_f64(&big(y[0]).sub(&yref0, P, RM).abs()) / tol;
        println!("{e}: {err:.4e}");
        Bound::load(&e).check(err);
    }

    // The last step an ulp long: never StepSizeUnderflow. The run uses the first tolerance the
    // row states, rtol = atol = 1e-3, as the model does (its counts in the notes are those of
    // 1e-3); the row's trailing clause "rtol = atol = 1e-08 (f64) / 1e-16 (double-double) unless
    // stated" is the backend's default wording, to be corrected by a golden change.
    for name in ["DOPRI5", "DOP853"] {
        let i = id(&format!("ULP-REMAINDER-{name}-MISMATCHES"));
        let q = quantity(&i);
        assert!(q.contains("HO on [0, 1] without events"));
        let mut o = base_options::<R>(&q);
        let hmax = number_after(&q, "h0 = h_max = ");
        o.h0 = Some(hmax);
        o.h_max = Some(hmax);
        let (r, ..) = ho_run(&o, R::ONE);
        println!("{i}: {r:?}");
        let mut miss = Vec::new();
        if !(r.termination == Termination::Reached && r.t == R::ONE) {
            miss.push(format!("{r:?}"));
        }
        check_counts(&i, &r);
        check_mismatches(&i, &miss);
    }
}

/// The behaviour rows in f64.
///
/// Verifies: API-009, NUM-030
#[test]
fn f64_behaviour_rows() {
    backend_rows::<f64>("F64");
}

/// The behaviour rows in double-double.
///
/// Verifies: API-009, NUM-030
#[test]
fn double_double_behaviour_rows() {
    backend_rows::<DoubleDouble>("DD");
}

/// Remembers the last accepted state.
#[derive(Default)]
struct LastState(Vec<(f64, f64)>, Option<(f64, f64)>);

impl<R: Real> StepObserver<R> for LastState {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        self.0 = s.y.iter().map(|v| v.to_parts()).collect();
        self.1 = Some(s.t.to_parts());
    }
}

/// ODE-BEHAV-RHS-FAILED-MISMATCHES in one backend: misses.
fn rhs_failed<R: Real>() -> Vec<String> {
    let q = quantity("ODE-BEHAV-RHS-FAILED-MISMATCHES");
    assert!(q.contains("y' = -y on [0, 1]") && q.contains("for t > 1/2"));
    let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
    let mut miss = Vec::new();
    for m in Method::ALL {
        let half = R::HALF;
        let mut sys = from_fn(1, |t: R, y: &[R], dy: &mut [R]| {
            if t > half {
                return RhsStatus::Failed;
            }
            dy[0] = -y[0];
            RhsStatus::Ok
        });
        let mut y = [R::ONE];
        let mut ws = vec![R::ZERO; workspace_len(m, 1)];
        let mut last = LastState::default();
        let o = Options::new(m, Tolerance::scalar(tol, tol));
        let r = integrate(&mut sys, R::ZERO, &mut y, R::ONE, &o, &mut ws, &mut last);
        let state: Vec<_> = y.iter().map(|v| v.to_parts()).collect();
        if !(r.termination == Termination::RhsFailed
            && r.t <= R::HALF
            && last.1 == Some(r.t.to_parts())
            && state == last.0)
        {
            miss.push(format!("{} {m:?}: {r:?}", R::NAME));
        }
    }
    miss
}

/// A failing right-hand side ends the run with RhsFailed at the last accepted state, each method,
/// both backends (ODE-BEHAV-RHS-FAILED-MISMATCHES).
///
/// Verifies: API-009, NUM-030
#[test]
fn failing_rhs_ends_at_the_last_accepted_state() {
    let mut miss = rhs_failed::<f64>();
    miss.extend(rhs_failed::<DoubleDouble>());
    check_mismatches("ODE-BEHAV-RHS-FAILED-MISMATCHES", &miss);
}

/// A run with an evaluation counter that must stay at zero; returns a miss if it does not end with
/// InvalidInput without evaluating f.
#[allow(
    clippy::too_many_arguments,
    reason = "every input of integrate, varied one at a time"
)]
fn invalid<R: Real>(
    what: &str,
    n: usize,
    t0: R,
    y: &[R],
    t_end: R,
    opts: &Options<'_, R>,
    ws_len: usize,
    miss: &mut Vec<String>,
) {
    let mut evals = 0;
    let mut sys = from_fn(n, |_t: R, _y: &[R], dy: &mut [R]| {
        evals += 1;
        for d in dy.iter_mut() {
            *d = R::ZERO;
        }
        RhsStatus::Ok
    });
    let mut y = y.to_vec();
    let mut ws = vec![R::ZERO; ws_len];
    let r = integrate(
        &mut sys,
        t0,
        &mut y,
        t_end,
        opts,
        &mut ws,
        &mut ferro_fidelity_ode::NoObserver,
    );
    if !(r.termination == Termination::InvalidInput && evals == 0 && r.rhs_evaluations == 0) {
        miss.push(format!("{} {:?} {what}: {r:?}", R::NAME, opts.method));
    }
}

fn wrong_lengths<R: Real>(miss: &mut Vec<String>) {
    let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
    let n = 2;
    let y = vec![R::ONE; n];
    let short = vec![tol; n - 1];
    for m in Method::ALL {
        let ok = Options::new(m, Tolerance::scalar(tol, tol));
        let len = workspace_len(m, n);
        invalid("y short", n, R::ZERO, &y[..n - 1], R::ONE, &ok, len, miss);
        let mut o = ok;
        o.tol.abs = Tol::PerComponent(&short);
        invalid("abs tolerance short", n, R::ZERO, &y, R::ONE, &o, len, miss);
        let mut o = ok;
        o.tol.rel = Tol::PerComponent(&short);
        invalid("rel tolerance short", n, R::ZERO, &y, R::ONE, &o, len, miss);
        invalid(
            "workspace short",
            n,
            R::ZERO,
            &y,
            R::ONE,
            &ok,
            len - 1,
            miss,
        );
    }
}

/// y, a per-component tolerance or the workspace one element short: InvalidInput without
/// evaluating f, each method, both backends (ODE-BEHAV-WRONG-LENGTH-MISMATCHES; the Phi and S
/// slices come with the sensitivities in ROADMAP 10.4).
///
/// Verifies: API-009
#[test]
fn slices_one_short_are_invalid_input() {
    let mut miss = Vec::new();
    wrong_lengths::<f64>(&mut miss);
    wrong_lengths::<DoubleDouble>(&mut miss);
    check_mismatches("ODE-BEHAV-WRONG-LENGTH-MISMATCHES", &miss);
}

fn nonfinite_inputs<R: Real>(miss: &mut Vec<String>) {
    let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
    let bad = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    let y = [R::ONE];
    for m in Method::ALL {
        let ok = Options::new(m, Tolerance::scalar(tol, tol));
        let len = workspace_len(m, 1);
        for b in bad {
            let v = R::from_f64(b);
            invalid("t0", 1, v, &y, R::ONE, &ok, len, miss);
            invalid("t_end", 1, R::ZERO, &y, v, &ok, len, miss);
            invalid("y0", 1, R::ZERO, &[v], R::ONE, &ok, len, miss);
            let mut o = ok;
            o.h0 = Some(b);
            invalid("h0", 1, R::ZERO, &y, R::ONE, &o, len, miss);
        }
        let mut o = ok;
        o.h0 = Some(0.0);
        invalid("h0 = 0", 1, R::ZERO, &y, R::ONE, &o, len, miss);
        o.h0 = Some(-1.0);
        invalid(
            "h0 of the wrong sign",
            1,
            R::ZERO,
            &y,
            R::ONE,
            &o,
            len,
            miss,
        );
        o.h0 = Some(1.0);
        invalid(
            "h0 of the wrong sign (backward)",
            1,
            R::ONE,
            &y,
            R::ZERO,
            &o,
            len,
            miss,
        );
        let mut o = ok;
        o.h_min = Some(2.0);
        o.h_max = Some(1.0);
        invalid("h_min > h_max", 1, R::ZERO, &y, R::ONE, &o, len, miss);
    }
}

/// NaN or infinite t0, t_end, y0 or h0, h0 = 0 or of the wrong sign, h_min > h_max:
/// InvalidInput without evaluating f, each method, both backends
/// (ODE-BEHAV-NONFINITE-INPUT-MISMATCHES).
///
/// Verifies: API-009
#[test]
fn nonfinite_and_inconsistent_inputs_are_invalid_input() {
    let mut miss = Vec::new();
    nonfinite_inputs::<f64>(&mut miss);
    nonfinite_inputs::<DoubleDouble>(&mut miss);
    check_mismatches("ODE-BEHAV-NONFINITE-INPUT-MISMATCHES", &miss);
}

fn hmin_runs<R: Real>(miss: &mut Vec<String>) {
    let q = quantity("ODE-BEHAV-HMIN-MISMATCHES");
    let hmin = number_after(&q, "h_min = ");
    let base = quantity(&format!(
        "ODE-{}-BEHAV-UNDERFLOW-MISMATCHES",
        if R::NAME == "f64" { "F64" } else { "DD" }
    ));
    let mut o = base_options::<R>(&base);
    o.h_min = Some(hmin);
    let (r, _, steps) = square_run(&o);
    let all_above = steps.iter().all(|s| s.h.abs() >= hmin);
    // The size proposed after the last attempted step (or the starting step, when no step was
    // attempted: then it was already below h_min and only f(t0) and the starting step's Euler
    // evaluation happened).
    let next_below = steps.last().map_or(r.rhs_evaluations == 2, |last| {
        let c = o.method.controller();
        let after_rejection = steps.len() > 1 && !steps[steps.len() - 2].accepted;
        let next = last.h
            * if last.accepted {
                c.accepted_factor(last.err, after_rejection)
            } else {
                c.rejected_factor(last.err)
            };
        next.abs() < hmin
    });
    if !(r.termination == Termination::StepSizeUnderflow && all_above && next_below) {
        miss.push(format!("{} {r:?}", R::NAME));
    }
}

/// With h_min, the run of ODE-*-BEHAV-UNDERFLOW ends with StepSizeUnderflow at the first step whose
/// size would fall below h_min: every attempted step is at least h_min, the next proposed one is
/// below it (ODE-BEHAV-HMIN-MISMATCHES).
///
/// Verifies: API-009, NUM-030
#[test]
fn h_min_ends_the_run_at_the_first_smaller_step() {
    let mut miss = Vec::new();
    hmin_runs::<f64>(&mut miss);
    hmin_runs::<DoubleDouble>(&mut miss);
    check_mismatches("ODE-BEHAV-HMIN-MISMATCHES", &miss);
}

/// Within one step, a NaN anywhere among f's values outranks `±∞` anywhere among them, whatever
/// the stage order, and `±∞` among f's values outranks a NaN that the weights make of them in the
/// new state (ADR-0012 as amended 2026-12-18; carried from the review of PR #75). One DOPRI5 step
/// of size 1 from t = 0 lands on t_end = 1; f depends on t only: `+∞` at the stage c = 3/10, then
/// NaN (or `−∞`) at the stages after c = 4/5.
///
/// Verifies: API-009, NUM-030
#[test]
fn nan_outranks_infinity_among_the_stages() {
    let c = ferro_fidelity_ode::tableau::DOPRI5_C;
    let (lo, hi) = (c[1].0, c[3].0);
    for (late, want) in [
        (f64::NAN, Termination::NanEncountered),
        (f64::NEG_INFINITY, Termination::NonFiniteValue),
    ] {
        let mut sys = from_fn(1, |t: f64, _y: &[f64], dy: &mut [f64]| {
            dy[0] = if t > lo && t < hi {
                f64::INFINITY
            } else if t > hi {
                late
            } else {
                0.0
            };
            RhsStatus::Ok
        });
        let tol = common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR");
        let mut o = Options::new(Method::Dopri5, Tolerance::scalar(tol, tol));
        o.h0 = Some(1.0);
        let (r, y, _) = run_system(&mut sys, 0.0, &[1.0], 1.0, &o);
        assert_eq!(r.termination, want, "{r:?}");
        assert_eq!((r.t, r.steps_accepted, y[0]), (0.0, 0, 1.0));
    }
}
