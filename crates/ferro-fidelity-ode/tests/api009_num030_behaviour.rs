// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Behaviour rows of `tests/vectors/ode.toml` that ROADMAP 10.3 covers (API-009, NUM-030): the
//! exact terminations of the step budget, the rejection limit, step-size underflow (and
//! `h_min`), NaN and `±∞` from `f`, a failing right-hand side, invalid tolerances, wrong slice
//! lengths and non-finite inputs, `t_end = t0`, backward integration and the last step an ulp
//! long, in f64 and double-double; and since ADR-0012's amendment of 2026-12-19, a fixed step on
//! a span that overflows (`SpanOverflow`). Each row counts the runs that miss its specification
//! (`-MISMATCHES`, exact) or bounds an error (`-ERR`). The parameters of each run are read from
//! its row's text. The `Phi`/`S` slices of ODE-BEHAV-WRONG-LENGTH-MISMATCHES are checked here
//! since ROADMAP 10.4; the rows on events and the Jacobian are in `num031_dense_events.rs` and
//! `num032_sensitivities.rs`, the invariance rows of ROADMAP 10.5 in `num033_invariance.rs`.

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
    AcceptedStep, DoubleDouble, Method, OdeResult, Options, Real, RhsStatus, Sensitivities,
    StepObserver, Stepping, Termination, Tol, Tolerance, from_fn, integrate,
    integrate_sensitivities, workspace_len, workspace_len_sensitivities,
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
/// notes (notes without counts fail, `counts_differ`), and record the row in `counted`.
fn check_counts<R: Real>(id: &str, r: &OdeResult<R>, counted: &mut Vec<String>) {
    let d = counts_differ(id, r);
    assert!(d.is_none(), "{}", d.unwrap_or_default());
    counted.push(id.to_owned());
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

/// The rows `ODE-<backend>-BEHAV-*` on `R`; returns the rows whose model counts were checked.
fn backend_rows<R: Real>(backend: &str) -> Vec<String> {
    let mut counted = Vec::new();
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
    check_counts(&i, &r, &mut counted);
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
    check_counts(&i, &r, &mut counted);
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
    check_counts(&i, &r, &mut counted);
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
        check_counts(&i, &r, &mut counted);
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
        check_counts(&i, &r, &mut counted);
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
    check_counts(&i, &r, &mut counted);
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
        check_counts(&i, &r, &mut counted);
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
        check_counts(&i, &r, &mut counted);
        check_mismatches(&i, &miss);
    }

    // Frozen step sizes whose running sum reaches or passes t_end before the last size: the step
    // that would reach or pass t_end is the last and lands on t_end; the remaining sizes are not
    // used, and every step has the sign of t_end − t0 (issue #82, ADR-0012 as amended
    // 2026-12-23).
    for name in [
        "FROZEN-OVERSHOOT",
        "FROZEN-REACH",
        "FROZEN-OVERSHOOT-BACKWARD",
    ] {
        let i = id(&format!("{name}-MISMATCHES"));
        let q = quantity(&i);
        let sizes = sizes_after(&q, "frozen step sizes (");
        let accepted: u32 = format!("{}", number_after(&q, "exactly after "))
            .parse()
            .unwrap();
        let mut o = base_options::<R>(&q);
        o.stepping = Stepping::Frozen(&sizes);
        let backward = name.ends_with("BACKWARD");
        let (t0, t_end) = if backward {
            assert!(q.contains("from t = 1 back to 0"));
            (R::ONE, R::ZERO)
        } else {
            assert!(q.contains("HO on [0, 1] without events"));
            (R::ZERO, R::ONE)
        };
        let p = problem("HO");
        let mut sys = Sys { p, evals: 0 };
        let (r, _, steps) = run_system(&mut sys, t0, &p.y0(), t_end, &o);
        println!("{i}: {r:?}");
        let mut miss = Vec::new();
        let signed = steps
            .iter()
            .all(|s| if backward { s.h < 0.0 } else { s.h > 0.0 });
        if !(r.termination == Termination::Reached
            && r.t == t_end
            && r.steps_accepted == accepted
            && usize::try_from(accepted).is_ok_and(|a| a < sizes.len())
            && signed)
        {
            miss.push(format!("{r:?} {steps:?}"));
        }
        check_counts(&i, &r, &mut counted);
        check_mismatches(&i, &miss);
    }
    counted
}

/// The comma-separated numbers after `key` up to the next `)` of a row's quantity.
fn sizes_after(q: &str, key: &str) -> Vec<f64> {
    let rest = &q[q.find(key).unwrap() + key.len()..];
    rest[..rest.find(')').unwrap()]
        .split(',')
        .map(|v| v.trim().parse::<f64>().unwrap())
        .collect()
}

/// The rows whose model counts the behaviour runs of `backend` check: every
/// `ODE-<backend>-BEHAV-*-MISMATCHES` row of the vector file, each once. Pinned as a set so that a
/// row cannot drop out of the count check unnoticed (review of PR #76).
fn assert_all_counted(backend: &str, counted: &[String]) {
    let prefix = format!("ODE-{backend}-BEHAV-");
    let mut want: Vec<String> = common::ode_vectors()
        .iter()
        .map(|v| v["id"].as_str().unwrap().to_owned())
        .filter(|id| id.starts_with(&prefix) && id.ends_with("-MISMATCHES"))
        .collect();
    let mut got = counted.to_vec();
    want.sort();
    got.sort();
    assert!(!want.is_empty(), "no {prefix}*-MISMATCHES rows");
    assert_eq!(got, want, "{backend}: rows whose model counts are checked");
    for id in &want {
        assert!(
            common::model_counts(id).is_some(),
            "{id}: no model counts in the notes"
        );
    }
}

/// The behaviour rows in f64.
///
/// Verifies: API-009, NUM-030
#[test]
fn f64_behaviour_rows() {
    let counted = backend_rows::<f64>("F64");
    assert_all_counted("F64", &counted);
}

/// The behaviour rows in double-double.
///
/// Verifies: API-009, NUM-030
#[test]
fn double_double_behaviour_rows() {
    let counted = backend_rows::<DoubleDouble>("DD");
    assert_all_counted("DD", &counted);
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
        // Phi/S one short (and the workspace of the variational equations one short), each kind.
        for kind in [Sensitivities::Stm, Sensitivities::StmAndParams] {
            let mut o = ok;
            o.sensitivities = kind;
            let np = problem("HO").n_params();
            let full =
                common::identity_sens::<R>(n, if kind == Sensitivities::Stm { 0 } else { np });
            let wl = workspace_len_sensitivities(m, n, kind, np);
            for (what, sl, wsl) in [
                ("Phi/S short", full.len() - 1, wl),
                ("variational workspace short", full.len(), wl - 1),
            ] {
                let mut sys = common::JacSys::new("HO");
                let mut yy = y.clone();
                let mut sens = full[..sl].to_vec();
                let mut ws = vec![R::ZERO; wsl];
                let r = integrate_sensitivities(
                    &mut sys,
                    R::ZERO,
                    &mut yy,
                    &mut sens,
                    R::ONE,
                    &o,
                    &mut ws,
                    &mut ferro_fidelity_ode::NoObserver,
                );
                if !(r.termination == Termination::InvalidInput
                    && sys.evals == 0
                    && sys.jac_evals == 0
                    && r.rhs_evaluations == 0)
                {
                    miss.push(format!("{} {m:?} {kind:?} {what}: {r:?}", R::NAME));
                }
            }
        }
    }
}

/// y, a per-component tolerance, Phi/S (each kind of sensitivities) or the workspace one element
/// short: InvalidInput without evaluating f or the Jacobian, each method, both backends
/// (ODE-BEHAV-WRONG-LENGTH-MISMATCHES).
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

/// The model counts fail closed (review of PR #76): for every behaviour row whose counts the runs
/// check, the registered notes give them and a run with exactly those counts passes, while the
/// same notes with `, evaluations ` reworded (an in-memory copy; the vector file is untouched) make
/// the check fail instead of skipping it.
///
/// Verifies: API-009, NUM-030
#[test]
fn reworded_notes_fail_the_count_check() {
    for backend in ["F64", "DD"] {
        let prefix = format!("ODE-{backend}-BEHAV-");
        let ids: Vec<String> = common::ode_vectors()
            .iter()
            .map(|v| v["id"].as_str().unwrap().to_owned())
            .filter(|id| id.starts_with(&prefix) && id.ends_with("-MISMATCHES"))
            .collect();
        assert!(!ids.is_empty(), "no {prefix}*-MISMATCHES rows");
        for id in &ids {
            let notes = common::notes(id);
            let (a, r, e) = common::counts_in_notes(&notes)
                .unwrap_or_else(|| panic!("{id}: no model counts in the notes"));
            let run = OdeResult {
                t: <f64 as Real>::ZERO,
                steps_accepted: a,
                steps_rejected: r,
                rhs_evaluations: e,
                h_last: <f64 as Real>::ZERO,
                error_norm_last: <f64 as Real>::ZERO,
                termination: Termination::Reached,
            };
            assert_eq!(common::counts_differ_in(id, &notes, &run), None);
            let reworded = notes.replace(", evaluations ", ", evals ");
            assert_ne!(reworded, notes, "{id}");
            assert!(
                common::counts_differ_in(id, &reworded, &run).is_some(),
                "{id}: reworded notes pass the count check"
            );
        }
    }
}

/// The options of the run of ODE-<backend>-BEHAV-REJECTION-LIMIT-MISMATCHES without its limit:
/// HO, DOPRI5, `h0 = 8`, whose first attempts are rejected.
fn h0_options<'a, R: Real>(backend: &str) -> Options<'a, R> {
    let q = quantity(&format!("ODE-{backend}-BEHAV-REJECTION-LIMIT-MISMATCHES"));
    let mut o = base_options::<R>(&q);
    o.h0 = Some(number_after(&q, "h0 = "));
    o
}

fn budget_counts_accepted<R: Real>(backend: &str) {
    let ho_end = R::from_i32(problem("HO").t_end);
    let budget: u32 = format!(
        "{}",
        number_after(
            &quantity(&format!("ODE-{backend}-BEHAV-BUDGET-MISMATCHES")),
            "max_steps = "
        )
    )
    .parse()
    .unwrap();
    let o = h0_options::<R>(backend);
    let (full, _, all, _) = ho_run(&o, ho_end);
    assert_eq!(full.termination, Termination::Reached, "{full:?}");
    // The attempts up to the budget-th accepted step, as the unlimited run made them.
    let mut accepted = 0;
    let upto = all
        .iter()
        .position(|s| {
            accepted += u32::from(s.accepted);
            accepted == budget
        })
        .unwrap();
    let prefix = &all[..=upto];
    let rejected = u32::try_from(prefix.iter().filter(|s| !s.accepted).count()).unwrap();
    let attempted = budget + rejected;
    // The run separates the two rules: the budget lies above the accepted steps of its first
    // `budget` attempts and below the attempts of its first `budget` accepted steps.
    assert!(rejected > 0 && budget < full.steps_accepted, "{full:?}");
    let mut o = o;
    o.max_steps = Some(budget);
    let (r, _, steps, evals) = ho_run(&o, ho_end);
    let what = format!("{backend} max_steps = {budget}: {r:?}");
    assert_eq!(r.termination, Termination::StepBudget, "{what}");
    assert_eq!(
        (r.steps_accepted, r.steps_rejected),
        (budget, rejected),
        "{what}"
    );
    assert!(r.steps_accepted == budget && budget < attempted, "{what}");
    assert_eq!(r.rhs_evaluations, evals, "{what}");
    assert!(r.t < ho_end && r.t.to_parts() == prefix[upto].end, "{what}");
    assert_eq!(steps.len(), prefix.len(), "{what}");
    for (a, b) in steps.iter().zip(prefix) {
        assert!(
            a.accepted == b.accepted && a.h.to_bits() == b.h.to_bits() && a.end == b.end,
            "{what}: {a:?} vs {b:?}"
        );
    }
}

/// The step budget counts accepted steps, not attempts (API-009, ODE-CTRL-DEFAULT-MAX-STEPS; the
/// decision of ROADMAP 10.3, unlike Hairer's NMAX): the HO run of the REJECTION-LIMIT rows without
/// the limit is rejected before its first acceptance; with `max_steps` the budget of the BUDGET
/// rows it ends with StepBudget after exactly that many accepted steps and the rejections among
/// them, the attempts of the unlimited run up to there, in f64 and double-double.
///
/// Verifies: API-009, NUM-030
#[test]
fn the_step_budget_counts_accepted_steps() {
    budget_counts_accepted::<f64>("F64");
    budget_counts_accepted::<DoubleDouble>("DD");
}

/// The longest run of consecutive rejections in a recorded run.
fn longest_rejection_run(steps: &[Seen]) -> u32 {
    let (mut cur, mut best) = (0, 0);
    for s in steps {
        cur = if s.accepted { 0 } else { cur + 1 };
        best = best.max(cur);
    }
    best
}

/// The accuracy runs `ODE-<backend>-*-T*-ERR` whose rejections are interleaved with acceptances
/// (more rejections in all than in its longest run of them): with the limit one above its longest
/// run the run is unchanged, and with the limit equal to it the run ends with RejectionLimit at
/// that run of rejections. Returns the number of such runs.
fn rejection_resets<R: Real>(backend: &str) -> usize {
    let ids: Vec<String> = common::ode_vectors()
        .iter()
        .map(|v| v["id"].as_str().unwrap().to_owned())
        .filter(|id| {
            id.starts_with(&format!("ODE-{backend}-DOP"))
                && id.ends_with("-ERR")
                && id.split('-').any(|p| p.len() == 3 && p.starts_with('T'))
        })
        .collect();
    let mut interleaved = 0;
    for id in &ids {
        let p = problem(id.split('-').nth(3).unwrap());
        let tol = R::from_f64(common::tol_of_id(id));
        let mut o = Options::new(common::method_of_id(id), Tolerance::scalar(tol, tol));
        let t_end = R::from_i32(p.t_end);
        let mut sys = Sys { p, evals: 0 };
        let (full, _, steps) = run_system(&mut sys, R::ZERO, &p.y0(), t_end, &o);
        let longest = longest_rejection_run(&steps);
        if full.steps_rejected <= longest {
            continue;
        }
        interleaved += 1;
        o.max_consecutive_rejections = Some(longest + 1);
        let mut sys = Sys { p, evals: 0 };
        let (r, ..) = run_system(&mut sys, R::ZERO, &p.y0(), t_end, &o);
        assert_eq!(r, full, "{id}: limit {}", longest + 1);
        o.max_consecutive_rejections = Some(longest);
        let mut sys = Sys { p, evals: 0 };
        let (r, _, seen) = run_system(&mut sys, R::ZERO, &p.y0(), t_end, &o);
        assert_eq!(r.termination, Termination::RejectionLimit, "{id}: {r:?}");
        assert_eq!(longest_rejection_run(&seen), longest, "{id}: {r:?}");
        assert!(seen.last().is_some_and(|s| !s.accepted), "{id}: {r:?}");
    }
    interleaved
}

/// `max_consecutive_rejections` counts consecutive rejections only; an accepted step resets the
/// count (API-009). For every accuracy run, f64 (ODE-F64-*-T*-ERR) and, since ROADMAP 10.5,
/// double-double (ODE-DD-*-T*-ERR), whose rejections are interleaved with acceptances, the limit
/// one above its longest run of rejections leaves the run unchanged, and the limit equal to it
/// ends the run with RejectionLimit at that run of rejections.
///
/// Verifies: API-009, NUM-030
#[test]
fn an_accepted_step_resets_the_rejection_count() {
    let f64_runs = rejection_resets::<f64>("F64");
    let dd_runs = rejection_resets::<DoubleDouble>("DD");
    println!("interleaved rejections: {f64_runs} f64 runs, {dd_runs} double-double runs");
    assert!(
        f64_runs > 0 && dd_runs > 0,
        "no accuracy run with interleaved rejections (f64 {f64_runs}, double-double {dd_runs})"
    );
}

fn h0_clipped<R: Real>(backend: &str) {
    let mut o = h0_options::<R>(backend);
    let hmax = number_after(
        &quantity(&format!(
            "ODE-{backend}-BEHAV-ULP-REMAINDER-DOPRI5-MISMATCHES"
        )),
        "h0 = h_max = ",
    );
    assert!(o.h0.is_some_and(|h0| h0 > hmax));
    o.h_max = Some(hmax);
    let (r, _, steps, _) = ho_run(&o, R::from_i32(problem("HO").t_end));
    assert_eq!(r.termination, Termination::Reached, "{r:?}");
    assert_eq!(
        steps[0].h.to_bits(),
        hmax.to_bits(),
        "{backend}: {:?}",
        steps[0]
    );
    assert!(steps.iter().all(|s| s.h.abs() <= hmax), "{backend}: {r:?}");
}

/// A user `h0` above `h_max` is clipped to `h_max`: the HO run with `h0 = 8` of the
/// REJECTION-LIMIT rows and `h_max` of the ULP-REMAINDER rows attempts `h_max` first, in f64 and
/// double-double.
///
/// Verifies: API-009
#[test]
fn h0_above_h_max_is_clipped() {
    h0_clipped::<f64>("F64");
    h0_clipped::<DoubleDouble>("DD");
}

fn h_min_boundary<R: Real>(backend: &str) {
    let ho_end = R::from_i32(problem("HO").t_end);
    let o = h0_options::<R>(backend);
    let (full, _, steps, _) = ho_run(&o, ho_end);
    // The smallest attempted size of a step other than the last (one that does not land on t_end).
    let end = ho_end.to_f64();
    let hmin = steps
        .iter()
        .filter(|s| (s.t + s.h).to_bits() != end.to_bits())
        .map(|s| s.h.abs())
        .fold(f64::INFINITY, f64::min);
    assert!(hmin.is_finite() && hmin > 0.0, "{backend}: {full:?}");
    let mut o = o;
    o.h_min = Some(hmin);
    let (r, ..) = ho_run(&o, ho_end);
    assert_eq!(r, full, "{backend}: h_min = {hmin}");
    assert_eq!(r.termination, Termination::Reached, "{r:?}");
}

/// `h_min` is inclusive: a step of size exactly `h_min` is taken (`|h| < h_min` ends the run, not
/// `|h| ≤ h_min`). The HO run of the REJECTION-LIMIT rows without the limit, with `h_min` its
/// smallest attempted size other than the last step's, is the same run, in f64 and double-double.
///
/// Verifies: API-009, NUM-030
#[test]
fn a_step_of_exactly_h_min_is_taken() {
    h_min_boundary::<f64>("F64");
    h_min_boundary::<DoubleDouble>("DD");
}

/// A run of `y′ = 0` (`y(t0) = 1`) from `t0` to `t_end` with `stepping`; returns the result, the
/// final state and the evaluations of `f`.
fn zero_run<R: Real>(
    m: Method,
    stepping: Stepping<'_>,
    t0: R,
    t_end: R,
) -> (OdeResult<R>, Vec<R>, u32) {
    let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
    let mut o = Options::new(m, Tolerance::scalar(tol, tol));
    o.stepping = stepping;
    let mut evals = 0;
    let mut sys = from_fn(1, |_t: R, _y: &[R], dy: &mut [R]| {
        evals += 1;
        dy[0] = R::ZERO;
        RhsStatus::Ok
    });
    let (r, y, _) = run_system(&mut sys, t0, &[R::ONE], t_end, &o);
    (r, y, evals)
}

fn span_overflow<R: Real>(backend: &str) {
    let max = R::from_f64(f64::MAX);
    let half = max / R::TWO;
    for m in Method::ALL {
        // The span ±2·MAX is not finite: SpanOverflow before any evaluation, y unchanged, forward
        // and backward, for one step and for several.
        for (t0, t_end) in [(-max, max), (max, -max)] {
            for steps in [1, 2, 16] {
                let (r, y, evals) = zero_run(m, Stepping::Fixed(steps), t0, t_end);
                let what = format!("{backend} {m:?} Fixed({steps}) on [{t0:?}, {t_end:?}]");
                assert_eq!(r.termination, Termination::SpanOverflow, "{what}");
                assert_eq!((evals, r.rhs_evaluations), (0, 0), "{what}: evaluations");
                assert_eq!(
                    (r.steps_accepted, r.steps_rejected),
                    (0, 0),
                    "{what}: steps"
                );
                assert_eq!(r.t, t0, "{what}: t");
                assert_eq!(y, [R::ONE], "{what}: y");
            }
        }
        // Controls. A span of MAX (from −MAX/2 to MAX/2) is finite: the fixed run reaches t_end.
        let (r, y, _) = zero_run(m, Stepping::Fixed(2), -half, half);
        assert_eq!(
            r.termination,
            Termination::Reached,
            "{backend} {m:?} span MAX"
        );
        assert_eq!(
            (r.t, r.steps_accepted),
            (half, 2),
            "{backend} {m:?} span MAX"
        );
        assert_eq!(y, [R::ONE], "{backend} {m:?} span MAX: y");
        // Frozen steps compute no span: MAX, then the last step t_end − 0 = MAX, reach t_end.
        let sizes = [f64::MAX, f64::MAX];
        let (r, _, _) = zero_run(m, Stepping::Frozen(&sizes), -max, max);
        assert_eq!(
            r.termination,
            Termination::Reached,
            "{backend} {m:?} frozen"
        );
        assert_eq!(r.t, max, "{backend} {m:?} frozen");
    }
}

/// A fixed step on a span wider than the largest finite value ends with SpanOverflow before any
/// evaluation of `f` (ADR-0012 as amended 2026-12-19); a finite span of MAX and frozen steps over
/// the same ends are not affected.
///
/// Verifies: API-009
#[test]
fn a_fixed_step_on_a_span_that_overflows_is_span_overflow() {
    span_overflow::<f64>("F64");
    span_overflow::<DoubleDouble>("DD");
}
