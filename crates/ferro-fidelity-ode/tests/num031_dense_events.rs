// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Dense output, output times and events of ADR-0012 against the rows of `tests/vectors/ode.toml`
//! that ROADMAP 10.4 covers (NUM-031, API-009): the observed order of the continuous extensions
//! (ODE-*-DENSE-ORDER), the event counts, directions and location errors on closed-form crossings
//! (ODE-*-EVENTS-COUNT, -TERR), the documented even-roots limitation (ODE-*-BEHAV-EVEN-ROOTS-*),
//! terminal events (ODE-BEHAV-TERMINAL-EVENT-MISMATCHES) and ties (ODE-BEHAV-EVENT-TIES-
//! MISMATCHES), in f64 and double-double, each row loaded by id. Hand-value tests pin what a
//! single-line change of the new code would break: the dense-output weights (polynomial
//! reproduction), the direction filter, the strict sign test and the `g = 0` at a step end
//! convention, terminal handling, the order of ties, and output times served without shortening a
//! step.

#![allow(
    clippy::panic,
    clippy::suboptimal_flops,
    clippy::maybe_infinite_iter,
    clippy::type_complexity,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::{
    Bound, Ev, EventObserver, G, P, RM, Sys, big, check_mismatches, consts, number_after,
    parse_dec, parts, problem, q, quantity, to_f64, vector,
};
use ferro_fidelity_ode::{
    AcceptedStep, Direction, DoubleDouble, Method, OdeResult, Options, Real, RhsStatus,
    StepObserver, Stepping, Termination, Tolerance, from_fn, integrate, workspace_len,
};

fn name(m: Method) -> &'static str {
    match m {
        Method::Dopri5 => "DOPRI5",
        Method::Dop853 => "DOP853",
    }
}

// --- dense order ------------------------------------------------------------------------------

/// Evaluates the continuous extension of each accepted step at `θ`.
struct AtTheta<R> {
    theta: R,
    values: Vec<R>,
}

impl<R: Real> StepObserver<R> for AtTheta<R> {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        let ip = s.dense.unwrap();
        let mut out = vec![R::ZERO; ip.len()];
        ip.eval_theta(self.theta, &mut out);
        self.values = out;
    }
}

/// The step counts `N` of a DENSE-ORDER row (`N in [a, b, c]`).
fn dense_steps(q: &str) -> Vec<u32> {
    let at = q.find("N in [").unwrap() + "N in [".len();
    let rest = &q[at..];
    rest[..rest.find(']').unwrap()]
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect()
}

/// The local interpolation error at `θ = 1/2` of one step of size `h = 10/N` from the HO state at
/// `t = 1` (cos 1, −sin 1, rounded to the backend) against the exact solution from that state.
fn dense_error<R: Real>(m: Method, steps: u32) -> f64 {
    let p = problem("HO");
    let h = R::from_i32(10) / R::from_f64(f64::from(steps));
    let t0 = R::ONE;
    let y0 = [Real::cos(t0), -Real::sin(t0)];
    let mut opts = Options::new(m, Tolerance::scalar(R::ONE, R::ONE));
    opts.stepping = Stepping::Fixed(1);
    opts.dense = true;
    let mut sys = Sys { p, evals: 0 };
    let mut y = y0.to_vec();
    let mut ws = vec![R::ZERO; workspace_len(m, 2)];
    let mut obs = AtTheta {
        theta: R::HALF,
        values: Vec::new(),
    };
    let r = integrate(&mut sys, t0, &mut y, t0 + h, &opts, &mut ws, &mut obs);
    assert_eq!(r.termination, Termination::Reached);
    assert_eq!(r.h_last, h, "the step of size h exactly");
    let mut cc = consts();
    let s = big(h).div(&BigFloat::from_f64(2.0, P), P, RM);
    let (c, sn) = (s.cos(P, RM, &mut cc), s.sin(P, RM, &mut cc));
    let (a, b) = (big(y0[0]), big(y0[1]));
    // y(t0 + s) = (a cos s + b sin s, −a sin s + b cos s) (ω = 1)
    let exact = [
        a.mul(&c, P, RM).add(&b.mul(&sn, P, RM), P, RM),
        b.mul(&c, P, RM).sub(&a.mul(&sn, P, RM), P, RM),
    ];
    obs.values
        .iter()
        .zip(&exact)
        .map(|(&v, e)| to_f64(&big(v).sub(e, P, RM).abs()))
        .fold(0.0, f64::max)
}

fn dense_order_rows<R: Real>(backend: &str) {
    for m in Method::ALL {
        let id = format!("ODE-{backend}-{}-DENSE-ORDER", name(m));
        let q = quantity(&id);
        assert!(q.contains("theta = 1/2") && q.contains("h = 10/N") && q.contains("at t = 1"));
        let steps = dense_steps(&q);
        let errs: Vec<f64> = steps.iter().map(|&n| dense_error::<R>(m, n)).collect();
        let b = Bound::load(&id);
        for (i, w) in steps.windows(2).enumerate() {
            let slope = (errs[i] / errs[i + 1]).ln() / (f64::from(w[1]) / f64::from(w[0])).ln();
            println!("{id}: N {} -> {}: slope {slope:.3}", w[0], w[1]);
            b.check(slope);
        }
    }
}

/// The observed order of the continuous extensions (order 4 and 7, local error order 5 and 8) on
/// HO, f64.
///
/// Verifies: NUM-031
#[test]
fn f64_dense_order_rows() {
    dense_order_rows::<f64>("F64");
}

/// The same in double-double.
///
/// Verifies: NUM-031
#[test]
fn double_double_dense_order_rows() {
    dense_order_rows::<DoubleDouble>("DD");
}

// --- events on closed-form crossings ------------------------------------------------------------

/// The event of an event problem of the vector file and the reference row prefix of its crossings.
fn event_of(pid: &str) -> (Ev, &'static str, &'static str) {
    let ev = |c: f64, direction| Ev {
        g: G::Level(c),
        direction,
        terminal: false,
        time_tol: None,
    };
    match pid {
        "HO" => (ev(0.0, Direction::Both), "HO", "ODE-REF-EVENT-HO-Y0-T"),
        "HOFALL" => (ev(0.0, Direction::Falling), "HO", "ODE-REF-EVENT-HO-Y0-T"),
        "ECOS" => (ev(2.0, Direction::Both), "ECOS", "ODE-REF-EVENT-ECOS-Y2-T"),
        "LOGI" => (
            ev(q(3, 4), Direction::Rising),
            "LOGI",
            "ODE-REF-EVENT-LOGI-Y34-T",
        ),
        other => panic!("no event problem {other}"),
    }
}

/// The registered crossings `(time, direction)` with prefix `prefix`, in order.
fn crossings(prefix: &str) -> Vec<(String, Direction)> {
    (0..)
        .map(|k| format!("{prefix}{k}"))
        .take_while(|id| {
            common::ode_vectors()
                .iter()
                .any(|v| v["id"].as_str() == Some(id))
        })
        .map(|id| {
            let q = quantity(&id);
            let d = if q.ends_with("(rising)") {
                Direction::Rising
            } else {
                assert!(q.ends_with("(falling)"), "{id}: no direction");
                Direction::Falling
            };
            (vector(&id)["value"].as_str().unwrap().to_owned(), d)
        })
        .collect()
}

/// An event run as a row's text states it.
fn event_run<R: Real>(
    id: &str,
    m: Method,
    pid: &str,
    ev: Ev,
) -> (OdeResult<R>, EventObserver<R>, Vec<R>) {
    let q = quantity(id);
    let tol = R::from_f64(number_after(&q, "rtol = atol = "));
    let time_tol = number_after(&q, "time tolerance ");
    let p = problem(pid);
    let opts = Options::new(m, Tolerance::scalar(tol, tol));
    let mut obs = EventObserver::new(vec![Ev {
        time_tol: Some(time_tol),
        ..ev
    }]);
    let mut sys = Sys { p, evals: 0 };
    let mut y = p.y0::<R>();
    let mut ws = vec![R::ZERO; workspace_len(m, p.n)];
    let r = integrate(
        &mut sys,
        R::ZERO,
        &mut y,
        R::from_i32(p.t_end),
        &opts,
        &mut ws,
        &mut obs,
    );
    (r, obs, y)
}

fn event_rows<R: Real>(backend: &str) {
    let mut cc = consts();
    for m in Method::ALL {
        for pid in ["HO", "HOFALL", "ECOS", "LOGI"] {
            let base = format!("ODE-{backend}-{}-{pid}-EVENTS", name(m));
            let (ev, problem_id, prefix) = event_of(pid);
            let q = quantity(&format!("{base}-COUNT"));
            assert!(
                q.contains(&format!("{} on {problem_id},", name(m))),
                "{base}: `{q}`"
            );
            let filter = match ev.direction {
                Direction::Both => "(both directions)",
                Direction::Rising => "(rising only)",
                Direction::Falling => "(falling only)",
            };
            assert!(q.contains(filter), "{base}: filter `{q}`");
            let (r, obs, _) = event_run::<R>(&format!("{base}-COUNT"), m, problem_id, ev);
            assert_eq!(r.termination, Termination::Reached, "{base}");
            let want: Vec<_> = crossings(prefix)
                .into_iter()
                .filter(|(_, d)| ev.direction == Direction::Both || *d == ev.direction)
                .collect();
            let count = Bound::load(&format!("{base}-COUNT")).count();
            assert_eq!(
                obs.reports.len(),
                usize::try_from(count).unwrap(),
                "{base}-COUNT: {:?}",
                obs.reports
            );
            assert_eq!(want.len(), obs.reports.len(), "{base}: reference crossings");
            let mut terr: f64 = 0.0;
            for (rep, (t_ref, d)) in obs.reports.iter().zip(&want) {
                assert_eq!(rep.direction, *d, "{base}: direction");
                assert_eq!(rep.index, 0);
                assert!(!rep.terminal);
                let t = big_f64_parts(rep.t);
                let e = to_f64(&t.sub(&parse_dec(t_ref, &mut cc), P, RM).abs());
                terr = terr.max(e);
            }
            for w in obs.reports.windows(2) {
                assert!(
                    R::from_parts(w[0].t.0, w[0].t.1) < R::from_parts(w[1].t.0, w[1].t.1),
                    "{base}: not in time order"
                );
            }
            println!("{base}-TERR: {terr:.3e}");
            Bound::load(&format!("{base}-TERR")).check(terr);
        }
    }
}

fn big_f64_parts(t: (f64, f64)) -> BigFloat {
    common::big_f64(t.0).add(&common::big_f64(t.1), P, RM)
}

/// Event counts, directions, order and location errors on HO, ECOS and LOGI, f64.
///
/// Verifies: NUM-031
#[test]
fn f64_event_rows() {
    event_rows::<f64>("F64");
}

/// The same in double-double.
///
/// Verifies: NUM-031
#[test]
fn double_double_event_rows() {
    event_rows::<DoubleDouble>("DD");
}

fn even_roots_rows<R: Real>(backend: &str) {
    for (kind, hmax) in [("ONE-STEP", None), ("HMAX", Some(()))] {
        let id = format!("ODE-{backend}-BEHAV-EVEN-ROOTS-{kind}-EVENTS");
        let q = quantity(&id);
        let base_q = quantity(&format!("ODE-{backend}-BEHAV-EVEN-ROOTS-ONE-STEP-EVENTS"));
        assert!(
            base_q.contains("HO, DOP853")
                && base_q.contains("g = (t - c)^2 - 2^-20")
                && base_q.contains("c = 1001/1000")
        );
        let tol = R::from_f64(number_after(&base_q, "rtol = atol = "));
        let mut opts = Options::new(Method::Dop853, Tolerance::scalar(tol, tol));
        if hmax.is_some() {
            assert!(q.contains("h_max = 2^-11"));
            opts.h_max = Some(2.0_f64.powi(-11));
        }
        let p = problem("HO");
        let mut obs = EventObserver::<R>::new(vec![Ev {
            g: G::EvenRoots {
                num: 1001, // lint: allow-literal(c = 1001/1000 of the row's text)
                den: 1000,
                d: 2.0_f64.powi(-10),
            },
            direction: Direction::Both,
            terminal: false,
            time_tol: None,
        }]);
        let mut sys = Sys { p, evals: 0 };
        let mut y = p.y0::<R>();
        let mut ws = vec![R::ZERO; workspace_len(Method::Dop853, p.n)];
        let r = integrate(
            &mut sys,
            R::ZERO,
            &mut y,
            R::from_i32(p.t_end),
            &opts,
            &mut ws,
            &mut obs,
        );
        assert_eq!(r.termination, Termination::Reached, "{id}");
        let count = u32::try_from(obs.reports.len()).unwrap();
        assert_eq!(count, Bound::load(&id).count(), "{id}: {:?}", obs.reports);
    }
}

/// An even number of roots inside one step is not detected (the documented limitation), and
/// `h_max` below the root spacing finds both, f64 and double-double.
///
/// Verifies: NUM-031
#[test]
fn even_roots_rows_both_backends() {
    even_roots_rows::<f64>("F64");
    even_roots_rows::<DoubleDouble>("DD");
}

// --- terminal events and ties -------------------------------------------------------------------

fn terminal_misses<R: Real>(backend: &str, miss: &mut Vec<String>) {
    let q = quantity("ODE-BEHAV-TERMINAL-EVENT-MISMATCHES");
    assert!(q.contains("LOGI with the event y = 3/4 (rising) terminal"));
    for m in Method::ALL {
        let id = format!("ODE-{backend}-{}-LOGI-EVENTS-COUNT", name(m));
        let (ev, _, _) = event_of("LOGI");
        let (r0, obs0, _) = event_run::<R>(&id, m, "LOGI", ev);
        let (r1, obs1, y1) = event_run::<R>(
            &id,
            m,
            "LOGI",
            Ev {
                terminal: true,
                ..ev
            },
        );
        let ok = r0.termination == Termination::Reached
            && obs0.reports.len() == 1
            && r1.termination == Termination::TerminalEvent
            && obs1.reports.len() == 1
            && obs1.reports[0].terminal
            && r1.t.to_parts() == obs0.reports[0].t
            && parts(&y1) == obs0.reports[0].y
            && obs1.reports[0].y == obs0.reports[0].y;
        if !ok {
            miss.push(format!(
                "{backend} {m:?}: {r1:?} {:?} vs {:?}",
                obs1.reports, obs0.reports
            ));
        }
    }
}

/// A terminal event ends the run at the time the same event reports as non-terminal, bit for bit,
/// with the interpolated state, each method, both backends.
///
/// Verifies: NUM-031, API-009
#[test]
fn terminal_event_rows() {
    let mut miss = Vec::new();
    terminal_misses::<f64>("F64", &mut miss);
    terminal_misses::<DoubleDouble>("DD", &mut miss);
    check_mismatches("ODE-BEHAV-TERMINAL-EVENT-MISMATCHES", &miss);
}

fn ties_misses<R: Real>(backend: &str, miss: &mut Vec<String>) {
    let q = quantity("ODE-BEHAV-EVENT-TIES-MISMATCHES");
    assert!(q.contains("HO with two identical event functions y_0 (indices 0 and 1)"));
    for m in Method::ALL {
        let id = format!("ODE-{backend}-{}-HO-EVENTS-COUNT", name(m));
        let q = quantity(&id);
        let tol = R::from_f64(number_after(&q, "rtol = atol = "));
        let time_tol = Some(number_after(&q, "time tolerance "));
        let ev = Ev {
            g: G::Level(0.0),
            direction: Direction::Both,
            terminal: false,
            time_tol,
        };
        let p = problem("HO");
        let mut obs = EventObserver::<R>::new(vec![ev, ev]);
        let mut sys = Sys { p, evals: 0 };
        let mut y = p.y0::<R>();
        let mut ws = vec![R::ZERO; workspace_len(m, p.n)];
        let opts = Options::new(m, Tolerance::scalar(tol, tol));
        let r = integrate(
            &mut sys,
            R::ZERO,
            &mut y,
            R::from_i32(p.t_end),
            &opts,
            &mut ws,
            &mut obs,
        );
        let pairs_ok = obs.reports.len() == 2 * usize::try_from(Bound::load(&id).count()).unwrap()
            && obs.reports.chunks(2).all(|c| {
                c[0].index == 0 && c[1].index == 1 && c[0].t == c[1].t && c[0].y == c[1].y
            });
        if !(r.termination == Termination::Reached && pairs_ok) {
            miss.push(format!("{backend} {m:?}: {:?}", obs.reports));
        }
    }
}

/// Two identical event functions report each crossing in index order at bit-identical times, each
/// method, both backends.
///
/// Verifies: NUM-031
#[test]
fn event_ties_rows() {
    let mut miss = Vec::new();
    ties_misses::<f64>("F64", &mut miss);
    ties_misses::<DoubleDouble>("DD", &mut miss);
    check_mismatches("ODE-BEHAV-EVENT-TIES-MISMATCHES", &miss);
}

// --- hand values --------------------------------------------------------------------------------

/// `y′ = k tᵏ⁻¹`, `y(0) = 0` (so `y = tᵏ`) in one fixed step `[0, 1]` with dense output; the
/// interpolant at `θ = 1/2` minus `2⁻ᵏ`.
fn power_error<R: Real>(m: Method, k: i32) -> f64 {
    let kk = R::from_i32(k);
    let mut sys = from_fn(1, |t: R, _y: &[R], dy: &mut [R]| {
        dy[0] = kk * Real::powi(t, k - 1);
        RhsStatus::Ok
    });
    let mut opts = Options::new(m, Tolerance::scalar(R::ONE, R::ONE));
    opts.stepping = Stepping::Fixed(1);
    opts.dense = true;
    let mut y = [R::ZERO];
    let mut ws = vec![R::ZERO; workspace_len(m, 1)];
    let mut obs = AtTheta {
        theta: R::HALF,
        values: Vec::new(),
    };
    let r = integrate(&mut sys, R::ZERO, &mut y, R::ONE, &opts, &mut ws, &mut obs);
    assert_eq!(r.termination, Termination::Reached);
    let exact = Real::powi(R::HALF, k);
    Real::to_f64(Real::abs(obs.values[0] - exact)) / Real::to_f64(exact)
}

/// The continuous extension reproduces `y = tᵏ` up to its order (DOPRI5 `k ≤ 4`, DOP853 `k ≤ 7`)
/// to rounding, and not one order beyond: a change of any dense-output weight, of the nested form
/// (`θ` and `1 − θ`), of `F₀`–`F₂` or of an extra stage's node fails here (NUM-031 (a) checked on
/// the crate). The rounding allowance is 2¹⁰ units of `EPSILON` (DOP853's dense coefficients
/// reach a few hundred).
///
/// Verifies: NUM-031
#[test]
fn dense_output_reproduces_polynomials_up_to_its_order() {
    fn check<R: Real>() {
        let eps = Real::to_f64(R::EPSILON);
        for (m, q) in [(Method::Dopri5, 4), (Method::Dop853, 7)] {
            for k in 1..=q {
                let e = power_error::<R>(m, k);
                assert!(e <= 1024.0 * eps, "{} {m:?} t^{k}: {e:e}", R::NAME); // lint: allow-literal(2^10 units of EPSILON)
            }
            let e = power_error::<R>(m, q + 1);
            println!("{} {m:?} t^{}: {e:e}", R::NAME, q + 1);
            assert!(e > 1e6 * eps, "{} {m:?} t^{}: {e:e}", R::NAME, q + 1); // lint: allow-literal(a margin far above rounding)
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// `y′ = 1`, `y(0) = 0` (so `y = t`) on `[0, 1]` in `steps` fixed steps, with the given events and
/// output times; returns the result, the observer and the final state.
fn line<R: Real>(
    m: Method,
    steps: u32,
    t0: R,
    t_end: R,
    events: Vec<Ev>,
    times: Vec<R>,
) -> (OdeResult<R>, EventObserver<R>, Vec<R>) {
    let mut sys = from_fn(1, |_t: R, _y: &[R], dy: &mut [R]| {
        dy[0] = R::ONE;
        RhsStatus::Ok
    });
    let mut opts = Options::new(m, Tolerance::scalar(R::ONE, R::ONE));
    opts.stepping = Stepping::Fixed(steps);
    let mut obs = EventObserver::new(events);
    obs.times = times;
    let mut y = vec![t0];
    let mut ws = vec![R::ZERO; workspace_len(m, 1)];
    let r = integrate(&mut sys, t0, &mut y, t_end, &opts, &mut ws, &mut obs);
    (r, obs, y)
}

fn level(c: f64, direction: Direction, terminal: bool) -> Ev {
    Ev {
        g: G::Level(c),
        direction,
        terminal,
        time_tol: None,
    }
}

fn at_time(c: f64, terminal: bool) -> Ev {
    Ev {
        g: G::Time(c),
        direction: Direction::Both,
        terminal,
        time_tol: None,
    }
}

/// The direction filter: on `y = t` a level crossed upward is reported by `Rising` and `Both`,
/// never by `Falling`, and the report's direction is `Rising`; backward, the same level is crossed
/// downward.
///
/// Verifies: NUM-031
#[test]
fn the_direction_filter_admits_only_its_direction() {
    for m in Method::ALL {
        let evs = vec![
            level(q(3, 8), Direction::Rising, false),
            level(q(3, 8), Direction::Falling, false),
            level(q(3, 8), Direction::Both, false),
        ];
        let (r, obs, _) = line::<f64>(m, 4, 0.0, 1.0, evs.clone(), vec![]);
        assert_eq!(r.termination, Termination::Reached);
        let got: Vec<_> = obs.reports.iter().map(|e| (e.index, e.direction)).collect();
        assert_eq!(
            got,
            [(0, Direction::Rising), (2, Direction::Rising)],
            "{m:?}"
        );
        // Backward from t = 1 to 0, with y(1) = 1 and y′ = 1: y = t again, crossing downward.
        let (r, obs, _) = line::<f64>(m, 4, 1.0, 0.0, evs, vec![]);
        assert_eq!(r.termination, Termination::Reached);
        let got: Vec<_> = obs.reports.iter().map(|e| (e.index, e.direction)).collect();
        assert_eq!(
            got,
            [(1, Direction::Falling), (2, Direction::Falling)],
            "{m:?}"
        );
    }
}

/// The strict sign test (ADR-0012, decided for the crate in ROADMAP 10.4): a root on which `g` is
/// exactly 0 at a step end (`t − 1/2` at the end of the second of four steps on `[0, 1]`) is not
/// reported, neither on that step nor on the next; one at `t0` (`g = t`) neither; a root inside a
/// step (`t − 3/8`) is, exactly (the interpolant is not involved in `g = t − c`).
///
/// Verifies: NUM-031
#[test]
fn a_zero_of_g_at_a_step_end_is_not_reported() {
    for m in Method::ALL {
        let evs = vec![
            at_time(0.5, false),
            at_time(0.0, false),
            at_time(q(3, 8), false),
        ];
        let (r, obs, _) = line::<f64>(m, 4, 0.0, 1.0, evs, vec![]);
        assert_eq!(r.termination, Termination::Reached);
        assert_eq!(obs.reports.len(), 1, "{m:?}: {:?}", obs.reports);
        assert_eq!(obs.reports[0].index, 2);
        assert_eq!(obs.reports[0].t, (q(3, 8), 0.0));
        // The same 0 at a step end ends no run as a terminal event either.
        let (r, obs, _) = line::<f64>(m, 4, 0.0, 1.0, vec![at_time(0.5, true)], vec![]);
        assert_eq!(r.termination, Termination::Reached);
        assert!(obs.reports.is_empty());
        // Backward from t = 1, the same functions fall: the zeros at a step end and at t0 (now
        // t − 1) are not reported, the root inside a step is.
        let evs = vec![
            at_time(0.5, false),
            at_time(1.0, false),
            at_time(q(3, 8), false),
        ];
        let (r, obs, _) = line::<f64>(m, 4, 1.0, 0.0, evs, vec![]);
        assert_eq!(r.termination, Termination::Reached);
        assert_eq!(obs.reports.len(), 1, "{m:?}: {:?}", obs.reports);
        assert_eq!(obs.reports[0].index, 2);
        assert_eq!(obs.reports[0].direction, Direction::Falling);
    }
}

/// Terminal handling on `y′ = 1`, one step `[0, 1]`: events at `t = 1/4` (non-terminal), `1/2`
/// (terminal) and `3/4` (terminal, later) report `1/4` then `1/2` and end the run there with
/// `TerminalEvent`, `t` the located time and `y` the interpolated state, the step counted; the
/// output time `3/8` is served, `5/8` (after the terminal event) is not.
///
/// Verifies: NUM-031, API-009
#[test]
fn a_terminal_event_ends_the_run_at_the_located_time() {
    for m in Method::ALL {
        let evs = vec![
            at_time(q(3, 4), true),
            at_time(0.5, true),
            at_time(0.25, false),
        ];
        let (r, obs, y) = line::<f64>(m, 1, 0.0, 1.0, evs, vec![q(3, 8), q(5, 8)]);
        assert_eq!(r.termination, Termination::TerminalEvent, "{m:?}");
        assert_eq!(r.steps_accepted, 1);
        assert_eq!(r.t, 0.5, "{m:?}");
        let idx: Vec<_> = obs.reports.iter().map(|e| (e.index, e.terminal)).collect();
        assert_eq!(idx, [(2, false), (1, true)], "{m:?}");
        assert_eq!(r.t.to_parts(), obs.reports[1].t);
        assert_eq!(parts(&y), obs.reports[1].y);
        // The interpolated state of y = t at 1/2, to the interpolant's rounding.
        assert!((y[0] - r.t).abs() <= 64.0 * f64::EPSILON, "{m:?}: {}", y[0]); // lint: allow-literal(2^6 units of EPSILON)
        assert_eq!(obs.outputs.len(), 1);
        assert_eq!(obs.outputs[0].1, (q(3, 8), 0.0));
    }
}

/// Order of reports: time first (in the direction of integration), then index. On `y = t` in one
/// step, events 0 (`y − 3/4`), 1 and 2 (both `y − 1/4`) report 1, 2, 0 forward; backward from
/// `t = 1`, 0, 1, 2.
///
/// Verifies: NUM-031
#[test]
fn events_are_reported_in_time_order_then_by_index() {
    for m in Method::ALL {
        let evs = vec![
            level(q(3, 4), Direction::Both, false),
            level(0.25, Direction::Both, false),
            level(0.25, Direction::Both, false),
        ];
        let (_, obs, _) = line::<f64>(m, 1, 0.0, 1.0, evs.clone(), vec![]);
        let idx: Vec<_> = obs.reports.iter().map(|e| e.index).collect();
        assert_eq!(idx, [1, 2, 0], "{m:?}");
        assert_eq!(obs.reports[0].t, obs.reports[1].t);
        let (_, obs, _) = line::<f64>(m, 1, 1.0, 0.0, evs, vec![]);
        let idx: Vec<_> = obs.reports.iter().map(|e| e.index).collect();
        assert_eq!(idx, [0, 1, 2], "{m:?}");
    }
}

/// Output times never change a step (HO, each method, both backends: the same steps, `y` and
/// result fields with and without 100 output times and with `dense`), a time equal to `t0` is
/// served with the initial state, a time at a step end with that step's state exactly, and the
/// served states are those of the interpolant.
///
/// Verifies: NUM-031, API-009
#[test]
fn output_times_do_not_shorten_steps() {
    fn check<R: Real>() {
        for m in Method::ALL {
            let p = problem("HO");
            let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
            let run = |times: Vec<R>, dense: bool| {
                let mut opts = Options::new(m, Tolerance::scalar(tol, tol));
                opts.dense = dense;
                let mut obs = EventObserver::<R>::new(vec![]);
                obs.times = times;
                let mut sys = Sys { p, evals: 0 };
                let mut y = p.y0::<R>();
                let mut ws = vec![R::ZERO; workspace_len(m, p.n)];
                let r = integrate(
                    &mut sys,
                    R::ZERO,
                    &mut y,
                    R::from_i32(p.t_end),
                    &opts,
                    &mut ws,
                    &mut obs,
                );
                (r, obs, y, sys.evals)
            };
            let (r0, o0, y0, e0) = run(vec![], false);
            let times: Vec<R> = (0..100).map(|i| R::from_i32(i) / R::from_i32(10)).collect();
            let (r1, o1, y1, e1) = run(times.clone(), false);
            let (r2, _, y2, _) = run(vec![], true);
            assert_eq!(r0, r1, "{} {m:?}", R::NAME);
            assert_eq!(r0, r2, "{} {m:?}", R::NAME);
            assert_eq!(parts(&y0), parts(&y1));
            assert_eq!(parts(&y0), parts(&y2));
            let steps = |o: &EventObserver<R>| -> Vec<_> {
                o.steps.steps.iter().map(|s| (s.t, s.h, s.err)).collect()
            };
            assert_eq!(steps(&o0), steps(&o1));
            // DOP853's extra stages are evaluated but not counted (NUM-033).
            assert_eq!(r0.rhs_evaluations, e0);
            if m == Method::Dopri5 {
                assert_eq!(e0, e1);
            } else {
                assert_eq!(e1, e0 + 3 * r0.steps_accepted);
            }
            assert_eq!(o1.outputs.len(), 100);
            assert_eq!(o1.outputs[0].2, parts(&p.y0::<R>()));
            for (k, (i, t, _)) in o1.outputs.iter().enumerate() {
                assert_eq!(*i, k);
                assert_eq!(*t, times[k].to_parts());
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// Records the end states of the steps and the served states, with the step ends of an earlier
/// run as output times.
#[derive(Default)]
struct Ends(
    Vec<((f64, f64), Vec<(f64, f64)>)>,
    Vec<Vec<(f64, f64)>>,
    Vec<f64>,
);

impl StepObserver<f64> for Ends {
    fn accepted(&mut self, s: &AcceptedStep<'_, f64>) {
        self.0.push((s.t.to_parts(), parts(s.y)));
    }
    fn output_times(&self) -> &[f64] {
        &self.2
    }
    fn output(&mut self, _i: usize, _t: f64, y: &[f64], _s: &[f64]) {
        self.1.push(parts(y));
    }
}

/// An output time on a step end is served with that step's state, bit for bit, even where
/// `(t − t_start)/h` is not exactly 1 (HO, adaptive steps, each method, forward and backward: the
/// step ends of a first run, `t_end` among them, are the output times of a second).
///
/// Verifies: NUM-031
#[test]
fn an_output_time_on_a_step_end_is_the_step_state() {
    for m in Method::ALL {
        for t_end in [10.0, -10.0] {
            let p = problem("HO");
            let tol = common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR");
            let opts = Options::new(m, Tolerance::scalar(tol, tol));
            let run = |times: Vec<f64>| {
                let mut sys = Sys { p, evals: 0 };
                let mut y = p.y0::<f64>();
                let mut ws = vec![0.0; workspace_len(m, p.n)];
                let mut obs = Ends(Vec::new(), Vec::new(), times);
                let r = integrate(&mut sys, 0.0, &mut y, t_end, &opts, &mut ws, &mut obs);
                assert_eq!(r.termination, Termination::Reached);
                obs
            };
            let first = run(Vec::new());
            let ends: Vec<f64> = first.0.iter().map(|e| e.0.0).collect();
            assert_eq!(ends.last(), Some(&t_end));
            let second = run(ends);
            assert_eq!(second.0, first.0);
            let states: Vec<_> = first.0.iter().map(|e| e.1.clone()).collect();
            assert_eq!(second.1, states, "{m:?} to {t_end}");
        }
    }
}

/// Invalid observers: an event time tolerance that is negative or NaN, output times out of order or
/// not finite: InvalidInput without evaluating `f`.
///
/// Verifies: API-009
#[test]
fn invalid_events_and_output_times_are_invalid_input() {
    for m in Method::ALL {
        let bad_tol = |v: f64| {
            vec![Ev {
                time_tol: Some(v),
                ..level(0.5, Direction::Both, false)
            }]
        };
        for (evs, times) in [
            (bad_tol(-1.0), vec![]),
            (bad_tol(f64::NAN), vec![]),
            (vec![], vec![0.5, 0.25]),
            (vec![], vec![f64::NAN]),
            (vec![], vec![f64::INFINITY]),
        ] {
            let (r, obs, _) = line::<f64>(m, 4, 0.0, 1.0, evs, times);
            assert_eq!(r.termination, Termination::InvalidInput, "{m:?}");
            assert_eq!(r.rhs_evaluations, 0);
            assert!(obs.outputs.is_empty() && obs.reports.is_empty());
        }
        // Backward, increasing output times are out of order.
        let (r, obs, _) = line::<f64>(m, 4, 1.0, 0.0, vec![], vec![0.25, 0.5]);
        assert_eq!(r.termination, Termination::InvalidInput, "{m:?} backward");
        assert_eq!(r.rhs_evaluations, 0);
        assert_eq!(obs.outputs, []);
        // Backward, decreasing output times are in order, all served on the step ends 1/2, 1/4
        // and t_end = 0, in order, the last with the final state.
        let times = vec![0.5, 0.25, 0.0];
        let (r, obs, y) = line::<f64>(m, 4, 1.0, 0.0, vec![], times.clone());
        assert_eq!(r.termination, Termination::Reached);
        let served: Vec<_> = obs.outputs.iter().map(|o| (o.0, o.1)).collect();
        let want: Vec<_> = times
            .iter()
            .enumerate()
            .map(|(i, &t)| (i, t.to_parts()))
            .collect();
        assert_eq!(served, want, "{m:?} backward outputs");
        assert_eq!(
            obs.outputs[2].2,
            parts(&y),
            "{m:?} backward output at t_end"
        );
    }
}
