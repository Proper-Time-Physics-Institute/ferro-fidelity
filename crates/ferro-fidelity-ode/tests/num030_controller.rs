// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The step-size controller and the starting step of ADR-0012 against the rows ODE-CTRL-* and
//! ODE-START-* of `tests/vectors/ode.toml` (ROADMAP 10.3; NUM-030): the crate's constants equal the
//! registered ones; acceptance at `err ≤ 1` (and not above, nor for NaN); the factor clipped at
//! `facmin` and `facmax`, no growth after a rejection; every attempted step size of a run equal,
//! bit for bit, to the one recomputed from the recorded f64 norms with the registered constants and
//! no Lund-stabilisation term (`β = 0`); the first step equal to HNW I's starting step recomputed
//! from the registered constants; and the underflow threshold `16·EPSILON·|t|`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{Bound, Seen, Sys, problem, run_problem, run_system};
use ferro_fidelity_ode::OdeResult;
use ferro_fidelity_ode::{
    ACCEPT_THRESHOLD, DEFAULT_MAX_STEPS, DOP853_E3_WEIGHT, DoubleDouble, Method,
    NO_GROWTH_AFTER_REJECT, Options, Real, RhsStatus, Termination, Tolerance, UNDERFLOW_FACTOR,
    from_fn, start,
};

fn name(m: Method) -> &'static str {
    match m {
        Method::Dopri5 => "DOPRI5",
        Method::Dop853 => "DOP853",
    }
}

fn row(id: &str) -> f64 {
    Bound::load(id).exact()
}

fn same(a: f64, b: f64, what: &str) {
    assert_eq!(a.to_bits(), b.to_bits(), "{what}: {a} != {b}");
}

/// The registered constants (fac, facmin, facmax, alpha) of a method.
fn registered(m: Method) -> (f64, f64, f64, f64) {
    let n = name(m);
    (
        row(&format!("ODE-CTRL-{n}-FAC")),
        row(&format!("ODE-CTRL-{n}-FACMIN")),
        row(&format!("ODE-CTRL-{n}-FACMAX")),
        row(&format!("ODE-CTRL-{n}-ALPHA")),
    )
}

/// Every controller and starting-step constant of the crate is the registered one.
///
/// Verifies: NUM-030
#[test]
fn constants_are_the_registered_ones() {
    for m in Method::ALL {
        let n = name(m);
        let c = m.controller();
        let (fac, facmin, facmax, alpha) = registered(m);
        same(c.fac, fac, "fac");
        same(c.facmin, facmin, "facmin");
        same(c.facmax, facmax, "facmax");
        same(c.alpha, alpha, "alpha");
        same(alpha, 1.0 / row(&format!("ODE-START-{n}-K")), "alpha = 1/k");
        same(
            f64::from(m.order()),
            row(&format!("ODE-START-{n}-K")),
            "order k",
        );
        // beta = 0: the controller has no such term (the recomputation below has none either).
        same(row(&format!("ODE-CTRL-{n}-BETA")), 0.0, "beta");
    }
    same(
        NO_GROWTH_AFTER_REJECT,
        row("ODE-CTRL-NO-GROWTH-AFTER-REJECT"),
        "no growth",
    );
    same(
        DOP853_E3_WEIGHT,
        row("ODE-CTRL-DOP853-E3-WEIGHT"),
        "E3 weight",
    );
    same(ACCEPT_THRESHOLD, row("ODE-CTRL-ACCEPT-THRESHOLD"), "accept");
    same(
        f64::from(DEFAULT_MAX_STEPS),
        row("ODE-CTRL-DEFAULT-MAX-STEPS"),
        "default max steps",
    );
    same(
        UNDERFLOW_FACTOR,
        row("ODE-CTRL-UNDERFLOW-FACTOR"),
        "underflow",
    );
    same(
        start::H0_FRACTION,
        row("ODE-START-H0-FRACTION"),
        "h0 fraction",
    );
    same(
        start::D_THRESHOLD,
        row("ODE-START-D-THRESHOLD"),
        "d threshold",
    );
    same(start::H0_SMALL, row("ODE-START-H0-SMALL"), "h0 small");
    same(
        start::H1_FRACTION,
        row("ODE-START-H1-FRACTION"),
        "h1 fraction",
    );
    same(start::D_ZERO, row("ODE-START-D-ZERO"), "d zero");
    same(start::H1_FLOOR, row("ODE-START-H1-FLOOR"), "h1 floor");
    same(
        start::H1_FALLBACK,
        row("ODE-START-H1-FALLBACK"),
        "h1 fallback",
    );
    same(start::GROWTH, row("ODE-START-GROWTH"), "growth");
}

/// Hand values: accept at `err = 1` exactly, reject at the next binary64 above and at NaN; the
/// factor `facmax` at `err = 0`, clipped at `facmin` for a huge `err` (accepted or rejected), at
/// most 1 after a rejection, and `fac·err^(−α)` in between.
///
/// Verifies: NUM-030
#[test]
fn controller_hand_values() {
    let one = row("ODE-CTRL-ACCEPT-THRESHOLD");
    let above = f64::from_bits(one.to_bits() + 1);
    for m in Method::ALL {
        let c = m.controller();
        let (fac, facmin, facmax, alpha) = registered(m);
        assert!(c.accepts(one) && c.accepts(0.0));
        assert!(!c.accepts(above) && !c.accepts(f64::NAN) && !c.accepts(f64::INFINITY));
        same(c.accepted_factor(0.0, false), facmax, "err = 0");
        same(
            c.accepted_factor(f64::MIN_POSITIVE, false),
            facmax,
            "tiny err",
        );
        same(c.accepted_factor(one, false), fac, "err = 1");
        same(
            c.accepted_factor(one, true),
            fac,
            "err = 1 after a rejection",
        );
        let small = Real::powf(fac / facmax, 1.0 / alpha) * fac; // just below the facmax clip
        same(
            c.accepted_factor(small, false),
            facmax.min(fac * Real::powf(small, -alpha)),
            "growth",
        );
        same(
            c.accepted_factor(small, true),
            NO_GROWTH_AFTER_REJECT,
            "no growth after a rejection",
        );
        same(c.rejected_factor(f64::MAX), facmin, "clipped at facmin");
        same(c.rejected_factor(f64::NAN), facmin, "NaN norm");
        same(
            c.rejected_factor(above),
            fac * Real::powf(above, -alpha),
            "just rejected",
        );
    }
}

/// The attempted sizes recomputed from the recorded norms with the registered constants:
/// `h·max(facmin, fac·err^(−α))` after a rejection, `h·min(facmax, max(facmin, fac·err^(−α)))`
/// (`facmax` at `err = 0`, at most 1 after a rejection) after an acceptance, no other term.
fn recompute(steps: &[Seen], m: Method) -> Vec<f64> {
    let (fac, facmin, facmax, alpha) = registered(m);
    let no_growth = row("ODE-CTRL-NO-GROWTH-AFTER-REJECT");
    let mut out = vec![steps[0].h];
    let mut rejected = false;
    for s in &steps[..steps.len() - 1] {
        let raw = fac * Real::powf(s.err, -alpha);
        let h = if s.accepted {
            let f = if s.err == 0.0 {
                facmax
            } else {
                facmax.min(facmin.max(raw))
            };
            s.h * if rejected { f.min(no_growth) } else { f }
        } else {
            s.h * facmin.max(raw)
        };
        rejected = !s.accepted;
        out.push(h);
    }
    out
}

fn check_recomputed<R: Real>(m: Method, h0: Option<f64>) -> usize {
    let p = problem("HO");
    let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
    let mut opts = Options::new(m, Tolerance::scalar(tol, tol));
    opts.h0 = h0;
    let mut sys = Sys { p, evals: 0 };
    let (r, _, steps) = run_system(&mut sys, R::ZERO, &p.y0(), R::from_i32(p.t_end), &opts);
    assert_eq!(r.termination, Termination::Reached);
    let again = recompute(&steps, m);
    // The last attempt is shortened to land on t_end: compare all others.
    let k = steps.len() - 1;
    for (i, (s, h)) in steps[..k].iter().zip(&again[..k]).enumerate() {
        same(s.h, *h, &format!("{m:?} {} step {i}", R::NAME));
    }
    steps.iter().filter(|s| !s.accepted).count()
}

/// Every attempted step size of HO runs (default start, and h0 = 8, which forces rejections) is the
/// recomputed one, in f64 and double-double (the controller is f64 for every backend).
///
/// Verifies: NUM-030
#[test]
fn step_sizes_follow_the_registered_controller() {
    let h0 = Bound::load("ODE-F64-BEHAV-REJECTION-LIMIT-MISMATCHES");
    let big = common::number_after(&common::quantity(&h0.id), "h0 = ");
    for m in Method::ALL {
        check_recomputed::<f64>(m, None);
        check_recomputed::<DoubleDouble>(m, None);
        assert!(
            check_recomputed::<f64>(m, Some(big)) > 0,
            "{m:?}: no rejection"
        );
        assert!(check_recomputed::<DoubleDouble>(m, Some(big)) > 0);
    }
}

/// The f64 scaled RMS norm of the crate's formula (test-side copy, same order of operations, no
/// fused operation, as the crate).
#[allow(
    clippy::suboptimal_flops,
    reason = "the crate's unfused operations, reproduced"
)]
fn norm(e: &[f64], y: &[f64], tol: f64) -> f64 {
    let mut acc = 0.0;
    let mut m = 0.0;
    for (&ei, &yi) in e.iter().zip(y) {
        let q = ei / (tol + tol * yi.abs());
        acc += q * q;
        m += 1.0;
    }
    Real::sqrt(acc / m)
}

/// A right-hand side of the starting-step cases.
type Rhs = fn(f64, &[f64]) -> Vec<f64>;

/// HNW I's starting step from the registered constants (ODE-START-*), forward.
fn starting_step(f: Rhs, y0: &[f64], k: f64, tol: f64) -> f64 {
    let f0 = f(0.0, y0);
    let d0 = norm(y0, y0, tol);
    let d1 = norm(&f0, y0, tol);
    let thr = row("ODE-START-D-THRESHOLD");
    let h0 = if d0 < thr || d1 < thr {
        row("ODE-START-H0-SMALL")
    } else {
        row("ODE-START-H0-FRACTION") * d0 / d1
    };
    let y1: Vec<f64> = y0.iter().zip(&f0).map(|(y, d)| y + h0 * d).collect();
    let f1 = f(h0, &y1);
    let diff: Vec<f64> = f1.iter().zip(&f0).map(|(a, b)| a - b).collect();
    let d2 = norm(&diff, y0, tol) / h0;
    let big = d1.max(d2);
    let h1 = if big <= row("ODE-START-D-ZERO") {
        row("ODE-START-H1-FLOOR").max(h0 * row("ODE-START-H1-FALLBACK"))
    } else {
        Real::powf(row("ODE-START-H1-FRACTION") / big, 1.0 / k)
    };
    (row("ODE-START-GROWTH") * h0).min(h1)
}

/// The first attempted step is HNW I's starting step, in its three branches: the main one (HO),
/// `d₀` below the threshold (`y′ = 1`, `y₀ = 0`) and `max(d₁, d₂)` at most `10⁻¹⁵` (`y′ = 0`).
///
/// Verifies: NUM-030
#[test]
fn first_step_is_the_registered_starting_step() {
    let tol = common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR");
    let ho: fn(f64, &[f64]) -> Vec<f64> = |_, y| vec![y[1], -y[0]];
    let one: fn(f64, &[f64]) -> Vec<f64> = |_, _| vec![1.0];
    let zero: fn(f64, &[f64]) -> Vec<f64> = |_, _| vec![0.0];
    let cases: [(Rhs, Vec<f64>); 3] = [(ho, vec![1.0, 0.0]), (one, vec![0.0]), (zero, vec![1.0])];
    for m in Method::ALL {
        let k = row(&format!("ODE-START-{}-K", name(m)));
        for (f, y0) in &cases {
            let want = starting_step(*f, y0, k, tol);
            let mut sys = from_fn(y0.len(), |t: f64, y: &[f64], dy: &mut [f64]| {
                dy.copy_from_slice(&f(t, y));
                RhsStatus::Ok
            });
            let mut opts = Options::new(m, Tolerance::scalar(tol, tol));
            opts.max_steps = Some(1);
            let (r, _, steps) = run_system(&mut sys, 0.0, y0, 1.0, &opts);
            assert!(r.steps_accepted + r.steps_rejected > 0, "{r:?}");
            same(
                steps[0].h,
                want,
                &format!("{m:?} starting step for y0 {y0:?}"),
            );
        }
    }
}

/// `|h| ≤ 16·EPSILON·|t|` before a step that is not the last ends the run with
/// StepSizeUnderflow before evaluating the step; the next binary64 above is taken (f64 and
/// double-double, compared in f64).
///
/// Verifies: NUM-030, API-009
#[test]
fn underflow_threshold_is_sixteen_epsilon_t() {
    fn check<R: Real>() {
        let c = row("ODE-CTRL-UNDERFLOW-FACTOR");
        let t0 = R::ONE;
        let thr = c * R::EPSILON.to_f64() * t0.to_f64();
        for m in Method::ALL {
            for (h0, under) in [(thr, true), (f64::from_bits(thr.to_bits() + 1), false)] {
                let mut sys = from_fn(1, |_t: R, _y: &[R], dy: &mut [R]| {
                    dy[0] = R::ZERO;
                    RhsStatus::Ok
                });
                let mut opts = Options::new(m, Tolerance::scalar(R::ONE, R::ONE));
                opts.h0 = Some(h0);
                opts.max_steps = Some(1);
                let (r, _, _) = run_system(&mut sys, t0, &[R::ONE], R::TWO, &opts);
                if under {
                    assert_eq!(r.termination, Termination::StepSizeUnderflow, "{m:?}");
                    assert_eq!(r.rhs_evaluations, 1, "{m:?}");
                } else {
                    assert_eq!(r.termination, Termination::StepBudget, "{m:?}");
                    assert_eq!(r.steps_accepted, 1, "{m:?}");
                }
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// Sanity: a default HO run reaches `t_end` with a step sequence the recomputation explains.
///
/// Verifies: NUM-030
#[test]
fn default_runs_reach_t_end() {
    for m in Method::ALL {
        let (r, _, steps) = run_problem::<f64>(
            problem("HO"),
            m,
            common::tol_of_id("ODE-F64-DOP853-HO-T08-ERR"),
        );
        assert_eq!(r.termination, Termination::Reached);
        assert_eq!(steps.iter().filter(|s| s.accepted).count(), {
            usize::try_from(r.steps_accepted).unwrap()
        });
    }
}

/// The tolerance `rtol = atol` of the ULP-REMAINDER row of method `m` (the first value its text
/// states, 1e-3).
fn ulp_row_tol(m: Method) -> f64 {
    let q = common::quantity(&format!(
        "ODE-F64-BEHAV-ULP-REMAINDER-{}-MISMATCHES",
        name(m)
    ));
    common::number_after(&q, "rtol = atol = ")
}

/// A step whose `t + h` equals `t_end` exactly is the last (ADR-0012: `(t + h − t_end)·dir ≥ 0`):
/// HO on `[0, 1]` with `h0 = h_max = 1/2` and `1/4` (each a binary64 dividing the span), at the
/// tolerance of the ULP-REMAINDER rows, takes exactly `1/h` accepted steps of size `h`, no
/// zero-length step after them, and `1 + (s − 1)·k` evaluations for its `k` steps (one at `t0`,
/// then `s − 1` per step: first same as last), in f64 and double-double; and the same backward on
/// `[0, −1]` with steps of size `−h` (the backward test is `t + h − t_end ≤ 0`, not `< 0`).
///
/// Verifies: NUM-030, API-009
#[test]
fn a_step_reaching_t_end_exactly_is_the_last() {
    fn check<R: Real>() {
        for m in Method::ALL {
            let tol = R::from_f64(ulp_row_tol(m));
            for (dir, size) in [R::HALF, R::HALF * R::HALF]
                .into_iter()
                .flat_map(|size| [(R::ONE, size), (-R::ONE, size)])
            {
                let h = dir * size;
                let mut opts = Options::new(m, Tolerance::scalar(tol, tol));
                opts.h0 = Some(h.to_f64());
                opts.h_max = Some(size.to_f64());
                let p = problem("HO");
                let mut sys = Sys { p, evals: 0 };
                let (r, _, steps) = run_system(&mut sys, R::ZERO, &p.y0(), dir, &opts);
                let mut k: u32 = 0;
                let mut t = R::ZERO;
                while t < R::ONE {
                    t += size;
                    k += 1;
                }
                let per_step = u32::try_from(m.stages() - 1).unwrap();
                let what = format!("{} {m:?} h = {}: {r:?}", R::NAME, h.to_f64());
                assert_eq!(r.termination, Termination::Reached, "{what}");
                assert!(r.t == dir, "{what}");
                assert_eq!((r.steps_accepted, r.steps_rejected), (k, 0), "{what}");
                assert_eq!(r.rhs_evaluations, 1 + per_step * k, "{what}");
                assert_eq!(r.rhs_evaluations, sys.evals, "{what}");
                assert!(r.h_last == h && r.error_norm_last > 0.0, "{what}");
                assert!(
                    steps
                        .iter()
                        .all(|s| s.accepted && s.h.to_bits() == h.to_f64().to_bits()),
                    "{what}"
                );
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// A rejected landing step: the next size comes from the trimmed step `t_end − t`, not from the
/// untrimmed `h` (ADR-0012). HO on `[0, 1]` with `h0 = 2` at the tolerance of
/// ODE-F64-DOPRI5-HO-T08-ERR: the first attempt is trimmed to 1 and rejected, and every attempted
/// size but the last is the one recomputed from the recorded (trimmed) sizes and norms with the
/// registered constants, in f64 and double-double.
///
/// Verifies: NUM-030
#[test]
fn a_rejected_landing_step_resizes_from_the_trimmed_step() {
    fn check<R: Real>() {
        let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        for m in Method::ALL {
            let mut opts = Options::new(m, Tolerance::scalar(tol, tol));
            opts.h0 = Some(R::TWO.to_f64());
            let p = problem("HO");
            let mut sys = Sys { p, evals: 0 };
            let (r, _, steps) = run_system(&mut sys, R::ZERO, &p.y0(), R::ONE, &opts);
            let what = format!("{} {m:?}: {r:?}", R::NAME);
            assert_eq!(r.termination, Termination::Reached, "{what}");
            assert!(r.t == R::ONE, "{what}");
            assert!(
                !steps[0].accepted && steps[0].h.to_bits() == R::ONE.to_f64().to_bits(),
                "{what}: first attempt {:?}",
                steps[0]
            );
            let again = recompute(&steps, m);
            let k = steps.len() - 1;
            assert!(k > 1, "{what}");
            for (i, (s, h)) in steps[..k].iter().zip(&again[..k]).enumerate() {
                same(s.h, *h, &format!("{what} step {i}"));
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// `h_max` limits the starting step and every step (ADR-0012: HNW I's `h₀` and the result clipped
/// to `h_max`, the size after an accepted step clipped to `h_max`). HO over its span at the
/// tolerance of ODE-F64-DOPRI5-HO-T08-ERR: with `h_max` half the smaller of the unclipped
/// starting step and the unclipped `h₀` of its Euler evaluation, the Euler evaluation is at
/// `t0 + h_max`, the first step is `h_max = min(starting step, h_max)`, every attempted `|h|` is at
/// most `h_max`, and the clip acts on later steps too; with `h_max` at 3/4 of the largest free step,
/// every attempted size but the last is `min(recomputed size, h_max)` and some recomputed size lies
/// between `h_max` and `2·h_max`, in f64 and double-double.
///
/// Verifies: NUM-030, API-009
#[test]
fn h_max_limits_the_starting_step_and_every_step() {
    fn run<R: Real>(m: Method, h_max: Option<f64>) -> (OdeResult<R>, Vec<Seen>, Vec<f64>) {
        let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        let p = problem("HO");
        let mut times = Vec::new();
        let mut sys = from_fn(p.n, |t: R, y: &[R], dy: &mut [R]| {
            times.push(t.to_f64());
            p.rhs(t, y, dy);
            RhsStatus::Ok
        });
        let mut opts = Options::new(m, Tolerance::scalar(tol, tol));
        opts.h_max = h_max;
        let (r, _, steps) = run_system(&mut sys, R::ZERO, &p.y0(), R::from_i32(p.t_end), &opts);
        (r, steps, times)
    }
    fn check<R: Real>() {
        for m in Method::ALL {
            let (_, free, free_times) = run::<R>(m, None);
            let (start, euler) = (free[0].h, free_times[1]);
            let h_max = R::HALF.to_f64() * start.min(euler);
            let (r, steps, times) = run::<R>(m, Some(h_max));
            let what = format!("{} {m:?} h_max = {h_max}: {r:?}", R::NAME);
            assert_eq!(r.termination, Termination::Reached, "{what}");
            same(times[1], h_max, &format!("{what}: Euler evaluation"));
            same(steps[0].h, start.min(h_max), &format!("{what}: first step"));
            assert!(
                steps.iter().all(|s| s.h.abs() <= h_max),
                "{what}: a step above h_max"
            );
            assert!(
                steps[1..]
                    .iter()
                    .filter(|s| s.h.to_bits() == h_max.to_bits())
                    .count()
                    > 1,
                "{what}: the clip never acts after the first step"
            );

            // h_max at 3/4 of the largest free step: the controller then proposes sizes just
            // above h_max (below 2·h_max), and each is clipped to h_max.
            let largest = free.iter().map(|s| s.h).fold(0.0, f64::max);
            let h_max = (R::ONE - R::HALF * R::HALF).to_f64() * largest;
            let (r, steps, _) = run::<R>(m, Some(h_max));
            let what = format!("{} {m:?} h_max = {h_max}: {r:?}", R::NAME);
            assert_eq!(r.termination, Termination::Reached, "{what}");
            let again = recompute(&steps, m);
            let k = steps.len() - 1;
            let mut just_above = 0;
            for i in 1..k {
                let want = again[i].min(h_max);
                same(steps[i].h, want, &format!("{what} step {i}"));
                if steps[i - 1].accepted && again[i] > h_max && again[i] <= R::TWO.to_f64() * h_max
                {
                    just_above += 1;
                }
            }
            assert!(steps.iter().all(|s| s.h.abs() <= h_max), "{what}");
            assert!(
                just_above > 0,
                "{what}: no proposal between h_max and 2 h_max"
            );
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}
