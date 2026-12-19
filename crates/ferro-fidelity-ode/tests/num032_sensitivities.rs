// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The variational augmentation of ADR-0012 C1 against the rows of `tests/vectors/ode.toml` that
//! ROADMAP 10.4 covers (NUM-032, API-009): `Φ` against `exp(A (t − t0))` (ODE-*-PHI-ERR, with the
//! sensitivities in the norm -PHI-INCL-ERR), HO's `dy/dω` (-DYDP-ERR), `|det Φ − 1|` (-DET-ERR),
//! the composition `Φ(10, 0) − Φ(10, 5) Φ(5, 0)` (-COMPOSE-ERR) and forward differences of the
//! numerical solution with the step sequence frozen (-FD-ERR, with the model's step count of the
//! notes), and a failing Jacobian (ODE-BEHAV-JAC-FAILED-MISMATCHES), in f64 and double-double, each
//! row loaded by id; every measure exact (astro-float). Hand-value tests pin the exclusion from the
//! error norm (steps and `y` bit-identical with and without sensitivities; `Included` changes the
//! steps), the product `J Φ` (on `y′ = −y`, `Φ` equals `y` bit for bit), and checkpoints (a run
//! resumed after each of its first steps equals the uninterrupted one bit for bit).

#![allow(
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
    Bound, Ev, EventObserver, G, JacSys, P, RM, Recorder, Sys, big, check_mismatches, consts,
    identity_sens, number_after, parse_dec, parts, problem, q, quantity, run_system,
    steps_in_notes, to_f64, vector,
};
use ferro_fidelity_ode::{
    AcceptedStep, Checkpoint, Direction, DoubleDouble, EventReport, EventSpec, Jacobian, Method,
    NoObserver, OdeResult, Options, Real, RhsStatus, Sensitivities, SensitivityNorm, StepObserver,
    Stepping, System, Termination, Tol, Tolerance, integrate, integrate_sensitivities, resume,
    resume_sensitivities, workspace_len, workspace_len_sensitivities,
};

fn name(m: Method) -> &'static str {
    match m {
        Method::Dopri5 => "DOPRI5",
        Method::Dop853 => "DOP853",
    }
}

/// A sensitivity run of problem `pid` from `t0` (state `y0`) to `t1`: the result, `y`, `Φ`/`S` and
/// the accepted step sizes.
fn sens_run<R: Real>(
    pid: &str,
    opts: &Options<'_, R>,
    t0: R,
    y0: &[R],
    t1: R,
) -> (OdeResult<R>, Vec<R>, Vec<R>, Vec<R>) {
    let mut sys = JacSys::new(pid);
    let n = sys.p.n;
    let np = sys.p.n_params();
    let mut y = y0.to_vec();
    let mut sens = identity_sens::<R>(n, np);
    let mut ws = vec![R::ZERO; workspace_len_sensitivities(opts.method, n, opts.sensitivities, np)];
    let mut rec = Hs::default();
    let r = integrate_sensitivities(&mut sys, t0, &mut y, &mut sens, t1, opts, &mut ws, &mut rec);
    assert_eq!(r.rhs_evaluations, sys.evals, "{pid}: evaluation count");
    assert_eq!(
        sys.jac_evals, sys.evals,
        "{pid}: one Jacobian per evaluation"
    );
    (r, y, sens, rec.0)
}

/// Records the accepted step sizes.
#[derive(Default)]
struct Hs<R>(Vec<R>);

impl<R: Real> StepObserver<R> for Hs<R> {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        self.0.push(s.h);
    }
}

/// The options of a sensitivity row (`rtol = atol = …` of its text), with `StmAndParams`.
fn row_options<'a, R: Real>(id: &str, m: Method) -> Options<'a, R> {
    let q = quantity(id);
    assert!(q.starts_with(&format!("{}, ", name(m))) || q.starts_with("as "));
    let tol = R::from_f64(number_after(&q, "rtol = atol = "));
    let mut o = Options::new(m, Tolerance::scalar(tol, tol));
    o.sensitivities = Sensitivities::StmAndParams;
    o
}

/// `max |x − ref| / max(1, |ref|)` over pairs.
fn rel_err<R: Real>(vals: &[R], refs: &[BigFloat]) -> f64 {
    let one = BigFloat::from_f64(1.0, P);
    vals.iter()
        .zip(refs)
        .map(|(&v, r)| {
            let s = if r.abs().cmp(&one).unwrap_or(0) > 0 {
                r.abs()
            } else {
                one.clone()
            };
            to_f64(&big(v).sub(r, P, RM).abs().div(&s, P, RM))
        })
        .fold(0.0, f64::max)
}

fn refs(prefix: &str, ids: &[String]) -> Vec<BigFloat> {
    let mut cc = consts();
    ids.iter()
        .map(|s| {
            let v = vector(&format!("{prefix}{s}"));
            parse_dec(v["value"].as_str().unwrap(), &mut cc)
        })
        .collect()
}

fn phi_ids(n: usize) -> Vec<String> {
    (0..n)
        .flat_map(|r| (0..n).map(move |c| format!("{r}{c}")))
        .collect()
}

fn sensitivity_rows<R: Real>(backend: &str) {
    for m in Method::ALL {
        let base = format!("ODE-{backend}-{}", name(m));
        // Phi against the closed forms (HO, LIN3), dy/d omega and det Phi (HO), Included (LIN3).
        for (pid, incl) in [("HO", false), ("LIN3", false), ("LIN3", true)] {
            let id = if incl {
                format!("{base}-{pid}-PHI-INCL-ERR")
            } else {
                format!("{base}-{pid}-PHI-ERR")
            };
            let mut o = row_options::<R>(&format!("{base}-{pid}-PHI-ERR"), m);
            if incl {
                assert!(quantity(&id).starts_with(&format!(
                    "as {base}-{pid}-PHI-ERR with the sensitivities included"
                )));
                o.sensitivity_norm = SensitivityNorm::Included;
            }
            let p = problem(pid);
            if !incl {
                p.check_span(&id);
            }
            let (r, _, sens, _) = sens_run::<R>(pid, &o, R::ZERO, &p.y0(), R::from_i32(p.t_end));
            assert_eq!(r.termination, Termination::Reached, "{id}");
            let n = p.n;
            let phi = &sens[..n * n];
            let e = rel_err(phi, &refs(&format!("ODE-REF-{pid}-PHI"), &phi_ids(n)));
            println!("{id}: {e:.3e}");
            Bound::load(&id).check(e);
            if pid == "HO" {
                let id = format!("{base}-HO-DYDP-ERR");
                let s = &sens[n * n..];
                let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
                let e = rel_err(s, &refs("ODE-REF-HO-DYDP", &ids));
                println!("{id}: {e:.3e}");
                Bound::load(&id).check(e);
                let id = format!("{base}-HO-DET-ERR");
                assert!(quantity(&id).contains("|det Phi(t_end, t0) - 1|"));
                let det = big(phi[0])
                    .mul(&big(phi[3]), P, RM)
                    .sub(&big(phi[1]).mul(&big(phi[2]), P, RM), P, RM)
                    .sub(&BigFloat::from_f64(1.0, P), P, RM)
                    .abs();
                let e = to_f64(&det);
                println!("{id}: {e:.3e}");
                Bound::load(&id).check(e);
            }
        }
        compose_row::<R>(&format!("{base}-HO-COMPOSE-ERR"), m);
        for pid in ["LOGI", "BRUSSEL"] {
            fd_row::<R>(&format!("{base}-{pid}-FD-ERR"), m, pid, backend);
        }
    }
}

/// `max_ij |Φ(10, 0) − Φ(10, 5) Φ(5, 0)|`, the three from separate runs.
fn compose_row<R: Real>(id: &str, m: Method) {
    let q = quantity(id);
    assert!(
        q.contains("Phi(10, 0) - Phi(10, 5) Phi(5, 0)") && q.contains("from the computed y(5)")
    );
    let o = row_options::<R>(id, m);
    let p = problem("HO");
    let five = R::from_i32(5);
    let ten = R::from_i32(10);
    let (_, y5, a, _) = sens_run::<R>("HO", &o, R::ZERO, &p.y0(), five);
    let (_, _, b, _) = sens_run::<R>("HO", &o, five, &y5, ten);
    let (_, _, c, _) = sens_run::<R>("HO", &o, R::ZERO, &p.y0(), ten);
    let n = p.n;
    let mut worst: f64 = 0.0;
    for r in 0..n {
        for col in 0..n {
            let mut prod = BigFloat::from_f64(0.0, P);
            for k in 0..n {
                prod = prod.add(&big(b[r * n + k]).mul(&big(a[k * n + col]), P, RM), P, RM);
            }
            worst = worst.max(to_f64(&big(c[r * n + col]).sub(&prod, P, RM).abs()));
        }
    }
    println!("{id}: {worst:.3e}");
    Bound::load(id).check(worst);
}

/// `max_ij |Φ_ij − (y_i(y0 + δ e_j) − y_i(y0))/δ|` with the accepted steps of the run frozen.
fn fd_row<R: Real>(id: &str, m: Method, pid: &str, backend: &str) {
    let q = quantity(id);
    let delta_exp = number_after(&q, "delta = 2^-");
    assert!(q.contains("step sequence of the run frozen"));
    let delta_exp: i32 = format!("{delta_exp}").parse().unwrap();
    let delta = R::from_f64(2.0_f64.powi(-delta_exp));
    let o = row_options::<R>(id, m);
    let p = problem(pid);
    p.check_span(id);
    let t1 = R::from_i32(p.t_end);
    let (r, _, sens, hs) = sens_run::<R>(pid, &o, R::ZERO, &p.y0(), t1);
    assert_eq!(r.termination, Termination::Reached, "{id}");
    assert_eq!(
        r.steps_accepted,
        steps_in_notes(id),
        "{id}: accepted steps, the model's (notes)"
    );
    let sizes: Vec<f64> = hs.iter().map(|h| h.to_f64()).collect();
    let tol = o.tol;
    let mut frozen = Options::new(m, tol);
    frozen.stepping = Stepping::Frozen(&sizes);
    let mut sys = Sys { p, evals: 0 };
    let (r0, y0, s0) = run_system(&mut sys, R::ZERO, &p.y0(), t1, &frozen);
    assert_eq!(r0.termination, Termination::Reached);
    assert_eq!(r0.steps_accepted, r.steps_accepted);
    // The frozen run takes the adaptive run's steps exactly.
    for (s, h) in s0.iter().zip(&hs) {
        assert_eq!(s.h, h.to_f64(), "{id}: frozen step");
    }
    let n = p.n;
    let mut worst: f64 = 0.0;
    for col in 0..n {
        let mut start = p.y0::<R>();
        start[col] += delta;
        let (rd, yd, _) = run_system(&mut sys, R::ZERO, &start, t1, &frozen);
        assert_eq!(rd.termination, Termination::Reached);
        for row in 0..n {
            let fd = big(yd[row])
                .sub(&big(y0[row]), P, RM)
                .div(&big(delta), P, RM);
            worst = worst.max(to_f64(&fd.sub(&big(sens[row * n + col]), P, RM).abs()));
        }
    }
    println!("{id} ({backend}): {worst:.3e}");
    Bound::load(id).check(worst);
}

/// Phi, dy/d omega, det Phi, Included, composition and frozen-step differences, f64.
///
/// Verifies: NUM-032
#[test]
fn f64_sensitivity_rows() {
    sensitivity_rows::<f64>("F64");
}

/// The same in double-double.
///
/// Verifies: NUM-032
#[test]
fn double_double_sensitivity_rows() {
    sensitivity_rows::<DoubleDouble>("DD");
}

// --- a failing Jacobian -----------------------------------------------------------------------

/// HO whose Jacobian fails for `t > 1/2`.
struct FailingJac {
    inner: JacSys,
}

impl<R: Real> System<R> for FailingJac {
    fn dim(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
        self.inner.rhs(t, y, dy)
    }
}

impl<R: Real> Jacobian<R> for FailingJac {
    fn n_params(&self) -> usize {
        1
    }
    fn jac(&mut self, t: R, y: &[R], dfdy: &mut [R], dfdp: &mut [R]) -> RhsStatus {
        if t > R::HALF {
            return RhsStatus::Failed;
        }
        self.inner.jac(t, y, dfdy, dfdp)
    }
}

/// Remembers the last accepted state.
#[derive(Default)]
struct Last(Option<(f64, f64)>, Vec<(f64, f64)>, Vec<(f64, f64)>);

impl<R: Real> StepObserver<R> for Last {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        self.0 = Some(s.t.to_parts());
        self.1 = parts(s.y);
        self.2 = parts(s.sens);
    }
}

fn jac_failed<R: Real>(miss: &mut Vec<String>) {
    let q = quantity("ODE-BEHAV-JAC-FAILED-MISMATCHES");
    assert!(q.contains("HO with sensitivities whose jac reports Failed for t > 1/2"));
    let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
    for m in Method::ALL {
        let mut sys = FailingJac {
            inner: JacSys::new("HO"),
        };
        let mut o = Options::new(m, Tolerance::scalar(tol, tol));
        o.sensitivities = Sensitivities::StmAndParams;
        let mut y = problem("HO").y0::<R>();
        let mut sens = identity_sens::<R>(2, 1);
        let mut ws = vec![R::ZERO; workspace_len_sensitivities(m, 2, o.sensitivities, 1)];
        let mut last = Last::default();
        let r = integrate_sensitivities(
            &mut sys,
            R::ZERO,
            &mut y,
            &mut sens,
            R::ONE,
            &o,
            &mut ws,
            &mut last,
        );
        if !(r.termination == Termination::RhsFailed
            && r.t <= R::HALF
            && last.0 == Some(r.t.to_parts())
            && parts(&y) == last.1
            && parts(&sens) == last.2)
        {
            miss.push(format!("{} {m:?}: {r:?}", R::NAME));
        }
    }
}

/// HO whose `f` fails for `t > 1/2` while its Jacobian never fails.
struct FailingRhs {
    inner: JacSys,
}

impl<R: Real> System<R> for FailingRhs {
    fn dim(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
        if t > R::HALF {
            return RhsStatus::Failed;
        }
        self.inner.rhs(t, y, dy)
    }
}

impl<R: Real> Jacobian<R> for FailingRhs {
    fn n_params(&self) -> usize {
        1
    }
    fn jac(&mut self, t: R, y: &[R], dfdy: &mut [R], dfdp: &mut [R]) -> RhsStatus {
        self.inner.jac(t, y, dfdy, dfdp)
    }
}

/// A failing `f` under [`integrate_sensitivities`] ends the run with RhsFailed at the last
/// accepted state, like a failing Jacobian (each method, both backends): the variational system
/// does not go on with the Jacobian after `f` failed.
///
/// Verifies: NUM-032, API-009
#[test]
fn failing_rhs_with_sensitivities_ends_at_the_last_accepted_state() {
    fn check<R: Real>() {
        let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        for m in Method::ALL {
            let mut sys = FailingRhs {
                inner: JacSys::new("HO"),
            };
            let mut o = Options::new(m, Tolerance::scalar(tol, tol));
            o.sensitivities = Sensitivities::StmAndParams;
            let mut y = problem("HO").y0::<R>();
            let mut sens = identity_sens::<R>(2, 1);
            let mut ws = vec![R::ZERO; workspace_len_sensitivities(m, 2, o.sensitivities, 1)];
            let mut last = Last::default();
            let r = integrate_sensitivities(
                &mut sys,
                R::ZERO,
                &mut y,
                &mut sens,
                R::ONE,
                &o,
                &mut ws,
                &mut last,
            );
            let what = format!("{} {m:?}: {r:?}", R::NAME);
            assert_eq!(r.termination, Termination::RhsFailed, "{what}");
            assert!(r.t <= R::HALF, "{what}");
            assert_eq!(last.0, Some(r.t.to_parts()), "{what}");
            assert_eq!(parts(&y), last.1, "{what}");
            assert_eq!(parts(&sens), last.2, "{what}");
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// A failing Jacobian ends the run with RhsFailed at the last accepted state, each method, both
/// backends.
///
/// Verifies: NUM-032, API-009
#[test]
fn failing_jacobian_ends_at_the_last_accepted_state() {
    let mut miss = Vec::new();
    jac_failed::<f64>(&mut miss);
    jac_failed::<DoubleDouble>(&mut miss);
    check_mismatches("ODE-BEHAV-JAC-FAILED-MISMATCHES", &miss);
}

// --- hand values --------------------------------------------------------------------------------

/// The steps and `y` are bit-identical with and without sensitivities under `Excluded` (HO, LIN3,
/// LOGI, BRUSSEL; each method; both backends), and `Included` changes the step sequence on LIN3 and
/// HO: the sensitivities enter the error norm only when asked (ADR-0012 C1, NUM-032).
///
/// Verifies: NUM-032
#[test]
fn sensitivities_are_excluded_from_the_norm_by_default() {
    fn check<R: Real>() {
        let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        for m in Method::ALL {
            for pid in ["HO", "LIN3", "LOGI", "BRUSSEL"] {
                let p = problem(pid);
                let t1 = R::from_i32(p.t_end);
                let plain = Options::new(m, Tolerance::scalar(tol, tol));
                let mut sys = Sys { p, evals: 0 };
                let (r0, y0, s0) = run_system(&mut sys, R::ZERO, &p.y0(), t1, &plain);
                let mut o = plain;
                o.sensitivities = Sensitivities::StmAndParams;
                let (r1, y1, _, h1) = sens_run::<R>(pid, &o, R::ZERO, &p.y0(), t1);
                assert_eq!(r0, r1, "{} {m:?} {pid}", R::NAME);
                assert_eq!(parts(&y0), parts(&y1));
                let h0: Vec<_> = s0.iter().filter(|s| s.accepted).map(|s| s.h).collect();
                let h1: Vec<_> = h1.iter().map(|h| h.to_f64()).collect();
                assert_eq!(h0, h1);
                if pid == "HO" || pid == "LIN3" {
                    o.sensitivity_norm = SensitivityNorm::Included;
                    let (r2, _, _, h2) = sens_run::<R>(pid, &o, R::ZERO, &p.y0(), t1);
                    assert_eq!(r2.termination, Termination::Reached);
                    let h2: Vec<_> = h2.iter().map(|h| h.to_f64()).collect();
                    assert_ne!(
                        h0,
                        h2,
                        "{} {m:?} {pid}: Included takes the same steps",
                        R::NAME
                    );
                }
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// `y′ = −y` with `J = −1` and `y0 = Φ0 = 1`: the variational equation repeats the state's
/// arithmetic, so `Φ` equals `y` bit for bit at every step (each method, both backends); `S` of
/// `y′ = −p y` (`∂f/∂p = −y`, `p = 1`) is `−t e^(−t)` to the tolerance. A wrong index or term in
/// `J Φ`, `J S + ∂f/∂p`, or an `S` left out of the stages, fails here.
///
/// Verifies: NUM-032
#[test]
fn the_variational_equations_follow_the_state() {
    struct Decay;
    impl<R: Real> System<R> for Decay {
        fn dim(&self) -> usize {
            1
        }
        fn rhs(&mut self, _t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
            dy[0] = -y[0];
            RhsStatus::Ok
        }
    }
    impl<R: Real> Jacobian<R> for Decay {
        fn n_params(&self) -> usize {
            1
        }
        fn jac(&mut self, _t: R, y: &[R], dfdy: &mut [R], dfdp: &mut [R]) -> RhsStatus {
            dfdy[0] = -R::ONE;
            dfdp[0] = -y[0];
            RhsStatus::Ok
        }
    }
    #[derive(Default)]
    struct Same(bool, usize);
    impl<R: Real> StepObserver<R> for Same {
        fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
            self.0 |= s.y[0].to_parts() != s.sens[0].to_parts();
            self.1 += 1;
        }
    }
    fn check<R: Real>() {
        let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        for m in Method::ALL {
            let mut o = Options::new(m, Tolerance::scalar(tol, tol));
            o.sensitivities = Sensitivities::StmAndParams;
            let mut y = [R::ONE];
            let mut sens = [R::ONE, R::ZERO];
            let mut ws = vec![R::ZERO; workspace_len_sensitivities(m, 1, o.sensitivities, 1)];
            let mut obs = Same::default();
            let r = integrate_sensitivities(
                &mut Decay,
                R::ZERO,
                &mut y,
                &mut sens,
                R::ONE,
                &o,
                &mut ws,
                &mut obs,
            );
            assert_eq!(r.termination, Termination::Reached);
            assert!(!obs.0 && obs.1 > 1, "{} {m:?}: Phi differs from y", R::NAME);
            let exact = -Real::exp(-R::ONE);
            let e = Real::to_f64(Real::abs(sens[1] - exact));
            assert!(e < 100.0 * Real::to_f64(tol), "{} {m:?}: S {e:e}", R::NAME); // lint: allow-literal(100 times the tolerance)
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// `Φ` and `S` slices of the wrong length, and sensitivities asked of `integrate` (which has no
/// Jacobian), are InvalidInput without evaluating `f`; the workspace one short too.
///
/// Verifies: API-009
#[test]
fn sensitivity_inputs_are_checked() {
    let tol = common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR");
    for m in Method::ALL {
        let mut o = Options::new(m, Tolerance::scalar(tol, tol));
        o.sensitivities = Sensitivities::Stm;
        let mut sys = Sys {
            p: problem("HO"),
            evals: 0,
        };
        let mut y = [1.0, 0.0];
        let mut ws = vec![0.0; workspace_len_sensitivities(m, 2, Sensitivities::Stm, 0)];
        let r = integrate(&mut sys, 0.0, &mut y, 1.0, &o, &mut ws, &mut NoObserver);
        assert_eq!(r.termination, Termination::InvalidInput);
        assert_eq!(sys.evals, 0);
        for kind in [Sensitivities::Stm, Sensitivities::StmAndParams] {
            o.sensitivities = kind;
            let np = 1;
            let len = workspace_len_sensitivities(m, 2, kind, np);
            let want = if kind == Sensitivities::Stm { 4 } else { 6 };
            for (sl, wl) in [(want - 1, len), (want + 1, len), (want, len - 1)] {
                let mut j = JacSys::new("HO");
                let mut y = [1.0, 0.0];
                let mut sens = vec![0.0; sl];
                let mut ws = vec![0.0; wl];
                let r = integrate_sensitivities(
                    &mut j,
                    0.0,
                    &mut y,
                    &mut sens,
                    1.0,
                    &o,
                    &mut ws,
                    &mut NoObserver,
                );
                assert_eq!(r.termination, Termination::InvalidInput, "{m:?} {kind:?}");
                assert_eq!(j.evals + j.jac_evals, 0);
            }
            // A NaN or infinite value of Phi or S (the right length) is invalid too.
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for at in [0, want - 1] {
                    let mut j = JacSys::new("HO");
                    let mut y = [1.0, 0.0];
                    let mut sens =
                        identity_sens::<f64>(2, if kind == Sensitivities::Stm { 0 } else { np });
                    sens[at] = bad;
                    let mut ws = vec![0.0; len];
                    let r = integrate_sensitivities(
                        &mut j,
                        0.0,
                        &mut y,
                        &mut sens,
                        1.0,
                        &o,
                        &mut ws,
                        &mut NoObserver,
                    );
                    assert_eq!(
                        r.termination,
                        Termination::InvalidInput,
                        "{m:?} {kind:?} {bad} at {at}"
                    );
                    assert_eq!(j.evals + j.jac_evals, 0);
                }
            }
        }
    }
}

// --- checkpoints ----------------------------------------------------------------------------------

/// Keeps the checkpoint, state, `Φ`/`S` and derivative after accepted step `at`, and every step.
struct Keep<R> {
    at: u32,
    cp: Option<(Checkpoint<R>, Vec<R>, Vec<R>, Vec<R>)>,
    rec: Recorder,
}

impl<R: Real> StepObserver<R> for Keep<R> {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        if s.checkpoint.steps_accepted == self.at {
            self.cp = Some((s.checkpoint, s.y.to_vec(), s.sens.to_vec(), s.f.to_vec()));
        }
        self.rec.accepted(s);
    }
    fn rejected(&mut self, t: R, h: R, err: f64) {
        StepObserver::<R>::rejected(&mut self.rec, t, h, err);
    }
}

fn steps_of(r: &Recorder) -> Vec<(f64, f64, f64, bool, (f64, f64))> {
    r.steps
        .iter()
        .map(|s| (s.t, s.h, s.err, s.accepted, s.end))
        .collect()
}

/// A run resumed from the checkpoint of each of its first 5 accepted steps takes the remaining
/// steps of the uninterrupted run and ends with the same state, `Φ`, `S` and result fields, bit for
/// bit (HO with sensitivities and LOGI without; each method; both backends; adaptive, fixed and
/// frozen steps). A change of any checkpoint field, or of the derivative kept, fails here.
///
/// Verifies: API-009, NUM-032
#[test]
fn a_resumed_run_continues_bit_for_bit() {
    fn check<R: Real>() {
        let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        let sizes = [0.5, 0.25, q(3, 4), 1.0, 0.5, 2.0];
        for m in Method::ALL {
            for stepping in [
                Stepping::Adaptive,
                Stepping::Fixed(7),
                Stepping::Frozen(&sizes),
            ] {
                // HO with sensitivities.
                let mut o = Options::new(m, Tolerance::scalar(tol, tol));
                o.sensitivities = Sensitivities::StmAndParams;
                o.stepping = stepping;
                o.dense = true;
                let p = problem("HO");
                let t1 = R::from_i32(p.t_end);
                let run = |at: u32| {
                    let mut sys = JacSys::new("HO");
                    let mut y = p.y0::<R>();
                    let mut sens = identity_sens::<R>(2, 1);
                    let mut ws =
                        vec![R::ZERO; workspace_len_sensitivities(m, 2, o.sensitivities, 1)];
                    let mut keep = Keep {
                        at,
                        cp: None,
                        rec: Recorder::default(),
                    };
                    let r = integrate_sensitivities(
                        &mut sys,
                        R::ZERO,
                        &mut y,
                        &mut sens,
                        t1,
                        &o,
                        &mut ws,
                        &mut keep,
                    );
                    (r, y, sens, keep)
                };
                for at in 1..=5 {
                    let (r, y, sens, keep) = run(at);
                    let (cp, cy, cs, cf) = keep.cp.clone().unwrap();
                    // The checkpoint holds the result fields of a run stopped right there.
                    {
                        let mut o2 = o;
                        o2.max_steps = Some(at);
                        let mut sys = JacSys::new("HO");
                        let mut y = p.y0::<R>();
                        let mut sens = identity_sens::<R>(2, 1);
                        let mut ws =
                            vec![R::ZERO; workspace_len_sensitivities(m, 2, o.sensitivities, 1)];
                        let rb = integrate_sensitivities(
                            &mut sys,
                            R::ZERO,
                            &mut y,
                            &mut sens,
                            t1,
                            &o2,
                            &mut ws,
                            &mut NoObserver,
                        );
                        assert_eq!(rb.termination, Termination::StepBudget);
                        let fields = (
                            rb.t,
                            rb.steps_accepted,
                            rb.steps_rejected,
                            rb.rhs_evaluations,
                            rb.h_last,
                            rb.error_norm_last,
                        );
                        let kept = (
                            cp.t,
                            cp.steps_accepted,
                            cp.steps_rejected,
                            cp.rhs_evaluations,
                            cp.h_last,
                            cp.error_norm_last,
                        );
                        assert_eq!(fields, kept, "{} {m:?} {stepping:?} at {at}", R::NAME);
                        assert_eq!(parts(&y), parts(&cy));
                        assert_eq!(parts(&sens), parts(&cs));
                    }
                    let mut sys = JacSys::new("HO");
                    let mut y2 = cy;
                    let mut s2 = cs;
                    let mut ws =
                        vec![R::ZERO; workspace_len_sensitivities(m, 2, o.sensitivities, 1)];
                    let mut rest = Keep {
                        at: 0,
                        cp: None,
                        rec: Recorder::default(),
                    };
                    let r2 = resume_sensitivities(
                        &mut sys, &cp, &mut y2, &mut s2, &cf, t1, &o, &mut ws, &mut rest,
                    );
                    let what = format!("{} {m:?} {stepping:?} after {at}", R::NAME);
                    assert_eq!(r, r2, "{what}");
                    assert_eq!(parts(&y), parts(&y2), "{what}");
                    assert_eq!(parts(&sens), parts(&s2), "{what}");
                    // The steps after the checkpoint are the uninterrupted run's.
                    let all = steps_of(&keep.rec);
                    let k = all
                        .iter()
                        .position(|s| s.3 && s.4 == cp.t.to_parts())
                        .unwrap();
                    assert_eq!(steps_of(&rest.rec), all[k + 1..].to_vec(), "{what}");
                }
                // LOGI without sensitivities, through resume.
                let mut o = Options::new(m, Tolerance::scalar(tol, tol));
                o.stepping = stepping;
                let p = problem("LOGI");
                let t1 = R::from_i32(p.t_end);
                let mut sys = Sys { p, evals: 0 };
                let mut y = p.y0::<R>();
                let mut ws = vec![R::ZERO; workspace_len(m, 1)];
                let mut keep = Keep {
                    at: 3,
                    cp: None,
                    rec: Recorder::default(),
                };
                let r = integrate(&mut sys, R::ZERO, &mut y, t1, &o, &mut ws, &mut keep);
                let (cp, mut y2, _, cf) = keep.cp.unwrap();
                let r2 = resume(
                    &mut sys,
                    &cp,
                    &mut y2,
                    &cf,
                    t1,
                    &o,
                    &mut ws,
                    &mut NoObserver,
                );
                assert_eq!(r, r2, "{} {m:?} LOGI", R::NAME);
                assert_eq!(parts(&y), parts(&y2));
                // A checkpoint at t_end: Reached, nothing evaluated.
                let last = Checkpoint { t: t1, ..cp };
                let before = sys.evals;
                let r3 = resume(
                    &mut sys,
                    &last,
                    &mut y2,
                    &cf,
                    t1,
                    &o,
                    &mut ws,
                    &mut NoObserver,
                );
                assert_eq!(r3.termination, Termination::Reached);
                assert_eq!(sys.evals, before);
                assert_eq!(r3.rhs_evaluations, cp.rhs_evaluations);
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// Invalid resumptions: a derivative of the wrong length or not finite, a checkpoint whose
/// `h_next` is zero, NaN or of the wrong sign, whose `h_last` is not finite or whose
/// `error_norm_last` is NaN: InvalidInput without evaluating `f`.
///
/// Verifies: API-009
#[test]
fn invalid_checkpoints_are_invalid_input() {
    for m in Method::ALL {
        // y' = y (1 - y) (LOGI) from y = 1/2, where f = 1/4.
        let mut sys = Sys {
            p: problem("LOGI"),
            evals: 0,
        };
        let tol = common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR");
        let o = Options::new(m, Tolerance::scalar(tol, tol));
        let good = Checkpoint {
            t: 0.5,
            h_next: q(1, 8),
            steps_accepted: 1,
            steps_rejected: 0,
            rhs_evaluations: 8,
            h_last: 0.5,
            error_norm_last: 0.25,
        };
        let mut ws = vec![0.0; workspace_len(m, 1)];
        for (cp, f) in [
            (good, vec![]),
            (good, vec![-0.5, 0.0]),
            (good, vec![f64::NAN]),
            (
                Checkpoint {
                    h_next: 0.0,
                    ..good
                },
                vec![-0.5],
            ),
            (
                Checkpoint {
                    h_next: f64::NAN,
                    ..good
                },
                vec![-0.5],
            ),
            (
                Checkpoint {
                    h_next: -q(1, 8),
                    ..good
                },
                vec![-0.5],
            ),
            (
                Checkpoint {
                    h_last: f64::NAN,
                    ..good
                },
                vec![0.25],
            ),
            (
                Checkpoint {
                    h_last: f64::INFINITY,
                    ..good
                },
                vec![0.25],
            ),
            (
                Checkpoint {
                    error_norm_last: f64::NAN,
                    ..good
                },
                vec![0.25],
            ),
        ] {
            let mut y = [0.5];
            let r = resume(&mut sys, &cp, &mut y, &f, 1.0, &o, &mut ws, &mut NoObserver);
            assert_eq!(
                r.termination,
                Termination::InvalidInput,
                "{m:?} {cp:?} {f:?}"
            );
            assert_eq!(sys.evals, 0);
        }
        let mut y = [0.5];
        let r = resume(
            &mut sys,
            &good,
            &mut y,
            &[0.25],
            1.0,
            &o,
            &mut ws,
            &mut NoObserver,
        );
        assert_eq!(r.termination, Termination::Reached);
        assert!(r.steps_accepted > good.steps_accepted);
        assert!(r.rhs_evaluations > good.rhs_evaluations);
        assert_eq!(r.rhs_evaluations - good.rhs_evaluations, sys.evals);
    }
}

/// A run whose first attempt is rejected (`h0` = the whole span of HO, with `Φ` and `S`), resumed
/// from the checkpoint of each of its first 3 accepted steps and from the checkpoint of its last
/// step (at `t_end`), gives the uninterrupted run's result, bit for bit: the rejections counted
/// before the checkpoint, and at `t_end` the last step size and error norm, are restored from it
/// (each method, both backends).
///
/// Verifies: API-009, NUM-032
#[test]
fn a_resumed_run_keeps_rejections_and_the_last_step() {
    fn check<R: Real>() {
        let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        let p = problem("HO");
        let t1 = R::from_i32(p.t_end);
        for m in Method::ALL {
            let mut o = Options::new(m, Tolerance::scalar(tol, tol));
            o.sensitivities = Sensitivities::StmAndParams;
            o.h0 = Some(f64::from(p.t_end));
            let len = workspace_len_sensitivities(m, 2, o.sensitivities, 1);
            let run = |at: u32| {
                let mut sys = JacSys::new("HO");
                let mut y = p.y0::<R>();
                let mut sens = identity_sens::<R>(2, 1);
                let mut ws = vec![R::ZERO; len];
                let mut keep = Keep {
                    at,
                    cp: None,
                    rec: Recorder::default(),
                };
                let r = integrate_sensitivities(
                    &mut sys,
                    R::ZERO,
                    &mut y,
                    &mut sens,
                    t1,
                    &o,
                    &mut ws,
                    &mut keep,
                );
                (r, y, sens, keep)
            };
            let (whole, ..) = run(0);
            assert_eq!(whole.termination, Termination::Reached);
            for at in [1, 2, 3, whole.steps_accepted] {
                let (r, y, sens, keep) = run(at);
                let (cp, mut y2, mut s2, cf) = keep.cp.unwrap();
                let what = format!("{} {m:?} after {at}", R::NAME);
                assert!(cp.steps_rejected > 0, "{what}: no rejection before");
                assert!(cp.h_last != R::ZERO && cp.error_norm_last > 0.0, "{what}");
                let mut sys = JacSys::new("HO");
                let mut ws = vec![R::ZERO; len];
                let r2 = resume_sensitivities(
                    &mut sys,
                    &cp,
                    &mut y2,
                    &mut s2,
                    &cf,
                    t1,
                    &o,
                    &mut ws,
                    &mut NoObserver,
                );
                assert_eq!(r, r2, "{what}");
                assert_eq!(parts(&y), parts(&y2), "{what}");
                assert_eq!(parts(&sens), parts(&s2), "{what}");
                if at == whole.steps_accepted {
                    assert_eq!(cp.t, t1, "{what}");
                    assert_eq!(sys.evals + sys.jac_evals, 0, "{what}");
                }
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// The van der Pol system `y₀′ = y₁`, `y₁′ = μ(1 − y₀²)y₁ − y₀` with `μ = 1` as the
/// parameter, as a [`Jacobian`] system, and the same system augmented by hand with `Φ′ = J Φ` and
/// `S′ = J S + ∂f/∂μ` as a plain 8-component [`System`] doing the same arithmetic.
#[derive(Clone, Copy)]
struct Vdp;

impl Vdp {
    fn eval<R: Real>(y: &[R]) -> ([R; 2], [R; 4], [R; 2]) {
        let mu = R::ONE;
        let w = R::ONE - y[0] * y[0];
        let f = [y[1], mu * w * y[1] - y[0]];
        let j = [
            R::ZERO,
            R::ONE,
            -(R::TWO * mu * y[0] * y[1]) - R::ONE,
            mu * w,
        ];
        (f, j, [R::ZERO, w * y[1]])
    }
}

impl<R: Real> System<R> for Vdp {
    fn dim(&self) -> usize {
        2
    }
    fn rhs(&mut self, _t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
        dy.copy_from_slice(&Self::eval(y).0);
        RhsStatus::Ok
    }
}

impl<R: Real> Jacobian<R> for Vdp {
    fn n_params(&self) -> usize {
        1
    }
    fn jac(&mut self, _t: R, y: &[R], dfdy: &mut [R], dfdp: &mut [R]) -> RhsStatus {
        let (_, j, fp) = Self::eval(y);
        dfdy.copy_from_slice(&j);
        dfdp.copy_from_slice(&fp);
        RhsStatus::Ok
    }
}

struct VdpAugmented;

impl<R: Real> System<R> for VdpAugmented {
    fn dim(&self) -> usize {
        8
    }
    fn rhs(&mut self, _t: R, z: &[R], dz: &mut [R]) -> RhsStatus {
        let (f, j, fp) = Vdp::eval(&z[..2]);
        dz[..2].copy_from_slice(&f);
        for r in 0..2 {
            for c in 0..2 {
                let mut acc = R::ZERO;
                for k in 0..2 {
                    acc += j[r * 2 + k] * z[2 + k * 2 + c];
                }
                dz[2 + r * 2 + c] = acc;
            }
            let mut acc = R::ZERO;
            for k in 0..2 {
                acc += j[r * 2 + k] * z[6 + k];
            }
            dz[6 + r] = acc + fp[r];
        }
        RhsStatus::Ok
    }
}

/// Under [`SensitivityNorm::Included`] with per-component tolerances, a component of `Φ` or `S` in
/// row `r` takes the tolerance of `y_r`: the run of van der Pol with `Φ` and `S` and tolerances
/// `(tight, loose)` takes the steps of the hand-augmented 8-component system with the tolerances
/// `(tight, loose | tight, tight, loose, loose | tight, loose)` bit for bit, state and result
/// included (each method, both backends). The tolerances by column, by `y_(n−1)` for every
/// sensitivity, or by row 0 for every `S` component take other steps.
///
/// Verifies: NUM-032, API-009
#[test]
fn included_sensitivities_take_the_tolerance_of_their_row() {
    fn check<R: Real>() {
        let tight = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        let loose = tight * R::from_i32(1 << 12);
        let (a, b) = (tight, loose);
        let t1 = R::TWO;
        let y0 = [R::TWO, R::ZERO];
        let rows = [a, b, a, a, b, b, a, b];
        let others = [
            ("by column", [a, b, a, b, a, b, a, b]),
            ("by the last row", [a, b, b, b, b, b, b, b]),
            ("S by row 0", [a, b, a, a, b, b, a, a]),
        ];
        let plain = |m: Method, tols: &[R]| {
            let o = Options::new(
                m,
                Tolerance {
                    abs: Tol::PerComponent(tols),
                    rel: Tol::PerComponent(tols),
                },
            );
            let mut z = [
                y0[0],
                y0[1],
                R::ONE,
                R::ZERO,
                R::ZERO,
                R::ONE,
                R::ZERO,
                R::ZERO,
            ];
            let (r, z1, steps) = run_system(&mut VdpAugmented, R::ZERO, &z, t1, &o);
            z.copy_from_slice(&z1);
            (r, parts(&z), steps_of(&Recorder { steps }))
        };
        for m in Method::ALL {
            let tols = [a, b];
            let mut o = Options::new(
                m,
                Tolerance {
                    abs: Tol::PerComponent(&tols),
                    rel: Tol::PerComponent(&tols),
                },
            );
            o.sensitivities = Sensitivities::StmAndParams;
            o.sensitivity_norm = SensitivityNorm::Included;
            let mut y = y0;
            let mut sens = identity_sens::<R>(2, 1);
            let mut ws = vec![R::ZERO; workspace_len_sensitivities(m, 2, o.sensitivities, 1)];
            let mut rec = Recorder::default();
            let r = integrate_sensitivities(
                &mut Vdp,
                R::ZERO,
                &mut y,
                &mut sens,
                t1,
                &o,
                &mut ws,
                &mut rec,
            );
            let what = format!("{} {m:?}", R::NAME);
            assert_eq!(r.termination, Termination::Reached, "{what}");
            let mut z = y.to_vec();
            z.extend_from_slice(&sens);
            let (rp, zp, sp) = plain(m, &rows);
            assert_eq!(r, rp, "{what}");
            assert_eq!(steps_of(&rec), sp, "{what}");
            assert_eq!(parts(&z), zp, "{what}");
            for (how, t) in others {
                let (_, _, so) = plain(m, &t);
                assert_ne!(so, sp, "{what}: the tolerances {how} take the same steps");
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// Keeps the checkpoint, state and derivative after accepted step `at` of a run with events and
/// output times.
struct KeepEv {
    at: u32,
    cp: Option<(Checkpoint<f64>, Vec<f64>, Vec<f64>)>,
    ev: EventObserver<f64>,
}

impl StepObserver<f64> for KeepEv {
    fn accepted(&mut self, s: &AcceptedStep<'_, f64>) {
        if s.checkpoint.steps_accepted == self.at {
            self.cp = Some((s.checkpoint, s.y.to_vec(), s.f.to_vec()));
        }
        self.ev.accepted(s);
    }
    fn rejected(&mut self, t: f64, h: f64, err: f64) {
        self.ev.rejected(t, h, err);
    }
    fn event_count(&self) -> usize {
        self.ev.event_count()
    }
    fn event_spec(&self, i: usize) -> EventSpec<f64> {
        self.ev.event_spec(i)
    }
    fn g(&mut self, i: usize, t: f64, y: &[f64]) -> f64 {
        self.ev.g(i, t, y)
    }
    fn event(&mut self, r: &EventReport<'_, f64>) {
        self.ev.event(r);
    }
    fn output_times(&self) -> &[f64] {
        self.ev.output_times()
    }
    fn output(&mut self, i: usize, t: f64, y: &[f64], s: &[f64]) {
        self.ev.output(i, t, y, s);
    }
}

/// A run of HO with events (`y₀ = 1/2` both ways, `y₁ = −1/4` rising) and output times on every
/// step end and every step middle, resumed from the checkpoint of each of its first 5 accepted
/// steps, serves the output times after the checkpoint's time, and only those (not the one on the
/// checkpoint's time), and reports the events after it, as the uninterrupted run did (each
/// method).
///
/// Verifies: API-009, NUM-031
#[test]
fn a_resumed_run_serves_the_outputs_and_events_after_its_checkpoint() {
    let tol = common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR");
    let p = problem("HO");
    let t1 = f64::from(p.t_end);
    let events = vec![
        Ev {
            g: G::Level(q(1, 2)),
            direction: Direction::Both,
            terminal: false,
            time_tol: None,
        },
        Ev {
            g: G::Level(-q(1, 4)),
            direction: Direction::Rising,
            terminal: false,
            time_tol: None,
        },
    ];
    for m in Method::ALL {
        let o = Options::new(m, Tolerance::scalar(tol, tol));
        let run = |at: u32, times: Vec<f64>| {
            let mut sys = Sys { p, evals: 0 };
            let mut y = p.y0::<f64>();
            let mut ws = vec![0.0; workspace_len(m, 2)];
            let mut keep = KeepEv {
                at,
                cp: None,
                ev: EventObserver::new(events.clone()),
            };
            keep.ev.times = times;
            let r = integrate(&mut sys, 0.0, &mut y, t1, &o, &mut ws, &mut keep);
            (r, y, keep)
        };
        let (_, _, first) = run(0, Vec::new());
        let mut times = vec![];
        for s in &first.ev.steps.steps {
            times.push(s.h.mul_add(q(1, 2), s.t));
            times.push(s.end.0);
        }
        for at in 1..=5 {
            let (r, y, keep) = run(at, times.clone());
            let (cp, mut y2, cf) = keep.cp.unwrap();
            assert!(times.contains(&cp.t));
            let mut rest = EventObserver::new(events.clone());
            rest.times = times.clone();
            let mut sys = Sys { p, evals: 0 };
            let mut ws = vec![0.0; workspace_len(m, 2)];
            let r2 = resume(&mut sys, &cp, &mut y2, &cf, t1, &o, &mut ws, &mut rest);
            let what = format!("{m:?} after {at}");
            assert_eq!(r, r2, "{what}");
            assert_eq!(parts(&y), parts(&y2), "{what}");
            let after: Vec<_> = keep
                .ev
                .outputs
                .iter()
                .filter(|o| o.1.0 > cp.t)
                .cloned()
                .collect();
            assert_eq!(after.len(), times.iter().filter(|&&t| t > cp.t).count());
            assert_eq!(rest.outputs, after, "{what}: outputs");
            let reports: Vec<_> = keep
                .ev
                .reports
                .iter()
                .filter(|e| e.t.0 > cp.t)
                .map(|e| format!("{e:?}"))
                .collect();
            assert!(!reports.is_empty(), "{what}: no event after the checkpoint");
            let got: Vec<_> = rest.reports.iter().map(|e| format!("{e:?}")).collect();
            assert_eq!(got, reports, "{what}: events");
        }
    }
}

/// Records `(t, y, Φ/S)` of every output and event, as parts.
struct SensSeen<R> {
    times: Vec<R>,
    events: Vec<Ev>,
    outputs: Vec<((f64, f64), Vec<(f64, f64)>, Vec<(f64, f64)>)>,
    reports: Vec<((f64, f64), Vec<(f64, f64)>, Vec<(f64, f64)>)>,
}

impl<R: Real> StepObserver<R> for SensSeen<R> {
    fn event_count(&self) -> usize {
        self.events.len()
    }
    fn event_spec(&self, i: usize) -> EventSpec<R> {
        EventSpec {
            direction: self.events[i].direction,
            terminal: self.events[i].terminal,
            time_tol: None,
        }
    }
    fn g(&mut self, i: usize, t: R, y: &[R]) -> R {
        self.events[i].g.at(t, y)
    }
    fn event(&mut self, r: &EventReport<'_, R>) {
        self.reports
            .push((r.t.to_parts(), parts(r.y), parts(r.sens)));
    }
    fn output_times(&self) -> &[R] {
        &self.times
    }
    fn output(&mut self, _i: usize, t: R, y: &[R], sens: &[R]) {
        self.outputs.push((t.to_parts(), parts(y), parts(sens)));
    }
}

/// `y′ = −p y` (`J = −p`, `∂f/∂p = −y`, `p = 1`) or `y′ = p` (`J = 0`, `∂f/∂p = 1`).
struct Lin {
    decay: bool,
}

impl<R: Real> System<R> for Lin {
    fn dim(&self) -> usize {
        1
    }
    fn rhs(&mut self, _t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
        dy[0] = if self.decay { -y[0] } else { R::ONE };
        RhsStatus::Ok
    }
}

impl<R: Real> Jacobian<R> for Lin {
    fn n_params(&self) -> usize {
        1
    }
    fn jac(&mut self, _t: R, y: &[R], dfdy: &mut [R], dfdp: &mut [R]) -> RhsStatus {
        if self.decay {
            dfdy[0] = -R::ONE;
            dfdp[0] = -y[0];
        } else {
            dfdy[0] = R::ZERO;
            dfdp[0] = R::ONE;
        }
        RhsStatus::Ok
    }
}

/// `Φ` and `S` are interpolated with the state (the interpolant spans the whole augmented state,
/// review of PR #78), at output times inside steps and at events, non-terminal and terminal, each
/// method, both backends:
/// * `y′ = −y`, `y0 = Φ0 = 1`, adaptive: `Φ` equals `y` bit for bit (the same arithmetic, as at
///   the step ends), and `S = −t e^(−t)` to 100 times the tolerance as at `t_end`;
/// * `y′ = p`, `y0 = 0`, `S0 = 0`, fixed steps: `S` equals `y` bit for bit (the same stages) and
///   `Φ` stays exactly `Φ0 = 1`.
///
/// Verifies: NUM-031, NUM-032
#[test]
fn phi_and_s_are_interpolated_at_outputs_and_events() {
    fn check<R: Real>() {
        let tol = R::from_f64(common::tol_of_id("ODE-F64-DOPRI5-HO-T08-ERR"));
        for m in Method::ALL {
            for decay in [true, false] {
                for terminal in [false, true] {
                    let ctx = format!("{} {m:?} decay {decay} terminal {terminal}", R::NAME);
                    let mut o = Options::new(m, Tolerance::scalar(tol, tol));
                    o.sensitivities = Sensitivities::StmAndParams;
                    if !decay {
                        o.stepping = Stepping::Fixed(3);
                    }
                    // y′ = −y crosses 1/2 at ln 2, y′ = 1 at 1/2 (inside the second of 3 steps).
                    let ev = Ev {
                        g: G::Level(0.5),
                        direction: Direction::Both,
                        terminal,
                        time_tol: None,
                    };
                    let mut obs = SensSeen {
                        times: [q(1, 4), q(5, 8), q(7, 8)].map(R::from_f64).to_vec(),
                        events: vec![ev],
                        outputs: Vec::new(),
                        reports: Vec::new(),
                    };
                    let mut y = [if decay { R::ONE } else { R::ZERO }];
                    let mut sens = [R::ONE, R::ZERO];
                    let mut ws =
                        vec![R::ZERO; workspace_len_sensitivities(m, 1, o.sensitivities, 1)];
                    let r = integrate_sensitivities(
                        &mut Lin { decay },
                        R::ZERO,
                        &mut y,
                        &mut sens,
                        R::ONE,
                        &o,
                        &mut ws,
                        &mut obs,
                    );
                    let want = if terminal {
                        Termination::TerminalEvent
                    } else {
                        Termination::Reached
                    };
                    assert_eq!(r.termination, want, "{ctx}");
                    assert_eq!(obs.reports.len(), 1, "{ctx}");
                    assert!(!obs.outputs.is_empty(), "{ctx}: {}", obs.outputs.len());
                    let one = R::ONE.to_parts();
                    for (t, yv, sv) in obs.outputs.iter().chain(&obs.reports) {
                        assert_eq!(sv.len(), 2, "{ctx}");
                        if decay {
                            assert_eq!(sv[0], yv[0], "{ctx} at {t:?}: Phi differs from y");
                            let tt = R::from_f64(t.0) + R::from_f64(t.1);
                            let exact = -tt * Real::exp(-tt);
                            let s = R::from_f64(sv[1].0) + R::from_f64(sv[1].1);
                            let e = Real::to_f64(Real::abs(s - exact));
                            assert!(e < 100.0 * Real::to_f64(tol), "{ctx} at {t:?}: S {e:e}"); // lint: allow-literal(100 times the tolerance, as at t_end)
                        } else {
                            assert_eq!(sv[1], yv[0], "{ctx} at {t:?}: S differs from y");
                            assert_eq!(sv[0], one, "{ctx} at {t:?}: Phi is not 1");
                        }
                    }
                    if terminal {
                        assert_eq!(parts(&sens), obs.reports[0].2, "{ctx}: final Phi/S");
                    }
                }
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}
