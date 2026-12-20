// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The bit-identity rows of NUM-033 (ROADMAP 10.5; ADR-0012, Determinism) against
//! `tests/vectors/ode.toml`, f64 and double-double, each row loaded by id and failing closed (a
//! row whose registered count is not an exact count, or a run list that comes out empty, fails):
//!
//! * ODE-INVARIANT-DENSE-MISMATCHES: every accuracy run with and without dense output;
//! * ODE-INVARIANT-OUTPUT-TIMES-MISMATCHES: every event run with and without 100 output times;
//! * ODE-INVARIANT-EVENTS-MISMATCHES: every event run with and without its (non-terminal) event;
//! * ODE-INVARIANT-SENSITIVITIES-MISMATCHES: HO (`Φ` and `S`), LIN3 and LOGI (`Φ`) at the
//!   sensitivity tolerance of the backend, each method, with and without sensitivities (excluded
//!   from the norm, the default);
//! * ODE-INVARIANT-RESUME-MISMATCHES: every accuracy run resumed from the checkpoint of each of its
//!   first 5 accepted steps against the uninterrupted run; and, under the same row, the
//!   sensitivity runs above resumed with `resume_sensitivities` (`Φ` and `S` compared too);
//! * ODE-INVARIANT-CONTROLLER-MISMATCHES: every accuracy run's attempted step sizes against those
//!   recomputed from its recorded f64 error norms with the registered constants ODE-CTRL-* by this
//!   file's own f64 implementation; the attempt that lands on `t_end` is compared with
//!   `t_end − t`, as the row states.
//!
//! Each row's number of runs is registered too (`ODE-INVARIANT-*-RUNS`) and asserted.
//!
//! "Differ" is bitwise: every attempted step (accepted or not, its start, size, end and error
//! norm), `y` (and `Φ`, `S`) as leading and trailing words, and every result field. The event
//! reports of the runs with and without output times are compared too.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::too_many_lines,
    clippy::type_complexity,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    Bound, G, PROBLEMS, Problem, identity_sens, method_of_id, number_after, ode_vectors, parts,
    problem, q, quantity, tol_of_id,
};
use ferro_fidelity_ode::{
    AcceptedStep, Checkpoint, Direction, DoubleDouble, EventReport, EventSpec, Jacobian, Method,
    OdeResult, Options, Real, RhsStatus, Sensitivities, StepObserver, System, Termination,
    Tolerance, integrate, integrate_sensitivities, resume, resume_sensitivities,
    workspace_len_sensitivities,
};

/// How many leading accepted steps a run is resumed after (the row's "first 5").
const RESUME_STEPS: usize = 5;
/// The number of requested output times of ODE-INVARIANT-OUTPUT-TIMES-MISMATCHES.
const OUTPUT_TIMES: i32 = 100;

fn name(m: Method) -> &'static str {
    match m {
        Method::Dopri5 => "DOPRI5",
        Method::Dop853 => "DOP853",
    }
}

/// The registered count of an exact `-MISMATCHES` row; fails closed unless it is an exact count.
fn registered(id: &str) -> u32 {
    let b = Bound::load(id);
    assert_eq!(b.unit, "runs", "{id}: unit");
    b.count()
}

/// Assert that a row's count of misses over `runs` runs is the registered one, listing them.
fn check(id: &str, runs: usize, misses: &[String]) {
    assert!(runs > 0, "{id}: no runs");
    println!("{id}: {runs} runs, {} mismatches", misses.len());
    // The number of runs is registered too (`-RUNS`), so a run list that shrinks or grows fails.
    let runs_id = id
        .strip_suffix("-MISMATCHES")
        .map(|stem| format!("{stem}-RUNS"))
        .unwrap();
    assert_eq!(
        u32::try_from(runs).unwrap(),
        registered(&runs_id),
        "{runs_id}: runs"
    );
    for m in misses {
        println!("{id}: {m}");
    }
    assert_eq!(
        u32::try_from(misses.len()).unwrap(),
        registered(id),
        "{id}: {}",
        misses.join("; ")
    );
}

// --- the systems ----------------------------------------------------------------------------------

/// A registered problem with its Jacobian, counting evaluations.
struct PSys {
    p: Problem,
}

impl<R: Real> System<R> for PSys {
    fn dim(&self) -> usize {
        self.p.n
    }
    fn rhs(&mut self, t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
        self.p.rhs(t, y, dy);
        RhsStatus::Ok
    }
}

impl<R: Real> Jacobian<R> for PSys {
    fn n_params(&self) -> usize {
        self.p.n_params()
    }
    fn jac(&mut self, t: R, y: &[R], dfdy: &mut [R], dfdp: &mut [R]) -> RhsStatus {
        self.p.jac(t, y, dfdy);
        self.p.dfdp(y, dfdp);
        RhsStatus::Ok
    }
}

// --- the observer ---------------------------------------------------------------------------------

/// One attempted step, bitwise: accepted, start, size, end (the start for a rejection), norm bits.
type Step = (bool, (f64, f64), (f64, f64), (f64, f64), u64);

/// A checkpoint and what a resume needs from the same accepted step.
#[derive(Clone)]
struct Saved<R> {
    cp: Checkpoint<R>,
    y: Vec<R>,
    sens: Vec<R>,
    f: Vec<R>,
    /// The number of attempts recorded up to and including this step.
    attempts: usize,
}

/// Records every attempt (with the backend's values, for the controller check), the event
/// reports and the outputs, and saves the checkpoints of the first accepted steps.
struct Trace<R> {
    steps: Vec<Step>,
    /// `(t, h, err, accepted)` of every attempt, in `R`.
    raw: Vec<(R, R, f64, bool)>,
    events: Vec<(G, EventSpec<R>)>,
    reports: Vec<(usize, (f64, f64), Vec<(f64, f64)>, Direction)>,
    times: Vec<R>,
    outputs: Vec<(usize, (f64, f64), Vec<(f64, f64)>)>,
    keep: usize,
    saved: Vec<Saved<R>>,
}

impl<R: Real> Trace<R> {
    fn new() -> Self {
        Self {
            steps: Vec::new(),
            raw: Vec::new(),
            events: Vec::new(),
            reports: Vec::new(),
            times: Vec::new(),
            outputs: Vec::new(),
            keep: 0,
            saved: Vec::new(),
        }
    }
}

impl<R: Real> StepObserver<R> for Trace<R> {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        self.steps.push((
            true,
            s.t_start.to_parts(),
            s.h.to_parts(),
            s.t.to_parts(),
            s.error_norm.to_bits(),
        ));
        self.raw.push((s.t_start, s.h, s.error_norm, true));
        if self.saved.len() < self.keep {
            self.saved.push(Saved {
                cp: s.checkpoint,
                y: s.y.to_vec(),
                sens: s.sens.to_vec(),
                f: s.f.to_vec(),
                attempts: self.steps.len(),
            });
        }
    }
    fn rejected(&mut self, t: R, h: R, err: f64) {
        self.steps.push((
            false,
            t.to_parts(),
            h.to_parts(),
            t.to_parts(),
            err.to_bits(),
        ));
        self.raw.push((t, h, err, false));
    }
    fn event_count(&self) -> usize {
        self.events.len()
    }
    fn event_spec(&self, i: usize) -> EventSpec<R> {
        self.events[i].1
    }
    fn g(&mut self, i: usize, t: R, y: &[R]) -> R {
        self.events[i].0.at(t, y)
    }
    fn event(&mut self, r: &EventReport<'_, R>) {
        self.reports
            .push((r.index, r.t.to_parts(), parts(r.y), r.direction));
    }
    fn output_times(&self) -> &[R] {
        &self.times
    }
    fn output(&mut self, i: usize, t: R, y: &[R], _sens: &[R]) {
        self.outputs.push((i, t.to_parts(), parts(y)));
    }
}

/// Every result field, bitwise.
fn key<R: Real>(r: &OdeResult<R>) -> ((f64, f64), u32, u32, u32, (f64, f64), u64, Termination) {
    (
        r.t.to_parts(),
        r.steps_accepted,
        r.steps_rejected,
        r.rhs_evaluations,
        r.h_last.to_parts(),
        r.error_norm_last.to_bits(),
        r.termination,
    )
}

/// One run's outcome: the result, `y`, `Φ`/`S` and the trace.
struct Outcome<R> {
    r: OdeResult<R>,
    y: Vec<R>,
    sens: Vec<R>,
    trace: Trace<R>,
}

/// What a run starts from.
enum Start<R> {
    Fresh,
    Resume(Saved<R>),
}

/// Run problem `p` from `t0 = 0` (or from a checkpoint) to its `t_end`, with sensitivities when
/// `opts` asks for them.
fn run<R: Real>(
    p: Problem,
    opts: &Options<'_, R>,
    mut trace: Trace<R>,
    from: Start<R>,
) -> Outcome<R> {
    let mut sys = PSys { p };
    let np = if opts.sensitivities == Sensitivities::StmAndParams {
        p.n_params()
    } else {
        0
    };
    let mut ws =
        vec![
            R::ZERO;
            workspace_len_sensitivities(opts.method, p.n, opts.sensitivities, p.n_params())
        ];
    let t_end = R::from_i32(p.t_end);
    let with_sens = opts.sensitivities != Sensitivities::None;
    let (r, y, sens) = match from {
        Start::Fresh => {
            let mut y = p.y0::<R>();
            if with_sens {
                let mut s = identity_sens(p.n, np);
                let r = integrate_sensitivities(
                    &mut sys,
                    R::ZERO,
                    &mut y,
                    &mut s,
                    t_end,
                    opts,
                    &mut ws,
                    &mut trace,
                );
                (r, y, s)
            } else {
                let r = integrate(&mut sys, R::ZERO, &mut y, t_end, opts, &mut ws, &mut trace);
                (r, y, Vec::new())
            }
        }
        Start::Resume(sv) => {
            let mut y = sv.y.clone();
            if with_sens {
                let mut s = sv.sens.clone();
                let r = resume_sensitivities(
                    &mut sys, &sv.cp, &mut y, &mut s, &sv.f, t_end, opts, &mut ws, &mut trace,
                );
                (r, y, s)
            } else {
                let r = resume(
                    &mut sys, &sv.cp, &mut y, &sv.f, t_end, opts, &mut ws, &mut trace,
                );
                (r, y, Vec::new())
            }
        }
    };
    Outcome { r, y, sens, trace }
}

/// The differences between two outcomes (steps, `y`, `Φ`/`S` when `with_sens`, result fields).
fn differences<R: Real>(
    a: &Outcome<R>,
    b: &Outcome<R>,
    with_sens: bool,
    result: bool,
) -> Vec<&'static str> {
    let mut d = Vec::new();
    if a.trace.steps != b.trace.steps {
        d.push("step sequence");
    }
    if parts(&a.y) != parts(&b.y) {
        d.push("y");
    }
    if with_sens && parts(&a.sens) != parts(&b.sens) {
        d.push("Phi/S");
    }
    if result && key(&a.r) != key(&b.r) {
        d.push("result fields");
    }
    d
}

// --- the run lists --------------------------------------------------------------------------------

/// The accuracy runs `(id, problem, method, tol)` of a backend: every row
/// `ODE-<backend>-<method>-<problem>-T<NN>-ERR` of the vector file.
fn accuracy_runs(backend: &str) -> Vec<(String, Problem, Method, f64)> {
    let ids: Vec<String> = ode_vectors()
        .iter()
        .map(|v| v["id"].as_str().unwrap().to_owned())
        .collect();
    let mut out = Vec::new();
    for p in PROBLEMS {
        for m in Method::ALL {
            let prefix = format!("ODE-{backend}-{}-{}-T", name(m), p.pid);
            for id in ids
                .iter()
                .filter(|i| i.starts_with(&prefix) && i.ends_with("-ERR"))
            {
                assert_eq!(method_of_id(id), m);
                p.check_span(id);
                out.push((id.clone(), p, m, tol_of_id(id)));
            }
        }
    }
    assert!(!out.is_empty(), "no accuracy rows for {backend}");
    out
}

/// The event runs `(id, problem, method, tol, event)` of a backend: the rows
/// `ODE-<backend>-<method>-<HO, HOFALL, ECOS, LOGI>-EVENTS-COUNT`.
fn event_runs<R: Real>(backend: &str) -> Vec<(String, Problem, Method, R, (G, EventSpec<R>))> {
    let mut out = Vec::new();
    for m in Method::ALL {
        for (pid, g, direction, problem_id) in [
            ("HO", G::Level(0.0), Direction::Both, "HO"),
            ("HOFALL", G::Level(0.0), Direction::Falling, "HO"),
            ("ECOS", G::Level(2.0), Direction::Both, "ECOS"),
            ("LOGI", G::Level(q(3, 4)), Direction::Rising, "LOGI"),
        ] {
            let id = format!("ODE-{backend}-{}-{pid}-EVENTS-COUNT", name(m));
            let qt = quantity(&id);
            assert!(
                qt.contains(&format!("{} on {problem_id},", name(m))),
                "{id}"
            );
            let tol = R::from_f64(number_after(&qt, "rtol = atol = "));
            let spec = EventSpec {
                direction,
                terminal: false,
                time_tol: Some(R::from_f64(number_after(&qt, "time tolerance "))),
            };
            out.push((id, problem(problem_id), m, tol, (g, spec)));
        }
    }
    out
}

fn scalar<'a, R: Real>(m: Method, tol: R) -> Options<'a, R> {
    Options::new(m, Tolerance::scalar(tol, tol))
}

// --- the rows -------------------------------------------------------------------------------------

fn dense_misses<R: Real>(backend: &str, miss: &mut Vec<String>) -> usize {
    let runs = accuracy_runs(backend);
    for (id, p, m, tol) in &runs {
        let opts = scalar(*m, R::from_f64(*tol));
        let mut dense = opts;
        dense.dense = true;
        let a = run(*p, &opts, Trace::new(), Start::Fresh);
        let b = run(*p, &dense, Trace::new(), Start::Fresh);
        let d = differences(&a, &b, false, true);
        if !d.is_empty() {
            miss.push(format!("{id}: {d:?}"));
        }
    }
    runs.len()
}

/// Every accuracy run with and without dense output: the same steps, `y` and result fields, bit
/// for bit, f64 and double-double.
///
/// Verifies: NUM-033, NUM-031
#[test]
fn dense_output_changes_nothing() {
    let mut miss = Vec::new();
    let runs =
        dense_misses::<f64>("F64", &mut miss) + dense_misses::<DoubleDouble>("DD", &mut miss);
    check("ODE-INVARIANT-DENSE-MISMATCHES", runs, &miss);
}

fn output_times_misses<R: Real>(backend: &str, miss: &mut Vec<String>) -> usize {
    let runs = event_runs::<R>(backend);
    for (id, p, m, tol, ev) in &runs {
        let opts = scalar(*m, *tol);
        let mut without = Trace::new();
        without.events = vec![*ev];
        let mut with = Trace::new();
        with.events = vec![*ev];
        with.times = (1..=OUTPUT_TIMES)
            .map(|k| R::from_i32(k * p.t_end) / R::from_i32(OUTPUT_TIMES))
            .collect();
        let a = run(*p, &opts, without, Start::Fresh);
        let b = run(*p, &opts, with, Start::Fresh);
        let mut d = differences(&a, &b, false, true);
        if a.trace.reports != b.trace.reports {
            d.push("event reports");
        }
        if b.trace.outputs.len() != usize::try_from(OUTPUT_TIMES).unwrap() {
            d.push("not every output time served");
        }
        if !d.is_empty() {
            miss.push(format!("{id}: {d:?}"));
        }
    }
    runs.len()
}

/// Every event run with and without 100 output times: the same steps, `y`, result fields and event
/// reports, bit for bit, every time served, f64 and double-double.
///
/// Verifies: NUM-033, NUM-031
#[test]
fn output_times_change_nothing() {
    let mut miss = Vec::new();
    let runs = output_times_misses::<f64>("F64", &mut miss)
        + output_times_misses::<DoubleDouble>("DD", &mut miss);
    check("ODE-INVARIANT-OUTPUT-TIMES-MISMATCHES", runs, &miss);
}

fn events_misses<R: Real>(backend: &str, miss: &mut Vec<String>) -> usize {
    let runs = event_runs::<R>(backend);
    for (id, p, m, tol, ev) in &runs {
        let opts = scalar(*m, *tol);
        let mut with = Trace::new();
        with.events = vec![*ev];
        let a = run(*p, &opts, Trace::new(), Start::Fresh);
        let b = run(*p, &opts, with, Start::Fresh);
        let mut d = differences(&a, &b, false, true);
        if b.trace.reports.is_empty() {
            d.push("no event reported");
        }
        if !d.is_empty() {
            miss.push(format!("{id}: {d:?}"));
        }
    }
    runs.len()
}

/// Every event run with and without its non-terminal event: the same steps, `y` and result fields,
/// bit for bit, f64 and double-double.
///
/// Verifies: NUM-033, NUM-031
#[test]
fn non_terminal_events_change_nothing() {
    let mut miss = Vec::new();
    let runs =
        events_misses::<f64>("F64", &mut miss) + events_misses::<DoubleDouble>("DD", &mut miss);
    check("ODE-INVARIANT-EVENTS-MISMATCHES", runs, &miss);
}

/// The sensitivity runs of a backend: HO with `Φ` and `S`, LIN3 and LOGI with `Φ`, each method,
/// at the tolerance of the backend's sensitivity row of that problem and method
/// (`ODE-<backend>-<method>-{HO-PHI, LIN3-PHI, LOGI-FD}-ERR`).
fn sens_runs<R: Real>(backend: &str) -> Vec<(String, Problem, Method, R, Options<'static, R>)> {
    let q_row = quantity("ODE-INVARIANT-SENSITIVITIES-MISMATCHES");
    assert!(q_row.contains("HO, LIN3 and LOGI") && q_row.contains("excluded from the norm"));
    let mut out = Vec::new();
    for (pid, row) in [("HO", "HO-PHI"), ("LIN3", "LIN3-PHI"), ("LOGI", "LOGI-FD")] {
        let p = problem(pid);
        for m in Method::ALL {
            let id = format!("ODE-{backend}-{}-{row}-ERR", name(m));
            let q = quantity(&id);
            let label = if backend == "DD" {
                "double-double"
            } else {
                "f64"
            };
            assert!(
                q.starts_with(&format!("{}, {label}, rtol = atol = ", name(m))),
                "{id} does not name {} and {label}: `{q}`",
                name(m)
            );
            let tol = R::from_f64(number_after(&q, "rtol = atol = "));
            let mut o = scalar(m, tol);
            o.sensitivities = if p.n_params() > 0 {
                Sensitivities::StmAndParams
            } else {
                Sensitivities::Stm
            };
            out.push((format!("{backend} {} {pid}", name(m)), p, m, tol, o));
        }
    }
    out
}

fn sens_misses<R: Real>(backend: &str, miss: &mut Vec<String>) -> usize {
    let runs = sens_runs::<R>(backend);
    for (what, p, m, tol, so) in &runs {
        let plain = scalar(*m, *tol);
        let a = run(*p, &plain, Trace::new(), Start::Fresh);
        let b = run(*p, so, Trace::new(), Start::Fresh);
        let d = differences(&a, &b, false, true);
        if !d.is_empty() {
            miss.push(format!("{what}: {d:?}"));
        }
    }
    runs.len()
}

/// HO, LIN3 and LOGI with and without sensitivities (excluded from the norm): the same steps, `y`
/// and result fields, bit for bit, each method, f64 and double-double.
///
/// Verifies: NUM-033, NUM-032
#[test]
fn excluded_sensitivities_change_nothing() {
    let mut miss = Vec::new();
    let runs = sens_misses::<f64>("F64", &mut miss) + sens_misses::<DoubleDouble>("DD", &mut miss);
    check("ODE-INVARIANT-SENSITIVITIES-MISMATCHES", runs, &miss);
}

/// Resume `opts` on `p` after each of the first [`RESUME_STEPS`] accepted steps of the full run
/// and compare with it; returns the number of resumed runs.
fn resume_misses_of<R: Real>(
    what: &str,
    p: Problem,
    opts: &Options<'_, R>,
    miss: &mut Vec<String>,
) -> usize {
    let mut t = Trace::new();
    t.keep = RESUME_STEPS;
    let full = run(p, opts, t, Start::Fresh);
    assert_eq!(full.r.termination, Termination::Reached, "{what}");
    let with_sens = opts.sensitivities != Sensitivities::None;
    let saved = full.trace.saved.clone();
    assert!(!saved.is_empty(), "{what}: no checkpoint");
    for (k, sv) in saved.iter().enumerate() {
        let tail = Outcome {
            r: full.r,
            y: full.y.clone(),
            sens: full.sens.clone(),
            trace: Trace {
                steps: full.trace.steps[sv.attempts..].to_vec(),
                ..Trace::new()
            },
        };
        let resumed = run(p, opts, Trace::new(), Start::Resume(sv.clone()));
        let d = differences(&tail, &resumed, with_sens, true);
        if !d.is_empty() {
            miss.push(format!("{what} after step {}: {d:?}", k + 1));
        }
    }
    saved.len()
}

fn resume_misses<R: Real>(backend: &str, miss: &mut Vec<String>) -> usize {
    let mut runs = 0;
    for (id, p, m, tol) in accuracy_runs(backend) {
        runs += resume_misses_of(&id, p, &scalar(m, R::from_f64(tol)), miss);
    }
    for (what, p, _, _, so) in sens_runs::<R>(backend) {
        runs += resume_misses_of(&format!("{what} with sensitivities"), p, &so, miss);
    }
    runs
}

/// Every accuracy run resumed from the checkpoint of each of its first 5 accepted steps continues
/// bit for bit (steps, `y`, result fields), and so do the sensitivity runs with `Φ` and `S`, f64
/// and double-double.
///
/// Verifies: NUM-033, API-009
#[test]
fn resumed_runs_continue_bit_for_bit() {
    let mut miss = Vec::new();
    let runs =
        resume_misses::<f64>("F64", &mut miss) + resume_misses::<DoubleDouble>("DD", &mut miss);
    check("ODE-INVARIANT-RESUME-MISMATCHES", runs, &miss);
}

/// The registered controller constants of a method: `(fac, facmin, facmax, alpha)`.
fn ctrl(m: Method) -> (f64, f64, f64, f64) {
    let row = |s: &str| Bound::load(&format!("ODE-CTRL-{}-{s}", name(m))).exact();
    (row("FAC"), row("FACMIN"), row("FACMAX"), row("ALPHA"))
}

/// The attempted sizes of a run recomputed from its recorded f64 norms with the registered
/// constants (this file's own implementation): after attempt `i` of size `hᵢ` (as f64) and norm
/// `errᵢ`, the next proposal is `hᵢ·max(facmin, fac·errᵢ^(−α))` when `errᵢ` is above the
/// registered threshold (rejected), else `hᵢ·min(facmax, max(facmin, fac·errᵢ^(−α)))`
/// (`facmax` at `err = 0`), at most `hᵢ·NO-GROWTH` when attempt `i − 1` was rejected. The
/// attempt whose proposal from `tᵢ` reaches `t_end` is `t_end − tᵢ` in `R`. Returns the
/// differences.
fn controller_differences<R: Real>(m: Method, t_end: R, raw: &[(R, R, f64, bool)]) -> Vec<String> {
    let (fac, facmin, facmax, alpha) = ctrl(m);
    let threshold = Bound::load("ODE-CTRL-ACCEPT-THRESHOLD").exact();
    let no_growth = Bound::load("ODE-CTRL-NO-GROWTH-AFTER-REJECT").exact();
    let forward = t_end > raw[0].0;
    let mut d = Vec::new();
    for (i, w) in raw.windows(2).enumerate() {
        let (_, h, err, accepted) = w[0];
        let (t_next, h_next, _, _) = w[1];
        if accepted != (err <= threshold) {
            d.push(format!("attempt {i}: accepted {accepted} with norm {err}"));
        }
        let h = h.to_f64();
        let ratio = fac * Real::powf(err, -alpha);
        let proposal = if accepted {
            let f = if err == 0.0 {
                facmax
            } else {
                facmax.min(facmin.max(ratio))
            };
            let after_rejection = i > 0 && !raw[i - 1].3;
            h * if after_rejection { f.min(no_growth) } else { f }
        } else {
            h * facmin.max(ratio)
        };
        let reach = t_next + R::from_f64(proposal) - t_end;
        let lands = if forward {
            reach >= R::ZERO
        } else {
            reach <= R::ZERO
        };
        let want = if lands {
            t_end - t_next
        } else {
            R::from_f64(proposal)
        };
        if want.to_parts() != h_next.to_parts() {
            d.push(format!(
                "attempt {}: size {:?}, recomputed {:?}{}",
                i + 1,
                h_next.to_parts(),
                want.to_parts(),
                if lands { " (landing)" } else { "" }
            ));
        }
    }
    d
}

fn controller_misses<R: Real>(backend: &str, miss: &mut Vec<String>) -> usize {
    let runs = accuracy_runs(backend);
    for (id, p, m, tol) in &runs {
        let out = run(
            *p,
            &scalar(*m, R::from_f64(*tol)),
            Trace::new(),
            Start::Fresh,
        );
        assert_eq!(out.r.termination, Termination::Reached, "{id}");
        let d = controller_differences(*m, R::from_i32(p.t_end), &out.trace.raw);
        if !d.is_empty() {
            miss.push(format!("{id}: {}", d.join(", ")));
        }
    }
    runs.len()
}

/// Every accuracy run's attempted step sizes are those recomputed from its recorded f64 norms with
/// the registered constants, bit for bit, f64 and double-double.
///
/// Verifies: NUM-033, NUM-030
#[test]
fn step_sizes_are_recomputed_from_the_recorded_norms() {
    let mut miss = Vec::new();
    let runs = controller_misses::<f64>("F64", &mut miss)
        + controller_misses::<DoubleDouble>("DD", &mut miss);
    check("ODE-INVARIANT-CONTROLLER-MISMATCHES", runs, &miss);
}

/// The controller check sees a wrong constant: with `fac` moved by one ulp, an HO run's
/// recomputed sizes differ (the check is not vacuous).
///
/// Verifies: NUM-033
#[test]
fn the_controller_check_detects_a_moved_step() {
    let (id, p, m, tol) = accuracy_runs("F64").into_iter().next().unwrap();
    let out = run(p, &scalar(m, tol), Trace::new(), Start::Fresh);
    let mut raw = out.trace.raw.clone();
    assert!(
        controller_differences(m, f64::from(p.t_end), &raw).is_empty(),
        "{id}"
    );
    let k = raw.len() / 2;
    raw[k].1 = f64::from_bits(raw[k].1.to_bits() + 1);
    assert!(
        !controller_differences(m, f64::from(p.t_end), &raw).is_empty(),
        "{id}"
    );
}
