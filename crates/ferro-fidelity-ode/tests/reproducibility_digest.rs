// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-033 (and NUM-006): the reproducibility digest of ferro-fidelity-ode, digest set ODE
//! (ADR-0012, Determinism; ROADMAP sub-step 10.5). Every entry point of the crate is run on one
//! fixed, deterministic set of runs; every evaluation point, every value the observer is shown and
//! every result field are hashed with SHA-256, and each digest is compared with the value
//! committed in `tests/vectors/reproducibility-digest.toml` (vectors `ODE-F64-REPRO-DIGEST` and
//! `ODE-DD-REPRO-DIGEST`, stored as the digest read as a big-endian unsigned decimal integer, so
//! that the ratchet compares it exactly and any change takes the golden-change route, TST-003),
//! and the number of named runs with `ODE-F64-REPRO-DIGEST-RUNS` and `ODE-DD-REPRO-DIGEST-RUNS`
//! (as for the sets FIXED, ORACLE and LSQ). Digest sets are frozen once pinned (NUM-006 notes): an
//! entry point or run added later gets a new set with its own new vectors. So the runs are named
//! here ([`PROBLEMS`] of `tests/common/mod.rs`, [`F64_TOL_EXPONENTS`], [`DD_TOL_EXPONENTS`],
//! [`EVENT_PROBLEMS`], [`SENS_PROBLEMS`], [`RESUME_PROBLEMS`]); the parameters they share with a
//! registered row (tolerances, time tolerances, budgets, `h0`, `h_min`, `h_max`) are read from
//! that row's text in `tests/vectors/ode.toml`, whose values are themselves golden.
//!
//! **Runs**, the same in f64 and double-double, hashed in this order:
//! 1. *Sizes and constants*: `Method::order`, `Method::stages` and `Method::controller` of both
//!    methods; `workspace_len` and `workspace_len_sensitivities` (every [`Sensitivities`],
//!    `n = 1..=4`, `p = 0..=2`, and saturating at `usize::MAX`); `ACCEPT_THRESHOLD`,
//!    `DEFAULT_MAX_STEPS`, `DOP853_E3_WEIGHT`, `NO_GROWTH_AFTER_REJECT`, `UNDERFLOW_FACTOR`, the
//!    starting-step constants of `start`, `DOPRI5_ERROR_WEIGHTS` and `DOP853_E3_WEIGHTS`; the
//!    controller's `accepts`, `accepted_factor` (after an acceptance and after a rejection) and
//!    `rejected_factor` on fixed norms (zero, powers of two, `MIN_POSITIVE`, `MAX`, `+∞`, NaN).
//! 2. *Accuracy*: `integrate` with dense output on every problem of [`PROBLEMS`], both methods,
//!    `rtol = atol = 10⁻ᴺᴺ` for every `NN` of the backend's and method's accuracy rows
//!    (`ODE-<F64|DD>-<method>-<problem>-T<NN>-ERR`: 64 runs in f64, 48 in double-double), default
//!    options otherwise.
//! 3. *Events and output times*: for each of HO, HOFALL, ECOS and LOGI and each method, the event
//!    run of the row `ODE-<backend>-<method>-<problem>-EVENTS-COUNT` (its tolerance, time
//!    tolerance, event and direction filter; on HO the event twice, so that every crossing is a
//!    tie) with the 101 output times `k·t_end/100`, `k = 0..=100`, and on LOGI the same run with the
//!    event terminal; the even-roots runs of `ODE-<backend>-BEHAV-EVEN-ROOTS-*` (DOP853, without and
//!    with `h_max = 2⁻¹¹`); then, for each method at the tolerance of the HO event rows, HO with a
//!    `g` that is NaN inside a step (`t − 1/2`, NaN on `(2/5, 3/5)`), ECOS with a terminal time
//!    event `t − 5/2`, and HO backward from 10 to 0 with a level event and the output times in
//!    decreasing order.
//! 4. *Sensitivities and checkpoints*: for every problem of [`SENS_PROBLEMS`] (HO with
//!    `StmAndParams`, the others with `Stm`), each method, `integrate_sensitivities` with the
//!    sensitivities excluded from the norm and then included, at the tolerance of the backend's
//!    sensitivity rows for that method (`ODE-<backend>-<method>-HO-PHI-ERR`), with dense output, the 11 output times `k·t_end/10` and, on HO, a level
//!    event. After the excluded run of LOGI and BRUSSEL, the same run with its accepted steps frozen
//!    (`Stepping::Frozen`, no dense output); after the excluded run of each problem of
//!    [`RESUME_PROBLEMS`], that run restarted from the checkpoint of accepted step
//!    [`RESUME_AFTER`] with `resume` (without sensitivities, `f` cut to its first `n` values) and
//!    with `resume_sensitivities`, with the same events and output times. Last, HO in
//!    [`FIXED_STEPS`] fixed steps (`Stepping::Fixed`) with dense output, each method.
//! 5. *Behaviour*, with the parameters of the rows `ODE-<backend>-BEHAV-*` and `ODE-BEHAV-*`: the
//!    step budget and the rejection limit on HO; for each method, step-size underflow on `y′ = y²`
//!    without and with `h_min`; for each method, NaN, `+∞`, `−∞` and a failure of `f` on `y′ = −y`
//!    for `t > 1/2`, and HO with sensitivities and a Jacobian failing for `t > 1/2`; negative and
//!    NaN tolerances; `t_end = t₀`; for each method HO in [`FIXED_STEPS`] fixed steps from the
//!    negated largest finite value to the largest (a span that overflows, `SpanOverflow`); then
//!    for each method the last step an ulp long (`h0 = h_max = 0.1` on `[0, 1]`), LOGI backward
//!    from 10 to 0, `h0` above `h_max = 1/4` on HO, and per-component tolerances on LIN3. Every run's termination is asserted, every
//!    [`Termination`] occurs, and both crossing directions occur (tallies kept beside the hash).
//!
//! **Bytes hashed** per run, in order: the run's name (UTF-8); every evaluation of `f` (a tag
//! `1`, `t` and `y`) and of the Jacobian (a tag `2`, `t` and `y`), in order, then their counts;
//! everything the observer was shown, in order: per accepted step (tag `1`) `t_start`, `h`, `t`,
//! `y`, `Φ`/`S`, `f`, the error norm, every field of the checkpoint (`t`, `h_next`, the three
//! counters, `h_last`, `error_norm_last`) and, when the interpolant is built, its length, its ends,
//! its values at `θ = 1/4, 1/2, 3/4` (`eval_theta`), at the middle of the step and at both ends
//! (`eval`); per rejected step (tag `2`) `t`, `h` and the norm; per evaluation of `g` (tag `5`) the
//! index, `t`, `y` and the value; per event (tag `3`) the index, `t`, `y`, `Φ`/`S`, the direction
//! as a stable code and the terminal flag; per output time (tag `4`) the index, `t`, `y`, `Φ`/`S`;
//! then the result (`t`, the three counters, `h_last`, `error_norm_last`, the termination as a
//! stable code) and the final `y` and `Φ`/`S`. Every real is hashed as its leading and trailing
//! binary64 words (for f64 the trailing word is `+0`), every `usize` as a `u64` and every `u32`,
//! tag and code as a `u32`, little-endian. As in the other digest tests, every NaN word is hashed
//! as one canonical NaN and the sign of zero is kept.
//!
//! **Excluded on purpose** (open defects of the double-double backend, whose fixes must not move
//! this frozen set, as for the sets QUAD and LSQ): no run divides by or takes the reciprocal of a
//! zero double-double, and no addition or product of finite double-doubles gives a non-finite
//! result (no value near `±MAX`, issue #26). The test asserts that `f` is finite wherever it is
//! evaluated outside the NaN and `±∞` behaviour runs; before the pins were set, the double-double
//! runs were checked with the backend's reciprocal, addition and product instrumented in a scratch
//! build (not committed), which saw neither. ECOS's `cos` sees `|t| ≤ 10`, far below the
//! arguments of issue #28.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "test file: a failed unwrap or an unknown termination is a test failure"
)]

mod common;

use common::{G, PROBLEMS, Problem, identity_sens, number_after, problem, q, quantity, root};
use ferro_fidelity_ode::{
    ACCEPT_THRESHOLD, AcceptedStep, Checkpoint, DEFAULT_MAX_STEPS, DOP853_E3_WEIGHT,
    DOP853_E3_WEIGHTS, DOPRI5_ERROR_WEIGHTS, Direction, DoubleDouble, EventReport, EventSpec,
    Jacobian, Method, NO_GROWTH_AFTER_REJECT, OdeResult, Options, Real, RhsStatus, Sensitivities,
    SensitivityNorm, StepObserver, Stepping, System, Termination, Tol, Tolerance, UNDERFLOW_FACTOR,
    integrate, integrate_sensitivities, resume, resume_sensitivities, start, workspace_len,
    workspace_len_sensitivities,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

// --- the frozen run lists -------------------------------------------------------------------------

/// The tolerance exponents `NN` of the f64 accuracy rows (`-TNN-ERR`), DOPRI5 then DOP853. Frozen
/// once pinned.
const F64_TOL_EXPONENTS: [&[u32]; 2] = [&[4, 6, 8, 10], &[6, 8, 10, 12]];
/// The tolerance exponents of the double-double accuracy rows, DOPRI5 then DOP853. Frozen once
/// pinned.
const DD_TOL_EXPONENTS: [&[u32]; 2] = [&[8, 10], &[12, 16, 20, 24]];
/// The event runs of the rows `-EVENTS-COUNT`. Frozen once pinned.
const EVENT_PROBLEMS: [&str; 4] = ["HO", "HOFALL", "ECOS", "LOGI"];
/// The problems of the sensitivity runs (those with a written Jacobian). Frozen once pinned.
const SENS_PROBLEMS: [&str; 6] = ["HO", "LIN3", "SQR", "ECOS", "LOGI", "BRUSSEL"];
/// The sensitivity runs restarted from a checkpoint. Frozen once pinned.
const RESUME_PROBLEMS: [&str; 3] = ["HO", "LIN3", "LOGI"];
/// The accepted step after which a run is restarted.
const RESUME_AFTER: u32 = 3;
/// The steps of the fixed-step run.
const FIXED_STEPS: u32 = 16;
/// The output times of the event runs are `k·t_end/OUTPUT_DIVISIONS`, `k = 0..=OUTPUT_DIVISIONS`.
const OUTPUT_DIVISIONS: i32 = 100;
/// The same for the sensitivity runs.
const SENS_OUTPUT_DIVISIONS: i32 = 10;

// --- hashing --------------------------------------------------------------------------------------

/// Bytes of one stream (the evaluations of a system, or what an observer was shown).
#[derive(Default)]
struct Log {
    bytes: Vec<u8>,
    words: u64,
}

impl Log {
    fn real<R: Real>(&mut self, x: R) {
        let (hi, lo) = x.to_parts();
        for w in [hi, lo] {
            let bits = if w.is_nan() {
                f64::NAN.to_bits()
            } else {
                w.to_bits()
            };
            self.bytes.extend_from_slice(&bits.to_le_bytes());
            self.words += 1;
        }
    }

    fn reals<R: Real>(&mut self, xs: &[R]) {
        for &x in xs {
            self.real(x);
        }
    }

    fn u32(&mut self, n: u32) {
        self.bytes.extend_from_slice(&n.to_le_bytes());
        self.words += 1;
    }

    fn size(&mut self, n: usize) {
        self.bytes
            .extend_from_slice(&u64::try_from(n).unwrap().to_le_bytes());
        self.words += 1;
    }

    fn flag(&mut self, b: bool) {
        self.u32(u32::from(b));
    }

    fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}

/// The digest of a backend, with its run count and the tallies kept beside it.
struct Hasher {
    sha: Sha256,
    runs: u64,
    words: u64,
    terminations: BTreeSet<u32>,
    directions: BTreeSet<u32>,
}

impl Hasher {
    fn name(&mut self, name: &str) {
        self.runs += 1;
        self.sha.update(name.as_bytes());
    }

    fn log(&mut self, log: &Log) {
        self.sha.update(&log.bytes);
        self.words += log.words;
    }

    fn result<R: Real>(&mut self, r: &OdeResult<R>, y: &[R], sens: &[R]) {
        let code = termination_code(r.termination);
        self.terminations.insert(code);
        let mut l = Log::default();
        l.real(r.t);
        l.u32(r.steps_accepted);
        l.u32(r.steps_rejected);
        l.u32(r.rhs_evaluations);
        l.real(r.h_last);
        l.real(r.error_norm_last);
        l.u32(code);
        l.reals(y);
        l.reals(sens);
        self.log(&l);
    }
}

/// The stable code of a termination (frozen with the pins).
fn termination_code(t: Termination) -> u32 {
    match t {
        Termination::Reached => 1,
        Termination::TerminalEvent => 2,
        Termination::StepBudget => 3,
        Termination::RejectionLimit => 4,
        Termination::StepSizeUnderflow => 5,
        Termination::RhsFailed => 6,
        Termination::NanEncountered => 7,
        Termination::NonFiniteValue => 8,
        Termination::InvalidInput => 9,
        Termination::SpanOverflow => 10,
        other => panic!("termination {other:?} has no digest code: a new digest set is needed"),
    }
}

/// The number of termination codes of [`termination_code`].
const TERMINATIONS: u32 = 10;

/// The stable code of a direction (frozen with the pins).
fn direction_code(d: Direction) -> u32 {
    match d {
        Direction::Rising => 1,
        Direction::Falling => 2,
        Direction::Both => 3,
    }
}

fn sens_code(s: Sensitivities) -> u32 {
    match s {
        Sensitivities::None => 0,
        Sensitivities::Stm => 1,
        Sensitivities::StmAndParams => 2,
    }
}

// --- the systems ----------------------------------------------------------------------------------

/// What `f` does on `y′ = −y` for `t > 1/2`.
#[derive(Clone, Copy)]
enum Bad {
    Nan,
    PosInf,
    NegInf,
    Fail,
}

#[derive(Clone, Copy)]
enum Kind {
    /// A registered problem of `tests/common/mod.rs`.
    Problem(Problem),
    /// `y′ = −y`, with `f` going bad for `t > 1/2`.
    Decay(Bad),
    /// `y′ = y²` (singular at `t = 1` from `y(0) = 1`).
    Square,
}

/// A system that logs every evaluation of `f` and of the Jacobian.
struct DSys {
    kind: Kind,
    jac_fails: bool,
    log: Log,
    evals: u32,
    jac_evals: u32,
}

impl DSys {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            jac_fails: false,
            log: Log::default(),
            evals: 0,
            jac_evals: 0,
        }
    }

    fn problem(pid: &str) -> Self {
        Self::new(Kind::Problem(problem(pid)))
    }
}

impl<R: Real> System<R> for DSys {
    fn dim(&self) -> usize {
        match self.kind {
            Kind::Problem(p) => p.n,
            _ => 1,
        }
    }

    fn rhs(&mut self, t: R, y: &[R], dy: &mut [R]) -> RhsStatus {
        self.evals += 1;
        self.log.u32(1);
        self.log.real(t);
        self.log.reals(y);
        match self.kind {
            Kind::Problem(p) => p.rhs(t, y, dy),
            Kind::Square => dy[0] = y[0] * y[0],
            Kind::Decay(bad) => {
                if t > R::HALF {
                    dy[0] = match bad {
                        Bad::Nan => R::from_f64(f64::NAN),
                        Bad::PosInf => R::from_f64(f64::INFINITY),
                        Bad::NegInf => R::from_f64(f64::NEG_INFINITY),
                        Bad::Fail => return RhsStatus::Failed,
                    };
                    return RhsStatus::Ok;
                }
                dy[0] = -y[0];
            }
        }
        // Outside the NaN and ±∞ behaviour runs f is finite wherever it is evaluated (the inputs
        // stay clear of the open defects of the double-double backend, issue #26).
        assert!(
            dy.iter().all(|v| Real::is_finite(*v)),
            "f not finite at t = {t:?}, y = {y:?}"
        );
        RhsStatus::Ok
    }
}

impl<R: Real> Jacobian<R> for DSys {
    fn n_params(&self) -> usize {
        match self.kind {
            Kind::Problem(p) => p.n_params(),
            _ => 0,
        }
    }

    fn jac(&mut self, t: R, y: &[R], dfdy: &mut [R], dfdp: &mut [R]) -> RhsStatus {
        self.jac_evals += 1;
        self.log.u32(2);
        self.log.real(t);
        self.log.reals(y);
        if self.jac_fails && t > R::HALF {
            return RhsStatus::Failed;
        }
        match self.kind {
            Kind::Problem(p) => {
                p.jac(t, y, dfdy);
                p.dfdp(y, dfdp);
            }
            Kind::Square => dfdy[0] = R::TWO * y[0],
            Kind::Decay(_) => dfdy[0] = -R::ONE,
        }
        RhsStatus::Ok
    }
}

// --- the observer ---------------------------------------------------------------------------------

/// The state an accepted step's checkpoint is resumed from.
#[derive(Clone)]
struct Saved<R> {
    cp: Checkpoint<R>,
    y: Vec<R>,
    sens: Vec<R>,
    f: Vec<R>,
}

/// An observer that logs everything it is shown and evaluates every interpolant.
struct DObs<R> {
    log: Log,
    events: Vec<(G, EventSpec<R>)>,
    times: Vec<R>,
    keep: Option<u32>,
    saved: Option<Saved<R>>,
    sizes: Vec<f64>,
    directions: BTreeSet<u32>,
}

impl<R: Real> DObs<R> {
    fn new() -> Self {
        Self {
            log: Log::default(),
            events: Vec::new(),
            times: Vec::new(),
            keep: None,
            saved: None,
            sizes: Vec::new(),
            directions: BTreeSet::new(),
        }
    }

    fn with_events(mut self, events: Vec<(G, EventSpec<R>)>) -> Self {
        self.events = events;
        self
    }

    fn with_times(mut self, times: Vec<R>) -> Self {
        self.times = times;
        self
    }
}

impl<R: Real> StepObserver<R> for DObs<R> {
    fn accepted(&mut self, s: &AcceptedStep<'_, R>) {
        let l = &mut self.log;
        l.u32(1);
        l.real(s.t_start);
        l.real(s.h);
        l.real(s.t);
        l.reals(s.y);
        l.reals(s.sens);
        l.reals(s.f);
        l.real(s.error_norm);
        let cp = s.checkpoint;
        l.real(cp.t);
        l.real(cp.h_next);
        l.u32(cp.steps_accepted);
        l.u32(cp.steps_rejected);
        l.u32(cp.rhs_evaluations);
        l.real(cp.h_last);
        l.real(cp.error_norm_last);
        if let Some(ip) = s.dense {
            l.u32(1);
            l.size(ip.len());
            l.real(ip.t_start());
            l.real(ip.t_end());
            let mut out = vec![R::ZERO; ip.len()];
            for (a, b) in [(1, 4), (1, 2), (3, 4)] {
                ip.eval_theta(R::from_i32(a) / R::from_i32(b), &mut out);
                l.reals(&out);
            }
            for t in [s.t_start + s.h * R::HALF, ip.t_start(), ip.t_end()] {
                ip.eval(t, &mut out);
                l.reals(&out);
            }
        } else {
            l.u32(0);
        }
        self.sizes.push(s.h.to_f64());
        if self.keep == Some(cp.steps_accepted) {
            self.saved = Some(Saved {
                cp,
                y: s.y.to_vec(),
                sens: s.sens.to_vec(),
                f: s.f.to_vec(),
            });
        }
    }

    fn rejected(&mut self, t: R, h: R, error_norm: f64) {
        self.log.u32(2);
        self.log.real(t);
        self.log.real(h);
        self.log.real(error_norm);
    }

    fn event_count(&self) -> usize {
        self.events.len()
    }

    fn event_spec(&self, index: usize) -> EventSpec<R> {
        self.events[index].1
    }

    fn g(&mut self, index: usize, t: R, y: &[R]) -> R {
        let v = self.events[index].0.at(t, y);
        self.log.u32(5);
        self.log.size(index);
        self.log.real(t);
        self.log.reals(y);
        self.log.real(v);
        v
    }

    fn event(&mut self, r: &EventReport<'_, R>) {
        self.log.u32(3);
        self.log.size(r.index);
        self.log.real(r.t);
        self.log.reals(r.y);
        self.log.reals(r.sens);
        self.directions.insert(direction_code(r.direction));
        self.log.u32(direction_code(r.direction));
        self.log.flag(r.terminal);
    }

    fn output_times(&self) -> &[R] {
        &self.times
    }

    fn output(&mut self, index: usize, t: R, y: &[R], sens: &[R]) {
        self.log.u32(4);
        self.log.size(index);
        self.log.real(t);
        self.log.reals(y);
        self.log.reals(sens);
    }
}

// --- running and hashing one run -----------------------------------------------------------------

/// How a run starts.
enum Entry<R> {
    /// `integrate`.
    Plain,
    /// `integrate_sensitivities` from these `Φ(t₀)`, `S(t₀)`.
    Sens(Vec<R>),
    /// `resume` from a checkpoint.
    Resume(Saved<R>),
    /// `resume_sensitivities` from a checkpoint.
    ResumeSens(Saved<R>),
}

/// Run one entry point, hash the run under `name` and return its result.
fn run<R: Real>(
    h: &mut Hasher,
    name: &str,
    sys: &mut DSys,
    t0: R,
    y0: &[R],
    t_end: R,
    opts: &Options<'_, R>,
    obs: &mut DObs<R>,
    entry: Entry<R>,
) -> OdeResult<R> {
    let n = System::<R>::dim(sys);
    let p = Jacobian::<R>::n_params(sys);
    let mut ws = vec![R::ZERO; workspace_len_sensitivities(opts.method, n, opts.sensitivities, p)];
    let mut y = y0.to_vec();
    let (r, sens) = match entry {
        Entry::Plain => (
            integrate(sys, t0, &mut y, t_end, opts, &mut ws, obs),
            Vec::new(),
        ),
        Entry::Sens(mut s) => {
            let r = integrate_sensitivities(sys, t0, &mut y, &mut s, t_end, opts, &mut ws, obs);
            (r, s)
        }
        Entry::Resume(sv) => {
            y.clone_from(&sv.y);
            let r = resume(sys, &sv.cp, &mut y, &sv.f, t_end, opts, &mut ws, obs);
            (r, Vec::new())
        }
        Entry::ResumeSens(sv) => {
            y.clone_from(&sv.y);
            let mut s = sv.sens.clone();
            let r = resume_sensitivities(
                sys, &sv.cp, &mut y, &mut s, &sv.f, t_end, opts, &mut ws, obs,
            );
            (r, s)
        }
    };
    h.name(name);
    let eval_log = sys.log.take();
    h.log(&eval_log);
    let mut counts = Log::default();
    counts.u32(sys.evals);
    counts.u32(sys.jac_evals);
    h.log(&counts);
    h.directions.append(&mut obs.directions);
    let obs_log = obs.log.take();
    h.log(&obs_log);
    h.result(&r, &y, &sens);
    r
}

fn name(m: Method) -> &'static str {
    match m {
        Method::Dopri5 => "DOPRI5",
        Method::Dop853 => "DOP853",
    }
}

fn scalar_tol<'a, R: Real>(m: Method, tol: R) -> Options<'a, R> {
    Options::new(m, Tolerance::scalar(tol, tol))
}

/// `rtol = atol = <x>` of a row's text.
fn row_tol<R: Real>(id: &str) -> R {
    R::from_f64(number_after(&quantity(id), "rtol = atol = "))
}

/// `k·t_end/divisions` for `k = 0..=divisions`, in the order of integration from `t0 = 0` (or
/// reversed for a backward run from `t_end` to 0).
fn grid<R: Real>(t_end: i32, divisions: i32, backward: bool) -> Vec<R> {
    let mut v: Vec<R> = (0..=divisions)
        .map(|k| R::from_i32(k * t_end) / R::from_i32(divisions))
        .collect();
    if backward {
        v.reverse();
    }
    v
}

fn spec<R: Real>(direction: Direction, terminal: bool, time_tol: Option<f64>) -> EventSpec<R> {
    EventSpec {
        direction,
        terminal,
        time_tol: time_tol.map(R::from_f64),
    }
}

// --- the sections ---------------------------------------------------------------------------------

/// Section 1: sizes and constants.
fn sizes<R: Real>(h: &mut Hasher) {
    h.name("SIZES");
    let mut l = Log::default();
    for m in Method::ALL {
        l.u32(m.order());
        l.size(m.stages());
        let c = m.controller();
        for v in [c.fac, c.facmin, c.facmax, c.alpha] {
            l.real(v);
        }
        for n in 1..=4 {
            l.size(workspace_len(m, n));
            for s in [
                Sensitivities::None,
                Sensitivities::Stm,
                Sensitivities::StmAndParams,
            ] {
                l.u32(sens_code(s));
                for p in 0..=2 {
                    l.size(workspace_len_sensitivities(m, n, s, p));
                }
            }
        }
        l.size(workspace_len(m, usize::MAX));
        l.size(workspace_len_sensitivities(
            m,
            usize::MAX,
            Sensitivities::Stm,
            0,
        ));
        for err in [
            0.0,
            f64::MIN_POSITIVE,
            0.25,
            0.5,
            1.0,
            2.0,
            8.0,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ] {
            l.flag(c.accepts(err));
            l.real(c.accepted_factor(err, false));
            l.real(c.accepted_factor(err, true));
            l.real(c.rejected_factor(err));
        }
    }
    l.u32(DEFAULT_MAX_STEPS);
    for v in [
        ACCEPT_THRESHOLD,
        DOP853_E3_WEIGHT,
        NO_GROWTH_AFTER_REJECT,
        UNDERFLOW_FACTOR,
        start::H0_FRACTION,
        start::D_THRESHOLD,
        start::H0_SMALL,
        start::H1_FRACTION,
        start::D_ZERO,
        start::H1_FLOOR,
        start::H1_FALLBACK,
        start::GROWTH,
    ] {
        l.real(v);
    }
    for &(j, hi, lo) in DOPRI5_ERROR_WEIGHTS.iter().chain(&DOP853_E3_WEIGHTS) {
        l.size(j);
        l.real(R::from_parts(hi, lo));
    }
    h.log(&l);
}

/// Section 2: every accuracy run of the backend, with dense output.
fn accuracy<R: Real>(h: &mut Hasher, backend: &str, exponents: [&[u32]; 2]) {
    for p in PROBLEMS {
        for (m, list) in Method::ALL.into_iter().zip(exponents) {
            for &e in list {
                let id = format!("ODE-{backend}-{}-{}-T{e:02}-ERR", name(m), p.pid);
                // The run is a registered one (a missing row fails, it is not skipped).
                p.check_span(&id);
                let tol = R::from_f64(format!("1e-{e}").parse().unwrap());
                let mut opts = scalar_tol(m, tol);
                opts.dense = true;
                let mut sys = DSys::new(Kind::Problem(p));
                let mut obs = DObs::new();
                let r = run(
                    h,
                    &format!("ACC/{id}"),
                    &mut sys,
                    R::ZERO,
                    &p.y0(),
                    R::from_i32(p.t_end),
                    &opts,
                    &mut obs,
                    Entry::Plain,
                );
                assert_eq!(r.termination, Termination::Reached, "{id}");
            }
        }
    }
}

/// The event and the problem of an event run of the vector file.
fn event_of(pid: &str) -> (G, Direction, &'static str) {
    match pid {
        "HO" => (G::Level(0.0), Direction::Both, "HO"),
        "HOFALL" => (G::Level(0.0), Direction::Falling, "HO"),
        "ECOS" => (G::Level(2.0), Direction::Both, "ECOS"),
        "LOGI" => (G::Level(q(3, 4)), Direction::Rising, "LOGI"),
        other => panic!("no event problem {other}"),
    }
}

/// Section 3: events and output times.
fn events<R: Real>(h: &mut Hasher, backend: &str) {
    for pid in EVENT_PROBLEMS {
        for m in Method::ALL {
            let id = format!("ODE-{backend}-{}-{pid}-EVENTS-COUNT", name(m));
            let qt = quantity(&id);
            let (g, direction, problem_id) = event_of(pid);
            assert!(
                qt.contains(&format!("{} on {problem_id},", name(m))),
                "{id}"
            );
            let time_tol = number_after(&qt, "time tolerance ");
            let p = problem(problem_id);
            let opts = scalar_tol(m, row_tol::<R>(&id));
            for terminal in [false, true] {
                if terminal && pid != "LOGI" {
                    continue;
                }
                let mut evs = vec![(g, spec(direction, terminal, Some(time_tol)))];
                if pid == "HO" {
                    // Ties: the same event twice.
                    evs.push(evs[0]);
                }
                let mut obs =
                    DObs::new()
                        .with_events(evs)
                        .with_times(grid(p.t_end, OUTPUT_DIVISIONS, false));
                let r = run(
                    h,
                    &format!("EV/{id}/terminal {terminal}"),
                    &mut DSys::new(Kind::Problem(p)),
                    R::ZERO,
                    &p.y0(),
                    R::from_i32(p.t_end),
                    &opts,
                    &mut obs,
                    Entry::Plain,
                );
                let want = if terminal {
                    Termination::TerminalEvent
                } else {
                    Termination::Reached
                };
                assert_eq!(r.termination, want, "{id}");
            }
        }
    }
    let ho = problem("HO");
    // The even-roots runs: c = 1001/1000, d = 2^-10, DOP853, without and with h_max = 2^-11.
    for kind in ["ONE-STEP", "HMAX"] {
        let id = format!("ODE-{backend}-BEHAV-EVEN-ROOTS-{kind}-EVENTS");
        let base = format!("ODE-{backend}-BEHAV-EVEN-ROOTS-ONE-STEP-EVENTS");
        let qb = quantity(&base);
        assert!(qb.contains("HO, DOP853") && qb.contains("c = 1001/1000"));
        let mut opts = scalar_tol(Method::Dop853, row_tol::<R>(&base));
        if kind == "HMAX" {
            assert!(quantity(&id).contains("h_max = 2^-11"));
            opts.h_max = Some(2.0_f64.powi(-11));
        }
        let g = G::EvenRoots {
            num: 1001, // lint: allow-literal(c = 1001/1000 of the row's text)
            den: 1000,
            d: 2.0_f64.powi(-10),
        };
        let mut obs = DObs::new().with_events(vec![(g, spec(Direction::Both, false, None))]);
        let r = run(
            h,
            &format!("EV/{id}"),
            &mut DSys::new(Kind::Problem(ho)),
            R::ZERO,
            &ho.y0(),
            R::from_i32(ho.t_end),
            &opts,
            &mut obs,
            Entry::Plain,
        );
        assert_eq!(r.termination, Termination::Reached, "{id}");
    }
    let tol = row_tol::<R>(&format!("ODE-{backend}-DOPRI5-HO-EVENTS-COUNT"));
    for m in Method::ALL {
        let opts = scalar_tol(m, tol);
        // g = t − 1/2, NaN on (2/5, 3/5): reported at the middle of the last bracket with signs.
        let g = G::TimeNanOn {
            c: 0.5,
            lo: q(2, 5),
            hi: q(3, 5),
        };
        let mut obs = DObs::new().with_events(vec![(g, spec(Direction::Both, false, None))]);
        let r = run(
            h,
            &format!("EV/NAN-G/{}", name(m)),
            &mut DSys::new(Kind::Problem(ho)),
            R::ZERO,
            &ho.y0(),
            R::from_i32(ho.t_end),
            &opts,
            &mut obs,
            Entry::Plain,
        );
        assert_eq!(r.termination, Termination::Reached);
        // A terminal time event t − 5/2 on ECOS.
        let ecos = problem("ECOS");
        let mut obs =
            DObs::new().with_events(vec![(G::Time(q(5, 2)), spec(Direction::Both, true, None))]);
        let r = run(
            h,
            &format!("EV/ECOS-TIME-TERMINAL/{}", name(m)),
            &mut DSys::new(Kind::Problem(ecos)),
            R::ZERO,
            &ecos.y0(),
            R::from_i32(ecos.t_end),
            &opts,
            &mut obs,
            Entry::Plain,
        );
        assert_eq!(r.termination, Termination::TerminalEvent);
        // HO backward from 10 to 0 with a level event and decreasing output times.
        let mut obs = DObs::new()
            .with_events(vec![(G::Level(0.0), spec(Direction::Both, false, None))])
            .with_times(grid(ho.t_end, OUTPUT_DIVISIONS, true));
        let r = run(
            h,
            &format!("EV/HO-BACKWARD/{}", name(m)),
            &mut DSys::new(Kind::Problem(ho)),
            R::from_i32(ho.t_end),
            &ho.y0(),
            R::ZERO,
            &opts,
            &mut obs,
            Entry::Plain,
        );
        assert_eq!(r.termination, Termination::Reached);
    }
}

/// The sensitivity tolerance of the backend's rows for method `m`
/// (`ODE-<backend>-<method>-HO-PHI-ERR`).
fn sens_tol<R: Real>(backend: &str, m: Method) -> R {
    let id = format!("ODE-{backend}-{}-HO-PHI-ERR", name(m));
    let label = if backend == "DD" {
        "double-double"
    } else {
        "f64"
    };
    let q = quantity(&id);
    assert!(
        q.starts_with(&format!("{}, {label}, rtol = atol = ", name(m))),
        "{id} does not name {} and {label}: `{q}`",
        name(m)
    );
    row_tol(&id)
}

/// Section 4: sensitivities, frozen and fixed steps, checkpoints.
fn sensitivities<R: Real>(h: &mut Hasher, backend: &str) {
    for pid in SENS_PROBLEMS {
        let p = problem(pid);
        let kind = if p.n_params() > 0 {
            Sensitivities::StmAndParams
        } else {
            Sensitivities::Stm
        };
        let np = if kind == Sensitivities::StmAndParams {
            p.n_params()
        } else {
            0
        };
        for m in Method::ALL {
            let tol = sens_tol::<R>(backend, m);
            for norm in [SensitivityNorm::Excluded, SensitivityNorm::Included] {
                let mut opts = scalar_tol(m, tol);
                opts.dense = true;
                opts.sensitivities = kind;
                opts.sensitivity_norm = norm;
                let events = if pid == "HO" {
                    vec![(G::Level(0.0), spec(Direction::Both, false, None))]
                } else {
                    Vec::new()
                };
                let mut obs = DObs::new().with_events(events.clone()).with_times(grid(
                    p.t_end,
                    SENS_OUTPUT_DIVISIONS,
                    false,
                ));
                let excluded = norm == SensitivityNorm::Excluded;
                if excluded && RESUME_PROBLEMS.contains(&pid) {
                    obs.keep = Some(RESUME_AFTER);
                }
                let base = format!("SENS/{backend}/{}/{pid}/{norm:?}", name(m));
                let r = run(
                    h,
                    &base,
                    &mut DSys::new(Kind::Problem(p)),
                    R::ZERO,
                    &p.y0(),
                    R::from_i32(p.t_end),
                    &opts,
                    &mut obs,
                    Entry::Sens(identity_sens(p.n, np)),
                );
                assert_eq!(r.termination, Termination::Reached, "{base}");
                if !excluded {
                    continue;
                }
                if pid == "LOGI" || pid == "BRUSSEL" {
                    let sizes = obs.sizes.clone();
                    let mut fo = opts;
                    fo.dense = false;
                    fo.stepping = Stepping::Frozen(&sizes);
                    let r = run(
                        h,
                        &format!("{base}/FROZEN"),
                        &mut DSys::new(Kind::Problem(p)),
                        R::ZERO,
                        &p.y0(),
                        R::from_i32(p.t_end),
                        &fo,
                        &mut DObs::new(),
                        Entry::Sens(identity_sens(p.n, np)),
                    );
                    assert_eq!(r.termination, Termination::Reached, "{base} frozen");
                }
                if let Some(saved) = obs.saved.clone() {
                    // Restart after accepted step RESUME_AFTER, with and without Φ and S.
                    let mut ro = opts;
                    ro.sensitivities = Sensitivities::None;
                    let mut plain = saved.clone();
                    plain.sens = Vec::new();
                    plain.f.truncate(p.n);
                    // The derivative of y alone at the checkpoint: the first n values of f.
                    let mut o1 = DObs::new().with_events(events.clone()).with_times(grid(
                        p.t_end,
                        SENS_OUTPUT_DIVISIONS,
                        false,
                    ));
                    let r = run(
                        h,
                        &format!("{base}/RESUME"),
                        &mut DSys::new(Kind::Problem(p)),
                        saved.cp.t,
                        &saved.y,
                        R::from_i32(p.t_end),
                        &ro,
                        &mut o1,
                        Entry::Resume(plain),
                    );
                    assert_eq!(r.termination, Termination::Reached, "{base} resumed");
                    let mut o2 = DObs::new().with_events(events.clone()).with_times(grid(
                        p.t_end,
                        SENS_OUTPUT_DIVISIONS,
                        false,
                    ));
                    let r = run(
                        h,
                        &format!("{base}/RESUME-SENS"),
                        &mut DSys::new(Kind::Problem(p)),
                        saved.cp.t,
                        &saved.y,
                        R::from_i32(p.t_end),
                        &opts,
                        &mut o2,
                        Entry::ResumeSens(saved.clone()),
                    );
                    assert_eq!(r.termination, Termination::Reached, "{base} resumed");
                }
            }
        }
    }
    let ho = problem("HO");
    for m in Method::ALL {
        let mut opts = scalar_tol(m, sens_tol::<R>(backend, m));
        opts.stepping = Stepping::Fixed(FIXED_STEPS);
        opts.dense = true;
        let r = run(
            h,
            &format!("FIXED/{}", name(m)),
            &mut DSys::new(Kind::Problem(ho)),
            R::ZERO,
            &ho.y0(),
            R::from_i32(ho.t_end),
            &opts,
            &mut DObs::new(),
            Entry::Plain,
        );
        assert_eq!(r.steps_accepted, FIXED_STEPS);
    }
}

/// The method a row's text names.
fn method_in(q: &str) -> Method {
    if q.contains(", DOP853,") {
        Method::Dop853
    } else {
        assert!(q.contains(", DOPRI5,"), "no method in `{q}`");
        Method::Dopri5
    }
}

/// A run of `integrate` with an observer that logs only steps, ending with `want`.
fn plain<R: Real>(
    h: &mut Hasher,
    name: &str,
    kind: Kind,
    t0: R,
    y0: &[R],
    t_end: R,
    opts: &Options<'_, R>,
    want: Termination,
) {
    let r = run(
        h,
        name,
        &mut DSys::new(kind),
        t0,
        y0,
        t_end,
        opts,
        &mut DObs::new(),
        Entry::Plain,
    );
    assert_eq!(r.termination, want, "{name}");
}

/// Section 5: behaviour.
fn behaviour<R: Real>(h: &mut Hasher, backend: &str) {
    let ho = problem("HO");
    let ho_end = R::from_i32(ho.t_end);
    let id = |s: &str| format!("ODE-{backend}-BEHAV-{s}");
    let i = id("BUDGET-MISMATCHES");
    let qt = quantity(&i);
    let mut o = scalar_tol(method_in(&qt), row_tol::<R>(&i));
    o.max_steps = Some(
        format!("{}", number_after(&qt, "max_steps = "))
            .parse()
            .unwrap(),
    );
    plain(
        h,
        &i,
        Kind::Problem(ho),
        R::ZERO,
        &ho.y0(),
        ho_end,
        &o,
        Termination::StepBudget,
    );

    let i = id("REJECTION-LIMIT-MISMATCHES");
    let qt = quantity(&i);
    let big_h0 = number_after(&qt, "h0 = ");
    let mut o = scalar_tol(method_in(&qt), row_tol::<R>(&i));
    o.h0 = Some(big_h0);
    o.max_consecutive_rejections = Some(
        format!("{}", number_after(&qt, "max_consecutive_rejections = "))
            .parse()
            .unwrap(),
    );
    plain(
        h,
        &i,
        Kind::Problem(ho),
        R::ZERO,
        &ho.y0(),
        ho_end,
        &o,
        Termination::RejectionLimit,
    );

    let i = id("UNDERFLOW-MISMATCHES");
    let tol = row_tol::<R>(&i);
    let h_min = number_after(&quantity("ODE-BEHAV-HMIN-MISMATCHES"), "h_min = ");
    for m in Method::ALL {
        let o = scalar_tol(m, tol);
        plain(
            h,
            &format!("{i}/{}", name(m)),
            Kind::Square,
            R::ZERO,
            &[R::ONE],
            R::TWO,
            &o,
            Termination::StepSizeUnderflow,
        );
        let mut o = scalar_tol(m, tol);
        o.h_min = Some(h_min);
        plain(
            h,
            &format!("ODE-BEHAV-HMIN/{}", name(m)),
            Kind::Square,
            R::ZERO,
            &[R::ONE],
            R::TWO,
            &o,
            Termination::StepSizeUnderflow,
        );
    }

    let tol = row_tol::<R>(&id("NAN-MISMATCHES"));
    for m in Method::ALL {
        let o = scalar_tol(m, tol);
        for (tag, bad, want) in [
            ("NAN", Bad::Nan, Termination::NanEncountered),
            ("POSINF", Bad::PosInf, Termination::NonFiniteValue),
            ("NEGINF", Bad::NegInf, Termination::NonFiniteValue),
            ("FAIL", Bad::Fail, Termination::RhsFailed),
        ] {
            plain(
                h,
                &format!("DECAY-{tag}/{}", name(m)),
                Kind::Decay(bad),
                R::ZERO,
                &[R::ONE],
                R::ONE,
                &o,
                want,
            );
        }
        // A failing Jacobian (HO with Φ and S, jac failing for t > 1/2).
        let mut so = o;
        so.sensitivities = Sensitivities::StmAndParams;
        let mut sys = DSys::problem("HO");
        sys.jac_fails = true;
        let r = run(
            h,
            &format!("JAC-FAILED/{}", name(m)),
            &mut sys,
            R::ZERO,
            &ho.y0(),
            ho_end,
            &so,
            &mut DObs::new(),
            Entry::Sens(identity_sens(ho.n, ho.n_params())),
        );
        assert_eq!(r.termination, Termination::RhsFailed);
    }

    for (tag, rel) in [
        ("RTOL-NEGATIVE", true),
        ("ATOL-NEGATIVE", false),
        ("RTOL-NAN", true),
        ("ATOL-NAN", false),
    ] {
        let i = id(&format!("{tag}-MISMATCHES"));
        let qt = quantity(&i);
        let key = if rel { "rtol = " } else { "atol = " };
        let bad = R::from_f64(number_after(&qt, key));
        let base = row_tol::<R>(&i);
        let mut o = scalar_tol(method_in(&qt), base);
        if rel {
            o.tol.rel = Tol::Scalar(bad);
        } else {
            o.tol.abs = Tol::Scalar(bad);
        }
        plain(
            h,
            &i,
            Kind::Problem(ho),
            R::ZERO,
            &ho.y0(),
            ho_end,
            &o,
            Termination::InvalidInput,
        );
    }

    let i = id("EQUAL-ENDS-MISMATCHES");
    let qt = quantity(&i);
    let o = scalar_tol(method_in(&qt), row_tol::<R>(&i));
    plain(
        h,
        &i,
        Kind::Problem(ho),
        R::ZERO,
        &ho.y0(),
        R::ZERO,
        &o,
        Termination::Reached,
    );

    // A fixed step on a span wider than the largest finite value: SpanOverflow before any
    // evaluation (ADR-0012 as amended 2026-12-19).
    let big = R::from_f64(f64::MAX);
    for m in Method::ALL {
        let mut o = scalar_tol(m, row_tol::<R>(&i));
        o.stepping = Stepping::Fixed(FIXED_STEPS);
        plain(
            h,
            &format!("SPAN-OVERFLOW/{}", name(m)),
            Kind::Problem(ho),
            -big,
            &ho.y0(),
            big,
            &o,
            Termination::SpanOverflow,
        );
    }

    let logi = problem("LOGI");
    for m in Method::ALL {
        let i = id(&format!("ULP-REMAINDER-{}-MISMATCHES", name(m)));
        let qt = quantity(&i);
        let step = number_after(&qt, "h0 = h_max = ");
        let mut o = scalar_tol(m, row_tol::<R>(&i));
        o.h0 = Some(step);
        o.h_max = Some(step);
        plain(
            h,
            &i,
            Kind::Problem(ho),
            R::ZERO,
            &ho.y0(),
            R::ONE,
            &o,
            Termination::Reached,
        );

        let tol = row_tol::<R>(&id(&format!("BACKWARD-{}-MISMATCHES", name(m))));
        let o = scalar_tol(m, tol);
        plain(
            h,
            &format!("LOGI-BACKWARD/{}", name(m)),
            Kind::Problem(logi),
            R::from_i32(logi.t_end),
            &logi.y0(),
            R::ZERO,
            &o,
            Termination::Reached,
        );

        // h0 above h_max: clipped.
        let mut o = scalar_tol(m, tol);
        o.h0 = Some(big_h0);
        o.h_max = Some(q(1, 4));
        plain(
            h,
            &format!("H0-CLIPPED/{}", name(m)),
            Kind::Problem(ho),
            R::ZERO,
            &ho.y0(),
            ho_end,
            &o,
            Termination::Reached,
        );

        // Per-component tolerances on LIN3.
        let lin3 = problem("LIN3");
        let k = R::from_i32(16);
        let abs = [tol, tol * k, tol / k];
        let rel = [tol / k, tol, tol * k];
        let o = Options::new(
            m,
            Tolerance {
                abs: Tol::PerComponent(&abs),
                rel: Tol::PerComponent(&rel),
            },
        );
        plain(
            h,
            &format!("LIN3-PER-COMPONENT/{}", name(m)),
            Kind::Problem(lin3),
            R::ZERO,
            &lin3.y0(),
            R::from_i32(lin3.t_end),
            &o,
            Termination::Reached,
        );
    }
}

/// Every run of digest set ODE for backend `R`, in the order of the module documentation.
fn hash_ode_set<R: Real>(h: &mut Hasher, backend: &str, exponents: [&[u32]; 2]) {
    sizes::<R>(h);
    accuracy::<R>(h, backend, exponents);
    events::<R>(h, backend);
    sensitivities::<R>(h, backend);
    behaviour::<R>(h, backend);
}

// --- the digest -----------------------------------------------------------------------------------

/// The vector `id` of `tests/vectors/reproducibility-digest.toml`.
fn digest_vector(id: &str) -> toml::Table {
    let path = root().join("tests/vectors/reproducibility-digest.toml");
    let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    doc["vector"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_table().unwrap())
        .find(|t| t["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/reproducibility-digest.toml"))
        .clone()
}

/// The digest as a big-endian unsigned decimal integer.
fn decimal(bytes: &[u8]) -> String {
    let mut n = bytes.to_vec();
    let mut digits = Vec::new();
    while n.iter().any(|&b| b != 0) {
        let mut rem = 0_u32;
        for b in &mut n {
            let cur = rem * 256 + u32::from(*b);
            *b = u8::try_from(cur / 10).unwrap();
            rem = cur % 10;
        }
        digits.push(char::from_digit(rem, 10).unwrap());
    }
    if digits.is_empty() {
        digits.push('0');
    }
    digits.iter().rev().collect()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

/// Compute the digest of backend `R` and compare it and its run count with the vectors `id` and
/// `<id>-RUNS`.
fn check_digest<R: Real>(id: &str, backend: &str, exponents: [&[u32]; 2]) {
    let mut h = Hasher {
        sha: Sha256::new(),
        runs: 0,
        words: 0,
        terminations: BTreeSet::new(),
        directions: BTreeSet::new(),
    };
    hash_ode_set::<R>(&mut h, backend, exponents);
    let all: BTreeSet<u32> = (1..=TERMINATIONS).collect();
    assert_eq!(h.terminations, all, "{id}: not every termination occurs");
    let both: BTreeSet<u32> = [Direction::Rising, Direction::Falling]
        .into_iter()
        .map(direction_code)
        .collect();
    assert_eq!(
        h.directions, both,
        "{id}: not both crossing directions occur"
    );
    let (runs, words) = (h.runs, h.words);
    let bytes = h.sha.finalize();
    let got = decimal(&bytes);
    let expected = digest_vector(id)["value"]
        .as_str()
        .expect("digest value is a decimal string")
        .trim()
        .to_owned();
    let runs_id = format!("{id}-RUNS");
    let expected_runs = digest_vector(&runs_id)["value"]
        .as_integer()
        .expect("run count is an integer");
    println!(
        "{id}: {runs} named runs, {words} words, SHA-256 {} = {got} (expected {expected}, \
         {expected_runs} runs)",
        hex(&bytes)
    );
    assert_eq!(
        i64::try_from(runs).unwrap(),
        expected_runs,
        "{runs_id}: number of named runs changed"
    );
    assert_eq!(got, expected, "{id}: reproducibility digest changed");
}

/// The SHA-256 digest of the f64 runs of digest set ODE (every evaluation point, everything the
/// observer is shown and every result field of every entry point) equals the committed value, and
/// so does the number of named runs (regression pins, identical on every supported target).
///
/// Verifies: NUM-033, NUM-006
#[test]
fn f64_ode_runs_match_reproducibility_digest() {
    check_digest::<f64>("ODE-F64-REPRO-DIGEST", "F64", F64_TOL_EXPONENTS);
}

/// The SHA-256 digest of the double-double runs of digest set ODE equals the committed value, and
/// so does the number of named runs (regression pins, identical on every supported target).
///
/// Verifies: NUM-033, NUM-006
#[test]
fn dd_ode_runs_match_reproducibility_digest() {
    check_digest::<DoubleDouble>("ODE-DD-REPRO-DIGEST", "DD", DD_TOL_EXPONENTS);
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}
