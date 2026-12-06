// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-020 (and NUM-006): the reproducibility digest of ferro-fidelity-quad, digest set QUAD
//! (ADR-0010; ROADMAP sub-step 6.6). Every rule and integrator of the crate is run on one fixed,
//! deterministic set of cases; every point passed to `f` and every field of each result are hashed
//! with SHA-256, and each digest is compared with the value committed in
//! `tests/vectors/reproducibility-digest.toml` (vectors `QUAD-F64-REPRO-DIGEST` and
//! `QUAD-DD-REPRO-DIGEST`, stored as the digest read as a big-endian unsigned decimal integer, so
//! that the ratchet compares it exactly and any change takes the golden-change route, TST-003).
//! Digest sets are frozen once pinned (NUM-006 notes): a rule, integrator or case added later gets
//! a new set with its own new vectors.
//!
//! **Runs**, the same in f64 and double-double, hashed in this order:
//! 1. `gauss_legendre_nodes` for n = 1, 2, 5, 20, 64 and once with a buffer one short (n = 5);
//! 2. `gauss_legendre_rule` with n = 5 and 20 on the fixed-rule cases below;
//! 3. `gauss_kronrod_rule` with every pair (G7K15 to G30K61) on the same cases;
//! 4. `integrate` (plain closure; point closure where the case has one) and
//!    `integrate_with_workspace` with a 1024-segment workspace (point closure where the case has
//!    one, else plain) on every case of `tests/common/mod.rs` (`cases`: Bailey, Jeyabalan & Li
//!    2005 problems 1-14, the apsidal-type integrals, PEAK, OSC, RUNGE, GAUSS2, DISC, the cases of
//!    the GK and TS rows of `tests/vectors/quadrature.toml`) with the rows' tolerance
//!    (`rel = 10⁻¹²` in f64, `10⁻²⁸` in double-double), then the driver behaviour cases below;
//! 5. `tanh_sinh` (plain closure; point closure where the case has one) on every case, then the
//!    tanh–sinh behaviour cases below.
//!
//! **Fixed-rule cases**: RUNGE on [−1, 1] (plain), APSIDAL1 on [1, 3] (plain and point), BJL11 on
//! [0, ∞) (plain), GAUSS2 on (−∞, ∞) (plain), `eᵗ` on (−∞, 0] (plain), `e^(−d)/√d` on [0, ∞) as a
//! point closure on the distance `d` to 0, RUNGE reversed on [1, −1], equal ends [1, 1] and a NaN
//! end. **Behaviour cases** of both drivers (RUNGE with the rows' tolerance unless stated): the
//! two rays above, ends reversed (RUNGE plain, APSIDAL1 point), equal ends, a NaN lower and a NaN
//! upper end, an `f` that returns NaN and one that returns `+∞` (written out) for x > 1/2, the
//! default options (both tolerance floors), a budget of 45 evaluations; for the Gauss–Kronrod
//! driver also the pair G30K61 and a workspace of 4 segments on PEAK (capacity exhausted), for
//! tanh–sinh also a budget of 100 and a maximum level of 2. In each backend the runs end with
//! every one of the nine termination reasons, converging and non-converging; the test asserts
//! that each termination code occurs at least once per backend (a tally kept beside the hash, not
//! hashed).
//!
//! **Excluded on purpose** (open defects of the double-double backend, whose fixes must not move
//! this frozen set): no run passes a value through the double-double reciprocal or division of
//! `+0` (issue #26; the `+∞` integrand returns `+∞` itself), no end, abscissa or intermediate
//! comes near `±f64::MAX` (issue #26; the largest abscissae are tanh–sinh's outermost ray nodes,
//! about 4·10⁶² in double-double, and no integrand squares more than that), and no `sin` or `cos`
//! is evaluated at an argument above 10⁴ in magnitude (issue #28; BJL14 calls `cos` only where
//! `e^(−t)` is non-zero, t < 746 in both backends, and OSC's argument is at most 100). The test
//! enforces the first: every value of `f` is finite except in the NaN and `+∞` behaviour runs, so
//! a NaN from a division by zero would fail it.
//!
//! **Bytes hashed** per run, in order: the run's name (UTF-8); every point passed to `f`, in
//! order, as the abscissa and, for a point closure, its distances `to_a` and `to_b`; the number of
//! points (`u32`); then the result. For the nodes: the nodes and weights written, then `n`,
//! `written`, the status as a stable code (Converged 1, NotConverged 2, BufferTooShort 3,
//! OrderTooLarge 4), `unconverged`, `first_unconverged` (index + 1, 0 for none) and `max_steps`.
//! For a fixed rule: `value`, `abs_sum`, `evaluations` (and the Gauss value `G` of a Kronrod
//! pair). For a driver: `value`, `error_estimate`, `tolerance`, `last_x`, then `evaluations`,
//! `max_evals`, `subintervals`, `level` and the termination as a stable code (Converged 1,
//! EvaluationBudget 2, CapacityExhausted 3, LevelLimit 4, IntervalResolution 5, RoundoffLimited
//! 6, NanEncountered 7, NonFiniteValue 8, InvalidInput 9); after a run with a caller workspace
//! also its first `subintervals` segments (piece, origin as Whole 0, Lower 1, Upper 2, both
//! offsets, value, error estimate, difference, rounding floor). Every real is hashed as the
//! leading and trailing binary64 words (for f64 the trailing word is +0) and every integer as a
//! `u32`, little-endian. As in the other digest tests, every NaN word is hashed as one canonical
//! NaN and the sign of zero is kept. The test also checks that the number of points recorded
//! equals the evaluations reported.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap or an unknown termination is a test failure"
)]

mod common;

use common::{Case, cases, int, requested_rel};
use ferro_fidelity_quad::{
    DoubleDouble, KronrodPair, NodeReport, NodeStatus, Options, Point, QuadResult, Real, RuleSum,
    Segment, SegmentOrigin, Termination, WithDistances, gauss_kronrod_rule, gauss_legendre_nodes,
    gauss_legendre_rule, integrate, integrate_with_workspace, tanh_sinh,
};
use sha2::{Digest, Sha256};

/// The orders of `gauss_legendre_nodes`.
const NODE_ORDERS: [usize; 5] = [1, 2, 5, 20, 64];
/// The orders of `gauss_legendre_rule`.
const RULE_ORDERS: [usize; 2] = [5, 20];
/// The caller-supplied workspace of the driver runs (as the registered GK rows).
const CALLER_CAPACITY: usize = 1024; // lint: allow-literal(the 1024-segment workspace of the registered GK rows)
/// The small workspace of the capacity behaviour case.
const SMALL_CAPACITY: usize = 4;
/// The caller's budget of the budget behaviour case of both drivers.
const BUDGET: u32 = 45;
/// The second, larger tanh–sinh budget (stops a later level).
const TS_BUDGET: u32 = 100;
/// The maximum tanh–sinh level of the level-limit case (convergence is possible from level 3).
const LOW_LEVEL: u32 = 2;

/// Hashes words and integers, NaNs canonicalised.
struct Hasher {
    sha: Sha256,
    words: usize,
    /// How many driver runs ended with each termination code 1-9 (not hashed).
    terminations: [u32; 9],
}

impl Hasher {
    fn section(&mut self, name: &str) {
        self.sha.update(name.as_bytes());
    }

    fn real<R: Real>(&mut self, x: R) {
        let (hi, lo) = x.to_parts();
        for w in [hi, lo] {
            let bits = if w.is_nan() {
                f64::NAN.to_bits()
            } else {
                w.to_bits()
            };
            self.sha.update(bits.to_le_bytes());
            self.words += 1;
        }
    }

    fn count(&mut self, n: u32) {
        self.sha.update(n.to_le_bytes());
        self.words += 1;
    }

    fn size(&mut self, n: usize) {
        self.count(u32::try_from(n).unwrap());
    }
}

/// The stable code of a termination reason (frozen with the pins).
fn termination_code(t: Termination) -> u32 {
    match t {
        Termination::Converged => 1,
        Termination::EvaluationBudget => 2,
        Termination::CapacityExhausted => 3,
        Termination::LevelLimit => 4,
        Termination::IntervalResolution => 5,
        Termination::RoundoffLimited => 6,
        Termination::NanEncountered => 7,
        Termination::NonFiniteValue => 8,
        Termination::InvalidInput => 9,
        other => panic!("termination {other:?} has no digest code: a new digest set is needed"),
    }
}

/// The stable code of a node status (frozen with the pins).
fn status_code(s: NodeStatus) -> u32 {
    match s {
        NodeStatus::Converged => 1,
        NodeStatus::NotConverged => 2,
        NodeStatus::BufferTooShort => 3,
        NodeStatus::OrderTooLarge => 4,
        other => panic!("node status {other:?} has no digest code: a new digest set is needed"),
    }
}

/// The stable code of a segment origin (frozen with the pins).
fn origin_code(o: SegmentOrigin) -> u32 {
    match o {
        SegmentOrigin::Whole => 0,
        SegmentOrigin::Lower => 1,
        SegmentOrigin::Upper => 2,
    }
}

/// An integrand of the digest: a plain or a point closure.
#[derive(Clone, Copy)]
enum Func<R: 'static> {
    Plain(fn(R) -> R),
    Point(fn(&Point<R>) -> R),
}

/// One run: its name, integrand and ends, and whether `f` may return NaN or `±∞`.
#[derive(Clone, Copy)]
struct Run<R: 'static> {
    name: &'static str,
    f: Func<R>,
    a: R,
    b: R,
    non_finite: bool,
}

/// The points passed to `f` in one run (with distances for a point closure).
struct Recorder<R> {
    name: String,
    points: Vec<(R, Option<(R, R)>)>,
    non_finite: bool,
}

impl<R: Real> Recorder<R> {
    fn new(name: String, non_finite: bool) -> Self {
        Self {
            name,
            points: Vec::new(),
            non_finite,
        }
    }

    fn record(&mut self, x: R, d: Option<(R, R)>, v: R) -> R {
        assert!(
            self.non_finite || Real::is_finite(v),
            "{}: f is not finite at {x:?}: the run passes through a value outside the digest's \
             domain",
            self.name
        );
        self.points.push((x, d));
        v
    }

    /// Hash the name, the points and their count; returns the count.
    fn hash(&self, h: &mut Hasher) -> u32 {
        h.section(&self.name);
        for &(x, d) in &self.points {
            h.real(x);
            if let Some((ta, tb)) = d {
                h.real(ta);
                h.real(tb);
            }
        }
        let n = u32::try_from(self.points.len()).unwrap();
        h.count(n);
        n
    }
}

/// Call `$call` with the integrand `$g` built from `$f`, recording every point in `$rec`.
macro_rules! with_f {
    ($f:expr, $rec:expr, $g:ident => $call:expr) => {
        match $f {
            Func::Plain(p) => {
                let $g = |x| {
                    let v = p(x);
                    $rec.record(x, None, v)
                };
                $call
            }
            Func::Point(q) => {
                let $g = WithDistances(|pt: &Point<_>| {
                    let v = q(pt);
                    $rec.record(pt.x, Some((pt.to_a, pt.to_b)), v)
                });
                $call
            }
        }
    };
}

fn hash_rule<R: Real>(h: &mut Hasher, rec: &Recorder<R>, s: &RuleSum<R>) {
    let n = rec.hash(h);
    assert_eq!(
        n, s.evaluations,
        "{}: points recorded vs evaluations",
        rec.name
    );
    h.real(s.value);
    h.real(s.abs_sum);
    h.count(s.evaluations);
}

fn hash_result<R: Real>(h: &mut Hasher, rec: &Recorder<R>, r: &QuadResult<R>) {
    let n = rec.hash(h);
    assert_eq!(
        n, r.evaluations,
        "{}: points recorded vs evaluations",
        rec.name
    );
    for x in [r.value, r.error_estimate, r.tolerance, r.last_x] {
        h.real(x);
    }
    for c in [r.evaluations, r.max_evals, r.subintervals, r.level] {
        h.count(c);
    }
    let code = termination_code(r.termination);
    h.count(code);
    h.terminations[usize::try_from(code - 1).unwrap()] += 1;
}

fn hash_segments<R: Real>(h: &mut Hasher, r: &QuadResult<R>, ws: &[Segment<R>]) {
    let used = usize::try_from(r.subintervals).unwrap();
    for s in &ws[..used] {
        h.count(u32::from(s.piece()));
        h.count(origin_code(s.origin()));
        let (u0, u1) = s.offsets();
        for x in [
            u0,
            u1,
            s.value(),
            s.error_estimate(),
            s.difference(),
            s.rounding_floor(),
        ] {
            h.real(x);
        }
    }
}

fn hash_nodes<R: Real>(h: &mut Hasher, n: usize, len: usize) {
    let mut x = vec![R::ZERO; len];
    let mut w = vec![R::ZERO; len];
    let report: NodeReport = gauss_legendre_nodes(n, &mut x, &mut w);
    h.section(&format!("gl-nodes/{n}/{len}"));
    for &v in x[..report.written].iter().chain(&w[..report.written]) {
        h.real(v);
    }
    h.size(report.n);
    h.size(report.written);
    h.count(status_code(report.status));
    h.size(report.unconverged);
    h.size(report.first_unconverged.map_or(0, |i| i + 1));
    h.count(report.max_steps);
}

// --- integrands of the extra cases ---------------------------------------------------------

fn runge<R: Real>(x: R) -> R {
    R::ONE / (R::ONE + int::<R>(25) * x * x)
}

fn exp_plain<R: Real>(x: R) -> R {
    Real::exp(x)
}

/// `e^(−d)/√d` with `d` the distance to the lower end 0 of the ray (`d > 0`).
fn ray_point<R: Real>(p: &Point<R>) -> R {
    Real::exp(-p.to_a) / Real::sqrt(p.to_a)
}

fn nan_beyond_half<R: Real>(x: R) -> R {
    if x > R::HALF {
        R::from_f64(f64::NAN)
    } else {
        runge(x)
    }
}

/// `+∞` written out for x > 1/2 (never a division by zero, see the module doc).
fn inf_beyond_half<R: Real>(x: R) -> R {
    if x > R::HALF {
        R::from_f64(f64::INFINITY)
    } else {
        runge(x)
    }
}

fn find<R: Real>(all: &[Case<R>], name: &str) -> Case<R> {
    let c = all.iter().find(|c| c.name == name).unwrap();
    Case {
        name: c.name,
        a: c.a,
        b: c.b,
        plain: c.plain,
        point: c.point,
    }
}

fn run<R: Real>(name: &'static str, f: Func<R>, a: R, b: R) -> Run<R> {
    Run {
        name,
        f,
        a,
        b,
        non_finite: false,
    }
}

/// The cases of the fixed rules, in the order hashed.
fn rule_cases<R: Real>() -> Vec<Run<R>> {
    let all = cases::<R>();
    let runge_case = find(&all, "RUNGE");
    let apsidal = find(&all, "APSIDAL1");
    let bjl11 = find(&all, "BJL11");
    let gauss2 = find(&all, "GAUSS2");
    let inf = R::from_f64(f64::INFINITY);
    let nan = R::from_f64(f64::NAN);
    vec![
        run(
            "RUNGE",
            Func::Plain(runge_case.plain),
            runge_case.a,
            runge_case.b,
        ),
        run(
            "APSIDAL1/plain",
            Func::Plain(apsidal.plain),
            apsidal.a,
            apsidal.b,
        ),
        run(
            "APSIDAL1/point",
            Func::Point(apsidal.point.unwrap()),
            apsidal.a,
            apsidal.b,
        ),
        run("BJL11", Func::Plain(bjl11.plain), bjl11.a, bjl11.b),
        run("GAUSS2", Func::Plain(gauss2.plain), gauss2.a, gauss2.b),
        run("exp-lower-ray", Func::Plain(exp_plain), -inf, R::ZERO),
        run("ray-point", Func::Point(ray_point), R::ZERO, inf),
        run("RUNGE-reversed", Func::Plain(runge), R::ONE, -R::ONE),
        run("equal-ends", Func::Plain(runge), R::ONE, R::ONE),
        run("nan-end", Func::Plain(runge), nan, R::ONE),
    ]
}

/// The behaviour cases shared by both drivers, in the order hashed (with the rows' tolerance).
fn behaviour<R: Real>() -> Vec<Run<R>> {
    let all = cases::<R>();
    let apsidal = find(&all, "APSIDAL1");
    let inf = R::from_f64(f64::INFINITY);
    let nan = R::from_f64(f64::NAN);
    let mut nan_f = run("nan-f", Func::Plain(nan_beyond_half), R::ZERO, R::ONE);
    nan_f.non_finite = true;
    let mut inf_f = run("inf-f", Func::Plain(inf_beyond_half), R::ZERO, R::ONE);
    inf_f.non_finite = true;
    vec![
        run("exp-lower-ray", Func::Plain(exp_plain), -inf, R::ZERO),
        run("ray-point", Func::Point(ray_point), R::ZERO, inf),
        run("RUNGE-reversed", Func::Plain(runge), R::ONE, -R::ONE),
        run(
            "APSIDAL1-reversed/point",
            Func::Point(apsidal.point.unwrap()),
            apsidal.b,
            apsidal.a,
        ),
        run("equal-ends", Func::Plain(runge), R::ONE, R::ONE),
        run("nan-lower-end", Func::Plain(runge), nan, R::ONE),
        run("nan-upper-end", Func::Plain(runge), R::ZERO, nan),
        nan_f,
        inf_f,
    ]
}

/// The registered cases with plain and point closures, in the order of `cases`.
fn case_runs<R: Real>() -> Vec<(Run<R>, Option<Run<R>>)> {
    cases::<R>()
        .into_iter()
        .map(|c| {
            let plain = run(c.name, Func::Plain(c.plain), c.a, c.b);
            let point = c.point.map(|p| run(c.name, Func::Point(p), c.a, c.b));
            (plain, point)
        })
        .collect()
}

fn kind<R>(f: &Func<R>) -> &'static str {
    match f {
        Func::Plain(_) => "plain",
        Func::Point(_) => "point",
    }
}

// --- the sections ----------------------------------------------------------------------------

fn hash_gl<R: Real>(h: &mut Hasher) {
    for n in NODE_ORDERS {
        hash_nodes::<R>(h, n, n);
    }
    let short = RULE_ORDERS[0];
    hash_nodes::<R>(h, short, short - 1);
    for n in RULE_ORDERS {
        let mut x = vec![R::ZERO; n];
        let mut w = vec![R::ZERO; n];
        assert!(gauss_legendre_nodes(n, &mut x, &mut w).converged());
        for c in rule_cases::<R>() {
            let mut rec = Recorder::new(format!("gl-rule/{n}/{}", c.name), c.non_finite);
            let s = with_f!(c.f, rec, g => gauss_legendre_rule(g, c.a, c.b, &x, &w));
            hash_rule(h, &rec, &s);
        }
    }
}

fn hash_gk_rule<R: Real>(h: &mut Hasher) {
    for pair in KronrodPair::ALL {
        for c in rule_cases::<R>() {
            let mut rec = Recorder::new(format!("gk-rule/{pair:?}/{}", c.name), c.non_finite);
            let (k, g) = with_f!(c.f, rec, gf => gauss_kronrod_rule(gf, c.a, c.b, pair));
            hash_rule(h, &rec, &k);
            h.real(g);
        }
    }
}

fn gk_integrate<R: Real>(h: &mut Hasher, label: &str, c: &Run<R>, o: &Options<R>) {
    let mut rec = Recorder::new(
        format!("integrate/{label}/{}/{}", c.name, kind(&c.f)),
        c.non_finite,
    );
    let r = with_f!(c.f, rec, g => integrate(g, c.a, c.b, o));
    hash_result(h, &rec, &r);
}

fn gk_workspace<R: Real>(h: &mut Hasher, label: &str, c: &Run<R>, o: &Options<R>, capacity: usize) {
    let mut ws = vec![Segment::<R>::EMPTY; capacity];
    let mut rec = Recorder::new(
        format!(
            "integrate_with_workspace/{label}/{capacity}/{}/{}",
            c.name,
            kind(&c.f)
        ),
        c.non_finite,
    );
    let r = with_f!(c.f, rec, g => integrate_with_workspace(g, c.a, c.b, o, &mut ws));
    hash_result(h, &rec, &r);
    hash_segments(h, &r, &ws);
}

fn hash_gk_driver<R: Real>(h: &mut Hasher) {
    let o = Options::with_tol(R::ZERO, requested_rel::<R>());
    for (plain, point) in case_runs::<R>() {
        gk_integrate(h, "rows", &plain, &o);
        if let Some(p) = &point {
            gk_integrate(h, "rows", p, &o);
        }
        gk_workspace(
            h,
            "rows",
            point.as_ref().unwrap_or(&plain),
            &o,
            CALLER_CAPACITY,
        );
    }
    for c in behaviour::<R>() {
        gk_integrate(h, "rows", &c, &o);
    }
    let runge_run = run("RUNGE", Func::Plain(runge), -R::ONE, R::ONE);
    gk_integrate(h, "default", &runge_run, &Options::default());
    let budget = Options {
        max_evals: Some(BUDGET),
        ..o
    };
    gk_integrate(h, "budget", &runge_run, &budget);
    let pair = Options {
        pair: Some(KronrodPair::G30K61),
        ..o
    };
    gk_integrate(h, "G30K61", &runge_run, &pair);
    let all = cases::<R>();
    let peak = find(&all, "PEAK");
    let peak_run = run("PEAK", Func::Plain(peak.plain), peak.a, peak.b);
    gk_workspace(h, "small", &peak_run, &o, SMALL_CAPACITY);
}

fn ts<R: Real>(h: &mut Hasher, label: &str, c: &Run<R>, o: &Options<R>) {
    let mut rec = Recorder::new(
        format!("tanh_sinh/{label}/{}/{}", c.name, kind(&c.f)),
        c.non_finite,
    );
    let r = with_f!(c.f, rec, g => tanh_sinh(g, c.a, c.b, o));
    hash_result(h, &rec, &r);
}

fn hash_ts<R: Real>(h: &mut Hasher) {
    let o = Options::with_tol(R::ZERO, requested_rel::<R>());
    for (plain, point) in case_runs::<R>() {
        ts(h, "rows", &plain, &o);
        if let Some(p) = &point {
            ts(h, "rows", p, &o);
        }
    }
    for c in behaviour::<R>() {
        ts(h, "rows", &c, &o);
    }
    let runge_run = run("RUNGE", Func::Plain(runge), -R::ONE, R::ONE);
    ts(h, "default", &runge_run, &Options::default());
    for (label, max_evals) in [("budget", BUDGET), ("budget-100", TS_BUDGET)] {
        let budget = Options {
            max_evals: Some(max_evals),
            ..o
        };
        ts(h, label, &runge_run, &budget);
    }
    let low = Options {
        max_level: Some(LOW_LEVEL),
        ..o
    };
    ts(h, "level-2", &runge_run, &low);
}

/// Every run of digest set QUAD in backend `R`, in the documented order. Frozen once pinned.
fn hash_quad<R: Real>(h: &mut Hasher) {
    hash_gl::<R>(h);
    hash_gk_rule::<R>(h);
    hash_gk_driver::<R>(h);
    hash_ts::<R>(h);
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

/// Compute a digest and compare it with vector `id`.
fn check_digest(id: &str, feed: impl FnOnce(&mut Hasher)) {
    let mut h = Hasher {
        sha: Sha256::new(),
        words: 0,
        terminations: [0; 9],
    };
    feed(&mut h);
    println!("{id}: termination tally (codes 1-9) {:?}", h.terminations);
    assert!(
        h.terminations.iter().all(|&n| n > 0),
        "{id}: not every termination reason occurs: {:?}",
        h.terminations
    );
    let words = h.words;
    let bytes = h.sha.finalize();
    let got = decimal(&bytes);
    let v = common::vector(id);
    let expected = v["value"]
        .as_str()
        .expect("digest value is a decimal string");
    println!(
        "{id}: {words} words, SHA-256 {} = {got} (expected {})",
        hex(&bytes),
        expected.trim()
    );
    assert_eq!(got, expected.trim(), "{id}: reproducibility digest changed");
}

/// The SHA-256 digest of the f64 runs of digest set QUAD (evaluation points and every result
/// field of every rule and integrator) equals the committed value (a regression pin, identical on
/// every supported target).
///
/// Verifies: NUM-020, NUM-006
#[test]
fn f64_quad_runs_match_reproducibility_digest() {
    check_digest("QUAD-F64-REPRO-DIGEST", hash_quad::<f64>);
}

/// The SHA-256 digest of the double-double runs of digest set QUAD (evaluation points and every
/// result field of every rule and integrator) equals the committed value (a regression pin,
/// identical on every supported target).
///
/// Verifies: NUM-020, NUM-006
#[test]
fn dd_quad_runs_match_reproducibility_digest() {
    check_digest("QUAD-DD-REPRO-DIGEST", hash_quad::<DoubleDouble>);
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}
