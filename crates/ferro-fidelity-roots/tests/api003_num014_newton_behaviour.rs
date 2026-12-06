// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! API-003, NUM-013, NUM-014: the behaviour of safeguarded Newton (`newton_bracketed`, ADR-0009)
//! on every input, in f64 and double-double.
//!
//! * The specification rows of `tests/vectors/root-finding.toml` that apply to every solver (even
//!   root, exact zero at an end, NaN at an end, an infinite end); the rows written for bisection
//!   only (NaN inside, the caller's cap of 10) have Newton counterparts here without a count.
//! * The derivative cases of ADR-0009, which the vector file registers no count for: f′ = 0, a NaN
//!   or infinite f′ and a derivative of the wrong sign make every iteration a bisection (the run is
//!   the bisection run, point for point); a Newton step out of the bracket is a bisection; a triple
//!   root, where Newton converges only linearly, still ends within the bound; the seed (evaluated
//!   after the ends, ignored when not strictly inside).
//! * The API rules of ADR-0009: ends in either order, `a == b`, the residual tolerance, caps below
//!   three evaluations, infinite function values, the widest bracket, the tiny-scale function (a
//!   product test would reject its bracket).
//! * Property tests on random valid brackets, tolerances and seeds, with smooth functions and
//!   correct, lying (wrong sign, wrong scale), zero, NaN and infinite derivatives: with the default
//!   cap a run never reaches the cap and uses at most 5(N + 2) + 4 evaluations, the default cap
//!   being 5(N̂ + 2) + 4 with N ≤ N̂ ≤ N + 1; f is evaluated only at finite points strictly inside
//!   the current bracket (the ends apart); every iteration from the fifth on whose bracket is wider
//!   than half the bracket 4 iterations earlier is the midpoint (the counting rule: every
//!   evaluation after the ends and the seed is an iteration); a run that ends by bracket width
//!   reports a sign change of f at its ends and a width at most 2δ(x̂) (NUM-012, NUM-013); with a
//!   random cap below 5(N + 2) + 4, a run either converges within it or reports the cap with
//!   evaluations equal to it and a bracket holding a sign change (NUM-014).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap is a test failure"
)]

mod common;

use common::{Bound, P, RM, big, exact_n, p05, summary, tiny_scale};
use ferro_fidelity_roots::{
    DoubleDouble, Options, Real, RootResult, Termination, Tolerance, bisect, newton_bracketed,
};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

type Dd = DoubleDouble;

/// Cases of the f64 property tests.
const CASES_F64: u32 = 1024; // lint: allow-literal(proptest case count, not physical)
/// Cases of the double-double property tests.
const CASES_DD: u32 = 512;
/// Lower end 0.4 of the NaN hole (as in ROOTS-NAN-INTERIOR-BISECT-EVALS).
const HOLE_LO: f64 = 0.4; // lint: allow-literal(NaN hole 0.4 < x < 0.6 of ROOTS-NAN-INTERIOR-BISECT-EVALS)
/// Upper end 0.6 of the NaN hole.
const HOLE_HI: f64 = 0.6; // lint: allow-literal(NaN hole 0.4 < x < 0.6 of ROOTS-NAN-INTERIOR-BISECT-EVALS)
/// Bracket end 1.5 of problem 5 (as in ROOTS-CAP-BISECT-EVALS).
const END_1_5: f64 = 1.5; // lint: allow-literal(bracket [0, 1.5] of ROOTS-CAP-BISECT-EVALS)
/// Bracket end 2.5 of the even root (ROOTS-EVEN-ROOT-EVALS).
const END_2_5: f64 = 2.5; // lint: allow-literal(bracket [0, 2.5] of ROOTS-EVEN-ROOT-EVALS)

/// The guaranteed bound and default cap of safeguarded Newton, `5(N + 2) + 4`
/// (ROOTS-BOUND-NEWTON-EVALS).
fn newton_bound(n: u32) -> u32 {
    5 * (n + 2) + 4
}

/// Run `cases` deterministic cases of `strategy`.
fn run<S: Strategy>(cases: u32, strategy: S, mut f: impl FnMut(S::Value))
where
    S::Value: std::fmt::Debug + Clone,
{
    let cfg = Config {
        cases,
        failure_persistence: None,
        ..Config::default()
    };
    let mut runner =
        TestRunner::new_with_rng(cfg, TestRng::deterministic_rng(RngAlgorithm::ChaCha));
    for _ in 0..cases {
        f(strategy.new_tree(&mut runner).unwrap().current());
    }
}

fn is_nan<R: Real>(x: R) -> bool {
    Real::is_nan(x)
}

fn nan<R: Real>() -> R {
    R::from_f64(f64::NAN)
}

/// Newton with the default options and no seed.
fn newton<R: Real>(f_df: impl FnMut(R) -> (R, R), a: R, b: R) -> RootResult<R> {
    newton_bracketed(f_df, a, b, None, &Options::default())
}

/// The result has no estimate and reports `[lo, hi]`.
fn assert_no_root<R: Real>(r: &RootResult<R>, lo: R, hi: R) {
    assert!(is_nan(r.root) && is_nan(r.f_root), "{}", summary(r));
    assert_eq!(r.bracket.lo.to_parts(), lo.to_parts());
    assert_eq!(r.bracket.hi.to_parts(), hi.to_parts());
}

/// The end values of `r` are of opposite signs and are f at the reported ends.
fn assert_sign_change<R: Real>(f: impl Fn(R) -> R, r: &RootResult<R>) {
    let b = r.bracket;
    assert!(b.lo < b.hi, "{}", summary(r));
    assert_eq!(f(b.lo).to_parts(), b.f_lo.to_parts());
    assert_eq!(f(b.hi).to_parts(), b.f_hi.to_parts());
    assert!(
        (b.f_lo < R::ZERO && b.f_hi > R::ZERO) || (b.f_lo > R::ZERO && b.f_hi < R::ZERO),
        "{}",
        summary(r)
    );
}

// --- specification rows -----------------------------------------------------------------------

fn even_root<R: Real>() {
    let f = |x: R| (x - R::ONE) * (x - R::ONE);
    let (a, b) = (R::ZERO, R::from_f64(END_2_5));
    let r = newton(|x| (f(x), R::TWO * (x - R::ONE)), a, b);
    assert_eq!(
        r.termination,
        Termination::InvalidBracket,
        "{}",
        summary(&r)
    );
    assert!(!r.converged());
    assert_no_root(&r, a, b);
    assert_eq!(r.bracket.f_lo, f(a));
    assert_eq!(r.bracket.f_hi, f(b));
    assert_eq!(r.evaluations, Bound::load("ROOTS-EVEN-ROOT-EVALS").count());
}

/// ROOTS-EVEN-ROOT-EVALS: (x − 1)² on [0, 2.5] has no sign change: 2 evaluations, invalid bracket
/// with both end values reported.
///
/// Verifies: API-003, NUM-014
#[test]
fn newton_even_root_is_an_invalid_bracket() {
    even_root::<f64>();
    even_root::<Dd>();
}

fn exact_endpoint<R: Real>() {
    let r = newton(|x: R| (x, R::ONE), R::ZERO, R::ONE);
    assert_eq!(r.termination, Termination::ExactZero, "{}", summary(&r));
    assert!(r.converged());
    assert_eq!((r.root, r.f_root, r.last_x), (R::ZERO, R::ZERO, R::ZERO));
    let b = r.bracket;
    assert!(b.lo == R::ZERO && b.hi == R::ZERO && b.f_lo == R::ZERO && b.f_hi == R::ZERO);
    assert_eq!(
        r.evaluations,
        Bound::load("ROOTS-EXACT-ENDPOINT-EVALS").count()
    );
}

/// ROOTS-EXACT-ENDPOINT-EVALS: f(x) = x on [0, 1]: f(a) = 0 ends the run after 1 evaluation with an
/// exact zero, x̂ = 0 and the bracket [0, 0].
///
/// Verifies: API-003, NUM-014
#[test]
fn newton_exact_zero_at_an_end() {
    exact_endpoint::<f64>();
    exact_endpoint::<Dd>();
}

fn nan_endpoint<R: Real>() {
    let (a, b) = (-R::ONE, R::TWO);
    let r = newton(|x: R| (Real::ln(x), R::ONE / x), a, b);
    assert_eq!(
        r.termination,
        Termination::NanEncountered,
        "{}",
        summary(&r)
    );
    assert_no_root(&r, a, b);
    assert!(is_nan(r.bracket.f_lo) && is_nan(r.bracket.f_hi));
    assert_eq!(r.last_x, a);
    assert_eq!(
        r.evaluations,
        Bound::load("ROOTS-NAN-ENDPOINT-EVALS").count()
    );
}

/// ROOTS-NAN-ENDPOINT-EVALS: ln x on [−1, 2]: f(−1) = NaN ends the run after 1 evaluation, with the
/// input bracket and x̂ = NaN.
///
/// Verifies: API-003, NUM-014
#[test]
fn newton_nan_at_an_end() {
    nan_endpoint::<f64>();
    nan_endpoint::<Dd>();
}

fn non_finite_end<R: Real>() {
    let inf = R::from_f64(f64::INFINITY);
    let expect = Bound::load("ROOTS-INVALID-INFINITE-ENDPOINT-EVALS").count();
    let mut calls = 0_u32;
    for (a, b) in [
        (-inf, R::ONE),
        (R::ZERO, inf),
        (nan(), R::ONE),
        (R::ZERO, nan()),
    ] {
        let r = newton(
            |x: R| {
                calls += 1;
                (x, R::ONE)
            },
            a,
            b,
        );
        assert_eq!(r.termination, Termination::InvalidBracket);
        assert_eq!(r.evaluations, expect);
        assert!(is_nan(r.root) && is_nan(r.bracket.f_lo) && is_nan(r.last_x));
    }
    assert_eq!(calls, 0);
}

/// ROOTS-INVALID-INFINITE-ENDPOINT-EVALS: an infinite (or NaN) end is rejected before any
/// evaluation.
///
/// Verifies: API-003, NUM-014
#[test]
fn newton_non_finite_end_is_rejected_before_evaluating() {
    non_finite_end::<f64>();
    non_finite_end::<Dd>();
}

fn nan_interior<R: Real>() {
    let (hole_lo, hole_hi) = (R::from_f64(HOLE_LO), R::from_f64(HOLE_HI));
    // The root 0.5, inside the hole.
    let c = R::HALF;
    let f = move |x: R| {
        if hole_lo < x && x < hole_hi {
            nan()
        } else {
            x - c
        }
    };
    let (a, b) = (R::ZERO, R::ONE);
    // With the exact derivative the first Newton point from the best end is c itself, in the
    // hole; with no seed the base is the end with the smaller |f| (ties: lo = 0).
    let r = newton(|x| (f(x), R::ONE), a, b);
    assert_eq!(
        r.termination,
        Termination::NanEncountered,
        "{}",
        summary(&r)
    );
    assert_eq!(r.evaluations, 3);
    assert!(hole_lo < r.last_x && r.last_x < hole_hi);
    assert_eq!((r.bracket.lo, r.bracket.hi), (a, b));
    assert_eq!((r.bracket.f_lo, r.bracket.f_hi), (f(a), f(b)));
    assert!(!r.converged());
    // A seed in the hole: NaN at the seed, the input bracket reported, last_x the seed.
    let seed = R::HALF;
    let r = newton_bracketed(|x| (f(x), R::ONE), a, b, Some(seed), &Options::default());
    assert_eq!(r.termination, Termination::NanEncountered);
    assert_eq!((r.evaluations, r.last_x), (3, seed));
    assert_eq!((r.bracket.lo, r.bracket.hi), (a, b));
}

/// NaN of f inside the bracket (the Newton counterpart of ROOTS-NAN-INTERIOR-BISECT-EVALS): the run
/// stops at the first NaN, reporting the last bracket with known signs.
///
/// Verifies: API-003, NUM-014
#[test]
fn newton_nan_inside_reports_the_last_valid_bracket() {
    nan_interior::<f64>();
    nan_interior::<Dd>();
}

fn capped<R: Real>(cap: u32) {
    let opts = Options {
        tol: Tolerance::new(R::ZERO, R::ZERO),
        f_tol: R::ZERO,
        max_evals: Some(cap),
    };
    let (a, b) = (R::ZERO, R::from_f64(END_1_5));
    let f_df = |x: R| (p05(x), Real::cos(x));
    let r = newton_bracketed(f_df, a, b, Some(R::HALF), &opts);
    let free = newton_bracketed(f_df, a, b, Some(R::HALF), &Options::default());
    assert!(free.converged() && free.cap > cap, "{}", summary(&free));
    if free.evaluations <= cap {
        assert_eq!(
            (r.root, r.bracket, r.evaluations, r.termination),
            (free.root, free.bracket, free.evaluations, free.termination)
        );
        return;
    }
    assert_eq!(r.termination, Termination::IterationCap, "{}", summary(&r));
    assert!(!r.converged());
    assert_eq!((r.evaluations, r.cap), (cap, cap));
    if cap >= 2 {
        assert_sign_change(p05::<R>, &r);
    }
}

/// A caller's cap below the evaluations a run needs (the Newton counterpart of
/// ROOTS-CAP-BISECT-EVALS; the seed counts towards the cap) stops the run at the cap and reports
/// the bracket reached, with a sign change of f at its ends; a cap the run does not reach changes
/// nothing.
///
/// Verifies: API-003, NUM-014
#[test]
fn newton_caller_cap_is_reported_with_the_bracket_reached() {
    let row = Bound::load("ROOTS-CAP-BISECT-EVALS").count();
    for cap in 0..=row {
        capped::<f64>(cap);
        capped::<Dd>(cap);
    }
}

// --- derivative cases ---------------------------------------------------------------------------

/// The run of `newton` with derivative `df` is the bisection run, point for point.
fn is_bisection<R: Real>(f: impl Fn(R) -> R + Copy, df: impl Fn(R) -> R + Copy, a: R, b: R) {
    let mut points = Vec::new();
    let r = newton(
        |x| {
            points.push(x);
            (f(x), df(x))
        },
        a,
        b,
    );
    let mut bisect_points = Vec::new();
    let s = bisect(
        |x| {
            bisect_points.push(x);
            f(x)
        },
        a,
        b,
        &Options::default(),
    );
    assert_eq!(points, bisect_points, "{}", summary(&r));
    assert_eq!(
        (r.root, r.f_root, r.bracket, r.evaluations, r.termination),
        (s.root, s.f_root, s.bracket, s.evaluations, s.termination)
    );
    assert!(r.converged(), "{}", summary(&r));
}

fn unusable_derivatives<R: Real>() {
    let c = R::ONE / R::from_i32(3);
    let f = move |x: R| x - c;
    let (a, b) = (R::ZERO, R::ONE);
    // f′ = 0, NaN, ±∞: no Newton step can be formed; a NaN f′ is not a NaN of f.
    for d in [
        R::ZERO,
        -R::ZERO,
        nan(),
        R::from_f64(f64::INFINITY),
        R::from_f64(f64::NEG_INFINITY),
    ] {
        is_bisection(f, move |_| d, a, b);
    }
    // A derivative of the wrong sign: every Newton step from an end points out of the bracket.
    is_bisection(f, |_| -R::ONE, a, b);
}

/// A zero, NaN or infinite f′, or one of the wrong sign, makes every iteration a bisection: the run
/// evaluates the same points as `bisect` and returns the same bracket, estimate, count and reason
/// (ADR-0009: the Newton point is accepted only when it is finite and strictly inside).
///
/// Verifies: NUM-013, API-003
#[test]
fn newton_unusable_derivatives_bisect() {
    unusable_derivatives::<f64>();
    unusable_derivatives::<Dd>();
}

fn step_outside<R: Real>() {
    // The pole 1/(x − 1): the Newton point from x is 2x − 1, out of the bracket from either side.
    let f = |x: R| R::ONE / (x - R::ONE);
    let df = |x: R| -(R::ONE / ((x - R::ONE) * (x - R::ONE)));
    is_bisection(f, df, R::ZERO, R::from_f64(END_2_5));
}

/// A Newton step out of the bracket is replaced by the midpoint (the pole of ROOTS-*-POLE-ERR).
///
/// Verifies: NUM-013
#[test]
fn newton_steps_out_of_the_bracket_bisect() {
    step_outside::<f64>();
    step_outside::<Dd>();
}

fn triple_root<R: Real>() {
    // t³ with t = x − 1: Newton's step t/3 converges only linearly (by 2/3 per step) and from one
    // side; the window rule forces bisections, and the closing evaluation ends the run.
    let f = |x: R| {
        let t = x - R::ONE;
        t * t * t
    };
    let df = |x: R| {
        let t = x - R::ONE;
        R::from_i32(3) * t * t
    };
    let (a, b) = (R::ZERO, R::from_f64(END_2_5));
    let r = newton(|x| (f(x), df(x)), a, b);
    assert!(
        matches!(
            r.termination,
            Termination::BracketWidth | Termination::ExactZero
        ),
        "{}",
        summary(&r)
    );
    let n = exact_n(a, b, &Tolerance::default());
    assert!(r.evaluations <= newton_bound(n), "{}", summary(&r));
    let points = trace(f, df, a, b, None, &Options::default());
    check_window_rule(&points, f, a, b, None);
}

/// A triple root, where f′ vanishes at the root and Newton is linear, ends within the bound and
/// keeps the window rule.
///
/// Verifies: NUM-013, NUM-014
#[test]
fn newton_triple_root_is_linear_but_bounded() {
    triple_root::<f64>();
    triple_root::<Dd>();
}

fn seeds<R: Real>() {
    let c = R::ONE / R::from_i32(3);
    let f = move |x: R| x * x - c;
    let df = |x: R| R::TWO * x;
    let (a, b) = (R::ZERO, R::ONE);
    let opts = Options::default();
    let plain = newton_bracketed(|x| (f(x), df(x)), a, b, None, &opts);
    // A seed that is not finite or not strictly inside is ignored (not evaluated).
    for s in [nan(), R::from_f64(f64::INFINITY), a, b, -R::ONE, R::TWO] {
        let r = newton_bracketed(|x| (f(x), df(x)), a, b, Some(s), &opts);
        assert_eq!(r, plain, "seed {s:?}");
    }
    // A seed inside is the third evaluation and the first Newton base.
    let s = R::HALF;
    let mut points = Vec::new();
    let r = newton_bracketed(
        |x| {
            points.push(x);
            (f(x), df(x))
        },
        a,
        b,
        Some(s),
        &opts,
    );
    assert!(r.converged(), "{}", summary(&r));
    assert_eq!(points[..3], [a, b, s]);
    assert_eq!(points[3], s - f(s) / df(s));
    // A seed at the root: an exact zero after 3 evaluations.
    let r = newton_bracketed(|x: R| (x - R::HALF, R::ONE), a, b, Some(R::HALF), &opts);
    assert_eq!(
        (r.termination, r.evaluations, r.root),
        (Termination::ExactZero, 3, R::HALF)
    );
}

/// The seed is evaluated after the ends and starts the first Newton step; a seed that is not
/// finite or not strictly inside the bracket is ignored.
///
/// Verifies: NUM-013, API-003
#[test]
fn newton_seed_rules() {
    seeds::<f64>();
    seeds::<Dd>();
}

fn closing_step<R: Real>() {
    // f = x − c with c just above the lower end: from lo, the first Newton step is shorter than δ,
    // so the next evaluation is at lo + δ(lo), which closes the bracket.
    let tol = Tolerance::new(R::from_f64(2.0_f64.powi(-20)), R::ZERO);
    let opts = Options {
        tol,
        ..Options::default()
    };
    let d0 = tol.delta(R::ZERO);
    let c = Real::scale(d0, 0.5);
    let mut points = Vec::new();
    let r = newton_bracketed(
        |x: R| {
            points.push(x);
            (x - c, R::ONE)
        },
        R::ZERO,
        R::ONE,
        None,
        &opts,
    );
    assert_eq!(points, [R::ZERO, R::ONE, d0], "{}", summary(&r));
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
    assert_eq!((r.bracket.lo, r.bracket.hi), (R::ZERO, d0));
}

/// A Newton step shorter than δ is replaced by the closing evaluation at δ from the iterate
/// towards the far end (ADR-0009).
///
/// Verifies: NUM-013
#[test]
fn newton_closing_evaluation() {
    closing_step::<f64>();
    closing_step::<Dd>();
}

// --- API rules ---------------------------------------------------------------------------------

fn swapped<R: Real>() {
    let f_df = |x: R| (x * x - R::TWO, R::TWO * x);
    let opts = Options::default();
    for seed in [None, Some(R::from_f64(END_1_5))] {
        let ab = newton_bracketed(f_df, R::ONE, R::TWO, seed, &opts);
        let ba = newton_bracketed(f_df, R::TWO, R::ONE, seed, &opts);
        assert_eq!(ab, ba);
        assert!(ab.converged(), "{}", summary(&ab));
    }
}

/// The bracket ends may come in either order and give the same result (API-003).
///
/// Verifies: API-003
#[test]
fn newton_ends_in_either_order_give_the_same_result() {
    swapped::<f64>();
    swapped::<Dd>();
}

fn equal_ends<R: Real>() {
    let r = newton(|x: R| (x - R::ONE, R::ONE), R::TWO, R::TWO);
    assert_eq!(
        (r.termination, r.evaluations),
        (Termination::InvalidBracket, 1)
    );
    assert_no_root(&r, R::TWO, R::TWO);
    let r = newton(|x: R| (x - R::ONE, R::ONE), R::ONE, R::ONE);
    assert_eq!(
        (r.termination, r.root, r.evaluations),
        (Termination::ExactZero, R::ONE, 1)
    );
}

/// `a == b` with `f(a) ≠ 0` is an invalid bracket after one evaluation; with `f(a) = 0` an exact
/// zero (ADR-0009).
///
/// Verifies: API-003, NUM-014
#[test]
fn newton_equal_ends() {
    equal_ends::<f64>();
    equal_ends::<Dd>();
}

fn residual<R: Real>() {
    let f = |x: R| x * x - R::TWO;
    let f_df = |x: R| (f(x), R::TWO * x);
    let f_tol = R::from_f64(2.0_f64.powi(-20));
    let opts = Options {
        f_tol,
        ..Options::default()
    };
    let r = newton_bracketed(f_df, R::ONE, R::TWO, None, &opts);
    assert_eq!(r.termination, Termination::Residual, "{}", summary(&r));
    assert!(Real::abs(r.f_root) <= f_tol && r.f_root == f(r.root));
    assert_sign_change(f, &r);
    let full = newton_bracketed(f_df, R::ONE, R::TWO, None, &Options::default());
    assert!(r.evaluations < full.evaluations);
    assert!(full.converged() && full.termination != Termination::Residual);
    for f_tol in [-R::ONE, nan()] {
        assert_eq!(
            newton_bracketed(f_df, R::ONE, R::TWO, None, &Options { f_tol, ..opts }),
            full
        );
    }
}

/// A run stops on the residual only when the caller gives `f_tol > 0`, and then reports
/// `|f(x̂)| ≤ f_tol` (NUM-014).
///
/// Verifies: NUM-014, API-003
#[test]
fn newton_residual_only_when_asked() {
    residual::<f64>();
    residual::<Dd>();
}

fn tiny_caps<R: Real>() {
    let f_df = |x: R| (x - R::from_f64(HOLE_LO), R::ONE);
    let at = |cap, seed| {
        newton_bracketed(
            f_df,
            R::ZERO,
            R::ONE,
            seed,
            &Options {
                max_evals: Some(cap),
                ..Options::default()
            },
        )
    };
    let r = at(0, None);
    assert_eq!(
        (r.termination, r.evaluations, r.cap),
        (Termination::IterationCap, 0, 0)
    );
    assert_no_root(&r, R::ZERO, R::ONE);
    let r = at(1, None);
    assert_eq!(
        (r.termination, r.evaluations),
        (Termination::IterationCap, 1)
    );
    assert_no_root(&r, R::ZERO, R::ONE);
    let r = at(2, None);
    assert_eq!(
        (r.termination, r.evaluations),
        (Termination::IterationCap, 2)
    );
    // x̂ is the end with the smaller |f|: |f(0)| = 0.4 < |f(1)| = 0.6.
    assert_eq!(r.root, R::ZERO);
    // The seed counts towards the cap.
    let r = at(3, Some(R::from_f64(HOLE_HI)));
    assert_eq!(
        (r.termination, r.evaluations, r.last_x),
        (Termination::IterationCap, 3, R::from_f64(HOLE_HI))
    );
    assert_eq!(
        (r.bracket.lo, r.bracket.hi),
        (R::ZERO, R::from_f64(HOLE_HI))
    );
}

/// Caps of 0, 1, 2 and (with a seed) 3 evaluations are reported as the cap, never as convergence.
///
/// Verifies: NUM-014, API-003
#[test]
fn newton_caps_below_four_evaluations() {
    tiny_caps::<f64>();
    tiny_caps::<Dd>();
}

fn infinite_values<R: Real>() {
    // A pole with the exact sign change at 1, where f is +∞: infinite values are signs and never
    // start a Newton step.
    let f = |x: R| {
        if x == R::ONE {
            R::from_f64(f64::INFINITY)
        } else {
            R::ONE / (x - R::ONE)
        }
    };
    let df = |x: R| -(R::ONE / ((x - R::ONE) * (x - R::ONE)));
    let r = newton(|x| (f(x), df(x)), R::ZERO, R::from_f64(END_2_5));
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
    assert!(r.evaluations <= r.cap);
    assert_sign_change(f, &r);
    // Infinite values at both ends, finite ones in the middle: bisections until a finite base.
    let g = |x: R| {
        if x < R::from_f64(HOLE_LO) {
            R::from_f64(f64::NEG_INFINITY)
        } else if x > R::from_f64(HOLE_HI) {
            R::from_f64(f64::INFINITY)
        } else {
            x - R::HALF
        }
    };
    let r = newton(|x| (g(x), R::ONE), R::ZERO, R::ONE);
    assert!(r.converged(), "{}", summary(&r));
    assert!(r.evaluations <= r.cap);
}

/// Infinite function values are signs like any other but never start a Newton step (ADR-0009).
///
/// Verifies: API-003, NUM-013
#[test]
fn newton_infinite_values_are_signs() {
    infinite_values::<f64>();
    infinite_values::<Dd>();
}

/// The widest finite bracket, [−MAX, MAX], is solved without overflow, with the default cap
/// 5(N̂ + 2) + 4.
///
/// Verifies: NUM-014, API-003
#[test]
fn newton_widest_bracket_without_overflow() {
    let r = newton(|x: f64| (x - 1.0, 1.0), -f64::MAX, f64::MAX);
    assert!(r.converged(), "{}", summary(&r));
    let n = exact_n(-f64::MAX, f64::MAX, &Tolerance::default());
    assert!(newton_bound(n) <= r.cap && r.cap <= newton_bound(n + 1));
    assert!(r.evaluations <= newton_bound(n));
    let r = newton(
        |x: Dd| (if x < Dd::ONE { -Dd::ONE } else { Dd::ONE }, Dd::ZERO),
        Dd::from_f64(-f64::MAX),
        Dd::from_f64(f64::MAX),
    );
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
    assert!(r.evaluations <= r.cap);
}

fn tiny<R: Real>() {
    let df = |_: R| R::from_f64(2.0_f64.powi(-700)) * R::from_i32(3);
    let r = newton(|x| (tiny_scale(x), df(x)), R::ZERO, R::ONE);
    assert!(
        matches!(
            r.termination,
            Termination::BracketWidth | Termination::ExactZero
        ),
        "{}",
        summary(&r)
    );
    println!("tiny scale: {}", summary(&r));
}

/// 2⁻⁷⁰⁰(3x − 1) on [0, 1] (the function of ROOTS-*-TINY-SCALE-ERR, whose rows do not name Newton):
/// the product of the end values underflows, but signs are compared one at a time, so the bracket
/// is accepted and the run converges (API-003).
///
/// Verifies: API-003
#[test]
fn newton_tiny_scale_bracket_is_accepted() {
    tiny::<f64>();
    tiny::<Dd>();
}

// --- property tests ---------------------------------------------------------------------------

/// Smallest binary exponent drawn (subnormal binary64 numbers included).
const MIN_EXP: i32 = -1074; // lint: allow-literal(exponent of the smallest subnormal binary64 number)
/// Largest binary exponent drawn for f64 ends.
const MAX_EXP_F64: i32 = f64::MAX_EXP - 1;
/// Largest binary exponent drawn for double-double ends (double-word error terms overflow near
/// `f64::MAX`).
const MAX_EXP_DD: i32 = 1000;

/// A random finite binary64 number with a random sign and binary exponent in `[e_lo, e_hi]`.
fn finite(e_lo: i32, e_hi: i32) -> impl Strategy<Value = f64> {
    (any::<bool>(), e_lo..=e_hi, 1.0_f64..2.0).prop_map(|(neg, e, m)| {
        let x = m * 2.0_f64.powi(e);
        if neg { -x } else { x }
    })
}

/// A random subnormal binary64 number with a random sign.
fn subnormal() -> impl Strategy<Value = f64> {
    (any::<bool>(), 1_u64..(1 << 52)).prop_map(|(neg, m)| {
        let x = f64::from_bits(m);
        if neg { -x } else { x }
    })
}

/// Below this |x − r| the cubic shape is `(x − r)³`, which then stays below `2⁹⁰⁰`.
const CUBIC_LIMIT: f64 = 1e90; // lint: allow-literal(overflow guard of a property-test function, not physical)

/// The test functions of the property tests, each with its exact derivative.
#[derive(Debug, Clone, Copy)]
enum Shape {
    /// `x − r`.
    Linear,
    /// `−1` below r, `1` from r on (f′ = 0).
    Step,
    /// `(x − r)³` (`x − r` far from r), a triple root: Newton is linear and the safeguards act.
    Cubic,
    /// `(x − r)/(1 + |x − r|)`, bounded and nonlinear.
    Saturating,
}

/// The derivative supplied to the solver.
#[derive(Debug, Clone, Copy)]
enum Deriv {
    /// The exact derivative.
    Exact,
    /// The exact derivative with the wrong sign (a lying derivative).
    WrongSign,
    /// The exact derivative times `2^k` (a lying scale).
    Scaled(i32),
    /// The exact derivative times `2^k` at some points and `−2^k` at others (by the sign of the
    /// leading word's last bit), an adversarial derivative.
    Erratic(i32),
    /// Always zero.
    Zero,
    /// Always NaN.
    Nan,
    /// Always `+∞`.
    Infinite,
}

/// Bracket ends, root parameter and tolerance exponents of a property case.
type BracketCase = (f64, f64, f64, Option<i32>, Option<i32>);
/// Shape, derivative and seed parameter of a property case.
type FunctionCase = (Shape, Deriv, Option<f64>);

/// Random bracket ends with exponents up to `e_max`, a parameter t in [0, 1] for the root, the
/// tolerance exponents (absent = zero, which means the floor), the shape of f, the derivative
/// supplied and a seed parameter (absent = no seed; outside [0, 1] = a seed outside the bracket).
fn bracket_cases(e_max: i32) -> impl Strategy<Value = (BracketCase, FunctionCase)> {
    (
        (
            prop_oneof![finite(MIN_EXP, e_max), Just(0.0), subnormal()],
            prop_oneof![
                finite(MIN_EXP, e_max),
                finite(-60, 60),
                subnormal(),
                finite(f64::MIN_EXP - 1, -1000)
            ],
            0.0_f64..=1.0,
            proptest::option::of(MIN_EXP..=10),
            proptest::option::of(-110_i32..=0),
        ),
        (
            prop_oneof![
                Just(Shape::Linear),
                Just(Shape::Step),
                Just(Shape::Cubic),
                Just(Shape::Saturating)
            ],
            prop_oneof![
                3 => Just(Deriv::Exact),
                1 => Just(Deriv::WrongSign),
                2 => (-30_i32..=30).prop_map(Deriv::Scaled),
                2 => (-30_i32..=30).prop_map(Deriv::Erratic),
                1 => Just(Deriv::Zero),
                1 => Just(Deriv::Nan),
                1 => Just(Deriv::Infinite)
            ],
            proptest::option::of(-0.5_f64..1.5), // lint: allow-literal(seed parameter range, half a bracket beyond each end)
        ),
    )
}

/// The point `lo(1 − t) + t·hi`, clamped into `[lo, hi]`.
fn point_at<R: Real>(lo: R, hi: R, t: f64) -> R {
    let t = R::from_f64(t);
    let r = lo * (R::ONE - t) + hi * t;
    Real::min(Real::max(r, lo), hi)
}

/// The seed `lo(1 − s) + s·hi` (not clamped: outside the bracket when s is outside [0, 1]).
fn seed_at<R: Real>(lo: R, hi: R, s: f64) -> R {
    let s = R::from_f64(s);
    lo * (R::ONE - s) + hi * s
}

/// f of `shape` with its sign change at `r`, and its exact derivative.
fn shape_fn<R: Real>(shape: Shape, r: R) -> (impl Fn(R) -> R + Copy, impl Fn(R) -> R + Copy) {
    let f = move |x: R| {
        let t = x - r;
        match shape {
            Shape::Linear => t,
            Shape::Step => {
                if x < r {
                    -R::ONE
                } else {
                    R::ONE
                }
            }
            // t³ while it cannot overflow (a double-double overflow can give NaN), else t: one
            // sign change either way.
            Shape::Cubic => {
                if Real::abs(t) < R::from_f64(CUBIC_LIMIT) {
                    t * t * t
                } else {
                    t
                }
            }
            Shape::Saturating => t / (R::ONE + Real::abs(t)),
        }
    };
    let df = move |x: R| {
        let t = x - r;
        match shape {
            Shape::Linear => R::ONE,
            Shape::Step => R::ZERO,
            Shape::Cubic => {
                if Real::abs(t) < R::from_f64(CUBIC_LIMIT) {
                    R::from_i32(3) * t * t
                } else {
                    R::ONE
                }
            }
            Shape::Saturating => {
                let s = R::ONE + Real::abs(t);
                R::ONE / (s * s)
            }
        }
    };
    (f, df)
}

/// The derivative `deriv` made from the exact derivative `df`.
fn supplied<R: Real>(deriv: Deriv, df: impl Fn(R) -> R + Copy) -> impl Fn(R) -> R + Copy {
    move |x: R| match deriv {
        Deriv::Exact => df(x),
        Deriv::WrongSign => -df(x),
        Deriv::Scaled(k) => Real::scale(df(x), 2.0_f64.powi(k)),
        Deriv::Erratic(k) => {
            let flip = x.to_parts().0.to_bits() & 1 == 1;
            let d = Real::scale(df(x), 2.0_f64.powi(k));
            if flip { -d } else { d }
        }
        Deriv::Zero => R::ZERO,
        Deriv::Nan => nan(),
        Deriv::Infinite => R::from_f64(f64::INFINITY),
    }
}

/// The points at which a run evaluates the closure.
fn trace<R: Real>(
    f: impl Fn(R) -> R,
    df: impl Fn(R) -> R,
    a: R,
    b: R,
    seed: Option<R>,
    opts: &Options<R>,
) -> Vec<R> {
    let mut points = Vec::new();
    let _ = newton_bracketed(
        |x| {
            points.push(x);
            (f(x), df(x))
        },
        a,
        b,
        seed,
        opts,
    );
    points
}

/// The rules of ADR-0009 on the evaluated points of a run: after f(a), f(b) and the seed (when it
/// is finite and strictly inside), every point is finite and strictly inside the current bracket
/// (each evaluated point replaces the end of the same sign), and every iteration j ≥ 5 whose
/// bracket is wider than half the bracket before iteration j − 4 is the midpoint lo/2 + hi/2.
fn check_window_rule<R: Real>(points: &[R], f: impl Fn(R) -> R, a: R, b: R, seed: Option<R>) {
    if points.len() <= 2 {
        return;
    }
    assert_eq!((points[0], points[1]), (a, b));
    let (mut lo, mut hi) = if b < a { (b, a) } else { (a, b) };
    let lo_positive = f(lo) > R::ZERO;
    let mut rest = &points[2..];
    let seed = seed.filter(|&s| Real::is_finite(s) && lo < s && s < hi);
    let place = |x: R, lo: &mut R, hi: &mut R| {
        assert!(
            Real::is_finite(x) && *lo < x && x < *hi,
            "{x:?} not inside [{lo:?}, {hi:?}]"
        );
        let v = f(x);
        if (v > R::ZERO) == lo_positive {
            *lo = x;
        } else {
            *hi = x;
        }
    };
    if let Some(s) = seed {
        assert_eq!(rest[0], s, "the seed is the third evaluation");
        place(s, &mut lo, &mut hi);
        rest = &rest[1..];
    }
    let mut widths: Vec<R> = Vec::new();
    for (j, &x) in rest.iter().enumerate() {
        let h = Real::scale(hi, 0.5) - Real::scale(lo, 0.5);
        if j >= 4 && h > Real::scale(widths[j - 4], 0.5) {
            let m = Real::scale(lo, 0.5) + Real::scale(hi, 0.5);
            assert_eq!(x, m, "iteration {}: a forced bisection", j + 1);
        }
        widths.push(h);
        place(x, &mut lo, &mut hi);
    }
}

/// Check one run with the default cap (and, when `cap` is given, the same run with that cap).
fn check_run<R: Real>(
    f: impl Fn(R) -> R + Copy,
    df: impl Fn(R) -> R + Copy,
    a: R,
    b: R,
    seed: Option<R>,
    tol: Tolerance<R>,
    cap: Option<u32>,
) {
    let opts = Options {
        tol,
        ..Options::default()
    };
    let mut points = Vec::new();
    let r = newton_bracketed(
        |x: R| {
            points.push(x);
            (f(x), df(x))
        },
        a,
        b,
        seed,
        &opts,
    );
    check_window_rule(&points, f, a, b, seed);
    let n = exact_n(a, b, &tol);
    assert!(
        matches!(
            r.termination,
            Termination::BracketWidth | Termination::ExactZero
        ),
        "a {a:?} b {b:?} seed {seed:?} tol {tol:?}: {}",
        summary(&r)
    );
    assert!(r.evaluations <= newton_bound(n), "N = {n}: {}", summary(&r));
    assert!(
        newton_bound(n) <= r.cap && r.cap <= newton_bound(n + 1),
        "N = {n}: {}",
        summary(&r)
    );
    if r.termination == Termination::BracketWidth {
        assert_sign_change(f, &r);
        // hi − lo ≤ 2δ(x̂), exactly, up to the rounding of the solver's δ and half width.
        let width = big(r.bracket.hi).sub(&big(r.bracket.lo), P, RM);
        let delta = big(tol.delta(r.root));
        let limit = delta.mul(&big(R::TWO + R::TWO * R::EPSILON), P, RM);
        assert!(width.cmp(&limit).unwrap() <= 0, "{}", summary(&r));
    }
    if let Some(cap) = cap {
        let capped = newton_bracketed(
            |x| (f(x), df(x)),
            a,
            b,
            seed,
            &Options {
                max_evals: Some(cap),
                ..opts
            },
        );
        if capped.converged() {
            assert!(capped.evaluations <= cap);
            assert_eq!((capped.root, capped.termination), (r.root, r.termination));
        } else {
            assert_eq!(
                capped.termination,
                Termination::IterationCap,
                "{}",
                summary(&capped)
            );
            assert_eq!(capped.evaluations, cap);
            if cap >= 2 {
                let b = capped.bracket;
                assert!(
                    (b.f_lo < R::ZERO) != (b.f_hi < R::ZERO),
                    "{}",
                    summary(&capped)
                );
            }
        }
    }
}

/// The f64 property cases: random brackets anywhere in the finite range, random tolerances,
/// seeds, shapes and derivatives.
fn f64_property(with_cap: bool) {
    run(
        CASES_F64,
        (bracket_cases(MAX_EXP_F64), any::<u32>()),
        |(((a, b, t, ea, er), (shape, deriv, s)), c)| {
            let (lo, hi) = match a.partial_cmp(&b) {
                Some(core::cmp::Ordering::Less) => (a, b),
                Some(core::cmp::Ordering::Greater) => (b, a),
                _ => return,
            };
            let r = point_at(lo, hi, t);
            let tol = Tolerance::new(
                ea.map_or(0.0, |e| 2.0_f64.powi(e)),
                er.map_or(0.0, |e| 2.0_f64.powi(e)),
            );
            let cap = with_cap.then(|| c % newton_bound(exact_n(a, b, &tol)));
            let (f, df) = shape_fn(shape, r);
            let seed = s.map(|s| seed_at(lo, hi, s));
            check_run(f, supplied(deriv, df), a, b, seed, tol, cap);
        },
    );
}

/// The double-double property cases: as for f64, with double-word ends, roots and seeds.
fn dd_property(with_cap: bool) {
    let tail = (-1.0_f64..1.0, 54_i32..=110);
    run(
        CASES_DD,
        (bracket_cases(MAX_EXP_DD), tail.clone(), tail, any::<u32>()),
        |(((a, b, t, ea, er), (shape, deriv, s)), (ta, ka), (tb, kb), c)| {
            let a = Dd::from_parts(a, a * ta * 2.0_f64.powi(-ka));
            let b = Dd::from_parts(b, b * tb * 2.0_f64.powi(-kb));
            if a == b || !Real::is_finite(a) || !Real::is_finite(b) {
                return;
            }
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let r = point_at(lo, hi, t);
            let tol = Tolerance::new(
                Dd::from_f64(ea.map_or(0.0, |e| 2.0_f64.powi(e))),
                Dd::from_f64(er.map_or(0.0, |e| 2.0_f64.powi(e))),
            );
            let cap = with_cap.then(|| c % newton_bound(exact_n(a, b, &tol)));
            let (f, df) = shape_fn(shape, r);
            let seed = s.map(|s| seed_at(lo, hi, s));
            check_run(f, supplied(deriv, df), a, b, seed, tol, cap);
        },
    );
}

/// The core promise for safeguarded Newton: on random valid brackets, tolerances and seeds, with
/// smooth, step and triple-root functions and correct, lying, zero, NaN and infinite derivatives,
/// in f64, a run with the default cap never reaches it, uses at most 5(N + 2) + 4 evaluations,
/// evaluates f only at finite points strictly inside the current bracket, keeps the window rule,
/// and (ending by width) reports a sign change of f at its ends and a width at most 2δ(x̂).
///
/// Verifies: NUM-014, NUM-013
#[test]
fn newton_default_cap_is_never_reached_f64() {
    f64_property(false);
}

/// As `newton_default_cap_is_never_reached_f64`, in double-double.
///
/// Verifies: NUM-014, NUM-013
#[test]
fn newton_default_cap_is_never_reached_double_double() {
    dd_property(false);
}

/// With a random cap below 5(N + 2) + 4, every Newton run either converges within the cap or
/// reports the cap with evaluations equal to it and a bracket holding a sign change, in f64.
///
/// Verifies: NUM-014
#[test]
fn newton_caller_caps_are_reported_f64() {
    f64_property(true);
}

/// As `newton_caller_caps_are_reported_f64`, in double-double.
///
/// Verifies: NUM-014
#[test]
fn newton_caller_caps_are_reported_double_double() {
    dd_property(true);
}
