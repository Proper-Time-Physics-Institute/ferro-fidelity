// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! API-003, NUM-014, NUM-012: the behaviour of Brent's method (`brent`, Brent 1971) on every
//! input, in f64 and double-double.
//!
//! * The specification rows of `tests/vectors/root-finding.toml` that apply to every solver (even
//!   root, exact zero at an end, NaN at an end, an infinite end); the rows written for bisection
//!   only (NaN inside, the caller's cap of 10) have Brent counterparts here without a count.
//! * The API rules of ADR-0009: ends in either order, `a == b`, the residual tolerance, caps below
//!   three evaluations, infinite function values (signs, never interpolated), the widest bracket.
//! * Property tests on random valid brackets and tolerances: with the default cap a run never
//!   reaches the cap and uses at most 2(N + 1)² + 2 evaluations, the default cap being
//!   2(N̂ + 1)² + 2 with N ≤ N̂ ≤ N + 1; f is evaluated only at finite points of the bracket; a run that ends by bracket width reports a sign change of f at its ends
//!   and a width at most 2δ(x̂) (NUM-012); with a random cap below 4(N + 4) (far below the default
//!   cap, so that many runs reach it), a run either
//!   converges within it or reports the cap with evaluations equal to it and a bracket holding a
//!   sign change (NUM-014).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap is a test failure"
)]

mod common;

use common::{Bound, P, RM, big, exact_n, p05, summary};
use ferro_fidelity_roots::{
    DoubleDouble, Options, Real, RootResult, Termination, Tolerance, brent,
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
/// The root 0.5 of x − 0.5, inside the hole, so that the first interior point lands in it.
const HOLE_ROOT: f64 = 0.5; // lint: allow-literal(a root inside the NaN hole 0.4 < x < 0.6)
/// Bracket end 1.5 of problem 5 (as in ROOTS-CAP-BISECT-EVALS).
const END_1_5: f64 = 1.5; // lint: allow-literal(bracket [0, 1.5] of ROOTS-CAP-BISECT-EVALS)
/// Bracket end 2.5 of the even root (ROOTS-EVEN-ROOT-EVALS).
const END_2_5: f64 = 2.5; // lint: allow-literal(bracket [0, 2.5] of ROOTS-EVEN-ROOT-EVALS)

/// The guaranteed bound and default cap of Brent's method, `2(N + 1)² + 2`
/// (ROOTS-BOUND-BRENT-EVALS).
fn brent_bound(n: u32) -> u32 {
    2 * (n + 1) * (n + 1) + 2
}

/// The range of the random caller caps, `4(N + 4)`: the default cap 2(N + 1)² + 2 is so loose
/// that a cap drawn below it would almost never be reached, while typical runs need fewer than
/// N + 4 evaluations and slow ones (triple roots, steps) a few times more.
fn capped_range(n: u32) -> u32 {
    4 * (n + 4)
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
    let r = brent(f, a, b, &Options::default());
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
fn brent_even_root_is_an_invalid_bracket() {
    even_root::<f64>();
    even_root::<Dd>();
}

fn exact_endpoint<R: Real>() {
    let r = brent(|x: R| x, R::ZERO, R::ONE, &Options::default());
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
fn brent_exact_zero_at_an_end() {
    exact_endpoint::<f64>();
    exact_endpoint::<Dd>();
}

fn nan_endpoint<R: Real>() {
    let (a, b) = (-R::ONE, R::TWO);
    let r = brent(|x: R| Real::ln(x), a, b, &Options::default());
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
fn brent_nan_at_an_end() {
    nan_endpoint::<f64>();
    nan_endpoint::<Dd>();
}

fn non_finite_end<R: Real>() {
    let inf = R::from_f64(f64::INFINITY);
    let nan = R::from_f64(f64::NAN);
    let expect = Bound::load("ROOTS-INVALID-INFINITE-ENDPOINT-EVALS").count();
    let mut calls = 0_u32;
    for (a, b) in [
        (-inf, R::ONE),
        (R::ZERO, inf),
        (nan, R::ONE),
        (R::ZERO, nan),
    ] {
        let r = brent(
            |x: R| {
                calls += 1;
                x
            },
            a,
            b,
            &Options::default(),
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
fn brent_non_finite_end_is_rejected_before_evaluating() {
    non_finite_end::<f64>();
    non_finite_end::<Dd>();
}

fn nan_interior<R: Real>() {
    let (hole_lo, hole_hi, c) = (
        R::from_f64(HOLE_LO),
        R::from_f64(HOLE_HI),
        R::from_f64(HOLE_ROOT),
    );
    let f = move |x: R| {
        if hole_lo < x && x < hole_hi {
            R::from_f64(f64::NAN)
        } else {
            x - c
        }
    };
    let (a, b) = (R::ZERO, R::ONE);
    let r = brent(f, a, b, &Options::default());
    assert_eq!(
        r.termination,
        Termination::NanEncountered,
        "{}",
        summary(&r)
    );
    // The first interior point, the secant point 0.5, is in the hole: the last bracket with known
    // signs is the input, reported with its end values, and last_x is the point that gave NaN.
    assert_eq!(r.evaluations, 3);
    assert!(hole_lo < r.last_x && r.last_x < hole_hi);
    assert_eq!((r.bracket.lo, r.bracket.hi), (a, b));
    assert_eq!((r.bracket.f_lo, r.bracket.f_hi), (f(a), f(b)));
    assert!(!r.converged());
}

/// NaN inside the bracket (the Brent counterpart of ROOTS-NAN-INTERIOR-BISECT-EVALS): the run
/// stops at the first NaN, reporting the last bracket with known signs.
///
/// Verifies: API-003, NUM-014
#[test]
fn brent_nan_inside_reports_the_last_valid_bracket() {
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
    let r = brent(p05::<R>, a, b, &opts);
    let free = brent(p05::<R>, a, b, &Options::default());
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

/// A caller's cap below the evaluations a run needs (the Brent counterpart of
/// ROOTS-CAP-BISECT-EVALS) stops the run at the cap and reports the bracket reached, with a sign
/// change of f at its ends; a cap the run does not reach changes nothing.
///
/// Verifies: API-003, NUM-014
#[test]
fn brent_caller_cap_is_reported_with_the_bracket_reached() {
    let row = Bound::load("ROOTS-CAP-BISECT-EVALS").count();
    for cap in 0..=row {
        capped::<f64>(cap);
        capped::<Dd>(cap);
    }
}

// --- API rules ---------------------------------------------------------------------------------

fn swapped<R: Real>() {
    let f = |x: R| x * x - R::TWO;
    let opts = Options::default();
    let ab = brent(f, R::ONE, R::TWO, &opts);
    let ba = brent(f, R::TWO, R::ONE, &opts);
    assert_eq!(ab, ba);
    assert!(ab.converged(), "{}", summary(&ab));
}

/// The bracket ends may come in either order and give the same result (API-003).
///
/// Verifies: API-003
#[test]
fn brent_ends_in_either_order_give_the_same_result() {
    swapped::<f64>();
    swapped::<Dd>();
}

fn equal_ends<R: Real>() {
    let r = brent(|x: R| x - R::ONE, R::TWO, R::TWO, &Options::default());
    assert_eq!(
        (r.termination, r.evaluations),
        (Termination::InvalidBracket, 1)
    );
    assert_no_root(&r, R::TWO, R::TWO);
    let r = brent(|x: R| x - R::ONE, R::ONE, R::ONE, &Options::default());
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
fn brent_equal_ends() {
    equal_ends::<f64>();
    equal_ends::<Dd>();
}

fn residual<R: Real>() {
    let f = |x: R| x * x - R::TWO;
    let f_tol = R::from_f64(2.0_f64.powi(-20));
    let opts = Options {
        f_tol,
        ..Options::default()
    };
    let r = brent(f, R::ONE, R::TWO, &opts);
    assert_eq!(r.termination, Termination::Residual, "{}", summary(&r));
    assert!(Real::abs(r.f_root) <= f_tol && r.f_root == f(r.root));
    assert_sign_change(f, &r);
    let full = brent(f, R::ONE, R::TWO, &Options::default());
    assert!(r.evaluations < full.evaluations);
    assert!(full.converged() && full.termination != Termination::Residual);
    for f_tol in [-R::ONE, R::from_f64(f64::NAN)] {
        assert_eq!(brent(f, R::ONE, R::TWO, &Options { f_tol, ..opts }), full);
    }
}

/// A run stops on the residual only when the caller gives `f_tol > 0`, and then reports
/// `|f(x̂)| ≤ f_tol` (NUM-014).
///
/// Verifies: NUM-014, API-003
#[test]
fn brent_residual_only_when_asked() {
    residual::<f64>();
    residual::<Dd>();
}

fn tiny_caps<R: Real>() {
    let f = |x: R| x - R::from_f64(HOLE_LO);
    let at = |cap| {
        brent(
            f,
            R::ZERO,
            R::ONE,
            &Options {
                max_evals: Some(cap),
                ..Options::default()
            },
        )
    };
    let r = at(0);
    assert_eq!(
        (r.termination, r.evaluations, r.cap),
        (Termination::IterationCap, 0, 0)
    );
    assert_no_root(&r, R::ZERO, R::ONE);
    let r = at(1);
    assert_eq!(
        (r.termination, r.evaluations),
        (Termination::IterationCap, 1)
    );
    assert_no_root(&r, R::ZERO, R::ONE);
    let r = at(2);
    assert_eq!(
        (r.termination, r.evaluations),
        (Termination::IterationCap, 2)
    );
    // x̂ is the end with the smaller |f|: |f(0)| = 0.4 < |f(1)| = 0.6.
    assert_eq!(r.root, R::ZERO);
}

/// Caps of 0, 1 and 2 evaluations are reported as the cap, never as convergence.
///
/// Verifies: NUM-014, API-003
#[test]
fn brent_caps_below_three_evaluations() {
    tiny_caps::<f64>();
    tiny_caps::<Dd>();
}

fn infinite_values<R: Real>() {
    // A pole with the exact sign change at 1, where f is +∞: infinite values are signs and take no
    // part in interpolation.
    let f = |x: R| {
        if x == R::ONE {
            R::from_f64(f64::INFINITY)
        } else {
            R::ONE / (x - R::ONE)
        }
    };
    let r = brent(f, R::ZERO, R::from_f64(END_2_5), &Options::default());
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
    assert!(r.evaluations <= r.cap);
    assert_sign_change(f, &r);
    // Infinite values at both ends: every step is a bisection until finite values appear.
    let g = |x: R| {
        if x < R::from_f64(HOLE_LO) {
            R::from_f64(f64::NEG_INFINITY)
        } else if x > R::from_f64(HOLE_HI) {
            R::from_f64(f64::INFINITY)
        } else {
            x - R::HALF
        }
    };
    let r = brent(g, R::ZERO, R::ONE, &Options::default());
    assert!(r.converged(), "{}", summary(&r));
    assert!(r.evaluations <= r.cap);
}

/// Infinite function values are signs like any other but never enter an interpolation: a step
/// that would use one is a bisection (ADR-0009).
///
/// Verifies: API-003, NUM-012
#[test]
fn brent_infinite_values_are_signs() {
    infinite_values::<f64>();
    infinite_values::<Dd>();
}

/// The widest finite bracket, [−MAX, MAX], is solved without overflow, with the default cap
/// 2(N̂ + 1)² + 2.
///
/// Verifies: NUM-014, API-003
#[test]
fn brent_widest_bracket_without_overflow() {
    let r = brent(|x: f64| x - 1.0, -f64::MAX, f64::MAX, &Options::default());
    assert!(r.converged(), "{}", summary(&r));
    let n = exact_n(-f64::MAX, f64::MAX, &Tolerance::default());
    assert!(brent_bound(n) <= r.cap && r.cap <= brent_bound(n + 1));
    assert!(r.evaluations <= brent_bound(n));
    let r = brent(
        |x: Dd| if x < Dd::ONE { -Dd::ONE } else { Dd::ONE },
        Dd::from_f64(-f64::MAX),
        Dd::from_f64(f64::MAX),
        &Options::default(),
    );
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
    assert!(r.evaluations <= r.cap);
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

/// The test functions of the property tests.
#[derive(Debug, Clone, Copy)]
enum Shape {
    /// `x − r`.
    Linear,
    /// `−1` below r, `1` from r on.
    Step,
    /// `(x − r)³` (`x − r` far from r), a triple root: interpolation converges slowly and the
    /// safeguards act.
    Cubic,
    /// `(x − r)/(1 + |x − r|)`, bounded and nonlinear.
    Saturating,
}

/// Random bracket ends with exponents up to `e_max`, a parameter t in [0, 1] for the root, the
/// tolerance exponents (absent = zero, which means the floor) and the shape of f.
fn bracket_cases(
    e_max: i32,
) -> impl Strategy<Value = (f64, f64, f64, Option<i32>, Option<i32>, Shape)> {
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
        prop_oneof![
            Just(Shape::Linear),
            Just(Shape::Step),
            Just(Shape::Cubic),
            Just(Shape::Saturating)
        ],
    )
}

/// The root `lo(1 − t) + t·hi`, clamped into `[lo, hi]`.
fn root_at<R: Real>(lo: R, hi: R, t: f64) -> R {
    let t = R::from_f64(t);
    let r = lo * (R::ONE - t) + hi * t;
    Real::min(Real::max(r, lo), hi)
}

/// f of `shape` with its sign change at `r`.
fn shape_fn<R: Real>(shape: Shape, r: R) -> impl Fn(R) -> R + Copy {
    move |x: R| {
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
    }
}

/// Check one run with the default cap (and, when `cap` is given, the same run with that cap).
fn check_run<R: Real>(f: impl Fn(R) -> R + Copy, a: R, b: R, tol: Tolerance<R>, cap: Option<u32>) {
    let opts = Options {
        tol,
        ..Options::default()
    };
    let mut calls_inside = true;
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let r = brent(
        |x: R| {
            calls_inside &= Real::is_finite(x) && lo <= x && x <= hi;
            f(x)
        },
        a,
        b,
        &opts,
    );
    assert!(
        calls_inside,
        "a {a:?} b {b:?}: f called outside the bracket"
    );
    let n = exact_n(a, b, &tol);
    assert!(
        matches!(
            r.termination,
            Termination::BracketWidth | Termination::ExactZero
        ),
        "a {a:?} b {b:?} tol {tol:?}: {}",
        summary(&r)
    );
    assert!(r.evaluations <= brent_bound(n), "N = {n}: {}", summary(&r));
    assert!(
        brent_bound(n) <= r.cap && r.cap <= brent_bound(n + 1),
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
        let capped = brent(
            f,
            a,
            b,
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

/// The f64 property cases: random brackets anywhere in the finite range, random tolerances, the
/// four shapes.
fn f64_property(with_cap: bool) {
    run(
        CASES_F64,
        (bracket_cases(MAX_EXP_F64), any::<u32>()),
        |((a, b, t, ea, er, shape), c)| {
            let (lo, hi) = match a.partial_cmp(&b) {
                Some(core::cmp::Ordering::Less) => (a, b),
                Some(core::cmp::Ordering::Greater) => (b, a),
                _ => return,
            };
            let r = root_at(lo, hi, t);
            let tol = Tolerance::new(
                ea.map_or(0.0, |e| 2.0_f64.powi(e)),
                er.map_or(0.0, |e| 2.0_f64.powi(e)),
            );
            let cap = with_cap.then(|| c % capped_range(exact_n(a, b, &tol)));
            check_run(shape_fn(shape, r), a, b, tol, cap);
        },
    );
}

/// The double-double property cases: as for f64, with double-word ends and roots.
fn dd_property(with_cap: bool) {
    let tail = (-1.0_f64..1.0, 54_i32..=110);
    run(
        CASES_DD,
        (bracket_cases(MAX_EXP_DD), tail.clone(), tail, any::<u32>()),
        |((a, b, t, ea, er, shape), (ta, ka), (tb, kb), c)| {
            let a = Dd::from_parts(a, a * ta * 2.0_f64.powi(-ka));
            let b = Dd::from_parts(b, b * tb * 2.0_f64.powi(-kb));
            if a == b || !Real::is_finite(a) || !Real::is_finite(b) {
                return;
            }
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let r = root_at(lo, hi, t);
            let tol = Tolerance::new(
                Dd::from_f64(ea.map_or(0.0, |e| 2.0_f64.powi(e))),
                Dd::from_f64(er.map_or(0.0, |e| 2.0_f64.powi(e))),
            );
            let cap = with_cap.then(|| c % capped_range(exact_n(a, b, &tol)));
            check_run(shape_fn(shape, r), a, b, tol, cap);
        },
    );
}

/// The core promise for Brent: on random valid brackets and tolerances, in f64, a run with the
/// default cap never reaches it, uses at most 2(N + 1)² + 2 evaluations, evaluates f only at finite
/// points of the bracket, and (ending by width) reports a sign change of f at its ends and a width
/// at most 2δ(x̂).
///
/// Verifies: NUM-014, NUM-012
#[test]
fn brent_default_cap_is_never_reached_f64() {
    f64_property(false);
}

/// As `brent_default_cap_is_never_reached_f64`, in double-double.
///
/// Verifies: NUM-014, NUM-012
#[test]
fn brent_default_cap_is_never_reached_double_double() {
    dd_property(false);
}

/// With a random cap below 4(N + 4) (see [`capped_range`]), every Brent run either converges within the cap or
/// reports the cap with evaluations equal to it and a bracket holding a sign change, in f64.
///
/// Verifies: NUM-014
#[test]
fn brent_caller_caps_are_reported_f64() {
    f64_property(true);
}

/// As `brent_caller_caps_are_reported_f64`, in double-double.
///
/// Verifies: NUM-014
#[test]
fn brent_caller_caps_are_reported_double_double() {
    dd_property(true);
}
