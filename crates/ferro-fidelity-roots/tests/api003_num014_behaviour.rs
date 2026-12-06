// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! API-003, NUM-014, NUM-012: the behaviour of bisection on every input, in f64 and
//! double-double.
//!
//! * The exact specification rows of `tests/vectors/root-finding.toml` (even root, exact zero at an
//!   end, NaN at an end, NaN inside, the caller's cap, an infinite end).
//! * The API rules of ADR-0009: ends in either order, `a == b`, the residual tolerance, caps below
//!   two evaluations.
//! * Property tests on random valid brackets and tolerances: with the default cap a run never
//!   reaches the cap and uses at most N + 4 evaluations (the core promise: never silently hit a
//!   cap); a run that ends by bracket width reports a sign change of f at its ends and a width at
//!   most 2δ(x̂) (NUM-012); with a random cap below the default, a run either converges within it or
//!   reports the cap with evaluations equal to it and a bracket holding a sign change (NUM-014).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    reason = "test file: a failed unwrap is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::{Bound, P, P_EXACT, RM, big, big_f64, exact_n, p05, summary};
use ferro_fidelity_roots::{
    Bracket, DoubleDouble, Options, Real, RootResult, Termination, Tolerance, bisect,
};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

type Dd = DoubleDouble;

/// Cases of the f64 property tests.
const CASES_F64: u32 = 1024; // lint: allow-literal(proptest case count, not physical)
/// Cases of the double-double property tests.
const CASES_DD: u32 = 512;
/// Lower end 0.4 of the NaN hole of ROOTS-NAN-INTERIOR-BISECT-EVALS.
const HOLE_LO: f64 = 0.4; // lint: allow-literal(NaN hole 0.4 < x < 0.6 of ROOTS-NAN-INTERIOR-BISECT-EVALS)
/// Upper end 0.6 of the NaN hole.
const HOLE_HI: f64 = 0.6; // lint: allow-literal(NaN hole 0.4 < x < 0.6 of ROOTS-NAN-INTERIOR-BISECT-EVALS)
/// The root 0.3 of x − 0.3 outside the hole.
const HOLE_ROOT: f64 = 0.3; // lint: allow-literal(f(x) = x - 0.3 of ROOTS-NAN-INTERIOR-BISECT-EVALS)
/// Bracket end 1.5 of the capped run (ROOTS-CAP-BISECT-EVALS).
const END_1_5: f64 = 1.5; // lint: allow-literal(bracket [0, 1.5] of ROOTS-CAP-BISECT-EVALS)
/// Bracket end 2.5 of the even root (ROOTS-EVEN-ROOT-EVALS).
const END_2_5: f64 = 2.5; // lint: allow-literal(bracket [0, 2.5] of ROOTS-EVEN-ROOT-EVALS)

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

/// The result has no estimate and reports `bracket` (NaN where an end was not evaluated).
fn assert_no_root<R: Real>(r: &RootResult<R>, lo: R, hi: R) {
    assert!(is_nan(r.root) && is_nan(r.f_root), "{}", summary(r));
    assert_eq!(r.bracket.lo.to_parts(), lo.to_parts());
    assert_eq!(r.bracket.hi.to_parts(), hi.to_parts());
}

// --- specification rows -----------------------------------------------------------------------

fn even_root<R: Real>() {
    let f = |x: R| (x - R::ONE) * (x - R::ONE);
    let (a, b) = (R::ZERO, R::from_f64(END_2_5));
    let r = bisect(f, a, b, &Options::default());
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
fn even_root_is_an_invalid_bracket() {
    even_root::<f64>();
    even_root::<Dd>();
}

fn exact_endpoint<R: Real>() {
    let r = bisect(|x: R| x, R::ZERO, R::ONE, &Options::default());
    assert_eq!(r.termination, Termination::ExactZero, "{}", summary(&r));
    assert!(r.converged());
    assert_eq!(r.root, R::ZERO);
    assert_eq!(r.f_root, R::ZERO);
    let b = r.bracket;
    assert!(b.lo == R::ZERO && b.hi == R::ZERO && b.f_lo == R::ZERO && b.f_hi == R::ZERO);
    assert_eq!(r.last_x, R::ZERO);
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
fn exact_zero_at_an_end() {
    exact_endpoint::<f64>();
    exact_endpoint::<Dd>();
}

fn nan_endpoint<R: Real>() {
    let (a, b) = (-R::ONE, R::TWO);
    let r = bisect(|x: R| Real::ln(x), a, b, &Options::default());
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
fn nan_at_an_end() {
    nan_endpoint::<f64>();
    nan_endpoint::<Dd>();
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
    let (a, b) = (-R::ONE, R::TWO);
    let r = bisect(f, a, b, &Options::default());
    assert_eq!(
        r.termination,
        Termination::NanEncountered,
        "{}",
        summary(&r)
    );
    assert_eq!(
        r.evaluations,
        Bound::load("ROOTS-NAN-INTERIOR-BISECT-EVALS").count()
    );
    let expect = Bracket {
        lo: a,
        hi: b,
        f_lo: f(a),
        f_hi: f(b),
    };
    assert_eq!(r.bracket, expect);
    assert_eq!(r.last_x, R::HALF);
    // x̂ is the end with the smaller |f|: |f(−1)| = 1.3 < |f(2)| = 1.7.
    assert_eq!(r.root, a);
    assert_eq!(r.f_root, f(a));
}

/// ROOTS-NAN-INTERIOR-BISECT-EVALS: NaN for 0.4 < x < 0.6, x − 0.3 otherwise, on [−1, 2]: the
/// first midpoint 0.5 gives NaN after 3 evaluations; the last bracket with known signs, [−1, 2],
/// is reported with its end values.
///
/// Verifies: API-003, NUM-014
#[test]
fn nan_inside_reports_the_last_valid_bracket() {
    nan_interior::<f64>();
    nan_interior::<Dd>();
}

fn capped<R: Real>() {
    let evals = Bound::load("ROOTS-CAP-BISECT-EVALS");
    let opts = Options {
        tol: Tolerance::new(R::ZERO, R::ZERO),
        f_tol: R::ZERO,
        max_evals: Some(evals.count()),
    };
    let (a, b) = (R::ZERO, R::from_f64(END_1_5));
    let r = bisect(p05::<R>, a, b, &opts);
    assert_eq!(r.termination, Termination::IterationCap, "{}", summary(&r));
    assert!(!r.converged());
    assert_eq!(r.evaluations, evals.count());
    assert_eq!(r.cap, evals.count());
    let br = r.bracket;
    assert_eq!(br.f_lo, p05(br.lo));
    assert_eq!(br.f_hi, p05(br.hi));
    assert!(br.f_lo < R::ZERO && br.f_hi > R::ZERO);
    Bound::load("ROOTS-CAP-BISECT-WIDTH").check((br.hi - br.lo).to_f64());
    // The default cap for the same run is far above (N > 50).
    let free = bisect(p05::<R>, a, b, &Options::default());
    assert!(free.cap > r.cap && free.converged(), "{}", summary(&free));
}

/// ROOTS-CAP-BISECT-EVALS, ROOTS-CAP-BISECT-WIDTH: sin x − 0.5 on [0, 1.5] with tolerances clamped
/// to the floors and the caller's cap 10 stops at the cap after 2 ends and 8 midpoints, reporting
/// the bracket reached, 1.5·2⁻⁸ wide, with its end values.
///
/// Verifies: API-003, NUM-014
#[test]
fn caller_cap_is_reported_with_the_bracket_reached() {
    capped::<f64>();
    capped::<Dd>();
}

fn non_finite_end<R: Real>() {
    let inf = R::from_f64(f64::INFINITY);
    let nan = R::from_f64(f64::NAN);
    let expect = Bound::load("ROOTS-INVALID-INFINITE-ENDPOINT-EVALS").count();
    let mut calls = 0_u32;
    let r = bisect(
        |x: R| {
            calls += 1;
            x
        },
        -inf,
        R::ONE,
        &Options::default(),
    );
    assert_eq!(r.termination, Termination::InvalidBracket);
    assert_eq!(r.evaluations, expect);
    assert_no_root(&r, -inf, R::ONE);
    assert!(is_nan(r.bracket.f_lo) && is_nan(r.bracket.f_hi) && is_nan(r.last_x));
    for (a, b) in [(R::ZERO, inf), (nan, R::ONE), (R::ZERO, nan)] {
        let r = bisect(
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
    }
    assert_eq!(calls, 0);
}

/// ROOTS-INVALID-INFINITE-ENDPOINT-EVALS: an infinite (or NaN) end is rejected before any
/// evaluation.
///
/// Verifies: API-003, NUM-014
#[test]
fn non_finite_end_is_rejected_before_evaluating() {
    non_finite_end::<f64>();
    non_finite_end::<Dd>();
}

// --- API rules ---------------------------------------------------------------------------------

fn swapped<R: Real>() {
    let f = |x: R| x * x - R::TWO;
    let opts = Options::default();
    let ab = bisect(f, R::ONE, R::TWO, &opts);
    let ba = bisect(f, R::TWO, R::ONE, &opts);
    assert_eq!(ab, ba);
    assert!(ab.converged(), "{}", summary(&ab));
}

/// The bracket ends may come in either order and give the same result (API-003).
///
/// Verifies: API-003
#[test]
fn ends_in_either_order_give_the_same_result() {
    swapped::<f64>();
    swapped::<Dd>();
}

fn check_equal_ends<R: Real>() {
    let r = bisect(|x: R| x - R::ONE, R::TWO, R::TWO, &Options::default());
    assert_eq!(r.termination, Termination::InvalidBracket);
    assert_eq!(r.evaluations, 1);
    assert_no_root(&r, R::TWO, R::TWO);
    assert_eq!(r.bracket.f_lo, R::ONE);
    let r = bisect(|x: R| x - R::ONE, R::ONE, R::ONE, &Options::default());
    assert_eq!(r.termination, Termination::ExactZero);
    assert_eq!((r.root, r.evaluations), (R::ONE, 1));
}

/// `a == b` with `f(a) ≠ 0` is an invalid bracket after one evaluation; with `f(a) = 0` an exact
/// zero (ADR-0009).
///
/// Verifies: API-003, NUM-014
#[test]
fn equal_ends() {
    check_equal_ends::<f64>();
    check_equal_ends::<Dd>();
}

fn exact_zero_inside_and_at_b<R: Real>() {
    // −0 counts as zero (either signed zero).
    let r = bisect(|x: R| -x, R::ONE, R::ZERO, &Options::default());
    assert_eq!(r.termination, Termination::ExactZero);
    assert_eq!((r.root, r.evaluations), (R::ZERO, 2));
    let r = bisect(|x: R| x, -R::ONE, R::ONE, &Options::default());
    assert_eq!(r.termination, Termination::ExactZero);
    assert_eq!((r.root, r.evaluations, r.last_x), (R::ZERO, 3, R::ZERO));
    let b = r.bracket;
    assert!(b.lo == R::ZERO && b.hi == R::ZERO);
}

/// An exact zero at `b` or at a midpoint ends the run with the bracket `[x̂, x̂]`.
///
/// Verifies: API-003, NUM-014
#[test]
fn exact_zero_at_b_and_inside() {
    exact_zero_inside_and_at_b::<f64>();
    exact_zero_inside_and_at_b::<Dd>();
}

fn residual<R: Real>() {
    let f = |x: R| x * x - R::TWO;
    let f_tol = R::from_f64(2.0_f64.powi(-20));
    let opts = Options {
        f_tol,
        ..Options::default()
    };
    let r = bisect(f, R::ONE, R::TWO, &opts);
    assert_eq!(r.termination, Termination::Residual, "{}", summary(&r));
    assert!(r.converged());
    assert!(Real::abs(r.f_root) <= f_tol);
    assert_eq!(r.f_root, f(r.root));
    let b = r.bracket;
    assert!(b.f_lo < R::ZERO && b.f_hi > R::ZERO);
    let full = bisect(f, R::ONE, R::TWO, &Options::default());
    assert!(r.evaluations < full.evaluations);
    assert!(full.converged() && full.termination != Termination::Residual);
    // A residual met at an end before the bracket exists: x̂ = a.
    let r = bisect(
        f,
        R::TWO,
        R::from_f64(f64::MAX),
        &Options {
            f_tol: R::TWO,
            ..opts
        },
    );
    assert_eq!(
        (r.termination, r.root, r.evaluations),
        (Termination::Residual, R::TWO, 1)
    );
    // A negative or NaN f_tol never stops on the residual.
    for f_tol in [-R::ONE, R::from_f64(f64::NAN)] {
        let r = bisect(f, R::ONE, R::TWO, &Options { f_tol, ..opts });
        assert_eq!(r, full);
    }
}

/// A run stops on the residual only when the caller gives `f_tol > 0`, and then reports
/// `|f(x̂)| ≤ f_tol` (NUM-014).
///
/// Verifies: NUM-014, API-003
#[test]
fn residual_only_when_asked() {
    residual::<f64>();
    residual::<Dd>();
}

fn tiny_caps<R: Real>() {
    let f = |x: R| x - R::HALF;
    let at = |cap| {
        bisect(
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
    assert_eq!(r.bracket.f_lo, -R::HALF);
    assert!(is_nan(r.bracket.f_hi));
    let r = at(2);
    assert_eq!(
        (r.termination, r.evaluations),
        (Termination::IterationCap, 2)
    );
    assert_eq!(r.root, R::ZERO);
}

/// Caps of 0, 1 and 2 evaluations are reported as the cap, never as convergence.
///
/// Verifies: NUM-014, API-003
#[test]
fn caps_below_two_evaluations() {
    tiny_caps::<f64>();
    tiny_caps::<Dd>();
}

/// `Termination` is `#[non_exhaustive]` and is matched with a wildcard arm; `converged` is true
/// exactly for the three converged reasons.
///
/// Verifies: API-003
#[test]
fn termination_reasons() {
    let r = bisect(|x: f64| x, -1.0, 1.0, &Options::default());
    let text = match r.termination {
        Termination::BracketWidth => "width",
        Termination::ExactZero => "zero",
        _ => "other",
    };
    assert_eq!(text, "zero");
    let mut r = r;
    for (t, ok) in [
        (Termination::BracketWidth, true),
        (Termination::Residual, true),
        (Termination::ExactZero, true),
        (Termination::IterationCap, false),
        (Termination::InvalidBracket, false),
        (Termination::NanEncountered, false),
    ] {
        r.termination = t;
        assert_eq!(r.converged(), ok);
    }
}

/// Tolerances below the floors are raised to them: `δ(x) = max(abs, 2⁻¹⁰²²) + max(rel,
/// EPSILON)·|x|`, also for zero, negative and NaN tolerances.
///
/// Verifies: API-003
#[test]
fn tolerance_floors() {
    for (abs, rel) in [(0.0, 0.0), (-1.0, -1.0), (f64::NAN, f64::NAN)] {
        let t = Tolerance::new(abs, rel);
        assert_eq!(t.abs_in_force(), f64::MIN_POSITIVE);
        assert_eq!(t.rel_in_force(), f64::EPSILON);
        assert_eq!(
            t.delta(-2.0),
            2.0_f64.mul_add(f64::EPSILON, f64::MIN_POSITIVE)
        );
        let d = Tolerance::new(Dd::from_f64(abs), Dd::from_f64(rel));
        assert_eq!(d.rel_in_force(), Dd::EPSILON);
        assert_eq!(d.abs_in_force(), Dd::from_f64(f64::MIN_POSITIVE));
    }
    assert_eq!(Tolerance::<f64>::default(), Tolerance::new(0.0, 0.0));
    let o = Options::<f64>::default();
    assert_eq!((o.f_tol, o.max_evals), (0.0, None));
    assert_eq!(Options::with_tol(1.0, 0.0).tol.abs, 1.0);
}

/// The widest finite bracket, [−MAX, MAX], is bisected without overflow, with the largest default
/// cap N̂ + 4 = 2050.
///
/// Verifies: NUM-014, API-003
#[test]
fn widest_bracket_without_overflow() {
    let r = bisect(|x: f64| x - 1.0, -f64::MAX, f64::MAX, &Options::default());
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
    assert_eq!(
        r.cap,
        exact_n(-f64::MAX, f64::MAX, &Tolerance::default()) + 4
    );
    let r = bisect(
        |x: Dd| if x < Dd::ONE { -Dd::ONE } else { Dd::ONE },
        Dd::from_f64(-f64::MAX),
        Dd::from_f64(f64::MAX),
        &Options::default(),
    );
    assert_eq!(r.termination, Termination::BracketWidth, "{}", summary(&r));
    assert!(r.evaluations <= r.cap);
}

/// Brackets and tolerances `[a, b, abs, rel]` (binary64 bit patterns) where the computed δ_min
/// rounds up onto the computed half width while the exact N is 1: the first is the review's
/// example, the others were constructed the same way (h = 2ᵏ exactly, abs + rel·a just below 2ᵏ
/// in exact arithmetic) and checked with exact rational arithmetic. The first estimate of N
/// returned 0 for each.
const CAP_REGRESSIONS: [[u64; 4]; 9] = [
    [
        0x3cee_e5ef_527a_88a8,
        0x3cee_e5ef_527a_90a8,
        0x39f1_a10a_d857_7540,
        0x3d40_0000_0000_0002,
    ],
    [
        0x44b6_3591_7d78_6458,
        0x44b6_3593_7d78_6458,
        0x436f_ffd3_94dd_050f,
        0x3db0_0000_0000_0001,
    ],
    [
        0x393b_a04a_10ce_272c,
        0x393b_a04a_10cf_272c,
        0x36b1_7ed7_bcc7_632a,
        0x3d90_0000_0000_0005,
    ],
    [
        0x4002_2b9b_0cc6_f7c6,
        0x4002_2b9b_10c6_f7c6,
        0x3e4f_dba8_c9e6_7210,
        0x3dc0_0000_0000_0001,
    ],
    [
        0x35b4_c4ba_42f1_9e42,
        0x35b4_c4ba_4371_9e42,
        0x33cf_d676_8b7a_1cc3,
        0x3d90_0000_0000_0008,
    ],
    [
        0x38a0_4fa4_dbac_16d6,
        0x38a0_cfa4_dbac_16d6,
        0x383f_ffff_f7d8_2d92,
        0x3df0_0000_0000_0003,
    ],
    [
        0x3030_dc12_6b80_3e48,
        0x3030_dc12_eb80_3e48,
        0x2ecf_ffff_ef23_ed94,
        0x3d00_0000_0000_0004,
    ],
    [
        0x3449_8bdb_ec47_4ca6,
        0x344a_8bdb_ec47_4ca6,
        0x33ef_ffff_ff99_d090,
        0x3db0_0000_0000_0008,
    ],
    [
        0x43c7_d176_1638_f494,
        0x43c7_d196_1638_f494,
        0x42bf_ffff_fa0b_a27a,
        0x3d40_0000_0000_0008,
    ],
];

/// The default cap N̂ + 4 never falls below N + 4 with the exact N (computed exactly with
/// astro-float), also where the computed δ_min rounds up onto the computed half width, and
/// N̂ ≤ N + 1; in double-double as well.
///
/// Verifies: NUM-014
#[test]
fn cap_estimate_never_falls_short_of_n() {
    for case in CAP_REGRESSIONS {
        let [a, b, abs, rel] = case.map(f64::from_bits);
        let tol = Tolerance::new(abs, rel);
        let n = exact_n(a, b, &tol);
        assert_eq!(n, 1, "{case:x?}");
        let r = bisect(
            |x: f64| x - b,
            a,
            b,
            &Options {
                tol,
                ..Options::default()
            },
        );
        let n_hat = r.cap - 4;
        assert!(
            n <= n_hat && n_hat <= n + 1,
            "{case:x?}: N {n}, N_hat {n_hat}"
        );
        assert!(r.evaluations <= n + 4 && r.converged(), "{}", summary(&r));
        let td = Tolerance::new(Dd::from_f64(abs), Dd::from_f64(rel));
        let (ad, bd) = (Dd::from_f64(a), Dd::from_f64(b));
        let nd = exact_n(ad, bd, &td);
        let rd = bisect(
            |x: Dd| x - bd,
            ad,
            bd,
            &Options {
                tol: td,
                ..Options::default()
            },
        );
        assert!(
            nd + 4 <= rd.cap && rd.cap <= nd + 5,
            "{case:x?}: N {nd}, cap {}",
            rd.cap
        );
    }
}

/// The oracle converts subnormal binary64 numbers exactly (`BigFloat::from_f64` alone does not).
#[test]
fn oracle_converts_subnormals_exactly() {
    let lift = 2.0_f64.powi(SUBNORMAL_LIFT_TEST);
    for x in [
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        -f64::MIN_POSITIVE / 2.0,
    ] {
        let scaled = big_f64(x, P_EXACT).mul(&BigFloat::from_f64(lift, P_EXACT), P_EXACT, RM);
        assert_eq!(
            scaled.cmp(&BigFloat::from_f64(x * lift, P_EXACT)),
            Some(0),
            "{x:e}"
        );
    }
    // [1.74e-308, 2.33e-302] (subnormal-adjacent ends, review example): N = 19 exactly.
    let (a, b) = (1.74e-308, 2.33e-302); // lint: allow-literal(bracket of the review's subnormal-end example)
    let n = exact_n(a, b, &Tolerance::default());
    let r = bisect(|x: f64| x - b, a, b, &Options::default());
    assert!(n + 4 <= r.cap && r.cap <= n + 5, "N {n}, cap {}", r.cap);
}

/// Infinite tolerances are lowered to `TOL_MAX`: `rel = +∞` no longer gives `δ(0) = ∞·0 = NaN`,
/// and every run converges within the default cap.
///
/// Verifies: API-003, NUM-014
#[test]
fn infinite_tolerances_are_clamped() {
    let inf = f64::INFINITY;
    for (abs, rel) in [(0.0, inf), (inf, 0.0), (inf, inf)] {
        let tol = Tolerance::new(abs, rel);
        assert!(tol.abs_in_force().is_finite() && tol.rel_in_force().is_finite());
        assert!(!tol.delta(0.0).is_nan());
        for (a, b) in [(-1.0, 2.0), (0.5, 3.0)] {
            let r = bisect(
                |x: f64| x - 1.0,
                a,
                b,
                &Options {
                    tol,
                    ..Options::default()
                },
            );
            assert!(r.converged(), "{abs} {rel} [{a}, {b}]: {}", summary(&r));
            let rd = bisect(
                |x: Dd| x - Dd::ONE,
                Dd::from_f64(a),
                Dd::from_f64(b),
                &Options {
                    tol: Tolerance::new(Dd::from_f64(abs), Dd::from_f64(rel)),
                    ..Options::default()
                },
            );
            assert!(rd.converged(), "{}", summary(&rd));
        }
    }
    assert_eq!(
        Tolerance::new(inf, inf).rel_in_force().to_bits(),
        ferro_fidelity_roots::TOL_MAX.to_bits()
    );
}

// --- property tests ---------------------------------------------------------------------------

/// The lift of the oracle self-check (`x·2^54` is normal for every subnormal `x`).
const SUBNORMAL_LIFT_TEST: i32 = 54;

/// Smallest binary exponent drawn (subnormal binary64 numbers included).
const MIN_EXP: i32 = -1074; // lint: allow-literal(exponent of the smallest subnormal binary64 number)
/// Largest binary exponent drawn for f64 ends (the largest finite binary64 numbers included).
const MAX_EXP_F64: i32 = f64::MAX_EXP - 1;
/// Largest binary exponent drawn for double-double ends: double-word products and sums near
/// `f64::MAX` overflow in their error terms, so the double-double cases stay below `2¹⁰⁰⁰`.
const MAX_EXP_DD: i32 = 1000;

/// A random finite binary64 number (or a subnormal, which `m · 2ᵉ` rounds to) with a random sign
/// and binary exponent in `[e_lo, e_hi]`.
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

/// Random bracket ends with exponents up to `e_max`, a parameter t in [0, 1] for the root, the
/// tolerance exponents (absent = zero, which means the floor) and the choice of f.
fn bracket_cases(
    e_max: i32,
) -> impl Strategy<Value = (f64, f64, f64, Option<i32>, Option<i32>, bool)> {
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
        any::<bool>(),
    )
}

/// Build the root `lo(1 − t) + t·hi`, clamped into `[lo, hi]`.
fn root_at<R: Real>(lo: R, hi: R, t: f64) -> R {
    let t = R::from_f64(t);
    let r = lo * (R::ONE - t) + hi * t;
    Real::min(Real::max(r, lo), hi)
}

/// Check one run with the default cap (and, when `cap` is given, the same run with that cap).
fn check_run<R: Real>(f: impl Fn(R) -> R + Copy, a: R, b: R, tol: Tolerance<R>, cap: Option<u32>) {
    let opts = Options {
        tol,
        ..Options::default()
    };
    let r = bisect(f, a, b, &opts);
    let n = exact_n(a, b, &tol);
    assert!(
        matches!(
            r.termination,
            Termination::BracketWidth | Termination::ExactZero
        ),
        "a {a:?} b {b:?} tol {tol:?}: {}",
        summary(&r)
    );
    assert!(r.evaluations <= n + 4, "N = {n}: {}", summary(&r));
    assert!(n + 4 <= r.cap && r.cap <= n + 5, "N = {n}: {}", summary(&r));
    if r.termination == Termination::BracketWidth {
        let b = r.bracket;
        assert_eq!(f(b.lo).to_parts(), b.f_lo.to_parts());
        assert_eq!(f(b.hi).to_parts(), b.f_hi.to_parts());
        assert_ne!(b.f_lo < R::ZERO, b.f_hi < R::ZERO);
        // hi − lo ≤ 2δ(x̂), exactly, up to the rounding of the solver's δ and half width.
        let width = big(b.hi).sub(&big(b.lo), P, RM);
        let delta = big(tol.delta(r.root));
        let limit = delta.mul(&big(R::TWO + R::TWO * R::EPSILON), P, RM);
        assert!(width.cmp(&limit).unwrap() <= 0, "{}", summary(&r));
    }
    if let Some(cap) = cap {
        let capped = bisect(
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

/// The f64 property cases: `f(x) = x − r` or the step `sign(x − r)`, random brackets anywhere in
/// the finite range, random tolerances.
fn f64_property(with_cap: bool) {
    run(
        CASES_F64,
        (bracket_cases(MAX_EXP_F64), any::<u32>()),
        |((a, b, t, ea, er, step), c)| {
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
            let cap = with_cap.then(|| c % (exact_n(a, b, &tol) + 4).max(1));
            if step {
                check_run(move |x: f64| if x < r { -1.0 } else { 1.0 }, a, b, tol, cap);
            } else {
                check_run(move |x: f64| x - r, a, b, tol, cap);
            }
        },
    );
}

/// The double-double property cases: as for f64, with double-word ends and roots.
fn dd_property(with_cap: bool) {
    let tail = (-1.0_f64..1.0, 54_i32..=110);
    run(
        CASES_DD,
        (bracket_cases(MAX_EXP_DD), tail.clone(), tail, any::<u32>()),
        |((a, b, t, ea, er, step), (ta, ka), (tb, kb), c)| {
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
            let cap = with_cap.then(|| c % (exact_n(a, b, &tol) + 4).max(1));
            if step {
                check_run(
                    move |x: Dd| if x < r { -Dd::ONE } else { Dd::ONE },
                    a,
                    b,
                    tol,
                    cap,
                );
            } else {
                check_run(move |x: Dd| x - r, a, b, tol, cap);
            }
        },
    );
}

/// The core promise: on random valid brackets and tolerances, in f64, a run with the default cap
/// never reaches it, uses at most N + 4 evaluations, and (ending by width) reports a sign change
/// of f at its ends and a width at most 2δ(x̂).
///
/// Verifies: NUM-014, NUM-012
#[test]
fn default_cap_is_never_reached_f64() {
    f64_property(false);
}

/// As `default_cap_is_never_reached_f64`, in double-double.
///
/// Verifies: NUM-014, NUM-012
#[test]
fn default_cap_is_never_reached_double_double() {
    dd_property(false);
}

/// With a random cap below the default, every run either converges within the cap or reports
/// the cap with evaluations equal to it and a bracket holding a sign change, in f64.
///
/// Verifies: NUM-014
#[test]
fn caller_caps_are_reported_f64() {
    f64_property(true);
}

/// As `caller_caps_are_reported_f64`, in double-double.
///
/// Verifies: NUM-014
#[test]
fn caller_caps_are_reported_double_double() {
    dd_property(true);
}
