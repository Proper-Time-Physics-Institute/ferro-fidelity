// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Behaviour of tanh–sinh (ROADMAP sub-step 6.4; NUM-018, NUM-019, API-004): the behaviour rows
//! (NaN, ±∞, a caller's budget, the blind bump, the divergent integral, equal, NaN and reversed
//! ends), the stopping tests that no registered run reaches (an overflow of the sums, a late NaN,
//! an interval without a usable node, small maximum levels), and property tests on random
//! intervals, integrands, closures, levels and budgets: no panic, the budget and the guaranteed
//! bound are never exceeded, `f` is evaluated only strictly inside (a plain closure never at or
//! outside an end, a point closure with positive distances consistent with `x`), and no run
//! reports `Converged` with an estimate above `τ` or a non-finite value.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{Bound, big, closed_form, consts};
use ferro_fidelity_quad::{
    DoubleDouble, Options, Point, QuadResult, Real, Termination, WithDistances, tanh_sinh,
    tanh_sinh_node_count,
};
use proptest::prelude::*;

/// The rows' tolerance: rel = 1e-12 (f64) or 1e-28 (double-double), the backend's defaults.
fn options<R: Real>() -> Options<R> {
    Options::with_tol(R::ZERO, common::requested_rel::<R>())
}

fn tag<R: Real>() -> &'static str {
    if R::EPSILON.to_f64() >= f64::EPSILON {
        "F64"
    } else {
        "DD"
    }
}

fn bits<R: Real>(v: R) -> (u64, u64) {
    let (h, l) = v.to_parts();
    (h.to_bits(), l.to_bits())
}

fn peak<R: Real>(x: R) -> R {
    let d = x - R::from_i32(5) / R::from_i32(16);
    R::ONE / (d * d + Real::powi(R::TWO, -20))
}

/// A NaN from `f` stops the run at once (QUAD-*-NAN-TS-EVALS): the center, then the first node
/// of the upper side; value NaN and estimate `+∞` (no level completed), `last_x > 1/2`.
///
/// Verifies: NUM-019, API-004
#[test]
fn nan_stops_the_run() {
    fn check<R: Real>() {
        let half = R::HALF;
        let r = tanh_sinh(
            move |x: R| {
                if x <= half {
                    R::ONE
                } else {
                    R::from_f64(f64::NAN)
                }
            },
            R::ZERO,
            R::ONE,
            &options::<R>(),
        );
        let id = format!("QUAD-{}-NAN-TS-EVALS", tag::<R>());
        assert_eq!(r.evaluations, Bound::load(&id).count(), "{id}");
        assert_eq!(r.termination, Termination::NanEncountered);
        assert!(Real::is_nan(r.value));
        assert_eq!(r.error_estimate, R::from_f64(f64::INFINITY));
        assert!(r.last_x > half);
        assert_eq!(r.subintervals, 1);
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// `1/x` on `[−1, 1]` meets `+∞` at the center `−1 + 1 = +0`, the first evaluation
/// (QUAD-*-INF-TS-EVALS).
///
/// Verifies: NUM-019, API-004
#[test]
fn infinity_stops_the_run() {
    fn check<R: Real>() {
        // 1/(+0) = +∞ written out (the double-double division by zero gives NaN).
        let reciprocal = |x: R| {
            if x == R::ZERO {
                R::from_f64(f64::INFINITY)
            } else {
                R::ONE / x
            }
        };
        let r = tanh_sinh(reciprocal, -R::ONE, R::ONE, &options::<R>());
        let id = format!("QUAD-{}-INF-TS-EVALS", tag::<R>());
        assert_eq!(r.evaluations, Bound::load(&id).count(), "{id}");
        assert_eq!(r.termination, Termination::NonFiniteValue);
        assert_eq!(r.last_x.to_parts().0.to_bits(), 0.0_f64.to_bits());
        assert!(Real::is_nan(r.value));
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// A caller's budget of 100 on PEAK (QUAD-*-BUDGET-TS-EVALS): levels 0-3 fit, level 4 does not
/// and is not started; the run reports level 3 with its estimate above `τ`. A budget below
/// level 0 evaluates nothing.
///
/// Verifies: NUM-019
#[test]
fn caller_budget_is_respected() {
    fn check<R: Real>() {
        let o = Options {
            max_evals: Some(100),
            ..options::<R>()
        };
        let r = tanh_sinh(peak::<R>, R::ZERO, R::ONE, &o);
        let id = format!("QUAD-{}-BUDGET-TS-EVALS", tag::<R>());
        assert_eq!(r.evaluations, Bound::load(&id).count(), "{id}");
        assert_eq!(r.termination, Termination::EvaluationBudget);
        assert_eq!(r.max_evals, 100);
        assert_eq!(r.level, 3);
        assert!(r.error_estimate > r.tolerance);
        let o = Options {
            max_evals: Some(5),
            ..options::<R>()
        };
        let r = tanh_sinh(peak::<R>, R::ZERO, R::ONE, &o);
        assert_eq!(
            (r.evaluations, r.termination),
            (0, Termination::EvaluationBudget)
        );
        assert!(Real::is_nan(r.value));
        assert_eq!(r.error_estimate, R::from_f64(f64::INFINITY));
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// The registered false convergence (QUAD-*-BLIND-BUMP-TS-EVALS): every term is +0, so the run
/// reports value +0, estimate 0 and `Converged` at level 3, although the integral is
/// QUAD-BLIND-BUMP-VALUE; in f64 the nodes whose abscissa rounds to ±1 are cut.
///
/// Verifies: NUM-019, NUM-018
#[test]
fn blind_bump_is_a_registered_false_convergence() {
    fn check<R: Real>() {
        let bump = |x: R| {
            let z = (x - R::from_i32(5) / R::from_i32(16)) / Real::powi(R::TWO, -20);
            Real::exp(-Real::scale(z * z, 0.5))
        };
        let r = tanh_sinh(bump, -R::ONE, R::ONE, &options::<R>());
        let id = format!("QUAD-{}-BLIND-BUMP-TS-EVALS", tag::<R>());
        assert_eq!(r.evaluations, Bound::load(&id).count(), "{id}");
        assert_eq!(r.termination, Termination::Converged);
        assert_eq!(r.level, 3);
        assert_eq!(bits(r.value), bits(R::ZERO));
        assert_eq!(r.error_estimate, R::ZERO);
        let mut cc = consts();
        assert!(!closed_form("QUAD-BLIND-BUMP-VALUE", &mut cc).is_zero());
    }
    check::<f64>();
    check::<DoubleDouble>();
    // Double-double cuts nothing on [−1, 1]: the full level-3 count (ADR-0010).
    assert_eq!(
        tanh_sinh_node_count::<DoubleDouble>(3),
        Bound::load("QUAD-DD-BLIND-BUMP-TS-EVALS").count()
    );
}

/// The divergent `∫_0^1 dx/x` never converges (QUAD-DIVERGENT-CONVERGED-RUNS), with either
/// closure.
///
/// Verifies: NUM-019
#[test]
fn divergent_integral_never_converges() {
    fn runs<R: Real>() -> [QuadResult<R>; 2] {
        let o = options::<R>();
        [
            tanh_sinh(|x: R| R::ONE / x, R::ZERO, R::ONE, &o),
            tanh_sinh(
                WithDistances(|p: &Point<R>| R::ONE / p.to_a),
                R::ZERO,
                R::ONE,
                &o,
            ),
        ]
    }
    let mut bad = 0_u32;
    for r in runs::<f64>() {
        eprintln!("divergent f64: {:?} {}", r.termination, r.evaluations);
        bad += u32::from(r.converged() || r.error_estimate <= r.tolerance);
    }
    for r in runs::<DoubleDouble>() {
        eprintln!("divergent dd: {:?} {}", r.termination, r.evaluations);
        bad += u32::from(r.converged() || r.error_estimate <= r.tolerance);
    }
    assert_eq!(bad, Bound::load("QUAD-DIVERGENT-CONVERGED-RUNS").count());
}

/// Equal ends give `+0`, estimate 0 and `Converged`; a NaN end `InvalidInput` and NaN; both
/// without evaluating `f` (QUAD-EQUAL-ENDS-EVALS, QUAD-INVALID-NAN-END-EVALS).
///
/// Verifies: API-004, NUM-019
#[test]
fn equal_and_nan_ends_evaluate_nothing() {
    fn check<R: Real>(equal: u32, invalid: u32) {
        let inf = R::from_f64(f64::INFINITY);
        let nan = R::from_f64(f64::NAN);
        let o = Options::<R>::default();
        for e in [R::ONE, inf, -inf] {
            let mut calls = 0_u32;
            let r = tanh_sinh(
                |t: R| {
                    calls += 1;
                    t
                },
                e,
                e,
                &o,
            );
            assert_eq!(bits(r.value), bits(R::ZERO), "{e:?}");
            assert_eq!(r.error_estimate, R::ZERO);
            assert_eq!(r.termination, Termination::Converged);
            assert_eq!((r.evaluations, calls), (equal, equal));
        }
        for (a, b) in [(nan, R::ONE), (R::ZERO, nan)] {
            let mut calls = 0_u32;
            let r = tanh_sinh(
                |t: R| {
                    calls += 1;
                    t
                },
                a,
                b,
                &o,
            );
            assert!(Real::is_nan(r.value));
            assert_eq!(r.termination, Termination::InvalidInput);
            assert_eq!((r.evaluations, calls), (invalid, invalid));
        }
    }
    let equal = Bound::load("QUAD-EQUAL-ENDS-EVALS").count();
    let invalid = Bound::load("QUAD-INVALID-NAN-END-EVALS").count();
    check::<f64>(equal, invalid);
    check::<DoubleDouble>(equal, invalid);
}

/// Tanh–sinh on `f` over `(a, b)` with the evaluation points recorded.
fn recorded<R: Real>(
    f: impl Fn(&Point<R>) -> R,
    a: R,
    b: R,
    distances: bool,
) -> (QuadResult<R>, Vec<Point<R>>) {
    let mut points = Vec::new();
    let o = options::<R>();
    let r = if distances {
        tanh_sinh(
            WithDistances(|p: &Point<R>| {
                points.push(*p);
                f(p)
            }),
            a,
            b,
            &o,
        )
    } else {
        tanh_sinh(
            |t: R| {
                let p = Point {
                    x: t,
                    to_a: R::ZERO,
                    to_b: R::ZERO,
                };
                points.push(p);
                f(&p)
            },
            a,
            b,
            &o,
        )
    };
    (r, points)
}

type Case<R> = (fn(&Point<R>) -> R, R, R, bool);

/// With `a > b` the result is the bitwise negation of the value for `(b, a)`, every other field
/// and the sequence of evaluation points identical, on BJL01, BJL12 and APSIDAL1
/// (QUAD-REVERSED-MISMATCHES).
///
/// Verifies: API-004
#[test]
fn reversed_ends_negate_the_value_bitwise() {
    fn mismatches<R: Real>() -> u32 {
        let inf = R::from_f64(f64::INFINITY);
        let three = R::from_i32(3);
        let cases: [Case<R>; 3] = [
            (|p| p.x * Real::ln_1p(p.x), R::ZERO, R::ONE, false),
            (|p| Real::exp(-p.x) / Real::sqrt(p.x), R::ZERO, inf, false),
            (
                |p| R::ONE / Real::sqrt(p.to_a * p.to_b),
                R::ONE,
                three,
                true,
            ),
        ];
        let mut bad = 0;
        for (f, a, b, distances) in cases {
            let (fwd, pf) = recorded(f, a, b, distances);
            let (rev, pr) = recorded(f, b, a, distances);
            let same_points = pf.len() == pr.len()
                && pf.iter().zip(&pr).all(|(p, q)| {
                    bits(p.x) == bits(q.x)
                        && bits(p.to_a) == bits(q.to_a)
                        && bits(p.to_b) == bits(q.to_b)
                });
            let ok = bits(rev.value) == bits(-fwd.value)
                && bits(rev.error_estimate) == bits(fwd.error_estimate)
                && bits(rev.tolerance) == bits(fwd.tolerance)
                && bits(rev.last_x) == bits(fwd.last_x)
                && (rev.evaluations, rev.max_evals, rev.subintervals, rev.level)
                    == (fwd.evaluations, fwd.max_evals, fwd.subintervals, fwd.level)
                && rev.termination == fwd.termination
                && same_points
                && fwd.converged();
            if !ok {
                bad += 1;
            }
        }
        bad
    }
    let expected = Bound::load("QUAD-REVERSED-MISMATCHES").count();
    assert_eq!(mismatches::<f64>(), expected);
    assert_eq!(mismatches::<DoubleDouble>(), expected);
}

/// A NaN in a later level reports the last completed level: the same value, estimate and level
/// as the run whose budget stops before that level.
///
/// Verifies: NUM-019
#[test]
fn late_nan_reports_the_last_completed_level() {
    let o = options::<f64>();
    let before = tanh_sinh(
        peak::<f64>,
        0.0,
        1.0,
        &Options {
            max_evals: Some(100),
            ..o
        },
    );
    assert_eq!(before.termination, Termination::EvaluationBudget);
    let mut calls = 0_u32;
    let limit = before.evaluations;
    let r = tanh_sinh(
        |x: f64| {
            calls += 1;
            if calls > limit { f64::NAN } else { peak(x) }
        },
        0.0,
        1.0,
        &o,
    );
    assert_eq!(r.termination, Termination::NanEncountered);
    assert_eq!(r.evaluations, limit + 1);
    assert_eq!(r.value.to_bits(), before.value.to_bits());
    assert_eq!(r.error_estimate.to_bits(), before.error_estimate.to_bits());
    assert_eq!(r.level, before.level);
}

/// Finite values whose sum overflows stop the run with `NonFiniteValue` and the non-finite sum,
/// never `Converged`.
///
/// Verifies: NUM-019, NUM-018
#[test]
fn overflow_of_the_sum_stops_the_run() {
    fn check<R: Real>() {
        let big_value = Real::scale(R::from_f64(f64::MAX), 0.5);
        let r = tanh_sinh(move |_: R| big_value, -R::ONE, R::ONE, &options::<R>());
        assert_eq!(r.termination, Termination::NonFiniteValue, "{r:?}");
        assert!(!Real::is_finite(r.value));
        assert_eq!(r.evaluations, tanh_sinh_node_count::<R>(0));
        assert_eq!(r.level, 0);
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// `f = 1` on `[−MAX, MAX]`: the half-length times the sum overflows and the run stops with
/// `NonFiniteValue` at level 0, reporting the value NaN (an infinite term inside the Neumaier sum
/// of the pieces), not `+∞`, as documented; never `Converged`.
///
/// Verifies: NUM-019, NUM-018
#[test]
fn overflow_on_the_widest_interval_reports_nan() {
    fn check<R: Real>() {
        let max = R::from_f64(f64::MAX);
        let r = tanh_sinh(|_: R| R::ONE, -max, max, &options::<R>());
        assert_eq!(r.termination, Termination::NonFiniteValue, "{r:?}");
        assert!(Real::is_nan(r.value), "{r:?}");
        assert_eq!(r.error_estimate, R::from_f64(f64::INFINITY));
        assert_eq!(r.level, 0);
        assert!(!r.converged());
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// An interval without a usable abscissa for a plain closure (`[1, 1 + EPSILON]` in f64: its
/// center rounds to 1) gives `IntervalResolution` without evaluation; the point closure, which
/// sees the distances, integrates it.
///
/// Verifies: NUM-019, API-004
#[test]
fn intervals_without_a_usable_node_are_reported() {
    let o = options::<f64>();
    let b = 1.0 + f64::EPSILON;
    let r = tanh_sinh(|_: f64| 1.0, 1.0, b, &o);
    assert_eq!(
        (r.evaluations, r.termination),
        (0, Termination::IntervalResolution)
    );
    assert!(r.value.is_nan());
    let p = tanh_sinh(WithDistances(|_: &Point<f64>| 1.0), 1.0, b, &o);
    assert_eq!(p.termination, Termination::Converged, "{p:?}");
    assert!((p.value - f64::EPSILON).abs() <= p.error_estimate + p.tolerance);
}

/// Maximum levels below 3 cannot converge: `LevelLimit` with the last estimate (`+∞` at level 0,
/// which has none); the default budget follows the maximum level, saturating for levels whose
/// node count exceeds `u32`.
///
/// Verifies: NUM-018, NUM-019
#[test]
fn small_and_large_maximum_levels() {
    fn check<R: Real>() {
        let f = |t: R| t * Real::ln_1p(t);
        // A point closure: no node is cut, so the level limit is the only reason.
        let g = WithDistances(|p: &Point<R>| p.x * Real::ln_1p(p.x));
        for level in 0..3 {
            let o = Options {
                max_level: Some(level),
                ..options::<R>()
            };
            let r = tanh_sinh(g, R::ZERO, R::ONE, &o);
            assert_eq!(r.termination, Termination::LevelLimit, "{level}");
            assert_eq!(r.level, level);
            assert_eq!(r.evaluations, tanh_sinh_node_count::<R>(level));
            assert_eq!(r.max_evals, tanh_sinh_node_count::<R>(level));
            assert_eq!(
                r.error_estimate == R::from_f64(f64::INFINITY),
                level == 0,
                "{level}"
            );
        }
        let huge = Options {
            max_level: Some(ferro_fidelity_quad::TS_MAX_COUNTED_LEVEL + 1),
            ..options::<R>()
        };
        let r = tanh_sinh(f, R::ZERO, R::ONE, &huge);
        assert!(r.converged());
        assert_eq!(r.max_evals, u32::MAX);
        let two = tanh_sinh(f, -R::from_f64(f64::INFINITY), R::ZERO, &huge);
        assert_eq!(two.max_evals, u32::MAX);
        assert_eq!(
            tanh_sinh_node_count::<R>(ferro_fidelity_quad::TS_MAX_COUNTED_LEVEL + 1),
            u32::MAX
        );
    }
    check::<f64>();
    check::<DoubleDouble>();
}

// --- property tests ------------------------------------------------------------------------

/// The integrand kinds of the property tests.
#[derive(Debug, Clone, Copy)]
enum Kind {
    Smooth,
    Peaked,
    Step,
    EndpointSingular,
}

/// `|u − v| ≤ slack` measured exactly.
fn close<R: Real>(u: &astro_float::BigFloat, v: R, slack: f64) -> bool {
    let d = u.sub(&big(v), common::P, common::RM).abs();
    common::to_f64(&d) <= slack
}

/// One random run with the evaluation points recorded and checked.
fn property_run<R: Real>(
    kind: Kind,
    a: R,
    b: R,
    parameter: R,
    level: Option<u32>,
    budget: Option<u32>,
    distances: bool,
) -> Result<(), TestCaseError> {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let width = hi - lo;
    let at = if Real::is_finite(width) {
        lo + parameter * width
    } else {
        parameter
    };
    let f = move |x: R, to_a: R| match kind {
        Kind::Smooth => Real::exp(-(x * x) / R::from_i32(100)),
        Kind::Peaked => R::ONE / ((x - at) * (x - at) + Real::powi(R::TWO, -16)),
        Kind::Step => {
            if x >= at {
                R::ONE
            } else {
                R::ZERO
            }
        }
        Kind::EndpointSingular => R::ONE / Real::sqrt(to_a) / (R::ONE + x * x),
    };
    let mut points: Vec<Point<R>> = Vec::new();
    let o = Options {
        max_evals: budget,
        max_level: level,
        ..Options::with_tol(R::ZERO, R::EPSILON * Real::powi(R::TWO, 10))
    };
    let r = if distances {
        tanh_sinh(
            WithDistances(|p: &Point<R>| {
                points.push(*p);
                f(p.x, p.to_a)
            }),
            a,
            b,
            &o,
        )
    } else {
        tanh_sinh(
            |x: R| {
                points.push(Point {
                    x,
                    to_a: x - lo,
                    to_b: hi - x,
                });
                f(x, if Real::is_finite(lo) { x - lo } else { R::ONE })
            },
            a,
            b,
            &o,
        )
    };
    let pieces: u64 = if Real::is_finite(lo) || Real::is_finite(hi) {
        1
    } else {
        2
    };
    // The budget in force and the guaranteed bound (the node count of the last level reached,
    // or of the level that a NaN or an infinite value interrupted).
    prop_assert!(r.evaluations <= r.max_evals);
    if let Some(b) = budget {
        prop_assert_eq!(r.max_evals, b);
    }
    prop_assert_eq!(r.evaluations as usize, points.len());
    let interrupted = matches!(
        r.termination,
        Termination::NanEncountered | Termination::NonFiniteValue
    );
    let reached = if interrupted { r.level + 1 } else { r.level };
    let bound = pieces * u64::from(tanh_sinh_node_count::<R>(reached));
    prop_assert!(u64::from(r.evaluations) <= bound, "{r:?}");
    prop_assert_eq!(u64::from(r.subintervals), if a == b { 0 } else { pieces });
    // Every point finite and strictly inside; point closures: positive distances consistent
    // with x (exactly measured), +inf for an infinite end.
    let scale = |v: R| Real::abs(v).to_f64();
    let ends = [lo, hi].map(|e| if Real::is_finite(e) { scale(e) } else { 0.0 });
    for p in &points {
        prop_assert!(Real::is_finite(p.x));
        if distances {
            prop_assert!(p.to_a > R::ZERO && p.to_b > R::ZERO, "{p:?}");
            // The rounding slack: 8 EPSILON of the operands, 16 subnormal steps.
            let slack = Real::mul_add(
                8.0 * R::EPSILON.to_f64(),
                scale(p.x) + ends[0] + ends[1],
                16.0 * f64::from_bits(1), // lint: allow-literal(16 subnormal steps of rounding slack)
            );
            for (end, dist, below) in [(lo, p.to_a, true), (hi, p.to_b, false)] {
                if Real::is_finite(end) {
                    prop_assert!(Real::is_finite(dist), "{p:?}");
                    let exact = if below {
                        big(p.x).sub(&big(end), common::P, common::RM)
                    } else {
                        big(end).sub(&big(p.x), common::P, common::RM)
                    };
                    prop_assert!(close(&exact, dist, slack), "{lo:?} {hi:?} {p:?}");
                } else {
                    prop_assert!(dist == R::from_f64(f64::INFINITY), "{p:?}");
                }
            }
        } else {
            prop_assert!(lo < p.x && p.x < hi, "{lo:?} {hi:?} {p:?}");
        }
    }
    // Honest termination: never `Converged` with an estimate above tau or a non-finite value.
    if r.converged() && a != b {
        prop_assert!(r.error_estimate <= r.tolerance);
        prop_assert!(Real::is_finite(r.value) && Real::is_finite(r.error_estimate));
        prop_assert!(r.level >= ferro_fidelity_quad::TS_MIN_CONVERGENCE_LEVEL);
    }
    if r.converged() {
        prop_assert!(r.error_estimate <= r.tolerance);
        prop_assert!(Real::is_finite(r.value) && Real::is_finite(r.error_estimate));
    }
    if r.termination == Termination::EvaluationBudget {
        // The rule of ADR-0010: the next level did not fit, counting the nodes it would really
        // evaluate (after the end cuts). That count is the evaluations of the same run with the
        // budget lifted and the next level as the maximum, when that run completes the level.
        let next = if r.evaluations == 0 { 0 } else { r.level + 1 };
        let lifted = Options {
            max_evals: Some(u32::MAX),
            max_level: Some(next),
            ..o
        };
        let full = if distances {
            tanh_sinh(WithDistances(|p: &Point<R>| f(p.x, p.to_a)), a, b, &lifted)
        } else {
            tanh_sinh(
                |x: R| f(x, if Real::is_finite(lo) { x - lo } else { R::ONE }),
                a,
                b,
                &lifted,
            )
        };
        // A lifted run that stops at the center test of level 0 (IntervalResolution with no
        // evaluation) did not complete the level: the budget test comes first (API.md, the
        // order of the tests), so a zero budget correctly reports EvaluationBudget there
        // (issue #52).
        let unresolved_center =
            full.evaluations == 0 && full.termination == Termination::IntervalResolution;
        if unresolved_center {
            // Only the center test of level 0 stops a run before any evaluation with
            // IntervalResolution, so the exclusion is exactly that case.
            prop_assert_eq!(
                (next, r.evaluations, full.level),
                (0, 0, 0),
                "{:?} {:?}",
                r,
                full
            );
        }
        let completed = full.level == next
            && !unresolved_center
            && !matches!(
                full.termination,
                Termination::NanEncountered
                    | Termination::NonFiniteValue
                    | Termination::EvaluationBudget
            );
        if completed {
            prop_assert!(full.evaluations > r.max_evals, "{r:?} {full:?}");
        }
        // And never more than the uncut count.
        let uncut = pieces * u64::from(tanh_sinh_node_count::<R>(next));
        prop_assert!(uncut >= u64::from(full.evaluations), "{full:?}");
    }
    Ok(())
}

fn kinds() -> impl Strategy<Value = Kind> {
    prop_oneof![
        Just(Kind::Smooth),
        Just(Kind::Peaked),
        Just(Kind::Step),
        Just(Kind::EndpointSingular),
    ]
}

/// The binary64 number `k` steps above `x` (`k ≥ 0`, through zero and the subnormals).
fn steps_up(x: f64, k: u32) -> f64 {
    let mut y = x;
    for _ in 0..k {
        y = if y == 0.0 {
            f64::from_bits(1)
        } else if y > 0.0 {
            f64::from_bits(y.to_bits() + 1)
        } else {
            f64::from_bits(y.to_bits() - 1)
        };
    }
    y
}

/// Ends of the property tests: moderate and huge finite ends (up to about `1e300`, and `±∞`),
/// intervals a few ulps wide anywhere (subnormal widths near 0), and rays from small to huge
/// finite ends, in either order.
fn ends() -> impl Strategy<Value = (f64, f64)> {
    let finite = (-8.0..8.0_f64, -1074_i32..1021).prop_map(|(x, e)| x * Real::powi(2.0, e)); // lint: allow-literal(the binary64 exponent range)
    let moderate = (-8.0..8.0_f64, -40_i32..8).prop_map(|(x, e)| x * Real::powi(2.0, e));
    let end = prop_oneof![
        3 => moderate.clone(),
        3 => finite.clone(),
        1 => Just(f64::INFINITY),
        1 => Just(f64::NEG_INFINITY),
    ];
    let narrow = (finite.clone(), 1_u32..64).prop_map(|(a, k)| (a, steps_up(a, k)));
    let subnormal = (0_u64..64, 1_u32..64).prop_map(|(i, k)| {
        let a = f64::from_bits(i);
        (a, steps_up(a, k))
    });
    let ray = (finite, any::<bool>()).prop_map(|(a, up)| {
        if up {
            (a, f64::INFINITY)
        } else {
            (a, f64::NEG_INFINITY)
        }
    });
    prop_oneof![
        4 => (end.clone(), end),
        2 => narrow,
        1 => subnormal,
        2 => ray,
    ]
    .prop_flat_map(|(a, b)| prop_oneof![Just((a, b)), Just((b, a))])
}

/// The finite end and the parameter of the shrunk case of issue #52.
const ISSUE_52_END: f64 = -1.716_182_119_870_909e17; // lint: allow-literal(the shrunk case of issue #52)
const ISSUE_52_PARAMETER: f64 = 0.929_262_196_192_252_4; // lint: allow-literal(the shrunk case of issue #52)

/// The case a random seed of `f64_runs_keep_their_invariants` shrank to (issue #52): a smooth
/// integrand on a ray to minus infinity from a large finite end, with a zero evaluation budget.
/// The ray has no usable center node, so a run with any budget evaluates nothing; with a zero
/// budget the budget test, which comes first, reports `EvaluationBudget`.
///
/// Verifies: NUM-018, NUM-019, API-004
#[test]
fn f64_ray_with_a_zero_budget_keeps_the_invariants() {
    let result = property_run::<f64>(
        Kind::Smooth,
        ISSUE_52_END,
        f64::NEG_INFINITY,
        ISSUE_52_PARAMETER,
        None,
        Some(0),
        false,
    );
    assert!(result.is_ok(), "{result:?}");
    // The order of the tests (API.md): the budget first, then the center. Nothing is evaluated
    // either way.
    let a = ISSUE_52_END;
    for (budget, termination) in [
        (Some(0), Termination::EvaluationBudget),
        (None, Termination::IntervalResolution),
    ] {
        let o = Options {
            max_evals: budget,
            ..Options::with_tol(0.0, f64::EPSILON)
        };
        let r = tanh_sinh(|_x: f64| 1.0, a, f64::NEG_INFINITY, &o);
        assert_eq!((r.termination, r.evaluations), (termination, 0), "{r:?}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// f64: no panic, the budget and the bound hold, f is evaluated only strictly inside with
    /// consistent distances, and no false `Converged` by the reporting rules.
    ///
    /// Verifies: NUM-018, NUM-019, API-004
    #[test]
    fn f64_runs_keep_their_invariants(
        kind in kinds(),
        (a, b) in ends(),
        parameter in 0.0..1.0_f64,
        level in proptest::option::of(0_u32..9),
        budget in proptest::option::of(0_u32..2500),
        distances in any::<bool>(),
    ) {
        property_run::<f64>(kind, a, b, parameter, level, budget, distances)?;
    }

    /// Double-double: the same invariants (levels up to 7 to bound the run time).
    ///
    /// Verifies: NUM-018, NUM-019, API-004
    #[test]
    fn dd_runs_keep_their_invariants(
        kind in kinds(),
        (a, b) in ends(),
        parameter in 0.0..1.0_f64,
        level in 0_u32..8,
        budget in proptest::option::of(0_u32..2500),
        distances in any::<bool>(),
    ) {
        let dd = DoubleDouble::from_f64;
        property_run::<DoubleDouble>(kind, dd(a), dd(b), dd(parameter), Some(level), budget, distances)?;
    }
}
