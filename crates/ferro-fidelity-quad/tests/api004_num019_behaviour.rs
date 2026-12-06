// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! API behaviour of ferro-fidelity-quad in this release (ROADMAP sub-step 6.2; API-004, NUM-019,
//! ADR-0010): the tolerance floors, the option defaults, the result and termination types, the
//! two closure kinds, and the input rules of the fixed Gauss–Legendre rule (equal, reversed and
//! NaN ends, infinite intervals, nodes that cannot be resolved), in f64 and double-double.
//!
//! The rows QUAD-EQUAL-ENDS-EVALS, QUAD-INVALID-NAN-END-EVALS and QUAD-REVERSED-MISMATCHES name
//! every integrator; here they are applied to the fixed rule and to the adaptive Gauss–Kronrod
//! driver (6.3); tanh–sinh (6.4) adds its runs when it lands.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::Bound;
use ferro_fidelity_quad::{
    ABS_TOL_FLOOR, DoubleDouble, KronrodPair, Options, Point, QuadResult, REL_TOL_FLOOR_EPSILONS,
    Real, RuleSum, TOL_MAX, Termination, Tolerance, WithDistances, gauss_legendre_nodes,
    gauss_legendre_rule, integrate,
};

/// The order of the rules used here.
const N: usize = 20;

fn rule<R: Real>() -> (Vec<R>, Vec<R>) {
    let mut x = vec![R::ZERO; N];
    let mut w = vec![R::ZERO; N];
    assert!(gauss_legendre_nodes(N, &mut x, &mut w).converged());
    (x, w)
}

/// Tolerances below the floors, negative or NaN are raised to `2⁻¹⁰²²` and `4·EPSILON`, `+∞`
/// lowered to `f64::MAX`, and `τ = abs′ + rel′·|Î|` is never NaN for a non-NaN `Î`.
///
/// Verifies: API-004
#[test]
fn tolerances_are_raised_to_the_floors_and_clamped() {
    fn check<R: Real>() {
        let floor_abs = R::from_f64(ABS_TOL_FLOOR);
        let floor_rel = Real::scale(R::EPSILON, REL_TOL_FLOOR_EPSILONS);
        assert_eq!(ABS_TOL_FLOOR.to_bits(), f64::MIN_POSITIVE.to_bits());
        assert_eq!(REL_TOL_FLOOR_EPSILONS.to_bits(), 4.0_f64.to_bits());
        let nan = R::from_f64(f64::NAN);
        let inf = R::from_f64(f64::INFINITY);
        for low in [R::ZERO, -R::ONE, nan, -inf] {
            let t = Tolerance::new(low, low);
            assert_eq!(t.abs_in_force(), floor_abs, "{low:?}");
            assert_eq!(t.rel_in_force(), floor_rel, "{low:?}");
            assert_eq!(t.tau(R::ZERO), floor_abs);
            assert_eq!(t.tau(R::ONE), floor_abs + floor_rel);
            assert_eq!(t.tau(-R::TWO), floor_abs + floor_rel * R::TWO);
        }
        let t = Tolerance::new(inf, inf);
        assert_eq!(t.abs_in_force(), R::from_f64(TOL_MAX));
        assert_eq!(t.rel_in_force(), R::from_f64(TOL_MAX));
        assert_eq!(t.tau(R::from_f64(f64::MAX)), inf);
        assert!(!Real::is_nan(t.tau(inf)));
        // A caller's tolerances above the floors are used as given (2^-10 and 2^-20 here).
        let (abs, rel) = (Real::powi(R::TWO, -10), Real::powi(R::TWO, -20));
        let user = Tolerance::new(abs, rel);
        assert_eq!(user.tau(R::TWO), abs + rel * R::TWO);
        assert_eq!(Tolerance::<R>::default(), Tolerance::new(R::ZERO, R::ZERO));
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// Option defaults (ADR-0010): G7K15 and level 8 for f64, G15K31 and level 10 for double-double;
/// no budget (the method's guaranteed bound); a caller's choice wins.
///
/// Verifies: API-004, NUM-019
#[test]
fn option_defaults_follow_the_backend() {
    let f = Options::<f64>::default();
    assert_eq!(f.pair_in_force(), KronrodPair::G7K15);
    assert_eq!(f.max_level_in_force(), 8);
    assert_eq!(f.max_evals, None);
    let d = Options::<DoubleDouble>::default();
    assert_eq!(d.pair_in_force(), KronrodPair::G15K31);
    assert_eq!(d.max_level_in_force(), 10);
    let rel = Real::powi(2.0_f64, -40);
    let mut o = Options::<f64>::with_tol(0.0, rel);
    assert_eq!(o.tol, Tolerance::new(0.0, rel));
    o.pair = Some(KronrodPair::G30K61);
    o.max_level = Some(3);
    assert_eq!(o.pair_in_force(), KronrodPair::G30K61);
    assert_eq!(o.max_level_in_force(), 3);
    let orders: Vec<_> = KronrodPair::ALL
        .iter()
        .map(|p| (p.gauss_points(), p.kronrod_points()))
        .collect();
    assert_eq!(
        orders,
        [(7, 15), (10, 21), (15, 31), (20, 41), (25, 51), (30, 61)]
    );
}

/// The nine termination reasons of ADR-0010; only `Converged` is convergence.
///
/// Verifies: NUM-019, API-004
#[test]
fn only_converged_is_convergence() {
    let all = [
        Termination::Converged,
        Termination::EvaluationBudget,
        Termination::CapacityExhausted,
        Termination::LevelLimit,
        Termination::IntervalResolution,
        Termination::RoundoffLimited,
        Termination::NanEncountered,
        Termination::NonFiniteValue,
        Termination::InvalidInput,
    ];
    for (i, &t) in all.iter().enumerate() {
        let r = QuadResult {
            value: 0.0_f64,
            error_estimate: 0.0,
            tolerance: f64::MIN_POSITIVE,
            evaluations: 0,
            max_evals: 0,
            subintervals: 0,
            level: 0,
            last_x: f64::NAN,
            termination: t,
        };
        assert_eq!(r.converged(), i == 0, "{t:?}");
        for (j, &u) in all.iter().enumerate() {
            assert_eq!(t == u, i == j);
        }
    }
}

/// `a == b` (finite or two equal infinities) gives `+0` with no evaluation
/// (QUAD-EQUAL-ENDS-EVALS, applied to the fixed rule).
///
/// Verifies: API-004, NUM-019
#[test]
fn equal_ends_give_positive_zero_without_evaluation() {
    fn check<R: Real>(expected: u32) {
        let (x, w) = rule::<R>();
        let inf = R::from_f64(f64::INFINITY);
        for e in [R::ONE, inf, -inf] {
            let mut calls = 0_u32;
            let s = gauss_legendre_rule(
                |t: R| {
                    calls += 1;
                    t
                },
                e,
                e,
                &x,
                &w,
            );
            assert_eq!(s.value.to_parts().0.to_bits(), 0.0_f64.to_bits(), "{e:?}");
            assert_eq!(s.value.to_parts().1.to_bits(), 0.0_f64.to_bits());
            assert_eq!(s.abs_sum, R::ZERO);
            assert_eq!(s.evaluations, expected);
            assert_eq!(calls, expected);
        }
    }
    let expected = Bound::load("QUAD-EQUAL-ENDS-EVALS").count();
    check::<f64>(expected);
    check::<DoubleDouble>(expected);
}

/// A NaN end gives NaN with no evaluation (QUAD-INVALID-NAN-END-EVALS, applied to the fixed
/// rule); so do slices of different lengths.
///
/// Verifies: API-004, NUM-019
#[test]
fn nan_ends_and_mismatched_slices_give_nan_without_evaluation() {
    fn check<R: Real>(expected: u32) {
        let (x, w) = rule::<R>();
        let nan = R::from_f64(f64::NAN);
        for (a, b, wl) in [
            (nan, R::ONE, N),
            (R::ZERO, nan, N),
            (R::ZERO, R::ONE, N - 1),
        ] {
            let mut calls = 0_u32;
            let s = gauss_legendre_rule(
                |t: R| {
                    calls += 1;
                    t
                },
                a,
                b,
                &x,
                &w[..wl],
            );
            assert!(Real::is_nan(s.value) && Real::is_nan(s.abs_sum));
            assert_eq!(s.evaluations, expected);
            assert_eq!(calls, expected);
        }
    }
    let expected = Bound::load("QUAD-INVALID-NAN-END-EVALS").count();
    check::<f64>(expected);
    check::<DoubleDouble>(expected);
}

/// The fixed rule on `f` over `(a, b)` with the evaluation points recorded.
fn recorded<R: Real>(
    f: impl Fn(&Point<R>) -> R,
    a: R,
    b: R,
    x: &[R],
    w: &[R],
    distances: bool,
) -> (RuleSum<R>, Vec<Point<R>>) {
    let mut points = Vec::new();
    let s = if distances {
        gauss_legendre_rule(
            WithDistances(|p: &Point<R>| {
                points.push(*p);
                f(p)
            }),
            a,
            b,
            x,
            w,
        )
    } else {
        gauss_legendre_rule(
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
            x,
            w,
        )
    };
    (s, points)
}

/// The bits of a backend value.
fn bits<R: Real>(v: R) -> (u64, u64) {
    let (h, l) = v.to_parts();
    (h.to_bits(), l.to_bits())
}

/// A reversal case: the integrand on a point, the ends, and whether it is a point closure.
type Case<R> = (fn(&Point<R>) -> R, R, R, bool);

/// `a > b` gives the bitwise negation of the value for `(b, a)` from the same evaluation points,
/// with `abs_sum` and the evaluations unchanged, on BJL01, BJL12 and APSIDAL1
/// (QUAD-REVERSED-MISMATCHES, applied to the fixed rule).
///
/// Verifies: API-004
#[test]
fn reversed_ends_negate_the_value_bitwise() {
    fn mismatches<R: Real>() -> u32 {
        let (x, w) = rule::<R>();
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
            let (fwd, pf) = recorded(f, a, b, &x, &w, distances);
            let (rev, pr) = recorded(f, b, a, &x, &w, distances);
            let same_points = pf.len() == pr.len()
                && pf.iter().zip(&pr).all(|(p, q)| {
                    bits(p.x) == bits(q.x)
                        && bits(p.to_a) == bits(q.to_a)
                        && bits(p.to_b) == bits(q.to_b)
                });
            let ok = bits(rev.value) == bits(-fwd.value)
                && bits(rev.abs_sum) == bits(fwd.abs_sum)
                && rev.evaluations == fwd.evaluations
                && same_points
                && Real::is_finite(fwd.value);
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

/// Every evaluation point is strictly inside the interval and finite, its distances are
/// positive, `+∞` towards an infinite end (and only beyond `f64::MAX` towards a finite one), and
/// agree with `x` (finite ends: `x − a`, `b − x`),
/// on finite, half-infinite, infinite and extreme intervals, with `2n` evaluations on
/// `(−∞, ∞)`.
///
/// Verifies: API-004, NUM-019
#[test]
fn points_are_strictly_inside_with_consistent_distances() {
    fn check<R: Real>() {
        let (x, w) = rule::<R>();
        let inf = R::from_f64(f64::INFINITY);
        let max = R::from_f64(f64::MAX);
        let tiny = R::from_f64(f64::MIN_POSITIVE);
        for (a, b, pieces) in [
            (R::ONE, R::from_i32(3), 1),
            (-max, max, 1),
            (-tiny, tiny, 1),
            (R::ONE, inf, 1),
            (-inf, -R::ONE, 1),
            (-inf, inf, 2),
        ] {
            let (s, pts) = recorded(|_| R::ONE, a, b, &x, &w, true);
            assert_eq!(pts.len(), N * pieces, "{a:?} {b:?}");
            assert_eq!(s.evaluations as usize, N * pieces);
            for p in &pts {
                assert!(
                    Real::is_finite(p.x) && a < p.x && p.x < b,
                    "{a:?} {b:?} {p:?}"
                );
                assert!(p.to_a > R::ZERO && p.to_b > R::ZERO);
                // An infinite end is at distance +inf; a finite one at a finite distance unless
                // that distance exceeds MAX (the far end of [-MAX, MAX]).
                let extreme = Real::abs(a) == max;
                assert!(Real::is_finite(a) || !Real::is_finite(p.to_a));
                assert!(Real::is_finite(b) || !Real::is_finite(p.to_b));
                assert!(!Real::is_finite(a) || extreme || Real::is_finite(p.to_a));
                assert!(!Real::is_finite(b) || extreme || Real::is_finite(p.to_b));
                if Real::is_finite(a) && Real::is_finite(b) && !extreme {
                    // x was formed from the nearer end's offset: the far distance matches to a
                    // few roundings of the interval's scale.
                    let scale = Real::scale(Real::abs(a) + Real::abs(b), 0.5);
                    let slack = Real::scale(R::EPSILON, 8.0) * scale;
                    assert!(Real::abs((p.x - a) - p.to_a) <= slack, "{p:?}");
                    assert!(Real::abs((b - p.x) - p.to_b) <= slack, "{p:?}");
                }
            }
            // One rule application to f = 1 is finite (b − a on a finite interval, which
            // overflows only for [−MAX, MAX]; a finite sum of w/s² on an infinite one).
            assert!(Real::is_finite(s.value) || Real::abs(a) == max);
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// With a plain closure, an interval too narrow for its nodes to be distinct from the ends
/// (`[1, 1 + ulp]` in f64) gives NaN with no evaluation (f is never evaluated at a finite end);
/// a point closure is evaluated there, with positive distances.
///
/// Verifies: API-004, NUM-019
#[test]
fn unresolvable_nodes_are_refused_for_plain_closures_only() {
    let (x, w) = rule::<f64>();
    let b = f64::from_bits(1.0_f64.to_bits() + 1);
    let (plain, pts) = recorded(|_| 1.0, 1.0, b, &x, &w, false);
    assert!(plain.value.is_nan());
    assert_eq!(plain.evaluations, 0);
    assert_eq!(pts.len(), 0);
    let (point, pts) = recorded(|_| 1.0, 1.0, b, &x, &w, true);
    assert_eq!(point.evaluations as usize, N);
    assert!(pts.iter().all(|p| p.to_a > 0.0 && p.to_b > 0.0));
    assert!(point.value > 0.0);
}

/// A NaN or infinite value of `f` propagates into the rule's value as a non-finite value (NaN
/// for an infinity, through the compensated sum; a fixed rule has no termination reason).
///
/// Verifies: NUM-019
#[test]
fn non_finite_values_propagate() {
    let (x, w) = rule::<f64>();
    let s = gauss_legendre_rule(
        |t: f64| if t > 0.5 { f64::NAN } else { t },
        0.0,
        1.0,
        &x,
        &w,
    );
    assert!(s.value.is_nan());
    assert_eq!(s.evaluations as usize, N);
    let s = gauss_legendre_rule(
        |t: f64| if t > 0.5 { f64::INFINITY } else { t },
        0.0,
        1.0,
        &x,
        &w,
    );
    assert!(!s.value.is_finite());
}

// --- the adaptive Gauss–Kronrod driver (ROADMAP 6.3) ----------------------------------------

/// The driver's input rules for equal and NaN ends (QUAD-EQUAL-ENDS-EVALS,
/// QUAD-INVALID-NAN-END-EVALS): `+0`, estimate 0 and `Converged`, or `InvalidInput` and NaN,
/// both without evaluating `f`.
///
/// Verifies: API-004, NUM-019
#[test]
fn driver_equal_and_nan_ends_evaluate_nothing() {
    fn check<R: Real>(equal: u32, invalid: u32) {
        let inf = R::from_f64(f64::INFINITY);
        let nan = R::from_f64(f64::NAN);
        let o = Options::<R>::default();
        for e in [R::ONE, inf, -inf] {
            let mut calls = 0_u32;
            let r = integrate(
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
            let r = integrate(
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

/// The driver on `f` over `(a, b)` with the evaluation points recorded.
fn driver_recorded<R: Real>(
    f: impl Fn(&Point<R>) -> R,
    a: R,
    b: R,
    distances: bool,
) -> (QuadResult<R>, Vec<Point<R>>) {
    let mut points = Vec::new();
    let o = Options::<R>::default();
    let r = if distances {
        integrate(
            WithDistances(|p: &Point<R>| {
                points.push(*p);
                f(p)
            }),
            a,
            b,
            &o,
        )
    } else {
        integrate(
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

/// With `a > b` the driver returns the bitwise negation of the value for `(b, a)`, every other
/// field and the sequence of evaluation points identical, on BJL01, BJL12 and APSIDAL1
/// (QUAD-REVERSED-MISMATCHES).
///
/// Verifies: API-004
#[test]
fn driver_reversed_ends_negate_the_value_bitwise() {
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
            let (fwd, pf) = driver_recorded(f, a, b, distances);
            let (rev, pr) = driver_recorded(f, b, a, distances);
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
                && Real::is_finite(fwd.value);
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
