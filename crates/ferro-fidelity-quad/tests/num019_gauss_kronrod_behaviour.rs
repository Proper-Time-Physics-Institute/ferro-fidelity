// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Behaviour of the Gauss–Kronrod rule and the adaptive driver (ROADMAP sub-step 6.3; NUM-016,
//! NUM-017, NUM-019, API-004): the single-rule rows QUAD-F64-POLY-K15-ERR and QUAD-DD-POLY-K31-ERR,
//! the behaviour rows of the driver (NaN, ±∞, a caller's budget, the blind bump, the divergent
//! integral), and property tests on random intervals and integrands: the budget and the
//! guaranteed bound are never exceeded, `f` is never evaluated at a finite end or outside, the
//! workspace is a max-heap and the reported value and estimate are the Neumaier sums of its
//! segments.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::{Bound, big, closed_form, consts, eps, rel_diff};
use ferro_fidelity_quad::{
    DoubleDouble, KronrodPair, Options, Point, QuadResult, Real, Segment, Termination,
    WithDistances, gauss_kronrod_rule, integrate, integrate_with_workspace,
};
use ferro_fidelity_real::Neumaier;
use proptest::prelude::*;

/// `|K − I| / (EPSILON ∫|f|)` of one application of `pair` to `x^(3n + 1)` on `[0, 1]`.
fn poly_error<R: Real>(pair: KronrodPair) -> f64 {
    let n = i32::try_from(pair.gauss_points()).unwrap();
    let degree = 3 * n + 1;
    let (k, g) = gauss_kronrod_rule(|t: R| Real::powi(t, degree), R::ZERO, R::ONE, pair);
    assert_eq!(k.evaluations as usize, pair.kronrod_points());
    assert!(Real::is_finite(g));
    let exact = BigFloat::from_i32(1, common::P).div(
        &BigFloat::from_i32(degree + 1, common::P),
        common::P,
        common::RM,
    );
    rel_diff(&big(k.value), &exact) / eps::<R>()
}

/// One application of G7K15 (f64) to x^22 and of G15K31 (double-double) to x^46 on [0, 1]
/// (QUAD-F64-POLY-K15-ERR, QUAD-DD-POLY-K31-ERR).
///
/// Verifies: NUM-016
#[test]
fn kronrod_rule_is_exact_to_degree_3n_plus_1_up_to_rounding() {
    let f = poly_error::<f64>(KronrodPair::G7K15);
    let d = poly_error::<DoubleDouble>(KronrodPair::G15K31);
    eprintln!("POLY-K15 f64 {f:.3}; POLY-K31 double-double {d:.3}");
    Bound::load("QUAD-F64-POLY-K15-ERR").check(f);
    Bound::load("QUAD-DD-POLY-K31-ERR").check(d);
}

/// The fixed Gauss–Kronrod rule follows the input rules of the fixed rules (API-004): reversed
/// ends negate `K` and `G` bitwise, equal ends give `+0`, a NaN end NaN, without evaluation.
///
/// Verifies: API-004
#[test]
fn kronrod_rule_input_rules() {
    let f = |t: f64| Real::exp(t);
    let (k, g) = gauss_kronrod_rule(f, 0.0, 1.0, KronrodPair::G10K21);
    let (kr, gr) = gauss_kronrod_rule(f, 1.0, 0.0, KronrodPair::G10K21);
    assert_eq!(kr.value.to_bits(), (-k.value).to_bits());
    assert_eq!(gr.to_bits(), (-g).to_bits());
    assert_eq!(kr.abs_sum.to_bits(), k.abs_sum.to_bits());
    let (z, gz) = gauss_kronrod_rule(f, 1.0, 1.0, KronrodPair::G10K21);
    assert_eq!((z.value.to_bits(), gz.to_bits(), z.evaluations), (0, 0, 0));
    let (n, gn) = gauss_kronrod_rule(f, f64::NAN, 1.0, KronrodPair::G10K21);
    assert!(n.value.is_nan() && gn.is_nan() && n.evaluations == 0);
    // (−∞, ∞) is two applications.
    let (two, _) = gauss_kronrod_rule(
        |t: f64| Real::exp(-(t * t)),
        f64::NEG_INFINITY,
        f64::INFINITY,
        KronrodPair::G7K15,
    );
    assert_eq!(two.evaluations, 30);
}

/// The driver with the backend's default options and tolerance `rel` from the rows.
fn options<R: Real>() -> Options<R> {
    let rel = if R::EPSILON.to_f64() >= f64::EPSILON {
        R::from_f64(1e-12) // lint: allow-literal(rel = 1e-12 of the f64 rows)
    } else {
        R::from_f64(1e-28) // lint: allow-literal(rel = 1e-28 of the double-double rows)
    };
    Options::with_tol(R::ZERO, rel)
}

fn tag<R: Real>() -> &'static str {
    if R::EPSILON.to_f64() >= f64::EPSILON {
        "F64"
    } else {
        "DD"
    }
}

/// A NaN from `f` stops the run at once (QUAD-*-NAN-GK-EVALS): value NaN, estimate `+∞`,
/// `last_x > 1/2`.
///
/// Verifies: NUM-019
#[test]
fn nan_stops_the_run() {
    fn check<R: Real>() {
        let half = R::HALF;
        let r = integrate(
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
        let id = format!("QUAD-{}-NAN-GK-EVALS", tag::<R>());
        assert_eq!(r.evaluations, Bound::load(&id).count(), "{id}");
        assert_eq!(r.termination, Termination::NanEncountered);
        assert!(Real::is_nan(r.value));
        assert_eq!(r.error_estimate, R::from_f64(f64::INFINITY));
        assert!(r.last_x > half);
        assert_eq!(r.subintervals, 0);
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// `1/x` on `[−1, 1]` meets `+∞` at the centre node `−1 + 1 = +0` (QUAD-*-INF-GK-EVALS).
///
/// Verifies: NUM-019
#[test]
fn infinity_stops_the_run() {
    fn check<R: Real>() {
        // f(x) = 1/x with IEEE 754's 1/(+0) = +∞: the double-double backend's division by zero
        // gives NaN (its reciprocal is formed with an FMA on 1/hi), so the value at 0 is written
        // out; elsewhere this is the backend's 1/x.
        let reciprocal = |x: R| {
            if x == R::ZERO {
                R::from_f64(f64::INFINITY)
            } else {
                R::ONE / x
            }
        };
        let r = integrate(reciprocal, -R::ONE, R::ONE, &options::<R>());
        let id = format!("QUAD-{}-INF-GK-EVALS", tag::<R>());
        assert_eq!(r.evaluations, Bound::load(&id).count(), "{id}");
        assert_eq!(r.termination, Termination::NonFiniteValue);
        assert_eq!(r.last_x.to_parts().0.to_bits(), 0.0_f64.to_bits());
        assert!(Real::is_nan(r.value));
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// A NaN in a later bisection reports the totals of the last complete state.
///
/// Verifies: NUM-019
#[test]
fn late_nan_reports_the_last_complete_state() {
    let peak = |x: f64| 1.0 / Real::mul_add(x - 0.25, x - 0.25, Real::powi(2.0, -20));
    let before = integrate(
        peak,
        0.0,
        1.0,
        &Options {
            max_evals: Some(45),
            ..options::<f64>()
        },
    );
    assert_eq!(before.termination, Termination::EvaluationBudget);
    // The same run, with NaN from the first evaluation beyond 45.
    let mut calls = 0_u32;
    let r = integrate(
        |x: f64| {
            calls += 1;
            if calls > 45 { f64::NAN } else { peak(x) }
        },
        0.0,
        1.0,
        &options::<f64>(),
    );
    assert_eq!(r.termination, Termination::NanEncountered);
    assert_eq!(r.evaluations, 46);
    assert_eq!(r.value.to_bits(), before.value.to_bits());
    assert_eq!(r.error_estimate.to_bits(), before.error_estimate.to_bits());
    assert_eq!(r.subintervals, before.subintervals);
}

/// A caller's budget of 100 on PEAK (QUAD-*-BUDGET-GK-EVALS): the next bisection would exceed
/// it, so the run stops with `EvaluationBudget` and an estimate above `τ`.
///
/// Verifies: NUM-019
#[test]
fn caller_budget_is_respected() {
    fn check<R: Real>() {
        let peak = |x: R| {
            let d = x - R::from_i32(5) / R::from_i32(16);
            R::ONE / (d * d + Real::powi(R::TWO, -20))
        };
        let o = Options {
            max_evals: Some(100),
            ..options::<R>()
        };
        let r = integrate(peak, R::ZERO, R::ONE, &o);
        let id = format!("QUAD-{}-BUDGET-GK-EVALS", tag::<R>());
        assert_eq!(r.evaluations, Bound::load(&id).count(), "{id}");
        assert_eq!(r.termination, Termination::EvaluationBudget);
        assert_eq!(r.max_evals, 100);
        assert!(r.error_estimate > r.tolerance);
        // A budget below the first application: no evaluation.
        let o = Options {
            max_evals: Some(10),
            ..options::<R>()
        };
        let r = integrate(peak, R::ZERO, R::ONE, &o);
        assert_eq!(
            (r.evaluations, r.termination),
            (0, Termination::EvaluationBudget)
        );
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// The registered false convergence (QUAD-*-BLIND-BUMP-GK-EVALS): value +0, estimate 0,
/// `Converged`, although the integral is QUAD-BLIND-BUMP-VALUE.
///
/// Verifies: NUM-019, NUM-017
#[test]
fn blind_bump_is_a_registered_false_convergence() {
    fn check<R: Real>() {
        let bump = |x: R| {
            let z = (x - R::from_i32(5) / R::from_i32(16)) / Real::powi(R::TWO, -20);
            Real::exp(-Real::scale(z * z, 0.5))
        };
        let r = integrate(bump, -R::ONE, R::ONE, &options::<R>());
        let id = format!("QUAD-{}-BLIND-BUMP-GK-EVALS", tag::<R>());
        assert_eq!(r.evaluations, Bound::load(&id).count(), "{id}");
        assert_eq!(r.termination, Termination::Converged);
        assert_eq!(r.value.to_parts().0.to_bits(), 0.0_f64.to_bits());
        assert_eq!(r.error_estimate, R::ZERO);
        let mut cc = consts();
        assert!(!closed_form("QUAD-BLIND-BUMP-VALUE", &mut cc).is_zero());
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// The divergent `∫_0^1 dx/x` never converges (QUAD-DIVERGENT-CONVERGED-RUNS).
///
/// Verifies: NUM-019
#[test]
fn divergent_integral_never_converges() {
    fn run<R: Real>() -> QuadResult<R> {
        integrate(|x: R| R::ONE / x, R::ZERO, R::ONE, &options::<R>())
    }
    let f = run::<f64>();
    let d = run::<DoubleDouble>();
    eprintln!(
        "divergent: f64 {:?} {}, dd {:?} {}",
        f.termination, f.evaluations, d.termination, d.evaluations
    );
    let bad = u32::from(f.converged() || f.error_estimate <= f.tolerance)
        + u32::from(d.converged() || d.error_estimate <= d.tolerance);
    assert_eq!(bad, Bound::load("QUAD-DIVERGENT-CONVERGED-RUNS").count());
}

/// A workspace shorter than the pieces gives `CapacityExhausted` without evaluation; one
/// segment allows the first application only.
///
/// Verifies: NUM-019, API-004
#[test]
fn tiny_workspaces_are_reported() {
    let o = options::<f64>();
    let f = |x: f64| Real::exp(-(x * x));
    let r = integrate_with_workspace(
        f,
        f64::NEG_INFINITY,
        f64::INFINITY,
        &o,
        &mut [Segment::EMPTY],
    );
    assert_eq!(
        (r.evaluations, r.termination),
        (0, Termination::CapacityExhausted)
    );
    assert!(r.value.is_nan());
    let r = integrate_with_workspace(f, 0.0, 1.0, &o, &mut []);
    assert_eq!(
        (r.evaluations, r.termination),
        (0, Termination::CapacityExhausted)
    );
    let r = integrate_with_workspace(
        |x: f64| 1.0 / Real::sqrt(x),
        0.0,
        1.0,
        &o,
        &mut [Segment::EMPTY],
    );
    assert_eq!(
        (r.evaluations, r.termination),
        (15, Termination::CapacityExhausted)
    );
    assert_eq!(r.max_evals, 15);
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

/// One random run with the evaluation points recorded and checked.
fn property_run<R: Real>(
    kind: Kind,
    a: R,
    b: R,
    parameter: R,
    capacity: usize,
    budget: Option<u32>,
    distances: bool,
) -> Result<(), TestCaseError> {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    // Reversed ends negate the value (API-004).
    let sign = |v: R| if a > b { -v } else { v };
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
    let mut ws = vec![Segment::EMPTY; capacity];
    let o = Options {
        max_evals: budget,
        ..Options::with_tol(R::ZERO, R::EPSILON * Real::powi(R::TWO, 10))
    };
    let r = if distances {
        integrate_with_workspace(
            WithDistances(|p: &Point<R>| {
                points.push(*p);
                f(p.x, p.to_a)
            }),
            a,
            b,
            &o,
            &mut ws,
        )
    } else {
        integrate_with_workspace(
            |x: R| {
                let p = Point {
                    x,
                    to_a: x - lo,
                    to_b: hi - x,
                };
                points.push(p);
                f(x, if Real::is_finite(lo) { x - lo } else { R::ONE })
            },
            a,
            b,
            &o,
            &mut ws,
        )
    };
    // The budget in force and the guaranteed bound m(2C − p).
    let m = u64::try_from(KronrodPair::kronrod_points(o.pair_in_force())).unwrap();
    let pieces: u64 = if Real::is_finite(lo) || Real::is_finite(hi) {
        1
    } else {
        2
    };
    let c = u64::try_from(capacity).unwrap();
    prop_assert!(r.evaluations <= r.max_evals);
    prop_assert!(u64::from(r.evaluations) <= (m * (2 * c)).saturating_sub(m * pieces));
    prop_assert_eq!(r.evaluations as usize, points.len());
    // Every point strictly inside, finite; positive distances.
    for p in &points {
        prop_assert!(Real::is_finite(p.x));
        if distances {
            prop_assert!(p.to_a > R::ZERO && p.to_b > R::ZERO, "{p:?}");
        } else {
            prop_assert!(lo < p.x && p.x < hi, "{lo:?} {hi:?} {p:?}");
        }
    }
    // The heap invariant and the reported sums.
    let n = r.subintervals as usize;
    prop_assert!(n <= capacity);
    let heap = &ws[..n];
    for i in 1..n {
        prop_assert!(!heap[i].precedes(&heap[(i - 1) / 2]), "heap at {i}");
    }
    if n > 0 {
        let mut value = Neumaier::<R>::new();
        let mut estimate = Neumaier::<R>::new();
        for s in heap {
            value.add(s.value());
            estimate.add(s.error_estimate());
            prop_assert!(s.error_estimate() >= s.difference());
        }
        prop_assert_eq!(r.value.to_parts(), sign(value.total()).to_parts());
        prop_assert_eq!(r.error_estimate.to_parts(), estimate.total().to_parts());
    }
    if r.converged() {
        prop_assert!(r.error_estimate <= r.tolerance);
        prop_assert!(Real::is_finite(r.value));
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

/// An end: finite in `[−8, 8]` scaled by `2^e`, or infinite.
fn ends() -> impl Strategy<Value = (f64, f64)> {
    let finite = (-8.0..8.0_f64, -40_i32..8).prop_map(|(x, e)| x * Real::powi(2.0, e));
    let end = prop_oneof![
        6 => finite,
        1 => Just(f64::INFINITY),
        1 => Just(f64::NEG_INFINITY),
    ];
    (end.clone(), end)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// f64: the budget and the bound hold, f is evaluated only strictly inside, the workspace is
    /// a heap whose Neumaier sums are the reported value and estimate.
    ///
    /// Verifies: NUM-017, NUM-019, API-004
    #[test]
    fn f64_runs_keep_their_invariants(
        kind in kinds(),
        (a, b) in ends(),
        parameter in 0.0..1.0_f64,
        capacity in 1_usize..64,
        budget in proptest::option::of(0_u32..2000),
        distances in any::<bool>(),
    ) {
        property_run::<f64>(kind, a, b, parameter, capacity, budget, distances)?;
    }

    /// Double-double: the same invariants.
    ///
    /// Verifies: NUM-017, NUM-019, API-004
    #[test]
    fn dd_runs_keep_their_invariants(
        kind in kinds(),
        (a, b) in ends(),
        parameter in 0.0..1.0_f64,
        capacity in 1_usize..24,
        budget in proptest::option::of(0_u32..2000),
        distances in any::<bool>(),
    ) {
        let dd = DoubleDouble::from_f64;
        property_run::<DoubleDouble>(kind, dd(a), dd(b), dd(parameter), capacity, budget, distances)?;
    }
}
