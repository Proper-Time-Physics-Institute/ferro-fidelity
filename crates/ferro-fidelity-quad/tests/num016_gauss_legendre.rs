// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Run-time Gauss–Legendre nodes and weights (Newton on `P_n`) and the fixed Gauss–Legendre rule
//! against the pre-registered rows of `tests/vectors/quadrature.toml` (NUM-016, ADR-0010):
//! node and weight errors against the reference table `tests/vectors/golden/gauss_legendre.csv`
//! (ROADMAP sub-step 6.1) and against the Gauss nodes of the committed Kronrod tables (two
//! independent derivations), and single rule applications to a monomial and to Bailey, Jeyabalan
//! & Li 2005 problems 1-4, in f64 and double-double.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::{
    Bound, Worst, abs_diff, big, big_dw, closed_form, consts, eps, legendre_table, parse_dec,
    rel_diff,
};
use ferro_fidelity_quad::{
    DoubleDouble, KronrodPair, NodeStatus, Real, gauss_legendre_nodes, gauss_legendre_rule,
};

/// The orders of QUAD-*-GL-NODES-ERR and -WEIGHTS-ERR checked against the reference table.
const TABLE_ORDERS: [usize; 7] = [5, 10, 20, 40, 64, 100, 128];
/// The orders of the reference table (ROADMAP sub-step 6.1: n = 5..128).
const ALL_ORDERS: core::ops::RangeInclusive<usize> = 5..=128;

/// Nodes and weights of order `n` in `R`, and whether every node met the Newton stopping test
/// (any other status is a failure).
fn rule_report<R: Real>(n: usize) -> (Vec<R>, Vec<R>, bool) {
    let mut x = vec![R::ZERO; n];
    let mut w = vec![R::ZERO; n];
    let report = gauss_legendre_nodes(n, &mut x, &mut w);
    assert!(
        matches!(
            report.status,
            NodeStatus::Converged | NodeStatus::NotConverged
        ),
        "n = {n}: {report:?}"
    );
    assert_eq!(report.written, n);
    assert_eq!(
        report.converged(),
        report.unconverged == 0 && report.first_unconverged.is_none()
    );
    (x, w, report.converged())
}

/// Nodes and weights of order `n` in `R`, asserting a converged report.
fn rule<R: Real>(n: usize) -> (Vec<R>, Vec<R>) {
    let (x, w, converged) = rule_report::<R>(n);
    assert!(
        converged,
        "{} n = {n}: a node did not meet the stopping test",
        R::NAME
    );
    (x, w)
}

/// `n²/4 + 16` (f64) or `n²/2 + 16` (double-double): the weight bound's unit of the rows.
fn weight_unit(n: usize, divisor: f64) -> f64 {
    let n = f64::from(u32::try_from(n).unwrap());
    n * n / divisor + 16.0 // lint: allow-literal(the rows' unit (n^2/4 + 16) or (n^2/2 + 16) EPSILON)
}

/// Worst node error (units of EPSILON, absolute) and weight error (units of the weight unit,
/// relative) of the run-time rules of `orders` against the reference table, and of the Kronrod
/// orders against the Gauss nodes and weights of the committed Kronrod tables.
fn measure<R: Real>(orders: &[usize], divisor: f64, strict: bool) -> (Worst, Worst) {
    let mut cc = consts();
    let table = legendre_table();
    let e = eps::<R>();
    let (mut nodes, mut weights) = (Worst::default(), Worst::default());
    let mut stalled = Vec::new();
    for &n in orders {
        let (x, w, converged) = rule_report::<R>(n);
        assert!(
            converged || !strict,
            "{} n = {n}: a node did not meet the stopping test",
            R::NAME
        );
        if !converged {
            stalled.push(n);
        }
        let rows = &table[&n];
        assert_eq!(rows.len(), n.div_ceil(2));
        for row in rows {
            let i = row.index;
            let dx = abs_diff(&big(x[i]), &parse_dec(&row.node, &mut cc)) / e;
            nodes.see(dx, || format!("n = {n}, index {i} (reference table)"));
            let dw = rel_diff(&big(w[i]), &parse_dec(&row.weight, &mut cc))
                / (e * weight_unit(n, divisor));
            weights.see(dw, || format!("n = {n}, index {i} (reference table)"));
        }
    }
    for pair in KronrodPair::ALL {
        let n = pair.gauss_points();
        let (x, w) = rule::<R>(n);
        let tab = pair.table();
        for (j, (&xg, &wg)) in tab
            .nodes
            .iter()
            .skip(1)
            .step_by(2)
            .zip(tab.gauss_weights)
            .enumerate()
        {
            let dx = abs_diff(&big(x[j]), &big_dw(xg)) / e;
            nodes.see(dx, || format!("n = {n}, index {j} ({pair:?} table)"));
            let dw = rel_diff(&big(w[j]), &big_dw(wg)) / (e * weight_unit(n, divisor));
            weights.see(dw, || format!("n = {n}, index {j} ({pair:?} table)"));
        }
    }
    if !stalled.is_empty() {
        eprintln!(
            "{}: orders reporting NotConverged (accuracy still measured): {stalled:?}",
            R::NAME
        );
    }
    (nodes, weights)
}

fn check_nodes_and_weights<R: Real>(nodes_id: &str, weights_id: &str, divisor: f64) {
    let (nodes, weights) = measure::<R>(&TABLE_ORDERS, divisor, true);
    eprintln!(
        "{}: nodes max {:.3} EPSILON at {}; weights max {:.4} of the unit at {}",
        R::NAME,
        nodes.value,
        nodes.at,
        weights.value,
        weights.at
    );
    Bound::load(nodes_id).check(nodes.value);
    Bound::load(weights_id).check(weights.value);
}

/// Run-time f64 nodes within 2 EPSILON and weights within (n²/4 + 16) EPSILON (QUAD-F64-GL-*).
///
/// Verifies: NUM-016
#[test]
fn f64_nodes_and_weights_meet_the_registered_bounds() {
    check_nodes_and_weights::<f64>("QUAD-F64-GL-NODES-ERR", "QUAD-F64-GL-WEIGHTS-ERR", 4.0);
}

/// Run-time double-double nodes within 4 EPSILON and weights within (n²/2 + 16) EPSILON
/// (QUAD-DD-GL-*).
///
/// Verifies: NUM-016
#[test]
fn dd_nodes_and_weights_meet_the_registered_bounds() {
    check_nodes_and_weights::<DoubleDouble>("QUAD-DD-GL-NODES-ERR", "QUAD-DD-GL-WEIGHTS-ERR", 2.0);
}

/// Every order of the reference table, n = 5..128, under the same bounds as the registered
/// orders (a wider sweep of the rows' rule), every order converged: with the stopping test
/// `|Δx| ≤ 2·EPSILON·max(|x|, 1/8)` of ADR-0010 as corrected on 2026-12-06 no node near 0
/// stalls (the first test, purely relative, left n = 124 in f64 `NotConverged`).
///
/// Verifies: NUM-016
#[test]
fn every_tabulated_order_meets_the_same_bounds() {
    let orders: Vec<usize> = ALL_ORDERS.collect();
    for (name, (nodes, weights), ids) in [
        (
            "f64",
            measure::<f64>(&orders, 4.0, true),
            ["QUAD-F64-GL-NODES-ERR", "QUAD-F64-GL-WEIGHTS-ERR"],
        ),
        (
            "double-double",
            measure::<DoubleDouble>(&orders, 2.0, true),
            ["QUAD-DD-GL-NODES-ERR", "QUAD-DD-GL-WEIGHTS-ERR"],
        ),
    ] {
        eprintln!(
            "{name}, n = 5..128: nodes max {:.3} EPSILON at {}; weights max {:.4} of the unit at {}",
            nodes.value, nodes.at, weights.value, weights.at
        );
        Bound::load(ids[0]).check(nodes.value);
        Bound::load(ids[1]).check(weights.value);
    }
}

/// The nodes ascend strictly in (−1, 1), are exact mirror images with equal weights, the middle
/// node of an odd order is 0, and the weights are positive.
///
/// Verifies: NUM-016
#[test]
fn nodes_are_symmetric_ascending_and_weights_positive() {
    fn check<R: Real>() {
        for n in 1..=ALL_ORDERS.end().to_owned() {
            let (x, w, _) = rule_report::<R>(n);
            for i in 0..n {
                assert_eq!(x[i], -x[n - 1 - i], "{} n = {n}, i = {i}", R::NAME);
                assert_eq!(w[i], w[n - 1 - i], "{} n = {n}, i = {i}", R::NAME);
                assert!(w[i] > R::ZERO);
                assert!(x[i] > -R::ONE && x[i] < R::ONE);
                if i > 0 {
                    assert!(x[i - 1] < x[i], "{} n = {n}, i = {i}", R::NAME);
                }
            }
            if n % 2 == 1 {
                assert_eq!(x[n / 2].to_parts(), (0.0, 0.0));
            }
        }
    }
    check::<f64>();
    check::<DoubleDouble>();
}

/// `|S − I| / (EPSILON ∫|f|)` of one application of the `n`-point rule to `f` on `[a, b]`, with
/// `I = exact` and `f ≥ 0` (so `∫|f| = I`).
fn rule_error<R: Real>(n: usize, f: impl FnMut(R) -> R, a: R, b: R, exact: &BigFloat) -> f64 {
    let (x, w) = rule::<R>(n);
    let s = gauss_legendre_rule(f, a, b, &x, &w);
    assert_eq!(s.evaluations, u32::try_from(n).unwrap());
    rel_diff(&big(s.value), exact) / eps::<R>()
}

/// Problem `k` (1-4) of Bailey, Jeyabalan & Li 2005, Section 6, as in quadrature.toml.
fn bjl<R: Real>(k: usize) -> (fn(R) -> R, R, R) {
    match k {
        1 => (|t: R| t * Real::ln_1p(t), R::ZERO, R::ONE),
        2 => (|t: R| t * t * Real::atan(t), R::ZERO, R::ONE),
        3 => (|t: R| Real::exp(t) * Real::cos(t), R::ZERO, R::FRAC_PI_2),
        4 => (
            |t: R| {
                let r = Real::sqrt(R::TWO + t * t);
                Real::atan(r) / ((R::ONE + t * t) * r)
            },
            R::ZERO,
            R::ONE,
        ),
        _ => unreachable!(),
    }
}

/// One rule application per row: x^(2n − 2) on [−1, 1] and problems 1-4, with `n` = 20 (f64)
/// or 40 (double-double), against the closed forms.
fn check_rules<R: Real>(n: usize, tag: &str) {
    let mut cc = consts();
    let degree = i32::try_from(2 * n - 2).unwrap();
    // I = 2/(degree + 1).
    let exact = BigFloat::from_i32(2, common::P).div(
        &BigFloat::from_i32(degree + 1, common::P),
        common::P,
        common::RM,
    );
    let err = rule_error::<R>(n, |t| Real::powi(t, degree), -R::ONE, R::ONE, &exact);
    eprintln!("{}: POLY-GL{n} {err:.3}", R::NAME);
    Bound::load(&format!("QUAD-{tag}-POLY-GL{n}-ERR")).check(err);
    for k in 1..=4 {
        let id = format!("QUAD-BJL0{k}-VALUE");
        let exact = closed_form(&id, &mut cc);
        let (f, a, b) = bjl::<R>(k);
        let err = rule_error::<R>(n, f, a, b, &exact);
        eprintln!("{}: BJL0{k}-GL{n} {err:.3}", R::NAME);
        Bound::load(&format!("QUAD-{tag}-BJL0{k}-GL{n}-ERR")).check(err);
    }
}

/// The 20-point rule in f64 on x^38 and problems 1-4 (QUAD-F64-POLY-GL20-ERR,
/// QUAD-F64-BJL0[1-4]-GL20-ERR).
///
/// Verifies: NUM-016
#[test]
fn f64_rule_applications_meet_the_registered_bounds() {
    check_rules::<f64>(20, "F64");
}

/// The 40-point rule in double-double on x^78 and problems 1-4 (QUAD-DD-POLY-GL40-ERR,
/// QUAD-DD-BJL0[1-4]-GL40-ERR).
///
/// Verifies: NUM-016
#[test]
fn dd_rule_applications_meet_the_registered_bounds() {
    check_rules::<DoubleDouble>(40, "DD");
}

/// Every order converges in f64 for n = 1..128 and in double-double for n = 1..128 (the
/// registered range; also asserted by every test above).
///
/// Verifies: NUM-016
#[test]
fn every_order_up_to_128_converges() {
    for n in 1..=ALL_ORDERS.end().to_owned() {
        let _ = rule::<f64>(n);
        let _ = rule::<DoubleDouble>(n);
    }
}
