// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Observed global order of DOPRI5 and DOP853 in fixed-step mode (ROADMAP 10.3; NUM-030;
//! ADR-0012 Evidence, Order): rows `ODE-<F64|DD>-<method>-ORDER`. HO over `[0, 10]` with the step
//! counts `N` stated in each row; every slope `−d log(err)/d log(N)` between successive counts,
//! `err = max_i |y_i − y_i(10)| / max(1, |y_i(10)|)` against `ODE-REF-HO-Y*`, is within the
//! row's window of the nominal order. (The `-DENSE-ORDER` rows belong to ROADMAP 10.4.)

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    Bound, Sys, consts, global_error, problem, quantity, reached, references, run_system,
};
use ferro_fidelity_ode::{DoubleDouble, Method, Options, Real, Stepping, Tolerance};

/// The step counts `N in [a, b, …]` of a row's text.
fn step_counts(id: &str) -> Vec<u32> {
    let q = quantity(id);
    let at = q.find("N in [").unwrap() + "N in [".len();
    let end = at + q[at..].find(']').unwrap();
    q[at..end]
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn order_row<R: Real>(id: &str, method: Method) {
    let bound = Bound::load(id);
    assert_eq!(
        bound.value,
        f64::from(method.order()),
        "{id}: nominal order"
    );
    let p = problem("HO");
    assert!(quantity(id).contains("on HO over [0, 10]"), "{id}");
    let refs = references(p.pid, p.n, &mut consts());
    let counts = step_counts(id);
    let mut errs = Vec::new();
    for &n in &counts {
        let mut opts = Options::new(method, Tolerance::scalar(R::ZERO, R::ZERO));
        opts.stepping = Stepping::Fixed(n);
        let mut sys = Sys { p, evals: 0 };
        let (r, y, steps) = run_system(&mut sys, R::ZERO, &p.y0(), R::from_i32(p.t_end), &opts);
        assert!(reached(&r, R::from_i32(p.t_end)), "{id} N = {n}: {r:?}");
        assert_eq!(r.steps_accepted, n, "{id}");
        assert_eq!(steps.len(), usize::try_from(n).unwrap(), "{id}");
        errs.push(global_error(&y, &refs));
    }
    for k in 0..counts.len() - 1 {
        let slope = (errs[k] / errs[k + 1]).log(f64::from(counts[k + 1]) / f64::from(counts[k]));
        println!(
            "{id}: N {} -> {}: order {slope:.4}",
            counts[k],
            counts[k + 1]
        );
        bound.check(slope);
    }
}

/// DOPRI5 order 5 and DOP853 order 8 in f64.
///
/// Verifies: NUM-030
#[test]
fn f64_fixed_step_orders() {
    order_row::<f64>("ODE-F64-DOPRI5-ORDER", Method::Dopri5);
    order_row::<f64>("ODE-F64-DOP853-ORDER", Method::Dop853);
}

/// DOPRI5 order 5 and DOP853 order 8 in double-double.
///
/// Verifies: NUM-030
#[test]
fn double_double_fixed_step_orders() {
    order_row::<DoubleDouble>("ODE-DD-DOPRI5-ORDER", Method::Dopri5);
    order_row::<DoubleDouble>("ODE-DD-DOP853-ORDER", Method::Dop853);
}
