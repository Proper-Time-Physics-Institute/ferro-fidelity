// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Accuracy and tolerance proportionality of DOPRI5 and DOP853 (ROADMAP 10.3; NUM-030; ADR-0012
//! Evidence): every accuracy run `ODE-<F64|DD>-<method>-<problem>-T<NN>-ERR` of
//! `tests/vectors/ode.toml` (rtol = atol = 10⁻ᴺᴺ, default options) ends `Reached` at `t_end`
//! exactly, with `max_i |y_i − y_i(t_end)| / max(1, |y_i(t_end)|) / tol` within the row's bound
//! against the references `ODE-REF-*` (exact difference in astro-float), and the least-squares
//! slope of log error against log tolerance over each problem's runs is within its `-SLOPE` row.
//! Each run's accepted, rejected and evaluation counts equal the model's in the row's notes, which
//! pins the error norm and the controller step by step (the bounds alone do not).
//! The runs are found by id in the vector file; every failing row is listed before the test fails.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    Bound, PROBLEMS, consts, counts_differ, global_error, method_of_id, ode_vectors, reached,
    references, run_problem, slope, tol_of_id,
};
use ferro_fidelity_ode::{DoubleDouble, Method, Real};

/// Run every accuracy and slope row of `backend` (`F64` or `DD`) on `R`; return the failures.
fn accuracy_rows<R: Real>(backend: &str) -> Vec<String> {
    let mut cc = consts();
    let ids: Vec<String> = ode_vectors()
        .iter()
        .map(|v| v["id"].as_str().unwrap().to_owned())
        .collect();
    let mut failures = Vec::new();
    let mut runs = 0;
    for p in PROBLEMS {
        let refs = references(p.pid, p.n, &mut cc);
        for method in Method::ALL {
            let name = match method {
                Method::Dopri5 => "DOPRI5",
                Method::Dop853 => "DOP853",
            };
            let prefix = format!("ODE-{backend}-{name}-{}-T", p.pid);
            let mut errs = Vec::new();
            let mut tols = Vec::new();
            for id in ids
                .iter()
                .filter(|i| i.starts_with(&prefix) && i.ends_with("-ERR"))
            {
                assert_eq!(method_of_id(id), method);
                p.check_span(id);
                let tol = tol_of_id(id);
                let (r, y, _) = run_problem::<R>(p, method, tol);
                runs += 1;
                let bound = Bound::load(id);
                // The counts pin the error norm and the controller step by step: the model's
                // notes give them for every run (ADR-0012's norm, scᵢ with max(|y₀ᵢ|, |y₁ᵢ|)).
                assert!(
                    common::model_counts(id).is_some(),
                    "{id}: no model counts in the notes"
                );
                if let Some(d) = counts_differ(id, &r) {
                    failures.push(d);
                }
                if !reached(&r, R::from_i32(p.t_end)) {
                    failures.push(format!("{id}: {:?} at t = {:?}", r.termination, r.t));
                    continue;
                }
                let ratio = global_error(&y, &refs) / tol;
                println!(
                    "{id}: error/tol {ratio:.4e} (bound {}), accepted {}, rejected {}, evals {}",
                    bound.allowed(),
                    r.steps_accepted,
                    r.steps_rejected,
                    r.rhs_evaluations
                );
                if !bound.holds(ratio) {
                    failures.push(format!(
                        "{id}: error/tol {ratio:.4e} above the bound {}",
                        bound.allowed()
                    ));
                }
                errs.push(ratio * tol);
                tols.push(tol);
            }
            let slope_id = format!("ODE-{backend}-{name}-{}-SLOPE", p.pid);
            let s = Bound::load(&slope_id);
            assert!(errs.len() >= 2, "{slope_id}: fewer than two runs");
            let measured = slope(&errs, &tols);
            println!(
                "{slope_id}: slope {measured:.4} (registered {} +- {})",
                s.value,
                s.allowed()
            );
            if !s.holds(measured) {
                failures.push(format!(
                    "{slope_id}: slope {measured:.4}, registered {} +- {}",
                    s.value,
                    s.allowed()
                ));
            }
        }
    }
    assert!(runs > 0, "no accuracy rows for {backend}");
    failures
}

/// Every f64 accuracy run within its bound, every f64 slope within its band.
///
/// Verifies: NUM-030
#[test]
fn f64_accuracy_and_proportionality_rows() {
    let failures = accuracy_rows::<f64>("F64");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every double-double accuracy run within its bound, every double-double slope within its band.
///
/// Verifies: NUM-030
#[test]
fn double_double_accuracy_and_proportionality_rows() {
    let failures = accuracy_rows::<DoubleDouble>("DD");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
