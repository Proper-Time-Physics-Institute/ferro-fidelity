// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The registered Cholesky runs (ROADMAP sub-step 7.3; NUM-024, NUM-022): every CHOL row of
//! `tests/vectors/least-squares.toml` in f64 and double-double, on the problems of the golden
//! table `tests/vectors/golden/lsq_chol.csv`. For each run: the status against its -STATUS row
//! (which states it) and the breakdown column against its -COLUMN row; for a factored run, the
//! componentwise backward error `max |R̂ᵀR̂ − A|_ij/(|R̂ᵀ||R̂|)_ij` against the -CHOL-BWD row, the
//! solve residual `max |b − Ax̂|_i/(|R̂ᵀ||R̂||x̂|)_i` of `cholesky_solve` against the -CHOL-SOLVE
//! row (both evaluated exactly: astro-float at a precision where every operation of the measure is
//! exact, and the comparison `num ≤ tol·den` made exactly), and `q = κ̂₁/κ₁ − 1` against the -COND
//! row, `κ₁` the table's 45-digit reference. For a breakdown run, the reported pivot `d_j` is
//! printed with its difference from the table's exact pivot (`breakdown`, rational `LDLᵀ`), for
//! information: no row registers it.
//!
//! The double-double -STATUS and -COLUMN rows are provisional calibrations of ROADMAP 7.2
//! (calibrated on mpmath at 106 bits, not on the double-word arithmetic of the backend); this
//! test is their verification against the Rust double-double output, which 7.2 deferred to 7.3.
//!
//! Every run is measured and printed before any assertion, so one failure reports the whole
//! table (`cargo nextest run --no-capture` shows it).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::{
    Bound, CholProblem, EXACT, P, RM, Worst, big_f64, chol_problems, consts, exact,
    expected_cholesky_status, has, ids_matching, input, matrix, parse_dec, ratio_f64, to_f64,
    vector, within,
};
use ferro_fidelity_lsq::{
    CholeskyStatus, DoubleDouble, Real, SolveStatus, cholesky, cholesky_solve, cholesky_work_len,
};

/// The measures of one run.
struct Measured {
    id: String,
    status: CholeskyStatus,
    column: usize,
    pivot: f64,
    iterations: u32,
    min_pivot_ratio: f64,
    /// measure/bound of -CHOL-BWD, -CHOL-SOLVE; q/tolerance of -COND (factored runs only).
    bwd: Option<f64>,
    solve: Option<f64>,
    cond_q: Option<f64>,
    /// q itself (the lower end of the target constrains it).
    q: Option<f64>,
    /// The leading word of the reported condition estimate.
    cond_estimate: f64,
    status_mismatch: bool,
    failures: Vec<String>,
}

/// The exact `|R̂|` entries `|r_ij|` (upper triangle, zero below) and the signed entries.
fn exact_factor<R: Real>(a: &[R], n: usize) -> Vec<BigFloat> {
    (0..n * n)
        .map(|k| {
            let (i, j) = (k % n, k / n);
            if i <= j {
                exact(a[k])
            } else {
                BigFloat::from_f64(0.0, EXACT)
            }
        })
        .collect()
}

/// `(max ratio, all within)` of the -CHOL-BWD measure.
fn backward_measure(p: &CholProblem, r: &[BigFloat], tol: f64) -> (f64, bool) {
    let n = p.n;
    let mut worst = 0.0_f64;
    let mut ok = true;
    for j in 0..n {
        for i in 0..=j {
            let mut s = BigFloat::from_f64(0.0, EXACT);
            let mut d = BigFloat::from_f64(0.0, EXACT);
            for q in 0..=i {
                let (ri, rj) = (&r[q + i * n], &r[q + j * n]);
                s = s.add(&ri.mul(rj, EXACT, RM), EXACT, RM);
                d = d.add(&ri.abs().mul(&rj.abs(), EXACT, RM), EXACT, RM);
            }
            let (h, l) = p.a[i + j * n].unwrap();
            let aij = big_f64(h, EXACT).add(&big_f64(l, EXACT), EXACT, RM);
            let num = s.sub(&aij, EXACT, RM).abs();
            if d.is_zero() {
                ok &= num.is_zero();
            } else {
                ok &= within(&num, tol, &d);
                worst = worst.max(ratio_f64(&num, &d));
            }
        }
    }
    (worst, ok)
}

/// `(max ratio, all within)` of the -CHOL-SOLVE measure for the solution `x`.
fn solve_measure(p: &CholProblem, r: &[BigFloat], x: &[BigFloat], tol: f64) -> (f64, bool) {
    let n = p.n;
    let zero = || BigFloat::from_f64(0.0, EXACT);
    // |R^T||R| (symmetric), from the exact factor.
    let mut g = vec![zero(); n * n];
    for j in 0..n {
        for i in 0..n {
            let mut s = zero();
            for q in 0..=i.min(j) {
                s = s.add(
                    &r[q + i * n].abs().mul(&r[q + j * n].abs(), EXACT, RM),
                    EXACT,
                    RM,
                );
            }
            g[i + j * n] = s;
        }
    }
    let mut worst = 0.0_f64;
    let mut ok = true;
    for i in 0..n {
        let (bh, bl) = p.b[i];
        let mut res = big_f64(bh, EXACT).add(&big_f64(bl, EXACT), EXACT, RM);
        let mut den = zero();
        for j in 0..n {
            let (h, l) = p.a[i.min(j) + i.max(j) * n].unwrap();
            let aij = big_f64(h, EXACT).add(&big_f64(l, EXACT), EXACT, RM);
            res = res.sub(&aij.mul(&x[j], EXACT, RM), EXACT, RM);
            den = den.add(&g[i + j * n].mul(&x[j].abs(), EXACT, RM), EXACT, RM);
        }
        let num = res.abs();
        if den.is_zero() {
            ok &= num.is_zero();
        } else {
            ok &= within(&num, tol, &den);
            worst = worst.max(ratio_f64(&num, &den));
        }
    }
    (worst, ok)
}

/// The lower end of the -COND target, from the row's quantity ("the test passes when L <= q").
fn cond_lower(id: &str) -> f64 {
    let q = vector(id)["quantity"].as_str().unwrap();
    let rest = q.split("the test passes when ").nth(1).unwrap();
    rest.split(" <= q").next().unwrap().trim().parse().unwrap()
}

/// Run and check one problem in backend `R` (`tag` F64 or DD).
fn measure<R: Real>(tag: &str, p: &CholProblem) -> Measured {
    let id = format!("LSQ-{tag}-{}", p.base());
    let n = p.n;
    let mut failures = Vec::new();
    let mut a = matrix::<R>(p);
    let mut work = vec![R::ZERO; cholesky_work_len(n)];
    let res = cholesky(&mut a, n, &mut work);

    // The strict lower triangle is neither read nor written: it still holds NaN.
    for j in 0..n {
        for i in j + 1..n {
            if !a[i + j * n].to_parts().0.is_nan() {
                failures.push(format!("{id}: strict lower entry ({i}, {j}) written"));
            }
        }
    }

    let status_id = format!("{id}-STATUS");
    let expected = expected_cholesky_status(&status_id);
    assert_eq!(Bound::load(&status_id).exact_integer(), 0);
    let status_mismatch = res.status != expected;
    if status_mismatch {
        failures.push(format!(
            "{status_id}: status {:?}, expected {expected:?}",
            res.status
        ));
    }
    let column = Bound::load(&format!("{id}-COLUMN")).exact_integer();
    if res.column != column {
        failures.push(format!(
            "{id}-COLUMN: column {}, expected {column}",
            res.column
        ));
    }

    // Informational (no row registers it): the breakdown pivot d_j against the table's exact
    // pivot (`breakdown`, j = 1, rational LDLᵀ). The computed d_j carries the rounding of the
    // earlier columns (f64 INDEF-N8: -1.9999999999999964 against -2, as the binary64 model).
    if res.status == CholeskyStatus::NotPositiveDefinite {
        let mut cc = consts();
        let exact_pivot = parse_dec(&p.breakdown[&1], &mut cc);
        let (h, l) = res.pivot.to_parts();
        let diff = if h.is_finite() {
            let got = big_f64(h, P).add(&big_f64(l, P), P, RM);
            to_f64(&got.sub(&exact_pivot, P, RM).abs())
        } else {
            f64::INFINITY
        };
        println!(
            "{id}: breakdown pivot {:?}, table {}, |difference| {diff:e}",
            res.pivot.to_f64(),
            p.breakdown[&1]
        );
    }

    let (mut bwd, mut solve, mut cond_q, mut q_seen) = (None, None, None, None);
    let factored = res.status == CholeskyStatus::Factored;
    for kind in ["CHOL-BWD", "CHOL-SOLVE", "COND"] {
        let rid = format!("{id}-{kind}");
        if has(&rid) != factored {
            failures.push(format!(
                "{rid}: row present = {}, factored = {factored}",
                has(&rid)
            ));
        }
    }
    if factored && has(&format!("{id}-CHOL-BWD")) {
        let r = exact_factor(&a, n);

        let b_row = Bound::load(&format!("{id}-CHOL-BWD"));
        assert_eq!(b_row.value, 0.0);
        let (w, ok) = backward_measure(p, &r, b_row.abs);
        bwd = Some(w / b_row.abs);
        if !ok {
            failures.push(format!("{}: ratio {w:e} above {:e}", b_row.id, b_row.abs));
        }

        let s_row = Bound::load(&format!("{id}-CHOL-SOLVE"));
        assert_eq!(s_row.value, 0.0);
        let mut x: Vec<R> = p.b.iter().map(|&v| input::<R>(v)).collect();
        let st = cholesky_solve(&a, n, &mut x);
        if st == SolveStatus::Solved {
            let xb: Vec<BigFloat> = x.iter().map(|&v| exact(v)).collect();
            let (w, ok) = solve_measure(p, &r, &xb, s_row.abs);
            solve = Some(w / s_row.abs);
            if !ok {
                failures.push(format!("{}: ratio {w:e} above {:e}", s_row.id, s_row.abs));
            }
        } else {
            failures.push(format!("{}: cholesky_solve status {st:?}", s_row.id));
        }

        let c_row = Bound::load(&format!("{id}-COND"));
        assert_eq!(c_row.value, 0.0);
        let mut cc = consts();
        let kappa1 = parse_dec(&p.scalars["kappa1"], &mut cc);
        let (h, l) = res.cond_estimate.to_parts();
        let est = big_f64(h, P).add(&big_f64(l, P), P, RM);
        let q = est
            .div(&kappa1, P, RM)
            .sub(&BigFloat::from_f64(1.0, P), P, RM);
        let lower = cond_lower(&c_row.id);
        let lo_ok = q.cmp(&big_f64(lower, P)).is_some_and(|c| c >= 0);
        let hi_ok = q.cmp(&big_f64(c_row.abs, P)).is_some_and(|c| c <= 0);
        cond_q = Some(to_f64(&q) / c_row.abs);
        q_seen = Some(to_f64(&q));
        if !(lo_ok && hi_ok) {
            failures.push(format!(
                "{}: q = {:e} outside [{lower}, {:e}]",
                c_row.id,
                to_f64(&q),
                c_row.abs
            ));
        }
    }

    Measured {
        id,
        status: res.status,
        column: res.column,
        pivot: res.pivot.to_f64(),
        iterations: res.estimator_iterations,
        min_pivot_ratio: res.min_pivot_ratio.to_f64(),
        bwd,
        solve,
        cond_q,
        q: q_seen,
        cond_estimate: res.cond_estimate.to_parts().0,
        status_mismatch,
        failures,
    }
}

fn opt(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_owned(), |x| format!("{x:.3e}"))
}

/// Every Cholesky run of one precision; returns the measures.
fn run_all<R: Real>(tag: &str, problems: &[CholProblem]) -> Vec<Measured> {
    let out: Vec<Measured> = problems
        .iter()
        .filter(|p| p.runs_in(tag))
        .map(|p| measure::<R>(tag, p))
        .collect();
    println!(
        "{:<36} {:<20} {:>3} {:>11} {:>4} {:>10} {:>10} {:>10} {:>11} {:>11}  kappa_hat",
        "run", "status", "col", "pivot", "it", "bwd/bnd", "solve/bnd", "q/tol", "q", "min r^2/a"
    );
    for m in &out {
        println!(
            "{:<36} {:<20} {:>3} {:>11.3e} {:>4} {:>10} {:>10} {:>10} {:>11} {:>11.3e}  {:?}",
            m.id,
            format!("{:?}", m.status),
            m.column,
            m.pivot,
            m.iterations,
            opt(m.bwd),
            opt(m.solve),
            opt(m.cond_q),
            opt(m.q),
            m.min_pivot_ratio,
            m.cond_estimate
        );
    }
    let (mut wb, mut ws, mut wc) = (Worst::default(), Worst::default(), Worst::default());
    let mut lowest_q = Worst::default();
    for m in &out {
        if let Some(v) = m.bwd {
            wb.see(v, &m.id);
        }
        if let Some(v) = m.solve {
            ws.see(v, &m.id);
        }
        if let Some(v) = m.cond_q {
            wc.see(v, &m.id);
        }
        if let Some(v) = m.q {
            lowest_q.see(-v, &m.id);
        }
    }
    println!(
        "{tag}: largest -CHOL-BWD measure/bound {:.3e} ({}), -CHOL-SOLVE {:.3e} ({}), -COND q/tol {:.3e} ({}); lowest q {:.3e} ({})",
        wb.value, wb.at, ws.value, ws.at, wc.value, wc.at, -lowest_q.value, lowest_q.at
    );
    out
}

fn assert_clean(tag: &str, runs: &[Measured]) {
    let status_ids = ids_matching(&format!("LSQ-{tag}-CHOL-"), "-STATUS");
    assert_eq!(
        runs.len(),
        status_ids.len(),
        "{tag}: every CHOL -STATUS row has a run of the table and vice versa"
    );
    let failures: Vec<&String> = runs.iter().flat_map(|m| &m.failures).collect();
    for f in &failures {
        println!("FAIL {f}");
    }
    assert!(failures.is_empty(), "{tag}: {} failure(s)", failures.len());
}

/// Every CHOL run in f64: status, column, -CHOL-BWD, -CHOL-SOLVE and -COND rows.
///
/// Verifies: NUM-024, NUM-022
#[test]
fn cholesky_rows_f64() {
    let problems = chol_problems();
    let runs = run_all::<f64>("F64", &problems);
    assert_clean("F64", &runs);
}

/// Every CHOL run in double-double: status, column, -CHOL-BWD, -CHOL-SOLVE and -COND rows; the
/// status and column rows are the provisional calibrations of 7.2, verified here.
///
/// Verifies: NUM-024, NUM-022
#[test]
fn cholesky_rows_double_double() {
    let problems = chol_problems();
    let runs = run_all::<DoubleDouble>("DD", &problems);
    assert_clean("DD", &runs);
}

/// LSQ-STATUS-MISMATCHES over the CHOL runs, (ROADMAP 7.4) the committed least-squares runs of
/// the WELL, GRADED, NEARRANK, RANKDEF, KAHAN, TRENDHARM and NIST rows, (7.5) the GLS runs and
/// (7.6) the EIG runs of every problem of `lsq_eig.csv` (f64 and double-double); the 22 WELL
/// m = 512 runs whose inputs are not committed are counted in `full_tables.rs`.
///
/// Verifies: NUM-024, NUM-021, NUM-022, NUM-025
#[test]
fn status_mismatches_over_cholesky_runs() {
    let problems = chol_problems();
    let mut mismatches =
        common::lsq::committed_status_mismatches() + common::eig::eigen_status_mismatches();
    for tag in ["F64", "DD"] {
        let runs = if tag == "F64" {
            run_all::<f64>(tag, &problems)
        } else {
            run_all::<DoubleDouble>(tag, &problems)
        };
        mismatches += runs.iter().filter(|m| m.status_mismatch).count();
    }
    let row = Bound::load("LSQ-STATUS-MISMATCHES");
    assert_eq!(mismatches, row.exact_integer(), "{}", row.id);
}
