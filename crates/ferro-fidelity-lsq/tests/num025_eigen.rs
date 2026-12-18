// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The registered eigen runs (ROADMAP sub-step 7.6; NUM-025): every EIG row of
//! `tests/vectors/least-squares.toml` in f64 and double-double, on every problem of the golden
//! table `tests/vectors/golden/lsq_eig.csv` (whatever problems it holds, so that problems added
//! later are picked up). For each run, eigenvectors requested and the default cap of 50 sweeps:
//! the status against its -STATUS row, the sweeps against the one-sided -SWEEPS row (in f64 also
//! the sweep and rotation counts against the exact binary64 model's, read from that row's source),
//! and where the rows exist
//! * -EIG-REL: `max_j |λ̂_j − λ_j|/λ_j` in units of
//!   `B = (u M (182 √(2n − 4) + 104) + n EPSILON) 8 κ(A_0)` (Demmel & Veselić 1992, Cor. 3.4);
//! * -EIG-VEC: `max_i min_± ‖±v̂_i − v_i‖₂` in units of
//!   `B_i = ((n − 1)^(1/2) (n EPSILON + M (182 √(2n − 4) + 104) u) 8 κ(A_0))/relgap_i + 46 M u`
//!   (Thm 3.11), over the eigenvalues with a reference vector in the table;
//! * -EIG-ABS `max_j |λ̂_j − λ_j|`, -EIG-RESID `‖HV̂ − V̂Λ̂‖₂` in units of `S n u ‖H‖₂`, and -EIG-ORTH
//!   `‖V̂ᵀV̂ − I‖₂` in units of `S n u` (engineering targets).
//!
//! `M` and `S` are the rotations and sweeps the run reports, `u` is read from each row's own text
//! (`2^-53` for f64, `10 * 2^-106` for double-double), `EPSILON` is the backend's and is checked
//! against the -EIG-REL row's text, and the formulas implemented here are checked to be the ones
//! the rows state. The measures are evaluated at 384 bits from the exact outputs (astro-float), the
//! 2-norms by the oracle's Jacobi at 192 bits (`common::lsq::measures::sym_norm2`).
//!
//! The double-double -STATUS and -SWEEPS rows are provisional calibrations of ROADMAP 7.2 (mpmath
//! at 106 bits, not the double-word arithmetic of the backend); this test is their verification
//! against the Rust double-double output, which 7.2 deferred to 7.6.
//!
//! Every run is measured and printed before any assertion, so one failure reports the whole table
//! (`cargo nextest run --no-capture` shows it).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::eig::{EigProblem, eig_problems, expected_eigen_status, run};
use common::lsq::measures::sym_norm2;
use common::{Bound, P, RM, Worst, big_f64, consts, has, ids_matching, parse_dec, to_f64, vector};
use ferro_fidelity_lsq::{DoubleDouble, EigenStatus, Real};
use std::collections::BTreeSet;

/// The formulas of the rows, as their quantities state them (checked before use).
const REL_FORMULA: &str = "B = (u M (182 sqrt(2n - 4) + 104) + n EPSILON) 8 kappa(A_0)";
const VEC_FORMULA: &str = "B_i = ((n - 1)^(1/2) (n EPSILON + M (182 sqrt(2n - 4) + 104) u) 8 kappa(A_0))/relgap_i + 46 M u";
const VEC_RELGAP: &str =
    "relgap_i = min over k != i of |lambda_k - lambda_i|/sqrt(lambda_i lambda_k)";
const ABS_UNIT: &str = "in units of S n u ||H||_2";
const ORTH_UNIT: &str = "in units of S n u with S the sweeps reported";

fn num(x: f64) -> BigFloat {
    BigFloat::from_f64(x, P)
}

fn from_usize(k: usize) -> BigFloat {
    num(f64::from(u32::try_from(k).unwrap()))
}

/// A backend value at precision P.
fn big<R: Real>(x: R) -> BigFloat {
    let (h, l) = x.to_parts();
    assert!(h.is_finite() && l.is_finite(), "non-finite {x:?}");
    big_f64(h, P).add(&big_f64(l, P), P, RM)
}

/// The value of `<key> = [a * ]2^e` in `text` (up to the next `,`, `)` or `"`), exactly: every
/// occurrence of that form must agree, and other occurrences of `<key> = ` (such as a problem's
/// vector `u = [2, 1, ...]`) are ignored.
fn power_expr(text: &str, key: &str) -> BigFloat {
    let mut found: Option<BigFloat> = None;
    for rest in text.split(&format!("{key} = ")).skip(1) {
        let expr = rest.split([',', ')', '"']).next().unwrap().trim();
        let (factor, power) = expr.split_once(" * ").unwrap_or(("1", expr));
        let (Some(e), Ok(f)) = (
            power.strip_prefix("2^").and_then(|e| e.parse::<i32>().ok()),
            factor.parse::<u32>(),
        ) else {
            continue;
        };
        let mut p2 = num(1.0);
        p2.set_exponent(p2.exponent().unwrap() + e);
        let v = num(f64::from(f)).mul(&p2, P, RM);
        if let Some(prev) = &found {
            assert_eq!(prev.cmp(&v), Some(0), "two values of {key} in {text}");
        }
        found = Some(v);
    }
    found.unwrap_or_else(|| panic!("no '{key} = [a * ]2^e' in {text}"))
}

fn le(a: &BigFloat, b: &BigFloat) -> bool {
    a.cmp(b).is_some_and(|c| c <= 0)
}

fn max(a: BigFloat, b: BigFloat) -> BigFloat {
    if le(&a, &b) { b } else { a }
}

fn norm2_vec(v: &[BigFloat]) -> BigFloat {
    let mut s = num(0.0);
    for t in v {
        s = s.add(&t.mul(t, P, RM), P, RM);
    }
    s.sqrt(P, RM)
}

/// `182 √(2n − 4) + 104` (`√(2n − 4)` read as 0 for `n < 2`).
fn dv_factor(n: usize) -> BigFloat {
    let r = if n < 2 {
        num(0.0)
    } else {
        from_usize(2 * n - 4).sqrt(P, RM)
    };
    num(182.0).mul(&r, P, RM).add(&num(104.0), P, RM) // lint: allow-literal(constants of the rows' formula, checked against REL_FORMULA and VEC_FORMULA)
}

/// One measured row: its id, measure/bound and the row's tolerance.
struct RowMeasure {
    id: String,
    ratio: f64,
    tol: f64,
    ok: bool,
}

/// The measures of one run.
struct Measured {
    id: String,
    status: EigenStatus,
    sweeps: u32,
    sweeps_max: usize,
    model_sweeps: String,
    rotations: u64,
    rows: Vec<RowMeasure>,
    evaluated: Vec<String>,
    failures: Vec<String>,
}

/// The model's count in a -SWEEPS row's source ("the model's count plus 2, 7 + 2").
fn model_sweeps(id: &str) -> String {
    let s = vector(id)["source"].as_str().unwrap();
    s.split("plus 2, ")
        .nth(1)
        .and_then(|r| r.split(" + 2").next())
        .unwrap_or("?")
        .to_owned()
}

/// The model's rotation count in a -SWEEPS row's source ("…; rotations 100).").
fn model_rotations(id: &str) -> String {
    let s = vector(id)["source"].as_str().unwrap();
    s.rsplit("rotations ")
        .next()
        .and_then(|r| r.split(')').next())
        .unwrap_or("?")
        .to_owned()
}

/// The full symmetric input `H` at precision P (column-major).
fn full_h(p: &EigProblem) -> Vec<BigFloat> {
    let n = p.n;
    (0..n * n)
        .map(|k| {
            let (i, j) = (k % n, k / n);
            let (h, l) = p.a[i.min(j) + i.max(j) * n].unwrap();
            big_f64(h, P).add(&big_f64(l, P), P, RM)
        })
        .collect()
}

/// Run and check one problem in backend `R` (`tag` F64 or DD).
fn measure<R: Real>(tag: &str, p: &EigProblem) -> Measured {
    let id = p.run_id(tag);
    let n = p.n;
    let mut failures = Vec::new();
    let mut evaluated = Vec::new();
    let mut rows = Vec::new();
    let out = run::<R>(p);
    let res = out.res;

    // The strict lower triangle is neither read nor written.
    for j in 0..n {
        for i in j + 1..n {
            if !out.a[i + j * n].to_parts().0.is_nan() {
                failures.push(format!("{id}: strict lower entry ({i}, {j}) written"));
            }
        }
    }

    let status_id = format!("{id}-STATUS");
    let expected = expected_eigen_status(&status_id);
    assert_eq!(Bound::load(&status_id).exact_integer(), 0);
    evaluated.push(status_id.clone());
    if res.status != expected {
        failures.push(format!(
            "{status_id}: status {:?}, expected {expected:?}",
            res.status
        ));
    }

    let sweeps_id = format!("{id}-SWEEPS");
    let sweeps_row = Bound::load(&sweeps_id);
    let sweeps_max = sweeps_row.abs;
    assert!(sweeps_max >= 0.0 && sweeps_max.fract() == 0.0);
    let sweeps_max: usize = format!("{sweeps_max}").parse().unwrap();
    evaluated.push(sweeps_id.clone());
    if usize::try_from(res.sweeps).unwrap() > sweeps_max {
        failures.push(format!(
            "{sweeps_id}: sweeps {} above the registered {sweeps_max}",
            res.sweeps
        ));
    }
    // In f64 the model is the ADR-0011 algorithm in binary64, exactly (the -SWEEPS row's source),
    // so the run must reproduce its sweep and rotation counts: this pins the stopping test, the
    // pair order and the convergence rule, which the one-sided -SWEEPS bound alone does not. The
    // double-double model is mpmath at 106 bits, not the backend's arithmetic, so it is not pinned.
    if tag == "F64" {
        let (ms, mr) = (model_sweeps(&sweeps_id), model_rotations(&sweeps_id));
        if res.sweeps.to_string() != ms || res.rotations.to_string() != mr {
            failures.push(format!(
                "{sweeps_id}: sweeps {} and rotations {} differ from the binary64 model's {ms} and {mr}",
                res.sweeps, res.rotations
            ));
        }
    }

    let converged = res.status == EigenStatus::Converged;
    if converged {
        let mut cc = consts();
        let lam: Vec<BigFloat> = p.values.iter().map(|s| parse_dec(s, &mut cc)).collect();
        let lam_hat: Vec<BigFloat> = out.values.iter().map(|&v| big(v)).collect();
        let vhat: Vec<BigFloat> = out.vectors.iter().map(|&v| big(v)).collect();
        let m = from_usize(usize::try_from(res.rotations).unwrap());
        let s = num(f64::from(res.sweeps));
        let nb = from_usize(n);
        let eps = big(R::EPSILON);
        let norm_h = parse_dec(&p.scalars["norm2"], &mut cc);

        // Check one row: `measure ≤ tol·unit` (non-negative values), recorded with its ratio.
        let mut check = |kind: &str, measure: &BigFloat, unit: &BigFloat| {
            let rid = format!("{id}-{kind}");
            let row = Bound::load(&rid);
            assert_eq!(row.value, 0.0, "{rid}");
            let ok = le(measure, &num(row.abs).mul(unit, P, RM));
            let ratio = if measure.is_zero() {
                0.0
            } else {
                to_f64(&measure.div(unit, P, RM))
            };
            if !ok {
                failures.push(format!("{rid}: measure/unit {ratio:e} above {}", row.abs));
            }
            rows.push(RowMeasure {
                id: rid.clone(),
                ratio,
                tol: row.abs,
                ok,
            });
            evaluated.push(rid);
        };

        let rel_id = format!("{id}-EIG-REL");
        if has(&rel_id) {
            let q = vector(&rel_id)["quantity"].as_str().unwrap();
            assert!(q.contains(REL_FORMULA), "{rel_id}: formula");
            let src = vector(&rel_id)["source"].as_str().unwrap();
            let u = power_expr(src, "u");
            assert_eq!(
                power_expr(src, "EPSILON").cmp(&eps),
                Some(0),
                "{rel_id}: EPSILON"
            );
            let kappa = parse_dec(&p.scalars["kappa_A0"], &mut cc);
            let b = u
                .mul(&m, P, RM)
                .mul(&dv_factor(n), P, RM)
                .add(&nb.mul(&eps, P, RM), P, RM)
                .mul(&num(8.0), P, RM)
                .mul(&kappa, P, RM);
            let mut worst = num(0.0);
            for j in 0..n {
                let e = lam_hat[j].sub(&lam[j], P, RM).abs().div(&lam[j], P, RM);
                worst = max(worst, e);
            }
            check("EIG-REL", &worst, &b);
        }

        let vec_id = format!("{id}-EIG-VEC");
        if has(&vec_id) {
            let q = vector(&vec_id)["quantity"].as_str().unwrap();
            assert!(
                q.contains(VEC_FORMULA) && q.contains(VEC_RELGAP),
                "{vec_id}: formula"
            );
            let count = format!("({} of {n})", p.vectors.len());
            assert!(q.contains(&count), "{vec_id}: {count}");
            let u = power_expr(vector(&vec_id)["source"].as_str().unwrap(), "u");
            let kappa = parse_dec(&p.scalars["kappa_A0"], &mut cc);
            let core = from_usize(n - 1)
                .sqrt(P, RM)
                .mul(
                    &nb.mul(&eps, P, RM)
                        .add(&m.mul(&dv_factor(n), P, RM).mul(&u, P, RM), P, RM),
                    P,
                    RM,
                )
                .mul(&num(8.0), P, RM)
                .mul(&kappa, P, RM);
            let tail = num(46.0).mul(&m, P, RM).mul(&u, P, RM); // lint: allow-literal(constant of the row's formula, checked against VEC_FORMULA)
            // The row passes when every eigenvector is within its own B_i: the worst ratio.
            let mut worst_ratio = num(0.0);
            for (&i, refv) in &p.vectors {
                let v: Vec<BigFloat> = refv.iter().map(|c| parse_dec(c, &mut cc)).collect();
                let col = &vhat[i * n..(i + 1) * n];
                let plus: Vec<BigFloat> =
                    col.iter().zip(&v).map(|(a, b)| a.sub(b, P, RM)).collect();
                let minus: Vec<BigFloat> =
                    col.iter().zip(&v).map(|(a, b)| a.add(b, P, RM)).collect();
                let (dp, dm) = (norm2_vec(&plus), norm2_vec(&minus));
                let d = if le(&dp, &dm) { dp } else { dm };
                let mut gap: Option<BigFloat> = None;
                for k in (0..n).filter(|&k| k != i) {
                    let g = lam[k].sub(&lam[i], P, RM).abs().div(
                        &lam[i].mul(&lam[k], P, RM).sqrt(P, RM),
                        P,
                        RM,
                    );
                    gap = Some(match gap {
                        Some(x) if le(&x, &g) => x,
                        _ => g,
                    });
                }
                let bi = core.div(&gap.unwrap(), P, RM).add(&tail, P, RM);
                worst_ratio = max(worst_ratio, d.div(&bi, P, RM));
            }
            check("EIG-VEC", &worst_ratio, &num(1.0));
        }

        let abs_id = format!("{id}-EIG-ABS");
        if has(&abs_id) {
            let q = vector(&abs_id)["quantity"].as_str().unwrap();
            assert!(q.contains(ABS_UNIT), "{abs_id}: unit");
            let u = power_expr(q, "u");
            let unit = s.mul(&nb, P, RM).mul(&u, P, RM).mul(&norm_h, P, RM);
            let mut worst = num(0.0);
            for j in 0..n {
                worst = max(worst, lam_hat[j].sub(&lam[j], P, RM).abs());
            }
            check("EIG-ABS", &worst, &unit);
        }

        let orth_id = format!("{id}-EIG-ORTH");
        if has(&orth_id) {
            let q = vector(&orth_id)["quantity"].as_str().unwrap();
            assert!(q.contains(ORTH_UNIT), "{orth_id}: unit");
            let u = power_expr(q, "u");
            let mut g = Vec::with_capacity(n * n);
            for j in 0..n {
                for i in 0..n {
                    let mut t = if i == j { num(-1.0) } else { num(0.0) };
                    for k in 0..n {
                        t = t.add(&vhat[k + i * n].mul(&vhat[k + j * n], P, RM), P, RM);
                    }
                    g.push(t);
                }
            }
            let unit = s.mul(&nb, P, RM).mul(&u, P, RM);
            check("EIG-ORTH", &sym_norm2(&g, n), &unit);
        }

        let resid_id = format!("{id}-EIG-RESID");
        if has(&resid_id) {
            let q = vector(&resid_id)["quantity"].as_str().unwrap();
            assert!(q.contains(ABS_UNIT), "{resid_id}: unit");
            let u = power_expr(q, "u");
            let h = full_h(p);
            // R = H V̂ − V̂ Λ̂, then ‖R‖₂ = √‖RᵀR‖₂.
            let mut r = Vec::with_capacity(n * n);
            for j in 0..n {
                for i in 0..n {
                    let mut t = vhat[i + j * n].mul(&lam_hat[j], P, RM).neg();
                    for k in 0..n {
                        t = t.add(&h[i + k * n].mul(&vhat[k + j * n], P, RM), P, RM);
                    }
                    r.push(t);
                }
            }
            let mut rtr = Vec::with_capacity(n * n);
            for j in 0..n {
                for i in 0..n {
                    let mut t = num(0.0);
                    for k in 0..n {
                        t = t.add(&r[k + i * n].mul(&r[k + j * n], P, RM), P, RM);
                    }
                    rtr.push(t);
                }
            }
            let norm_r = sym_norm2(&rtr, n).sqrt(P, RM);
            let unit = s.mul(&nb, P, RM).mul(&u, P, RM).mul(&norm_h, P, RM);
            check("EIG-RESID", &norm_r, &unit);
        }

        if !Real::is_finite(res.off_measure) {
            failures.push(format!("{id}: Converged with a non-finite off measure"));
        }
    }
    for kind in ["EIG-REL", "EIG-VEC", "EIG-ABS", "EIG-ORTH", "EIG-RESID"] {
        let rid = format!("{id}-{kind}");
        if has(&rid) && !evaluated.contains(&rid) {
            failures.push(format!("{rid}: not evaluated (status {:?})", res.status));
        }
    }

    Measured {
        id,
        status: res.status,
        sweeps: res.sweeps,
        sweeps_max,
        model_sweeps: model_sweeps(&sweeps_id),
        rotations: res.rotations,
        rows,
        evaluated,
        failures,
    }
}

fn ratio_of(m: &Measured, kind: &str) -> String {
    m.rows
        .iter()
        .find(|r| r.id.ends_with(&format!("-{kind}")))
        .map_or_else(|| "-".to_owned(), |r| format!("{:.3e}", r.ratio))
}

/// Every eigen run of one precision; returns the measures.
fn run_all<R: Real>(tag: &str, problems: &[EigProblem]) -> Vec<Measured> {
    let out: Vec<Measured> = problems
        .iter()
        .filter(|p| p.runs_in(tag))
        .map(|p| measure::<R>(tag, p))
        .collect();
    println!(
        "{:<34} {:<10} {:>6} {:>5} {:>5} {:>6} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "run", "status", "sweeps", "max", "model", "rot", "rel", "vec", "abs", "orth", "resid"
    );
    for m in &out {
        println!(
            "{:<34} {:<10} {:>6} {:>5} {:>5} {:>6} {:>10} {:>10} {:>10} {:>10} {:>10}",
            m.id,
            format!("{:?}", m.status),
            m.sweeps,
            m.sweeps_max,
            m.model_sweeps,
            m.rotations,
            ratio_of(m, "EIG-REL"),
            ratio_of(m, "EIG-VEC"),
            ratio_of(m, "EIG-ABS"),
            ratio_of(m, "EIG-ORTH"),
            ratio_of(m, "EIG-RESID"),
        );
    }
    for kind in ["EIG-REL", "EIG-VEC", "EIG-ABS", "EIG-ORTH", "EIG-RESID"] {
        let mut w = Worst::default();
        for r in out.iter().flat_map(|m| &m.rows) {
            if r.id.ends_with(&format!("-{kind}")) {
                w.see(r.ratio / r.tol, &r.id);
            }
        }
        println!(
            "{tag}: largest -{kind} measure/bound {:.3e} ({})",
            w.value, w.at
        );
    }
    let mut ws = Worst::default();
    for m in &out {
        let max = f64::from(u32::try_from(m.sweeps_max).unwrap());
        ws.see(f64::from(m.sweeps) / max, &m.id);
    }
    println!(
        "{tag}: largest sweeps/registered {:.3} ({})",
        ws.value, ws.at
    );
    out
}

fn assert_clean(tag: &str, runs: &[Measured]) {
    let prefix = format!("LSQ-{tag}-EIG-");
    let registered: BTreeSet<String> = ids_matching(&prefix, "").into_iter().collect();
    let evaluated: BTreeSet<String> = runs.iter().flat_map(|m| m.evaluated.clone()).collect();
    let missing: Vec<&String> = registered.difference(&evaluated).collect();
    let extra: Vec<&String> = evaluated.difference(&registered).collect();
    let mut failures: Vec<String> = runs.iter().flat_map(|m| m.failures.clone()).collect();
    failures.extend(missing.iter().map(|id| format!("{id}: registered, no run")));
    failures.extend(
        extra
            .iter()
            .map(|id| format!("{id}: evaluated, not registered")),
    );
    failures.extend(
        runs.iter()
            .flat_map(|m| &m.rows)
            .filter(|r| !r.ok)
            .map(|r| format!("{}: not within", r.id)),
    );
    for f in &failures {
        println!("FAIL {f}");
    }
    assert!(failures.is_empty(), "{tag}: {} failure(s)", failures.len());
}

/// Every EIG run in f64: -STATUS, -SWEEPS, -EIG-REL, -EIG-VEC, -EIG-ABS, -EIG-ORTH, -EIG-RESID.
///
/// Verifies: NUM-025
#[test]
fn eigen_rows_f64() {
    let problems = eig_problems();
    let runs = run_all::<f64>("F64", &problems);
    assert_clean("F64", &runs);
}

/// Every EIG run in double-double, the same rows; the -STATUS and -SWEEPS rows are the
/// provisional calibrations of 7.2, verified here.
///
/// Verifies: NUM-025
#[test]
fn eigen_rows_double_double() {
    let problems = eig_problems();
    let runs = run_all::<DoubleDouble>("DD", &problems);
    assert_clean("DD", &runs);
}
