// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-035: the registered composition functions (a rational function, a product of
//! transcendentals, the inverse-square law −r̂/r² and an Arenstorf-type right-hand side) evaluated
//! on duals meet their calibrated targets at the points of
//! `tests/vectors/golden/dual_compositions.csv` (rows `DUAL-<B>-<FID>-JAC-ERR`: row-normalised
//! Jacobian error in u or u²), and central differences of the plain functions with the registered
//! step agree with the dual Jacobians within the smoke band (rows `DUAL-<B>-<FID>-CD-DEV`).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::print_stdout,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use astro_float::BigFloat;
use common::{
    Bound, Dd, P, RM, big, big_f64, compose, compose_points, consts, dual_jacobian, golden_digits,
    half_unit, parse_dec, parse_r, pow2, round_to, text, to_f64, unit_bits,
};
use ferro_fidelity_dual::Real;
use std::collections::BTreeMap;

/// The largest row-normalised Jacobian error (in the backend's unit) and central-difference
/// deviation (relative) per function of one backend.
fn measure<R: Real>(backend: &str) -> BTreeMap<String, (f64, f64, usize)> {
    let mut cc = consts();
    let digits = golden_digits("dual_compositions.csv");
    let step = parse_dec(
        &text(&format!("DUAL-{backend}-CD-STEP-CBRT-EPS"), "value"),
        &mut cc,
    );
    let unit = big_f64(pow2(-unit_bits(backend)));
    let one = BigFloat::from_f64(1.0, P);
    let mut out: BTreeMap<String, (f64, f64, usize)> = BTreeMap::new();
    for p in compose_points().iter().filter(|p| p.backend == backend) {
        let x: Vec<R> = p.args.iter().map(|a| parse_r::<R>(a)).collect();
        let (jac, _) = dual_jacobian(&p.fid, &x);
        // Central differences: h_j = EPSILON^(1/3)·max(1, |x_j|) rounded once to the backend.
        let mut cd: Vec<Vec<R>> = vec![Vec::new(); jac.len()];
        for (j, &xj) in x.iter().enumerate() {
            let ax = big(xj).abs();
            let m = if ax.cmp(&one).unwrap() > 0 {
                ax
            } else {
                one.clone()
            };
            let h: R = round_to(&step.mul(&m, P, RM));
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[j] = xj + h;
            xm[j] = xj - h;
            let (fp, fm) = (compose(&p.fid, &xp), compose(&p.fid, &xm));
            for (i, (a, b)) in fp.iter().zip(&fm).enumerate() {
                cd[i].push((*a - *b) / (h + h));
            }
        }
        let slot = out.entry(p.fid.clone()).or_insert((0.0, 0.0, 0));
        slot.2 += 1;
        for (i, row) in p.jac.iter().enumerate() {
            let exact: Vec<BigFloat> = row.iter().map(|s| parse_dec(s, &mut cc)).collect();
            let scale = exact
                .iter()
                .map(BigFloat::abs)
                .fold(BigFloat::from_f64(0.0, P), |a, b| a.max(&b));
            if scale.is_zero() {
                continue;
            }
            for (j, e) in exact.iter().enumerate() {
                let res = half_unit(&row[j], digits, &mut cc);
                let d = big(jac[i][j]).sub(e, P, RM).abs().sub(&res, P, RM);
                if !d.is_negative() {
                    let v = to_f64(&d.div(&unit.mul(&scale, P, RM), P, RM));
                    slot.0 = slot.0.max(v);
                }
                assert!(jac[i][j].is_finite() && cd[i][j].is_finite());
                let dev = big(cd[i][j]).sub(e, P, RM).abs().div(&scale, P, RM);
                slot.1 = slot.1.max(to_f64(&dev));
            }
        }
    }
    out
}

fn check<R: Real>(backend: &str) {
    let worst = measure::<R>(backend);
    assert!(!worst.is_empty(), "no {backend} composition points");
    let mut fails = Vec::new();
    println!("{backend}: function, points, Jacobian error (bound), CD deviation (band)");
    for (fid, (jac, cd, n)) in &worst {
        let bj = Bound::load(&format!("DUAL-{backend}-{fid}-JAC-ERR"));
        let bc = Bound::load(&format!("DUAL-{backend}-{fid}-CD-DEV"));
        println!(
            "  {fid:<6} {n} {jac:.4e} ({}) {cd:.4e} ({})",
            bj.allowed(),
            bc.allowed()
        );
        if !bj.holds(*jac) {
            fails.push(format!(
                "{}: measured {jac} {}, bound {}",
                bj.id,
                bj.unit,
                bj.allowed()
            ));
        }
        if !bc.holds(*cd) {
            fails.push(format!("{}: measured {cd}, band {}", bc.id, bc.allowed()));
        }
    }
    for fid in ["RAT", "TRANS", "ISQ", "AREN"] {
        assert!(worst.contains_key(fid), "{backend}: no points of {fid}");
    }
    assert!(fails.is_empty(), "rows not met:\n{}", fails.join("\n"));
}

/// Verifies: NUM-035
#[test]
fn f64_compositions_meet_their_targets() {
    check::<f64>("F64");
}

/// Verifies: NUM-035
#[test]
fn double_double_compositions_meet_their_targets() {
    check::<Dd>("DD");
}

/// Every row of the composition table is read (its count is the registered one).
///
/// Verifies: NUM-035, TST-006
#[test]
fn every_golden_composition_row_is_read() {
    let entries: usize = compose_points()
        .iter()
        .map(|p| p.jac.iter().map(Vec::len).sum::<usize>())
        .sum();
    assert_eq!(
        u64::try_from(entries).unwrap(),
        Bound::load("DUAL-GOLDEN-COMPOSE-ROWS").count()
    );
}

/// The double-double step constant is EPSILON^(1/3) within its row's tolerance (a check that the
/// step the smoke test uses is the registered one).
///
/// Verifies: NUM-035
#[test]
fn central_difference_steps_are_the_registered_ones() {
    let mut cc = consts();
    for (backend, eps) in [("F64", f64::EPSILON), ("DD", f64::EPSILON * f64::EPSILON)] {
        let id = format!("DUAL-{backend}-CD-STEP-CBRT-EPS");
        let b = Bound::load(&id);
        let h = parse_dec(&text(&id, "value"), &mut cc);
        // h³ = EPSILON within the row's relative tolerance (three times it, cubed).
        let h3 = h.mul(&h, P, RM).mul(&h, P, RM);
        let rel = h3.sub(&big_f64(eps), P, RM).abs().div(&big_f64(eps), P, RM);
        assert!(
            to_f64(&rel) <= 3.0 * b.rel,
            "{id}: h^3 off by {}",
            to_f64(&rel)
        );
    }
}
