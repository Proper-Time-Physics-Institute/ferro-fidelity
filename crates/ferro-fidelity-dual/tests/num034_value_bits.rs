// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-034: the value part of every `Dual<R, N>` result is bit-identical to the same operation on
//! the plain backend `R` (NaN as NaN-ness only): over every grid point of
//! `tests/vectors/golden/dual_derivatives.csv` with N in {0, 1, 4} directions, over the composition
//! functions at the points of `dual_compositions.csv`, and in a randomised property test (rows
//! DUAL-F64-VALUE-BITS-MISMATCHES, DUAL-DD-VALUE-BITS-MISMATCHES).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::print_stdout,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    Bound, Dd, DerivRow, Param, apply, arity, bits, compose, compose_points, deriv_rows,
    dual_jacobian, parse_r,
};
use ferro_fidelity_dual::{Dual, Real};
use proptest::prelude::*;

/// The value of a row's operation on `Dual<R, N>` with the row's directions in component 0, zero
/// in component 1, the argument in component 2 and the negated direction in component 3 (as far
/// as N reaches).
fn dual_value<R: Real, const N: usize>(row: &DerivRow) -> R {
    let args: Vec<Dual<R, N>> = row
        .args
        .iter()
        .zip(&row.dirs)
        .map(|(a, d)| {
            let (a, d) = (parse_r::<R>(a), parse_r::<R>(d));
            let seeds = [d, R::ZERO, a, -d];
            let mut dv = [R::ZERO; N];
            for (o, s) in dv.iter_mut().zip(seeds) {
                *o = s;
            }
            Dual::new(a, dv)
        })
        .collect();
    apply(&row.op, &args, row.param).value()
}

/// The mismatches of one backend over the grids (each case once) and the composition points.
fn mismatches<R: Real>(backend: &str) -> (Vec<String>, usize) {
    let mut seen = std::collections::BTreeSet::new();
    let mut misses = Vec::new();
    let mut results = 0;
    for row in deriv_rows().iter().filter(|r| r.backend == backend) {
        let plain_args: Vec<R> = row.args.iter().map(|a| parse_r::<R>(a)).collect();
        let want = bits(apply(&row.op, &plain_args, row.param));
        // Every direction of every case: values must not depend on derivative parts.
        let key = (row.op.clone(), row.case, row.component);
        if !seen.insert(key) {
            continue;
        }
        for (n, got) in [
            (0, dual_value::<R, 0>(row)),
            (1, dual_value::<R, 1>(row)),
            (4, dual_value::<R, 4>(row)),
        ] {
            results += 1;
            if bits(got) != want {
                misses.push(format!(
                    "{} {backend} case {} component {} N = {n}",
                    row.op, row.case, row.component
                ));
            }
        }
    }
    for p in compose_points().iter().filter(|p| p.backend == backend) {
        let x: Vec<R> = p.args.iter().map(|a| parse_r::<R>(a)).collect();
        let plain = compose(&p.fid, &x);
        let (_, dual) = dual_jacobian(&p.fid, &x);
        for (i, (a, b)) in plain.iter().zip(&dual).enumerate() {
            results += 1;
            if bits(*a) != bits(*b) {
                misses.push(format!("{} {backend} point {} output {i}", p.fid, p.point));
            }
        }
    }
    (misses, results)
}

/// The data lines of a golden table whose second field is `backend`, read from the raw file (not
/// through the parsers the comparison uses).
fn raw_lines(name: &str, backend: &str) -> Vec<Vec<String>> {
    let path = common::root().join("tests/vectors/golden").join(name);
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .skip(1)
        .map(|l| l.split(',').map(str::to_owned).collect::<Vec<_>>())
        .filter(|f| f[1] == backend)
        .collect()
}

/// The number of results the comparison must make for `backend`, derived from the golden tables
/// independently of the comparison loop: three (N = 0, 1, 4) per grid row of the backend, and one
/// per output of each composition point (the rows of its Jacobian). The tables' total row counts are
/// checked against their registered pins DUAL-GOLDEN-DERIV-ROWS and DUAL-GOLDEN-COMPOSE-ROWS.
fn expected_results(backend: &str) -> usize {
    let deriv_total = raw_lines("dual_derivatives.csv", "F64").len()
        + raw_lines("dual_derivatives.csv", "DD").len();
    assert_eq!(
        u64::try_from(deriv_total).unwrap(),
        Bound::load("DUAL-GOLDEN-DERIV-ROWS").count(),
        "dual_derivatives.csv rows"
    );
    let compose_total = raw_lines("dual_compositions.csv", "F64").len()
        + raw_lines("dual_compositions.csv", "DD").len();
    assert_eq!(
        u64::try_from(compose_total).unwrap(),
        Bound::load("DUAL-GOLDEN-COMPOSE-ROWS").count(),
        "dual_compositions.csv rows"
    );
    let grid = raw_lines("dual_derivatives.csv", backend).len();
    // A composition output is one Jacobian row: count the distinct (function, point, row) triples.
    let outputs: std::collections::BTreeSet<(String, String, String)> =
        raw_lines("dual_compositions.csv", backend)
            .into_iter()
            .map(|f| (f[0].clone(), f[2].clone(), f[3].clone()))
            .collect();
    let per_row = [0, 1, 4].len();
    per_row * grid + outputs.len()
}

fn check<R: Real>(backend: &str) {
    let id = format!("DUAL-{backend}-VALUE-BITS-MISMATCHES");
    let row = Bound::load(&id);
    let (misses, results) = mismatches::<R>(backend);
    println!("{id}: {} of {results} results differ", misses.len());
    assert_eq!(results, expected_results(backend), "{id}: results compared");
    assert_eq!(
        u64::try_from(misses.len()).unwrap(),
        row.count(),
        "{id}: {misses:?}"
    );
}

/// Verifies: NUM-034
#[test]
fn f64_values_are_bit_identical() {
    check::<f64>("F64");
}

/// Verifies: NUM-034
#[test]
fn double_double_values_are_bit_identical() {
    check::<Dd>("DD");
}

/// Every operation of the tables, in both backends, on arbitrary binary64 arguments and
/// directions (including values outside the stated domains, where only the values are compared).
fn prop_case(op: &str, a: &[f64], d: &[f64], k: f64, n: i32) -> Result<(), TestCaseError> {
    let p = match op {
        "scale" => Param::Scale(k),
        "powi" => Param::Powi(n),
        _ => Param::None,
    };
    let m = arity(op);
    let plain: Vec<f64> = a[..m].to_vec();
    let duals: Vec<Dual<f64, 2>> = (0..m).map(|i| Dual::new(a[i], [d[i], d[i + 3]])).collect();
    prop_assert_eq!(
        bits(apply(op, &plain, p)),
        bits(apply(op, &duals, p).value()),
        "{} f64",
        op
    );
    let plain: Vec<Dd> = a[..m].iter().map(|&x| Dd::from_f64(x)).collect();
    let duals: Vec<Dual<Dd, 2>> = (0..m)
        .map(|i| {
            Dual::new(
                Dd::from_f64(a[i]),
                [Dd::from_f64(d[i]), Dd::from_f64(d[i + 3])],
            )
        })
        .collect();
    prop_assert_eq!(
        bits(apply(op, &plain, p)),
        bits(apply(op, &duals, p).value()),
        "{} DD",
        op
    );
    Ok(())
}

const OPS: &[&str] = &[
    "add",
    "sub",
    "mul",
    "div",
    "max",
    "min",
    "mul_add",
    "neg",
    "recip",
    "scale",
    "abs",
    "sqrt",
    "cbrt",
    "hypot",
    "exp",
    "exp_m1",
    "exp2",
    "ln",
    "log2",
    "log10",
    "ln_1p",
    "powf",
    "powi",
    "sin",
    "cos",
    "sin_cos.sin",
    "sin_cos.cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atanh",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "floor",
    "round",
    "rem_euclid",
];

proptest! {
    /// Verifies: NUM-034
    #[test]
    fn values_never_depend_on_derivatives(
        op in proptest::sample::select(OPS),
        a in proptest::collection::vec(proptest::num::f64::ANY, 3),
        d in proptest::collection::vec(proptest::num::f64::ANY, 6),
        k in proptest::num::f64::NORMAL,
        n in proptest::num::i32::ANY,
    ) {
        prop_case(op, &a, &d, k, n)?;
    }
}
