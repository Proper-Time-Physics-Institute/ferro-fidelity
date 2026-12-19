// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The compiled coefficients (`src/tableau.rs`) against the committed coefficient table
//! `crates/ferro-fidelity-ode/tables/ode_tableaus.csv` of the ROADMAP 10.1 generator, and that
//! table against the row ODE-COEF-TABLEAU-ROWS of `tests/vectors/ode.toml` (row count and content SHA-256 of
//! the table without its `generator_source_sha256` line) (NUM-030, TST-006; ADR-0012,
//! Coefficients). Also: the derived error weights against double-word subtraction.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{Bound, root, vector};
use ferro_fidelity_ode::tableau::{self, Dw, Term};
use ferro_fidelity_ode::{DOP853_E3_WEIGHTS, DOPRI5_ERROR_WEIGHTS, DoubleDouble, Real};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write;

const TABLE: &str = "crates/ferro-fidelity-ode/tables/ode_tableaus.csv";

fn table_text() -> String {
    std::fs::read_to_string(root().join(TABLE)).unwrap()
}

/// `(method, kind, i, j) → (hi, lo)` of the committed table.
fn table() -> BTreeMap<(String, String, usize, usize), Dw> {
    let text = table_text();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    assert_eq!(lines.next().unwrap(), "method,kind,i,j,value,exact,hi,lo");
    let mut out = BTreeMap::new();
    for l in lines {
        let f: Vec<&str> = l.split(',').collect();
        assert_eq!(f.len(), 8, "{l}");
        let key = (
            f[0].to_owned(),
            f[1].to_owned(),
            f[2].parse().unwrap(),
            f[3].parse().unwrap(),
        );
        let dw = (hex_f64(f[6]), hex_f64(f[7]));
        assert!(out.insert(key, dw).is_none(), "duplicate {l}");
    }
    out
}

/// A binary64 from Python's `float.hex()` form (`[-]0x1.<13 hex digits>p<exp>`, `0x0.0p+0`).
fn hex_f64(s: &str) -> f64 {
    let (neg, body) = s.strip_prefix('-').map_or((false, s), |b| (true, b));
    let body = body.strip_prefix("0x").unwrap();
    let (mant, exp) = body.split_once('p').unwrap();
    let (lead, frac) = mant.split_once('.').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let bits = if lead == "0" {
        assert!(frac.chars().all(|c| c == '0'), "subnormal {s}");
        0
    } else {
        assert_eq!(lead, "1", "{s}");
        let frac = format!("{frac:0<13}");
        let m = u64::from_str_radix(&frac, 16).unwrap();
        let e = u64::try_from(exp + 1023).unwrap(); // lint: allow-literal(the binary64 exponent bias)
        (e << 52) | m
    };
    let v = f64::from_bits(bits);
    if neg { -v } else { v }
}

/// Compiled rows keyed `(method, kind, i)` (`i = usize::MAX`: the nodes, one per stage).
type Rows = Vec<((&'static str, &'static str, usize), Vec<Term>)>;

/// Every compiled coefficient, keyed as in the table.
fn compiled() -> Rows {
    let nodes =
        |c: &[Dw]| -> Vec<Term> { c.iter().enumerate().map(|(i, &(h, l))| (i, h, l)).collect() };
    let mut out = Vec::new();
    // nodes: one row per i, j = 0; stored here as (i, hi, lo) and re-keyed below
    out.push((("DOPRI5", "c", usize::MAX), nodes(&tableau::DOPRI5_C)));
    out.push((("DOP853", "c", usize::MAX), nodes(&tableau::DOP853_C)));
    let dopri5_a: [&[Term]; 6] = [
        &tableau::DOPRI5_A1,
        &tableau::DOPRI5_A2,
        &tableau::DOPRI5_A3,
        &tableau::DOPRI5_A4,
        &tableau::DOPRI5_A5,
        &tableau::DOPRI5_A6,
    ];
    for (i, row) in dopri5_a.iter().enumerate() {
        out.push((("DOPRI5", "a", i + 1), row.to_vec()));
    }
    out.push((("DOPRI5", "b", 0), tableau::DOPRI5_B.to_vec()));
    out.push((("DOPRI5", "bhat", 0), tableau::DOPRI5_BHAT.to_vec()));
    out.push((("DOPRI5", "d", 0), tableau::DOPRI5_D.to_vec()));
    let dop853_a: [(usize, &[Term]); 14] = [
        (1, &tableau::DOP853_A1),
        (2, &tableau::DOP853_A2),
        (3, &tableau::DOP853_A3),
        (4, &tableau::DOP853_A4),
        (5, &tableau::DOP853_A5),
        (6, &tableau::DOP853_A6),
        (7, &tableau::DOP853_A7),
        (8, &tableau::DOP853_A8),
        (9, &tableau::DOP853_A9),
        (10, &tableau::DOP853_A10),
        (11, &tableau::DOP853_A11),
        (13, &tableau::DOP853_A13),
        (14, &tableau::DOP853_A14),
        (15, &tableau::DOP853_A15),
    ];
    for (i, row) in dop853_a {
        out.push((("DOP853", "a", i), row.to_vec()));
    }
    out.push((("DOP853", "b", 0), tableau::DOP853_B.to_vec()));
    out.push((("DOP853", "e5", 0), tableau::DOP853_E5.to_vec()));
    out.push((("DOP853", "bhat3", 0), tableau::DOP853_BHAT3.to_vec()));
    let d: [&[Term]; 4] = [
        &tableau::DOP853_D0,
        &tableau::DOP853_D1,
        &tableau::DOP853_D2,
        &tableau::DOP853_D3,
    ];
    for (i, row) in d.iter().enumerate() {
        out.push((("DOP853", "d", i), row.to_vec()));
    }
    out
}

/// Every compiled coefficient is the table's double word bit for bit, every table row is
/// compiled exactly once, and the table has the registered row count and content hash.
///
/// Verifies: NUM-030, TST-006
#[test]
fn compiled_coefficients_are_the_committed_table() {
    let tab = table();
    let mut seen = 0;
    for ((method, kind, i), terms) in compiled() {
        let mut last_j = None;
        for (j, hi, lo) in terms {
            let key = if i == usize::MAX {
                (method.to_owned(), kind.to_owned(), j, 0)
            } else {
                assert!(last_j < Some(j), "{method} {kind} {i}: ascending j");
                last_j = Some(j);
                (method.to_owned(), kind.to_owned(), i, j)
            };
            let want = tab
                .get(&key)
                .unwrap_or_else(|| panic!("{key:?} not in the table"));
            assert_eq!(
                (hi.to_bits(), lo.to_bits()),
                (want.0.to_bits(), want.1.to_bits()),
                "{key:?}"
            );
            seen += 1;
        }
    }
    assert_eq!(seen, tab.len(), "a table row is not compiled");
    let rows = Bound::load("ODE-COEF-TABLEAU-ROWS");
    assert_eq!(tab.len(), usize::try_from(rows.count()).unwrap());
    let kept: String = table_text()
        .split_inclusive('\n')
        .filter(|l| !l.starts_with("# generator_source"))
        .collect();
    let mut sha = String::new();
    for b in Sha256::digest(kept.as_bytes()) {
        write!(sha, "{b:02x}").unwrap();
    }
    let source = vector("ODE-COEF-TABLEAU-ROWS")["source"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        source.contains(&format!("content-sha256 {sha}")),
        "table content sha256 {sha} is not the registered one: {source}"
    );
}

/// DOPRI5's `b − b̂` and DOP853's `b − b̂₃` are the double-word differences of the table's
/// entries (within a few `u²` of the double-double subtraction) and have the right stages.
///
/// Verifies: NUM-030
#[test]
fn error_weights_are_the_differences_of_the_table() {
    let get = |row: &[Term], j: usize| {
        row.iter()
            .find(|t| t.0 == j)
            .map_or(DoubleDouble::ZERO, |&(_, h, l)| {
                DoubleDouble::from_parts(h, l)
            })
    };
    let cases: [(&[Term], &[Term], &[Term]); 2] = [
        (
            &DOPRI5_ERROR_WEIGHTS,
            &tableau::DOPRI5_B,
            &tableau::DOPRI5_BHAT,
        ),
        (
            &DOP853_E3_WEIGHTS,
            &tableau::DOP853_B,
            &tableau::DOP853_BHAT3,
        ),
    ];
    for (weights, b, bhat) in cases {
        let mut stages: Vec<usize> = b.iter().chain(bhat).map(|t| t.0).collect();
        stages.sort_unstable();
        stages.dedup();
        assert_eq!(weights.iter().map(|t| t.0).collect::<Vec<_>>(), stages);
        for &(j, hi, lo) in weights {
            let want = get(b, j) - get(bhat, j);
            let got = DoubleDouble::from_parts(hi, lo);
            let tol = Real::abs(want) * DoubleDouble::EPSILON;
            assert!(Real::abs(got - want) <= tol, "stage {j}: {got:?} {want:?}");
            assert_eq!(
                hi.to_bits(),
                (hi + lo).to_bits(),
                "stage {j}: not normalised"
            );
        }
    }
}
