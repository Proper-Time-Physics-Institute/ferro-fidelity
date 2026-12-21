// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-035: every derivative rule of `Dual<R, N>` within its registered bound
//! (`DUAL-<B>-<FN>-DERIV-NORM-ERR`) on its grid of `tests/vectors/golden/dual_derivatives.csv`, in
//! f64 and double-double: each row's operation is evaluated on `Dual<R, 1>` inputs seeded with the
//! row's directions, and |computed − exact| / (u·Σᵢ wᵢⱼ) is measured exactly (astro-float) against
//! the row's 40-digit derivative and weight (u = 2⁻⁵³, or 2⁻¹⁰⁶ in double-double), less the
//! golden decimal's own resolution (half a unit in its last significant digit, so that a rule that
//! rounds nothing measures 0, as its row of bound 0 requires).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::print_stdout,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::{
    Bound, Dd, DerivRow, consts, deriv_rows, eval_row, golden_digits, half_unit, norm_err, op_id,
    parse_dec, unit_bits,
};
use ferro_fidelity_dual::Real;
use std::collections::BTreeMap;

/// The largest normalised error per operation of one backend, with its row count.
fn measure<R: Real>(rows: &[DerivRow], backend: &str) -> BTreeMap<String, (f64, usize)> {
    let mut cc = consts();
    let digits = golden_digits("dual_derivatives.csv");
    let mut worst: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for row in rows.iter().filter(|r| r.backend == backend) {
        let (_, d) = eval_row::<R>(row);
        let exact = parse_dec(&row.exact, &mut cc);
        let weight = parse_dec(&row.weight, &mut cc);
        let res = half_unit(&row.exact, digits, &mut cc);
        let e = norm_err(d, &exact, &res, &weight, unit_bits(backend));
        let slot = worst.entry(row.op.clone()).or_insert((0.0, 0));
        slot.0 = slot.0.max(e);
        slot.1 += 1;
    }
    worst
}

/// Check every operation of `backend` against its row; print the table of measured maxima.
fn check<R: Real>(backend: &str) {
    let rows = deriv_rows();
    let worst = measure::<R>(&rows, backend);
    assert!(!worst.is_empty(), "no {backend} rows in the golden table");
    let mut fails = Vec::new();
    println!("{backend}: operation, rows, largest normalised error, bound (row)");
    for (op, (e, n)) in &worst {
        let id = format!("DUAL-{backend}-{}-DERIV-NORM-ERR", op_id(op));
        let b = Bound::load(&id);
        println!("  {op:<12} {n:>4} {e:>12.4e} {:>8} ({id})", b.allowed());
        if !b.holds(*e) {
            fails.push(format!(
                "{id}: measured {e} {}, bound {}",
                b.unit,
                b.allowed()
            ));
        }
    }
    // Fail closed: every registered derivative row of the backend has rows in the table.
    for v in common::vectors() {
        let id = v["id"].as_str().unwrap();
        if let Some(rest) = id.strip_prefix(&format!("DUAL-{backend}-")) {
            if let Some(op) = rest.strip_suffix("-DERIV-NORM-ERR") {
                assert!(
                    worst.keys().any(|o| op_id(o) == op),
                    "{id}: no rows of its operation in the golden table"
                );
            }
        }
    }
    assert!(fails.is_empty(), "rows not met:\n{}", fails.join("\n"));
}

/// Verifies: NUM-035
#[test]
fn f64_derivatives_within_their_rows() {
    check::<f64>("F64");
}

/// Verifies: NUM-035
#[test]
fn double_double_derivatives_within_their_rows() {
    check::<Dd>("DD");
}

/// Every row of the golden table is read (its count is the registered one).
///
/// Verifies: NUM-035, TST-006
#[test]
fn every_golden_derivative_row_is_read() {
    let n = u64::try_from(deriv_rows().len()).unwrap();
    assert_eq!(n, Bound::load("DUAL-GOLDEN-DERIV-ROWS").count());
}
