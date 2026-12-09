// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The -OPS rows of the least-squares solver (ROADMAP sub-steps 7.4 and 7.5; NUM-021): the
//! floating-point operations of every committed f64 run (GLS included since 7.5), with the
//! residuals and the covariance requested (and the whitened residuals with `V`), as the rows say
//! and as their `F` counts (7.4 measured them without the covariance; 7.5 measures them again
//! with it), counted by a test-only [`Real`] backend that wraps f64
//! and counts `+`, `−`, `×`, `÷` and `√` (ADR-0011 Evidence, `-OPS`; multiplications by a power
//! of two included, as the calibration model counts them; `mul_add` counts two, `scale` and
//! `recip` one; comparisons, `|x|`, negation and conversions are free), must not exceed the
//! row's bound `1.25·F + 64(m + n²)` (an engineering target). The counting backend returns the
//! f64 results bit for bit (checked on every run). The -OPS rows of the WELL m = 512 problems
//! that are not committed run in `full_tables.rs`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::lsq::{all_lsq_problems, with_trendharm_design};
use common::{Bound, Worst, has};

/// Every committed f64 run with an -OPS row: the count within the bound, the results equal to
/// the plain f64 run bit for bit.
///
/// Verifies: NUM-021
#[test]
fn operation_counts_within_the_ops_rows() {
    let mut worst = Worst::default();
    let mut failures = Vec::new();
    let mut runs = 0;
    let mut deferred = 0;
    for p in all_lsq_problems().into_iter().filter(|p| p.runs_in("F64")) {
        let p = if p.family() == "TRENDHARM" {
            with_trendharm_design(p)
        } else if p.inputs_complete() {
            p
        } else {
            deferred += 1; // the WELL m = 512 problems not committed: full_tables.rs
            continue;
        };
        let id = format!("{}-OPS", p.run_id("F64"));
        if !has(&id) {
            // GLS-NOTPD stops at the breakdown of V and has no -OPS row.
            assert!(
                has(&format!("{}-VBREAK-COLUMN", p.run_id("F64"))),
                "{id} missing"
            );
            continue;
        }
        let (ops, same) = common::lsq::count_operations(&p);
        if !same {
            failures.push(format!("{id}: the counting backend changed a result"));
        }
        let row = Bound::load(&id);
        assert_eq!(row.value, 0.0);
        let count = f64::from(u32::try_from(ops).unwrap());
        println!(
            "{id:<46} {ops:>9} operations, bound {:>9}, ratio {:.3}",
            row.abs,
            count / row.abs
        );
        worst.see(count / row.abs, &id);
        if count > row.abs {
            failures.push(format!("{id}: {ops} operations above {}", row.abs));
        }
        runs += 1;
    }
    println!(
        "largest count/bound {:.3} ({}) over {runs} runs",
        worst.value, worst.at
    );
    for f in &failures {
        println!("FAIL {f}");
    }
    assert!(failures.is_empty(), "{} failure(s)", failures.len());
    // Every -OPS row is a committed run here or a deferred one.
    let rows = common::ids_matching("LSQ-F64-", "-OPS").len();
    assert_eq!(runs + deferred, rows);
}
