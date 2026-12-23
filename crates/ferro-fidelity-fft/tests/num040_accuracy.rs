// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-040: the accuracy rows of the committed golden table (every registered length n ≤ 128, both
//! algorithms, f64 and double-double): for each length the largest relative 2-norm error over the
//! eight registered signals of `forward(x)` against the exact DFT and of `inverse(forward(x))`
//! against x, against the stated bound (FFT-<B>-N<n>-FWD-BOUND, -RT-BOUND) and the calibrated
//! target (-FWD-TARGET, -RT-TARGET). The lengths above 128 are measured against the regenerated
//! full table in `tests/full_tables.rs` (CI job `fft generator`). The committed table is checked
//! against its pin FFT-GOLDEN-ROWS first.

#![allow(
    clippy::unwrap_used,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::collapsible_if,
    clippy::doc_markdown,
    clippy::format_collect,
    clippy::cast_sign_loss,
    reason = "test file: a failed unwrap is a test failure; exact comparisons and NaN-safe negated comparisons are intended"
)]

mod common;

use common::{check_length, committed_golden, consts, lengths};
use ferro_fidelity_fft::{DoubleDouble, Real};

/// The committed lengths of a backend: the registered lengths the committed table holds.
fn committed<T: Real>() -> Vec<usize> {
    let b = common::tag::<T>();
    let ns = common::committed_lengths(b);
    for n in &ns {
        assert!(
            lengths(b).contains(n),
            "{b} n = {n} in the table but not registered"
        );
    }
    ns
}

fn run<T: Real>() {
    let table = committed_golden();
    let mut cc = consts();
    let mut fails = Vec::new();
    let ns = committed::<T>();
    assert!(!ns.is_empty(), "no committed length");
    for n in ns {
        let ((f, r), mut bad) = check_length::<T>(table, n, &mut cc);
        println!("{} n = {n}: forward {f:.3e}, round trip {r:.3e}", T::NAME);
        fails.append(&mut bad);
    }
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Verifies: NUM-040
#[test]
fn f64_forward_and_round_trip_within_bound_and_target() {
    run::<f64>();
}

/// Verifies: NUM-040
#[test]
fn double_double_forward_and_round_trip_within_bound_and_target() {
    run::<DoubleDouble>();
}
