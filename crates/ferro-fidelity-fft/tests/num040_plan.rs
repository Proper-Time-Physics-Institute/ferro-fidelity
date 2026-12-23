// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-040, API-010: the plan rows for the plans of the committed lengths (the registered lengths
//! the committed golden table holds; the plans of the other lengths are measured in
//! `tests/full_tables.rs`, CI job `fft generator`): the twiddle and chirp errors against
//! high-precision values (FFT-F64-TWIDDLE-ULP, -CHIRP-ULP; FFT-DD-TWIDDLE-ERR, -CHIRP-ERR), the
//! exact units and √½ (FFT-PLAN-EXACT-UNITS-MISMATCHES, FFT-SQRT-HALF-HI, -LO), β
//! (FFT-<B>-N<n>-BETA), the reference G_n (FFT-N<n>-G) and `Plan::input_limit`
//! (FFT-<B>-N<n>-INPUT-LIMIT).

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

use common::{check_plan_units, committed_lengths, plan_rows};
use ferro_fidelity_fft::{DoubleDouble, Real};

fn run<T: Real>() {
    let ns = committed_lengths(common::tag::<T>());
    let m = plan_rows::<T>(&ns);
    println!(
        "{}: twiddle {:.4}, chirp {:.4}",
        T::NAME,
        m.twiddle,
        m.chirp
    );
    let fails = check_plan_units::<T>(&m);
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Verifies: NUM-040, API-010
#[test]
fn f64_plans_within_their_rows() {
    run::<f64>();
}

/// Verifies: NUM-040, API-010
#[test]
fn double_double_plans_within_their_rows() {
    run::<DoubleDouble>();
}
