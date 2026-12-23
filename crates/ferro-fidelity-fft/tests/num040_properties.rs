// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-040: the property rows (FFT-<B>-LINEARITY-RATIO, -SHIFT-RATIO, -PARSEVAL-RATIO) and the
//! behaviour rows at the edges of the no-overflow and no-underflow hypotheses
//! (FFT-<B>-OVERFLOW-EDGE-MISMATCHES, FFT-<B>-UNDERFLOW-MISMATCHES), for the committed lengths
//! (the other registered lengths in `tests/full_tables.rs`), and the overflow multiples
//! FFT-F64-N<n>-OVERFLOW-EXP.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::collapsible_if,
    clippy::doc_markdown,
    clippy::format_collect,
    clippy::cast_sign_loss,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure; exact comparisons and NaN-safe negated comparisons are intended"
)]

mod common;

use common::{
    Bound, Store, check_properties, committed_golden, committed_lengths, consts, forward,
    overflow_edge_mismatches, property_ratios, underflow_mismatches, vectors,
};
use ferro_fidelity_fft::{DoubleDouble, Real};

fn properties<T: Real>() {
    let ns = committed_lengths(common::tag::<T>());
    let r = property_ratios::<T>(committed_golden(), &ns);
    println!(
        "{}: linearity {:.3e}, shift {:.3e}, Parseval {:.3e}",
        T::NAME,
        r.0,
        r.1,
        r.2
    );
    let fails = check_properties::<T>(r);
    assert!(fails.is_empty(), "{fails:#?}");
}

/// Verifies: NUM-040
#[test]
fn f64_property_rows() {
    properties::<f64>();
}

/// Verifies: NUM-040
#[test]
fn double_double_property_rows() {
    properties::<DoubleDouble>();
}

fn edges<T: Real>() {
    let b = common::tag::<T>();
    let ns = committed_lengths(b);
    let mut cc = consts();
    for (id, fails) in [
        (
            format!("FFT-{b}-OVERFLOW-EDGE-MISMATCHES"),
            overflow_edge_mismatches::<T>(committed_golden(), &ns, &mut cc),
        ),
        (
            format!("FFT-{b}-UNDERFLOW-MISMATCHES"),
            underflow_mismatches::<T>(&ns),
        ),
    ] {
        assert_eq!(
            fails.len() as u64,
            Bound::load(&id).count(),
            "{id}: {fails:#?}"
        );
    }
}

/// Verifies: NUM-040, API-010
#[test]
fn f64_overflow_and_underflow_edges() {
    edges::<f64>();
}

/// Verifies: NUM-040, API-010
#[test]
fn double_double_overflow_and_underflow_edges() {
    edges::<DoubleDouble>();
}

/// The smallest `k ≥ 1` with a non-finite output at `2^k · input_limit()` for the worst-case input
/// (the conjugate of the plan's chirp for Bluestein, a constant `(1, 0)` for radix-2).
fn overflow_exp(n: usize) -> i64 {
    let mut st = Store::<f64>::new(n);
    let (plan, work) = st.plan(n);
    let s = plan.input_limit();
    let (base_r, base_i): (Vec<f64>, Vec<f64>) = if plan.is_radix2() {
        (vec![1.0; n], vec![0.0; n])
    } else {
        let (cr, ci) = plan.chirp();
        (cr.to_vec(), ci.iter().map(|v| -v).collect())
    };
    let mut finite = |scale: f64| {
        let xr: Vec<f64> = base_r.iter().map(|v| v * scale).collect();
        let xi: Vec<f64> = base_i.iter().map(|v| v * scale).collect();
        let (fr, fi) = forward(&plan, work, &xr, &xi);
        scale.is_finite() && fr.iter().chain(&fi).all(|v| v.is_finite())
    };
    assert!(finite(s), "n = {n}: not finite at the limit");
    let mut k = 1;
    let mut scale = s;
    loop {
        scale *= 2.0;
        if !finite(scale) {
            return k;
        }
        k += 1;
    }
}

/// Verifies: NUM-040, API-010
#[test]
fn f64_overflow_multiples() {
    let rows: Vec<String> = vectors()
        .iter()
        .filter_map(|v| v["id"].as_str())
        .filter(|id| id.starts_with("FFT-F64-N") && id.ends_with("-OVERFLOW-EXP"))
        .map(str::to_owned)
        .collect();
    assert!(!rows.is_empty(), "no overflow-multiple row");
    for id in rows {
        let n: usize = id["FFT-F64-N".len()..id.len() - "-OVERFLOW-EXP".len()]
            .parse()
            .unwrap();
        let want = Bound::load(&id).count();
        let got = overflow_exp(n);
        println!("{id}: k = {got}");
        assert_eq!(got as u64, want, "{id}");
    }
}
