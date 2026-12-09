// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The registered least-squares runs (ROADMAP sub-steps 7.4 and 7.5; NUM-021, NUM-022, NUM-023):
//! every run of the WELL, GRADED, NEARRANK, RANKDEF, KAHAN, TRENDHARM, NIST and (7.5) GLS rows of
//! `tests/vectors/least-squares.toml` in f64 and double-double whose inputs are committed in
//! `tests/vectors/golden/lsq_*.csv` (every run except the 22 WELL m = 512 problems that the
//! committed subset does not sample, which `full_tables.rs` runs on the regenerated full tables).
//!
//! For each run, with the default options and the residuals and the covariance requested (and,
//! with `V`, the whitened residuals), as every run's quantity says:
//! * the status against its -STATUS row and the rank against its -RANK row (GLS-NOTPD, whose `V`
//!   is not positive definite: the breakdown column against its -VBREAK-COLUMN row instead);
//! * -FWD: `‖D⁻¹(x̂ − x)‖₂/‖D⁻¹x‖₂ ≤ tol`, `x` the table's 45-digit reference and `D` the oracle's
//!   power-of-two scaling (the table's `e`);
//! * -RES: `‖r̂ − r‖₂ ≤ tol`, `r̂` the returned raw residual (times `√w_i`, evaluated exactly, for
//!   weighted problems; the returned whitened residual for GLS) and `r` the table's reference
//!   (weighted, rows of positive weight; whitened for GLS); the -RES rows of TRENDHARM m = 12 500,
//!   whose `r` is not committed, run in `full_tables.rs`;
//! * -COND: `q = κ̂₁/κ₁(R_s) − 1` within `[L, tol]` (`L = −0.9`, from the row), `κ₁(R_s)` the
//!   exact 1-norm condition number of the computed factor, read from the workspace (the solver
//!   documents that it holds `R_s` on return) and inverted at 1024 bits;
//! * -COV (7.5): `‖D⁻¹(Ĉ − C)D⁻¹‖₂/‖D⁻¹CD⁻¹‖₂ ≤ tol`, `Ĉ` the returned covariance and `C` the
//!   table's reference, the symmetric 2-norms evaluated by cyclic Jacobi at 192 bits
//!   (`measures::sym_norm2`);
//! * -SIGMA-J<j> (7.5; NIST): `|σ̂_j − σ_j| ≤ tol`, `σ̂_j = √(ŝ²·Ĉ_jj)` from the returned residual
//!   variance and covariance (evaluated exactly, the square root at 384 bits) and `σ_j` the
//!   table's `sd`;
//! * -CERT-EST-J<j>, -CERT-RSD and (7.5) -CERT-SD-J<j> (double-double NIST runs): `|x̂_j − v| ≤ tol`,
//!   `|√s² − v| ≤ tol` and `|σ̂_j − v| ≤ tol` against NIST's certified value `v`;
//! * -BWD: not evaluated here (it needs `η_F` at 256 bits); `bwd_export_matches_the_committed_file`
//!   writes every -BWD run's `x̂` (GLS included since 7.5) in the
//!   `ferro-fidelity-lsq-bwd-export/1` format and requires it
//!   to equal the committed `tests/data/lsq_bwd_export.csv` byte for byte, which the pytest
//!   `tools/tests/test_lsq_bwd_export.py` evaluates with `vectors_gen.lsq_vectors.bwd_export_findings`.
//!
//! The double-double -STATUS and -RANK rows are provisional calibrations of ROADMAP 7.2 (mpmath at
//! 106 bits, not the double-word arithmetic of the backend); this test is their verification
//! against the Rust double-double output, which 7.2 deferred to 7.4 (7.5 for GLS). The f64 model
//! is exact binary64 and the solver follows it operation by operation.
//!
//! One double-double run follows a different pivot order from the 106-bit model, found by the
//! referee's independent reproduction at the review of PR #43 (noted 2026-12-08):
//! NEARRANK-100X10-DEF-DD, where at step 9 the Rust accepts column 9 and the model column 0, a
//! near-tie of two column norms decided the other way by the double-word rounding. The status
//! (`RankDeficient`) and the rank (9) agree with the registered rows, and the run has no row on
//! `x̂` (no -FWD, -RES or -BWD), so no registered value depends on the order; it is a property of
//! the model's approximation of double-word arithmetic (ADR-0011, "The double-double calibration
//! model"), not a difference in a registered row.
//!
//! TRENDHARM: the design is formed here as the leading word of the double-double sin and cos of
//! the exact argument (ADR-0011); `trendharm_design_is_correctly_rounded` checks every entry of
//! the m = 512 design against the correctly rounded value (astro-float at 256 bits), the
//! generator's boundary claim; the m = 12 500 design is checked against the full table in
//! `full_tables.rs`.
//!
//! Every run is measured and printed before any assertion (`cargo nextest run --no-capture`).

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "test file: a failed unwrap or an out-of-range index is a test failure"
)]

mod common;

use common::lsq::{
    LsqProblem, Measured, all_lsq_problems, measure, solve, trendharm_argument, trendharm_grid,
    trendharm_nu, with_trendharm_design,
};
use common::{Worst, has, ids_matching, root};
use ferro_fidelity_lsq::{DoubleDouble, Real};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// The problems of a run tag whose inputs are committed (TRENDHARM with its design formed), and
/// the run ids whose inputs are not: only WELL problems whose design is not committed (the m =
/// 512 problems not sampled; their solution `x` is committed).
fn committed_problems(tag: &str) -> (Vec<LsqProblem>, Vec<String>) {
    let mut run = Vec::new();
    let mut deferred = Vec::new();
    for p in all_lsq_problems().into_iter().filter(|p| p.runs_in(tag)) {
        if p.family() == "TRENDHARM" {
            run.push(with_trendharm_design(p));
        } else if p.inputs_complete() {
            run.push(p);
        } else {
            assert!(
                p.family() == "WELL" && p.a.iter().all(Option::is_none) && p.x.len() == p.n,
                "{}: inputs missing from the committed table",
                p.name
            );
            deferred.push(p.run_id(tag));
        }
    }
    (run, deferred)
}

/// The least-squares -STATUS ids of the families of ROADMAP 7.4 and 7.5 for `tag`.
fn status_ids(tag: &str) -> BTreeSet<String> {
    [
        "WELL",
        "GRADED",
        "NEARRANK",
        "RANKDEF",
        "KAHAN",
        "TRENDHARM",
        "NIST",
        "GLS",
    ]
    .iter()
    .flat_map(|fam| ids_matching(&format!("LSQ-{tag}-{fam}-"), "-STATUS"))
    .map(|s| s.strip_suffix("-STATUS").unwrap().to_owned())
    .collect()
}

/// Every committed run of one precision: measured, printed, then asserted.
fn run_all<R: Real>(tag: &str) -> Vec<Measured> {
    let (problems, deferred) = committed_problems(tag);
    let runs: Vec<Measured> = problems.iter().map(|p| measure::<R>(tag, p).0).collect();
    for m in &runs {
        println!("{}", m.line);
    }
    let mut worst: BTreeMap<&str, Worst> = BTreeMap::new();
    for m in &runs {
        for (k, v) in &m.ratios {
            worst
                .entry(k)
                .or_default()
                .see(if *k == "COND-q" { -v } else { *v }, &m.id);
        }
    }
    for (k, w) in &worst {
        if *k == "COND-q" {
            println!("{tag}: lowest -COND q {:.3e} ({})", -w.value, w.at);
        } else {
            println!(
                "{tag}: largest -{k} measure/tolerance {:.3e} ({})",
                w.value, w.at
            );
        }
    }
    let mismatches = runs.iter().filter(|m| m.status_mismatch).count();
    println!(
        "{tag}: {} committed runs, {mismatches} status mismatch(es)",
        runs.len()
    );
    // The -RES rows skipped here for want of a committed `r` are exactly the TRENDHARM m = 12 500
    // run's (its `r` exists only in the full table; full_tables.rs runs it).
    let skipped: Vec<&str> = runs
        .iter()
        .filter(|m| m.res_skipped)
        .map(|m| m.id.as_str())
        .collect();
    assert_eq!(
        skipped,
        [format!("LSQ-{tag}-TRENDHARM-M12500")],
        "{tag}: -RES rows skipped"
    );
    // Coverage: the committed runs and the deferred ones are exactly the registered runs.
    let ids = status_ids(tag);
    let mut covered: BTreeSet<String> = runs.iter().map(|m| m.id.clone()).collect();
    covered.extend(deferred);
    assert_eq!(
        covered, ids,
        "{tag}: every -STATUS row has a run and vice versa"
    );
    runs
}

fn assert_clean(tag: &str, runs: &[Measured]) {
    let failures: Vec<&String> = runs.iter().flat_map(|m| &m.failures).collect();
    for f in &failures {
        println!("FAIL {f}");
    }
    assert!(failures.is_empty(), "{tag}: {} failure(s)", failures.len());
}

/// Every committed least-squares run in f64: -STATUS, -RANK, -VBREAK-COLUMN, -FWD, -RES, -COND,
/// -COV, -SIGMA-J<j>.
///
/// Verifies: NUM-021, NUM-022, NUM-023
#[test]
fn least_squares_rows_f64() {
    let runs = run_all::<f64>("F64");
    assert_clean("F64", &runs);
}

/// Every committed least-squares run in double-double: -STATUS, -RANK (the provisional
/// calibrations of 7.2, verified here), -VBREAK-COLUMN, -FWD, -RES, -COND, -COV, -SIGMA-J<j>,
/// -CERT-EST-J<j>, -CERT-RSD, -CERT-SD-J<j>.
///
/// Verifies: NUM-021, NUM-022, NUM-023
#[test]
fn least_squares_rows_double_double() {
    let runs = run_all::<DoubleDouble>("DD");
    assert_clean("DD", &runs);
}

// --- the -BWD export -------------------------------------------------------------------------

/// `float.hex()` of Python for a finite binary64 (`0x1.<13 hex digits>p<exp>`, `0x0.0p+0` for
/// zero, `0x0.<13 hex digits>p-1022` for a subnormal).
fn py_hex(x: f64) -> String {
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let bits = x.to_bits() & !(1_u64 << 63);
    if bits == 0 {
        return format!("{sign}0x0.0p+0");
    }
    let exp = i64::try_from(bits >> 52).unwrap();
    let frac = bits & ((1_u64 << 52) - 1);
    // The exponent bias 1023 = MAX_EXP − 1, the subnormal exponent −1022 = MIN_EXP − 1.
    let bias = i64::from(f64::MAX_EXP) - 1;
    let (lead, e) = if exp == 0 {
        (0, i64::from(f64::MIN_EXP) - 1)
    } else {
        (1, exp - bias)
    };
    let es = if e >= 0 {
        format!("+{e}")
    } else {
        format!("{e}")
    };
    format!("{sign}0x{lead}.{frac:013x}p{es}")
}

/// The committed export of the -BWD runs (ADR-0011 Evidence, "How 7.2 evaluates it").
const BWD_EXPORT: &str = "crates/ferro-fidelity-lsq/tests/data/lsq_bwd_export.csv";

/// The export of every -BWD run's `x̂` (original column order, exact double words), in the format
/// `ferro-fidelity-lsq-bwd-export/1` of `vectors_gen.lsq_vectors.render_bwd_export`, with the
/// licence and provenance comment lines after the format line.
fn bwd_export() -> String {
    let mut sols: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    for tag in ["F64", "DD"] {
        let (problems, _) = committed_problems(tag);
        for p in &problems {
            let id = p.run_id(tag);
            if !has(&format!("{id}-BWD")) {
                continue;
            }
            let x: Vec<(f64, f64)> = if tag == "F64" {
                solve::<f64>(p).x.iter().map(|v| v.to_parts()).collect()
            } else {
                solve::<DoubleDouble>(p)
                    .x
                    .iter()
                    .map(|v| v.to_parts())
                    .collect()
            };
            sols.insert(id, x);
        }
    }
    // Every least-squares -BWD row has a solution (GLS included since ROADMAP 7.5).
    let wanted: BTreeSet<String> = ids_matching("LSQ-", "-BWD")
        .into_iter()
        .filter(|id| !id.ends_with("-CHOL-BWD"))
        .map(|id| id.strip_suffix("-BWD").unwrap().to_owned())
        .collect();
    assert_eq!(sols.keys().cloned().collect::<BTreeSet<_>>(), wanted);
    let mut out = String::from("# format: ferro-fidelity-lsq-bwd-export/1\n");
    // The export file's own licence lines (string literals, not this file's header).
    // REUSE-IgnoreStart
    out.push_str("# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute\n");
    out.push_str("# SPDX-License-Identifier: Apache-2.0\n");
    // REUSE-IgnoreEnd
    out.push_str(
        "# The x_hat of every least-squares -BWD run of ROADMAP 7.4 and 7.5 (f64 and double-double), written by \
         crates/ferro-fidelity-lsq/tests/num021_num022_least_squares.rs; never edit by hand. \
         Evaluated by tools/tests/test_lsq_bwd_export.py (vectors_gen.lsq_vectors.bwd_export_findings).\n",
    );
    out.push_str("run_id,j,hi,lo\n");
    for (id, x) in &sols {
        for (j, (h, l)) in x.iter().enumerate() {
            writeln!(out, "{id},{j},{},{}", py_hex(*h), py_hex(*l)).unwrap();
        }
    }
    out
}

/// The export of every -BWD run equals the committed file byte for byte (the solver is
/// deterministic, NUM-026, so the file is the same on every target). On a difference the fresh
/// export is written next to the build (`CARGO_TARGET_TMPDIR`) and the test fails; a deliberate
/// change of the solver replaces the committed file with it, and the pytest re-evaluates it.
///
/// Verifies: NUM-021, NUM-026
#[test]
fn bwd_export_matches_the_committed_file() {
    let fresh = bwd_export();
    let path = root().join(BWD_EXPORT);
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    if committed != fresh {
        let out = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("lsq_bwd_export.csv");
        std::fs::write(&out, &fresh).unwrap();
        panic!(
            "{BWD_EXPORT} differs from the export of the solver (or is missing); the fresh export \
             is at {}",
            out.display()
        );
    }
}

/// `py_hex` writes what Python's `float.hex()` writes (examples from the golden tables).
///
/// Verifies: NUM-021
#[test]
fn hex_format_is_python_float_hex() {
    for s in [
        "0x1.143cefc2db6f1p+0",
        "-0x1.223414b99503ap-2",
        "0x0.0p+0",
        "0x1.d1a94a2000000p+39",
        "0x0.0000000000001p-1022",
    ] {
        assert_eq!(py_hex(common::parse_hex(s)), s);
    }
}

// --- TRENDHARM ---------------------------------------------------------------------------------

/// Every entry `RN(sin ν_k t_j)`, `RN(cos ν_k t_j)` of the TRENDHARM m = 512 design, formed as the
/// leading word of the double-double sin/cos of the exact argument, is the correctly rounded
/// binary64 value: the exact sin/cos (astro-float at 256 bits) lies strictly between the
/// midpoints of the entry and its neighbours (the generator's boundary check, ADR-0011
/// TRENDHARM, holds in Rust).
///
/// Verifies: NUM-021
#[test]
fn trendharm_design_is_correctly_rounded() {
    // The TRENDHARM problem whose residual is committed (m = 512; its design is formed here).
    let m = common::lsq::lsq_table("lsq_trendharm")
        .iter()
        .filter(|p| p.has_residual())
        .map(|p| p.m)
        .min()
        .unwrap();
    let design = common::lsq::trendharm_design(m);
    let bad = common::lsq::trendharm_rounding_failures(m, &design);
    assert!(bad.is_empty(), "entries not correctly rounded: {bad:?}");
    // The argument is exact: ν·t as a double word equals the exact product.
    let (nu, t) = (trendharm_nu()[5], trendharm_grid(m)[7]);
    let (h, l) = trendharm_argument(nu, t).to_parts();
    let prod =
        common::big_f64(nu, common::P).mul(&common::big_f64(t, common::P), common::P, common::RM);
    let dw =
        common::big_f64(h, common::P).add(&common::big_f64(l, common::P), common::P, common::RM);
    assert_eq!(prod.cmp(&dw), Some(0));
}
