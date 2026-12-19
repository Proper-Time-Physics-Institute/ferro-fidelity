// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! NUM-026 (and NUM-006): the reproducibility digest of ferro-fidelity-lsq, digest set LSQ
//! (ADR-0011, Determinism; ROADMAP sub-step 7.7). Every entry point of the crate is run on one
//! fixed, deterministic set of cases; every output slice and every result field are hashed with
//! SHA-256, and each digest is compared with the value committed in
//! `tests/vectors/reproducibility-digest.toml` (vectors `LSQ-F64-REPRO-DIGEST` and
//! `LSQ-DD-REPRO-DIGEST`, stored as the digest read as a big-endian unsigned decimal integer, so
//! that the ratchet compares it exactly and any change takes the golden-change route, TST-003),
//! and the number of named runs hashed with `LSQ-F64-REPRO-DIGEST-RUNS` and
//! `LSQ-DD-REPRO-DIGEST-RUNS` (as for the sets FIXED and ORACLE: a run that drops out or is added
//! fails with a count, not only with a changed digest). Digest sets are frozen once pinned
//! (NUM-006 notes): an entry point or case added later gets a new set with its own new vectors.
//! So the problems are named here ([`CHOL_PROBLEMS`], [`LSQ_PROBLEMS`], [`EIG_PROBLEMS`]: every
//! problem of the committed golden tables `tests/vectors/golden/lsq_*.csv` whose inputs are
//! committed, in table order), not read as "every problem of the table": a problem added to a
//! table later does not join this set, and a named problem missing from its table fails the test.
//!
//! **Runs**, the same in f64 and double-double (each problem only in the precisions its table
//! gives it, `-F64`, `-DD` or `-BOTH`), hashed in this order:
//! 1. *Sizes and options*: `cholesky_work_len` and `lsq_workspace_len` (every [`WeightsKind`],
//!    also from [`Weights::kind`]) on a fixed list of sizes, saturating ones included; the
//!    constants `MAX_EIGEN_ORDER`, `DEFAULT_MAX_SWEEPS` and `ESTIMATOR_MAX_ITERATIONS`;
//!    `LsqOptions::default_rank_tol` and `LsqOptions::rank_tol_in_force` (`None`, `0`, `+∞`, NaN,
//!    `−1`, `2⁻²⁰`).
//! 2. *Cholesky*: `cholesky` on every problem of [`CHOL_PROBLEMS`] (its matrix with NaN in the
//!    strict lower triangle, `work` of `cholesky_work_len(n)`), then `cholesky_solve` with the
//!    returned slice and the problem's `b`, whatever the status; then the behaviour cases of
//!    [`chol_behaviour`].
//! 3. *Least squares*: `solve_least_squares` on every problem of [`LSQ_PROBLEMS`] (TRENDHARM with
//!    its design formed as in the registered runs) with the default options and the residuals
//!    and the covariance requested, and the whitened residuals with `V`, as every registered
//!    run's quantity says; then the behaviour cases of [`lsq_behaviour`].
//! 4. *Eigen*: `symmetric_eigen` on every problem of [`EIG_PROBLEMS`] with the eigenvectors and
//!    with the values only, default options; then the behaviour cases of [`eig_behaviour`].
//!
//! **Excluded from the double-double runs on purpose** (open defects of the double-double
//! backend, whose fixes must not move this frozen set, as for set QUAD): no double-double run
//! divides by or takes the reciprocal of `+0` (issue #26) and no double-double input, output or
//! intermediate comes near `±f64::MAX` (issue #26), so every case that reaches the overflow
//! threshold (every `Overflow` status, the near-threshold Jacobi inputs of the review of PR #67,
//! `ζ = ∞`) and every case outside the double-double backend's stated range `[2⁻⁴⁰⁰, 2⁴⁰⁰]`
//! (subnormal off-diagonals) runs in f64 only ([`chol_behaviour`], [`lsq_behaviour`] and
//! [`eig_behaviour`] mark them). TRENDHARM's sin and cos arguments are at most 280 in magnitude,
//! far below the arguments of issue #28. Before the pins were set, the double-double runs were
//! checked with the backend's reciprocal, addition and product instrumented (a scratch build, not
//! committed) to see no reciprocal of a zero and no addition or product of finite operands with a
//! NaN result.
//!
//! The test also asserts that every status of [`CholeskyStatus`], [`SolveStatus`],
//! [`LsqStatus`] and [`EigenStatus`] occurs at least once per backend (a tally kept beside the
//! hash, not hashed), except the four `Overflow` statuses in double-double, which occur in f64
//! only (above).
//!
//! **Bytes hashed** per run, in order: the run's name (UTF-8: the section, the problem or case and,
//! where it applies, the variant); then the results. For `cholesky`: the whole `n²` slice after
//! the run (the strict lower triangle included, which must stay untouched), the status as a stable
//! code ([`chol_code`]), `column`, `pivot`, `min_pivot_ratio`, `cond_estimate`,
//! `estimator_iterations`; for `cholesky_solve`: the whole `b` slice after the run and the status
//! ([`solve_code`]). For `solve_least_squares`: the status ([`lsq_code`]), `rank`, `rows_used`,
//! `dof`, `rss`, `residual_variance`, `cond_estimate`, `estimator_iterations`, `rank_tolerance`,
//! `cov_cond_estimate`, `v_breakdown_column`, `v_breakdown_pivot`; every output slice as passed
//! (`x`, `pivots`, then `residuals`, `whitened_residuals` and `covariance` when given); and, for
//! a status with a solution (`FullRank`, `IllConditioned`, `RankDeficient`), the workspace
//! contents the solver documents on return: the first `m·n` reals (the transformed design whose
//! leading `rank × rank` triangle is `R_s`) and, with `V`, the upper triangle of `R_V` (reals from
//! `m·n + 2m + 4n` on, leading dimension `m`). For `symmetric_eigen`: the status ([`eig_code`]),
//! `sweeps`, `rotations`, `off_measure`, then the whole `a` slice after the run, the values and the
//! eigenvectors (when given). Every real is hashed as its leading and trailing binary64 words
//! (for f64 the trailing word is `+0`), every `usize` and `u64` as a `u64` and every `u32` and
//! status code as a `u32`, little-endian. As in the other digest tests, every NaN word is hashed as
//! one canonical NaN and the sign of zero is kept.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::doc_markdown,
    clippy::panic,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "test file: a failed unwrap or an unknown status is a test failure"
)]

mod common;

use common::eig::{EigProblem, eig_problems};
use common::lsq::{LSQ_TABLES, LsqProblem, inputs, lsq_table, v_input, with_trendharm_design};
use common::{CholProblem, chol_problems, input, matrix, root};
use ferro_fidelity_lsq::{
    CholeskyResult, CholeskyStatus, DEFAULT_MAX_SWEEPS, DoubleDouble, ESTIMATOR_MAX_ITERATIONS,
    EigenOptions, EigenResult, EigenStatus, LsqOptions, LsqOutputs, LsqResult, LsqStatus,
    LsqWorkspace, MAX_EIGEN_ORDER, Real, SolveStatus, Weights, WeightsKind, cholesky,
    cholesky_solve, cholesky_work_len, lsq_workspace_len, solve_least_squares, symmetric_eigen,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

// --- the frozen problem lists ------------------------------------------------------------------

/// The problems of `tests/vectors/golden/lsq_chol.csv` in set LSQ, in table order. Frozen once
/// pinned.
const CHOL_PROBLEMS: [&str; 47] = [
    "CHOL-PASCAL-N4-BOTH",
    "CHOL-PASCAL-N5-BOTH",
    "CHOL-PASCAL-N6-BOTH",
    "CHOL-PASCAL-N7-BOTH",
    "CHOL-PASCAL-N8-BOTH",
    "CHOL-PASCAL-N9-BOTH",
    "CHOL-PASCAL-N10-BOTH",
    "CHOL-PASCAL-N11-BOTH",
    "CHOL-PASCAL-N12-BOTH",
    "CHOL-PASCAL-N13-BOTH",
    "CHOL-PASCAL-N14-BOTH",
    "CHOL-PASCAL-N15-BOTH",
    "CHOL-PASCAL-N16-BOTH",
    "CHOL-HILBERT-N4-F64",
    "CHOL-HILBERT-N4-DD",
    "CHOL-HILBERT-N5-F64",
    "CHOL-HILBERT-N5-DD",
    "CHOL-HILBERT-N6-F64",
    "CHOL-HILBERT-N6-DD",
    "CHOL-HILBERT-N7-F64",
    "CHOL-HILBERT-N7-DD",
    "CHOL-HILBERT-N8-F64",
    "CHOL-HILBERT-N8-DD",
    "CHOL-HILBERT-N9-F64",
    "CHOL-HILBERT-N9-DD",
    "CHOL-HILBERT-N10-F64",
    "CHOL-HILBERT-N10-DD",
    "CHOL-HILBERT-N11-F64",
    "CHOL-HILBERT-N11-DD",
    "CHOL-HILBERT-N12-F64",
    "CHOL-HILBERT-N12-DD",
    "CHOL-SPD-K1E1-F64",
    "CHOL-SPD-K1E4-F64",
    "CHOL-SPD-K1E8-F64",
    "CHOL-SPD-K1E12-F64",
    "CHOL-THM107-N10-F64",
    "CHOL-SPD-K1E1-DD",
    "CHOL-SPD-K1E4-DD",
    "CHOL-SPD-K1E8-DD",
    "CHOL-SPD-K1E12-DD",
    "CHOL-SPD-K1E16-DD",
    "CHOL-SPD-K1E20-DD",
    "CHOL-SPD-K1E24-DD",
    "CHOL-THM107-N10-DD",
    "CHOL-INDEF-N6-BOTH",
    "CHOL-INDEF-N8-BOTH",
    "CHOL-ZEROPIV-N5-BOTH",
];

/// The least-squares problems of `tests/vectors/golden/lsq_*.csv` (the tables of `LSQ_TABLES`, in
/// that order) in set LSQ whose inputs are committed (every problem except the 22 WELL m = 512
/// problems that the committed subset does not sample; TRENDHARM's design is formed by the test),
/// in table order. Frozen once pinned.
const LSQ_PROBLEMS: [&str; 120] = [
    "WELL-20X5-K1E1-R0-F64",
    "WELL-20X5-K1E1-R1E-3-F64",
    "WELL-20X5-K1E1-R5E-1-F64",
    "WELL-20X5-K1E4-R0-F64",
    "WELL-20X5-K1E4-R1E-3-F64",
    "WELL-20X5-K1E4-R5E-1-F64",
    "WELL-20X5-K1E8-R0-F64",
    "WELL-20X5-K1E8-R1E-3-F64",
    "WELL-20X5-K1E8-R5E-1-F64",
    "WELL-20X5-K1E1-R0-DD",
    "WELL-20X5-K1E1-R1E-3-DD",
    "WELL-20X5-K1E1-R5E-1-DD",
    "WELL-20X5-K1E4-R0-DD",
    "WELL-20X5-K1E4-R1E-3-DD",
    "WELL-20X5-K1E4-R5E-1-DD",
    "WELL-20X5-K1E8-R0-DD",
    "WELL-20X5-K1E8-R1E-3-DD",
    "WELL-20X5-K1E8-R5E-1-DD",
    "WELL-20X5-K1E12-R0-DD",
    "WELL-20X5-K1E12-R1E-3-DD",
    "WELL-20X5-K1E12-R5E-1-DD",
    "WELL-20X5-K1E20-R0-DD",
    "WELL-20X5-K1E20-R1E-3-DD",
    "WELL-20X5-K1E20-R5E-1-DD",
    "WELL-100X10-K1E1-R0-F64",
    "WELL-100X10-K1E1-R1E-3-F64",
    "WELL-100X10-K1E1-R5E-1-F64",
    "WELL-100X10-K1E4-R0-F64",
    "WELL-100X10-K1E4-R1E-3-F64",
    "WELL-100X10-K1E4-R5E-1-F64",
    "WELL-100X10-K1E8-R0-F64",
    "WELL-100X10-K1E8-R1E-3-F64",
    "WELL-100X10-K1E8-R5E-1-F64",
    "WELL-100X10-K1E1-R0-DD",
    "WELL-100X10-K1E1-R1E-3-DD",
    "WELL-100X10-K1E1-R5E-1-DD",
    "WELL-100X10-K1E4-R0-DD",
    "WELL-100X10-K1E4-R1E-3-DD",
    "WELL-100X10-K1E4-R5E-1-DD",
    "WELL-100X10-K1E8-R0-DD",
    "WELL-100X10-K1E8-R1E-3-DD",
    "WELL-100X10-K1E8-R5E-1-DD",
    "WELL-100X10-K1E12-R0-DD",
    "WELL-100X10-K1E12-R1E-3-DD",
    "WELL-100X10-K1E12-R5E-1-DD",
    "WELL-100X10-K1E20-R0-DD",
    "WELL-100X10-K1E20-R1E-3-DD",
    "WELL-100X10-K1E20-R5E-1-DD",
    "WELL-512X31-K1E1-R5E-1-F64",
    "WELL-512X31-K1E12-R0-DD",
    "GRADED-20X5-K1E4-COLS-F64",
    "GRADED-20X5-K1E4-ROWS-SORTED-F64",
    "GRADED-20X5-K1E4-ROWS-REVERSED-F64",
    "GRADED-20X5-K1E8-COLS-F64",
    "GRADED-20X5-K1E8-ROWS-SORTED-F64",
    "GRADED-20X5-K1E8-ROWS-REVERSED-F64",
    "GRADED-20X5-K1E4-COLS-DD",
    "GRADED-20X5-K1E4-ROWS-SORTED-DD",
    "GRADED-20X5-K1E4-ROWS-REVERSED-DD",
    "GRADED-20X5-K1E8-COLS-DD",
    "GRADED-20X5-K1E8-ROWS-SORTED-DD",
    "GRADED-20X5-K1E8-ROWS-REVERSED-DD",
    "GRADED-100X10-K1E4-COLS-F64",
    "GRADED-100X10-K1E4-ROWS-SORTED-F64",
    "GRADED-100X10-K1E4-ROWS-REVERSED-F64",
    "GRADED-100X10-K1E8-COLS-F64",
    "GRADED-100X10-K1E8-ROWS-SORTED-F64",
    "GRADED-100X10-K1E8-ROWS-REVERSED-F64",
    "GRADED-100X10-K1E4-COLS-DD",
    "GRADED-100X10-K1E4-ROWS-SORTED-DD",
    "GRADED-100X10-K1E4-ROWS-REVERSED-DD",
    "GRADED-100X10-K1E8-COLS-DD",
    "GRADED-100X10-K1E8-ROWS-SORTED-DD",
    "GRADED-100X10-K1E8-ROWS-REVERSED-DD",
    "NEARRANK-20X5-FULL-F64",
    "NEARRANK-20X5-DEF-F64",
    "NEARRANK-20X5-FULL-DD",
    "NEARRANK-20X5-DEF-DD",
    "NEARRANK-100X10-FULL-F64",
    "NEARRANK-100X10-DEF-F64",
    "NEARRANK-100X10-FULL-DD",
    "NEARRANK-100X10-DEF-DD",
    "RANKDEF-SUM-BOTH",
    "RANKDEF-DUP-BOTH",
    "RANKDEF-ZERO-BOTH",
    "RANKDEF-ZW-BOTH",
    "KAHAN-N30-F64",
    "KAHAN-N30-DD",
    "TRENDHARM-M512-BOTH",
    "TRENDHARM-M12500-BOTH",
    "NIST-NORRIS-F64",
    "NIST-NORRIS-DD",
    "NIST-PONTIUS-F64",
    "NIST-PONTIUS-DD",
    "NIST-NOINT1-F64",
    "NIST-NOINT1-DD",
    "NIST-NOINT2-F64",
    "NIST-NOINT2-DD",
    "NIST-FILIP-F64",
    "NIST-FILIP-DD",
    "NIST-LONGLEY-F64",
    "NIST-LONGLEY-DD",
    "NIST-WAMPLER1-F64",
    "NIST-WAMPLER1-DD",
    "NIST-WAMPLER2-F64",
    "NIST-WAMPLER2-DD",
    "NIST-WAMPLER3-F64",
    "NIST-WAMPLER3-DD",
    "NIST-WAMPLER4-F64",
    "NIST-WAMPLER4-DD",
    "NIST-WAMPLER5-F64",
    "NIST-WAMPLER5-DD",
    "GLS-RHO0.5-F64",
    "GLS-RHO0.9-F64",
    "GLS-RHO0.999-F64",
    "GLS-NOTPD-F64",
    "GLS-RHO0.5-DD",
    "GLS-RHO0.9-DD",
    "GLS-RHO0.999-DD",
    "GLS-NOTPD-DD",
];

/// The problems of `tests/vectors/golden/lsq_eig.csv` in set LSQ, in table order. Frozen once
/// pinned.
const EIG_PROBLEMS: [&str; 20] = [
    "EIG-GRADED-N8-F64",
    "EIG-GRADED-N8-DD",
    "EIG-GRADED-N16-F64",
    "EIG-GRADED-N16-DD",
    "EIG-TRIDIAG121-N8-BOTH",
    "EIG-TRIDIAG121-N32-BOTH",
    "EIG-TRIDIAG121-N64-BOTH",
    "EIG-WILKINSON21-BOTH",
    "EIG-RANKONE-N8-BOTH",
    "EIG-INDEF-N10-F64",
    "EIG-INDEF-N10-DD",
    "EIG-DIAG-N6-BOTH",
    "EIG-N1-BOTH",
    "EIG-N2-BOTH",
    "EIG-HILBERT-N4-F64",
    "EIG-HILBERT-N4-DD",
    "EIG-HILBERT-N8-F64",
    "EIG-HILBERT-N8-DD",
    "EIG-HILBERT-N12-F64",
    "EIG-HILBERT-N12-DD",
];

// --- hashing -----------------------------------------------------------------------------------

/// Hashes names, words and integers (NaN words canonicalised), counts the named runs and keeps a
/// tally of the statuses seen (not hashed).
struct Hasher {
    sha: Sha256,
    runs: u64,
    words: u64,
    seen: BTreeSet<(&'static str, u32)>,
}

impl Hasher {
    fn name(&mut self, name: &str) {
        self.runs += 1;
        self.sha.update(name.as_bytes());
    }

    fn real<R: Real>(&mut self, x: R) {
        let (hi, lo) = x.to_parts();
        for w in [hi, lo] {
            let bits = if w.is_nan() {
                f64::NAN.to_bits()
            } else {
                w.to_bits()
            };
            self.sha.update(bits.to_le_bytes());
            self.words += 1;
        }
    }

    fn reals<R: Real>(&mut self, xs: &[R]) {
        for &x in xs {
            self.real(x);
        }
    }

    fn u32(&mut self, n: u32) {
        self.sha.update(n.to_le_bytes());
        self.words += 1;
    }

    fn u64(&mut self, n: u64) {
        self.sha.update(n.to_le_bytes());
        self.words += 1;
    }

    fn size(&mut self, n: usize) {
        self.u64(u64::try_from(n).unwrap());
    }

    fn status(&mut self, kind: &'static str, code: u32) {
        self.seen.insert((kind, code));
        self.u32(code);
    }
}

/// The stable code of a Cholesky status (frozen with the pins).
fn chol_code(s: CholeskyStatus) -> u32 {
    match s {
        CholeskyStatus::Factored => 1,
        CholeskyStatus::NotPositiveDefinite => 2,
        CholeskyStatus::NonFiniteInput => 3,
        CholeskyStatus::InvalidInput => 4,
        CholeskyStatus::WorkspaceTooSmall => 5,
        CholeskyStatus::Overflow => 6,
        other => panic!("Cholesky status {other:?} has no digest code: a new digest set is needed"),
    }
}

/// The stable code of a solve status (frozen with the pins).
fn solve_code(s: SolveStatus) -> u32 {
    match s {
        SolveStatus::Solved => 1,
        SolveStatus::InvalidInput => 2,
        SolveStatus::NonFiniteInput => 3,
        SolveStatus::Overflow => 4,
        other => panic!("solve status {other:?} has no digest code: a new digest set is needed"),
    }
}

/// The stable code of a least-squares status (frozen with the pins).
fn lsq_code(s: LsqStatus) -> u32 {
    match s {
        LsqStatus::FullRank => 1,
        LsqStatus::IllConditioned => 2,
        LsqStatus::RankDeficient => 3,
        LsqStatus::CovarianceNotPositiveDefinite => 4,
        LsqStatus::NonFiniteInput => 5,
        LsqStatus::InvalidInput => 6,
        LsqStatus::WorkspaceTooSmall => 7,
        LsqStatus::Overflow => 8,
        other => {
            panic!("least-squares status {other:?} has no digest code: a new digest set is needed")
        }
    }
}

/// The stable code of an eigen status (frozen with the pins).
fn eig_code(s: EigenStatus) -> u32 {
    match s {
        EigenStatus::Converged => 1,
        EigenStatus::SweepLimit => 2,
        EigenStatus::NonFiniteInput => 3,
        EigenStatus::InvalidInput => 4,
        EigenStatus::DimensionTooLarge => 5,
        EigenStatus::Overflow => 6,
        other => panic!("eigen status {other:?} has no digest code: a new digest set is needed"),
    }
}

/// Each status kind, its number of codes and the code of its `Overflow` status (which occurs in
/// f64 only; every other code must occur in both backends).
const KINDS: [(&str, u32, u32); 4] = [
    ("chol", 6, 6),
    ("solve", 4, 4),
    ("lsq", 8, 8),
    ("eig", 6, 6),
];

/// True for the f64 backend: the cases near the overflow threshold or below `2⁻⁴⁰⁰` run in f64
/// only (module doc).
fn is_f64<R: Real>() -> bool {
    R::EPSILON.to_f64() >= f64::EPSILON
}

/// `2^k` in backend `R` (exact).
fn pow2<R: Real>(k: i32) -> R {
    Real::powi(R::TWO, k)
}

/// A small integer in backend `R` (exact).
fn int<R: Real>(k: i32) -> R {
    R::from_f64(f64::from(k))
}

fn nan<R: Real>() -> R {
    R::from_f64(f64::NAN)
}

fn inf<R: Real>() -> R {
    R::from_f64(f64::INFINITY)
}

/// A column-major symmetric `n × n` matrix from its upper triangle given by columns
/// (`a11; a12, a22; a13, a23, a33; …`), NaN in the strict lower triangle.
fn upper<R: Real>(n: usize, entries: &[R]) -> Vec<R> {
    let mut a = vec![nan::<R>(); n * n];
    let mut k = 0;
    for j in 0..n {
        for i in 0..=j {
            a[i + j * n] = entries[k];
            k += 1;
        }
    }
    assert_eq!(k, entries.len(), "upper: wrong number of entries");
    a
}

/// The rows of TRENDHARM-M12500, one of the sizes of the rank-tolerance runs.
const TRENDHARM_ROWS: usize = 12_500; // lint: allow-literal(the row count of TRENDHARM-M12500)

// --- 1. sizes and options -----------------------------------------------------------------------

fn hash_sizes<R: Real>(h: &mut Hasher) {
    h.name("sizes/cholesky_work_len");
    for n in [0, 1, 2, 16, MAX_EIGEN_ORDER, usize::MAX / 2, usize::MAX] {
        h.size(cholesky_work_len(n));
    }
    h.name("sizes/lsq_workspace_len");
    let none: Weights<'_, R> = Weights::None;
    let diag = [R::ONE];
    let cov = [R::ONE];
    let kinds = [
        WeightsKind::None,
        WeightsKind::Diagonal,
        WeightsKind::Covariance,
        none.kind(),
        Weights::Diagonal(&diag).kind(),
        Weights::Covariance(&cov).kind(),
    ];
    let sizes = [
        (1, 1),
        (4, 2),
        (20, 5),
        (64, 4),
        (512, 31),
        (usize::MAX, 1),
        (1, usize::MAX),
        (usize::MAX, usize::MAX),
    ];
    for kind in kinds {
        for (m, n) in sizes {
            let (reals, indices) = lsq_workspace_len(m, n, kind);
            h.size(reals);
            h.size(indices);
        }
    }
    h.name("sizes/constants");
    h.size(MAX_EIGEN_ORDER);
    h.u32(DEFAULT_MAX_SWEEPS);
    h.u32(ESTIMATOR_MAX_ITERATIONS);
    h.name("options/rank_tol");
    let tols: [Option<R>; 6] = [
        None,
        Some(R::ZERO),
        Some(inf::<R>()),
        Some(nan::<R>()),
        Some(-R::ONE),
        Some(pow2::<R>(-20)),
    ];
    for (m, n) in [(1, 1), (20, 5), (TRENDHARM_ROWS, 31), (3, 7)] {
        h.real(LsqOptions::<R>::default_rank_tol(m, n));
        for rank_tol in tols {
            h.real(LsqOptions { rank_tol }.rank_tol_in_force(m, n));
        }
    }
}

// --- 2. Cholesky ----------------------------------------------------------------------------------

/// One `cholesky` run on `a` (order `n`) with a real workspace of `work` entries, then
/// `cholesky_solve` with the returned slice and `b`; both hashed under `name`.
fn chol_run<R: Real>(h: &mut Hasher, name: &str, a: &[R], n: usize, work: usize, b: &[R]) {
    let mut a = a.to_vec();
    let mut w = vec![R::ZERO; work];
    let r: CholeskyResult<R> = cholesky(&mut a, n, &mut w);
    h.name(&format!("cholesky/{name}"));
    h.reals(&a);
    h.status("chol", chol_code(r.status));
    h.size(r.column);
    h.real(r.pivot);
    h.real(r.min_pivot_ratio);
    h.real(r.cond_estimate);
    h.u32(r.estimator_iterations);
    let mut b = b.to_vec();
    let s = cholesky_solve(&a, n, &mut b);
    h.name(&format!("cholesky_solve/{name}"));
    h.reals(&b);
    h.status("solve", solve_code(s));
}

/// One `cholesky_solve` run on a given factor slice `r` and `b`.
fn solve_run<R: Real>(h: &mut Hasher, name: &str, r: &[R], n: usize, b: &[R]) {
    let mut b = b.to_vec();
    let s = cholesky_solve(r, n, &mut b);
    h.name(&format!("cholesky_solve/{name}"));
    h.reals(&b);
    h.status("solve", solve_code(s));
}

fn find_chol<'a>(all: &'a [CholProblem], name: &str) -> &'a CholProblem {
    all.iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no Cholesky problem {name} in lsq_chol.csv"))
}

/// The Cholesky behaviour cases (both backends unless marked f64 only):
/// * `cholesky`: `n = 0`; a slice one short; a workspace one short; NaN, `+∞` and `−∞` in the
///   upper triangle (NaN on the diagonal, the infinities above it); the matrix [[4, 2], [2, 5]]
///   itself (`Factored`; like every matrix here, with NaN in the strict lower triangle, which is
///   not read); an indefinite matrix [[1, 2], [2, 1]] (negative pivot);
///   a zero pivot [[0]]; a zero matrix of order 3; the order-1 matrix [[4]]; f64 only: diag(2⁶⁰⁰,
///   2⁻⁶⁰⁰), whose condition estimate overflows (`Overflow`);
/// * `cholesky_solve` on hand-made factors: `n = 0`; a factor one short; `b` one short; a zero, a
///   negative and a NaN diagonal entry; `+∞` above the diagonal; NaN and `+∞` in `b`; f64 only: the
///   factor [[2⁻⁶⁰⁰]] with `b = 2⁶⁰⁰`, whose solution overflows (`Overflow`).
fn chol_behaviour<R: Real>(h: &mut Hasher) {
    let (one, two, four) = (R::ONE, R::TWO, int::<R>(4));
    let spd = upper(2, &[four, two, int::<R>(5)]);
    let b2 = [int::<R>(8), int::<R>(12)];
    chol_run(h, "n0", &spd, 0, 4, &b2);
    chol_run(h, "short-a", &spd[..3], 2, 4, &b2);
    chol_run(h, "short-work", &spd, 2, 3, &b2);
    for (label, k, v) in [
        ("nan-diag", 0, nan::<R>()),
        ("inf-upper", 2, inf::<R>()),
        ("neg-inf-upper", 2, -inf::<R>()),
    ] {
        let mut a = spd.clone();
        a[k] = v;
        chol_run(h, label, &a, 2, 4, &b2);
    }
    chol_run(h, "spd-2", &spd, 2, 4, &b2);
    chol_run(h, "indefinite", &upper(2, &[one, two, one]), 2, 4, &b2);
    chol_run(h, "zero-pivot", &upper(1, &[R::ZERO]), 1, 2, &[one]);
    chol_run(
        h,
        "zero-3",
        &upper(3, &[R::ZERO; 6]),
        3,
        6,
        &[one, one, one],
    );
    chol_run(h, "order-1", &upper(1, &[four]), 1, 2, &[two]);
    if is_f64::<R>() {
        let a = upper(2, &[pow2::<R>(600), R::ZERO, pow2::<R>(-600)]);
        chol_run(h, "f64-overflow", &a, 2, 4, &[one, one]);
    }
    let r = upper(2, &[two, one, two]);
    solve_run(h, "n0", &r, 0, &b2);
    solve_run(h, "short-r", &r[..3], 2, &b2);
    solve_run(h, "short-b", &r, 2, &b2[..1]);
    for (label, k, v) in [
        ("zero-diag", 3, R::ZERO),
        ("negative-diag", 0, -one),
        ("nan-diag", 3, nan::<R>()),
        ("inf-upper", 2, inf::<R>()),
    ] {
        let mut rr = r.clone();
        rr[k] = v;
        solve_run(h, label, &rr, 2, &b2);
    }
    solve_run(h, "nan-b", &r, 2, &[nan::<R>(), one]);
    solve_run(h, "inf-b", &r, 2, &[one, inf::<R>()]);
    if is_f64::<R>() {
        solve_run(h, "f64-overflow", &[pow2::<R>(-600)], 1, &[pow2::<R>(600)]);
    }
}

fn hash_cholesky<R: Real>(h: &mut Hasher, tag: &str) {
    let all = chol_problems();
    for name in CHOL_PROBLEMS {
        let p = find_chol(&all, name);
        if !p.runs_in(tag) {
            continue;
        }
        let a = matrix::<R>(p);
        let b: Vec<R> = p.b.iter().map(|&v| input::<R>(v)).collect();
        chol_run(h, name, &a, p.n, cholesky_work_len(p.n), &b);
    }
    chol_behaviour::<R>(h);
}

// --- 3. least squares -----------------------------------------------------------------------------

/// The weights of one least-squares call (owned).
enum W<R> {
    None,
    Diagonal(Vec<R>),
    Covariance(Vec<R>),
}

/// One least-squares call: inputs, options, the lengths of the output slices (`None`: not
/// requested) and of the workspace.
struct Call<R> {
    a: Vec<R>,
    m: usize,
    n: usize,
    b: Vec<R>,
    w: W<R>,
    rank_tol: Option<R>,
    x: usize,
    pivots: usize,
    residuals: Option<usize>,
    whitened: Option<usize>,
    covariance: Option<usize>,
    reals: usize,
    indices: usize,
}

impl<R: Real> Call<R> {
    /// The call with every output requested at its full length (the whitened residuals only with
    /// `V`) and the workspace of `lsq_workspace_len`.
    fn new(a: Vec<R>, m: usize, n: usize, b: Vec<R>, w: W<R>) -> Self {
        let kind = match w {
            W::None => WeightsKind::None,
            W::Diagonal(_) => WeightsKind::Diagonal,
            W::Covariance(_) => WeightsKind::Covariance,
        };
        let (reals, indices) = lsq_workspace_len(m, n, kind);
        let whitened = matches!(w, W::Covariance(_)).then_some(m);
        Self {
            a,
            m,
            n,
            b,
            w,
            rank_tol: None,
            x: n,
            pivots: n,
            residuals: Some(m),
            whitened,
            covariance: Some(n * n),
            reals,
            indices,
        }
    }

    /// Run the call and hash it under `name`.
    fn run(&self, h: &mut Hasher, name: &str) {
        let weights = match &self.w {
            W::None => Weights::None,
            W::Diagonal(w) => Weights::Diagonal(w),
            W::Covariance(v) => Weights::Covariance(v),
        };
        let mut reals = vec![R::ZERO; self.reals];
        let mut indices = vec![0_usize; self.indices];
        let mut x = vec![R::ZERO; self.x];
        let mut pivots = vec![0_usize; self.pivots];
        let mut residuals = self.residuals.map(|k| vec![R::ZERO; k]);
        let mut whitened = self.whitened.map(|k| vec![R::ZERO; k]);
        let mut covariance = self.covariance.map(|k| vec![R::ZERO; k]);
        let res: LsqResult<R> = solve_least_squares(
            &self.a,
            self.m,
            self.n,
            &self.b,
            weights,
            &LsqOptions {
                rank_tol: self.rank_tol,
            },
            LsqOutputs {
                x: &mut x,
                pivots: &mut pivots,
                residuals: residuals.as_deref_mut(),
                whitened_residuals: whitened.as_deref_mut(),
                covariance: covariance.as_deref_mut(),
            },
            LsqWorkspace {
                reals: &mut reals,
                indices: &mut indices,
            },
        );
        h.name(&format!("solve_least_squares/{name}"));
        h.status("lsq", lsq_code(res.status));
        h.size(res.rank);
        h.size(res.rows_used);
        h.size(res.dof);
        h.real(res.rss);
        h.real(res.residual_variance);
        h.real(res.cond_estimate);
        h.u32(res.estimator_iterations);
        h.real(res.rank_tolerance);
        h.real(res.cov_cond_estimate);
        h.size(res.v_breakdown_column);
        h.real(res.v_breakdown_pivot);
        h.reals(&x);
        for &p in &pivots {
            h.size(p);
        }
        for out in [&residuals, &whitened, &covariance].into_iter().flatten() {
            h.reals(out);
        }
        let solved = matches!(
            res.status,
            LsqStatus::FullRank | LsqStatus::IllConditioned | LsqStatus::RankDeficient
        );
        if solved {
            let (m, n) = (self.m, self.n);
            h.reals(&reals[..m * n]);
            if matches!(self.w, W::Covariance(_)) {
                let base = m * n + 2 * m + 4 * n;
                for j in 0..m {
                    for i in 0..=j {
                        h.real(reals[base + i + j * m]);
                    }
                }
            }
        }
    }
}

/// The line fit of the solver's example: `y = 1 + 2t` at `t = 0, 1, 2, 3` (column-major `4 × 2`),
/// with `b` perturbed by `(1/4, −1/4, 1/4, −1/4)·2⁻¹⁰` so that the residuals are not zero.
fn line<R: Real>() -> (Vec<R>, Vec<R>) {
    let a = [1, 1, 1, 1, 0, 1, 2, 3].map(int::<R>).to_vec();
    let e = pow2::<R>(-12);
    let b = vec![
        R::ONE + e,
        int::<R>(3) - e,
        int::<R>(5) + e,
        int::<R>(7) - e,
    ];
    (a, b)
}

/// `2I` of order `m`, both triangles (the solver reads the upper one).
fn two_identity<R: Real>(m: usize) -> Vec<R> {
    (0..m * m)
        .map(|k| if k % (m + 1) == 0 { R::TWO } else { R::ZERO })
        .collect()
}

/// The least-squares behaviour cases (both backends unless marked f64 only), on the line fit of
/// [`line`] (`m = 4`, `n = 2`) unless stated:
/// * outputs: none of the optional outputs; the covariance only; the residuals only;
/// * rank tolerance `0`, `+∞` (rank 0), NaN, `−1` (both the default), `2⁻²⁰`;
/// * diagonal weights `(1, 2, 4, 1/2)`, with one zero weight, all zero (no row used), and a
///   negative weight (`InvalidInput`);
/// * covariance `V = 2I` (with and without the whitened residuals requested), NaN in the strict
///   lower triangle of `V` only (ignored), and an indefinite `V` (`CovarianceNotPositiveDefinite`);
/// * shapes: `m = n` (a 2 × 2 design, `dof = 0`), `m < n` (the 1 × 2 design [1, 1]), a zero design
///   (rank 0), a duplicated column (`RankDeficient`), and the columns `1` and `1 + 2⁻⁴⁸·(0, 1, 2,
///   3)` (in double-double `2⁻⁹⁸`), which pass the rank test but are `IllConditioned`;
/// * `InvalidInput`: `m = 0`, `n = 0`, and each of `a`, `b`, the weights, `V`, `x`, `pivots`, the
///   residuals, the whitened residuals and the covariance one short, the whitened residuals
///   without `V`; `WorkspaceTooSmall`: reals and indices one short; `NonFiniteInput`: NaN in `a`,
///   `+∞` in `b`, a NaN weight, `−∞` in the upper triangle of `V`;
/// * f64 only: the 2 × 1 design `[2⁻⁶⁰⁰, 2⁻⁶⁰⁰]` with `b = (2⁶⁰⁰, 2⁶⁰⁰)`, whose solution overflows
///   (`Overflow`).
fn lsq_behaviour<R: Real>(h: &mut Hasher) {
    let (a, b) = line::<R>();
    let base = || Call::new(a.clone(), 4, 2, b.clone(), W::None);
    let half = R::HALF;
    let weights = vec![R::ONE, R::TWO, int::<R>(4), half];

    base().run(h, "line/all-outputs");
    let mut c = base();
    c.residuals = None;
    c.covariance = None;
    c.run(h, "line/no-optional-outputs");
    let mut c = base();
    c.residuals = None;
    c.run(h, "line/covariance-only");
    let mut c = base();
    c.covariance = None;
    c.run(h, "line/residuals-only");
    for (label, tol) in [
        ("zero", R::ZERO),
        ("inf", inf::<R>()),
        ("nan", nan::<R>()),
        ("negative", -R::ONE),
        ("2^-20", pow2::<R>(-20)),
    ] {
        let mut c = base();
        c.rank_tol = Some(tol);
        c.run(h, &format!("line/rank-tol-{label}"));
    }

    Call::new(a.clone(), 4, 2, b.clone(), W::Diagonal(weights.clone())).run(h, "line/diagonal");
    let mut w = weights.clone();
    w[1] = R::ZERO;
    Call::new(a.clone(), 4, 2, b.clone(), W::Diagonal(w)).run(h, "line/diagonal-one-zero");
    Call::new(a.clone(), 4, 2, b.clone(), W::Diagonal(vec![R::ZERO; 4]))
        .run(h, "line/diagonal-all-zero");
    let mut w = weights.clone();
    w[2] = -R::ONE;
    Call::new(a.clone(), 4, 2, b.clone(), W::Diagonal(w)).run(h, "line/diagonal-negative");

    let v = two_identity::<R>(4);
    Call::new(a.clone(), 4, 2, b.clone(), W::Covariance(v.clone())).run(h, "line/covariance");
    let mut c = Call::new(a.clone(), 4, 2, b.clone(), W::Covariance(v.clone()));
    c.whitened = None;
    c.run(h, "line/covariance-no-whitened");
    let mut lower_nan = v.clone();
    lower_nan[1] = nan::<R>();
    Call::new(a.clone(), 4, 2, b.clone(), W::Covariance(lower_nan))
        .run(h, "line/covariance-lower-nan");
    let mut indefinite = v.clone();
    indefinite[1 + 4] = -R::ONE; // V_22 = −1: the second pivot is negative
    Call::new(a.clone(), 4, 2, b.clone(), W::Covariance(indefinite))
        .run(h, "line/covariance-indefinite");

    let square = [1, 1, 0, 1].map(int::<R>).to_vec();
    Call::new(square, 2, 2, b[..2].to_vec(), W::None).run(h, "square");
    Call::new(vec![R::ONE, R::ONE], 1, 2, vec![R::ONE], W::None).run(h, "wide");
    Call::new(vec![R::ZERO; 8], 4, 2, b.clone(), W::None).run(h, "zero-design");
    let dup = [1, 2, 3, 4, 1, 2, 3, 4].map(int::<R>).to_vec();
    Call::new(dup, 4, 2, b.clone(), W::None).run(h, "duplicate-column");
    // Columns 1 and 1 + 2^k·(0, 1, 2, 3), κ₂ about 2^(−k): the second pivot passes the rank test
    // (τ_r = 4·EPSILON) but κ̂₁·ε_T ≥ 1/2, so `IllConditioned` in both backends.
    let k = if is_f64::<R>() { -48 } else { -98 };
    let e = pow2::<R>(k);
    let ill: Vec<R> = [1, 1, 1, 1]
        .map(int::<R>)
        .into_iter()
        .chain((0..4).map(|i| R::ONE + int::<R>(i) * e))
        .collect();
    Call::new(ill, 4, 2, b.clone(), W::None).run(h, "ill-conditioned");

    let mut c = base();
    c.m = 0;
    c.run(h, "invalid/m0");
    let mut c = base();
    c.n = 0;
    c.run(h, "invalid/n0");
    let mut c = base();
    c.a.pop();
    c.run(h, "invalid/short-a");
    let mut c = base();
    c.b.pop();
    c.run(h, "invalid/short-b");
    let mut c = Call::new(
        a.clone(),
        4,
        2,
        b.clone(),
        W::Diagonal(weights[..3].to_vec()),
    );
    c.run(h, "invalid/short-weights");
    c = Call::new(a.clone(), 4, 2, b.clone(), W::Covariance(v[..15].to_vec()));
    c.run(h, "invalid/short-v");
    for (label, which) in [
        ("short-x", 0),
        ("short-pivots", 1),
        ("short-residuals", 2),
        ("short-covariance", 3),
    ] {
        let mut c = base();
        match which {
            0 => c.x -= 1,
            1 => c.pivots -= 1,
            2 => c.residuals = Some(3),
            _ => c.covariance = Some(3),
        }
        c.run(h, &format!("invalid/{label}"));
    }
    let mut c = Call::new(a.clone(), 4, 2, b.clone(), W::Covariance(v.clone()));
    c.whitened = Some(3);
    c.run(h, "invalid/short-whitened");
    let mut c = base();
    c.whitened = Some(4);
    c.run(h, "invalid/whitened-without-v");
    let mut c = base();
    c.reals -= 1;
    c.run(h, "workspace/short-reals");
    let mut c = base();
    c.indices -= 1;
    c.run(h, "workspace/short-indices");
    let mut c = base();
    c.a[5] = nan::<R>();
    c.run(h, "nonfinite/nan-a");
    let mut c = base();
    c.b[2] = inf::<R>();
    c.run(h, "nonfinite/inf-b");
    let mut w = weights.clone();
    w[0] = nan::<R>();
    Call::new(a.clone(), 4, 2, b.clone(), W::Diagonal(w)).run(h, "nonfinite/nan-weight");
    let mut vv = v.clone();
    vv[2 + 3 * 4] = -inf::<R>();
    Call::new(a.clone(), 4, 2, b.clone(), W::Covariance(vv)).run(h, "nonfinite/neg-inf-v");

    if is_f64::<R>() {
        let t = pow2::<R>(-600);
        let big = pow2::<R>(600);
        Call::new(vec![t, t], 2, 1, vec![big, big], W::None).run(h, "f64-overflow");
    }
}

fn find_lsq(all: &[LsqProblem], name: &str) -> LsqProblem {
    let p = all
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no least-squares problem {name} in the lsq tables"))
        .clone();
    if p.family() == "TRENDHARM" {
        with_trendharm_design(p)
    } else {
        assert!(p.inputs_complete(), "{name}: inputs not committed");
        p
    }
}

fn hash_lsq<R: Real>(h: &mut Hasher, tag: &str) {
    let all: Vec<LsqProblem> = LSQ_TABLES.iter().flat_map(|t| lsq_table(t)).collect();
    for name in LSQ_PROBLEMS {
        let raw = all
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("no least-squares problem {name} in the lsq tables"));
        if !raw.runs_in(tag) {
            continue;
        }
        let p = find_lsq(&all, name);
        let (a, b, w) = inputs::<R>(&p);
        let weights = match v_input::<R>(&p) {
            Some(v) => W::Covariance(v),
            None if p.weighted => W::Diagonal(w),
            None => W::None,
        };
        Call::new(a, p.m, p.n, b, weights).run(h, name);
    }
    lsq_behaviour::<R>(h);
}

// --- 4. eigen ---------------------------------------------------------------------------------------

/// One `symmetric_eigen` run on `a` (order `n`) with `values` and (when `Some`) `vectors` of the
/// given lengths and the sweep cap `cap`, hashed under `name`.
fn eig_run<R: Real>(
    h: &mut Hasher,
    name: &str,
    a: &[R],
    n: usize,
    values: usize,
    vectors: Option<usize>,
    cap: Option<u32>,
) {
    let mut a = a.to_vec();
    let mut vals = vec![R::ZERO; values];
    let mut vecs = vectors.map(|k| vec![R::ZERO; k]);
    let res: EigenResult<R> = symmetric_eigen(
        &mut a,
        n,
        &mut vals,
        vecs.as_deref_mut(),
        &EigenOptions { max_sweeps: cap },
    );
    h.name(&format!("symmetric_eigen/{name}"));
    h.status("eig", eig_code(res.status));
    h.u32(res.sweeps);
    h.u64(res.rotations);
    h.real(res.off_measure);
    h.reals(&a);
    h.reals(&vals);
    if let Some(v) = &vecs {
        h.reals(v);
    }
}

/// The eigen behaviour cases (both backends unless marked f64 only), on the order-2 matrix
/// [[2, 1], [1, 2]] unless stated:
/// * `n = 0`; order 65 (the identity, `DimensionTooLarge`); `a`, the values and the vectors one
///   short; NaN, `+∞` and `−∞` in the upper triangle; the matrix itself (like every matrix here,
///   with NaN in the strict lower triangle, which is not read);
/// * sweep caps 0, 1 and 2 on the order-8 matrix tridiag(−1, 2, −1) (`SweepLimit`), the order-1
///   matrix [[3]], diag(2, 1, 1) (no rotation, a stable sort of ties), the pair at the skip
///   threshold [[1, ε], [ε, 1]] (`ε` the backend's `EPSILON`), a zero matrix of order 3, and the
///   indefinite [[0, 1], [1, 0]];
/// * f64 only: `ζ = ∞` ([[0, 2⁻¹⁰⁰⁰], [2⁻¹⁰⁰⁰, 2¹⁰⁰⁰]]), the overflowing rotation
///   ([[2¹⁰²³, 2¹⁰²³], [2¹⁰²³, 2¹⁰²³]], `Overflow`), the seven near-threshold inputs of the review
///   of PR #67 (upper triangles [0, 9.5e307, 1e307], [−1e308, 8e307, 1e308], [0, 1e308, 1e300],
///   [−1.7e308, 1e300, 1.7e308], [−1.6e308, 8.5e307, 1.6e308], [MAX, 1, MAX], [−MAX, 1, MAX]),
///   and the subnormal off-diagonals [[0, 2⁻¹⁰⁷⁴], [2⁻¹⁰⁷⁴, 0]] and
///   [[0, 2⁻¹⁰⁶⁰], [2⁻¹⁰⁶⁰, 2·2⁻¹⁰⁶⁰]].
fn eig_behaviour<R: Real>(h: &mut Hasher) {
    let (one, two) = (R::ONE, R::TWO);
    let h2 = upper(2, &[two, one, two]);
    eig_run(h, "n0", &h2, 0, 2, Some(4), None);
    let n = MAX_EIGEN_ORDER + 1;
    let id: Vec<R> = (0..n * n)
        .map(|k| if k % (n + 1) == 0 { one } else { R::ZERO })
        .collect();
    eig_run(h, "too-large", &id, n, n, Some(n * n), None);
    eig_run(h, "short-a", &h2[..3], 2, 2, Some(4), None);
    eig_run(h, "short-values", &h2, 2, 1, Some(4), None);
    eig_run(h, "short-vectors", &h2, 2, 2, Some(3), None);
    for (label, k, v) in [
        ("nan-diag", 0, nan::<R>()),
        ("inf-upper", 2, inf::<R>()),
        ("neg-inf-upper", 2, -inf::<R>()),
    ] {
        let mut a = h2.clone();
        a[k] = v;
        eig_run(h, label, &a, 2, 2, Some(4), None);
    }
    eig_run(h, "h2", &h2, 2, 2, Some(4), None);
    let tri: Vec<R> = (0..8)
        .flat_map(|j| (0..=j).map(move |i| (i, j)))
        .map(|(i, j)| match j - i {
            0 => two,
            1 => -one,
            _ => R::ZERO,
        })
        .collect();
    let tri = upper(8, &tri);
    for cap in [0, 1, 2] {
        eig_run(
            h,
            &format!("tridiag8/cap-{cap}"),
            &tri,
            8,
            8,
            Some(64),
            Some(cap),
        );
    }
    eig_run(h, "order-1", &upper(1, &[int::<R>(3)]), 1, 1, Some(1), None);
    let ties = upper(3, &[two, R::ZERO, one, R::ZERO, R::ZERO, one]);
    eig_run(h, "diag-ties", &ties, 3, 3, Some(9), None);
    let e = R::EPSILON;
    eig_run(
        h,
        "threshold-pair",
        &upper(2, &[one, e, one]),
        2,
        2,
        Some(4),
        None,
    );
    eig_run(h, "zero-3", &upper(3, &[R::ZERO; 6]), 3, 3, Some(9), None);
    eig_run(
        h,
        "indefinite",
        &upper(2, &[R::ZERO, one, R::ZERO]),
        2,
        2,
        Some(4),
        None,
    );

    if is_f64::<R>() {
        let zeta_inf = upper(2, &[R::ZERO, pow2::<R>(-1000), pow2::<R>(1000)]);
        eig_run(h, "f64-zeta-inf", &zeta_inf, 2, 2, Some(4), None);
        let e = pow2::<R>(1023); // lint: allow-literal(the exponent of 2^1023, the overflow case of LSQ-BEHAV-OVERFLOW-JACOBI-MISMATCHES)
        eig_run(
            h,
            "f64-overflow",
            &upper(2, &[e, e, e]),
            2,
            2,
            Some(4),
            None,
        );
        let probes: [[f64; 3]; 7] = [
            [0.0, 9.5e307, 1e307], // lint: allow-literal(the first probe input of the review of PR #67)
            [-1e308, 8e307, 1e308], // lint: allow-literal(the second probe input of the review of PR #67)
            [0.0, 1e308, 1e300], // lint: allow-literal(the third probe input of the review of PR #67)
            [-1.7e308, 1e300, 1.7e308], // lint: allow-literal(the double-double edge input of the review of PR #67)
            [-1.6e308, 8.5e307, 1.6e308], // lint: allow-literal(an input of the review of PR #67 whose eigenvalues overflow)
            [f64::MAX, 1.0, f64::MAX],
            [-f64::MAX, 1.0, f64::MAX],
        ];
        for (k, p) in probes.iter().enumerate() {
            let a = upper(2, &p.map(R::from_f64));
            eig_run(
                h,
                &format!("f64-near-threshold-{k}"),
                &a,
                2,
                2,
                Some(4),
                None,
            );
        }
        let tiny = R::from_f64(f64::from_bits(1));
        eig_run(
            h,
            "f64-subnormal-1",
            &upper(2, &[R::ZERO, tiny, R::ZERO]),
            2,
            2,
            Some(4),
            None,
        );
        let s = R::from_f64(f64::from_bits(1 << 14));
        eig_run(
            h,
            "f64-subnormal-2",
            &upper(2, &[R::ZERO, s, two * s]),
            2,
            2,
            Some(4),
            None,
        );
    }
}

fn find_eig<'a>(all: &'a [EigProblem], name: &str) -> &'a EigProblem {
    all.iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no eigen problem {name} in lsq_eig.csv"))
}

fn hash_eigen<R: Real>(h: &mut Hasher, tag: &str) {
    let all = eig_problems();
    for name in EIG_PROBLEMS {
        let p = find_eig(&all, name);
        if !p.runs_in(tag) {
            continue;
        }
        let a = p.matrix::<R>();
        let n = p.n;
        eig_run(h, &format!("{name}/vectors"), &a, n, n, Some(n * n), None);
        eig_run(h, &format!("{name}/values"), &a, n, n, None, None);
    }
    eig_behaviour::<R>(h);
}

/// Every run of digest set LSQ in backend `R` (table precision `tag`), in the documented order.
/// Frozen once pinned.
fn hash_lsq_set<R: Real>(h: &mut Hasher, tag: &str) {
    hash_sizes::<R>(h);
    hash_cholesky::<R>(h, tag);
    hash_lsq::<R>(h, tag);
    hash_eigen::<R>(h, tag);
}

// --- the digest -----------------------------------------------------------------------------------

/// The vector `id` of `tests/vectors/reproducibility-digest.toml`.
fn digest_vector(id: &str) -> toml::Table {
    let path = root().join("tests/vectors/reproducibility-digest.toml");
    let doc: toml::Table = toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    doc["vector"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_table().unwrap())
        .find(|t| t["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("no vector {id} in tests/vectors/reproducibility-digest.toml"))
        .clone()
}

/// The digest as a big-endian unsigned decimal integer.
fn decimal(bytes: &[u8]) -> String {
    let mut n = bytes.to_vec();
    let mut digits = Vec::new();
    while n.iter().any(|&b| b != 0) {
        let mut rem = 0_u32;
        for b in &mut n {
            let cur = rem * 256 + u32::from(*b);
            *b = u8::try_from(cur / 10).unwrap();
            rem = cur % 10;
        }
        digits.push(char::from_digit(rem, 10).unwrap());
    }
    if digits.is_empty() {
        digits.push('0');
    }
    digits.iter().rev().collect()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

/// Compute the digest of backend `R` and compare it and its run count with the vectors `id` and
/// `<id>-RUNS`.
fn check_digest<R: Real>(id: &str, tag: &str) {
    let mut h = Hasher {
        sha: Sha256::new(),
        runs: 0,
        words: 0,
        seen: BTreeSet::new(),
    };
    hash_lsq_set::<R>(&mut h, tag);
    let f64_backend = is_f64::<R>();
    let mut missing = Vec::new();
    for (kind, count, overflow) in KINDS {
        for code in 1..=count {
            let expected = f64_backend || code != overflow;
            if h.seen.contains(&(kind, code)) != expected {
                missing.push((kind, code, expected));
            }
        }
    }
    println!("{id}: statuses seen (kind, code) {:?}", h.seen);
    assert!(
        missing.is_empty(),
        "{id}: status tally differs (kind, code, expected to occur): {missing:?}"
    );
    let (runs, words) = (h.runs, h.words);
    let bytes = h.sha.finalize();
    let got = decimal(&bytes);
    let expected = digest_vector(id)["value"]
        .as_str()
        .expect("digest value is a decimal string")
        .trim()
        .to_owned();
    let runs_id = format!("{id}-RUNS");
    let expected_runs = digest_vector(&runs_id)["value"]
        .as_integer()
        .expect("run count is an integer");
    println!(
        "{id}: {runs} named runs, {words} words, SHA-256 {} = {got} (expected {expected}, \
         {expected_runs} runs)",
        hex(&bytes)
    );
    assert_eq!(
        i64::try_from(runs).unwrap(),
        expected_runs,
        "{runs_id}: number of named runs changed"
    );
    assert_eq!(got, expected, "{id}: reproducibility digest changed");
}

/// The SHA-256 digest of the f64 runs of digest set LSQ (every output slice and result field of
/// every entry point) equals the committed value, and so does the number of named runs (regression
/// pins, identical on every supported target).
///
/// Verifies: NUM-026, NUM-006
#[test]
fn f64_lsq_runs_match_reproducibility_digest() {
    check_digest::<f64>("LSQ-F64-REPRO-DIGEST", "F64");
}

/// The SHA-256 digest of the double-double runs of digest set LSQ (every output slice and result
/// field of every entry point) equals the committed value, and so does the number of named runs
/// (regression pins, identical on every supported target).
///
/// Verifies: NUM-026, NUM-006
#[test]
fn dd_lsq_runs_match_reproducibility_digest() {
    check_digest::<DoubleDouble>("LSQ-DD-REPRO-DIGEST", "DD");
}

/// The decimal conversion of the digest is right on values whose decimal form is known by
/// construction.
#[test]
fn digest_decimal_conversion() {
    assert_eq!(decimal(&[0, 0]), "0");
    assert_eq!(decimal(&[1, 0]), (u32::from(u8::MAX) + 1).to_string());
    assert_eq!(decimal(&[u8::MAX; 8]), u64::MAX.to_string());
}
