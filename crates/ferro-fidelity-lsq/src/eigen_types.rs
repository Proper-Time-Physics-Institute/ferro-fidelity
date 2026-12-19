// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The options, status and result types of the symmetric eigen-solver (ADR-0011, G1 and H1;
//! API-005, NUM-025), fixed in ROADMAP sub-step 7.3; the solver, [`symmetric_eigen`], landed in
//! 7.6.
//!
//! [`symmetric_eigen`]: crate::symmetric_eigen

/// The largest order the eigen-solver accepts, `N = 64` (ADR-0011, G1; maintainer decision DP-3);
/// a larger order is [`EigenStatus::DimensionTooLarge`].
pub const MAX_EIGEN_ORDER: usize = 64;

/// The default sweep cap of the eigen-solver, 50 sweeps (ADR-0011, G1).
pub const DEFAULT_MAX_SWEEPS: u32 = 50;

/// The options of the eigen-solver (ADR-0011, G1 and H1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EigenOptions {
    /// The sweep cap; `None` (the default) is [`DEFAULT_MAX_SWEEPS`].
    pub max_sweeps: Option<u32>,
}

/// The status of the eigen-solver (ADR-0011, G1 and H1; NUM-025, API-005).
///
/// `#[non_exhaustive]`: the six statuses are those of ADR-0011, but further statuses may be added
/// before 0.1.0 (ADR-0006), so a `match` needs a wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigenStatus {
    /// A full sweep skipped every pair (Demmel & Veselić's relative stopping test).
    Converged,
    /// The sweep cap was reached without convergence; [`EigenResult`] reports the sweeps, the
    /// rotations and the off-diagonal measure reached.
    SweepLimit,
    /// A NaN or `±∞` in the upper triangle of the input.
    NonFiniteInput,
    /// `n = 0` or a slice shorter than its required length.
    InvalidInput,
    /// `n > `[`MAX_EIGEN_ORDER`] (the slices untouched).
    DimensionTooLarge,
    /// A non-finite diagonal, off-diagonal measure or eigenvector entry at the end of a sweep.
    Overflow,
}

/// The result of the eigen-solver, returned for every input (ADR-0011, G1 and H1; API-005).
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EigenResult<T> {
    /// The status.
    pub status: EigenStatus,
    /// Sweeps used.
    pub sweeps: u32,
    /// Rotations applied.
    pub rotations: u64,
    /// `max |h_ij|/√(|h_ii h_jj|)` at the end.
    pub off_measure: T,
}
