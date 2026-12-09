// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The weights, options, outputs, workspace, status and result types of the least-squares solver
//! (ADR-0011, H1; API-005, NUM-022), fixed in ROADMAP sub-step 7.3; the solver
//! [`solve_least_squares`](crate::solve_least_squares) of sub-steps 7.4 and 7.5 uses them.

use crate::estimator::real_from_usize;
use ferro_fidelity_real::Real;

/// The observation weights of a least-squares problem (ADR-0011, B1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Weights<'a, T> {
    /// Unweighted: every row has weight 1.
    None,
    /// Diagonal weights `w_i = 1/σ_i²` (`m` entries, each `≥ 0`; a row of weight 0 is left out of
    /// the fit, and its raw residual is still reported). With these weights, and only these, the
    /// rows are sorted by decreasing `∞`-norm before the factorization (ADR-0011, B1).
    Diagonal(&'a [T]),
    /// A full symmetric positive definite observation covariance `V`, column-major `m × m`, of
    /// which the upper triangle is read; the problem is whitened by its Cholesky factor
    /// (ADR-0011, B1).
    Covariance(&'a [T]),
}

impl<T> Weights<'_, T> {
    /// The kind of these weights, as [`lsq_workspace_len`] takes it.
    #[must_use]
    pub const fn kind(&self) -> WeightsKind {
        match self {
            Self::None => WeightsKind::None,
            Self::Diagonal(_) => WeightsKind::Diagonal,
            Self::Covariance(_) => WeightsKind::Covariance,
        }
    }
}

/// The kind of [`Weights`], without the data (the argument of [`lsq_workspace_len`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightsKind {
    /// [`Weights::None`].
    None,
    /// [`Weights::Diagonal`].
    Diagonal,
    /// [`Weights::Covariance`].
    Covariance,
}

/// The options of the least-squares solver (ADR-0011, C1; NUM-022).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LsqOptions<T> {
    /// The rank tolerance `τ_r`: pivot `k` of the equilibrated factor is accepted when
    /// `|r_kk| > τ_r·|r_11|`. `None` (the default), NaN or a negative value means the default
    /// `max(m, n)·EPSILON`; `+∞` makes every design rank 0. See [`LsqOptions::rank_tol_in_force`].
    pub rank_tol: Option<T>,
}

impl<T: Real> LsqOptions<T> {
    /// The default rank tolerance `max(m, n)·EPSILON` (`EPSILON` = [`Real::EPSILON`], `2⁻⁵²` for
    /// f64 and `2⁻¹⁰⁴` for double-double; exact for `max(m, n) < 2⁵³`, `EPSILON` being a power of
    /// two) (ADR-0011, C1; maintainer decision DP-1).
    #[must_use]
    pub fn default_rank_tol(m: usize, n: usize) -> T {
        real_from_usize::<T>(m.max(n)) * T::EPSILON
    }

    /// The rank tolerance in force for an `m × n` design: [`LsqOptions::rank_tol`] when it is
    /// zero, positive or `+∞`; otherwise (`None`, NaN, negative) the default
    /// [`LsqOptions::default_rank_tol`] (ADR-0011, C1).
    #[must_use]
    pub fn rank_tol_in_force(&self, m: usize, n: usize) -> T {
        match self.rank_tol {
            Some(t) if t >= T::ZERO => t,
            _ => Self::default_rank_tol(m, n),
        }
    }
}

/// The caller's output slices of the least-squares solver (ADR-0011, H1; API-005).
#[derive(Debug)]
pub struct LsqOutputs<'a, T> {
    /// The `n` coefficients `x̂` (set-aside columns 0).
    pub x: &'a mut [T],
    /// The `n` column indices in pivot order, the accepted columns first and the set-aside
    /// columns at the tail.
    pub pivots: &'a mut [usize],
    /// The `m` raw residuals `b − Ax̂` of every row, rows of weight 0 included.
    pub residuals: Option<&'a mut [T]>,
    /// The `m` whitened residuals `b̃ − Ãx̂` (with [`Weights::Covariance`] only).
    pub whitened_residuals: Option<&'a mut [T]>,
    /// The unscaled covariance `(AᵀWA)⁻¹`, column-major `n × n`, both triangles; the rows and
    /// columns of set-aside columns NaN.
    pub covariance: Option<&'a mut [T]>,
}

/// The caller's workspace of the least-squares solver, sized by [`lsq_workspace_len`]
/// (ADR-0011, H1; API-005).
#[derive(Debug)]
pub struct LsqWorkspace<'a, T> {
    /// Real workspace, at least the first component of [`lsq_workspace_len`].
    pub reals: &'a mut [T],
    /// Index workspace, at least the second component of [`lsq_workspace_len`].
    pub indices: &'a mut [usize],
}

/// The workspace lengths `(reals, indices)` of the least-squares solver for an `m × n` design
/// (ADR-0011, H1): without a covariance, `m·n + 2m + 4n` reals and `m + n` indices; with
/// [`Weights::Covariance`], `m² + m·n + 2m + 4n` reals and `m + n` indices (ADR-0011 states the
/// index count without `V` only; the same count is used with `V`). The products and sums
/// saturate, so a size that is not representable asks for `usize::MAX`, which no slice meets.
#[must_use]
pub const fn lsq_workspace_len(m: usize, n: usize, weights: WeightsKind) -> (usize, usize) {
    let base = m
        .saturating_mul(n)
        .saturating_add(m.saturating_mul(2))
        .saturating_add(n.saturating_mul(4));
    let reals = match weights {
        WeightsKind::Covariance => m.saturating_mul(m).saturating_add(base),
        WeightsKind::None | WeightsKind::Diagonal => base,
    };
    (reals, m.saturating_add(n))
}

/// The status of a least-squares solve (ADR-0011, C1; NUM-022, API-005).
///
/// `#[non_exhaustive]`: the eight statuses are those of ADR-0011, but further statuses may be
/// added before 0.1.0 (ADR-0006), so a `match` needs a wildcard arm. Never silent: rank
/// deficiency and ill-conditioning are statuses, not normal-looking results.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LsqStatus {
    /// Rank `n` and `κ̂₁·ε_T < 1/2` (`ε_T = √n·γ_(N_T)`, `N_T = n(5m + 32) + 2`, ADR-0011
    /// Appendix A).
    FullRank,
    /// Rank `n` but `κ̂₁·ε_T ≥ 1/2`: the solution is returned, but the stated bound assures no
    /// digit of it.
    IllConditioned,
    /// Rank `< n` (including fewer used rows than columns): the basic solution, the set-aside
    /// coefficients 0.
    RankDeficient,
    /// The Cholesky factorization of `V` broke down (column and pivot in
    /// [`LsqResult::v_breakdown_column`] and [`LsqResult::v_breakdown_pivot`]); no solution.
    CovarianceNotPositiveDefinite,
    /// A NaN or `±∞` in `A`, `b`, a weight or `V` (checked before any work).
    NonFiniteInput,
    /// `m` or `n` zero, a slice length that does not match `m` and `n`, or a negative weight.
    InvalidInput,
    /// A workspace slice shorter than [`lsq_workspace_len`].
    WorkspaceTooSmall,
    /// A non-finite intermediate or output from finite inputs.
    Overflow,
}

/// The result of a least-squares solve, returned for every input (ADR-0011, H1; API-005,
/// NUM-022). For [`LsqStatus::CovarianceNotPositiveDefinite`], [`LsqStatus::NonFiniteInput`],
/// [`LsqStatus::InvalidInput`], [`LsqStatus::WorkspaceTooSmall`] and [`LsqStatus::Overflow`] the
/// rank is 0 and every requested output NaN.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LsqResult<T> {
    /// The status.
    pub status: LsqStatus,
    /// The numerical rank `k` (the accepted pivots).
    pub rank: usize,
    /// `m_used`, the rows of positive weight (all rows without diagonal weights).
    pub rows_used: usize,
    /// The degrees of freedom `m_used − k`.
    pub dof: usize,
    /// The residual sum of squares of the rows used (weighted, or whitened with `V`).
    pub rss: T,
    /// `s² = rss/dof`, NaN when `dof = 0`.
    pub residual_variance: T,
    /// `κ̂₁(R_s)` of the accepted triangular factor (Hager–Higham).
    pub cond_estimate: T,
    /// Main-loop iterations of the estimator (at most 5).
    pub estimator_iterations: u32,
    /// The rank tolerance `τ_r` in force ([`LsqOptions::rank_tol_in_force`] with `m` the rows
    /// used).
    pub rank_tolerance: T,
    /// `κ̂₁(R_V)` of the Cholesky factor of `V` (NaN without `V`).
    pub cov_cond_estimate: T,
    /// With [`LsqStatus::CovarianceNotPositiveDefinite`], the 1-based column `j` of the failing
    /// pivot of `V`; 0 otherwise.
    pub v_breakdown_column: usize,
    /// The failing pivot `d_j` of `V`; NaN otherwise.
    pub v_breakdown_pivot: T,
}
