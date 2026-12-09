// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The least-squares solver: Householder QR with column pivoting on the column-equilibrated
//! design, diagonal weights with row sorting, the whitening by the Cholesky factor of a full
//! observation covariance `V`, the rank test, the condition estimate, the basic solution, the
//! residuals and the unscaled covariance (ADR-0011, A1, B1, C1, D1, E1 and H1; NUM-021, NUM-022,
//! NUM-023, API-005).
//!
//! Every operation is written in the order ADR-0011 fixes, which is also the order of the
//! calibration model `tools/vectors_gen/lsq_model.py` (`solve_lsq`, `_covariance`), so that the
//! results are a function of the inputs only (NUM-026). The callers' slices are accessed through
//! `at` and `put` after their lengths are checked; an index outside a slice (unreachable) reads
//! NaN and writes nothing, which the finiteness checks then report.

use crate::cholesky::factor_upper;
use crate::estimator::{
    at, back_substitute, forward_substitute_transpose, hager_higham, nan, norm1, put,
    real_from_usize,
};
use crate::lsq_types::{
    LsqOptions, LsqOutputs, LsqResult, LsqStatus, LsqWorkspace, Weights, lsq_workspace_len,
};
use core::cmp::Ordering;
use ferro_fidelity_real::Real;

/// Offset of the equilibration exponents kept in the index workspace (`e_j + OFFSET ≥ 0` for
/// every exponent of a finite norm, `e_j ∈ [−1074, 1024]`).
const EXPONENT_OFFSET: i32 = 2048;

/// `2^e` as an f64 for `e ∈ [−1022, 1023]` (built from its bits: no rounded operation).
fn pow2(e: i32) -> f64 {
    let biased = u64::try_from(e + 1023).unwrap_or(0);
    f64::from_bits(biased << 52)
}

/// `v·2^e`: one product by the constant `2^e` when it is a normal binary64 number, otherwise two
/// products by `2^⌊e/2⌋` and `2^(e − ⌊e/2⌋)` (only for norms outside `[2⁻¹⁰²¹, 2¹⁰²¹]`). A product
/// by a power of two is exact barring underflow and overflow.
fn mul_pow2<T: Real>(v: T, e: i32) -> T {
    if (-1022..=1023).contains(&e) {
        v * T::from_f64(pow2(e))
    } else {
        let e1 = e / 2;
        v * T::from_f64(pow2(e1)) * T::from_f64(pow2(e - e1))
    }
}

/// `(f, p)` with `x = f·2^p`, `f ∈ [1/2, 1)`, for a finite positive binary64 `x`.
fn frexp(x: f64) -> (f64, i32) {
    let (x, shift) = if x < f64::MIN_POSITIVE {
        (x * pow2(54), 54)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let biased = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
    let f = f64::from_bits((bits & !(0x7ff_u64 << 52)) | (1022_u64 << 52));
    (f, biased - 1022 - shift)
}

/// The equilibration exponent `e` of a computed column norm `σ̂` (ADR-0011, Equilibration, as
/// corrected on 2026-12-07): with `σ̂ = f·2^p`, `f ∈ [1/2, 1)`, `e = p` when `f ≥ 3/4` and
/// `e = p − 1` otherwise, so that `σ̂·2^(−e) ∈ [3/4, 3/2)`; `e = 0` for a zero norm. The decision
/// is an exponent extraction and exact comparisons on the leading and trailing binary64 words of
/// `σ̂` (normalised, as every result of the backends is), with no rounded operation. For the f128
/// backend, whose value is approximated by its two words, the boundary may be decided on the
/// approximation (no bound is stated for f128).
fn equilibration_exponent<T: Real>(norm: T) -> i32 {
    let (h, l) = norm.to_parts();
    if h.is_nan() || h <= 0.0 {
        return 0;
    }
    let (f, p) = frexp(h);
    let is = |a: f64, b: f64| a.total_cmp(&b) == Ordering::Equal;
    if is(f, 0.5) && l < 0.0 {
        // The value lies just below 2^(p − 1): its significand is just below 1.
        p - 1
    } else if f > 0.75 || (is(f, 0.75) && l >= 0.0) {
        p
    } else {
        p - 1
    }
}

/// The two-pass scaled 2-norm of ADR-0011 (Lemma A3): `M = max |x_i|` (exact), then
/// `q_i = fl(x_i/M)`, the sum of `fl(q_i·q_i)` in increasing index, and `fl(fl(√S)·M)`; 0 for an
/// empty or zero vector. It neither overflows nor underflows by itself for finite data.
fn norm2<T: Real, I: Iterator<Item = T> + Clone>(values: I) -> T {
    let mut big = T::ZERO;
    for v in values.clone() {
        let a = Real::abs(v);
        if a > big {
            big = a;
        }
    }
    if big == T::ZERO {
        return T::ZERO;
    }
    let mut s = T::ZERO;
    let mut first = true;
    for v in values {
        let q = v / big;
        let sq = q * q;
        s = if first { sq } else { s + sq };
        first = false;
    }
    Real::sqrt(s) * big
}

/// `n·(5m + 32) + 2`, the `N_T` of ADR-0011 Appendix A (Theorem A7); `None` when it overflows.
fn n_total(m: usize, n: usize) -> Option<usize> {
    m.checked_mul(5)?
        .checked_add(32)?
        .checked_mul(n)?
        .checked_add(2)
}

/// The unit roundoff `u` of ADR-0011's arithmetic model: `10·2⁻¹⁰⁶` for the double-double backend
/// (the proved bounds of its operations), `EPSILON/2` otherwise (`2⁻⁵³` for f64; f128 builds
/// without a stated bound).
fn unit_roundoff<T: Real>() -> T {
    if T::NAME == "double-double" {
        T::EPSILON * T::from_f64(2.5)
    } else {
        T::EPSILON * T::HALF
    }
}

/// `ε_T = √n·γ_(N_T)`, `γ_k = ku/(1 − ku)`, `N_T = n(5m + 32) + 2` for `m` rows used and `n`
/// columns (ADR-0011, Theorem A7), or `+∞` when `N_T·u > 1/2` (or `N_T` is not representable).
/// Evaluated in the backend's arithmetic: `N_T·u` is exact (an integer below `2⁵³` times a
/// power of two, times 5 for double-double), the other three operations round.
fn eps_t<T: Real>(m: usize, n: usize) -> T {
    let inf = T::from_f64(f64::INFINITY);
    let exact = |nt: &usize| u64::try_from(*nt).is_ok_and(|v| v < (1_u64 << 53));
    let Some(nt) = n_total(m, n).filter(exact) else {
        return inf;
    };
    let nu = real_from_usize::<T>(nt) * unit_roundoff::<T>();
    if nu > T::HALF {
        return inf;
    }
    let gamma = nu / (T::ONE - nu);
    Real::sqrt(real_from_usize::<T>(n)) * gamma
}

/// Whether `κ̂·ε_T < 1/2` is certain, given `κ̂ = cond` and the computed `ε̂_T = eps` of
/// [`eps_t`] (ADR-0011 Error model: `IllConditioned` whenever the rank is `n` and `κ̂₁ε_T ≥ 1/2`;
/// added 2026-12-08 at the referee's review of PR #43).
///
/// The test is `q = fl(fl(κ̂·ε̂_T)·k) < 1/2` with `k = fl(1 + 8u)`. Derivation, in the standard
/// model `fl(x op y) = (x op y)(1 + δ)`, `|δ| ≤ u` (ADR-0011 "Arithmetic model"; for
/// double-double `u = 10·2⁻¹⁰⁶`), barring underflow and overflow: [`eps_t`] computes `N_T·u`
/// exactly, then `d = fl(1 − N_T·u)`, `γ̂ = fl(N_T·u/d)`, `ŝ = fl(√n)` and `ε̂_T = fl(ŝ·γ̂)`, so
/// `ε̂_T = ε_T·(1 + δ₂)(1 + δ₃)(1 + δ₄)/(1 + δ₁)`; one more rounding gives
/// `fl(κ̂·ε̂_T) = κ̂ε_T·θ` with `θ ≥ (1 − u)⁴/(1 + u) ≥ (1 − u)⁵`. The constant `k` is `1 + 8u` up
/// to one rounding, `k ≥ (1 + 8u)(1 − u)` (it is exact for f64 and double-double), and the last
/// product rounds once more, so `q ≥ κ̂ε_T·(1 − u)⁷(1 + 8u) ≥ κ̂ε_T·(1 − 7u)(1 + 8u) =
/// κ̂ε_T·(1 + u − 56u²) ≥ κ̂ε_T` for `u ≤ 1/56`. Hence `q < 1/2` implies `κ̂ε_T < 1/2`, and a run
/// with `κ̂ε_T ≥ 1/2` is never `FullRank`. (`1/2` is exact; a NaN or infinite `q` is not below it.)
fn conservatively_below_half<T: Real>(cond: T, eps: T) -> bool {
    let k = T::ONE + T::from_f64(8.0) * unit_roundoff::<T>();
    (cond * eps) * k < T::HALF
}

/// `sign(x) = −1` exactly when `x < 0` (`sign(0) = +1`).
fn negative<T: Real>(x: T) -> bool {
    x < T::ZERO
}

/// Fill the first `len` entries of `s` (or all of it, if shorter) with NaN.
fn fill_nan<T: Real>(s: &mut [T], len: usize) {
    for v in s.iter_mut().take(len) {
        *v = nan();
    }
}

/// The result of a solve that returns no solution (`InvalidInput`, `NonFiniteInput`,
/// `WorkspaceTooSmall`, `Overflow`): `x` and every requested output NaN (their leading `n`, `m`
/// or `n²` entries, as far as the slices reach), the pivots the identity, the rank 0.
fn failed<T: Real>(status: LsqStatus, m: usize, n: usize, out: LsqOutputs<'_, T>) -> LsqResult<T> {
    fill_nan(out.x, n);
    for (j, p) in out.pivots.iter_mut().take(n).enumerate() {
        *p = j;
    }
    if let Some(r) = out.residuals {
        fill_nan(r, m);
    }
    if let Some(r) = out.whitened_residuals {
        fill_nan(r, m);
    }
    if let Some(c) = out.covariance {
        fill_nan(c, n.saturating_mul(n));
    }
    LsqResult {
        status,
        rank: 0,
        rows_used: 0,
        dof: 0,
        rss: nan(),
        residual_variance: nan(),
        cond_estimate: nan(),
        estimator_iterations: 0,
        rank_tolerance: nan(),
        cov_cond_estimate: nan(),
        v_breakdown_column: 0,
        v_breakdown_pivot: nan(),
    }
}

/// Whether a slice of required length `need` (or `None` when not representable) is long enough.
fn long_enough<T>(s: &[T], need: Option<usize>) -> bool {
    need.is_some_and(|k| s.len() >= k)
}

/// Solve the weighted linear least-squares problem `min ‖W^(1/2)(b − Ax)‖₂` by Householder QR
/// with column pivoting on the column-equilibrated design (ADR-0011, A1, B1, C1, D1, E1; NUM-021,
/// NUM-022, NUM-023, API-005).
///
/// `a` is the column-major `m × n` design (entry `(i, j)` at `a[i + j·m]`), `b` the `m` data;
/// both are read only. `weights` is [`Weights::None`], [`Weights::Diagonal`] (`m` weights
/// `w_i = 1/σ_i² ≥ 0`; a row of weight 0 is left out of the fit) or [`Weights::Covariance`] (a
/// symmetric positive definite observation covariance `V`, column-major `m × m`, of which only the
/// upper triangle is read; `W = V⁻¹`). `options` holds the rank tolerance. `out` receives `x̂`
/// (`n`), the pivot order (`n`) and, when requested, the `m` raw residuals, the `m` whitened
/// residuals (with `V` only) and the unscaled covariance (`n × n`). `ws` is the caller's
/// workspace, at least [`lsq_workspace_len`] long.
///
/// **Algorithm** (ADR-0011, in this order):
/// 1. *Weights.* [`Weights::Diagonal`]: for each row of positive weight, `fl(√w_i)` and the
///    weighted entries `fl(fl(√w_i)·a_ij)`, `fl(fl(√w_i)·b_i)`; the rows of positive weight
///    (`m_used` of them) are sorted by decreasing key `max_j |fl(fl(√w_i)·a_ij)|` (the design row
///    only), ties by increasing original row index. [`Weights::Covariance`] (whitening, B1): the
///    Cholesky factor `V = R_VᵀR_V` by F1 (the order of [`cholesky`](crate::cholesky)), stopping
///    with [`LsqStatus::CovarianceNotPositiveDefinite`] at the first pivot `d_j` that is not
///    positive and finite (column `j` 1-based and `d_j` in [`LsqResult::v_breakdown_column`] and
///    [`LsqResult::v_breakdown_pivot`]); then `κ̂₁(R_V) = fl(‖R_V‖₁·est)`, `est` the Hager–Higham
///    estimate of `‖R_V⁻¹‖₁` (D1), reported as [`LsqResult::cov_cond_estimate`]; then
///    `R_Vᵀ[Ã, b̃] = [A, b]` by forward substitution, column by column (row `i`: `s = a_ij`,
///    `s ← fl(s − fl(r_pi·s_p))` for `p = 0, …, i − 1`, then `fl(s/r_ii)`); every row is used and
///    none is sorted. Without weights every row is used, unsorted.
/// 2. *Equilibration*: column `j` of the weighted (or whitened) design is multiplied by
///    `2^(−e_j)`, `e_j` decided on its computed norm `σ̂_j` (the two-pass scaled sum) so that
///    `σ̂_j·2^(−e_j)` lies in `[3/4, 3/2)` (a zero column is not scaled). The products are exact.
/// 3. *Factorization*, for `k = 1, 2, …, min(m_used, n)`: the norms of the remaining columns over
///    rows `k..m_used` are recomputed (two-pass scaled sum, increasing row index); the column of
///    largest norm (lowest index on ties) is swapped to position `k`; the rank test accepts the
///    pivot when `σ̂ > fl(τ_r·|r_11|)` (`|r_11|` the first pivot's norm; a zero first norm is rank
///    0), otherwise the factorization stops; the reflector `I − βvvᵀ` has `v_1 = fl(x_1 + sign(x_1)·σ̂)`
///    (`sign(0) = +1`), `v_i = x_i`, `β = fl(1/fl(σ̂·|v_1|))`, and is applied to every later
///    column and to the data as `s = fl(vᵀy)` (increasing row index), `t = fl(β·s)`,
///    `y_i ← fl(y_i − fl(t·v_i))`; the pivot column becomes `r_kk = −sign(x_1)·σ̂` and zeros.
/// 4. *Solution*: back substitution on the accepted `k × k` factor `R_s` (row `i`: `s = c_i`,
///    `s ← fl(s − fl(r_ij·x_j))` for `j = i + 1, …, k`, `x_i = fl(s/r_ii)`), then
///    `x̂_j = fl(x_s·2^(−e_j))` (only when `e_j ≠ 0`) in the original column order; the set-aside
///    columns get 0 (the basic solution).
/// 5. *Condition estimate*: `κ̂₁ = fl(‖R_s‖₁·est)`, `est` the Hager–Higham estimate of
///    `‖R_s⁻¹‖₁` by triangular solves with `R_s` (ADR-0011, D1); `+∞` with iterations 0 when the
///    rank is 0.
/// 6. *Residuals* from the **original** `A` and `b` for every row (rows of weight 0 included, as
///    prediction residuals): `s = b_i`, `s ← fl(s − fl(a_ij·x̂_j))` for `j = 0, …, n − 1`. With
///    `V`, the whitened residuals `r̃ = b̃ − Ãx̂` in the same order (`s = b̃_i`,
///    `s ← fl(s − fl(ã_ij·x̂_j))`), from `b̃` and the columns of `Ã` formed again by the forward
///    substitutions of step 1, which give the same values bit for bit (the workspace does not keep
///    `Ã`, which the factorization overwrites). Then `rss = fl(ρ·ρ)` with `ρ` the two-pass norm
///    of the weighted residuals `fl(√w_i·r_i)` of the rows of positive weight (increasing row
///    index), of the whitened residuals with `V`, of the raw residuals without weights;
///    `dof = m_used − k` and `s² = fl(rss/dof)` (NaN when `dof = 0`).
/// 7. *Covariance* (only when requested; E1): `X = R_s⁻¹` by column-oriented back substitution
///    (column `j`: `x_jj = fl(1/r_jj)`, then for `i = j − 1, …, 0`: `s = 0`,
///    `s ← fl(s − fl(r_it·x_tj))` for `t = i + 1, …, j`, `x_ij = fl(s/r_ii)`), then
///    `(C_s)_ij = Σ_(t ≥ j) x_it·x_jt` for `i ≤ j` (increasing `t`: the first product, then
///    `fl(s + fl(x_it·x_jt))`), each times `2^(−e_pᵢ − e_pⱼ)` (exact), placed at
///    `(p_i, p_j)` and `(p_j, p_i)` of the caller's slice (`p` the pivot order): the unscaled
///    `(AᵀWA)⁻¹ = P D (R_sᵀR_s)⁻¹ D Pᵀ`, column-major `n × n`, both triangles. The rows and
///    columns of the set-aside columns are NaN; at rank 0 every entry is NaN.
/// 8. *Status*: [`LsqStatus::RankDeficient`] when `k < n` (including `m_used < n`); otherwise
///    [`LsqStatus::FullRank`] when `κ̂₁·ε_T < 1/2` and [`LsqStatus::IllConditioned`] when not,
///    with `ε_T = √n·γ_(N_T)`, `N_T = n(5·m_used + 32) + 2` (`+∞` when `N_T·u > 1/2`), evaluated
///    conservatively in the backend's arithmetic: `FullRank` only when
///    `fl(fl(κ̂₁·ε̂_T)·fl(1 + 8u)) < 1/2`, which implies `κ̂₁·ε_T < 1/2` for the exact `ε_T`, so
///    rounding can only move a run towards `IllConditioned` (see `conservatively_below_half`).
///    With `V` the status uses the same `ε_T` (of the whitened problem, `m_used = m`).
///
/// The rank tolerance in force is [`LsqOptions::rank_tol_in_force`]`(m_used, n)`: the default is
/// `max(m_used, n)·EPSILON` (as the calibration model, with `m` the rows used).
///
/// **Checks before any work**, in this order, each returning no solution:
/// [`LsqStatus::InvalidInput`] (`m = 0`, `n = 0`, a size that is not representable, or a slice
/// shorter than required: `a` (`m·n`), `b` (`m`), the weights (`m`), `V` (`m²`), `x` (`n`),
/// `pivots` (`n`), `residuals` (`m`), `whitened_residuals` (`m`), `covariance` (`n²`); or
/// `whitened_residuals` given without [`Weights::Covariance`]);
/// [`LsqStatus::WorkspaceTooSmall`] (a workspace slice shorter than [`lsq_workspace_len`]);
/// [`LsqStatus::NonFiniteInput`] (a NaN or `±∞` in `a`, `b`, a weight or the upper triangle of
/// `V`); [`LsqStatus::InvalidInput`] (a negative weight). A Cholesky breakdown of `V`
/// ([`LsqStatus::CovarianceNotPositiveDefinite`]) is found at step 1, before the factorization.
/// **Overflow** ([`LsqStatus::Overflow`], the work discarded): a weighted entry, a whitened entry
/// of `Ã` or `b̃`, `κ̂₁(R_V)`, a column norm (which includes every pivot `|r_kk|`), `x̂`, a raw or
/// whitened residual, `rss`, the condition estimate (when the rank is at least 1) or a covariance
/// entry of the accepted columns that is not finite. For every status without a solution `x` and
/// the requested outputs are NaN, the pivots the identity, the rank, rows used and degrees of
/// freedom 0, the other real fields NaN (and, for `CovarianceNotPositiveDefinite`, the breakdown
/// column and pivot reported). So a [`LsqStatus::FullRank`], [`LsqStatus::IllConditioned`] or
/// [`LsqStatus::RankDeficient`] result carries finite outputs only, except the documented NaN of
/// `s²` when `dof = 0`, the `+∞` condition estimate of a rank-0 result, the NaN covariance rows
/// and columns of the set-aside columns, and `cov_cond_estimate`, NaN without `V`.
///
/// **On return** (any status with a solution) the first `m·n` reals of `ws.reals` hold the
/// transformed, equilibrated design with leading dimension `m`: its leading `k × k` upper
/// triangle is the computed factor `R_s` in pivot order (rows and columns of the scaled,
/// permuted problem), which the tests use to evaluate `κ₁(R_s)` exactly. With `V`, the reals
/// from `m·n + 2m + 4n` on hold the upper triangle of `R_V` (leading dimension `m`).
///
/// **Stated bounds** (ADR-0011, Least squares; `u = 2⁻⁵³` for f64, `10·2⁻¹⁰⁶` for double-double,
/// barring underflow and overflow, double-double data with nonzero entries in `[2⁻⁴⁰⁰, 2⁴⁰⁰]`
/// after the scalings): the computed scaled solution `x̂_s` is the exact least-squares solution
/// of a problem `(A_s + ΔA, b + Δb)` over the accepted columns with `‖Δa_j‖₂ ≤ γ_(N_T)‖a_j‖₂` per
/// column and `‖Δb‖₂ ≤ γ_(N_T)‖b‖₂` (Theorem A7 of ADR-0011 Appendix A, proved; for `V`, of the
/// computed whitened problem); hence, by Wedin's theorem as cited (Higham 2002, Thm 20.1, to be
/// verified against the 2nd edition), when `κ₂(A_s)·ε_T < 1` the forward error of `x̂_s` is at
/// most `W_x` and the residual error at most `U_r` (ADR-0011). With `V` the whitening adds a
/// columnwise relative perturbation of at most `ε_W = √(m/2)·m·γ_(m+1)·κ₂(V) + γ_m·cond₂(R_Vᵀ)`
/// (first order, derived in ADR-0011 B1), so the units use `ε_G = ε_T + √n·ε_W`: an engineering
/// target, not a proved bound. The covariance is within `W_C = (2κ₂² + 2n·κ₂²)·ε_T` relative
/// (`ε_G` with `V`) in the scaled 2-norm, a first-order engineering target (ADR-0011, E1). The
/// condition estimates are engineering quantities, lower estimates of `κ₁` in exact arithmetic.
/// The rank is not guaranteed to be the rank of the exact matrix (Kahan's matrix; the KAHAN rows
/// register it). The pre-registered rows are in `tests/vectors/least-squares.toml`.
///
/// ```
/// use ferro_fidelity_lsq::{
///     LsqOptions, LsqOutputs, LsqStatus, LsqWorkspace, Weights, WeightsKind, lsq_workspace_len,
///     solve_least_squares,
/// };
///
/// // Fit y = c0 + c1 t to (t, y) = (0, 1), (1, 3), (2, 5), (3, 7): an exact line y = 1 + 2t.
/// let (m, n) = (4, 2);
/// let a = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0]; // column-major: the ones, then t
/// let b = [1.0, 3.0, 5.0, 7.0];
/// let (nr, ni) = lsq_workspace_len(m, n, WeightsKind::None);
/// let (mut reals, mut indices) = (vec![0.0; nr], vec![0; ni]);
/// let (mut x, mut pivots, mut residuals) = ([0.0; 2], [0; 2], [0.0; 4]);
/// let mut cov = [0.0; 4];
/// let res = solve_least_squares(
///     &a, m, n, &b, Weights::None, &LsqOptions::default(),
///     LsqOutputs { x: &mut x, pivots: &mut pivots, residuals: Some(&mut residuals),
///                  whitened_residuals: None, covariance: Some(&mut cov) },
///     LsqWorkspace { reals: &mut reals, indices: &mut indices },
/// );
/// assert_eq!(res.status, LsqStatus::FullRank);
/// assert_eq!((res.rank, res.rows_used, res.dof), (2, 4, 2));
/// assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 2.0).abs() < 1e-14);
/// assert!(residuals.iter().all(|r| r.abs() < 1e-14));
/// // (AᵀA)⁻¹ = [[0.7, −0.3], [−0.3, 0.2]] for these abscissae.
/// assert!((cov[0] - 0.7).abs() < 1e-14 && (cov[3] - 0.2).abs() < 1e-14);
/// assert!((cov[1] + 0.3).abs() < 1e-14 && cov[1] == cov[2]);
///
/// // The same line with a full observation covariance V = 2·I: whitened by its Cholesky factor.
/// let mut v = [0.0; 16];
/// for i in 0..4 {
///     v[i + 4 * i] = 2.0;
/// }
/// let (nr, ni) = lsq_workspace_len(m, n, WeightsKind::Covariance);
/// let (mut reals, mut indices) = (vec![0.0; nr], vec![0; ni]);
/// let mut whitened = [0.0; 4];
/// let res = solve_least_squares(
///     &a, m, n, &b, Weights::Covariance(&v), &LsqOptions::default(),
///     LsqOutputs { x: &mut x, pivots: &mut pivots, residuals: None,
///                  whitened_residuals: Some(&mut whitened), covariance: Some(&mut cov) },
///     LsqWorkspace { reals: &mut reals, indices: &mut indices },
/// );
/// assert_eq!(res.status, LsqStatus::FullRank);
/// assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 2.0).abs() < 1e-14);
/// // (AᵀV⁻¹A)⁻¹ = 2 (AᵀA)⁻¹.
/// assert!((cov[0] - 1.4).abs() < 1e-14 && (cov[3] - 0.4).abs() < 1e-14);
/// assert!(res.cov_cond_estimate >= 1.0);
/// ```
#[allow(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "the signature of ADR-0011 H1 (the outputs and the workspace are taken by value)"
)]
pub fn solve_least_squares<T: Real>(
    a: &[T],
    m: usize,
    n: usize,
    b: &[T],
    weights: Weights<'_, T>,
    options: &LsqOptions<T>,
    out: LsqOutputs<'_, T>,
    ws: LsqWorkspace<'_, T>,
) -> LsqResult<T> {
    let mut out = out;
    match solve(a, m, n, b, weights, options, &mut out, ws) {
        Ok(res) => res,
        Err(f) => {
            let mut res = failed(f.status, m, n, out);
            res.v_breakdown_column = f.column;
            res.v_breakdown_pivot = f.pivot;
            res
        }
    }
}

/// A solve that returns no solution: its status and, for
/// [`LsqStatus::CovarianceNotPositiveDefinite`], the 1-based column and the pivot of the
/// breakdown of `V` (0 and NaN otherwise).
struct Failure<T> {
    status: LsqStatus,
    column: usize,
    pivot: T,
}

impl<T: Real> Failure<T> {
    fn of(status: LsqStatus) -> Self {
        Self {
            status,
            column: 0,
            pivot: nan(),
        }
    }
}

/// The exponent `e_j` kept in the index workspace (0 for an index outside it, unreachable).
fn exponent(exps: &[usize], j: usize) -> i32 {
    exps.get(j)
        .and_then(|&v| i32::try_from(v).ok())
        .map_or(0, |v| v - EXPONENT_OFFSET)
}

/// The body of [`solve_least_squares`]: the outputs are filled by the caller on a failure.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "one routine in the order of ADR-0011, as the calibration model's solve_lsq"
)]
fn solve<T: Real>(
    a: &[T],
    m: usize,
    n: usize,
    b: &[T],
    weights: Weights<'_, T>,
    options: &LsqOptions<T>,
    out: &mut LsqOutputs<'_, T>,
    ws: LsqWorkspace<'_, T>,
) -> Result<LsqResult<T>, Failure<T>> {
    let overflow = || Failure::of(LsqStatus::Overflow);
    // --- checks before any work ----------------------------------------------------------------
    let mn = m.checked_mul(n);
    let mm = m.checked_mul(m);
    let nn = n.checked_mul(n);
    let weights_ok = match weights {
        Weights::None => true,
        Weights::Diagonal(w) => w.len() >= m,
        Weights::Covariance(v) => long_enough(v, mm),
    };
    let lengths_ok = m > 0
        && n > 0
        && long_enough(a, mn)
        && b.len() >= m
        && weights_ok
        && out.x.len() >= n
        && out.pivots.len() >= n
        && out.residuals.as_deref().is_none_or(|r| r.len() >= m)
        && out
            .whitened_residuals
            .as_deref()
            .is_none_or(|r| r.len() >= m && matches!(weights, Weights::Covariance(_)))
        && out.covariance.as_deref().is_none_or(|c| long_enough(c, nn));
    let (Some(mn), true) = (mn, lengths_ok) else {
        return Err(Failure::of(LsqStatus::InvalidInput));
    };
    let (need_reals, need_indices) = lsq_workspace_len(m, n, weights.kind());
    if ws.reals.len() < need_reals || ws.indices.len() < need_indices {
        return Err(Failure::of(LsqStatus::WorkspaceTooSmall));
    }
    let finite_slice = |s: &[T], len: usize| s.iter().take(len).all(|&v| Real::is_finite(v));
    let mut finite = finite_slice(a, mn) && finite_slice(b, m);
    match weights {
        Weights::None => {}
        Weights::Diagonal(w) => finite &= finite_slice(w, m),
        Weights::Covariance(v) => {
            finite &= (0..m).all(|j| (0..=j).all(|i| Real::is_finite(at(v, i + j * m))));
        }
    }
    if !finite {
        return Err(Failure::of(LsqStatus::NonFiniteInput));
    }
    if let Weights::Diagonal(w) = weights {
        if w.iter().take(m).any(|&v| v < T::ZERO) {
            return Err(Failure::of(LsqStatus::InvalidInput));
        }
    }

    // --- workspace -------------------------------------------------------------------------------
    // reals: the working design (m·n, leading dimension m), the data (m) and √w (m) (together the
    // estimator's 2m vectors for R_V), then 4n: the column norms / scaled solution (n), a line of
    // the covariance (n), the estimator's vectors (2n); then, with V, R_V (m², leading
    // dimension m). indices: the sorted row order (m), the equilibration exponents (n).
    // The lengths were checked above, so every split succeeds.
    let split = ws
        .reals
        .split_at_mut_checked(mn)
        .and_then(|(design, rest)| {
            let (pair, rest) = rest.split_at_mut_checked(m.checked_mul(2)?)?;
            let (norms, rest) = rest.split_at_mut_checked(n)?;
            let (line, rest) = rest.split_at_mut_checked(n)?;
            let (est_work, rv) = rest.split_at_mut_checked(n.checked_mul(2)?)?;
            Some((design, pair, norms, line, est_work, rv))
        });
    let (Some((design, pair, norms, line, est_work, rv)), Some((order, exps))) =
        (split, ws.indices.split_at_mut_checked(m))
    else {
        return Err(Failure::of(LsqStatus::WorkspaceTooSmall));
    };
    let pivots: &mut [usize] = &mut *out.pivots;

    // --- 1. weights, or the Cholesky factor of V and its condition estimate ---------------------
    let mut cov_cond = nan();
    if let Weights::Covariance(v) = weights {
        for j in 0..m {
            for i in 0..=j {
                put(rv, i + j * m, at(v, i + j * m));
            }
        }
        if let Some((column, pivot)) = factor_upper(rv, m, m, |_, _, _| {}) {
            return Err(Failure {
                status: LsqStatus::CovarianceNotPositiveDefinite,
                column,
                pivot,
            });
        }
        let r: &[T] = rv;
        let est = hager_higham(
            m,
            pair,
            |v: &mut [T]| back_substitute(r, m, m, v),
            |v: &mut [T]| forward_substitute_transpose(r, m, m, v),
        );
        let mut r_norm = T::ZERO;
        for j in 0..m {
            let s = norm1_column(r, m, j);
            if j == 0 || s > r_norm {
                r_norm = s;
            }
        }
        cov_cond = r_norm * est.value;
        if !Real::is_finite(cov_cond) {
            return Err(overflow());
        }
    }
    let rv: &[T] = rv;
    let Some((data, sqrt_w)) = pair.split_at_mut_checked(m) else {
        return Err(Failure::of(LsqStatus::WorkspaceTooSmall));
    };
    let mut used = 0_usize;
    match weights {
        Weights::Diagonal(w) => {
            for i in 0..m {
                let wi = at(w, i);
                if wi > T::ZERO {
                    let s = Real::sqrt(wi);
                    put(sqrt_w, i, s);
                    // The key, then the weighted row in the original row position.
                    let mut key = T::ZERO;
                    for j in 0..n {
                        let v = s * at(a, i + j * m);
                        if !Real::is_finite(v) {
                            return Err(overflow());
                        }
                        let av = Real::abs(v);
                        if j == 0 || av > key {
                            key = av;
                        }
                        put(design, i + j * m, v);
                    }
                    put(data, i, key);
                    if let Some(o) = order.get_mut(used) {
                        *o = i;
                    }
                    used += 1;
                } else {
                    put(sqrt_w, i, T::ZERO);
                }
            }
            if let Some(rows) = order.get_mut(..used) {
                let keys: &[T] = data;
                rows.sort_unstable_by(|&p, &q| {
                    at(keys, q)
                        .partial_cmp(&at(keys, p))
                        .unwrap_or(Ordering::Equal)
                        .then(p.cmp(&q))
                });
            }
            // Move the weighted rows into the sorted order (the data slice as scratch), then the
            // weighted data.
            let rows: &[usize] = order.get(..used).unwrap_or(&[]);
            for j in 0..n {
                for (p, &i) in rows.iter().enumerate() {
                    put(data, p, at(design, i + j * m));
                }
                for p in 0..used {
                    put(design, p + j * m, at(data, p));
                }
            }
            for (p, &i) in rows.iter().enumerate() {
                let v = at(sqrt_w, i) * at(b, i);
                if !Real::is_finite(v) {
                    return Err(overflow());
                }
                put(data, p, v);
            }
        }
        Weights::Covariance(_) => {
            // R_Vᵀ[Ã, b̃] = [A, b], column by column (B1).
            used = m;
            for j in 0..n {
                let col = design.get_mut(j * m..(j + 1) * m).unwrap_or_default();
                whiten(rv, m, col, |i| at(a, i + j * m));
                if !col.iter().all(|&v| Real::is_finite(v)) {
                    return Err(overflow());
                }
            }
            whiten(rv, m, data, |i| at(b, i));
            if !data.iter().all(|&v| Real::is_finite(v)) {
                return Err(overflow());
            }
        }
        Weights::None => {
            used = m;
            for k in 0..mn {
                put(design, k, at(a, k));
            }
            for i in 0..m {
                put(data, i, at(b, i));
            }
        }
    }
    let tau = options.rank_tol_in_force(used, n);

    // --- 2. equilibration ----------------------------------------------------------------------
    for j in 0..n {
        let col = (0..used).map(|i| at(design, i + j * m));
        let sigma = norm2(col);
        if !Real::is_finite(sigma) {
            return Err(overflow());
        }
        let e = equilibration_exponent(sigma);
        if let Some(slot) = exps.get_mut(j) {
            *slot = usize::try_from(e + EXPONENT_OFFSET).unwrap_or(0);
        }
        if e != 0 {
            for i in 0..used {
                put(design, i + j * m, mul_pow2(at(design, i + j * m), -e));
            }
        }
    }

    // --- 3. factorization ----------------------------------------------------------------------
    for (j, p) in pivots.iter_mut().take(n).enumerate() {
        *p = j;
    }
    let mut rank = 0_usize;
    let mut threshold = T::ZERO;
    for k in 0..used.min(n) {
        let mut best = 0;
        let mut sigma = T::ZERO;
        for j in k..n {
            let v = norm2((k..used).map(|i| at(design, i + j * m)));
            if !Real::is_finite(v) {
                return Err(overflow());
            }
            put(norms, j, v);
            if j == k || v > sigma {
                sigma = v;
                best = j;
            }
        }
        if best != k {
            for i in 0..used {
                let (u, w) = (at(design, i + k * m), at(design, i + best * m));
                put(design, i + k * m, w);
                put(design, i + best * m, u);
            }
            let (pk, pb) = (pivots.get(k).copied(), pivots.get(best).copied());
            if let (Some(pk), Some(pb)) = (pk, pb) {
                if let Some(slot) = pivots.get_mut(k) {
                    *slot = pb;
                }
                if let Some(slot) = pivots.get_mut(best) {
                    *slot = pk;
                }
            }
        }
        if k == 0 {
            if sigma == T::ZERO {
                break;
            }
            threshold = tau * sigma;
        }
        // The rank test: accept only when σ̂ > fl(τ_r·|r_11|) (never on NaN).
        if sigma.partial_cmp(&threshold) != Some(Ordering::Greater) {
            break;
        }
        let x1 = at(design, k + k * m);
        let neg = negative(x1);
        let v1 = x1 + if neg { -sigma } else { sigma };
        let beta = T::ONE / (sigma * Real::abs(v1));
        // Every later column, then the data.
        for j in k + 1..=n {
            let get = |design: &[T], data: &[T], i: usize| {
                if j < n {
                    at(design, i + j * m)
                } else {
                    at(data, i)
                }
            };
            let mut s = v1 * get(design, data, k);
            for i in k + 1..used {
                s += at(design, i + k * m) * get(design, data, i);
            }
            let t = beta * s;
            for i in k..used {
                let vi = if i == k { v1 } else { at(design, i + k * m) };
                let y = get(design, data, i) - t * vi;
                if j < n {
                    put(design, i + j * m, y);
                } else {
                    put(data, i, y);
                }
            }
        }
        put(design, k + k * m, if neg { sigma } else { -sigma });
        for i in k + 1..used {
            put(design, i + k * m, T::ZERO);
        }
        rank = k + 1;
    }

    // --- 4. solution ---------------------------------------------------------------------------
    let xs = norms;
    for i in 0..rank {
        put(xs, i, at(data, i));
    }
    back_substitute(design, m, rank, xs);
    let x: &mut [T] = &mut *out.x;
    for v in x.iter_mut().take(n) {
        *v = T::ZERO;
    }
    for i in 0..rank {
        let j = pivots.get(i).copied().unwrap_or(0);
        let e = exponent(exps, j);
        let v = at(xs, i);
        let v = if e == 0 { v } else { mul_pow2(v, -e) };
        if !Real::is_finite(v) {
            return Err(overflow());
        }
        put(x, j, v);
    }

    // --- 5. condition estimate -----------------------------------------------------------------
    let (cond, iterations) = if rank > 0 {
        let r: &[T] = design;
        let est = hager_higham(
            rank,
            est_work,
            |v: &mut [T]| back_substitute(r, m, rank, v),
            |v: &mut [T]| forward_substitute_transpose(r, m, rank, v),
        );
        let mut r_norm = T::ZERO;
        for j in 0..rank {
            let s = norm1_column(r, m, j);
            if j == 0 || s > r_norm {
                r_norm = s;
            }
        }
        let cond = r_norm * est.value;
        if !Real::is_finite(cond) {
            return Err(overflow());
        }
        (cond, est.iterations)
    } else {
        (T::from_f64(f64::INFINITY), 0)
    };

    // --- 6. residuals --------------------------------------------------------------------------
    let x: &[T] = x;
    let raw_finite = {
        let res: &mut [T] = match out.residuals.as_deref_mut() {
            Some(r) => r,
            None => &mut *data,
        };
        let mut all_finite = true;
        for i in 0..m {
            let mut s = at(b, i);
            for j in 0..n {
                s -= at(a, i + j * m) * at(x, j);
            }
            all_finite &= Real::is_finite(s);
            put(res, i, s);
        }
        all_finite
    };
    if !raw_finite {
        return Err(overflow());
    }
    let rho = match weights {
        Weights::Diagonal(w) => {
            let res: &[T] = match out.residuals.as_deref() {
                Some(r) => r,
                None => data,
            };
            for i in 0..m {
                if at(w, i) > T::ZERO {
                    put(sqrt_w, i, at(sqrt_w, i) * at(res, i));
                }
            }
            let sw: &[T] = sqrt_w;
            norm2((0..m).filter(|&i| at(w, i) > T::ZERO).map(|i| at(sw, i)))
        }
        Weights::Covariance(_) => {
            // r̃ = b̃ − Ãx̂ (the raw residuals in `data`, if any, are no longer needed); the
            // columns of Ã formed again in √w's place.
            let wr: &mut [T] = match out.whitened_residuals.as_deref_mut() {
                Some(r) => r,
                None => &mut *data,
            };
            whiten(rv, m, wr, |i| at(b, i));
            for j in 0..n {
                whiten(rv, m, sqrt_w, |i| at(a, i + j * m));
                let xj = at(x, j);
                for i in 0..m {
                    put(wr, i, at(wr, i) - at(sqrt_w, i) * xj);
                }
            }
            if !wr.iter().take(m).all(|&v| Real::is_finite(v)) {
                return Err(overflow());
            }
            let wr: &[T] = wr;
            norm2((0..m).map(|i| at(wr, i)))
        }
        Weights::None => {
            let res: &[T] = match out.residuals.as_deref() {
                Some(r) => r,
                None => data,
            };
            norm2((0..m).map(|i| at(res, i)))
        }
    };
    let rss = rho * rho;
    if !Real::is_finite(rss) {
        return Err(overflow());
    }
    let dof = used - rank;
    let residual_variance = if dof > 0 {
        rss / real_from_usize::<T>(dof)
    } else {
        nan()
    };

    // --- 7. covariance -------------------------------------------------------------------------
    if let Some(c) = out.covariance.as_deref_mut() {
        if !covariance(design, m, rank, n, pivots, exps, line, c) {
            return Err(overflow());
        }
    }

    // --- 8. status -----------------------------------------------------------------------------
    let status = if rank < n {
        LsqStatus::RankDeficient
    } else if conservatively_below_half(cond, eps_t::<T>(used, n)) {
        LsqStatus::FullRank
    } else {
        LsqStatus::IllConditioned
    };
    Ok(LsqResult {
        status,
        rank,
        rows_used: used,
        dof,
        rss,
        residual_variance,
        cond_estimate: cond,
        estimator_iterations: iterations,
        rank_tolerance: tau,
        cov_cond_estimate: cov_cond,
        v_breakdown_column: 0,
        v_breakdown_pivot: nan(),
    })
}

/// `y = R_V⁻ᵀc` into `y` (its first `m` entries), `c_i = source(i)`, by the forward substitution
/// of step 1 (`R_V` the upper triangle of `rv`, leading dimension `m`).
fn whiten<T: Real>(rv: &[T], m: usize, y: &mut [T], source: impl Fn(usize) -> T) {
    for i in 0..m {
        put(y, i, source(i));
    }
    forward_substitute_transpose(rv, m, m, y);
}

/// The unscaled covariance of E1 (step 7 of [`solve_least_squares`]) into `c` (`n × n`,
/// column-major, leading dimension `n`), from the accepted `k × k` factor `R_s` (the upper
/// triangle of `r`, leading dimension `ld`), the pivot order and the equilibration exponents;
/// `line` (`n` reals) is scratch. Returns whether every entry of the accepted block is finite.
///
/// In place, without further workspace: `X = R_s⁻¹` is formed in the upper triangle of the leading
/// `k × k` block; `(C_s)_ij` (`i ≤ j`), computed for `i = 0, 1, …` and `j = i, i + 1, …`, is stored
/// at `(j, i)`, which no later product reads (they read rows `i' ≥ i` of `X` in columns `t ≥ j`,
/// and `(i, i)` only before `(C_s)_ii` replaces it); the block is then made symmetric and its rows
/// and columns are moved to the original column order (a permutation applied cycle by cycle, which
/// copies values and rounds nothing).
#[allow(
    clippy::too_many_arguments,
    reason = "the factor, its dimensions, the pivot order, the exponents, the scratch line and the output"
)]
fn covariance<T: Real>(
    r: &[T],
    ld: usize,
    k: usize,
    n: usize,
    pivots: &[usize],
    exps: &[usize],
    line: &mut [T],
    c: &mut [T],
) -> bool {
    fill_nan(c, n.saturating_mul(n));
    // X = R_s⁻¹, column by column.
    for j in 0..k {
        put(c, j + j * n, T::ONE / at(r, j + j * ld));
        for i in (0..j).rev() {
            let mut s = T::ZERO;
            for t in i + 1..=j {
                s -= at(r, i + t * ld) * at(c, t + j * n);
            }
            put(c, i + j * n, s / at(r, i + i * ld));
        }
    }
    // C_s = XXᵀ, scaled by D on both sides, into the lower triangle.
    let pivot = |i: usize| pivots.get(i).copied().unwrap_or(i);
    for i in 0..k {
        for j in i..k {
            let mut s = at(c, i + j * n) * at(c, j + j * n);
            for t in j + 1..k {
                s += at(c, i + t * n) * at(c, j + t * n);
            }
            let e = exponent(exps, pivot(i)) + exponent(exps, pivot(j));
            put(c, j + i * n, if e == 0 { s } else { mul_pow2(s, -e) });
        }
    }
    let mut finite = true;
    for j in 0..k {
        for i in 0..j {
            put(c, i + j * n, at(c, j + i * n));
        }
        for i in 0..k {
            finite &= Real::is_finite(at(c, i + j * n));
        }
    }
    // Entry (i, j) to (p_i, p_j): the columns, then the rows.
    for columns in [true, false] {
        let index = |l: usize, q: usize| if columns { q + l * n } else { l + q * n };
        for s in 0..n {
            // `s` leads its cycle when no index of the cycle is below it.
            let mut t = pivot(s);
            let mut steps = 0;
            while t != s && t > s && steps < n {
                t = pivot(t);
                steps += 1;
            }
            if t != s {
                continue;
            }
            for q in 0..n {
                put(line, q, at(c, index(s, q)));
            }
            let mut t = pivot(s);
            let mut steps = 0;
            while t != s && steps < n {
                for q in 0..n {
                    let held = at(line, q);
                    put(line, q, at(c, index(t, q)));
                    put(c, index(t, q), held);
                }
                t = pivot(t);
                steps += 1;
            }
            for q in 0..n {
                put(c, index(s, q), at(line, q));
            }
        }
    }
    finite
}

/// `|r_0j| + … + |r_jj|` of column `j` of the upper triangle (leading dimension `ld`), summed in
/// increasing row index.
fn norm1_column<T: Real>(r: &[T], ld: usize, j: usize) -> T {
    let start = j.saturating_mul(ld);
    r.get(start..start.saturating_add(j + 1))
        .map_or_else(nan, norm1)
}
