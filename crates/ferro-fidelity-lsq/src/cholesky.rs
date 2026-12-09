// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Cholesky factorization, its solve and its condition estimate (ADR-0011, F1 and D1; NUM-024,
//! API-005).

use crate::estimator::{at, back_substitute, forward_substitute_transpose, hager_higham, nan, put};
use ferro_fidelity_real::Real;

/// Why [`cholesky`] stopped (ADR-0011, F1 and H1; NUM-024, API-005).
///
/// `#[non_exhaustive]`: the six statuses are those of ADR-0011, but further statuses may be added
/// before 0.1.0 (ADR-0006), so a `match` needs a wildcard arm. Only [`Factored`](Self::Factored)
/// returns a factor.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CholeskyStatus {
    /// Every pivot `d_j` was positive and finite: the upper triangle holds `R̂`, and every result
    /// field is finite.
    Factored,
    /// The first pivot `d_j` that is not positive and finite (zero, negative, `±∞` or NaN; with
    /// finite inputs a non-finite pivot only arises for a matrix that is not positive definite,
    /// as `r_pj² ≤ a_jj` for a positive definite one) is reported in [`CholeskyResult::column`]
    /// (1-based) and [`CholeskyResult::pivot`] (ADR-0011, F1).
    NotPositiveDefinite,
    /// A NaN or `±∞` in the upper triangle of the input (checked before any work; the slice is
    /// untouched).
    NonFiniteInput,
    /// `n = 0`, `n²` not representable, or `a.len() < n²` (the slice is untouched).
    InvalidInput,
    /// `work.len() < cholesky_work_len(n)` (the slice is untouched).
    WorkspaceTooSmall,
    /// The minimum pivot ratio or the condition estimate of a completed factorization is not
    /// finite (column 0; `a` then holds the complete `R̂`). A non-finite pivot is
    /// [`CholeskyStatus::NotPositiveDefinite`], never `Overflow` (ADR-0011, F1 and Overflow).
    Overflow,
}

/// The result of [`cholesky`], returned for every input (ADR-0011, F1 and H1; NUM-024, API-005).
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CholeskyResult<T> {
    /// Why the factorization stopped.
    pub status: CholeskyStatus,
    /// The 1-based column `j` of the pivot that stopped the factorization
    /// ([`CholeskyStatus::NotPositiveDefinite`]); 0 otherwise.
    pub column: usize,
    /// The pivot `d_j = a_jj − Σ_(p<j) r_pj²` of [`column`](Self::column); NaN when `column` is 0.
    pub pivot: T,
    /// `min_j fl(fl(r_jj²)/a_jj)` over the columns, the smallest ratio of a squared pivot to its
    /// diagonal entry (in `(0, 1]` in exact arithmetic); NaN unless factored.
    pub min_pivot_ratio: T,
    /// `κ̂₁(A) = ‖A‖₁·est(‖A⁻¹‖₁)` by the Hager–Higham estimator with solves by `R̂` (a lower
    /// estimate of `κ₁(A)` in exact arithmetic); NaN unless factored.
    pub cond_estimate: T,
    /// Main-loop iterations of the estimator (1 to 5); 0 unless factored.
    pub estimator_iterations: u32,
}

impl<T> CholeskyResult<T> {
    /// True when the status is [`CholeskyStatus::Factored`].
    #[must_use]
    pub fn factored(&self) -> bool {
        self.status == CholeskyStatus::Factored
    }
}

impl<T: Real> CholeskyResult<T> {
    /// A result with `status`, the breakdown column and pivot given, and the other fields NaN or
    /// zero.
    fn stopped(status: CholeskyStatus, column: usize, pivot: T) -> Self {
        Self {
            status,
            column,
            pivot,
            min_pivot_ratio: nan(),
            cond_estimate: nan(),
            estimator_iterations: 0,
        }
    }
}

/// The real workspace of [`cholesky`] for order `n`: `2n` (the estimator's two vectors;
/// saturating, so an order whose `2n` overflows asks for `usize::MAX`).
#[must_use]
pub const fn cholesky_work_len(n: usize) -> usize {
    n.saturating_mul(2)
}

/// `n²`, or `None` when it overflows.
fn square(n: usize) -> Option<usize> {
    n.checked_mul(n)
}

/// The factorization loop of F1 (ADR-0011) on the leading `n × n` upper triangle of the
/// column-major slice `a` with leading dimension `ld ≥ n`, in place: for `j = 0, …, n − 1`,
/// `r_ij = fl(fl(a_ij − Σ_(p<i) r_pi·r_pj)/r_ii)` for `i < j` (each sum `s ← fl(s − fl(r_pi·r_pj))`
/// in increasing `p`), then `d_j = a_jj − Σ_(p<j) r_pj²` in the same order and `r_jj = fl(√d_j)`.
/// `on_pivot(j, a_jj, r_jj)` is called after each completed column. Returns `None` when every
/// column completes, or `Some((j + 1, d_j))` (the 1-based column and the pivot) at the first
/// `d_j` that is not positive and finite, columns before it holding the factor of the leading
/// block. Shared by [`cholesky`] and the whitening by `V` of the least-squares solver, so that
/// both run the same operations in the same order.
pub(crate) fn factor_upper<T: Real>(
    a: &mut [T],
    ld: usize,
    n: usize,
    mut on_pivot: impl FnMut(usize, T, T),
) -> Option<(usize, T)> {
    for j in 0..n {
        for i in 0..j {
            let mut s = at(a, i + j * ld);
            for p in 0..i {
                s -= at(a, p + i * ld) * at(a, p + j * ld);
            }
            put(a, i + j * ld, s / at(a, i + i * ld));
        }
        let a_jj = at(a, j + j * ld);
        let mut d = a_jj;
        for p in 0..j {
            let r = at(a, p + j * ld);
            d -= r * r;
        }
        if !Real::is_finite(d) || d <= T::ZERO {
            return Some((j + 1, d));
        }
        let r_jj = Real::sqrt(d);
        put(a, j + j * ld, r_jj);
        on_pivot(j, a_jj, r_jj);
    }
    None
}

/// Unpivoted Cholesky factorization `A = RᵀR` in place (ADR-0011, F1; NUM-024).
///
/// `a` is a column-major `n × n` symmetric matrix of which only the upper triangle (entries
/// `a[i + j·n]`, `i ≤ j`) is read; it is overwritten by `R̂` in the upper triangle. The strict
/// lower triangle is neither read nor written. `work` holds at least [`cholesky_work_len`]`(n)`
/// reals.
///
/// **Algorithm** (ADR-0011, F1), column by column, every sum in increasing `p`:
/// for `j = 1..n`, `r_ij = (a_ij − Σ_(p<i) r_pi r_pj)/r_ii` for `i < j` (`s = a_ij`, then
/// `s ← fl(s − fl(r_pi·r_pj))`), then `d_j = a_jj − Σ_(p<j) r_pj²` and `r_jj = √d_j`. If `d_j`
/// is not positive and finite (zero, negative, `±∞` or NaN) the run stops with
/// [`CholeskyStatus::NotPositiveDefinite`], reporting `j` and `d_j` (with finite inputs a
/// non-finite `d_j` means that `Σ r_pj²` overflowed, which cannot happen for a positive definite
/// matrix, where `r_pj² ≤ a_jj`). Columns before `j` then hold
/// the factor of the leading `(j − 1) × (j − 1)` block, the entries of column `j` above the
/// diagonal hold `r_ij`, and the diagonal entry of column `j` and the columns after it are
/// untouched. After a completed factorization: the smallest `fl(fl(r_jj²)/a_jj)`, and
/// `κ̂₁(A) = fl(‖A‖₁·est)` with `‖A‖₁` the largest column sum of `|a_ij|` (the symmetric matrix,
/// read from the upper triangle; computed before the factorization overwrites it) and `est` the
/// Hager–Higham estimate of `‖A⁻¹‖₁` with `A⁻¹x` evaluated as `R̂⁻¹(R̂⁻ᵀx)` by the two triangular
/// substitutions of [`cholesky_solve`] (ADR-0011, D1). A non-finite ratio or estimate is
/// [`CholeskyStatus::Overflow`] (column 0, the final scan of ADR-0011 "Overflow"); `a` then holds
/// the complete `R̂`. So a [`CholeskyStatus::Factored`] result carries finite fields only.
///
/// **Checks before any work**, in this order, each leaving `a` untouched:
/// [`CholeskyStatus::InvalidInput`] (`n = 0`, `n²` overflows, `a.len() < n²`),
/// [`CholeskyStatus::WorkspaceTooSmall`] (`work.len() < 2n`),
/// [`CholeskyStatus::NonFiniteInput`] (a NaN or `±∞` in the upper triangle).
///
/// **Stated bounds** (ADR-0011, F1; Higham 2002, Thms 10.3 and 10.7, cited, to be verified
/// against the 2nd edition), with `u = 2⁻⁵³` (f64) or `u = 10·2⁻¹⁰⁶` (double-double, from the
/// proved bounds of its operations) and `γ_k = ku/(1 − ku)`, barring underflow and overflow (for
/// double-double: data whose nonzero entries lie in `[2⁻⁴⁰⁰, 2⁴⁰⁰]`, ADR-0011 "Arithmetic model"):
/// a completed factorization satisfies `R̂ᵀR̂ = A + ΔA` with `|ΔA| ≤ γ_(n+1)|R̂ᵀ||R̂|`
/// componentwise; and the factorization completes whenever
/// `λ_min(D⁻¹AD⁻¹) > nγ_(n+1)/(1 − γ_(n+1))`, `D = diag(a_ii)^(1/2)`. The condition estimate is
/// an engineering quantity (not a bound): a lower estimate of `κ₁(A)` in exact arithmetic, usually
/// within a small factor. The pre-registered rows are the CHOL rows of
/// `tests/vectors/least-squares.toml`.
///
/// ```
/// use ferro_fidelity_lsq::{CholeskyStatus, cholesky, cholesky_work_len};
///
/// // A = [[4, 2], [2, 5]] (column-major; the strict lower triangle is not read).
/// let mut a = [4.0, f64::NAN, 2.0, 5.0];
/// let mut work = [0.0; 4];
/// assert_eq!(cholesky_work_len(2), work.len());
/// let res = cholesky(&mut a, 2, &mut work);
/// assert_eq!(res.status, CholeskyStatus::Factored);
/// assert_eq!((res.column, res.estimator_iterations > 0), (0, true));
/// assert!(res.pivot.is_nan());
/// assert!(res.min_pivot_ratio > 0.0 && res.cond_estimate >= 1.0);
/// // R = [[2, 1], [0, 2]]; the lower triangle is untouched.
/// assert_eq!([a[0], a[2], a[3]], [2.0, 1.0, 2.0]);
/// assert!(a[1].is_nan());
/// ```
pub fn cholesky<T: Real>(a: &mut [T], n: usize, work: &mut [T]) -> CholeskyResult<T> {
    let Some(nn) = square(n).filter(|&nn| n > 0 && a.len() >= nn) else {
        return CholeskyResult::stopped(CholeskyStatus::InvalidInput, 0, nan());
    };
    let Some(work) = work.get_mut(..cholesky_work_len(n)) else {
        return CholeskyResult::stopped(CholeskyStatus::WorkspaceTooSmall, 0, nan());
    };
    let Some(a) = a.get_mut(..nn) else {
        return CholeskyResult::stopped(CholeskyStatus::InvalidInput, 0, nan());
    };
    let finite = (0..n).all(|j| (0..=j).all(|i| Real::is_finite(at(a, i + j * n))));
    if !finite {
        return CholeskyResult::stopped(CholeskyStatus::NonFiniteInput, 0, nan());
    }

    // ‖A‖₁ of the symmetric matrix, from the upper triangle, before it is overwritten.
    let mut a_norm = T::ZERO;
    for j in 0..n {
        let mut s = T::ZERO;
        for i in 0..n {
            let e = Real::abs(at(a, i.min(j) + i.max(j) * n));
            s = if i == 0 { e } else { s + e };
        }
        if j == 0 || s > a_norm {
            a_norm = s;
        }
    }

    let mut min_ratio = T::ZERO;
    let breakdown = factor_upper(a, n, n, |j, a_jj, r_jj| {
        let ratio = (r_jj * r_jj) / a_jj;
        if j == 0 || ratio < min_ratio {
            min_ratio = ratio;
        }
    });
    if let Some((column, d)) = breakdown {
        return CholeskyResult::stopped(CholeskyStatus::NotPositiveDefinite, column, d);
    }

    let r: &[T] = a;
    let est = hager_higham(
        n,
        work,
        |v: &mut [T]| {
            forward_substitute_transpose(r, n, n, v);
            back_substitute(r, n, n, v);
        },
        |v: &mut [T]| {
            forward_substitute_transpose(r, n, n, v);
            back_substitute(r, n, n, v);
        },
    );
    let cond = a_norm * est.value;
    if !Real::is_finite(min_ratio) || !Real::is_finite(cond) {
        return CholeskyResult::stopped(CholeskyStatus::Overflow, 0, nan());
    }
    CholeskyResult {
        status: CholeskyStatus::Factored,
        column: 0,
        pivot: nan(),
        min_pivot_ratio: min_ratio,
        cond_estimate: cond,
        estimator_iterations: est.iterations,
    }
}

/// The status of [`cholesky_solve`] (ADR-0011, H1; NUM-024, API-005).
///
/// `#[non_exhaustive]`: further statuses may be added before 0.1.0 (ADR-0006).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolveStatus {
    /// `b` holds the solution `x̂`, every entry finite.
    Solved,
    /// `n = 0`, `n²` not representable, `r.len() < n²`, `b.len() < n`, or an entry of the upper
    /// triangle of `r` that is not finite or a diagonal entry that is not positive (`b`
    /// untouched).
    InvalidInput,
    /// A NaN or `±∞` in `b[..n]` (`b` untouched).
    NonFiniteInput,
    /// The intermediate `y = R̂⁻ᵀb` or the solution is not finite; `b[..n]` then holds NaN.
    Overflow,
}

/// Solve `Ax = b` in place with a factor `R̂` from a [`CholeskyStatus::Factored`] run of
/// [`cholesky`]: `R̂ᵀy = b` by forward substitution, then `R̂x = y` by back substitution
/// (ADR-0011, F1; NUM-024).
///
/// `r` is the column-major `n × n` slice returned by [`cholesky`] (only the upper triangle is
/// read); `b[..n]` holds `b` on entry and `x̂` on return. Forward substitution: `s = b_i`, then
/// `s ← fl(s − fl(r_pi·y_p))` for `p = 0, …, i − 1`, then `y_i = fl(s/r_ii)`; back substitution:
/// row `i` from the last, `s = y_i`, then `s ← fl(s − fl(r_ij·x_j))` for `j = i + 1, …, n − 1`,
/// then `x_i = fl(s/r_ii)`.
///
/// **Checks before any work**, in this order, each leaving `b` untouched:
/// [`SolveStatus::InvalidInput`] (`n = 0`, `n²` overflows, `r.len() < n²`, `b.len() < n`, an
/// upper-triangle entry of `r` that is not finite, a diagonal entry that is zero or negative),
/// [`SolveStatus::NonFiniteInput`] (a NaN or `±∞` in `b[..n]`). ADR-0011 names the diagonal
/// entries; a non-finite entry above the diagonal is also [`SolveStatus::InvalidInput`], since
/// no [`CholeskyStatus::Factored`] run returns one.
///
/// **Stated bound** (ADR-0011, F1; Higham 2002, Thm 10.4, cited, to be verified against the 2nd
/// edition), with `u` and `γ_k` as in [`cholesky`], barring underflow and overflow: the computed
/// `x̂` satisfies `(A + ΔA)x̂ = b` with `|ΔA| ≤ γ_(3n+1)|R̂ᵀ||R̂|`, so
/// `|b − Ax̂| ≤ γ_(3n+1)|R̂ᵀ||R̂||x̂|` componentwise.
///
/// ```
/// use ferro_fidelity_lsq::{SolveStatus, cholesky, cholesky_solve};
///
/// let mut a = [4.0, 0.0, 2.0, 5.0];
/// let mut work = [0.0; 4];
/// assert!(cholesky(&mut a, 2, &mut work).factored());
/// // A x = b with x = (1, 2): b = (4 + 4, 2 + 10).
/// let mut b = [8.0, 12.0];
/// assert_eq!(cholesky_solve(&a, 2, &mut b), SolveStatus::Solved);
/// assert_eq!(b, [1.0, 2.0]);
/// ```
#[must_use]
pub fn cholesky_solve<T: Real>(r: &[T], n: usize, b: &mut [T]) -> SolveStatus {
    let Some(nn) = square(n).filter(|&nn| n > 0 && r.len() >= nn) else {
        return SolveStatus::InvalidInput;
    };
    let (Some(r), Some(b)) = (r.get(..nn), b.get_mut(..n)) else {
        return SolveStatus::InvalidInput;
    };
    let valid = (0..n).all(|j| {
        (0..j).all(|i| Real::is_finite(at(r, i + j * n))) && {
            let d = at(r, j + j * n);
            Real::is_finite(d) && d > T::ZERO
        }
    });
    if !valid {
        return SolveStatus::InvalidInput;
    }
    if !b.iter().all(|&v| Real::is_finite(v)) {
        return SolveStatus::NonFiniteInput;
    }
    forward_substitute_transpose(r, n, n, b);
    let mut finite = b.iter().all(|&v| Real::is_finite(v));
    if finite {
        back_substitute(r, n, n, b);
        finite = b.iter().all(|&v| Real::is_finite(v));
    }
    if finite {
        SolveStatus::Solved
    } else {
        for v in b.iter_mut() {
            *v = nan();
        }
        SolveStatus::Overflow
    }
}
