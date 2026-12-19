// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The small symmetric eigen-solver: cyclic two-sided Jacobi by rows with Rutishauser's rotation
//! and Demmel & Veselić's relative stopping test (ADR-0011, G1 and H1; NUM-025, API-005).
//!
//! Written from ADR-0011 (Symmetric eigen-solver) and Demmel & Veselić (1992), Algorithm 3.1; no
//! other implementation was consulted.

use crate::eigen_types::{
    DEFAULT_MAX_SWEEPS, EigenOptions, EigenResult, EigenStatus, MAX_EIGEN_ORDER,
};
use crate::estimator::{at, nan, put};
use core::cmp::Ordering;
use ferro_fidelity_real::Real;

/// The bits of `2⁵⁰⁰`, the `|ζ|` above which `t = 1/(2ζ)` (ADR-0011, G1): biased exponent
/// `1023 + 500`, zero mantissa.
const ZETA_SWITCH_BITS: u64 = (1023 + 500) << 52;

/// The bits of `2⁻⁵⁰⁰`: a denominator `2h_ij` below this in magnitude is rescaled before `ζ` is
/// declared infinite (see [`zeta`]).
const TINY_DEN_BITS: u64 = (1023 - 500) << 52;

/// The bits of `2⁶⁰⁰`, the exact power of two by which such a numerator and denominator are both
/// multiplied.
const RESCALE_BITS: u64 = (1023 + 600) << 52;

/// The bits of `2⁵⁰⁰`: a denominator above this in magnitude is scaled by `2⁻⁶⁰⁰` before the
/// division (see [`zeta`]).
const HUGE_DEN_BITS: u64 = (1023 + 500) << 52;

/// The bits of `2⁻⁶⁰⁰`, the exact power of two by which such a numerator and denominator are both
/// multiplied.
const DOWNSCALE_BITS: u64 = (1023 - 600) << 52;

/// The upper-triangle index of the pair `(p, q)` in either order (column-major, order `n`).
const fn upper(p: usize, q: usize, n: usize) -> usize {
    if p <= q { p + q * n } else { q + p * n }
}

impl<T: Real> EigenResult<T> {
    /// A result with `status` and no work done.
    fn stopped(status: EigenStatus) -> Self {
        Self {
            status,
            sweeps: 0,
            rotations: 0,
            off_measure: nan(),
        }
    }
}

/// True when every entry of the upper triangle of `h` (order `n`) and of the first `n²` entries
/// of `v` is finite.
fn all_finite<T: Real>(h: &[T], n: usize, v: Option<&[T]>) -> bool {
    let tri = (0..n).all(|j| (0..=j).all(|i| Real::is_finite(at(h, i + j * n))));
    tri && v.is_none_or(|v| v.iter().take(n * n).all(|&x| Real::is_finite(x)))
}

/// `max |h_ij|/(√|h_ii|·√|h_jj|)` over the pairs `i < j` with `h_ij ≠ 0` (`+∞` for such a pair
/// with a zero denominator; 0 when every off-diagonal entry is zero).
fn off_measure<T: Real>(h: &[T], n: usize) -> T {
    let mut off = T::ZERO;
    for j in 1..n {
        for i in 0..j {
            let hij = Real::abs(at(h, i + j * n));
            if hij == T::ZERO {
                continue;
            }
            let (si, sj) = (
                Real::sqrt(Real::abs(at(h, i + i * n))),
                Real::sqrt(Real::abs(at(h, j + j * n))),
            );
            let den = si * sj;
            let r = if den == T::ZERO {
                T::from_f64(f64::INFINITY)
            } else if Real::is_finite(den) {
                hij / den
            } else {
                // Both diagonal entries within a rounding of the overflow threshold: the product
                // of the roots overflows (in double-double to NaN), so divide by them in turn.
                hij / si / sj
            };
            // A NaN ratio (unreachable after the finiteness check) is kept, never dropped.
            if Real::is_nan(r) || r > off {
                off = r;
            }
        }
    }
    off
}

/// `ζ = num/den` for finite operands `num`, `den ≠ 0` (`h_jj − h_ii` and `2h_ij`, or both halved
/// when one of those overflows; see [`rotate`]), and whether the true quotient overflows (so that
/// `t = 0`).
///
/// A non-finite quotient is not by itself an overflow of `ζ`: in double-double the division is
/// `num·(1/den)`, and `1/den` overflows (giving NaN or `±∞`) whenever `|den| < 2⁻¹⁰²⁴` whatever
/// the true quotient. So when the quotient is not finite and `|den| < 2⁻⁵⁰⁰`, both operands are
/// multiplied by the exact power of two `2⁶⁰⁰` (which leaves the true quotient unchanged) and the
/// division is made again; `ζ` is declared to overflow only when that quotient (or the scaled
/// numerator) is still not finite. With `|den| ≥ 2⁻⁵⁰⁰`, `|1/den| ≤ 2⁵⁰⁰` is finite and a
/// non-finite quotient means `|ζ|` itself reaches the overflow threshold.
///
/// Symmetrically, when `|den| > 2⁵⁰⁰` both operands are first multiplied by `2⁻⁶⁰⁰`: in
/// double-double `1/den` would otherwise fall into the subnormal range (losing its low word, or
/// giving NaN for `|den|` near the overflow threshold). The scaling is exact unless the scaled
/// numerator becomes subnormal, and then `|ζ| < 2⁻⁹²²`, far below the precision of `t`. In f64 the
/// quotient is unchanged (bitwise) in every other case.
fn zeta<T: Real>(num: T, den: T) -> (T, bool) {
    let (num, den) = if Real::abs(den) > T::from_f64(f64::from_bits(HUGE_DEN_BITS)) {
        let down = f64::from_bits(DOWNSCALE_BITS);
        (num.scale(down), den.scale(down))
    } else {
        (num, den)
    };
    let q = num / den;
    if Real::is_finite(q) {
        return (q, false);
    }
    if Real::abs(den) < T::from_f64(f64::from_bits(TINY_DEN_BITS)) {
        let up = f64::from_bits(RESCALE_BITS);
        let (num2, den2) = (num.scale(up), den.scale(up));
        if !Real::is_finite(num2) {
            // |num| ≥ 2⁴²⁴ and |den| < 2⁻⁵⁰⁰, so |ζ| > 2⁹²⁴ and the true t = 1/(2ζ) has
            // |t| < 2⁻⁹²⁵ (c = 1 to working precision, |t·h_ij| < 2⁻¹⁴²⁶ underflows): t = 0
            // drops a rotation by less than 2⁻⁹²⁵ rad. A deliberate, documented case of
            // "overflow" with a tiny, subnormal-range h_ij, where the stated bounds do not apply.
            return (q, true);
        }
        let q2 = num2 / den2;
        return (q2, !Real::is_finite(q2));
    }
    (q, true)
}

/// The rotation of the pair `(i, j)`, `i < j`, of Demmel & Veselić's Algorithm 3.1 as written in
/// ADR-0011 (G1), applied to the upper triangle of `h` and to the columns `i`, `j` of `v`.
fn rotate<T: Real>(h: &mut [T], n: usize, i: usize, j: usize, v: Option<&mut [T]>) {
    let two = T::TWO;
    let one = T::ONE;
    let (ii, jj, ij) = (i + i * n, j + j * n, i + j * n);
    let (hii, hjj, hij) = (at(h, ii), at(h, jj), at(h, ij));
    let (num, den) = (hjj - hii, two * hij);
    let (zeta, overflowed) = if Real::is_finite(num) && Real::is_finite(den) {
        zeta(num, den)
    } else if Real::is_finite(hii) && Real::is_finite(hjj) && Real::is_finite(hij) {
        // Finite entries whose difference or doubled off-diagonal overflows: the same ζ from the
        // operands halved exactly, ζ = (h_jj/2 − h_ii/2)/h_ij, which cannot overflow before the
        // division (|h_jj/2 − h_ii/2| ≤ the largest finite value). Halving is exact unless an
        // entry is subnormal, and then its rounding (below 2⁻¹⁰⁷⁵) is far below the rounding of
        // the difference, at least one of whose operands is above 2¹⁰²¹. Taking the
        // `(num/den, false)` branch here instead would give ζ = 0 (t = 1) or ζ = ±∞ (t = 0)
        // and a wrong rotation reported as `Converged`.
        let half = 0.5;
        zeta(hjj.scale(half) - hii.scale(half), hij)
    } else {
        // A non-finite entry from an earlier rotation of this sweep: it stays in H (or turns
        // into NaN) and the check at the end of the sweep reports `Overflow`.
        (num / den, false)
    };
    let switch = T::from_f64(f64::from_bits(ZETA_SWITCH_BITS));
    let t = if overflowed {
        // The true quotient of two finite operands overflows: ζ = ±∞, so t = 1/(2ζ) = 0
        // (ADR-0011, G1). An overflow of an intermediate of the division alone (a tiny `den` in
        // double-double) is not taken for this: `zeta` rescales and divides again first.
        T::ZERO
    } else if Real::abs(zeta) <= switch {
        // sign(0) = +1; ζ² ≤ 2¹⁰⁰⁰ cannot overflow.
        let sign = if zeta < T::ZERO { -one } else { one };
        let root = Real::sqrt(one + zeta * zeta);
        sign / (Real::abs(zeta) + root)
    } else {
        // |ζ| > 2⁵⁰⁰ (or a NaN ζ from non-finite operands, caught at the end of the sweep).
        one / (two * zeta)
    };
    let c = one / Real::sqrt(one + t * t);
    let s = c * t;
    let th = t * hij;
    put(h, ii, at(h, ii) - th);
    put(h, jj, at(h, jj) + th);
    put(h, ij, T::ZERO);
    for k in 0..n {
        if k == i || k == j {
            continue;
        }
        let (ik, jk) = (upper(i, k, n), upper(j, k, n));
        let (hik, hjk) = (at(h, ik), at(h, jk));
        put(h, ik, c * hik - s * hjk);
        put(h, jk, s * hik + c * hjk);
    }
    if let Some(v) = v {
        for k in 0..n {
            let (ki, kj) = (k + i * n, k + j * n);
            let (vki, vkj) = (at(v, ki), at(v, kj));
            put(v, ki, c * vki - s * vkj);
            put(v, kj, s * vki + c * vkj);
        }
    }
}

/// Sort `values[..n]` ascending by `total_cmp`, stable (insertion sort by adjacent swaps, so equal
/// values keep their original order), swapping the columns of `v` alike.
fn sort_ascending<T: Real>(values: &mut [T], n: usize, mut v: Option<&mut [T]>) {
    for k in 1..n {
        let mut p = k;
        while p > 0 && at(values, p - 1).total_cmp(&at(values, p)) == Ordering::Greater {
            values.swap(p - 1, p);
            if let Some(v) = v.as_deref_mut() {
                for r in 0..n {
                    v.swap(r + (p - 1) * n, r + p * n);
                }
            }
            p -= 1;
        }
    }
}

/// Eigenvalues (ascending) and optionally eigenvectors of a real symmetric matrix of order
/// `n ≤ `[`MAX_EIGEN_ORDER`] by cyclic Jacobi (ADR-0011, G1; NUM-025).
///
/// `a` is a column-major `n × n` symmetric matrix of which only the upper triangle (entries
/// `a[i + j·n]`, `i ≤ j`) is read; the upper triangle is overwritten by the final iterate (its
/// diagonal the unsorted eigenvalues), the strict lower triangle is neither read nor written.
/// `values` receives the `n` eigenvalues in ascending order; `vectors`, when given, receives the
/// orthonormal eigenvectors as the columns of a column-major `n × n` matrix, column `k` belonging
/// to `values[k]`. Nothing allocates and nothing panics.
///
/// **Algorithm** (ADR-0011, G1; Demmel & Veselić 1992, Algorithm 3.1, after Rutishauser 1966):
/// sweeps over the pairs `(i, j)`, `i < j`, by rows, `(0,1), (0,2), …, (0,n−1), (1,2), …`. A pair
/// is skipped when `h_ij = 0` or `|h_ij| ≤ fl(fl(tol·√|h_ii|)·√|h_jj|)`, `tol = T::EPSILON`;
/// otherwise `ζ = (h_jj − h_ii)/(2h_ij)`, `t = sign(ζ)/(|ζ| + √(1 + ζ²))` (`sign(0) = +1`) when
/// `|ζ| ≤ 2⁵⁰⁰` and `t = 1/(2ζ)` above, `t = 0` when the true quotient `ζ` of two finite
/// operands overflows (a non-finite quotient with `|2h_ij| < 2⁻⁵⁰⁰`, where the double-double
/// reciprocal of the denominator overflows whatever `ζ`, is first recomputed from both operands
/// scaled by `2⁶⁰⁰`, so an intermediate overflow never passes for `ζ = ±∞`; should the scaled
/// numerator overflow, `|ζ| > 2⁹²⁴` and `t = 0` replaces `|t| < 2⁻⁹²⁵`; a quotient with
/// `|2h_ij| > 2⁵⁰⁰` is computed from both operands scaled by `2⁻⁶⁰⁰`; and when the finite entries
/// give an `h_jj − h_ii` or a `2h_ij` that overflows, `ζ` is computed as
/// `(h_jj/2 − h_ii/2)/h_ij`, the same quotient from exactly halved operands, so that neither
/// intermediate overflow is taken for `ζ = 0` or `ζ = ±∞`), `c = 1/√(1 + t²)`,
/// `s = c·t`, `h_ii ← h_ii − t·h_ij`, `h_jj ← h_jj + t·h_ij`, `h_ij ← 0`, and for every other `k`
/// `h_ik ← c·h_ik − s·h_jk`, `h_jk ← s·h_ik + c·h_jk` (and the same on the columns `i`, `j` of
/// the eigenvector matrix). Only basic operations and `√` are used (no `hypot`). The run converges
/// after a sweep that skips every pair (`n = 1`: no sweep), and stops with
/// [`EigenStatus::SweepLimit`] after `max_sweeps` sweeps (default [`DEFAULT_MAX_SWEEPS`]). The
/// eigenvalues are the diagonal sorted by `total_cmp`, stable on the original index, the
/// eigenvector columns permuted alike.
///
/// **Statuses.** Checked before any work, in this order, each leaving every slice untouched:
/// [`EigenStatus::InvalidInput`] (`n = 0`), [`EigenStatus::DimensionTooLarge`] (`n > 64`),
/// [`EigenStatus::InvalidInput`] (`a.len() < n²`, `values.len() < n`, or `vectors` shorter than
/// `n²`), [`EigenStatus::NonFiniteInput`] (a NaN or `±∞` in the upper triangle). After every sweep
/// the upper triangle and the eigenvectors are checked: a non-finite entry stops the run with
/// [`EigenStatus::Overflow`], `values` and `vectors` then filled with NaN and the off-diagonal
/// measure NaN. A final scan guarantees that a [`EigenStatus::Converged`] result carries finite
/// values, vectors and off-diagonal measure. [`EigenResult::off_measure`] is
/// `max |h_ij|/(√|h_ii|·√|h_jj|)` over the nonzero off-diagonal entries of the final iterate
/// (`+∞` for one with a zero diagonal, possible only after [`EigenStatus::SweepLimit`]).
///
/// **Stated bounds** (ADR-0011, G1), with `u = 2⁻⁵³` (f64) or `u = 10·2⁻¹⁰⁶` (double-double),
/// `M` the rotations and `S` the sweeps reported, barring underflow and overflow:
/// * positive definite `H` (proved to first order, Demmel & Veselić 1992, Thm 3.2 and Cor. 3.4):
///   `|λ_j − λ̂_j|/λ_j ≤ (u·M·(182·√(2n − 4) + 104) + n·tol)·max_m κ(A_m)`, `A_m` the iterates
///   scaled to unit diagonal; the registered rows use `8·κ(A_0)` for the maximum (an empirical
///   factor), and the eigenvectors satisfy Demmel & Veselić's Thm 3.11 likewise;
/// * any symmetric `H` (engineering targets, not proofs): `max_j |λ̂_j − λ_j| ≤ S·n·u·‖H‖₂`,
///   `‖V̂ᵀV̂ − I‖₂ ≤ S·n·u`, `‖HV̂ − V̂Λ̂‖₂ ≤ S·n·u·‖H‖₂`.
///
/// **Near the overflow threshold** (ADR-0011, Overflow). Finite entries whose rotated values are
/// beyond the range give [`EigenStatus::Overflow`], never a [`EigenStatus::Converged`] result with
/// wrong eigenvalues; finite entries whose eigenvalues are representable, but whose `h_jj − h_ii`
/// or `2h_ij` overflows, are rotated with the true `ζ`. *Known limitation (double-double):* the
/// backend's stated bounds hold only for entries in `[2⁻⁴⁰⁰, 2⁴⁰⁰]`; above that its error-free
/// transformations form intermediates (products of the high words, sums such as `s − b` in
/// 2Sum) that can overflow, to NaN, while the same f64 run stays finite, so for entries within a
/// small factor of the overflow threshold the double-double run may report
/// [`EigenStatus::Overflow`] where the f64 run converges. It is never a wrong `Converged`: that
/// rests on the halved and rescaled `ζ` operands (ADR-0011, G1), not on the final scan, which
/// checks finiteness only. Two such cases are handled and converge in both backends:
/// `[−1.7e308, 1e300, 1.7e308]` (upper triangle; `h_jj − h_ii` overflows, and the double-double
/// division of the overflowed difference gave NaN) by the halved operands above, and diagonal
/// entries of magnitude equal to the largest finite value (the root product `√|h_ii|·√|h_jj|` of
/// the off-diagonal measure overflows) by dividing by the two roots in turn. Conversely, an
/// eigenvalue within a rounding of the threshold may be `Overflow` in f64 and finite in
/// double-double.
///
/// The pre-registered rows are the EIG rows of `tests/vectors/least-squares.toml`.
///
/// ```
/// use ferro_fidelity_lsq::{EigenOptions, EigenStatus, symmetric_eigen};
///
/// // H = [[2, 1], [1, 2]] (column-major; the strict lower triangle is not read).
/// let mut a = [2.0, f64::NAN, 1.0, 2.0];
/// let mut values = [0.0; 2];
/// let mut vectors = [0.0; 4];
/// let res = symmetric_eigen(&mut a, 2, &mut values, Some(&mut vectors), &EigenOptions::default());
/// assert_eq!(res.status, EigenStatus::Converged);
/// assert_eq!((res.sweeps, res.rotations), (2, 1));
/// assert!((values[0] - 1.0).abs() < 4.0 * f64::EPSILON);
/// assert!((values[1] - 3.0).abs() < 4.0 * f64::EPSILON);
/// // The eigenvector of 1 is ±(1, −1)/√2.
/// assert!((vectors[0] + vectors[1]).abs() < 4.0 * f64::EPSILON);
/// ```
pub fn symmetric_eigen<T: Real>(
    a: &mut [T],
    n: usize,
    values: &mut [T],
    vectors: Option<&mut [T]>,
    o: &EigenOptions,
) -> EigenResult<T> {
    if n == 0 {
        return EigenResult::stopped(EigenStatus::InvalidInput);
    }
    if n > MAX_EIGEN_ORDER {
        return EigenResult::stopped(EigenStatus::DimensionTooLarge);
    }
    let nn = n * n;
    let short_vectors = vectors.as_deref().is_some_and(|v| v.len() < nn);
    let (Some(h), Some(values)) = (a.get_mut(..nn), values.get_mut(..n)) else {
        return EigenResult::stopped(EigenStatus::InvalidInput);
    };
    if short_vectors {
        return EigenResult::stopped(EigenStatus::InvalidInput);
    }
    if !all_finite(h, n, None) {
        return EigenResult::stopped(EigenStatus::NonFiniteInput);
    }
    let mut v = vectors.and_then(|v| v.get_mut(..nn));
    if let Some(v) = v.as_deref_mut() {
        v.fill(T::ZERO);
        for k in 0..n {
            put(v, k + k * n, T::ONE);
        }
    }

    let max_sweeps = o.max_sweeps.unwrap_or(DEFAULT_MAX_SWEEPS);
    let tol = T::EPSILON;
    let mut sweeps: u32 = 0;
    let mut rotations: u64 = 0;
    let mut converged = n <= 1;
    while !converged && sweeps < max_sweeps {
        sweeps += 1;
        let mut rotated = false;
        for i in 0..n - 1 {
            for j in i + 1..n {
                let hij = at(h, i + j * n);
                if hij == T::ZERO {
                    continue;
                }
                let lim = tol
                    * Real::sqrt(Real::abs(at(h, i + i * n)))
                    * Real::sqrt(Real::abs(at(h, j + j * n)));
                if Real::abs(hij) <= lim {
                    continue;
                }
                rotated = true;
                rotations += 1;
                rotate(h, n, i, j, v.as_deref_mut());
            }
        }
        if !all_finite(h, n, v.as_deref()) {
            return overflow(values, v, sweeps, rotations);
        }
        converged = !rotated;
    }

    let off = off_measure(h, n);
    for k in 0..n {
        put(values, k, at(h, k + k * n));
    }
    sort_ascending(values, n, v.as_deref_mut());
    if converged
        && !(Real::is_finite(off)
            && values.iter().all(|&x| Real::is_finite(x))
            && v.as_deref()
                .is_none_or(|v| v.iter().all(|&x| Real::is_finite(x))))
    {
        return overflow(values, v, sweeps, rotations);
    }
    EigenResult {
        status: if converged {
            EigenStatus::Converged
        } else {
            EigenStatus::SweepLimit
        },
        sweeps,
        rotations,
        off_measure: off,
    }
}

/// The [`EigenStatus::Overflow`] result: `values` and `v` filled with NaN.
fn overflow<T: Real>(
    values: &mut [T],
    v: Option<&mut [T]>,
    sweeps: u32,
    rotations: u64,
) -> EigenResult<T> {
    values.fill(nan());
    if let Some(v) = v {
        v.fill(nan());
    }
    EigenResult {
        status: EigenStatus::Overflow,
        sweeps,
        rotations,
        off_measure: nan(),
    }
}
