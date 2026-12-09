// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Triangular substitutions with an upper triangular factor and the Hager–Higham estimate of
//! `‖M⁻¹‖₁` (ADR-0011, D1; NUM-022, NUM-024).
//!
//! Every routine runs its sums in increasing index order with the operations written in
//! ADR-0011, so that the results are a function of the inputs only (NUM-026). The callers pass
//! slices whose lengths they have checked; an index outside a slice (unreachable) reads NaN and
//! writes nothing, so it could never produce a result that looks normal (the callers' finiteness
//! checks then report it).

use ferro_fidelity_real::Real;

/// The iteration cap of the estimator's main loop (ADR-0011, D1: "at most 5 times").
pub const ESTIMATOR_MAX_ITERATIONS: u32 = 5;

/// NaN of the backend.
pub(crate) fn nan<T: Real>() -> T {
    T::from_f64(f64::NAN)
}

/// `s[i]`, or NaN when `i` is outside `s` (unreachable for checked lengths).
pub(crate) fn at<T: Real>(s: &[T], i: usize) -> T {
    s.get(i).copied().unwrap_or_else(nan)
}

/// `s[i] = v`; nothing when `i` is outside `s` (unreachable for checked lengths).
pub(crate) fn put<T: Real>(s: &mut [T], i: usize, v: T) {
    if let Some(e) = s.get_mut(i) {
        *e = v;
    }
}

/// `k` as a value of `T`: exact for every `k < 2⁵³` in every backend (the two 32-bit halves are
/// exact, and so is their combination below 2⁵³).
pub(crate) fn real_from_usize<T: Real>(k: usize) -> T {
    let k = u64::try_from(k).unwrap_or(u64::MAX);
    let lo = u32::try_from(k & 0xffff_ffff).unwrap_or(u32::MAX);
    let hi = u32::try_from(k >> 32).unwrap_or(u32::MAX);
    let two32 = T::from_f64(4_294_967_296.0);
    T::from_f64(f64::from(hi)) * two32 + T::from_f64(f64::from(lo))
}

/// Solve `Rᵀx = c` in place (`x` holds `c` on entry), `R` the leading `n × n` upper triangle of
/// the column-major slice `r` with leading dimension `ld ≥ n` (entry `(i, j)` at `r[i + j·ld]`):
/// `s = c_i`, then `s ← fl(s − fl(r_pi·x_p))` for `p = 0, …, i − 1`, then `x_i = fl(s/r_ii)`.
pub(crate) fn forward_substitute_transpose<T: Real>(r: &[T], ld: usize, n: usize, x: &mut [T]) {
    for i in 0..n {
        let mut s = at(x, i);
        for p in 0..i {
            s -= at(r, p + i * ld) * at(x, p);
        }
        put(x, i, s / at(r, i + i * ld));
    }
}

/// Solve `Rx = c` in place (`x` holds `c` on entry), `R` as in [`forward_substitute_transpose`]:
/// row `i` from the last: `s = c_i`, then `s ← fl(s − fl(r_ij·x_j))` for `j = i + 1, …, n − 1`,
/// then `x_i = fl(s/r_ii)` (ADR-0011, back substitution).
pub(crate) fn back_substitute<T: Real>(r: &[T], ld: usize, n: usize, x: &mut [T]) {
    for i in (0..n).rev() {
        let mut s = at(x, i);
        for j in i + 1..n {
            s -= at(r, i + j * ld) * at(x, j);
        }
        put(x, i, s / at(r, i + i * ld));
    }
}

/// `‖v‖₁ = |v_0| + |v_1| + …`, summed in increasing index.
pub(crate) fn norm1<T: Real>(v: &[T]) -> T {
    let mut s = T::ZERO;
    for (i, &t) in v.iter().enumerate() {
        s = if i == 0 {
            Real::abs(t)
        } else {
            s + Real::abs(t)
        };
    }
    s
}

/// `sign(v)` with `sign(0) = +1` (and `+1` for NaN): `−1` exactly when `v < 0`.
fn sign<T: Real>(v: T) -> T {
    if v < T::ZERO { -T::ONE } else { T::ONE }
}

/// Component `i` of the estimator's current vector `x`: `1/k` for the starting vector, `e_j`
/// afterwards.
fn x_component<T: Real>(unit: Option<usize>, inv_k: T, i: usize) -> T {
    match unit {
        None => inv_k,
        Some(j) if i == j => T::ONE,
        Some(_) => T::ZERO,
    }
}

/// The Hager–Higham estimate of `‖M⁻¹‖₁` and the main-loop iterations used.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Estimate<T> {
    /// The estimate `est` (a lower estimate of `‖M⁻¹‖₁` in exact arithmetic).
    pub(crate) value: T,
    /// Iterations of the main loop, 1 to [`ESTIMATOR_MAX_ITERATIONS`].
    pub(crate) iterations: u32,
}

/// Hager's estimate of `‖M⁻¹‖₁` for a `k × k` matrix `M` in Higham's form (Hager 1984; Higham
/// 1988; ADR-0011, D1), given `solve` (`v ← M⁻¹v` in place) and `solve_t` (`v ← M⁻ᵀv`), with
/// `work` of at least `2k` reals and `k ≥ 1`:
///
/// `x = (1/k, …, 1/k)`; at most 5 times: `y = M⁻¹x`, `ξ = sign(y)` (`sign(0) = +1`),
/// `est = ‖y‖₁`; stop if `ξ` repeats the previous `ξ`; else `z = M⁻ᵀξ`; stop if `‖z‖∞ ≤ zᵀx`;
/// else `x = e_j`, `j` the first index of the largest `|z_j|`. Then Higham's alternative vector
/// `x_i = (−1)^i (1 + i/(k − 1))` (0-based `i`; `x = (1)` for `k = 1`),
/// `est₂ = 2‖M⁻¹x‖₁/(3k)`, and `est = est₂` if `est₂ > est`. `zᵀx` is the sum
/// `z_0 x_0 + z_1 x_1 + …` in increasing index, as written. ADR-0011 computes `z` before the
/// repeat test; `z` is not used when `ξ` repeats, so it is not computed then (the result is the
/// same).
pub(crate) fn hager_higham<T: Real>(
    k: usize,
    work: &mut [T],
    mut solve: impl FnMut(&mut [T]),
    mut solve_t: impl FnMut(&mut [T]),
) -> Estimate<T> {
    let Some((prev, rest)) = work.split_at_mut_checked(k) else {
        return Estimate {
            value: nan(),
            iterations: 0,
        };
    };
    let Some(w) = rest.get_mut(..k) else {
        return Estimate {
            value: nan(),
            iterations: 0,
        };
    };
    let inv_k = T::ONE / real_from_usize::<T>(k);
    let mut unit: Option<usize> = None;
    let mut est = T::ZERO;
    let mut iterations = 0;
    while iterations < ESTIMATOR_MAX_ITERATIONS {
        iterations += 1;
        for (i, v) in w.iter_mut().enumerate() {
            *v = x_component(unit, inv_k, i);
        }
        solve(w);
        est = norm1(w);
        for v in w.iter_mut() {
            *v = sign(*v);
        }
        if iterations > 1 && prev.iter().zip(w.iter()).all(|(p, x)| p == x) {
            break;
        }
        for (p, &x) in prev.iter_mut().zip(w.iter()) {
            *p = x;
        }
        solve_t(w);
        // ‖z‖∞, the first index attaining it, and zᵀx.
        let mut z_inf = T::ZERO;
        let mut arg = 0;
        let mut ztx = T::ZERO;
        for (i, &z) in w.iter().enumerate() {
            let a = Real::abs(z);
            if i == 0 || a > z_inf {
                z_inf = a;
                arg = i;
            }
            let p = z * x_component(unit, inv_k, i);
            ztx = if i == 0 { p } else { ztx + p };
        }
        if z_inf <= ztx {
            break;
        }
        unit = Some(arg);
    }
    // Higham's alternative vector.
    if k == 1 {
        put(w, 0, T::ONE);
    } else {
        let km1 = real_from_usize::<T>(k - 1);
        for (i, v) in w.iter_mut().enumerate() {
            let t = T::ONE + real_from_usize::<T>(i) / km1;
            *v = if i & 1 == 0 { t } else { -t };
        }
    }
    solve(w);
    let est2 = (T::TWO * norm1(w)) / real_from_usize::<T>(k.saturating_mul(3));
    if est2 > est {
        est = est2;
    }
    Estimate {
        value: est,
        iterations,
    }
}
