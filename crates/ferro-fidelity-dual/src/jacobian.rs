// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The chunked Jacobian helper of ADR-0013 (API-007).

use crate::Dual;
use ferro_fidelity_real::Real;

/// Why [`jacobian_chunked`] wrote nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum JacobianError {
    /// `N = 0` directions with `n > 0` inputs: no column can be seeded.
    NoDirections,
    /// `xd.len()` is not `x.len()`, or `jac.len()` is not `yd.len() · x.len()`.
    LengthMismatch,
}

impl core::fmt::Display for JacobianError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoDirections => f.write_str("no directions (N = 0) for a nonempty input"),
            Self::LengthMismatch => f.write_str("slice lengths do not match"),
        }
    }
}

/// The m × n Jacobian of `f: Rⁿ → Rᵐ` at `x`, by forward-mode duals with `N` directions per
/// evaluation: the inputs are seeded in chunks of `N` columns (`x_k` as
/// [`Dual::variable`]`(x_k, k − c)` for the chunk starting at column `c`, the others as constants)
/// and `f` is evaluated once per chunk, ⌈n/N⌉ evaluations in all (ADR-0013, API-007).
///
/// `f(xd, yd)` reads the `n` dual inputs and writes the `m` dual outputs; `xd` (length `n`) and
/// `yd` (length `m`) are the caller's work slices, so nothing is allocated. Each output is reset to
/// the constant 0 before every evaluation. On return `jac` (length `m·n`, row-major) holds
/// `jac[i·n + j] = ∂f_i/∂x_j`, and `xd`, `yd` hold the last chunk's duals. The values of `f` are
/// the value parts of `yd`, bit-identical to `f` on `R` (NUM-034).
///
/// # Errors
/// [`JacobianError::LengthMismatch`] if `xd.len() ≠ x.len()` or `jac.len() ≠ yd.len()·x.len()`;
/// [`JacobianError::NoDirections`] if `N = 0` and `x` is not empty. Nothing is written then.
pub fn jacobian_chunked<R: Real, const N: usize, F>(
    mut f: F,
    x: &[R],
    xd: &mut [Dual<R, N>],
    yd: &mut [Dual<R, N>],
    jac: &mut [R],
) -> Result<(), JacobianError>
where
    F: FnMut(&[Dual<R, N>], &mut [Dual<R, N>]),
{
    let n = x.len();
    let m = yd.len();
    if xd.len() != n || m.checked_mul(n) != Some(jac.len()) {
        return Err(JacobianError::LengthMismatch);
    }
    if n == 0 {
        return Ok(());
    }
    if N == 0 {
        return Err(JacobianError::NoDirections);
    }
    let mut c = 0;
    while c < n {
        for (k, (xk, dk)) in x.iter().zip(xd.iter_mut()).enumerate() {
            *dk = if k >= c && k - c < N {
                Dual::variable(*xk, k - c)
            } else {
                Dual::constant(*xk)
            };
        }
        for y in yd.iter_mut() {
            *y = Dual::constant(R::ZERO);
        }
        f(xd, yd);
        for (y, row) in yd.iter().zip(jac.chunks_mut(n)) {
            for (j, out) in row.iter_mut().enumerate().skip(c).take(N) {
                if let Some(&dj) = y.derivative().get(j - c) {
                    *out = dj;
                }
            }
        }
        c = c.saturating_add(N);
    }
    Ok(())
}
