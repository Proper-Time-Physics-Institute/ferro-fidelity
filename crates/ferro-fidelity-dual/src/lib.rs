// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The dual-number [`Real`] backend of ADR-0013 (layer L0): [`Dual<R, N>`](Dual), a value of a base
//! backend `R` (`f64`, [`DoubleDouble`]) with `N` first-order derivative components, so that any
//! `Real`-generic code evaluated on duals computes its values and their directional derivatives
//! (forward-mode automatic differentiation, first order: x + Σⱼ dⱼ εⱼ with εᵢεⱼ = 0).
//!
//! **Values are bit-identical to the base backend** (NUM-034). Every operation computes its value
//! part by exactly the same operation of `R` on the value parts, with no fusion or reordering, and
//! derivative computations never feed back into values. An expression evaluated on `Dual<R, N>`
//! therefore has the value part the same expression has on `R`, for every `N`, every target and
//! both feature sets (signed zeros and infinities included; where `R` gives NaN the value part is
//! NaN, its payload and sign bit not claimed).
//!
//! **Derivative rules** (NUM-035). For a unary f the rule is d(f(x)) = f′(x)·dx with f′ evaluated
//! by `R`'s own functions at the value, reusing the computed f(x) where the rule allows; binary
//! operations use the product and quotient rules. The formulas are ADR-0013's, with the formulas it
//! left open fixed by its amendment of 2026-12-20 (finding 3), for example d(atan2(y, x)) =
//! ((x/h)·dy − (y/h)·dx)/h with h = hypot(x, y), d(powf(x, y)) = (y·(xʸ/x))·dx + (ln(x)·xʸ)·dy with
//! the computed xʸ reused, and d(tan x) = (1 + t²)·dx with t = tan(x) reused. Each operation's
//! documentation in [`Real`] for `Dual` follows these rules; the list is in the crate's README.
//!
//! **Zero-direction terms are skipped.** A rule is a sum of terms, each a coefficient times one
//! direction component of one argument. For each component j, a term whose direction component is
//! exactly zero (+0 or −0) contributes exactly 0 and its coefficient is not formed, so a
//! coefficient that is ±∞ or NaN at the value cannot turn 0 into NaN; a component all of whose terms
//! are skipped is +0. For example √x at +0 with dx = 0 gives 0, and powf(−2, 3) with dx = 1, dy = 0
//! gives 12 (the ln(x) term is skipped).
//!
//! **Stated accuracy.** For an input whose derivative parts are exact, each derivative component j
//! of a result satisfies |computed − exact| ≤ `k_FN`·u·Σᵢ wᵢⱼ, with wᵢⱼ the magnitude of the rule's
//! i-th exact term (or c·|dᵢⱼ| where the coefficient comes from a base function with an absolute
//! bound of scale c), u = 2⁻⁵³ in f64 and u² = 2⁻¹⁰⁶ in double-double, and `k_FN` registered per rule
//! and backend in `tests/vectors/dual.toml` (rows `DUAL-<B>-<FN>-DERIV-NORM-ERR`) on the base
//! function's stated domain of ADR-0008 (narrower for atan, tanh, the double-double asinh and the
//! double-double tan, as each row states). **Outside those domains a derivative has no stated
//! bound.** Errors of compositions accumulate like the values' and are not bounded by the rules;
//! the registered composition rows measure them on four test functions.
//!
//! **Non-differentiable points** (D1, after zero-direction terms are skipped): `abs` at ±0 gives
//! dx; `max`/`min` take the derivatives of the selected argument, of `self` on a tie (including +0
//! against −0) and of the argument `R` returns when one value is NaN; `floor` and `round` give 0;
//! `rem_euclid(x, y)` gives dx − n·dy with n the integer quotient of the value; `sqrt` at ±0 gives
//! ±∞ with the sign of dx (−0 treated as +0); `hypot(0, 0)` and `atan2(0, 0)` give 0; `asin`,
//! `acos` at ±1, `acosh` at 1, `atanh` at ±1 and the logarithms at their poles give ±∞ by the
//! formula; `powi(x, 0)` and `powf(x, 0)` have a zero dx-term; `powf(0, y)` follows the formula's
//! limits along x, has a zero dy-term for y > 0 and follows the formula for y ≤ 0; `powf(x, y)`
//! with x < 0 and dy ≠ 0 gives NaN; NaN and ∞ values follow IEEE arithmetic of the rule. Each is a
//! registered behaviour row (`DUAL-CONV-*`, API-007).
//!
//! **What leaves `Real` sees the value only** (ADR-0013 C1, ADR-0002 as amended): `to_f64` and
//! `to_parts` return the value part's conversion and drop the derivatives; `==`, `<`, `total_cmp`,
//! `is_finite` and `is_nan` compare value parts only (two duals with equal values are equal
//! whatever their derivatives, so an iteration that stops on equal iterates stops on the value
//! alone); constants and `from_f64`, `from_parts`, `from_i32` have zero derivatives. Generic code
//! that branches on comparisons differentiates the branch taken; code that passes a value through
//! `to_f64` and back loses its derivative on that path (intended for step-size controllers, wrong
//! for anything to be differentiated). Central differences (the registered smoke check) expose a
//! dropped derivative.
//!
//! A Jacobian with more columns than `N` is computed in chunks by [`jacobian_chunked`], with no
//! allocation:
//!
//! ```
//! use ferro_fidelity_dual::{Dual, Real, jacobian_chunked};
//!
//! /// Generic code written once against `Real`: (x·y, sin x + y).
//! fn f<R: Real>(x: &[R], out: &mut [R]) {
//!     out[0] = x[0] * x[1];
//!     out[1] = x[0].sin() + x[1];
//! }
//! let x = [0.5_f64, 2.0];
//! let mut xd = [Dual::<f64, 1>::default(); 2];
//! let mut yd = [Dual::<f64, 1>::default(); 2];
//! let mut jac = [0.0; 4]; // row-major: jac[i·n + j] = ∂f_i/∂x_j
//! jacobian_chunked(|a: &[Dual<f64, 1>], b: &mut [Dual<f64, 1>]| f(a, b), &x, &mut xd, &mut yd, &mut jac)
//!     .unwrap();
//! assert_eq!(jac, [2.0, 0.5, Real::cos(0.5_f64), 1.0]);
//! ```
//!
//! The crate is `no_std` without `alloc`, with the `std` (default) and `libm` features of
//! `ferro-fidelity-real` forwarded and changing no result; it builds for wasm32 (DEP-013). No
//! `unsafe`, no `unwrap` in library code, no panics on input (API-007).

#![no_std]

mod dual;
mod jacobian;

pub use dual::{Dual, LN_2_PARTS, LN_10_PARTS};
pub use ferro_fidelity_real::{DoubleDouble, Real};
pub use jacobian::{JacobianError, jacobian_chunked};
