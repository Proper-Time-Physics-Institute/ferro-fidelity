// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Quadrature over [`Real`] (layer L2, ADR-0010, DEP-010).
//!
//! Definite integrals `∫_a^b f(x) dx` of a real function of one real variable, in `f64` and
//! double-double (f128 builds, without stated bounds), with ends finite or infinite.
//!
//! This release (ROADMAP sub-steps 6.2 to 6.4) holds the shared types, the fixed rules, the
//! adaptive Gauss–Kronrod driver and tanh–sinh:
//!
//! * **Gauss–Legendre nodes at run time** ([`gauss_legendre_nodes`]): Newton's method on `P_n` in
//!   `T` with the three-term recurrence and the starting values of Bailey, Jeyabalan & Li 2005,
//!   Section 3, for any `n`, into caller buffers, with a [`NodeReport`] that names any node whose
//!   iteration did not meet its stopping test. Engineering targets for `n ≤ 128`: nodes within
//!   `2·EPSILON` (f64) and `4·EPSILON` (double-double), weights within `(n²/4 + 16)·EPSILON` and
//!   `(n²/2 + 16)·EPSILON` relative (NUM-016).
//! * **The fixed Gauss–Legendre rule** ([`gauss_legendre_rule`]), which returns a [`RuleSum`]:
//!   a single rule application has no error estimate.
//! * **The Gauss–Kronrod pairs** G7K15 to G30K61 ([`KronrodPair`]) as committed double-word
//!   tables, each entry the normalised double word nearest to a 45-digit reference
//!   ([`KronrodPair::table`]; NUM-016), and one application of a pair ([`gauss_kronrod_rule`]).
//! * **The globally adaptive Gauss–Kronrod driver** ([`integrate`], [`integrate_with_workspace`];
//!   NUM-017, NUM-019): bisection of the segment with the largest estimate `|K − G| + ρ`, the
//!   segments in a max-heap inside a caller-supplied slice of [`Segment`]s (or an internal array of
//!   256), stored as offsets from the nearer end; infinite ends by `x = a + (1 − s)/s`.
//! * **Tanh–sinh with level refinement** ([`tanh_sinh`]; NUM-018, NUM-019): nodes
//!   `x = tanh((π/2) sinh t)`, `t = k·2⁻ᵐ`, computed at run time from `exp` with the complement
//!   `1 − |x| = 2q/(1 + q)` (never `1 − x` by subtraction), levels nested (odd `k` only above
//!   level 0), the conservative estimate `|S_m − S_(m−1)|` + the outermost terms + a rounding
//!   floor, convergence from level 3, maximum level 8 (f64) or 10 (double-double).
//!
//! **Which integrator.** For integrands singular or non-smooth at an end (inverse-square-root
//! or logarithmic singularities, infinite derivatives) and for rays, use [`tanh_sinh`], with the
//! point closure [`WithDistances`] when the singular end is not 0: it reaches full precision with
//! tens to hundreds of evaluations. For smooth integrands on finite intervals and for interior
//! peaks, kinks or jumps, use [`integrate`]: tanh–sinh is not adaptive in `x` and reports
//! [`Termination::LevelLimit`] on interior difficulties (or split the interval at them).
//! * **The result and option types** of every integrator: [`QuadResult`] with its
//!   `#[non_exhaustive]` [`Termination`], [`Options`] and [`Tolerance`] with the floors
//!   `abs′ = max(abs, 2⁻¹⁰²²)`, `rel′ = max(rel, 4·EPSILON)` and `τ = abs′ + rel′·|Î|`
//!   (API-004, NUM-019).
//! * **Two closure kinds** ([`Integrand`]): a plain closure `FnMut(T) -> T`, and a point closure
//!   ([`WithDistances`]) that receives a [`Point`]: the abscissa with its distances to both ends,
//!   computed without cancellation, for integrands singular at a non-zero end.
//!
//! **Input rules** (API-004): `a > b` integrates over `[b, a]` and negates the value bitwise, from
//! the same evaluation points; `a == b` gives `+0` without evaluating `f`; a NaN end gives NaN
//! without evaluating `f`; `f` is never evaluated at a finite end in distance terms (both
//! distances are positive) nor at an infinite abscissa. A plain closure only sees abscissae
//! distinct from the ends, so nodes within half an ulp of a finite end are not used: near a large
//! finite end (a ray `[10¹⁴, ∞)` in f64, or an interval a few ulps wide) a plain closure gets
//! [`Termination::IntervalResolution`] instead of a result, and the point closure
//! [`WithDistances`] is the remedy (its abscissa may round to the end; its distances stay
//! positive and exact).
//!
//! **Determinism** (NUM-020): the reproducibility rules of NUM-006 (round to nearest, no fused
//! operation that is not written, a fixed order of operations and of evaluation points), so the
//! same inputs and a deterministic `f` give the same evaluation points and bit-identical results on
//! every target.
//!
//! The crate is `no_std` without `alloc`, with the same `std` and `libm` features as
//! `ferro-fidelity-real`, neither of which changes a result, and builds for wasm32 (DEP-010).
//!
//! ```
//! use ferro_fidelity_quad::{DoubleDouble, Real, gauss_legendre_nodes, gauss_legendre_rule};
//!
//! // ∫_0^1 eᵗ dt = e − 1 with the 20-point rule in double-double.
//! let mut x = [DoubleDouble::ZERO; 20];
//! let mut w = [DoubleDouble::ZERO; 20];
//! let report = gauss_legendre_nodes(20, &mut x, &mut w);
//! assert!(report.converged());
//! let s = gauss_legendre_rule(
//!     |t: DoubleDouble| Real::exp(t),
//!     DoubleDouble::ZERO,
//!     DoubleDouble::ONE,
//!     &x,
//!     &w,
//! );
//! assert_eq!(s.evaluations, 20);
//! let exact = Real::exp(DoubleDouble::ONE) - DoubleDouble::ONE;
//! assert!(Real::abs(s.value - exact) < Real::scale(DoubleDouble::EPSILON, 64.0));
//! ```

#![no_std]

// No `extern crate std`: nothing in this crate needs the standard library, and the `std` feature
// only forwards to `ferro-fidelity-real/std`, changing no result. As in ferro-fidelity-roots,
// `tests/num006_num020_source_scan.rs` enforces that every rounding method is called with path
// syntax (`Real::cos(x)`), which always means the trait method, never an inherent `f64` method
// (NUM-006, NUM-020).

mod adaptive;
mod kronrod;
// Generated by `tools/vectors_gen rust-kronrod` and checked byte for byte (`--check`); its
// provenance header is not edited to satisfy a lint.
#[allow(
    clippy::doc_markdown,
    reason = "generated file: the provenance header names a hash field verbatim"
)]
mod kronrod_tables;
mod legendre;
mod tanh_sinh;
mod types;

pub use adaptive::{
    DEFAULT_CAPACITY, RESOLUTION_FACTOR, RESOLUTION_FLOOR, Segment, SegmentOrigin,
    default_max_evals, gauss_kronrod_rule, integrate, integrate_with_workspace,
};
pub use ferro_fidelity_real::{DoubleDouble, Real};
pub use kronrod::{KronrodPair, KronrodTable};
pub use legendre::{
    MAX_NEWTON_STEPS, MAX_ORDER, NEWTON_STOP_EPSILONS, NEWTON_STOP_SCALE, NodeReport, NodeStatus,
    gauss_legendre_nodes, gauss_legendre_rule,
};
pub use tanh_sinh::{
    TS_MAX_COUNTED_LEVEL, TS_MIN_CONVERGENCE_LEVEL, TS_ROUNDING_EPSILONS, tanh_sinh,
    tanh_sinh_node_count,
};
pub use types::{
    ABS_TOL_FLOOR, Integrand, Options, Point, QuadResult, REL_TOL_FLOOR_EPSILONS, RuleSum, TOL_MAX,
    Termination, Tolerance, WithDistances,
};
