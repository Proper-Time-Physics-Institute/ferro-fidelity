// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The high-precision oracle (layer L3 tooling, ADR-0014, ADR-0001): error measures of a computed
//! result against an exact value, each defined exactly with its edge cases (NUM-037), and sweeps
//! that run a function or a fixed-point kernel over an input set and report, never assert
//! (API-008).
//!
//! **The f64 and double-double measures** take the exact value as an [`astro_float::BigFloat`],
//! re-exported here as [`BigFloat`] at the workspace's exactly pinned version (`=0.9.6`, DEP-014).
//! The caller writes the exact reference in astro-float; [`exact_f64`] lifts a binary64 number
//! into it exactly. The difference `computed − exact` (and, for the u² measures, its ratio to the
//! exact value) is computed at [`PRECISION`] = 384 bits, which is exact whenever the result fits
//! in 384 bits and otherwise rounds it by at most a relative 2⁻³⁸⁴. The final conversion to
//! binary64 then rounds **once**, to nearest with ties to even (ADR-0014, B1), by this crate's own
//! [`to_f64_nearest_scaled`], with no second rounding inside it. That final rounding can
//! understate the true error by at most a relative 2⁻⁵³; the registered ulp and u² bounds have far
//! more slack. The existing test helpers
//! of the other crates truncate to 64 bits and then round, so a migrated measurement can move by
//! one binary64 ulp of the ratio near a midpoint (ADR-0014, B1).
//!
//! * [`ulps_binade`] (the default) is `|computed − exact| / 2^(e−53)` for the exact value's binade
//!   `[2^(e−1), 2^e)`, with an **unbounded** exponent. **It is not the IEEE spacing**: below
//!   2⁻¹⁰²² it reports more ulps than [`ulps_spacing`], and for `|exact| ≥ 2^1024` fewer.
//! * [`ulps_spacing`] divides by the IEEE spacing `2^max(e−53, −1074)` (`2^971` beyond the range).
//! * [`rel_u2`] is the relative error of a double-double result in units of u² = 2⁻¹⁰⁶.
//! * [`signed_ulps_binade`] and [`signed_rel_u2`] carry the sign of `computed − exact`.
//!
//! **Edge cases** (the same for every f64 and double-double measure): NaN in gives NaN; an exact
//! error of 0 gives 0; an exact value of 0 with a nonzero error gives +∞ (±∞ with the sign of
//! `computed − exact` for the signed variants); an infinite computed value (for [`rel_u2`]: a
//! non-finite word) against a finite exact value gives +∞ (signed: ±∞), also when the exact value
//! is beyond the binary64 range; a finite exact value beyond the binary64 range with a finite
//! computed value uses the formula. An infinite **exact** value has no binade and gives NaN (a
//! case ADR-0014 does not list; stated here). No measure panics.
//!
//! **The fixed-point measures** take the exact value as a [`Rational`]: [`lsb_error`] is
//! `|raw − exact·2^F|` exactly, [`signed_lsb_error`] is `raw − exact·2^F`, and [`lsb_error_f64`]
//! rounds [`lsb_error`] toward +∞, so a reported LSB error never understates (ADR-0014). The caller
//! passes the representable result it got (checked, saturated or wrapped); the oracle does not
//! judge overflow.
//!
//! **Sweeps** ([`sweep_f64`], [`sweep_dd`], [`sweep_fixed_unary`], [`sweep_fixed_binary`]) return
//! a [`Report`] (largest measure, the input that produced it, the input count, the NaN count), one
//! per rounding mode for fixed point. Fixed-point sweeps are exhaustive for unary kernels on
//! formats of up to 16 bits and binary kernels on formats of up to 8 bits; otherwise the caller
//! gives a grid or asks for [`SplitMix64`] draws. Every report is deterministic: the same inputs
//! give the same report, bit for bit, on every target (NUM-039).
//!
//! **Exact rational arithmetic.** [`Rational`] is built on a copy of the 320-bit integer reference
//! of ferro-fidelity-fixed's tests (ADR-0014, D1): copied, not moved, because an L0 crate may not
//! depend on L3 (DEP-005).
//!
//! ```
//! use ferro_fidelity_oracle::{exact_f64, ulps_binade, ulps_spacing};
//!
//! let one = exact_f64(1.0);
//! assert_eq!(ulps_binade(1.0 + f64::EPSILON, &one), 1.0);
//! // Below 2^-1022 the binade measure divides by less than the subnormal spacing.
//! let tiny = exact_f64(f64::from_bits(2));
//! assert_eq!(ulps_spacing(f64::from_bits(3), &tiny), 1.0);
//! assert_eq!(ulps_binade(f64::from_bits(3), &tiny), 2.0_f64.powi(51));
//! ```
//!
//! # Fixed point is not `Real`
//!
//! ADR-0007's Confirmation: neither fixed-point type satisfies a `Real` bound (API-008). These two
//! doctests must fail to compile, with E0277 (checked by nightly rustdoc; on stable any compile
//! error passes).
//!
//! ```compile_fail,E0277
//! fn needs_real<R: ferro_fidelity_real::Real>() {}
//! needs_real::<ferro_fidelity_fixed::Fixed<1, 15>>();
//! ```
//!
//! ```compile_fail,E0277
//! fn needs_real<R: ferro_fidelity_real::Real>() {}
//! needs_real::<ferro_fidelity_fixed::UFixed<0, 16>>();
//! ```

mod convert;
#[allow(
    missing_docs,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::module_name_repetitions,
    clippy::manual_assert,
    clippy::panic,
    reason = "a byte-for-byte copy of ferro-fidelity-fixed's test reference (ADR-0014, D1); private"
)]
mod exact;
mod measures;
mod rational;
mod sweep;

pub use astro_float::BigFloat;
pub use convert::{exact_f64, to_f64_nearest, to_f64_nearest_scaled};
pub use measures::{
    lsb_error, lsb_error_f64, rel_u2, signed_lsb_error, signed_rel_u2, signed_ulps_binade,
    ulps_binade, ulps_spacing,
};
pub use rational::Rational;
pub use sweep::{
    BINARY_EXHAUSTIVE_MAX_WIDTH, F64Measure, FixedInputs, Report, SplitMix64, SweepError,
    UNARY_EXHAUSTIVE_MAX_WIDTH, draws_f64, sweep_dd, sweep_f64, sweep_fixed_binary,
    sweep_fixed_unary,
};

/// The working precision of the f64 and double-double measures, in bits (ADR-0014): the exact
/// difference and ratio are computed at this precision before the final rounding to binary64.
pub const PRECISION: usize = 384;
