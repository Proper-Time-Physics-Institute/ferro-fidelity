// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Generic ODE solvers over [`Real`] (layer L2, ADR-0012, DEP-015).
//!
//! Explicit initial-value problems `y′ = f(t, y)`, `y ∈ ℝⁿ`, forward or backward in `t`, in
//! `f64` and double-double (f128 builds, without stated bounds), with the embedded Runge–Kutta
//! pairs of Dormand and Prince.
//!
//! This release (ROADMAP sub-steps 10.3 to 10.5) holds:
//!
//! * **DOPRI5** (Dormand & Prince 1980; 5(4), 7 stages, first same as last) and **DOP853**
//!   (Prince & Dormand 1981; HNW I §II.10; order 8 with the 8(5,3) error estimate), one generic
//!   implementation per method ([`integrate`]; NUM-030).
//! * **The error norm and controller** of ADR-0012 (B1): the scaled RMS norm with scalar or
//!   per-component tolerances ([`Tolerance`]), acceptance at `err ≤ 1`, the per-method
//!   [`Controller`] in f64 for every backend (DOPRI5 `α = 1/5`; DOP853 `α = 1/8` on
//!   `|h|·E₅²/√(E₅² + 0.01·E₃²)`), no growth after a rejection, no Lund-stabilisation term,
//!   HNW I §II.4's starting step, and the last step landing on `t_end` exactly. Every constant
//!   is the one registered in `tests/vectors/ode.toml` (rows ODE-CTRL-*, ODE-START-*).
//! * **Dense output, output times and events** (NUM-031): the continuous extensions of order 4
//!   (DOPRI5) and 7 (DOP853, with its three extra stages) of the committed table
//!   ([`Interpolant`]), output times served from them without shortening a step, and switching
//!   functions `g(t, y)` with a direction filter, terminal events and ties by index, located
//!   with `ferro-fidelity-roots`' `find_root` (ADR-0009) through a [`StepObserver`].
//! * **The variational augmentation** (NUM-032): `Φ′ = J Φ` and `S′ = J S + ∂f/∂p` from a caller
//!   [`Jacobian`], in the same stages and steps, excluded from the error norm by default
//!   ([`integrate_sensitivities`], [`Sensitivities`], [`SensitivityNorm`]).
//! * **Checkpoints** (API-009, NUM-033): each accepted step's [`Checkpoint`], from which
//!   [`resume`] and [`resume_sensitivities`] continue a run bit for bit; and a frozen-step mode
//!   ([`Stepping::Frozen`]).
//! * **The coefficients** ([`tableau`]): the committed table
//!   `crates/ferro-fidelity-ode/tables/ode_tableaus.csv` of the ROADMAP 10.1 generator (DOPRI5
//!   exact rationals, DOP853 refined from its published decimals and verified by its order
//!   conditions in at least 50-digit arithmetic), as double words; `f64` uses the leading words.
//! * **The types** of API-009: [`System`] (or [`from_fn`]) with [`RhsStatus`], [`Method`],
//!   [`Tolerance`], [`Options`] with [`Stepping`], [`StepObserver`] with [`EventSpec`] and
//!   [`EventReport`], [`AcceptedStep`], [`OdeResult`] with its `#[non_exhaustive]`
//!   [`Termination`], and [`workspace_len`] and [`workspace_len_sensitivities`].
//!
//! * **The digest set ODE and the invariance tests** (ROADMAP 10.5, NUM-033): the step sequence,
//!   every state, the interpolant, the sensitivities and every result field are pinned by the
//!   digest test `tests/reproducibility_digest.rs` in f64 and double-double, also in the CI job
//!   `digest (aarch64)`; `tests/num033_invariance.rs` checks that dense output, output times,
//!   non-terminal events and (excluded) sensitivities change neither the steps nor `y`, that a
//!   resumed run continues bit for bit, and that every step size is the one the registered
//!   controller gives from the recorded norms.
//!
//! **Error bound and domain:** see [`integrate`].
//!
//! **Determinism** (NUM-006, NUM-033): round-to-nearest, no fused operation, a fixed order of
//! stages and sums (ascending stage index), the controller in f64 from the f64 value of the norm,
//! so the same inputs and a deterministic `f` give the same steps and bit-identical results on
//! every target. The crate calls no fused multiply-add (`mul_add`, `fma` or an FMA intrinsic)
//! outside [`FMA_SITES`], which is empty (`tests/num033_fma_sites.rs`).
//!
//! The crate is `no_std` without `alloc`, with the same `std` and `libm` features as
//! `ferro-fidelity-real` (forwarded to it and to `ferro-fidelity-roots`), neither of which changes
//! a result, and builds for wasm32 (DEP-015).

#![no_std]

// No `extern crate std`: nothing in this crate needs the standard library, and the `std` feature
// only forwards to `ferro-fidelity-real/std`, changing no result. As in ferro-fidelity-quad,
// `tests/num006_source_scan.rs` enforces that every rounding method is called with path syntax
// (`Real::sqrt(x)`), which always means the trait method, never an inherent `f64` method.

mod integrate;
mod scheme;
// Transcribed from crates/ferro-fidelity-ode/tables/ode_tableaus.csv and checked entry by entry
// (tests/num030_tableau.rs).
#[allow(
    clippy::doc_markdown,
    clippy::unreadable_literal,
    reason = "transcribed table: the header names a hash field verbatim"
)]
pub mod tableau;
mod types;

pub use ferro_fidelity_real::{DoubleDouble, Real};

/// The sites of the crate allowed to call a fused multiply-add (`mul_add`, `fma` and the other
/// names listed in `tests/num033_fma_sites.rs`, in any syntax), each as
/// `"<file under src/>::<enclosing fn>"` (NUM-033; ADR-0012, Determinism: "FMA only where
/// written"). Empty: the crate fuses nothing, and a source check
/// (`tests/num033_fma_sites.rs`, row ODE-FMA-SITES-MISMATCHES) fails on any call outside this
/// list. A site added here changes the results of the runs through it, so it comes with a new
/// digest set (NUM-006 notes). The list covers this crate's own source only: the double-double
/// arithmetic of `ferro-fidelity-real` fuses internally, under that crate's rules.
pub const FMA_SITES: &[&str] = &[];
pub use integrate::{
    integrate, integrate_sensitivities, resume, resume_sensitivities, workspace_len,
    workspace_len_sensitivities,
};
pub use scheme::{DOP853_E3_WEIGHTS, DOPRI5_ERROR_WEIGHTS};
pub use types::{
    ACCEPT_THRESHOLD, AcceptedStep, Checkpoint, Controller, DEFAULT_MAX_STEPS, DOP853_E3_WEIGHT,
    Direction, EventReport, EventSpec, FnSystem, Interpolant, Jacobian, Method,
    NO_GROWTH_AFTER_REJECT, NoObserver, OdeResult, Options, RhsStatus, Sensitivities,
    SensitivityNorm, StepObserver, Stepping, System, Termination, Tol, Tolerance, UNDERFLOW_FACTOR,
    from_fn, start,
};
