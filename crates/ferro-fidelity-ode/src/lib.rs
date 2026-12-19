// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Generic ODE solvers over [`Real`] (layer L2, ADR-0012, DEP-015).
//!
//! Explicit initial-value problems `y′ = f(t, y)`, `y ∈ ℝⁿ`, forward or backward in `t`, in `f64`
//! and double-double (f128 builds, without stated bounds), with the embedded Runge–Kutta pairs
//! of Dormand and Prince.
//!
//! This release (ROADMAP sub-step 10.3) holds:
//!
//! * **DOPRI5** (Dormand & Prince 1980; 5(4), 7 stages, first same as last) and **DOP853**
//!   (Prince & Dormand 1981; HNW I §II.10; order 8 with the 8(5,3) error estimate), one generic
//!   implementation per method ([`integrate`]; NUM-030).
//! * **The error norm and controller** of ADR-0012 (B1): the scaled RMS norm with scalar or
//!   per-component tolerances ([`Tolerance`]), acceptance at `err ≤ 1`, the per-method
//!   [`Controller`] in f64 for every backend (DOPRI5 `α = 1/5`; DOP853 `α = 1/8` on
//!   `|h|·E₅²/√(E₅² + 0.01·E₃²)`), no growth after a rejection, no Lund-stabilisation term, HNW I
//!   §II.4's starting step, and the last step landing on `t_end` exactly. Every constant is the
//!   one registered in `tests/vectors/ode.toml` (rows ODE-CTRL-*, ODE-START-*).
//! * **The coefficients** ([`tableau`]): the committed table
//!   `crates/ferro-fidelity-ode/tables/ode_tableaus.csv` of the ROADMAP 10.1 generator (DOPRI5 exact rationals, DOP853 refined from its published
//!   decimals and verified by its order conditions in at least 50-digit arithmetic), as double
//!   words; `f64` uses the leading words.
//! * **The types** of API-009: [`System`] (or [`from_fn`]) with [`RhsStatus`], [`Method`],
//!   [`Tolerance`], [`Options`] with [`Stepping`], [`StepObserver`], [`OdeResult`] with its
//!   `#[non_exhaustive]` [`Termination`], and [`workspace_len`].
//!
//! Dense output, events, the variational augmentation and checkpoints come in ROADMAP 10.4, the
//! digest set ODE in 10.5.
//!
//! **Error bound and domain:** see [`integrate`].
//!
//! **Determinism** (NUM-006): round-to-nearest, no fused operation, a fixed order of stages and
//! sums (ascending stage index), the controller in f64 from the f64 value of the norm, so the
//! same inputs and a deterministic `f` give the same steps and bit-identical results on every
//! target. The crate calls no `mul_add`.
//!
//! The crate is `no_std` without `alloc`, with the same `std` and `libm` features as
//! `ferro-fidelity-real`, neither of which changes a result, and builds for wasm32 (DEP-015).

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
pub use integrate::{integrate, workspace_len};
pub use scheme::{DOP853_E3_WEIGHTS, DOPRI5_ERROR_WEIGHTS};
pub use types::{
    ACCEPT_THRESHOLD, AcceptedStep, Controller, DEFAULT_MAX_STEPS, DOP853_E3_WEIGHT, FnSystem,
    Method, NO_GROWTH_AFTER_REJECT, NoObserver, OdeResult, Options, RhsStatus, StepObserver,
    Stepping, System, Termination, Tol, Tolerance, UNDERFLOW_FACTOR, from_fn, start,
};
