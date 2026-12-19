// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The system, method, tolerance, option, observer, result and termination types of the solvers
//! (ADR-0012 API sketch, API-009, NUM-030).

use ferro_fidelity_real::Real;

/// What a right-hand side (or, from ROADMAP 10.4, a Jacobian) reports for one evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhsStatus {
    /// The values written are the caller's values of `f` (finite or not: a NaN or an infinity is
    /// detected by the solver, [`Termination::NanEncountered`], [`Termination::NonFiniteValue`]).
    Ok,
    /// The caller cannot evaluate `f` here (its own reason); the run ends with
    /// [`Termination::RhsFailed`] at the last accepted state.
    Failed,
}

/// An explicit system `y′ = f(t, y)`, `y ∈ ℝⁿ` (ADR-0012).
pub trait System<T> {
    /// The dimension `n` of the state.
    fn dim(&self) -> usize;
    /// Write `f(t, y)` into `dy` (both of length [`System::dim`]) and report whether that worked.
    fn rhs(&mut self, t: T, y: &[T], dy: &mut [T]) -> RhsStatus;
}

/// A [`System`] from a dimension and a closure `f(t, y, dy) -> RhsStatus` ([`from_fn`]).
#[derive(Debug, Clone, Copy)]
pub struct FnSystem<F> {
    n: usize,
    f: F,
}

/// The [`System`] of dimension `n` whose right-hand side is the closure `f(t, y, dy)`.
pub const fn from_fn<T, F>(n: usize, f: F) -> FnSystem<F>
where
    F: FnMut(T, &[T], &mut [T]) -> RhsStatus,
{
    FnSystem { n, f }
}

impl<T, F> System<T> for FnSystem<F>
where
    F: FnMut(T, &[T], &mut [T]) -> RhsStatus,
{
    fn dim(&self) -> usize {
        self.n
    }
    fn rhs(&mut self, t: T, y: &[T], dy: &mut [T]) -> RhsStatus {
        (self.f)(t, y, dy)
    }
}

/// The two methods of ADR-0012 (option A1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Method {
    /// The Dormand–Prince 5(4) pair (Dormand & Prince 1980): 7 stages, first same as last, the
    /// error estimate of the embedded order-4 solution, controller exponent `α = 1/5`.
    Dopri5,
    /// Dormand–Prince of order 8 (Prince & Dormand 1981; HNW I §II.10): 12 stages plus the
    /// first-same-as-last one, the combined 5th/3rd-order error estimate, `α = 1/8`.
    Dop853,
}

impl Method {
    /// Both methods.
    pub const ALL: [Self; 2] = [Self::Dopri5, Self::Dop853];

    /// The order `k` of the method: 5 for DOPRI5, 8 for DOP853. It is the order exponent of the
    /// starting step (rows ODE-START-DOPRI5-K, ODE-START-DOP853-K) and `α = 1/k` of the
    /// controller (rows ODE-CTRL-*-ALPHA).
    #[must_use]
    pub const fn order(self) -> u32 {
        match self {
            Self::Dopri5 => 5,
            Self::Dop853 => 8,
        }
    }

    /// The step-size controller of the method with its registered default constants (rows
    /// ODE-CTRL-*: DOPRI5 `fac` 0.9, `facmin` 0.2, `facmax` 10; DOP853 0.9, 0.333, 6; `α = 1/k`;
    /// no Lund-stabilisation term, `β = 0`).
    #[must_use]
    pub fn controller(self) -> Controller {
        let (fac, facmin, facmax) = match self {
            Self::Dopri5 => (0.9, 0.2, 10.0),
            Self::Dop853 => (0.9, 0.333, 6.0),
        };
        Controller {
            fac,
            facmin,
            facmax,
            alpha: 1.0 / f64::from(self.order()),
        }
    }

    /// The number of stages of one step, the first-same-as-last evaluation at `t + h` included
    /// (7 and 13); one attempted step evaluates `f` this many times minus one.
    #[must_use]
    pub const fn stages(self) -> usize {
        match self {
            Self::Dopri5 => 7,
            Self::Dop853 => 13,
        }
    }
}

/// The largest step ratio on the first accepted step after a rejection: the factor is
/// `min(1, factor)` there, no growth (row ODE-CTRL-NO-GROWTH-AFTER-REJECT).
pub const NO_GROWTH_AFTER_REJECT: f64 = 1.0;

/// A step is accepted when its error norm is at most this (row ODE-CTRL-ACCEPT-THRESHOLD); a NaN
/// norm is not.
pub const ACCEPT_THRESHOLD: f64 = 1.0;

/// The weight `w` of `E₃²` in DOP853's combined estimate `err = |h|·E₅²/√(E₅² + w·E₃²)` (row
/// ODE-CTRL-DOP853-E3-WEIGHT).
pub const DOP853_E3_WEIGHT: f64 = 0.01;

/// The step budget, in **accepted** steps, when `max_steps` is `None` (row
/// ODE-CTRL-DEFAULT-MAX-STEPS). Rejected steps do not count (unlike `NMAX` of Hairer's codes,
/// which counts attempted steps).
pub const DEFAULT_MAX_STEPS: u32 = 100_000;

/// `c` of the step-size underflow test `|h| ≤ c·EPSILON·|t|` (row ODE-CTRL-UNDERFLOW-FACTOR).
pub const UNDERFLOW_FACTOR: f64 = 16.0;

/// The starting-step constants of HNW I §II.4 as ADR-0012 states them (rows ODE-START-*).
pub mod start {
    /// `h₀ = 0.01·d₀/d₁` (ODE-START-H0-FRACTION).
    pub const H0_FRACTION: f64 = 0.01;
    /// `h₀ = 10⁻⁶` when `d₀` or `d₁` is below this (ODE-START-D-THRESHOLD).
    pub const D_THRESHOLD: f64 = 1e-5;
    /// The first guess `h₀` then (ODE-START-H0-SMALL).
    pub const H0_SMALL: f64 = 1e-6;
    /// `h₁ = (0.01/max(d₁, d₂))^(1/k)` (ODE-START-H1-FRACTION).
    pub const H1_FRACTION: f64 = 0.01;
    /// `max(d₁, d₂)` at or below which `h₁ = max(10⁻⁶, 10⁻³·h₀)` (ODE-START-D-ZERO).
    pub const D_ZERO: f64 = 1e-15;
    /// The floor `10⁻⁶` of that fallback (ODE-START-H1-FLOOR).
    pub const H1_FLOOR: f64 = 1e-6;
    /// The factor `10⁻³` of that fallback (ODE-START-H1-FALLBACK).
    pub const H1_FALLBACK: f64 = 1e-3;
    /// `h = min(100·h₀, h₁)` (ODE-START-GROWTH).
    pub const GROWTH: f64 = 100.0;
}

/// The step-size controller of ADR-0012 (B1), all in f64 for every backend:
/// `h_new = h·min(facmax, max(facmin, fac·err^(−α)))` after an accepted step (`facmax` when
/// `err = 0`, and at most [`NO_GROWTH_AFTER_REJECT`] on the first accepted step after a
/// rejection), `h_new = h·max(facmin, fac·err^(−α))` after a rejected one. There is no
/// Lund-stabilisation term (`β = 0`, rows ODE-CTRL-*-BETA): the factor depends on the step's own
/// `err` only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controller {
    /// Safety factor `fac`.
    pub fac: f64,
    /// Smallest step ratio `facmin`.
    pub facmin: f64,
    /// Largest step ratio `facmax`.
    pub facmax: f64,
    /// Exponent `α` (`1/5`, `1/8`).
    pub alpha: f64,
}

impl Controller {
    /// True when a step with error norm `err` is accepted: `err ≤ 1` ([`ACCEPT_THRESHOLD`]).
    #[must_use]
    pub fn accepts(&self, err: f64) -> bool {
        err <= ACCEPT_THRESHOLD
    }

    /// `fac·err^(−α)`, the unclipped ratio (`+∞` for `err = 0`, NaN for a NaN `err`).
    fn raw(&self, err: f64) -> f64 {
        self.fac * Real::powf(err, -self.alpha)
    }

    /// The step ratio after a rejected step: `max(facmin, fac·err^(−α))` (`facmin` for a NaN
    /// norm).
    #[must_use]
    pub fn rejected_factor(&self, err: f64) -> f64 {
        self.facmin.max(self.raw(err))
    }

    /// The step ratio after an accepted step with norm `err`: `facmax` if `err = 0`, else
    /// `min(facmax, max(facmin, fac·err^(−α)))`, then at most 1 when the previous attempt was
    /// rejected.
    #[must_use]
    pub fn accepted_factor(&self, err: f64, after_rejection: bool) -> f64 {
        let f = if err == 0.0 {
            self.facmax
        } else {
            self.facmax.min(self.facmin.max(self.raw(err)))
        };
        if after_rejection {
            f.min(NO_GROWTH_AFTER_REJECT)
        } else {
            f
        }
    }
}

/// A tolerance: one value for every component, or one per component (a slice of length `n`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tol<'a, T> {
    /// The same value for every component.
    Scalar(T),
    /// One value per component.
    PerComponent(&'a [T]),
}

impl<T: Real> Tol<'_, T> {
    /// The value for component `i` (`None` past the end of a per-component slice).
    pub(crate) fn at(&self, i: usize) -> Option<T> {
        match self {
            Self::Scalar(v) => Some(*v),
            Self::PerComponent(s) => s.get(i).copied(),
        }
    }

    /// Valid for dimension `n`: no value negative or NaN, a slice of length `n` exactly.
    pub(crate) fn valid(&self, n: usize) -> bool {
        let ok = |v: &T| !Real::is_nan(*v) && *v >= T::ZERO;
        match self {
            Self::Scalar(v) => ok(v),
            Self::PerComponent(s) => s.len() == n && s.iter().all(ok),
        }
    }
}

/// Absolute and relative tolerances of the scaled RMS error norm
/// `err = √((1/n) Σᵢ (eᵢ/scᵢ)²)`, `scᵢ = absᵢ + relᵢ·max(|y₀ᵢ|, |y₁ᵢ|)` (HNW I §II.4; ADR-0012).
/// Negative or NaN values are [`Termination::InvalidInput`]; zero is allowed, but a component
/// with `scᵢ = 0` makes the norm NaN or infinite and the step is rejected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance<'a, T> {
    /// Absolute tolerance.
    pub abs: Tol<'a, T>,
    /// Relative tolerance.
    pub rel: Tol<'a, T>,
}

impl<T> Tolerance<'_, T> {
    /// The same scalar absolute and relative tolerance.
    #[must_use]
    pub const fn scalar(abs: T, rel: T) -> Self {
        Self {
            abs: Tol::Scalar(abs),
            rel: Tol::Scalar(rel),
        }
    }
}

/// How steps are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Stepping {
    /// The error-controlled steps of ADR-0012 (the default).
    #[default]
    Adaptive,
    /// `N` equal steps of `h = (t_end − t₀)/N` (formed in `T`, then rounded to f64 like every
    /// step size), no error estimate and no rejection; the `N`-th step lands on `t_end`. For the
    /// order rows (ODE-*-ORDER). `h0`, `h_min` and `h_max` do not apply.
    Fixed(u32),
}

/// The options of [`integrate`](crate::integrate) (ADR-0012, API-009). Build with
/// [`Options::new`] and set the public fields; `#[non_exhaustive]` because ROADMAP 10.4 adds dense
/// output and sensitivities.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Options<'a, T> {
    /// The method.
    pub method: Method,
    /// The tolerances of the error norm.
    pub tol: Tolerance<'a, T>,
    /// The first step (its sign that of `t_end − t₀`, non-zero, finite); `None`: HNW I's
    /// starting-step algorithm (rows ODE-START-*). Its magnitude is limited to `h_max`.
    pub h0: Option<f64>,
    /// The smallest step magnitude: a step other than the last whose size would be below it ends
    /// the run with [`Termination::StepSizeUnderflow`]. Non-negative.
    pub h_min: Option<f64>,
    /// The largest step magnitude. Positive, at least `h_min`.
    pub h_max: Option<f64>,
    /// The step budget in accepted steps; `None`: [`DEFAULT_MAX_STEPS`].
    pub max_steps: Option<u32>,
    /// The largest number of consecutive rejections; `None`: no limit.
    pub max_consecutive_rejections: Option<u32>,
    /// Adaptive (default) or fixed steps.
    pub stepping: Stepping,
}

impl<'a, T> Options<'a, T> {
    /// Options with `method` and `tol` and every other field at its default.
    #[must_use]
    pub const fn new(method: Method, tol: Tolerance<'a, T>) -> Self {
        Self {
            method,
            tol,
            h0: None,
            h_min: None,
            h_max: None,
            max_steps: None,
            max_consecutive_rejections: None,
            stepping: Stepping::Adaptive,
        }
    }
}

/// One accepted step, as the observer sees it.
#[derive(Debug, Clone, Copy)]
pub struct AcceptedStep<'a, T> {
    /// The start of the step.
    pub t_start: T,
    /// The step size in `T` (the shortened `t_end − t_start` on the last step).
    pub h: T,
    /// The end of the step (exactly `t_end` on the last step).
    pub t: T,
    /// The new state.
    pub y: &'a [T],
    /// The step's error norm (0 in fixed-step mode).
    pub error_norm: f64,
}

/// Sees each step of a run. Every method has a default that does nothing; ROADMAP 10.4 adds
/// output times and events.
pub trait StepObserver<T> {
    /// A step was accepted.
    fn accepted(&mut self, step: &AcceptedStep<'_, T>) {
        let _ = step;
    }
    /// A step of size `h` from `t` was rejected with error norm `error_norm`.
    fn rejected(&mut self, t: T, h: T, error_norm: f64) {
        let _ = (t, h, error_norm);
    }
}

/// The observer that observes nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoObserver;

impl<T> StepObserver<T> for NoObserver {}

/// Why a run stopped. Only [`Termination::Reached`] (and, from ROADMAP 10.4,
/// [`Termination::TerminalEvent`]) is a completed run.
///
/// `#[non_exhaustive]`: the reasons below are fixed by ADR-0012, but further reasons may be added
/// before 0.1 (ADR-0006).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Termination {
    /// `t_end` reached exactly.
    Reached,
    /// A terminal event was located (ROADMAP 10.4); `t` is the event time.
    TerminalEvent,
    /// The budget of accepted steps was used up before `t_end`.
    StepBudget,
    /// `max_consecutive_rejections` rejections in a row.
    RejectionLimit,
    /// A step other than the last had `h = 0`, `|h| ≤ 16·EPSILON·|t|` or `|h| < h_min`.
    StepSizeUnderflow,
    /// The caller's right-hand side reported [`RhsStatus::Failed`].
    RhsFailed,
    /// A NaN among the values of `f` of a step, or in the new state.
    NanEncountered,
    /// `±∞` among the values of `f` of a step (and no NaN there), or in the new state.
    NonFiniteValue,
    /// An input was invalid; `f` was not evaluated.
    InvalidInput,
}

/// The result of a run: where it stopped and why, with the counters. The state is the caller's
/// slice, updated in place to the state at `t` (the last accepted state when the run stops early).
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct OdeResult<T> {
    /// The time of the state in `y`: `t_end` when [`Termination::Reached`], else the last
    /// accepted time (`t₀` when no step was accepted).
    pub t: T,
    /// Accepted steps.
    pub steps_accepted: u32,
    /// Rejected steps.
    pub steps_rejected: u32,
    /// Evaluations of `f`: one at `t₀`, one more for the starting-step algorithm, and per attempted
    /// step 6 (DOPRI5) or 12 (DOP853), a failing evaluation included.
    pub rhs_evaluations: u32,
    /// The size of the last accepted step (0 when none was accepted).
    pub h_last: T,
    /// The error norm of the last accepted step (0 when none was accepted, and in fixed-step mode).
    pub error_norm_last: f64,
    /// Why the run stopped.
    pub termination: Termination,
}
