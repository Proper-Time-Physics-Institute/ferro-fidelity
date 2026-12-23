// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The system, method, tolerance, option, observer, result and termination types of the solvers
//! (ADR-0012 API sketch, API-009, NUM-030).

use ferro_fidelity_real::Real;

/// What a right-hand side or a Jacobian reports for one evaluation.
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

/// A [`System`] with the Jacobian the variational equations need (ADR-0012 C1, NUM-032):
/// `J = ∂f/∂y` (`n × n`) and `∂f/∂p` (`n × p`), both row-major.
pub trait Jacobian<T>: System<T> {
    /// The number `p` of parameters (0 when only the state-transition matrix is wanted).
    fn n_params(&self) -> usize;
    /// Write `∂f/∂y` at `(t, y)` into `dfdy` (`n·n` values, row-major: `dfdy[r·n + c] = ∂fᵣ/∂y_c`)
    /// and `∂f/∂p` into `dfdp` (`n·p` values, row-major) and report whether that worked; a
    /// failure ends the run with [`Termination::RhsFailed`].
    fn jac(&mut self, t: T, y: &[T], dfdy: &mut [T], dfdp: &mut [T]) -> RhsStatus;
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
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum Stepping<'a> {
    /// The error-controlled steps of ADR-0012 (the default).
    #[default]
    Adaptive,
    /// `N` equal steps of `h = (t_end − t₀)/N` (formed in `T`, then rounded to f64 like every
    /// step size), no error estimate and no rejection; the `N`-th step lands on `t_end`. For the
    /// order rows (ODE-*-ORDER). `h0`, `h_min` and `h_max` do not apply.
    Fixed(u32),
    /// Exactly these steps (binary64 sizes, each finite, non-zero and of the sign of
    /// `t_end − t₀`), no error estimate and no rejection: step `i` (counted over the whole run,
    /// a resumed run included) has size `sizes[i]`, and the step numbered `sizes.len()`, or
    /// earlier the first whose size would reach or pass `t_end` (the remaining sizes then
    /// unused; ADR-0012 as amended 2026-12-23), is the last one and lands on `t_end`
    /// (ADR-0012's frozen-step mode; the forward differences of
    /// NUM-032 (d) with the step sequence of an adaptive run). `h0`, `h_min` and `h_max` do not
    /// apply. An empty slice is [`Termination::InvalidInput`].
    Frozen(&'a [f64]),
}

/// Which variational equations are integrated alongside `y` (ADR-0012 C1, NUM-032).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Sensitivities {
    /// None (the default).
    #[default]
    None,
    /// The state-transition matrix `Φ′ = J Φ`, `Φ(t₀) = I` as the caller sets it (`n × n`,
    /// row-major).
    Stm,
    /// `Φ` and the parameter sensitivities `S′ = J S + ∂f/∂p` (`n × p`, row-major, after `Φ`).
    StmAndParams,
}

/// Whether the sensitivities enter the error norm (ADR-0012 C1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SensitivityNorm {
    /// The norm runs over `y` only, so asking for sensitivities leaves the step sequence and `y`
    /// bit-identical (NUM-033); the accuracy of `Φ` and `S` is not controlled (the default).
    #[default]
    Excluded,
    /// The norm runs over `y`, `Φ` and `S`: their accuracy is controlled, at the cost of a
    /// different step sequence. A component of `Φ` or `S` in row `r` takes the tolerance of
    /// component `r` of `y`.
    Included,
}

/// The options of [`integrate`](crate::integrate) and its relatives (ADR-0012, API-009). Build
/// with [`Options::new`] and set the public fields; `#[non_exhaustive]` so that fields can be
/// added before 0.1.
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
    /// Adaptive (default), fixed or frozen steps.
    pub stepping: Stepping<'a>,
    /// Build the continuous extension of every accepted step and show it to the observer
    /// ([`AcceptedStep::dense`]). It is built anyway when the observer has events or output
    /// times. It never feeds back into the step (NUM-031, NUM-033), so the result does not depend
    /// on it when `f` is well-behaved at DOP853's extra nodes; a NaN, `±∞` or failure there ends
    /// the run (see [`integrate`](crate::integrate), Dense output).
    pub dense: bool,
    /// The variational equations to integrate (only with a [`Jacobian`], through
    /// [`integrate_sensitivities`](crate::integrate_sensitivities)).
    pub sensitivities: Sensitivities,
    /// Whether `Φ` and `S` enter the error norm (default [`SensitivityNorm::Excluded`]).
    pub sensitivity_norm: SensitivityNorm,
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
            dense: false,
            sensitivities: Sensitivities::None,
            sensitivity_norm: SensitivityNorm::Excluded,
        }
    }
}

/// Everything the controller needs to continue a run bit for bit from the end of an accepted
/// step (API-009, NUM-033), apart from the state itself and the derivative there, which the
/// caller keeps from the same [`AcceptedStep`] (`y`, `sens` and `f`). Resume with
/// [`resume`](crate::resume) or [`resume_sensitivities`](crate::resume_sensitivities) and the same
/// `t_end`, options and observer state: the resumed run takes the same steps and gives the same
/// states and result fields as the uninterrupted one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Checkpoint<T> {
    /// The time of the state.
    pub t: T,
    /// The size of the next step the controller proposes (before the landing rule), in f64.
    pub h_next: f64,
    /// Accepted steps so far.
    pub steps_accepted: u32,
    /// Rejected steps so far.
    pub steps_rejected: u32,
    /// Evaluations of `f` so far.
    pub rhs_evaluations: u32,
    /// The size of the last accepted step.
    pub h_last: T,
    /// The error norm of the last accepted step.
    pub error_norm_last: f64,
}

/// The continuous extension of one accepted step (ADR-0012, NUM-031): DOPRI5's of order 4 and
/// DOP853's of order 7 (with its three extra stages), in the nested form
/// `y(t + θh) = y₀ + θ(F₀ + (1 − θ)(F₁ + θ(F₂ + (1 − θ)(F₃ + …))))` with `F₀ = h Σ bⱼkⱼ`,
/// `F₁ = h k₀ − F₀`, `F₂ = 2F₀ − h k₀ − h k_fsal` and `Fᵣ = h Σ dᵣⱼkⱼ` from the committed table
/// (HNW I §II.6 and §II.10; Shampine 1986 for the construction). It covers `Φ` and `S` when they
/// are integrated.
#[derive(Debug, Clone, Copy)]
pub struct Interpolant<'a, T> {
    pub(crate) t_start: T,
    pub(crate) h: T,
    pub(crate) t_end: T,
    /// `y₀` then `F₀, F₁, …`, `len` values each.
    pub(crate) coef: &'a [T],
    /// The state at the end of the step.
    pub(crate) y1: &'a [T],
    pub(crate) terms: usize,
    pub(crate) len: usize,
}

impl<T: Real> Interpolant<'_, T> {
    /// The number of values of the interpolated state (`n`, plus `n·n` and `n·p` with
    /// sensitivities).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always false (a state has at least one component).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The start of the step.
    #[must_use]
    pub const fn t_start(&self) -> T {
        self.t_start
    }

    /// The end of the step.
    #[must_use]
    pub const fn t_end(&self) -> T {
        self.t_end
    }

    /// Write the interpolated state at `t` into `out` (its first [`Interpolant::len`] values; a
    /// shorter `out` gets its own length). At the step's ends the states themselves are written
    /// exactly; elsewhere `θ = (t − t_start)/h` in `T`. Meant for `t` inside the step; outside it
    /// the polynomial is extrapolated.
    pub fn eval(&self, t: T, out: &mut [T]) {
        if t == self.t_start {
            for (o, &v) in out.iter_mut().zip(self.coef.iter().take(self.len)) {
                *o = v;
            }
            return;
        }
        if t == self.t_end {
            for (o, &v) in out.iter_mut().zip(self.y1.iter().take(self.len)) {
                *o = v;
            }
            return;
        }
        self.eval_theta((t - self.t_start) / self.h, out);
    }

    /// Write the interpolated state at `t_start + θh` into `out`, by the nested form (no special
    /// case at `θ = 0` or `1`).
    pub fn eval_theta(&self, theta: T, out: &mut [T]) {
        let one_minus = T::ONE - theta;
        let len = self.len;
        for (i, o) in out.iter_mut().enumerate().take(len) {
            let mut acc = T::ZERO;
            for r in (0..self.terms).rev() {
                let f = self.coef.get((r + 1) * len + i).copied().unwrap_or(T::ZERO);
                let factor = if r & 1 == 0 { theta } else { one_minus };
                acc = (acc + f) * factor;
            }
            *o = self.coef.get(i).copied().unwrap_or(T::ZERO) + acc;
        }
    }
}

/// One accepted step, as the observer sees it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct AcceptedStep<'a, T> {
    /// The start of the step.
    pub t_start: T,
    /// The step size in `T` (the shortened `t_end − t_start` on the last step).
    pub h: T,
    /// The end of the step (exactly `t_end` on the last step).
    pub t: T,
    /// The new state.
    pub y: &'a [T],
    /// `Φ` then `S` at the end of the step (empty without sensitivities).
    pub sens: &'a [T],
    /// The derivative of `(y, Φ, S)` at the end of the step (the first stage of the next one).
    pub f: &'a [T],
    /// The step's error norm (0 in fixed- and frozen-step mode).
    pub error_norm: f64,
    /// The continuous extension of the step, when it is built (`dense`, events or output times).
    pub dense: Option<Interpolant<'a, T>>,
    /// The checkpoint at the end of the step.
    pub checkpoint: Checkpoint<T>,
}

/// The direction filter of an event, or the direction of a crossing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Direction {
    /// `g` goes from negative to positive.
    Rising,
    /// `g` goes from positive to negative.
    Falling,
    /// Either (a filter only; a crossing is never reported as `Both`).
    #[default]
    Both,
}

/// How an event is located and what it does (ADR-0012, NUM-031).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventSpec<T> {
    /// The crossings reported.
    pub direction: Direction,
    /// A terminal event ends the run at the located time with the interpolated state and
    /// [`Termination::TerminalEvent`].
    pub terminal: bool,
    /// The absolute time tolerance of the location (`ferro-fidelity-roots`' `abs`; `rel` is 0, so
    /// its floor `EPSILON` applies); `None` is the full resolution of the backend. Negative or NaN
    /// is [`Termination::InvalidInput`].
    pub time_tol: Option<T>,
}

impl<T> Default for EventSpec<T> {
    /// Both directions, not terminal, full resolution.
    fn default() -> Self {
        Self {
            direction: Direction::Both,
            terminal: false,
            time_tol: None,
        }
    }
}

/// A located event.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct EventReport<'a, T> {
    /// The event's index.
    pub index: usize,
    /// The located time.
    pub t: T,
    /// The interpolated state there.
    pub y: &'a [T],
    /// The interpolated `Φ` and `S` there, **as integrated**: not corrected for the dependence
    /// of the event time on `y₀` and `p` (ADR-0012; the correction is the caller's).
    pub sens: &'a [T],
    /// The crossing's direction ([`Direction::Rising`] or [`Direction::Falling`]).
    pub direction: Direction,
    /// Whether the event is terminal.
    pub terminal: bool,
}

/// Sees each step of a run and holds its events and output times. Every method has a default:
/// no events, no output times, and nothing done.
///
/// **Events** (ADR-0012, NUM-031). Event `i` of [`StepObserver::event_count`] has the switching
/// function [`StepObserver::g`] and the [`EventSpec`] of [`StepObserver::event_spec`]. After each
/// accepted step, `g` is evaluated at both ends (`(t_start, y₀)` and `(t, y₁)`, the states
/// themselves); a **strict** sign change (`g₀ < 0 < g₁` rising, `g₀ > 0 > g₁` falling) that the
/// direction filter admits is solved on the continuous extension with `ferro-fidelity-roots`'
/// `find_root` (TOMS 748, ADR-0009) to the event's time tolerance. Only end-point signs are
/// compared, so an even number of roots inside one step is **not detected**; bound that risk with
/// `h_max`. A `g` that is exactly 0 at a step end gives no sign change, so a root that falls on a
/// step end is **not reported**, neither on that step nor on the next, whose `g₀` is that 0
/// (ADR-0012; decided in ROADMAP 10.4): that holds for a transversal crossing that lands exactly
/// on a step end too, not only for a root of even multiplicity. A NaN of `g` at a step end is no
/// sign change either, so a crossing in either step next to that end is not reported. A NaN of
/// `g` at a point of the interpolant inside the step stops the location: the event is reported at
/// the middle of the last bracket with known signs (the whole step when `g` gave NaN at an end of
/// the interpolant), not at the root finder's end of that bracket. The
/// events of a step are reported in time order (in the direction of integration), ties by
/// index; a terminal event ends the run at its located time (the earliest terminal one, ties by
/// index), after the events located at or before that time. `g`, `event_count` and
/// `event_spec` must be deterministic: they are evaluated more than once at the same point.
///
/// **Output times** ([`StepObserver::output_times`], finite and in the order of integration):
/// each time in `(t_start, t]` of an accepted step is served from the continuous extension,
/// never by shortening a step; a time equal to `t₀` is served with the initial state before the
/// first evaluation, times before `t₀` (in the direction of integration) are skipped without being
/// served, and times beyond `t_end`, or beyond a terminal event, are never served. Output times not in order, or not
/// finite, are [`Termination::InvalidInput`].
///
/// **Order within an accepted step:** [`StepObserver::accepted`], then the output times up to the
/// step's end (or the terminal event), then the events (ADR-0012 as amended 2026-12-19). An
/// output time served after an event's time in the same step is still served before that event's
/// report.
pub trait StepObserver<T: Real> {
    /// A step was accepted.
    fn accepted(&mut self, step: &AcceptedStep<'_, T>) {
        let _ = step;
    }
    /// A step of size `h` from `t` was rejected with error norm `error_norm`.
    fn rejected(&mut self, t: T, h: T, error_norm: f64) {
        let _ = (t, h, error_norm);
    }
    /// The number of event functions.
    fn event_count(&self) -> usize {
        0
    }
    /// The specification of event `index`.
    fn event_spec(&self, index: usize) -> EventSpec<T> {
        let _ = index;
        EventSpec::default()
    }
    /// The switching function of event `index` at `(t, y)`.
    fn g(&mut self, index: usize, t: T, y: &[T]) -> T {
        let _ = (index, t, y);
        T::ZERO
    }
    /// An event was located.
    fn event(&mut self, report: &EventReport<'_, T>) {
        let _ = report;
    }
    /// The requested output times, in the order of integration.
    fn output_times(&self) -> &[T] {
        &[]
    }
    /// The state (and `Φ`, `S`) at output time number `index`.
    fn output(&mut self, index: usize, t: T, y: &[T], sens: &[T]) {
        let _ = (index, t, y, sens);
    }
}

/// The observer that observes nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoObserver;

impl<T: Real> StepObserver<T> for NoObserver {}

/// Why a run stopped. Only [`Termination::Reached`] and [`Termination::TerminalEvent`] are
/// completed runs.
///
/// `#[non_exhaustive]`: the reasons below are fixed by ADR-0012, but further reasons may be added
/// before 0.1 (ADR-0006).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Termination {
    /// `t_end` reached exactly.
    Reached,
    /// A terminal event was located; `t` is the event time and the state the interpolated one.
    TerminalEvent,
    /// The budget of accepted steps was used up before `t_end`.
    StepBudget,
    /// `max_consecutive_rejections` rejections in a row.
    RejectionLimit,
    /// A step other than the last had `h = 0`, `|h| ≤ 16·EPSILON·|t|` or `|h| < h_min`.
    StepSizeUnderflow,
    /// The caller's right-hand side or Jacobian reported [`RhsStatus::Failed`].
    RhsFailed,
    /// A NaN among the values of `f` of a step, or in the new state.
    NanEncountered,
    /// `±∞` among the values of `f` of a step (and no NaN there), or in the new state.
    NonFiniteValue,
    /// An input was invalid; `f` was not evaluated.
    InvalidInput,
    /// Fixed-step mode ([`Stepping::Fixed`]) on a span `t_end − t0` that is not finite in the
    /// backend (wider than the largest finite value, so the fixed step `(t_end − t0)/N` is
    /// `±∞`); `f` was not evaluated, `t = t0` and `y` is unchanged. ADR-0012, amended 2026-12-19.
    /// Before that amendment such a run ended with [`Termination::NanEncountered`] after one
    /// evaluation, although `f` returned no NaN.
    SpanOverflow,
}

/// The result of a run: where it stopped and why, with the counters. The state is the caller's
/// slice, updated in place to the state at `t` (the last accepted state when the run stops early).
#[derive(Debug, Clone, Copy, PartialEq)]
#[must_use]
pub struct OdeResult<T> {
    /// The time of the state in `y`: `t_end` when [`Termination::Reached`], the event time when
    /// [`Termination::TerminalEvent`], else the last accepted time (`t₀` when no step was
    /// accepted).
    pub t: T,
    /// Accepted steps.
    pub steps_accepted: u32,
    /// Rejected steps.
    pub steps_rejected: u32,
    /// Evaluations of `f`: one at `t₀`, one more for the starting-step algorithm, and per attempted
    /// step 6 (DOPRI5) or 12 (DOP853), a failing evaluation included. The three extra stages of
    /// DOP853's continuous extension are not counted, so that the result is the same with and
    /// without dense output (NUM-033); with sensitivities, each evaluation of `f` is followed by
    /// one of the Jacobian.
    pub rhs_evaluations: u32,
    /// The size of the last accepted step (0 when none was accepted).
    pub h_last: T,
    /// The error norm of the last accepted step (0 when none was accepted, and in fixed-step mode).
    pub error_norm_last: f64,
    /// Why the run stopped.
    pub termination: Termination,
}
