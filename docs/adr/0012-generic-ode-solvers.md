---
status: proposed
date: 2026-12-13
decision-makers: PTPI founder (placement in ferro-fidelity, 2026-12-13); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Generic ODE solvers

Related: [ADR-0001](0001-charter-scope-and-layering.md) (scope; amended 2026-12-13 to admit generic ODE solvers at L2), [ADR-0002](0002-real-scalar-and-precision-modes.md) (`Real`), [ADR-0003](0003-test-vector-provenance-format.md) (vectors), [ADR-0004](0004-clean-room-and-consumer-contributions.md) (clean room), [ADR-0009](0009-root-finding.md) (root finding, used for events), [ADR-0010](0010-quadrature.md) (the L2 pattern this ADR follows), NUM-006 (reproducibility), NUM-030 to NUM-033 (new, draft). Consumer side: FerroAstro ADR-0020 and its NUM-026 to NUM-029 (FerroAstro PR #84).

## Context and Problem Statement
Neither repository has a general initial-value-problem solver for y′ = f(t, y): no embedded Runge–Kutta pair with error control and dense output, no extrapolation method, no variable-order multistep method, no stiff solver, and no variational (forward-sensitivity) equations. FerroAstro has integrators specialised for N-body dynamics (IAS15, Gauss–Legendre IRK16, fixed-step ABM, Wisdom–Holman), and a crate-private, fixed-step copy of the DOP853 8th-order tableau that starts its ABM integrator. FerroAstro needs a general layer and the state-transition matrix for its milestone M5 (DE440 reproduction) and for any later covariance or fitting work.

The founder decided on 2026-12-13 (questionnaire on FerroAstro #84) that the generic ODE solvers belong in ferro-fidelity as an L2 crate, and that ADR-0001's exclusion "Taylor jets and integrators" covers only astrodynamics-specific integrators and Taylor jets. ADR-0001 is amended accordingly (its section "Amendment 2026-12-13"). This ADR decides the first methods, their conventions, the variational augmentation, the API shape, determinism and the evidence, so that the vectors can be pre-registered before any code (TST-002).

## Decision Drivers
* Generic over `Real` (f64, double-double; f128 builds without stated bounds), one implementation per method.
* NUM-006's reproducibility rules carry over: bit-identical step sequences and results for the same inputs and pinned commit on every supported target.
* Every result reports what it reached and why it stopped; no silent caps, no panics on user input (as ADR-0009 and ADR-0010).
* Pre-registered vectors with provenance (ADR-0003); nothing in this ADR is a measured number.
* Clean room (ADR-0004): papers, books and permissively licensed references only. No GPL or LGPL ODE code is read. ODEPACK's design is taken from Hindmarsh's papers and the LLNL report, not its source.
* Minimal first scope; growth on filed requirements (ADR-0001).
* Nothing astrodynamical: force models, N-body coordinates, Kepler problems and orbit-specific oracles stay in FerroAstro.

## Considered Options

### A. First methods
* A1: DOPRI5 5(4) and DOP853 8(5,3) first; extrapolation, multistep and stiff methods deferred with triggers (chosen).
* A2: DOP853, Gragg–Bulirsch–Stoer and variable-order Adams together.
* A3: an ODEPACK-class set including stiff BDF and automatic switching.

### B. Error norm and controller
* B1: the scaled RMS norm and the standard controller of HNW I §II.4, controller arithmetic in f64 (chosen).
* B2: the max norm.
* B3: PI control (Gustafsson) from the start.

### C. Sensitivities
* C1: variational (forward-sensitivity) equations integrated alongside the solution in the same steps and stages, from a caller-supplied Jacobian, excluded from the error norm by default (chosen).
* C2: the same, included in the error norm by default.
* C3: no sensitivity support in ferro-fidelity; consumers augment the system themselves.

### D. Storage
* D1: `no_std` without `alloc`; all stage and history storage in a caller slice sized by a function (chosen, as ADR-0010).
* D2: `alloc` with internal vectors.

### E. Event root finding
* E1: the bracketing solver of `ferro-fidelity-roots` on the dense interpolant (a same-layer edge, allowed by the maintainer decision of 2026-11-30) (chosen).
* E2: a private Illinois regula falsi.

## Decision Outcome
Chosen: **A1, B1, C1, D1, E1**.

### Scope
In scope: explicit initial-value problems y′ = f(t, y), y ∈ ℝⁿ, forward or backward in t, in f64 and double-double. The methods are DOPRI5 (the Dormand–Prince 5(4) pair, 7 stages, FSAL) and DOP853 (Dormand–Prince 8th order with the 8(5,3) error estimator). Both have dense output and switching-function events, plus the variational augmentation. Out of scope for this ADR: implicit, stiff and differential-algebraic problems, second-order (Nyström) formulations, symplectic methods, delay equations, interval enclosures, and anything astrodynamical (force models, coordinates, Kepler problems, N-body integrators). Those stay with the consumer (ADR-0001 as amended).

Deferred, each to get its own requirements, vectors and ROADMAP sub-step when a consumer files a need:
| Method | Trigger | Literature |
|---|---|---|
| Gragg–Bulirsch–Stoer extrapolation | recommended as the second family: an independent cross-check family for DOP853 and cheap tight tolerances | Gragg 1965; Bulirsch & Stoer 1966; HNW I §II.9 |
| Variable-step variable-order Adams (Nordsieck form) | expensive right-hand sides over long smooth arcs | Nordsieck 1962; HNW I Ch. III |
| Stiff BDF (LSODE class), stiff/non-stiff switching (LSODA class) | a stiff consumer problem. It needs an LU solver, which ferro-fidelity does not have | Hindmarsh 1983; Radhakrishnan & Hindmarsh 1993; Petzold 1983; HNW II Ch. V |
| PI step-size control | measured benefit on the registered problems | Gustafsson 1991 |

### Crate
`ferro-fidelity-ode`, layer L2, `no_std` without `alloc`, with the same `std`/`libm` features as `ferro-fidelity-real`. It builds for wasm32 in both feature sets. Run-time dependencies: `ferro-fidelity-real` and `ferro-fidelity-roots` (events, E1). Its name is pre-placed at L2 in `tools/check_layers.py` (as ADR-0001 does for planned crates) and in ADR-0001's layer table by this ADR's PR; placing it creates nothing.

### API (sketch; names may change in review, fields and reasons may not)
```rust
pub trait System<T> {                       // y' = f(t, y)
    fn dim(&self) -> usize;
    fn rhs(&mut self, t: T, y: &[T], dy: &mut [T]) -> RhsStatus;   // Ok | Failed (caller's reason)
}
pub trait Jacobian<T>: System<T> {          // only for sensitivities
    fn n_params(&self) -> usize;            // 0 when only the STM is wanted
    fn jac(&mut self, t: T, y: &[T], dfdy: &mut [T], dfdp: &mut [T]) -> RhsStatus; // row-major
}
pub enum Method { Dopri5, Dop853 }
pub enum Tol<'a, T> { Scalar(T), PerComponent(&'a [T]) }
pub struct Tolerance<'a, T> { pub abs: Tol<'a, T>, pub rel: Tol<'a, T> }
pub struct Options<'a, T> {
    pub method: Method, pub tol: Tolerance<'a, T>,
    pub h0: Option<T>, pub h_min: Option<T>, pub h_max: Option<T>,
    pub max_steps: Option<u32>, pub max_consecutive_rejections: Option<u32>,
    pub dense: bool,                         // keep the continuous extension of each step
    pub sensitivities: Sensitivities,        // None | Stm | StmAndParams; error norm: Excluded (default) | Included
}
#[non_exhaustive]
pub enum Termination {
    Reached,                // t_end reached exactly
    TerminalEvent,          // a terminal event was located; t is the event time
    StepBudget, RejectionLimit, StepSizeUnderflow,
    RhsFailed,              // the caller's rhs or jac reported failure
    NanEncountered, NonFiniteValue,
    InvalidInput,
    SpanOverflow,           // fixed-step mode on a span t_end − t0 that is not finite (amended 2026-12-19)
}
#[must_use]
pub struct OdeResult<T> {
    pub t: T, pub steps_accepted: u32, pub steps_rejected: u32, pub rhs_evaluations: u32,
    pub h_last: T, pub error_norm_last: f64, pub termination: Termination,
}
pub fn workspace_len(method: Method, n: usize, n_params: usize, opts: &Options<'_, f64>) -> usize;
pub fn integrate<T: Real, S: System<T>>(sys: &mut S, t0: T, y: &mut [T], t_end: T,
                                       opts: &Options<'_, T>, ws: &mut [T],
                                       out: &mut impl StepObserver<T>) -> OdeResult<T>;
// StepObserver sees each accepted step (t, y, and the dense interpolant when `dense`),
// requests output at given times (served from the interpolant) and holds the event functions.
pub struct Checkpoint<T> { /* t, h, last error norm, FSAL derivative, counters */ }
```
The state y, the STM Φ (n × n, row-major, initialised to I) and the sensitivities S (n × p, initialised to 0 or given) live in caller slices. Integration resumes from a `Checkpoint`, which holds everything the controller needs, so a resumed run continues bit for bit.

### Error control (B1; NUM-030)
* err = √((1/m) Σᵢ (eᵢ/scᵢ)²) over the m controlled components, scᵢ = atolᵢ + rtolᵢ·max(|y₀ᵢ|, |y₁ᵢ|) (HNW I §II.4). Tolerances are a scalar or a per-component slice. Negative or NaN tolerances are `InvalidInput`.
* Accept when err ≤ 1. h_new = h·min(facmax, max(facmin, fac·err^(−α))), with the exponent **stated per method**:
  * **DOPRI5: α = 1/5.** The error vector is e = h Σᵢ (bᵢ − b̂ᵢ) kᵢ over the 7 stages kᵢ = f(t + cᵢh, ·). Its scaled RMS norm is err = ‖e‖. The embedded solution has order 4, so err ∝ h⁵ (HNW I §II.4, step-size formula with q = 4).
  * **DOP853: α = 1/8.** Its error estimate combines the 5th- and 3rd-order estimators into a quantity that behaves like h⁸, and HNW I §II.10 controls the step with that 8th-order exponent. A rule of "lower member of the pair plus one" would give 1/6 and is wrong for DOP853 (correction from the review of FerroAstro #84, 2026-12-13). The combined estimate is err = |h| · E₅² / √(E₅² + 0.01·E₃²), with:
    * E₅ = ‖Σᵢ e⁽⁵⁾ᵢ kᵢ‖ and E₃ = ‖Σᵢ e⁽³⁾ᵢ kᵢ‖, the scaled RMS norms (scales scᵢ as above) of the stage combinations with the 5th- and 3rd-order difference weights e⁽⁵⁾ and e⁽³⁾, without the factor h;
    * the single |h| outside.

    The result behaves like h⁸. err = 0 when both norms are 0. This is the form of Hairer's DOP853 as SciPy (BSD-3) reproduces it; its statement in HNW I §II.10 is to be re-read.
  * The exact section, equation and wording behind both exponents and the combined estimator are to be re-read in HNW I (§II.4 and §II.10) at registration, like the other citations here. The exponent of each method is registered with that provenance in the vector file.
* No growth right after a rejection. The default fac, facmin and facmax are transcribed with provenance into the vector file; this ADR states none. *Registered 2026-12-18 (ROADMAP 10.2):* DOPRI5 0.9, 0.2 and 10; DOP853 0.9, 0.333 and 6 (rows ODE-CTRL-*). These are the defaults that the documentation headers of Hairer & Wanner's codes dopri5.f and dop853.f give for WORK(2) to WORK(4); the codes are BSD-style licensed and described in HNW I, and only their documentation comments were read. The controller has **no Lund-stabilisation term (β = 0)**. That is dop853.f's default but **not** dopri5.f's (0.04), so DOPRI5 step sequences differ from dopri5.f with its defaults.
* **Controller arithmetic in f64 for every backend**, from the f64 value of the norm, so the step sequence depends only on computed values.
* Initial step: unless `h0` is given, HNW I §II.4's starting-step algorithm:
  * d₀ = ‖y₀‖ and d₁ = ‖f(t₀, y₀)‖ (scaled norms);
  * h₀ = 0.01·d₀/d₁ (10⁻⁶ if either is below 10⁻⁵);
  * one explicit Euler step, then d₂ = ‖f(t₀ + h₀, y₁) − f(t₀, y₀)‖/h₀;
  * h₁ = (0.01/max(d₁, d₂))^(1/k), with the order exponent **k = 5 for DOPRI5 and k = 8 for DOP853** (the same order as the controller exponent; max(10⁻⁶, 10⁻³h₀) if both d₁ and d₂ are at most 10⁻¹⁵);
  * h = min(100·h₀, h₁).

  These constants are recalled from Hairer's codes and are registered with provenance and re-read in HNW I §II.4 like the rest. *Registered 2026-12-18 (ROADMAP 10.2, rows ODE-START-*):* the page of HNW I has not been re-read; the rows say so. The last step is shortened to land on t_end exactly. Output times are served from the interpolant and never shorten a step.
* *Added 2026-12-18 (ROADMAP 10.2):* StepSizeUnderflow ends a run when a step other than the last has h = 0 or |h| ≤ 16·EPSILON·|t|, with t the step's start (row ODE-CTRL-UNDERFLOW-FACTOR; the comparison is in f64). The last step is the one whose untrimmed size would reach or pass t_end, that is (t + h − t_end)·sign(t_end − t₀) ≥ 0, or the N-th step of a fixed- or frozen-step run. It is shortened to t_end − t and is never tested, however small the remainder; the run then ends at t = t_end exactly. *Amended 2026-12-19 (review of PR #75):* the first registration tested the shortened step, so a run whose steps stop an ulp short of t_end (HO to t_end = 1 with h₀ = h_max = 0.1 in f64) ended with StepSizeUnderflow; row ODE-*-BEHAV-ULP-REMAINDER-*-MISMATCHES now pins Reached. A NaN among the stage values of f ends the run with NanEncountered, and ±∞ among them with NonFiniteValue. f's values are checked before the new state, so ±∞ from f is NonFiniteValue even where the weights turn it into a NaN of y₁. A NaN in the new state is NanEncountered, and ±∞ there is NonFiniteValue.
* *Amended 2026-12-23 (engineering; issue #82, found while checking the scope of PR #81):* in frozen-step mode (`Stepping::Frozen`) the last step is the N-th or, earlier, the first whose size would reach or pass t_end, with the same test as in adaptive mode, (t + h − t_end)·sign(t_end − t₀) ≥ 0 in the backend's arithmetic; it is shortened to t_end − t, the run ends Reached at t_end exactly, and the remaining sizes are not used. Before, only the N-th step was the last, so sign-valid sizes that added up past t_end gave steps beyond t_end and then a last step t_end − t of the wrong sign. A frozen run that replays an adaptive run's accepted sizes is unchanged, because no earlier size of such a run reaches t_end by the same test. Fixed-step mode still takes exactly N steps. Rows ODE-{F64,DD}-BEHAV-FROZEN-{OVERSHOOT, REACH, OVERSHOOT-BACKWARD}-MISMATCHES. No founder decision is taken: the change fixes a wrong result and leaves every run that did not pass t_end unchanged.
* *Amended 2026-12-19 (founder decision, questionnaire after PR #79; open point from the review of PR #76):* in fixed-step mode (`Stepping::Fixed(N)`) a span t_end − t₀ that is not finite in the backend (wider than the largest finite value, for example from −MAX to MAX) ends the run with the new termination **SpanOverflow**, before any evaluation of f, with t = t₀, y unchanged and every counter 0. The fixed step (t_end − t₀)/N is then ±∞ (N ≥ 1), so the run used to end with NanEncountered after the evaluation at t₀ although f returned no NaN. The test is on the span itself, in the backend's arithmetic, after the t_end = t₀ check and before the first evaluation. It applies to fixed-step mode only: an adaptive run computes no span (its last step is t_end − t from a t within one finite step of t_end), and frozen steps are the caller's finite sizes, so neither forms (t_end − t₀)/N; overflows inside a step stay outside the domain (NanEncountered or NonFiniteValue). `Termination` is `#[non_exhaustive]`, so the variant is an addition, not a break, for callers that match with a wildcard. Covered by `a_fixed_step_on_a_span_that_overflows_is_span_overflow` (f64 and double-double, both methods, forward and backward, N = 1, 2, 16, with a finite span of MAX and frozen steps over the same ends as controls) and by one run per method in the digest set ODE, whose pins were re-set by golden change for it.

### Dense output and events (E1; NUM-031)
* DOPRI5: its 4th-order continuous extension. DOP853: its 7th-order continuous extension with three extra stages, evaluated whenever the interpolant is built: with `dense`, and for events and output times (HNW I §II.6, §II.10; *corrected 2026-12-19, review of PR #78:* this said "only when `dense` is set"). Dense output never feeds back into the step. *Amended 2026-12-19 (review of PR #78):* the result does not depend on dense output **when f is well-behaved at the extra nodes**. The three extra stages and the coefficients of the extension are checked like a step's values: a NaN among the extra stages gives `NanEncountered`, else ±∞ among them `NonFiniteValue`, else the same two checks on the coefficients (which also catches an overflow in forming them, as near the overflow threshold); a failed extra evaluation gives `RhsFailed`. Each ends the run at the state before the step, which is not accepted, as a bad value among the main stages does. A run without dense output does not evaluate f at those nodes and may then go on. The extra evaluations are not counted in `rhs_evaluations` (as the model's 12 evaluations per DOP853 step).
* Events: caller functions g(t, y) with a direction filter (rising, falling, both) and a terminal flag. A sign change of g between the ends of an accepted step is bracketed and solved on the interpolant with `ferro-fidelity-roots`' `find_root` (ADR-0009), to a caller time tolerance. Only end-point signs are compared, so an even number of roots inside one step (for example two close crossings) is not detected. The sign test is strict (g₀ < 0 < g₁ or g₀ > 0 > g₁), so a root at which g is exactly 0 at a step end is not reported, neither on that step nor on the next (the 0 becomes the next step's g₀). *Recorded 2026-12-19 (review of PR #75):* how the crate treats g = 0 at a step end is decided in ROADMAP 10.4; the vector rows avoid such roots (no registered crossing falls on a step end). *Recorded 2026-12-19 (ROADMAP 10.4):* the crate implements the strict test as stated: g is evaluated on the states at both ends of each accepted step, a 0 at either end is no sign change, and the 0 is the next step's g₀, so such a root is never reported, a terminal one included. The registered rows do not settle the choice; carrying the last non-zero sign across a 0 (which would report a crossing through 0 at the step end) is an open point for the maintainer. The caller bounds that risk with `h_max`; sampling g inside steps is deferred, and the limitation is documented in the API and registered as a behaviour row. Simultaneous events are reported in order of time, ties by event index. A terminal event ends the run at the located time with the interpolated state and `TerminalEvent`. *Recorded 2026-12-19 (review of PR #78):* the strict test also loses a transversal crossing that lands exactly on a step end (g = 0 there), not only a root of even multiplicity; a half-open convention (a 0 counted on one side) would not lose it, and stays the open point above. A NaN of g at a step end is no sign change either, so a crossing in either step next to it is not reported. A NaN of g inside the step stops the location: the event is reported at the middle of the last bracket with known signs (the whole step when g gave NaN at an end of the interpolant), not at the root finder's end of that bracket. The time tolerance is `find_root`'s absolute tolerance with relative tolerance 0 (EPSILON·|t| still applies as its floor). **Order within an accepted step:** the observer's `accepted`, then the output times up to the step's end (or up to the terminal event, those after it dropped), then the event reports; an output time later than an event of the same step is served before that event's report. Output times before t₀ are skipped. **API changes before 0.1** (accepted in the review of PR #78): the observer trait is generic over the backend, `StepObserver<T>`, and `Stepping` lost `Eq` (its `Frozen` variant holds f64 step sizes).

### Variational augmentation (C1; NUM-032)
* Φ′ = J Φ, Φ(t₀) = I, and S′ = J S + ∂f/∂p, with J = ∂f/∂y from the caller's `Jacobian`. These are integrated with the same stages and the same accepted steps as y. **For the accepted step sequence treated as fixed**, the result is the exact derivative of the numerical solution with respect to y₀ and p (internal differentiation; HNW I §I.14, Bock 1981; section to be confirmed). The dependence of the adaptive step sizes on y₀ and p is not differentiated. For a fit this is the usual choice: it is consistent with the trajectory and smooth while the step sequence does not change.
* **Sensitivities at an event.** When an event defines a surface, t_e depends on y₀. The full derivative of the state at the event is then dy(t_e)/dy₀ = Φ(t_e, t₀) + f(t_e, y(t_e)) ∂t_e/∂y₀, where:
  * f is the right-hand side of the system, so the state derivative at t_e;
  * ∂t_e/∂y₀ = −(∂g/∂y · Φ(t_e, t₀)) / (dg/dt);
  * dg/dt is the total derivative ∂g/∂t + ∂g/∂y · f(t_e, y(t_e)), which must not vanish (a grazing crossing).

  Parameters follow the same pattern with S in place of Φ. The first set reports Φ and S at t_e **as integrated**, uncorrected, for both event kinds:
  * for a **terminal** event, on the returned state;
  * for a **non-terminal** event, with the event report, while the integration continues with the uncorrected Φ.

  The correction is the caller's; FerroAstro applies it (its ADR-0020). Providing it here, with f(t_e, y(t_e)) and dg/dt in the event report so the caller need not re-evaluate them, is deferred.
* **Excluded from the error norm by default**, so asking for sensitivities leaves y bit-identical (NUM-033). `Included` controls their accuracy at the cost of a different step sequence. Dense output and checkpoints cover Φ and S (the interpolant spans the whole augmented state; tested at output times and events against y′ = −y, where Φ equals y, and y′ = p, where S equals y, bit for bit).
* How the Jacobian is obtained (closed form, automatic differentiation, differences) is the caller's concern. ferro-fidelity checks the augmentation on problems with known Jacobians.

### Coefficients
DOPRI5's coefficients are rationals, built in each backend from integer numerator and denominator. DOP853's are irrational. The 30-digit decimals of the permissively licensed table (SciPy, BSD-3) of Hairer's published coefficients, the same source as FerroAstro's `tools/abm_dp8.py`, are **accurate only to about 10⁻³⁰**. That is enough for f64 but not for double-double, whose unit roundoff is about 10⁻³² (2⁻¹⁰⁴ as `Real::EPSILON`). The generator under `tools/vectors_gen/` therefore works as follows:
* It fixes the method's free parameters from the published construction (Prince & Dormand 1981; HNW I §II.10), exactly or as closed forms such as those involving √6.
* It solves the remaining coefficients from the order conditions in at least 50-digit arithmetic, starting from the 30-digit values.
* It checks that the result agrees with those values to their 30 digits.
* It rounds once to normalised double-word pairs.

*Amended 2026-12-18 (ROADMAP 10.2, finding of 10.1, review of PR #73):* the 30-digit check holds for the stages 2 to 12, the weights b and the error weights (each refined value within one unit in the last digit of its decimal). It does **not** hold for the three extra stages of the continuous extension (stages 14 to 16) and the dense-output matrix D. Their published decimals are consistent with the order conditions only to about 1.6·10⁻²⁸ of the largest entry of their row, and several end in zeros. The conditions also leave 3 free directions in the main stages and 2 in the dense part. The generator therefore takes the **minimum-norm consistent point**, the consistent table nearest the decimals in relative variables. That is a property of the generator, not Hairer's published values. These rows are checked against the decimals to **10⁻²⁷ relative to the largest entry of their row**, not to 30 digits. The rows ODE-COEF-DOP853-DENSE-ROW-AGREE, -DECIMAL-MISMATCHES and -FREE-DIRECTIONS-* of `tests/vectors/ode.toml` register this. The high words, and so the f64 results, are unaffected at binary64 resolution. The double-double low words of the dense coefficients are those of the minimum-norm point.

Before the table is committed, the same generator verifies, in at least 50-digit arithmetic:
* the Butcher order conditions of the main and embedded weights;
* the row-sum conditions;
* the order conditions of the continuous extensions.

FerroAstro's private DOP853 table then moves here, and its ABM start-up uses this crate's table. FerroAstro's table holds pairs rounded from the 30-digit decimals, so the high words, and with them FerroAstro's f64 results, are expected to agree with this crate's; that is checked, not assumed. The low words, and FerroAstro's double-double results, may differ once the table is refined. FerroAstro's ADR-0020 states that consequence and how its bit-identity gate handles it.

### Determinism (NUM-033)
NUM-006's rules: round-to-nearest-even, no fast-math, no reassociation, FMA only where written, fixed stage and summation order, no CPU-feature dispatch, exact constants. The step sequence, every state, the interpolant, the sensitivities and every result field are bit-identical across targets for a deterministic f. Requesting dense output, output times, non-terminal events or (with the default) sensitivities does not change the step sequence or y (dense output, output times and events: when f is well-behaved at DOP853's extra nodes; see Dense output and events). A digest set ODE pins all of it when the crate lands.

### Evidence (to be pre-registered in `tests/vectors/ode.toml` before any Rust)
* **Coefficients:** residuals of the order conditions below a registered bound (generator, TST-006).
* **Order:** observed global order 5 and 8 in fixed-step mode, and the continuous extensions' orders 4 and 7, on y″ = −y written as a first-order system (closed form), each within a registered window.
* **Accuracy and tolerance proportionality:** for each registered problem, the global error at t_end against a reference stays within a registered factor of the tolerance, and the slope of log error against log tolerance stays in a registered band. The problems are:
  * candidate non-stiff test problems from Hairer, Nørsett & Wanner's numerical comparisons, recalled as the Arenstorf orbit AREN, Pleiades PLEI, the rigid-body Euler equations EULR, the Brusselator BRUS and Lorenz LRNZ over a short span. Neither the list nor its section in HNW I has been checked against the book; both are fixed when the vectors are registered, and no row rests on them before that. *Amended 2026-12-18 (ROADMAP 10.2):* the book was not checked. The three nonlinear problems are registered as **LORENZ** (Lorenz 1963), **BRUSSEL** (the Brusselator of Prigogine & Lefever 1968) and **RIGID** (Euler's free rigid-body equations). Each is stated by its own literature, with parameters, spans and initial values chosen by the generator. None claims to be HNW I's published problem, and their references come from `mpmath.odefun`. AREN and PLEI are left out as orbit problems (ADR-0001 as amended);
  * linear systems y′ = A y with closed-form exp(A t);
  * scalar problems with closed forms.

  References come from closed forms or from mpmath at high precision (`mpmath.odefun`, BSD-3), generated under `tools/vectors_gen/`.
* **Events:** roots of g on problems with closed-form crossing times, located within the time tolerance.
* **Sensitivities:** Φ against exp(A (t − t₀)) for the linear systems; ∂y/∂ω for the harmonic oscillator against its closed form; composition Φ(t₂, t₀) = Φ(t₂, t₁) Φ(t₁, t₀) and det Φ = 1 for Hamiltonian problems; and Φ against forward differences of the numerical solution with the step sequence frozen. Each within a registered band.
* **Behaviour:** budgets, rejection limits, step-size underflow, NaN and ±∞ from f, a failing rhs, invalid tolerances, t_end = t₀, backward integration, each with its exact termination.
* **Determinism:** digest set ODE (f64 and double-double), also in the `digest (aarch64)` job; bit-identical y with and without dense output, events and sensitivities.
* **Calibration:** targets and windows are calibrated on a model in mpmath at 53 and 106 bits, as for ADR-0010, committed with its hash. They are engineering targets, not published counts. *Amended 2026-12-19 (golden change of the -FD-ERR rows, ROADMAP 10.4):* a band calibrated on a forward difference of the numerical solution adds a rounding floor to the margin on the model's value, because the difference divides the rounding of y by δ and the model's value is then one draw of that noise. The band is 4 times the model's value plus 2 √N · EPSILON · Y / δ, rounded up to two significant digits. N is the number of accepted steps, Y the largest |yᵢ| at which the frozen run evaluates f, and EPSILON the backend's. The rule assumes independent roundings that add like a random walk in each of the two runs, propagated with a factor of order 1. The generator mode `vectors_gen ode-fd-check` re-measures what the rows record: the spread with the model's starting step moved by ±4 ulps, and the detection of one wrong Jacobian entry.

FerroAstro adds its own orbit evidence on top (Kepler orbits, Goodyear's two-body partials, Hipparchus/Orekit through its oracle image); that lives in FerroAstro (its NUM-026 to NUM-029).

### Consequences
* Good: one general ODE implementation for every institute project, with the same reproducibility and evidence discipline as roots and quadrature.
* Good: sensitivities are consistent with the numerical solution, and the solution is unchanged by asking for them.
* Good: deferred methods have triggers; the stiff family waits for a linear solver.
* Bad: FerroAstro reaches fixes only through a SHA-bump PR (FerroAstro ADR-0017); its M5 depends on this step.
* Bad: a caller-slice API is less convenient than owned buffers; `workspace_len` and a checkpoint type are extra surface.
* Bad: with the default (sensitivities excluded from the error norm), the accuracy of Φ and S is not controlled. It is measured on the registered problems and reported, and a caller who needs it controlled selects `Included`.
* Neutral: the controller runs in f64 even for double-double; only the step choice is in f64, the solution carries the backend's precision.

### Confirmation
Today, review: this ADR, the ADR-0001 amendment and NUM-030 to NUM-033 land before any vector or code. Then, in order: the generator and its pytest checks (TST-006); the vector file `tests/vectors/ode.toml` (TST-002); the crate with `tools/check_layers.py` placing it in L2 (DEP-005); tests citing NUM-030 to NUM-033 against the registered rows; the wasm32 builds; the ODE digest set in the `digest (aarch64)` job. API and DEP requirements for the crate (result types, `no_std`, dependencies) are added with the vector file, as ADR-0010 did with API-004 and DEP-010.

## Pros and Cons of the Options

### A. First methods
* A1 (chosen). Good: the smallest set that covers low and high accuracy with dense output, and is the carrier for sensitivities. Bad: no independent second family until GBS lands.
* A2. Good: cross-check families from the start. Bad: three times the work before a consumer needs it.
* A3. Bad: needs LU and sparse linear algebra that do not exist here.

### B. Error norm and controller
* B1 (chosen). Good: the textbook convention that the reference codes and Hipparchus also use, so oracle comparisons mean something. Bad: none significant.
* B2. Bad: differs from the reference convention; one bad component dominates.
* B3. Good: smoother step sequences. Bad: one more tuned state; deferred until measured.

### C. Sensitivities
* C1 (chosen). Good: the solution is unchanged; the derivatives are those of the numerical map. Bad: the sensitivities' own accuracy is not controlled by default.
* C2. Good: controlled sensitivity accuracy. Bad: asking for sensitivities changes the solution.
* C3. Good: smaller crate. Bad: every consumer re-implements the augmentation and its storage layout.

### D. Storage
* D1 (chosen). Good: `no_std`, wasm32, no hidden allocation, as quad. Bad: caller sizing.
* D2. Good: convenience. Bad: an `alloc` dependency for an L2 crate that otherwise does not need it.

### E. Event root finding
* E1 (chosen). Good: reuses a solver with stated termination and bounds. Bad: a same-layer edge.
* E2. Good: no edge. Bad: a second root finder without ADR-0009's guarantees.

## More Information
Literature (implementation sources; bibliographic details are recalled and are checked at registration; HNW section numbers other than §II.10 are to be confirmed):
* Hairer, Nørsett & Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed., Springer 1993 (HNW I): §I.14, §II.4, §II.6, §II.9, §II.10, Ch. III.
* Hairer & Wanner, *Solving Ordinary Differential Equations II*, 2nd ed., Springer 1996 (HNW II): Ch. V.
* Dormand & Prince 1980, J. Comput. Appl. Math. 6, 19–26; Prince & Dormand 1981, J. Comput. Appl. Math. 7, 67–75.
* Gragg 1965, SIAM J. Numer. Anal. 2, 384–403; Bulirsch & Stoer 1966, Numer. Math. 8, 1–13; Nordsieck 1962, Math. Comp. 16, 22–49.
* Hindmarsh 1983, "ODEPACK, a systematized collection of ODE solvers", *Scientific Computing* (IMACS), 55–64; Radhakrishnan & Hindmarsh 1993, LLNL report UCRL-ID-113855; Petzold 1983, SIAM J. Sci. Stat. Comput. 4, 136–148.
* Gustafsson 1991, ACM Trans. Math. Softw. 17, 533–554; Bock 1981 (internal numerical differentiation).
* SciPy (BSD-3) `dop853_coefficients.py`, as a transcription source for the DOP853 table only, verified independently.

Open points for the maintainer (recommendations, not decisions): GBS as the second family. *Decided 2026-12-13 (founder):* ROADMAP step 10 comes before steps 8 and 9, because FerroAstro M5 depends on it.
