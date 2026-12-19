// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The driver of DOPRI5 and DOP853: input checks, the starting step, the explicit Runge–Kutta
//! step, the error norm and the step-size controller of ADR-0012 (NUM-030, API-009).

use crate::scheme::{Estimator, Scheme, scheme};
use crate::tableau::Term;
use crate::types::{
    AcceptedStep, DEFAULT_MAX_STEPS, DOP853_E3_WEIGHT, Method, OdeResult, Options, RhsStatus,
    StepObserver, Stepping, System, Termination, Tolerance, UNDERFLOW_FACTOR, start,
};
use ferro_fidelity_real::Real;

/// The length of the workspace slice [`integrate`] needs for `method` and dimension `n`:
/// `(s + 3)·n` with `s` = [`Method::stages`] (the stages, the new state, and two scratch
/// vectors). Saturates at `usize::MAX`. ROADMAP 10.4 adds dense output and sensitivities to it.
#[must_use]
pub const fn workspace_len(method: Method, n: usize) -> usize {
    (method.stages() + 3).saturating_mul(n)
}

/// `out = Σⱼ cⱼ·kⱼ` per component, the terms in table order (ascending `j`), each sum started
/// from 0; `k` holds the stages contiguously, `n` values each.
fn combine<T: Real>(terms: &[Term], k: &[T], n: usize, out: &mut [T]) {
    for o in out.iter_mut() {
        *o = T::ZERO;
    }
    for &(j, hi, lo) in terms {
        let c = T::from_parts(hi, lo);
        if let Some(kj) = k.get(j * n..(j + 1) * n) {
            for (o, &v) in out.iter_mut().zip(kj) {
                *o += c * v;
            }
        }
    }
}

/// The scaled RMS norm `√((1/n) Σᵢ (s·eᵢ/scᵢ)²)`, `scᵢ = absᵢ + relᵢ·max(|y₀ᵢ|, |y₁ᵢ|)`, formed in
/// `T` and returned as the nearest f64 (`s` = 1 when `scale` is `None`).
fn norm<T: Real>(e: &[T], y0: &[T], y1: &[T], tol: &Tolerance<'_, T>, scale: Option<T>) -> f64 {
    let mut acc = T::ZERO;
    let mut m = T::ZERO;
    for (i, ((&ei, &a), &b)) in e.iter().zip(y0).zip(y1).enumerate() {
        let atol = tol.abs.at(i).unwrap_or(T::ZERO);
        let rtol = tol.rel.at(i).unwrap_or(T::ZERO);
        let sc = atol + rtol * Real::max(Real::abs(a), Real::abs(b));
        let ei = scale.map_or(ei, |s| s * ei);
        let q = ei / sc;
        acc += q * q;
        m += T::ONE;
    }
    Real::to_f64(Real::sqrt(acc / m))
}

/// True when every value is finite.
fn all_finite<T: Real>(v: &[T]) -> bool {
    v.iter().all(|x| Real::is_finite(*x))
}

/// True when some value is NaN.
fn any_nan<T: Real>(v: &[T]) -> bool {
    v.iter().any(|x| Real::is_nan(*x))
}

/// True for a valid optional magnitude: non-negative (positive if `positive`), not NaN.
fn valid_magnitude(v: Option<f64>, positive: bool) -> bool {
    v.is_none_or(|x| !x.is_nan() && if positive { x > 0.0 } else { x >= 0.0 })
}

/// Every input check of API-009 that needs no evaluation of `f`.
fn inputs_valid<T: Real>(n: usize, t0: T, y: &[T], t_end: T, opts: &Options<'_, T>) -> bool {
    let tol_ok = opts.tol.abs.valid(n) && opts.tol.rel.valid(n);
    let ends_ok = Real::is_finite(t0) && Real::is_finite(t_end);
    let h0_ok = opts
        .h0
        .is_none_or(|h| h.is_finite() && h != 0.0 && (t_end == t0 || (h > 0.0) == (t_end > t0)));
    let bounds_ok = valid_magnitude(opts.h_min, false)
        && valid_magnitude(opts.h_max, true)
        && match (opts.h_min, opts.h_max) {
            (Some(lo), Some(hi)) => lo <= hi,
            _ => true,
        };
    let fixed_ok = opts.stepping != Stepping::Fixed(0);
    n > 0 && y.len() == n && tol_ok && ends_ok && all_finite(y) && h0_ok && bounds_ok && fixed_ok
}

/// The workspace split into its parts.
struct Work<'w, T> {
    /// The stages, `s·n` values.
    k: &'w mut [T],
    /// The new state.
    y1: &'w mut [T],
    /// Scratch: stage inputs and the first error combination.
    tmp: &'w mut [T],
    /// Scratch: the second error combination (DOP853).
    tmp2: &'w mut [T],
}

fn split<T>(ws: &mut [T], s: usize, n: usize) -> Option<Work<'_, T>> {
    let (k, rest) = ws.split_at_mut_checked(s.checked_mul(n)?)?;
    let (y1, rest) = rest.split_at_mut_checked(n)?;
    let (tmp, rest) = rest.split_at_mut_checked(n)?;
    let (tmp2, _) = rest.split_at_mut_checked(n)?;
    Some(Work { k, y1, tmp, tmp2 })
}

/// The run's mutable bookkeeping.
struct Counters<T> {
    t: T,
    accepted: u32,
    rejected: u32,
    evals: u32,
    h_last: T,
    err_last: f64,
}

impl<T: Real> Counters<T> {
    fn finish(&self, termination: Termination) -> OdeResult<T> {
        OdeResult {
            t: self.t,
            steps_accepted: self.accepted,
            steps_rejected: self.rejected,
            rhs_evaluations: self.evals,
            h_last: self.h_last,
            error_norm_last: self.err_last,
            termination,
        }
    }
}

/// HNW I §II.4's starting step as ADR-0012 states it (rows ODE-START-*), in f64 from the norms;
/// one evaluation of `f` (into stage slot 1). `Err` when that evaluation fails.
#[allow(
    clippy::too_many_arguments,
    reason = "the quantities of HNW I's algorithm and the workspace parts"
)]
fn starting_step<T: Real, S: System<T>>(
    sys: &mut S,
    t0: T,
    y0: &[T],
    dir: f64,
    opts: &Options<'_, T>,
    w: &mut Work<'_, T>,
    n: usize,
    c: &mut Counters<T>,
) -> Result<f64, Termination> {
    let (f0, rest) = w.k.split_at_mut(n);
    let f1 = rest.get_mut(..n).ok_or(Termination::InvalidInput)?;
    let d0 = norm(y0, y0, y0, &opts.tol, None);
    let d1 = norm(f0, y0, y0, &opts.tol, None);
    let mut h0 = if d0 < start::D_THRESHOLD || d1 < start::D_THRESHOLD {
        start::H0_SMALL
    } else {
        start::H0_FRACTION * d0 / d1
    };
    if let Some(hmax) = opts.h_max {
        h0 = h0.min(hmax);
    }
    let step = T::from_f64(dir * h0);
    for ((u, &y), &f) in w.tmp.iter_mut().zip(y0).zip(f0.iter()) {
        *u = y + step * f;
    }
    c.evals = c.evals.saturating_add(1);
    if sys.rhs(t0 + step, w.tmp, f1) == RhsStatus::Failed {
        return Err(Termination::RhsFailed);
    }
    for ((d, &a), &b) in w.tmp2.iter_mut().zip(f1.iter()).zip(f0.iter()) {
        *d = a - b;
    }
    let d2 = norm(w.tmp2, y0, y0, &opts.tol, None) / h0;
    let big = d1.max(d2);
    let h1 = if big <= start::D_ZERO {
        start::H1_FLOOR.max(h0 * start::H1_FALLBACK)
    } else {
        Real::powf(
            start::H1_FRACTION / big,
            1.0 / f64::from(opts.method.order()),
        )
    };
    let mut h = (start::GROWTH * h0).min(h1);
    if let Some(hmax) = opts.h_max {
        h = h.min(hmax);
    }
    Ok(dir * h)
}

/// One attempted step: the stages, the new state in `w.y1` and the first-same-as-last stage.
/// `Err` when `f` reports failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the step's whole context: system, scheme, state, times and workspace"
)]
fn attempt<T: Real, S: System<T>>(
    sys: &mut S,
    sch: &Scheme,
    t: T,
    y: &[T],
    h: T,
    t_new: T,
    w: &mut Work<'_, T>,
    n: usize,
    c: &mut Counters<T>,
) -> Result<(), Termination> {
    let last = sch.stages - 1;
    for (i, row) in (1..last).zip(sch.a) {
        let (done, cur) = w.k.split_at_mut(i * n);
        let ki = cur.get_mut(..n).ok_or(Termination::InvalidInput)?;
        combine(row, done, n, w.tmp);
        for (u, &v) in w.tmp.iter_mut().zip(y) {
            *u = v + h * *u;
        }
        let ci = sch
            .c
            .get(i)
            .map_or(T::ZERO, |&(hi, lo)| T::from_parts(hi, lo));
        c.evals = c.evals.saturating_add(1);
        if sys.rhs(t + ci * h, w.tmp, ki) == RhsStatus::Failed {
            return Err(Termination::RhsFailed);
        }
    }
    let (done, cur) = w.k.split_at_mut(last * n);
    let kl = cur.get_mut(..n).ok_or(Termination::InvalidInput)?;
    combine(sch.b, done, n, w.y1);
    for (u, &v) in w.y1.iter_mut().zip(y) {
        *u = v + h * *u;
    }
    c.evals = c.evals.saturating_add(1);
    if sys.rhs(t_new, w.y1, kl) == RhsStatus::Failed {
        return Err(Termination::RhsFailed);
    }
    Ok(())
}

/// The error norm of the attempted step (ADR-0012, Error control), in f64.
fn error_norm<T: Real>(
    sch: &Scheme,
    y: &[T],
    h: T,
    w: &mut Work<'_, T>,
    n: usize,
    tol: &Tolerance<'_, T>,
) -> f64 {
    match sch.estimator {
        Estimator::Dopri5(weights) => {
            combine(weights, w.k, n, w.tmp);
            norm(w.tmp, y, w.y1, tol, Some(h))
        }
        Estimator::Dop853 { e5, e3 } => {
            combine(e5, w.k, n, w.tmp);
            combine(e3, w.k, n, w.tmp2);
            let n5 = norm(w.tmp, y, w.y1, tol, None);
            let n3 = norm(w.tmp2, y, w.y1, tol, None);
            let den = n5 * n5 + DOP853_E3_WEIGHT * n3 * n3;
            if den == 0.0 {
                0.0
            } else {
                Real::abs(Real::to_f64(h)) * n5 * n5 / Real::sqrt(den)
            }
        }
    }
}

/// The check of `f`'s values and the new state after a step (ADR-0012 as amended 2026-12-18): a
/// NaN anywhere among the stage values first, then `±∞` anywhere among them, then a NaN, then
/// `±∞`, in the new state.
fn bad_values<T: Real>(k: &[T], y1: &[T]) -> Option<Termination> {
    for v in [k, y1] {
        if any_nan(v) {
            return Some(Termination::NanEncountered);
        }
        if !all_finite(v) {
            return Some(Termination::NonFiniteValue);
        }
    }
    None
}

/// Integrate `y′ = f(t, y)` from `t0` to `t_end` with DOPRI5 or DOP853 (ADR-0012; NUM-030,
/// API-009).
///
/// `y` holds `y(t0)` on entry (length [`System::dim`]) and on return the state at the result's
/// `t`: `t_end` when the run is [`Termination::Reached`], else the last accepted state. `ws` is
/// caller storage of at least [`workspace_len`]`(opts.method, n)` values; its contents on return
/// are unspecified. `obs` sees every accepted and rejected step. The function never panics and
/// never allocates; every outcome is in the result's [`Termination`].
///
/// **Inputs.** [`Termination::InvalidInput`], before any evaluation of `f`, for: `n = 0`; `y`,
/// a per-component tolerance or `ws` of the wrong length (`ws` may be longer); a negative or NaN
/// tolerance; a NaN or infinite `t0`, `t_end` or `y`; an `h0` that is NaN, infinite, zero or of
/// the wrong sign; a NaN or negative `h_min`, a NaN or non-positive `h_max`, `h_min > h_max`;
/// [`Stepping::Fixed`]`(0)`. Then `t_end = t0` gives [`Termination::Reached`] with no evaluation
/// and `y` unchanged, and `t_end < t0` integrates backward.
///
/// **Steps.** The first step is `h0` (limited to `h_max`) or HNW I's starting step. A step is
/// accepted when its error norm is at most 1, and the next size comes from the [`Controller`]
/// of the method in f64, limited to `h_max` after an accepted step; every step size is a
/// binary64 number, except the last, which is shortened to `t_end − t` in `T` to land on `t_end`
/// exactly. The last step is the one whose untrimmed size would reach or pass `t_end` (or the
/// `N`-th in fixed-step mode); it is **never** tested for underflow, however small. Any other
/// step with `h = 0`, `|h| ≤ 16·EPSILON·|t|` (compared in f64, `t` its start) or `|h| < h_min`
/// ends the run with [`Termination::StepSizeUnderflow`]. The step budget counts accepted steps.
///
/// **Values.** All stages of a step are evaluated, then a NaN anywhere among `f`'s values of the
/// step gives [`Termination::NanEncountered`], else `±∞` among them
/// [`Termination::NonFiniteValue`], else the same two checks on the new state.
///
/// **Error bound and domain** (AGENTS.md rule 3). The error control is local: each accepted step
/// keeps the estimate of its local error within the tolerances (scaled RMS norm ≤ 1). The global
/// error is not bounded a priori; on the registered problems of `tests/vectors/ode.toml` (smooth
/// non-stiff systems over moderate spans) it stays within each run's registered bound on
/// `error / tol` (rows `ODE-*-T*-ERR`, 4 times the model's value: bounds from about 0.008 to 77 in
/// f64 and 0.07 to 77 in double-double; the f64 runs measure about 0.002 to 19), and it shrinks
/// in proportion to the tolerance (rows `ODE-*-SLOPE`), down to tolerances of about `10⁻¹²` in f64
/// and `10⁻²⁴` in double-double. Domain: explicit, non-stiff problems with `f` smooth along the
/// solution; stiff problems are integrated correctly but with very many steps, and near a
/// singularity the steps collapse and the run ends with [`Termination::StepSizeUnderflow`].
/// Tolerances below about `100·EPSILON` relative give no further accuracy. Values near the
/// overflow threshold are outside the domain; scale such problems. There an overflow inside a
/// step may end the run with [`Termination::NanEncountered`] although `f` returned no NaN (for
/// example the fixed step `(t_end − t0)/N` of a span wider than the largest finite value is
/// infinite, and the run ends before its first step), and DOP853 may stop where DOPRI5 reaches
/// `t_end`. No registered row covers this edge.
///
/// [`Controller`]: crate::Controller
///
/// ```
/// use ferro_fidelity_ode::{
///     Method, NoObserver, Options, RhsStatus, Termination, Tolerance, from_fn, integrate,
///     workspace_len,
/// };
///
/// // y' = -y, y(0) = 1, to t = 1 with DOP853.
/// let mut sys = from_fn(1, |_t: f64, y: &[f64], dy: &mut [f64]| {
///     dy[0] = -y[0];
///     RhsStatus::Ok
/// });
/// let mut y = [1.0];
/// let opts = Options::new(Method::Dop853, Tolerance::scalar(1e-12, 1e-12));
/// let mut ws = vec![0.0; workspace_len(Method::Dop853, 1)];
/// let r = integrate(&mut sys, 0.0, &mut y, 1.0, &opts, &mut ws, &mut NoObserver);
/// assert_eq!(r.termination, Termination::Reached);
/// assert_eq!(r.t, 1.0);
/// assert!((y[0] - (-1.0_f64).exp()).abs() < 1e-11);
/// assert!(r.steps_accepted > 0 && r.rhs_evaluations > 12 * r.steps_accepted);
/// assert!(r.error_norm_last <= 1.0);
/// ```
#[allow(
    clippy::too_many_lines,
    reason = "one loop of ADR-0012's algorithm, kept in one place to read against the model"
)]
pub fn integrate<T: Real, S: System<T>>(
    sys: &mut S,
    t0: T,
    y: &mut [T],
    t_end: T,
    opts: &Options<'_, T>,
    ws: &mut [T],
    obs: &mut impl StepObserver<T>,
) -> OdeResult<T> {
    let mut c = Counters {
        t: t0,
        accepted: 0,
        rejected: 0,
        evals: 0,
        h_last: T::ZERO,
        err_last: 0.0,
    };
    let n = sys.dim();
    let sch = scheme(opts.method);
    if !inputs_valid(n, t0, y, t_end, opts) || ws.len() < workspace_len(opts.method, n) {
        return c.finish(Termination::InvalidInput);
    }
    let Some(mut w) = split(ws, sch.stages, n) else {
        return c.finish(Termination::InvalidInput);
    };
    if t_end == t0 {
        return c.finish(Termination::Reached);
    }
    let forward = t_end > t0;
    let dir = if forward { 1.0 } else { -1.0 };
    let ctl = opts.method.controller();
    let max_steps = opts.max_steps.unwrap_or(DEFAULT_MAX_STEPS);
    let eps = Real::to_f64(T::EPSILON);

    c.evals = 1;
    {
        let Some(f0) = w.k.get_mut(..n) else {
            return c.finish(Termination::InvalidInput);
        };
        if sys.rhs(t0, y, f0) == RhsStatus::Failed {
            return c.finish(Termination::RhsFailed);
        }
    }
    let fixed = if let Stepping::Fixed(steps) = opts.stepping {
        Some(steps)
    } else {
        None
    };
    let mut h: f64 = if let Some(steps) = fixed {
        Real::to_f64((t_end - t0) / T::from_f64(f64::from(steps)))
    } else if let Some(h0) = opts.h0 {
        opts.h_max.map_or(h0, |hmax| dir * h0.abs().min(hmax))
    } else {
        match starting_step(sys, t0, y, dir, opts, &mut w, n, &mut c) {
            Ok(h) => h,
            Err(term) => return c.finish(term),
        }
    };

    let mut rejected_last = false;
    let mut consecutive: u32 = 0;
    loop {
        if c.accepted >= max_steps {
            return c.finish(Termination::StepBudget);
        }
        let t = c.t;
        let last = if let Some(steps) = fixed {
            c.accepted.saturating_add(1) == steps
        } else {
            let reach = t + T::from_f64(h) - t_end;
            if forward {
                reach >= T::ZERO
            } else {
                reach <= T::ZERO
            }
        };
        let step = if last {
            // The last step lands on t_end exactly and is never tested for underflow, however
            // small t_end − t is (ADR-0012 as amended 2026-12-19; ODE-*-BEHAV-ULP-REMAINDER-*).
            t_end - t
        } else {
            let too_small = h == 0.0
                || h.abs() <= UNDERFLOW_FACTOR * eps * Real::to_f64(t).abs()
                || opts.h_min.is_some_and(|lo| h.abs() < lo);
            if too_small {
                return c.finish(Termination::StepSizeUnderflow);
            }
            T::from_f64(h)
        };
        let t_new = if last { t_end } else { t + step };
        if let Err(term) = attempt(sys, &sch, t, y, step, t_new, &mut w, n, &mut c) {
            return c.finish(term);
        }
        if let Some(term) = bad_values(w.k, w.y1) {
            return c.finish(term);
        }
        let err = if fixed.is_some() {
            0.0
        } else {
            error_norm(&sch, y, step, &mut w, n, &opts.tol)
        };
        if !ctl.accepts(err) {
            c.rejected = c.rejected.saturating_add(1);
            consecutive = consecutive.saturating_add(1);
            obs.rejected(t, step, err);
            if opts
                .max_consecutive_rejections
                .is_some_and(|limit| consecutive >= limit)
            {
                return c.finish(Termination::RejectionLimit);
            }
            h = Real::to_f64(step) * ctl.rejected_factor(err);
            rejected_last = true;
            continue;
        }
        consecutive = 0;
        y.copy_from_slice(w.y1);
        // First same as last: the stage at the new point is the next step's first stage.
        let s = sch.stages;
        w.k.copy_within((s - 1) * n..s * n, 0);
        c.t = t_new;
        c.accepted = c.accepted.saturating_add(1);
        c.h_last = step;
        c.err_last = err;
        obs.accepted(&AcceptedStep {
            t_start: t,
            h: step,
            t: t_new,
            y,
            error_norm: err,
        });
        if last {
            return c.finish(Termination::Reached);
        }
        if fixed.is_none() {
            h *= ctl.accepted_factor(err, rejected_last);
            if let Some(hmax) = opts.h_max {
                if h.abs() > hmax {
                    h = dir * hmax;
                }
            }
        }
        rejected_last = false;
    }
}
