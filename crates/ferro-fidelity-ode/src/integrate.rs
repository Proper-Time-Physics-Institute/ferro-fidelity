// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The driver of DOPRI5 and DOP853: input checks, the starting step, the explicit Runge–Kutta
//! step, the error norm and the step-size controller of ADR-0012 (NUM-030, API-009); the
//! continuous extensions, output times and events (NUM-031); the variational augmentation
//! (NUM-032); checkpoints and resumption (API-009, NUM-033).

use crate::scheme::{Estimator, Scheme, scheme};
use crate::tableau::Term;
use crate::types::{
    AcceptedStep, Checkpoint, DEFAULT_MAX_STEPS, DOP853_E3_WEIGHT, Direction, EventReport,
    Interpolant, Jacobian, Method, OdeResult, Options, RhsStatus, Sensitivities, SensitivityNorm,
    StepObserver, Stepping, System, Termination, Tolerance, UNDERFLOW_FACTOR, start,
};
use ferro_fidelity_real::Real;

/// The number of stage slots of `method`: the stages of a step (the first-same-as-last one
/// included) and, for DOP853, the three extra stages of its continuous extension (7 and 16).
const fn stage_slots(method: Method) -> usize {
    match method {
        Method::Dopri5 => 7,
        Method::Dop853 => 16,
    }
}

/// The number of terms `F₀, F₁, …` of the nested continuous extension (4 and 7).
const fn dense_terms(method: Method) -> usize {
    match method {
        Method::Dopri5 => 4,
        Method::Dop853 => 7,
    }
}

/// The number of values of `Φ` and `S` for dimension `n` and `n_params` parameters (0 without
/// sensitivities; `n·n` for [`Sensitivities::Stm`]; `n·n + n·n_params` for
/// [`Sensitivities::StmAndParams`]); `None` on overflow.
const fn sens_len(n: usize, sens: Sensitivities, n_params: usize) -> Option<usize> {
    match sens {
        Sensitivities::None => Some(0),
        Sensitivities::Stm => n.checked_mul(n),
        Sensitivities::StmAndParams => match (n.checked_mul(n), n.checked_mul(n_params)) {
            (Some(a), Some(b)) => a.checked_add(b),
            _ => None,
        },
    }
}

/// The workspace length for [`workspace_len_sensitivities`]; `None` on overflow.
const fn ws_len(method: Method, n: usize, sens: Sensitivities, n_params: usize) -> Option<usize> {
    let Some(extra) = sens_len(n, sens, n_params) else {
        return None;
    };
    let Some(big) = n.checked_add(extra) else {
        return None;
    };
    // stages, z, y1, two scratch vectors, y0 and the dense terms, the interpolation buffer
    let per = stage_slots(method) + 4 + dense_terms(method) + 1 + 1;
    let Some(main) = big.checked_mul(per) else {
        return None;
    };
    let jac = match sens {
        Sensitivities::None => Some(0),
        _ => match (n.checked_mul(n), n.checked_mul(n_params)) {
            (Some(a), Some(b)) => a.checked_add(b),
            _ => None,
        },
    };
    match jac {
        Some(j) => main.checked_add(j),
        None => None,
    }
}

/// The length of the workspace slice [`integrate`] and [`resume`] need for `method` and dimension
/// `n`: `(s + 10)·n` for DOPRI5 (`s = 7`, so `17·n`) and `(s + 13)·n` for DOP853 (`s` = 16 stage
/// slots with the three extra stages of the continuous extension, so `29·n`): the stages, the
/// state, the new state, two scratch vectors, the continuous extension and an interpolation
/// buffer. The same length serves runs with and without dense output, events and output times.
/// Saturates at `usize::MAX`.
#[must_use]
pub const fn workspace_len(method: Method, n: usize) -> usize {
    workspace_len_sensitivities(method, n, Sensitivities::None, 0)
}

/// The length of the workspace slice [`integrate_sensitivities`] and [`resume_sensitivities`] need
/// for `method`, dimension `n`, the variational equations `sens` and the system's
/// [`Jacobian::n_params`] `n_params`: [`workspace_len`] for the augmented dimension
/// `N = n + n·n (+ n·n_params with StmAndParams)`, plus `n·n + n·n_params` for the Jacobian's
/// values (none without sensitivities). Saturates at `usize::MAX`.
#[must_use]
pub const fn workspace_len_sensitivities(
    method: Method,
    n: usize,
    sens: Sensitivities,
    n_params: usize,
) -> usize {
    match ws_len(method, n, sens, n_params) {
        Some(v) => v,
        None => usize::MAX,
    }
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

/// The shape of the augmented state `z = (y, Φ, S)`.
#[derive(Debug, Clone, Copy)]
struct Layout {
    /// The dimension of `y`.
    n: usize,
    /// The parameters integrated in `S` (0 unless [`Sensitivities::StmAndParams`]).
    p: usize,
    /// The system's parameters (the columns of `∂f/∂p` the Jacobian writes).
    p_all: usize,
    /// Which variational equations are integrated.
    sens: Sensitivities,
    /// `N`, the length of `z`.
    big: usize,
    /// The components in the error norm: `n`, or `N` with [`SensitivityNorm::Included`].
    m: usize,
}

impl Layout {
    /// The component of `y` whose tolerance component `i` of `z` takes: `i` itself for `y`, the
    /// row `r` for `Φ_rc` and `S_rq`.
    const fn tol_index(&self, i: usize) -> usize {
        let n = self.n;
        if i < n || n == 0 {
            i
        } else if i < n + n * n {
            (i - n) / n
        } else {
            match (i - n - n * n).checked_div(self.p) {
                Some(r) => r,
                None => 0,
            }
        }
    }
}

/// The scaled RMS norm `√((1/m) Σᵢ (s·eᵢ/scᵢ)²)` over the first `m` components,
/// `scᵢ = absᵢ + relᵢ·max(|y₀ᵢ|, |y₁ᵢ|)`, formed in `T` and returned as the nearest f64 (`s` = 1
/// when `scale` is `None`).
fn norm<T: Real>(
    lay: &Layout,
    e: &[T],
    y0: &[T],
    y1: &[T],
    tol: &Tolerance<'_, T>,
    scale: Option<T>,
) -> f64 {
    let mut acc = T::ZERO;
    let mut m = T::ZERO;
    for (i, ((&ei, &a), &b)) in e.iter().zip(y0).zip(y1).take(lay.m).enumerate() {
        let ti = lay.tol_index(i);
        let atol = tol.abs.at(ti).unwrap_or(T::ZERO);
        let rtol = tol.rel.at(ti).unwrap_or(T::ZERO);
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

/// True when `h` is a finite, non-zero step of the direction of `t0 → t_end` (any sign when the
/// ends are equal).
fn step_ok<T: Real>(h: f64, t0: T, t_end: T) -> bool {
    h.is_finite() && h != 0.0 && (t_end == t0 || (h > 0.0) == (t_end > t0))
}

/// Every input check of API-009 on the options and ends that needs no evaluation of `f`.
fn inputs_valid<T: Real>(n: usize, t0: T, t_end: T, opts: &Options<'_, T>) -> bool {
    let tol_ok = opts.tol.abs.valid(n) && opts.tol.rel.valid(n);
    let ends_ok = Real::is_finite(t0) && Real::is_finite(t_end);
    let h0_ok = opts.h0.is_none_or(|h| step_ok(h, t0, t_end));
    let bounds_ok = valid_magnitude(opts.h_min, false)
        && valid_magnitude(opts.h_max, true)
        && match (opts.h_min, opts.h_max) {
            (Some(lo), Some(hi)) => lo <= hi,
            _ => true,
        };
    let stepping_ok = match opts.stepping {
        Stepping::Fixed(steps) => steps > 0,
        Stepping::Frozen(sizes) => {
            !sizes.is_empty()
                && u32::try_from(sizes.len()).is_ok()
                && sizes.iter().all(|&h| step_ok(h, t0, t_end))
        }
        Stepping::Adaptive => true,
    };
    n > 0 && tol_ok && ends_ok && h0_ok && bounds_ok && stepping_ok
}

/// The observer's events and output times are valid: every time tolerance non-negative and not
/// NaN, every output time finite and in the order of integration.
fn observer_valid<T: Real, O: StepObserver<T>>(obs: &O, forward: bool) -> bool {
    let tols_ok = (0..obs.event_count()).all(|i| {
        obs.event_spec(i)
            .time_tol
            .is_none_or(|v| !Real::is_nan(v) && v >= T::ZERO)
    });
    let times = obs.output_times();
    let finite = all_finite(times);
    let ordered = times.windows(2).all(|w| match w {
        [a, b] => {
            if forward {
                a <= b
            } else {
                a >= b
            }
        }
        _ => true,
    });
    tols_ok && finite && ordered
}

/// The right-hand side of the augmented system `z′ = (f, J Φ, J S + ∂f/∂p)` (ADR-0012 C1).
trait Augmented<T> {
    /// The dimension of `y`.
    fn dim(&self) -> usize;
    /// The system's number of parameters (0 for a plain system).
    fn n_params(&self) -> usize;
    /// Write `z′` at `(t, z)` into `dz`, with `jac` as scratch for `∂f/∂y` and `∂f/∂p`.
    fn eval(&mut self, lay: &Layout, t: T, z: &[T], dz: &mut [T], jac: &mut [T]) -> RhsStatus;
}

/// A plain [`System`].
struct Plain<'s, S>(&'s mut S);

impl<T: Real, S: System<T>> Augmented<T> for Plain<'_, S> {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn n_params(&self) -> usize {
        0
    }
    fn eval(&mut self, lay: &Layout, t: T, z: &[T], dz: &mut [T], _jac: &mut [T]) -> RhsStatus {
        match (z.get(..lay.n), dz.get_mut(..lay.n)) {
            (Some(y), Some(dy)) => self.0.rhs(t, y, dy),
            _ => RhsStatus::Failed,
        }
    }
}

/// A [`Jacobian`] system with its variational equations.
struct Variational<'s, J>(&'s mut J);

impl<T: Real, J: Jacobian<T>> Augmented<T> for Variational<'_, J> {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn n_params(&self) -> usize {
        self.0.n_params()
    }
    fn eval(&mut self, lay: &Layout, t: T, z: &[T], dz: &mut [T], jac: &mut [T]) -> RhsStatus {
        let n = lay.n;
        let (Some(y), Some(dy)) = (z.get(..n), dz.get_mut(..n)) else {
            return RhsStatus::Failed;
        };
        if self.0.rhs(t, y, dy) == RhsStatus::Failed {
            return RhsStatus::Failed;
        }
        if lay.sens == Sensitivities::None {
            return RhsStatus::Ok;
        }
        let nn = n * n;
        let Some((dfdy, rest)) = jac.split_at_mut_checked(nn) else {
            return RhsStatus::Failed;
        };
        let Some(dfdp) = rest.get_mut(..n * lay.p_all) else {
            return RhsStatus::Failed;
        };
        if self.0.jac(t, y, dfdy, dfdp) == RhsStatus::Failed {
            return RhsStatus::Failed;
        }
        let (Some(phi), Some(dphi)) = (z.get(n..n + nn), dz.get_mut(n..n + nn)) else {
            return RhsStatus::Failed;
        };
        // Φ′ = J Φ: (J Φ)_rc = Σ_k J_rk Φ_kc, k ascending, each sum from 0.
        for r in 0..n {
            for c in 0..n {
                let mut acc = T::ZERO;
                for k in 0..n {
                    let a = dfdy.get(r * n + k).copied().unwrap_or(T::ZERO);
                    let b = phi.get(k * n + c).copied().unwrap_or(T::ZERO);
                    acc += a * b;
                }
                if let Some(d) = dphi.get_mut(r * n + c) {
                    *d = acc;
                }
            }
        }
        let p = lay.p;
        if p > 0 {
            let start = n + nn;
            let (Some(s), Some(ds)) = (
                z.get(start..start + n * p),
                dz.get_mut(start..start + n * p),
            ) else {
                return RhsStatus::Failed;
            };
            // S′ = J S + ∂f/∂p: (Σ_k J_rk S_kq, k ascending, from 0) + (∂f/∂p)_rq.
            for r in 0..n {
                for q in 0..p {
                    let mut acc = T::ZERO;
                    for k in 0..n {
                        let a = dfdy.get(r * n + k).copied().unwrap_or(T::ZERO);
                        let b = s.get(k * p + q).copied().unwrap_or(T::ZERO);
                        acc += a * b;
                    }
                    let fp = dfdp.get(r * lay.p_all + q).copied().unwrap_or(T::ZERO);
                    if let Some(d) = ds.get_mut(r * p + q) {
                        *d = acc + fp;
                    }
                }
            }
        }
        RhsStatus::Ok
    }
}

/// The workspace split into its parts.
struct Work<'w, T> {
    /// The stage slots, `slots·N` values.
    k: &'w mut [T],
    /// The augmented state `z = (y, Φ, S)` at the current time.
    z: &'w mut [T],
    /// The new state.
    y1: &'w mut [T],
    /// Scratch: stage inputs and the first error combination.
    tmp: &'w mut [T],
    /// Scratch: the second error combination (DOP853).
    tmp2: &'w mut [T],
    /// The continuous extension: `y₀` then `F₀, F₁, …`.
    dense: &'w mut [T],
    /// The interpolated state of output times and events.
    out: &'w mut [T],
    /// The Jacobian's values.
    jac: &'w mut [T],
}

fn split<'w, T>(ws: &'w mut [T], method: Method, lay: &Layout) -> Option<Work<'w, T>> {
    let big = lay.big;
    let (k, rest) = ws.split_at_mut_checked(stage_slots(method).checked_mul(big)?)?;
    let (z, rest) = rest.split_at_mut_checked(big)?;
    let (y1, rest) = rest.split_at_mut_checked(big)?;
    let (tmp, rest) = rest.split_at_mut_checked(big)?;
    let (tmp2, rest) = rest.split_at_mut_checked(big)?;
    let (dense, rest) = rest.split_at_mut_checked((dense_terms(method) + 1).checked_mul(big)?)?;
    let (out, rest) = rest.split_at_mut_checked(big)?;
    let jac_len = if lay.sens == Sensitivities::None {
        0
    } else {
        lay.n
            .checked_mul(lay.n)?
            .checked_add(lay.n.checked_mul(lay.p_all)?)?
    };
    let (jac, _) = rest.split_at_mut_checked(jac_len)?;
    Some(Work {
        k,
        z,
        y1,
        tmp,
        tmp2,
        dense,
        out,
        jac,
    })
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

/// HNW I §II.4's starting step as ADR-0012 states it (rows ODE-START-*), in f64 from the norms
/// over the controlled components; one evaluation of the augmented `f` (into stage slot 1). `Err`
/// when that evaluation fails.
fn starting_step<T: Real, A: Augmented<T>>(
    sys: &mut A,
    lay: &Layout,
    t0: T,
    dir: f64,
    opts: &Options<'_, T>,
    w: &mut Work<'_, T>,
    c: &mut Counters<T>,
) -> Result<f64, Termination> {
    let big = lay.big;
    let (f0, rest) = w.k.split_at_mut(big);
    let f1 = rest.get_mut(..big).ok_or(Termination::InvalidInput)?;
    let y0: &[T] = w.z;
    let d0 = norm(lay, y0, y0, y0, &opts.tol, None);
    let d1 = norm(lay, f0, y0, y0, &opts.tol, None);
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
    if sys.eval(lay, t0 + step, w.tmp, f1, w.jac) == RhsStatus::Failed {
        return Err(Termination::RhsFailed);
    }
    for ((d, &a), &b) in w.tmp2.iter_mut().zip(f1.iter()).zip(f0.iter()) {
        *d = a - b;
    }
    let d2 = norm(lay, w.tmp2, y0, y0, &opts.tol, None) / h0;
    let big_d = d1.max(d2);
    let h1 = if big_d <= start::D_ZERO {
        start::H1_FLOOR.max(h0 * start::H1_FALLBACK)
    } else {
        Real::powf(
            start::H1_FRACTION / big_d,
            1.0 / f64::from(opts.method.order()),
        )
    };
    let mut h = (start::GROWTH * h0).min(h1);
    if let Some(hmax) = opts.h_max {
        h = h.min(hmax);
    }
    Ok(dir * h)
}

/// Stage `i` (`i ≥ 1`): its input `z + h Σⱼ aᵢⱼ kⱼ` in `w.tmp`, then `kᵢ = f(t + cᵢh, ·)`.
#[allow(
    clippy::too_many_arguments,
    reason = "the stage's whole context: system, layout, row, node, state and workspace"
)]
fn stage<T: Real, A: Augmented<T>>(
    sys: &mut A,
    lay: &Layout,
    i: usize,
    row: &[Term],
    ti: T,
    h: T,
    w: &mut Work<'_, T>,
    c: &mut Counters<T>,
    count: bool,
) -> Result<(), Termination> {
    let big = lay.big;
    let (done, cur) = w.k.split_at_mut(i * big);
    let ki = cur.get_mut(..big).ok_or(Termination::InvalidInput)?;
    combine(row, done, big, w.tmp);
    for (u, &v) in w.tmp.iter_mut().zip(w.z.iter()) {
        *u = v + h * *u;
    }
    if count {
        c.evals = c.evals.saturating_add(1);
    }
    if sys.eval(lay, ti, w.tmp, ki, w.jac) == RhsStatus::Failed {
        return Err(Termination::RhsFailed);
    }
    Ok(())
}

/// A node of the table as `T`.
fn node<T: Real>(sch: &Scheme, i: usize) -> T {
    sch.c
        .get(i)
        .map_or(T::ZERO, |&(hi, lo)| T::from_parts(hi, lo))
}

/// One attempted step: the stages, the new state in `w.y1` and the first-same-as-last stage.
/// `Err` when `f` reports failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the step's whole context: system, scheme, times and workspace"
)]
fn attempt<T: Real, A: Augmented<T>>(
    sys: &mut A,
    lay: &Layout,
    sch: &Scheme,
    t: T,
    h: T,
    t_new: T,
    w: &mut Work<'_, T>,
    c: &mut Counters<T>,
) -> Result<(), Termination> {
    let last = sch.stages - 1;
    for (i, row) in (1..last).zip(sch.a) {
        stage(sys, lay, i, row, t + node::<T>(sch, i) * h, h, w, c, true)?;
    }
    let big = lay.big;
    let (done, cur) = w.k.split_at_mut(last * big);
    let kl = cur.get_mut(..big).ok_or(Termination::InvalidInput)?;
    combine(sch.b, done, big, w.y1);
    for (u, &v) in w.y1.iter_mut().zip(w.z.iter()) {
        *u = v + h * *u;
    }
    c.evals = c.evals.saturating_add(1);
    if sys.eval(lay, t_new, w.y1, kl, w.jac) == RhsStatus::Failed {
        return Err(Termination::RhsFailed);
    }
    Ok(())
}

/// The error norm of the attempted step (ADR-0012, Error control), in f64.
fn error_norm<T: Real>(
    lay: &Layout,
    sch: &Scheme,
    h: T,
    w: &mut Work<'_, T>,
    tol: &Tolerance<'_, T>,
) -> f64 {
    let big = lay.big;
    match sch.estimator {
        Estimator::Dopri5(weights) => {
            combine(weights, w.k, big, w.tmp);
            norm(lay, w.tmp, w.z, w.y1, tol, Some(h))
        }
        Estimator::Dop853 { e5, e3 } => {
            combine(e5, w.k, big, w.tmp);
            combine(e3, w.k, big, w.tmp2);
            let n5 = norm(lay, w.tmp, w.z, w.y1, tol, None);
            let n3 = norm(lay, w.tmp2, w.z, w.y1, tol, None);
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

/// The continuous extension of the step just attempted (before `z` is replaced by `y1`): DOP853's
/// three extra stages (not counted in `rhs_evaluations`), then `y₀` and `F₀, F₁, …` in
/// `w.dense`. `Err` when an extra stage's evaluation fails ([`Termination::RhsFailed`]), or when
/// the extra stages or the dense block hold a bad value: the order of [`bad_values`], with the
/// extra stage values in place of the stage values and the dense block in place of the new state
/// (a NaN among the extra stages, then `±∞` among them, then a NaN, then `±∞`, in the block).
/// Either ends the run at the state before the step, as a bad value among the main stages does
/// (ADR-0012 as amended 2026-12-19, review of PR #78).
fn build_dense<T: Real, A: Augmented<T>>(
    sys: &mut A,
    lay: &Layout,
    sch: &Scheme,
    t: T,
    h: T,
    w: &mut Work<'_, T>,
    c: &mut Counters<T>,
) -> Result<(), Termination> {
    let big = lay.big;
    for (off, row) in sch.dense_a.iter().enumerate() {
        let i = sch.stages + off;
        stage(sys, lay, i, row, t + node::<T>(sch, i) * h, h, w, c, false)?;
    }
    let fsal = sch.stages - 1;
    let (y0, terms) = w.dense.split_at_mut(big);
    y0.copy_from_slice(w.z);
    let (f0, rest) = terms.split_at_mut(big);
    let (f1, rest) = rest.split_at_mut(big);
    let (f2, rest) = rest.split_at_mut(big);
    // F₀ = h Σ bⱼkⱼ (the increment of y₁), F₁ = h k₀ − F₀, F₂ = 2F₀ − h k₀ − h k_fsal.
    combine(sch.b, w.k, big, f0);
    for v in f0.iter_mut() {
        *v = h * *v;
    }
    let k0 = w.k.get(..big).unwrap_or(&[]);
    let kf = w.k.get(fsal * big..(fsal + 1) * big).unwrap_or(&[]);
    for (((a, b), &p), (&q, &r)) in f1
        .iter_mut()
        .zip(f2.iter_mut())
        .zip(f0.iter())
        .zip(k0.iter().zip(kf))
    {
        let hk0 = h * q;
        *a = hk0 - p;
        *b = (p + p) - hk0 - h * r;
    }
    for (row, d) in sch.dense_d.iter().zip(rest.chunks_exact_mut(big)) {
        combine(row, w.k, big, d);
        for v in d.iter_mut() {
            *v = h * *v;
        }
    }
    let extra =
        w.k.get(sch.stages * big..(sch.stages + sch.dense_a.len()) * big)
            .unwrap_or(&[]);
    bad_values(extra, w.dense).map_or(Ok(()), Err)
}

/// True when `a` comes before `b` in the order of integration, ties by index.
fn before<T: Real>(a: (T, usize), b: (T, usize), forward: bool) -> bool {
    if a.0 == b.0 {
        a.1 < b.1
    } else if forward {
        a.0 < b.0
    } else {
        a.0 > b.0
    }
}

/// The direction of a strict sign change of event `i` over the step, if the filter admits it.
fn crossing<T: Real, O: StepObserver<T>>(
    obs: &mut O,
    i: usize,
    ip: &Interpolant<'_, T>,
    n: usize,
) -> Option<Direction> {
    let y0 = ip.coef.get(..n).unwrap_or(&[]);
    let y1 = ip.y1.get(..n).unwrap_or(&[]);
    let g0 = obs.g(i, ip.t_start, y0);
    let g1 = obs.g(i, ip.t_end, y1);
    let dir = if g0 < T::ZERO && g1 > T::ZERO {
        Direction::Rising
    } else if g0 > T::ZERO && g1 < T::ZERO {
        Direction::Falling
    } else {
        return None;
    };
    match obs.event_spec(i).direction {
        Direction::Both => Some(dir),
        want if want == dir => Some(dir),
        _ => None,
    }
}

/// The time of the root of event `i` in the step, located on the interpolant with
/// `ferro-fidelity-roots`' `find_root` (ADR-0009) to the event's time tolerance.
fn locate<T: Real, O: StepObserver<T>>(
    obs: &mut O,
    i: usize,
    ip: &Interpolant<'_, T>,
    out: &mut [T],
    n: usize,
) -> T {
    let tol = obs.event_spec(i).time_tol.unwrap_or(T::ZERO);
    let ropts = ferro_fidelity_roots::Options::with_tol(tol, T::ZERO);
    let (lo, hi) = if ip.t_start <= ip.t_end {
        (ip.t_start, ip.t_end)
    } else {
        (ip.t_end, ip.t_start)
    };
    let r = ferro_fidelity_roots::find_root(
        |tau: T| {
            ip.eval(tau, out);
            obs.g(i, tau, out.get(..n).unwrap_or(&[]))
        },
        lo,
        hi,
        &ropts,
    );
    if r.termination == ferro_fidelity_roots::Termination::NanEncountered
        || !Real::is_finite(r.root)
    {
        // A NaN of g in the step: the middle of the last bracket with known signs (the root
        // finder's `root` would be one of its ends, ADR-0009), the whole step when g gave NaN at
        // an end of the interpolant.
        r.bracket.lo + (r.bracket.hi - r.bracket.lo) * T::HALF
    } else {
        r.root
    }
}

/// Serve the output times after `from` up to and including `to` (in the order of integration)
/// from the interpolant.
fn serve_outputs<T: Real, O: StepObserver<T>>(
    obs: &mut O,
    next: &mut usize,
    to: T,
    forward: bool,
    ip: &Interpolant<'_, T>,
    out: &mut [T],
    n: usize,
) {
    loop {
        let Some(&tau) = obs.output_times().get(*next) else {
            return;
        };
        let inside = if forward { tau <= to } else { tau >= to };
        if !inside {
            return;
        }
        ip.eval(tau, out);
        let (y, sens) = out.split_at(n);
        obs.output(*next, tau, y, sens);
        *next += 1;
    }
}

/// The events of an accepted step and its output times: returns the time of the terminal event
/// that ends the run, if any (ADR-0012, Dense output and events).
fn step_events<T: Real, O: StepObserver<T>>(
    obs: &mut O,
    ip: &Interpolant<'_, T>,
    out: &mut [T],
    n: usize,
    forward: bool,
    next_output: &mut usize,
) -> Option<T> {
    let count = obs.event_count();
    let any = (0..count).any(|i| crossing(obs, i, ip, n).is_some());
    // The earliest terminal event (ties by index).
    let mut stop: Option<(T, usize)> = None;
    if any {
        for i in 0..count {
            if obs.event_spec(i).terminal && crossing(obs, i, ip, n).is_some() {
                let t = locate(obs, i, ip, out, n);
                if stop.is_none_or(|s| before((t, i), s, forward)) {
                    stop = Some((t, i));
                }
            }
        }
    }
    serve_outputs(
        obs,
        next_output,
        stop.map_or(ip.t_end, |s| s.0),
        forward,
        ip,
        out,
        n,
    );
    if !any {
        return None;
    }
    // Report in the order of integration, ties by index, up to the terminal time.
    let mut last: Option<(T, usize)> = None;
    loop {
        let mut best: Option<(T, usize, Direction)> = None;
        for i in 0..count {
            let Some(dir) = crossing(obs, i, ip, n) else {
                continue;
            };
            let t = locate(obs, i, ip, out, n);
            // Events after the terminal one are not reported (those at its time are).
            if stop.is_some_and(|s| if forward { t > s.0 } else { t < s.0 }) {
                continue;
            }
            if last.is_some_and(|l| !before(l, (t, i), forward)) {
                continue;
            }
            if best.is_none_or(|b| before((t, i), (b.0, b.1), forward)) {
                best = Some((t, i, dir));
            }
        }
        let Some((t, i, direction)) = best else {
            break;
        };
        ip.eval(t, out);
        let (y, sens) = out.split_at(n);
        obs.event(&EventReport {
            index: i,
            t,
            y,
            sens,
            direction,
            terminal: obs.event_spec(i).terminal,
        });
        last = Some((t, i));
    }
    stop.map(|s| s.0)
}

/// Where a run starts.
enum Start<'c, T> {
    /// At `t0` with `f` evaluated there first.
    Fresh,
    /// From a checkpoint and the derivative at its state.
    Resume(&'c Checkpoint<T>, &'c [T]),
}

/// The common driver of [`integrate`], [`integrate_sensitivities`], [`resume`] and
/// [`resume_sensitivities`].
#[allow(
    clippy::too_many_arguments,
    reason = "every input of the public entry points, passed through"
)]
fn drive<T: Real, A: Augmented<T>, O: StepObserver<T>>(
    sys: &mut A,
    start: &Start<'_, T>,
    t0: T,
    y: &mut [T],
    sens: &mut [T],
    t_end: T,
    opts: &Options<'_, T>,
    ws: &mut [T],
    obs: &mut O,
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
    let p_all = sys.n_params();
    let p = if opts.sensitivities == Sensitivities::StmAndParams {
        p_all
    } else {
        0
    };
    let Some(extra) = sens_len(n, opts.sensitivities, p_all) else {
        return c.finish(Termination::InvalidInput);
    };
    let Some(big) = n.checked_add(extra) else {
        return c.finish(Termination::InvalidInput);
    };
    let lay = Layout {
        n,
        p,
        p_all,
        sens: opts.sensitivities,
        big,
        m: if opts.sensitivity_norm == SensitivityNorm::Included {
            big
        } else {
            n
        },
    };
    let forward = t_end > t0;
    let resume_ok = match *start {
        Start::Fresh => true,
        Start::Resume(cp, f) => {
            f.len() == big
                && all_finite(f)
                && step_ok(cp.h_next, t0, t_end)
                && Real::is_finite(cp.h_last)
                && !cp.error_norm_last.is_nan()
        }
    };
    let valid = inputs_valid(n, t0, t_end, opts)
        && y.len() == n
        && sens.len() == extra
        && all_finite(y)
        && all_finite(sens)
        && resume_ok
        && observer_valid(obs, forward)
        && ws.len() >= workspace_len_sensitivities(opts.method, n, opts.sensitivities, p_all);
    if !valid {
        return c.finish(Termination::InvalidInput);
    }
    let Some(mut w) = split(ws, opts.method, &lay) else {
        return c.finish(Termination::InvalidInput);
    };
    let (zy, zs) = w.z.split_at_mut(n);
    zy.copy_from_slice(y);
    zs.copy_from_slice(sens);
    let termination = run(sys, &lay, start, t0, t_end, opts, &mut w, obs, &mut c);
    let (zy, zs) = w.z.split_at(n);
    y.copy_from_slice(zy);
    sens.copy_from_slice(zs);
    c.finish(termination)
}

/// The loop of ADR-0012's algorithm on the augmented state in `w.z`; returns the termination.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one loop of ADR-0012's algorithm, kept in one place to read against the model"
)]
fn run<T: Real, A: Augmented<T>, O: StepObserver<T>>(
    sys: &mut A,
    lay: &Layout,
    start: &Start<'_, T>,
    t0: T,
    t_end: T,
    opts: &Options<'_, T>,
    w: &mut Work<'_, T>,
    obs: &mut O,
    c: &mut Counters<T>,
) -> Termination {
    let n = lay.n;
    let big = lay.big;
    let sch = scheme(opts.method);
    let forward = t_end > t0;
    let dir = if forward { 1.0 } else { -1.0 };
    let ctl = opts.method.controller();
    let max_steps = opts.max_steps.unwrap_or(DEFAULT_MAX_STEPS);
    let eps = Real::to_f64(T::EPSILON);
    let needs_dense = opts.dense || obs.event_count() > 0 || !obs.output_times().is_empty();

    // Output times at or before the start: a fresh run serves those equal to t0 with the initial
    // state; a resumed run has served them before its checkpoint.
    let mut next_output = 0;
    while let Some(&tau) = obs.output_times().get(next_output) {
        let at_start = tau == t0;
        let behind = if forward { tau < t0 } else { tau > t0 };
        if at_start && matches!(start, Start::Fresh) {
            let (zy, zs) = w.z.split_at(n);
            obs.output(next_output, tau, zy, zs);
        } else if !(at_start || behind) {
            break;
        }
        next_output += 1;
    }

    let fixed = match opts.stepping {
        Stepping::Fixed(steps) => Some(steps),
        Stepping::Frozen(sizes) => u32::try_from(sizes.len()).ok(),
        Stepping::Adaptive => None,
    };
    let frozen = match opts.stepping {
        Stepping::Frozen(sizes) => Some(sizes),
        _ => None,
    };
    let mut h: f64 = match *start {
        Start::Resume(cp, f) => {
            c.accepted = cp.steps_accepted;
            c.rejected = cp.steps_rejected;
            c.evals = cp.rhs_evaluations;
            c.h_last = cp.h_last;
            c.err_last = cp.error_norm_last;
            if t_end == t0 {
                return Termination::Reached;
            }
            let Some(k0) = w.k.get_mut(..big) else {
                return Termination::InvalidInput;
            };
            k0.copy_from_slice(f);
            cp.h_next
        }
        Start::Fresh => {
            if t_end == t0 {
                return Termination::Reached;
            }
            // The fixed step (t_end − t0)/N is ±∞ exactly when the span is not finite (N ≥ 1):
            // end before any evaluation of f (ADR-0012 as amended 2026-12-19).
            if matches!(opts.stepping, Stepping::Fixed(_)) && !Real::is_finite(t_end - t0) {
                return Termination::SpanOverflow;
            }
            c.evals = 1;
            let Some(f0) = w.k.get_mut(..big) else {
                return Termination::InvalidInput;
            };
            if sys.eval(lay, t0, w.z, f0, w.jac) == RhsStatus::Failed {
                return Termination::RhsFailed;
            }
            if let Some(steps) = fixed.filter(|_| frozen.is_none()) {
                Real::to_f64((t_end - t0) / T::from_f64(f64::from(steps)))
            } else if frozen.is_some() {
                0.0
            } else if let Some(h0) = opts.h0 {
                opts.h_max.map_or(h0, |hmax| dir * h0.abs().min(hmax))
            } else {
                match starting_step(sys, lay, t0, dir, opts, w, c) {
                    Ok(h) => h,
                    Err(term) => return term,
                }
            }
        }
    };

    let mut rejected_last = false;
    let mut consecutive: u32 = 0;
    loop {
        if c.accepted >= max_steps {
            return Termination::StepBudget;
        }
        if let Some(sizes) = frozen {
            let i = usize::try_from(c.accepted).unwrap_or(usize::MAX);
            let Some(&hi) = sizes.get(i) else {
                return Termination::InvalidInput;
            };
            h = hi;
        }
        let t = c.t;
        let reaches = || {
            let reach = t + T::from_f64(h) - t_end;
            if forward {
                reach >= T::ZERO
            } else {
                reach <= T::ZERO
            }
        };
        // In frozen-step mode a size that would reach or pass t_end makes its step the last, as
        // in adaptive mode, and the remaining sizes are not used; otherwise sizes that add up
        // past t_end would make the N-th step t_end − t of the wrong sign (ADR-0012 as amended
        // 2026-12-23, issue #82). Fixed-step mode takes exactly N steps.
        let last = if let Some(steps) = fixed {
            c.accepted.saturating_add(1) >= steps || (frozen.is_some() && reaches())
        } else {
            reaches()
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
                return Termination::StepSizeUnderflow;
            }
            T::from_f64(h)
        };
        let t_new = if last { t_end } else { t + step };
        if let Err(term) = attempt(sys, lay, &sch, t, step, t_new, w, c) {
            return term;
        }
        let used = w.k.get(..sch.stages * big).unwrap_or(&[]);
        if let Some(term) = bad_values(used, w.y1) {
            return term;
        }
        let err = if fixed.is_some() {
            0.0
        } else {
            error_norm(lay, &sch, step, w, &opts.tol)
        };
        if !ctl.accepts(err) {
            c.rejected = c.rejected.saturating_add(1);
            consecutive = consecutive.saturating_add(1);
            obs.rejected(t, step, err);
            if opts
                .max_consecutive_rejections
                .is_some_and(|limit| consecutive >= limit)
            {
                return Termination::RejectionLimit;
            }
            h = Real::to_f64(step) * ctl.rejected_factor(err);
            rejected_last = true;
            continue;
        }
        consecutive = 0;
        if needs_dense {
            // Never feeds back: it reads the stages and z and writes only the extra stage slots
            // and the dense block (NUM-031, NUM-033).
            if let Err(term) = build_dense(sys, lay, &sch, t, step, w, c) {
                return term;
            }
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
        w.z.copy_from_slice(w.y1);
        // First same as last: the stage at the new point is the next step's first stage.
        let s = sch.stages;
        w.k.copy_within((s - 1) * big..s * big, 0);
        c.t = t_new;
        c.accepted = c.accepted.saturating_add(1);
        c.h_last = step;
        c.err_last = err;
        let checkpoint = Checkpoint {
            t: t_new,
            h_next: h,
            steps_accepted: c.accepted,
            steps_rejected: c.rejected,
            rhs_evaluations: c.evals,
            h_last: step,
            error_norm_last: err,
        };
        let terms = dense_terms(opts.method);
        let ip = needs_dense.then_some(Interpolant {
            t_start: t,
            h: step,
            t_end: t_new,
            coef: &*w.dense,
            y1: &*w.z,
            terms,
            len: big,
        });
        let (zy, zs) = w.z.split_at(n);
        obs.accepted(&AcceptedStep {
            t_start: t,
            h: step,
            t: t_new,
            y: zy,
            sens: zs,
            f: w.k.get(..big).unwrap_or(&[]),
            error_norm: err,
            dense: ip,
            checkpoint,
        });
        if let Some(ip) = ip {
            if let Some(te) = step_events(obs, &ip, w.out, n, forward, &mut next_output) {
                ip.eval(te, w.out);
                w.z.copy_from_slice(w.out);
                c.t = te;
                return Termination::TerminalEvent;
            }
        }
        if last {
            return Termination::Reached;
        }
    }
}

/// Integrate `y′ = f(t, y)` from `t0` to `t_end` with DOPRI5 or DOP853 (ADR-0012; NUM-030,
/// NUM-031, API-009).
///
/// `y` holds `y(t0)` on entry (length [`System::dim`]) and on return the state at the result's
/// `t`: `t_end` when the run is [`Termination::Reached`], the event time (the interpolated state)
/// when [`Termination::TerminalEvent`], else the last accepted state. `ws` is caller storage of at
/// least [`workspace_len`]`(opts.method, n)` values; its contents on return are unspecified. `obs`
/// sees every accepted and rejected step and holds the events and output times
/// ([`StepObserver`]). The function never panics and never allocates; every outcome is in the
/// result's [`Termination`].
///
/// **Inputs.** [`Termination::InvalidInput`], before any evaluation of `f`, for: `n = 0`; `y`,
/// a per-component tolerance or `ws` of the wrong length (`ws` may be longer); a negative or NaN
/// tolerance; a NaN or infinite `t0`, `t_end` or `y`; an `h0` that is NaN, infinite, zero or of
/// the wrong sign; a NaN or negative `h_min`, a NaN or non-positive `h_max`, `h_min > h_max`;
/// [`Stepping::Fixed`]`(0)`, an empty [`Stepping::Frozen`] or one with a size that is not finite,
/// zero or of the wrong sign; sensitivities requested (they need
/// [`integrate_sensitivities`]); an event time tolerance that is negative or NaN; output times not
/// finite or not in the order of integration. Then output times equal to `t0` are served,
/// `t_end = t0` gives [`Termination::Reached`] with no evaluation and `y` unchanged, in
/// fixed-step mode a span `t_end − t0` that is not finite in `T` (wider than the largest finite
/// value) gives [`Termination::SpanOverflow`] with no evaluation and `y` unchanged, and
/// `t_end < t0` integrates backward.
///
/// **Steps.** The first step is `h0` (limited to `h_max`) or HNW I's starting step. A step is
/// accepted when its error norm is at most 1, and the next size comes from the [`Controller`]
/// of the method in f64, limited to `h_max` after an accepted step; every step size is a
/// binary64 number, except the last, which is shortened to `t_end − t` in `T` to land on `t_end`
/// exactly. The last step is the one whose untrimmed size would reach or pass `t_end` (or the
/// `N`-th in fixed-step mode; in frozen-step mode the `N`-th or the first size that would reach
/// or pass `t_end`, whichever comes first, the remaining sizes then unused); it is **never**
/// tested for underflow, however small.
/// Any other step with `h = 0`, `|h| ≤ 16·EPSILON·|t|` (compared in f64, `t` its start) or
/// `|h| < h_min` ends the run with [`Termination::StepSizeUnderflow`]. The step budget counts
/// accepted steps.
///
/// **Values.** All stages of a step are evaluated, then a NaN anywhere among `f`'s values of the
/// step gives [`Termination::NanEncountered`], else `±∞` among them
/// [`Termination::NonFiniteValue`], else the same two checks on the new state.
///
/// **Dense output, output times and events** (NUM-031). With `opts.dense`, or when `obs` has
/// events or output times, each accepted step's continuous extension is built ([`Interpolant`];
/// DOPRI5 order 4, DOP853 order 7 with three extra evaluations of `f`, which `rhs_evaluations`
/// does not count). It never changes the step sequence or `y` **when `f` is well-behaved at the
/// extra nodes**: the extra stages and the extension's coefficients are checked like a step's
/// values (a NaN among the extra stages, then `±∞` among them, then a NaN, then `±∞`, among the
/// coefficients: [`Termination::NanEncountered`] or [`Termination::NonFiniteValue`]), and a
/// failure of an extra evaluation is [`Termination::RhsFailed`]; each ends the run at the state
/// before the step, which is then not accepted, although the same run without dense output may
/// go on. Output times are served from it
/// and events located on it as [`StepObserver`] states: only end-point signs are compared
/// (strictly), so an even number of roots inside one step, and a root on which `g` is exactly 0
/// at a step end (a transversal crossing that lands exactly on a step end included), are not
/// reported; bound the first risk with `h_max`. The location error is the
/// event's time tolerance plus the interpolant's error moving the root (rows ODE-*-EVENTS-TERR:
/// up to about `8·10⁻⁸` in f64 at `rtol = 10⁻⁸`).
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
/// step may end the run with [`Termination::NanEncountered`] although `f` returned no NaN, and
/// DOP853 may stop where DOPRI5 reaches `t_end`; no registered row covers this edge. The one
/// overflow that is detected is a fixed-step span that is not finite
/// ([`Termination::SpanOverflow`], above).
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
pub fn integrate<T: Real, S: System<T>>(
    sys: &mut S,
    t0: T,
    y: &mut [T],
    t_end: T,
    opts: &Options<'_, T>,
    ws: &mut [T],
    obs: &mut impl StepObserver<T>,
) -> OdeResult<T> {
    if opts.sensitivities != Sensitivities::None {
        return Counters {
            t: t0,
            accepted: 0,
            rejected: 0,
            evals: 0,
            h_last: T::ZERO,
            err_last: 0.0,
        }
        .finish(Termination::InvalidInput);
    }
    drive(
        &mut Plain(sys),
        &Start::Fresh,
        t0,
        y,
        &mut [],
        t_end,
        opts,
        ws,
        obs,
    )
}

/// [`integrate`] with the variational equations of `opts.sensitivities` (ADR-0012 C1; NUM-032).
///
/// `sens` holds `Φ(t0)` (`n × n`, row-major; the identity for the state-transition matrix) and,
/// with [`Sensitivities::StmAndParams`], `S(t0)` (`n × p`, row-major, `p` =
/// [`Jacobian::n_params`]; 0 or given) after it: exactly `n·n` or `n·n + n·p` values (none with
/// [`Sensitivities::None`]), updated in place like `y`. `Φ′ = J Φ` and `S′ = J S + ∂f/∂p` are
/// integrated with the same stages and accepted steps as `y`, with `J` and `∂f/∂p` from
/// [`Jacobian::jac`] at every stage (after `f`; a failure is [`Termination::RhsFailed`]). For the
/// accepted step sequence treated as fixed, `Φ` and `S` are the exact derivatives of the
/// numerical solution with respect to `y0` and `p` (internal differentiation, HNW I §I.14, Bock
/// 1981); the dependence of the step sizes on `y0` and `p` is not differentiated. With
/// [`SensitivityNorm::Excluded`] (the default) they do not enter the error norm, so the steps
/// and `y` are bit-identical to [`integrate`]'s (NUM-033) and their accuracy is not controlled;
/// with [`SensitivityNorm::Included`] it is. The continuous extension, output times, events and
/// checkpoints cover them; at an event they are reported as integrated, uncorrected for the
/// dependence of the event time on `y0` and `p` (the caller's correction, ADR-0012). `ws` needs
/// [`workspace_len_sensitivities`]`(opts.method, n, opts.sensitivities, p)` values; a wrong length
/// of `sens` is [`Termination::InvalidInput`].
///
/// **Error bound.** On the registered problems (rows ODE-*-PHI-ERR, -DYDP-ERR, -DET-ERR,
/// -COMPOSE-ERR, -FD-ERR) `Φ` and `S` stay within 4 times the model's error: at
/// `rtol = atol = 10⁻⁸` in f64, about `10⁻⁷` relative for DOPRI5 and `10⁻⁹` for DOP853.
#[allow(
    clippy::too_many_arguments,
    reason = "integrate's inputs plus the slice of Phi and S"
)]
pub fn integrate_sensitivities<T: Real, J: Jacobian<T>>(
    sys: &mut J,
    t0: T,
    y: &mut [T],
    sens: &mut [T],
    t_end: T,
    opts: &Options<'_, T>,
    ws: &mut [T],
    obs: &mut impl StepObserver<T>,
) -> OdeResult<T> {
    drive(
        &mut Variational(sys),
        &Start::Fresh,
        t0,
        y,
        sens,
        t_end,
        opts,
        ws,
        obs,
    )
}

/// Continue a run of [`integrate`] from a [`Checkpoint`] (API-009, NUM-033).
///
/// `y` holds the state of the accepted step the checkpoint came from (its [`AcceptedStep::y`]),
/// `f` that step's derivative ([`AcceptedStep::f`], `n` values); `t_end`, `opts` and the
/// observer's events and output times must be those of the interrupted run. The resumed run then
/// takes the same steps and gives the same states, events, output times and result fields, bit for
/// bit, as the run that was not interrupted; its counters continue from the checkpoint's. Output
/// times at or before the checkpoint's time are not served again. A checkpoint at `t_end` gives
/// [`Termination::Reached`] with no evaluation. Invalid input as for [`integrate`], and also: `f`
/// of the wrong length or not finite, a checkpoint whose `h_next` is not finite, zero or of the
/// wrong sign, or whose `h_last` is not finite.
#[allow(
    clippy::too_many_arguments,
    reason = "integrate's inputs plus the checkpoint and the derivative"
)]
pub fn resume<T: Real, S: System<T>>(
    sys: &mut S,
    checkpoint: &Checkpoint<T>,
    y: &mut [T],
    f: &[T],
    t_end: T,
    opts: &Options<'_, T>,
    ws: &mut [T],
    obs: &mut impl StepObserver<T>,
) -> OdeResult<T> {
    if opts.sensitivities != Sensitivities::None {
        return Counters {
            t: checkpoint.t,
            accepted: 0,
            rejected: 0,
            evals: 0,
            h_last: T::ZERO,
            err_last: 0.0,
        }
        .finish(Termination::InvalidInput);
    }
    drive(
        &mut Plain(sys),
        &Start::Resume(checkpoint, f),
        checkpoint.t,
        y,
        &mut [],
        t_end,
        opts,
        ws,
        obs,
    )
}

/// [`resume`] for a run of [`integrate_sensitivities`]: `sens` holds the checkpoint step's `Φ` and
/// `S` ([`AcceptedStep::sens`]) and `f` its derivative of `(y, Φ, S)` ([`AcceptedStep::f`]).
#[allow(
    clippy::too_many_arguments,
    reason = "integrate_sensitivities' inputs plus the checkpoint and the derivative"
)]
pub fn resume_sensitivities<T: Real, J: Jacobian<T>>(
    sys: &mut J,
    checkpoint: &Checkpoint<T>,
    y: &mut [T],
    sens: &mut [T],
    f: &[T],
    t_end: T,
    opts: &Options<'_, T>,
    ws: &mut [T],
    obs: &mut impl StepObserver<T>,
) -> OdeResult<T> {
    drive(
        &mut Variational(sys),
        &Start::Resume(checkpoint, f),
        checkpoint.t,
        y,
        sens,
        t_end,
        opts,
        ws,
        obs,
    )
}
