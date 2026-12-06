// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Bisection (ADR-0009, NUM-012, NUM-014), and the evaluation of the two ends that every
//! bracketing solver shares.

use crate::cap::{Class, classify, half_width, halvings, midpoint};
use crate::types::{Bracket, Options, RootResult, Termination};
use ferro_fidelity_real::Real;

/// Evaluations beyond N̂ in the default bisection cap: `N + 2` midpoints and the 2 ends
/// (ADR-0009, ROOTS-BOUND-BISECT-EVALS).
const BISECT_CAP_EXTRA: u32 = 4;

/// NaN of the backend.
pub(crate) fn nan<T: Real>() -> T {
    T::from_f64(f64::NAN)
}

/// `x̂`: the end with the smaller `|f|` (ties: `lo`).
pub(crate) fn best<T: Real>(br: &Bracket<T>) -> (T, T) {
    if Real::abs(br.f_lo) <= Real::abs(br.f_hi) {
        (br.lo, br.f_lo)
    } else {
        (br.hi, br.f_hi)
    }
}

/// A run in progress: the closure, the counters and the stopping rules.
pub(crate) struct Run<'o, T, F> {
    pub(crate) f: F,
    pub(crate) opts: &'o Options<T>,
    pub(crate) evaluations: u32,
    pub(crate) cap: u32,
    pub(crate) last_x: T,
}

impl<T: Real, F: FnMut(T) -> T> Run<'_, T, F> {
    pub(crate) fn eval(&mut self, x: T) -> T {
        self.evaluations += 1;
        self.last_x = x;
        (self.f)(x)
    }

    pub(crate) fn cap_reached(&self) -> bool {
        self.evaluations >= self.cap
    }

    pub(crate) fn residual_met(&self, v: T) -> bool {
        self.opts.f_tol > T::ZERO && Real::abs(v) <= self.opts.f_tol
    }

    pub(crate) fn result(
        &self,
        root: T,
        f_root: T,
        bracket: Bracket<T>,
        why: Termination,
    ) -> RootResult<T> {
        RootResult {
            root,
            f_root,
            bracket,
            evaluations: self.evaluations,
            cap: self.cap,
            last_x: self.last_x,
            termination: why,
        }
    }

    /// No estimate: `x̂ = f(x̂) = NaN`, the bracket as given.
    pub(crate) fn without_root(&self, bracket: Bracket<T>, why: Termination) -> RootResult<T> {
        self.result(nan(), nan(), bracket, why)
    }

    /// `x̂` the end of `bracket` with the smaller `|f|`.
    pub(crate) fn at_best(&self, bracket: Bracket<T>, why: Termination) -> RootResult<T> {
        let (root, f_root) = best(&bracket);
        self.result(root, f_root, bracket, why)
    }

    /// An exact zero at `x`: the bracket `[x, x]`.
    pub(crate) fn exact_zero(&self, x: T, v: T) -> RootResult<T> {
        let bracket = Bracket {
            lo: x,
            hi: x,
            f_lo: v,
            f_hi: v,
        };
        self.result(x, v, bracket, Termination::ExactZero)
    }
}

/// The input bracket ordered `lo ≤ hi`, with `f(a) = fa` and `f(b) = fb` placed at their ends.
pub(crate) fn ordered<T: Real>(a: T, b: T, fa: T, fb: T) -> Bracket<T> {
    if b < a {
        Bracket {
            lo: b,
            hi: a,
            f_lo: fb,
            f_hi: fa,
        }
    } else {
        Bracket {
            lo: a,
            hi: b,
            f_lo: fa,
            f_hi: fb,
        }
    }
}

/// The outcome of evaluating the two ends: a finished result, or a valid bracket (a sign change of
/// the computed `f`) to refine.
pub(crate) enum Ends<T> {
    Done(RootResult<T>),
    Bracket(Bracket<T>),
}

/// Validate `[a, b]` and evaluate `f(a)`, then `f(b)`, with the stopping rules of ADR-0009 on each
/// evaluation (NaN, exact zero, residual, then the cap); end values without a sign change, and
/// `a == b` with `f(a) ≠ 0`, give [`Termination::InvalidBracket`].
pub(crate) fn evaluate_ends<T: Real, F: FnMut(T) -> T>(
    run: &mut Run<'_, T, F>,
    a: T,
    b: T,
) -> Ends<T> {
    let none = nan();
    let fa = run.eval(a);
    let after_a = ordered(a, b, fa, none);
    match classify(fa) {
        Class::Nan => {
            return Ends::Done(run.without_root(after_a, Termination::NanEncountered));
        }
        Class::Zero => return Ends::Done(run.exact_zero(a, fa)),
        Class::Positive | Class::Negative => {}
    }
    if run.residual_met(fa) {
        return Ends::Done(run.result(a, fa, after_a, Termination::Residual));
    }
    if a == b {
        return Ends::Done(run.without_root(after_a, Termination::InvalidBracket));
    }
    if run.cap_reached() {
        return Ends::Done(run.without_root(after_a, Termination::IterationCap));
    }
    let fb = run.eval(b);
    let both = ordered(a, b, fa, fb);
    let class_b = classify(fb);
    match class_b {
        Class::Nan => {
            return Ends::Done(run.without_root(both, Termination::NanEncountered));
        }
        Class::Zero => return Ends::Done(run.exact_zero(b, fb)),
        Class::Positive | Class::Negative => {}
    }
    if run.residual_met(fb) {
        return Ends::Done(run.at_best(both, Termination::Residual));
    }
    if class_b == classify(fa) {
        return Ends::Done(run.without_root(both, Termination::InvalidBracket));
    }
    Ends::Bracket(both)
}

/// The cap in force: the caller's, or the solver's guaranteed bound `default(N̂)` for the bracket
/// `[lo, hi]`.
pub(crate) fn cap_in_force<T: Real>(
    lo: T,
    hi: T,
    opts: &Options<T>,
    default: impl FnOnce(u32) -> u32,
) -> u32 {
    opts.max_evals
        .unwrap_or_else(|| default(halvings(lo, hi, &opts.tol)))
}

/// Find a sign change of `f` in the bracket `[a, b]` by bisection (ADR-0009; NUM-012, NUM-014,
/// API-003).
///
/// `a` and `b` may come in either order; `f(a)` is evaluated first, then `f(b)`, then the
/// midpoints `lo/2 + hi/2` (no overflow, at most one rounding), each strictly inside the current
/// bracket while the run has not stopped; `f` is only ever called with finite points of
/// `[a, b]`. Every evaluation, ends included, counts towards
/// [`evaluations`](RootResult::evaluations) and the cap.
///
/// **Stopping rules**, checked on each evaluation in this order: NaN
/// ([`Termination::NanEncountered`]), exact zero (`f(x) == 0`, [`Termination::ExactZero`]),
/// residual (`|f(x)| ≤ f_tol` with `f_tol > 0`, [`Termination::Residual`]), bracket width
/// (`hi/2 − lo/2 ≤ δ(x̂)`, i.e. the bracket at most `2δ(x̂)` wide, [`Termination::BracketWidth`]),
/// then the cap ([`Termination::IterationCap`]). A non-finite end is rejected before any
/// evaluation, and `a == b` with `f(a) ≠ 0`, or end values of the same sign, give
/// [`Termination::InvalidBracket`]. Signs are tested by comparing each value with zero, never by a
/// product of values; infinite values are signs like any other.
///
/// **Error bound.** On [`Termination::BracketWidth`] the bracket holds a sign change of the
/// computed `f` and `x̂` is one of its ends, so `|x̂ − x_c| ≤ 2δ(x̂)` for that sign change `x_c`, and
/// `|x̂ − x*| ≤ 2δ + w` for the true root `x*`, where `w = E_f/|f′(x*)|` and `E_f` bounds the
/// absolute evaluation error of the caller's `f` near `x*` (ADR-0009). The solver controls `2δ`;
/// `f` controls `w`.
///
/// **Cap.** The default cap is the guaranteed bound `N + 4`, `N = ⌈log₂((b − a)/(2δ_min))⌉` with
/// `δ_min = δ` at the point of `[a, b]` nearest to zero: `N + 2` midpoints bring the width below
/// `2δ_min` even with the rounding of the midpoints (ADR-0009), plus the 2 ends. N is computed from
/// binary significands and exponents (integer arithmetic) as N̂, with `N ≤ N̂ ≤ N + 1` and
/// `N̂ ≤ 2046` for every finite bracket, so the default cap is at most 2050
/// and is reached only if the bound fails. A caller's [`Options::max_evals`] replaces it. For a
/// non-finite end the reported cap is the caller's, or 0.
///
/// Deterministic (NUM-015): for the same inputs and a deterministic `f`, the same points are
/// evaluated and the result is bit-identical on every target. Nothing panics or allocates.
///
/// ```
/// use ferro_fidelity_roots::{Options, Termination, bisect};
///
/// // x² − 2 on [1, 2] (ends in either order), to the full f64 resolution.
/// let r = bisect(|x: f64| x * x - 2.0, 2.0, 1.0, &Options::default());
/// assert_eq!(r.termination, Termination::BracketWidth);
/// assert!(r.converged());
/// let (lo, hi) = (r.bracket.lo, r.bracket.hi);
/// assert!(lo <= hi && r.bracket.f_lo < 0.0 && r.bracket.f_hi > 0.0);
/// assert!(hi - lo <= 2.0 * Options::<f64>::default().tol.delta(r.root));
/// assert!((r.root - core::f64::consts::SQRT_2).abs() <= 4.0 * f64::EPSILON);
/// assert!(r.evaluations <= r.cap);
/// assert_eq!(r.f_root, r.root * r.root - 2.0);
/// assert!(r.last_x == lo || r.last_x == hi); // the last midpoint became an end
/// ```
pub fn bisect<T: Real, F: FnMut(T) -> T>(f: F, a: T, b: T, opts: &Options<T>) -> RootResult<T> {
    let mut run = Run {
        f,
        opts,
        evaluations: 0,
        cap: opts.max_evals.unwrap_or(0),
        last_x: nan(),
    };
    if !(Real::is_finite(a) && Real::is_finite(b)) {
        return run.without_root(ordered(a, b, nan(), nan()), Termination::InvalidBracket);
    }
    let (lo, hi) = if b < a { (b, a) } else { (a, b) };
    run.cap = cap_in_force(lo, hi, opts, |n| n + BISECT_CAP_EXTRA);
    if run.cap_reached() {
        return run.without_root(ordered(a, b, nan(), nan()), Termination::IterationCap);
    }
    let mut br = match evaluate_ends(&mut run, a, b) {
        Ends::Done(result) => return result,
        Ends::Bracket(br) => br,
    };
    let lo_positive = classify(br.f_lo) == Class::Positive;
    loop {
        let (x_hat, _) = best(&br);
        if half_width(br.lo, br.hi) <= opts.tol.delta(x_hat) {
            return run.at_best(br, Termination::BracketWidth);
        }
        if run.cap_reached() {
            return run.at_best(br, Termination::IterationCap);
        }
        let m = midpoint(br.lo, br.hi);
        let fm = run.eval(m);
        match classify(fm) {
            Class::Nan => return run.at_best(br, Termination::NanEncountered),
            Class::Zero => return run.exact_zero(m, fm),
            c => {
                if (c == Class::Positive) == lo_positive {
                    br.lo = m;
                    br.f_lo = fm;
                } else {
                    br.hi = m;
                    br.f_hi = fm;
                }
            }
        }
        if run.residual_met(fm) {
            return run.at_best(br, Termination::Residual);
        }
    }
}
