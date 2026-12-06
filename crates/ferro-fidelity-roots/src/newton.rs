// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Safeguarded Newton on a bracket (ADR-0009, NUM-013, NUM-014).
//!
//! The design is ADR-0009's (option B1): Newton steps from the best end of a bracket that always
//! holds a sign change of the computed `f`, each step accepted only when it is safe and the
//! bracket shrinks fast enough, otherwise a bisection; a closing evaluation at δ from the iterate
//! when a Newton step is shorter than δ. The step-length rule is the rule of Brent 1971 Section 3
//! (a step must be less than half the step before last; R. P. Brent, "An algorithm with
//! guaranteed convergence for finding a zero of a function", The Computer Journal 14(4),
//! 422-425, 1971, doi:10.1093/comjnl/14.4.422, the author's scan recorded in ADR-0009), applied to
//! Newton steps. No implementation of any Newton method was read.

use crate::bisect::{Ends, Run, best, cap_in_force, evaluate_ends, nan, ordered};
use crate::cap::{Class, classify, half_width, midpoint};
use crate::types::{Bracket, Options, RootResult, Termination};
use core::cell::Cell;
use ferro_fidelity_real::Real;

/// Windows of 5 iterations beyond N in the default cap: `N + 2` windows bring the width below
/// `2δ_min` even with the rounding of the midpoints (the factor 1.96 of ADR-0009 is below 2).
const EXTRA_WINDOWS: u32 = 2;

/// Iterations per window: in any 5 consecutive iterations either the first 4 halve the bracket or
/// the 5th is a forced bisection.
const WINDOW: u32 = 5;

/// Evaluations outside the iterations in the default cap: f(a), f(b), the seed and 1 of slack.
const OUTSIDE_ITERATIONS: u32 = 4;

/// The default cap `5(N̂ + 2) + 4` (ADR-0009, ROOTS-BOUND-NEWTON-EVALS). `N̂ ≤ 2046` keeps it
/// far below 2³².
const fn default_cap(n_hat: u32) -> u32 {
    WINDOW * (n_hat + EXTRA_WINDOWS) + OUTSIDE_ITERATIONS
}

/// A point with `f` and `f′` as evaluated.
#[derive(Clone, Copy)]
struct Point<T> {
    x: T,
    f: T,
    df: T,
}

/// What the next evaluation is.
enum Step<T> {
    /// The accepted Newton point, and the length of the step.
    Newton(T, T),
    /// The closing evaluation at δ from the iterate towards the far end, and δ.
    Closing(T, T),
    /// The midpoint of the bracket.
    Bisection,
}

/// The state of a run: the bracket `[lo, hi]` (end values of opposite signs), the steps, and the
/// half widths of the last four iterations.
struct Newton<'o, T, F> {
    run: Run<'o, T, F>,
    lo: Point<T>,
    hi: Point<T>,
    /// The sign of `f(lo)`, fixed for the run (the ends keep their signs).
    lo_positive: bool,
    /// Half the length of the last step (`d/2` in Brent's notation).
    last_half: T,
    /// Half the length of the step before last (`e/2`): a Newton step is accepted only if it is
    /// at most this long.
    before_last_half: T,
    /// The half widths before the last four iterations, oldest first.
    widths: [T; 4],
    /// Iterations so far: every evaluation after the two ends and the seed.
    iterations: u32,
}

impl<T: Real, F: FnMut(T) -> T> Newton<'_, T, F> {
    /// The bracket as reported.
    fn bracket(&self) -> Bracket<T> {
        Bracket {
            lo: self.lo.x,
            hi: self.hi.x,
            f_lo: self.lo.f,
            f_hi: self.hi.f,
        }
    }

    /// The best end, `x̂` (smaller `|f|`, ties: `lo`), with its derivative, and whether it is `lo`.
    fn best_end(&self) -> (Point<T>, bool) {
        if Real::abs(self.lo.f) <= Real::abs(self.hi.f) {
            (self.lo, true)
        } else {
            (self.hi, false)
        }
    }

    /// Put the evaluated point `p` (strictly inside, `f(p)` neither NaN nor zero) in place of the
    /// end with the same sign.
    fn replace_end(&mut self, p: Point<T>, class: Class) {
        if (class == Class::Positive) == self.lo_positive {
            self.lo = p;
        } else {
            self.hi = p;
        }
    }

    /// Record the half width `h` before this iteration and say whether the iteration is a forced
    /// bisection: from the fifth iteration on, when the bracket is wider than half its width four
    /// iterations earlier (ADR-0009).
    fn window(&mut self, h: T) -> bool {
        let [oldest, w3, w2, w1] = self.widths;
        self.widths = [w3, w2, w1, h];
        self.iterations += 1;
        self.iterations > 4 && h > Real::scale(oldest, 0.5)
    }

    /// The step from `base` (an end of the bracket; `base_is_lo` says which) with the tolerance
    /// `tol = δ(base)`.
    fn choose(&self, base: Point<T>, base_is_lo: bool, tol: T, forced: bool) -> Step<T> {
        let (lo, hi) = (self.lo.x, self.hi.x);
        // A forced bisection, or no usable derivative or value at the base: f′ zero, NaN or
        // infinite, or an infinite f (which takes no part in a step, as in the other solvers).
        if forced || base.df == T::ZERO || !Real::is_finite(base.df) || !Real::is_finite(base.f) {
            return Step::Bisection;
        }
        // The Newton step −f/f′; it must point into the bracket (a NaN fails the comparisons).
        let step = -(base.f / base.df);
        let inward = if base_is_lo {
            step >= T::ZERO
        } else {
            step <= T::ZERO
        };
        if !(Real::is_finite(step) && inward) {
            return Step::Bisection;
        }
        // Brent 1971 Section 3, applied to Newton steps: at most half the step before last (both
        // lengths are finite here).
        let length = Real::abs(step);
        if length > self.before_last_half {
            return Step::Bisection;
        }
        if length < tol {
            // One-sided iterates shrink the bracket from one side only: evaluate at δ from the
            // iterate towards the far end, which closes the bracket to δ if the root is that
            // close.
            let x = if base_is_lo {
                base.x + tol
            } else {
                base.x - tol
            };
            return if Real::is_finite(x) && lo < x && x < hi {
                Step::Closing(x, tol)
            } else {
                Step::Bisection
            };
        }
        let x = base.x + step;
        if Real::is_finite(x) && lo < x && x < hi {
            // The length actually taken, after the rounding of x.
            Step::Newton(x, Real::abs(x - base.x))
        } else {
            Step::Bisection
        }
    }

    /// Evaluate `x` (finite, strictly inside the bracket) and read `f′` from `derivative`; NaN and
    /// an exact zero end the run.
    fn evaluate(
        &mut self,
        x: T,
        derivative: &Cell<(T, T)>,
    ) -> Result<(Point<T>, Class), RootResult<T>> {
        let br = self.bracket();
        let f = self.run.eval(x);
        let df = derivative.get().1;
        let class = classify(f);
        match class {
            Class::Nan => Err(self.run.at_best(br, Termination::NanEncountered)),
            Class::Zero => Err(self.run.exact_zero(x, f)),
            Class::Positive | Class::Negative => Ok((Point { x, f, df }, class)),
        }
    }

    /// The run after the ends: the seed (if any), then the iterations, until a stopping rule.
    fn solve(&mut self, seed: Option<T>, derivative: &Cell<(T, T)>) -> RootResult<T> {
        let mut seed = seed;
        let mut from_seed = None;
        loop {
            let br = self.bracket();
            let (x_hat, _) = best(&br);
            let h = half_width(br.lo, br.hi);
            if h <= self.run.opts.tol.delta(x_hat) {
                return self.run.at_best(br, Termination::BracketWidth);
            }
            if self.run.cap_reached() {
                return self.run.at_best(br, Termination::IterationCap);
            }
            if let Some(s) = seed.take() {
                // The seed (strictly inside, checked by the caller): evaluated before the first
                // Newton step, which starts from it; not an iteration.
                let (p, class) = match self.evaluate(s, derivative) {
                    Ok(v) => v,
                    Err(result) => return result,
                };
                self.replace_end(p, class);
                from_seed = Some(p);
                if self.run.residual_met(p.f) {
                    return self.run.at_best(self.bracket(), Termination::Residual);
                }
                continue;
            }
            let forced = self.window(h);
            // The base: the seed for the first step, then the best end.
            let (base, base_is_lo) = match from_seed.take() {
                Some(p) => (p, p.x == self.lo.x),
                None => self.best_end(),
            };
            let tol = self.run.opts.tol.delta(base.x);
            let x = match self.choose(base, base_is_lo, tol, forced) {
                Step::Newton(x, length) | Step::Closing(x, length) => {
                    self.before_last_half = self.last_half;
                    self.last_half = Real::scale(length, 0.5);
                    x
                }
                Step::Bisection => {
                    // As in Brent's procedure after a bisection, d := e := m (half the width).
                    let half = Real::scale(h, 0.5);
                    self.last_half = half;
                    self.before_last_half = half;
                    midpoint(br.lo, br.hi)
                }
            };
            let (p, class) = match self.evaluate(x, derivative) {
                Ok(v) => v,
                Err(result) => return result,
            };
            self.replace_end(p, class);
            if self.run.residual_met(p.f) {
                return self.run.at_best(self.bracket(), Termination::Residual);
            }
        }
    }
}

/// Find a sign change of `f` in the bracket `[a, b]` with safeguarded Newton, given a closure
/// returning `(f(x), f′(x))` and an optional seed (ADR-0009; NUM-013, NUM-014, API-003).
///
/// After `f(a)` and `f(b)` (in that order; `a` and `b` in either order) and the seed, if it is
/// finite and strictly inside the bracket (otherwise it is ignored and not evaluated), each
/// iteration takes the Newton point `x_b − f(x_b)/f′(x_b)` from the base `x_b`: the seed for the
/// first step, then the best end (the end with the smaller `|f|`, ties: `lo`). The point is
/// accepted only when
/// * the step is finite and points into the bracket, the point is strictly inside it, and `f(x_b)`
///   and `f′(x_b)` are finite with `f′(x_b) ≠ 0`;
/// * the step is at most half the step before last (Brent 1971 Section 3, applied to Newton steps;
///   after a bisection both steps are set to half the width bisected, as in Brent's procedure,
///   and before the first step to the width of the bracket);
/// * the bracket is at most half as wide as it was 4 iterations earlier (from the fifth iteration
///   on);
///
/// otherwise the iteration is a **bisection** at the midpoint `lo/2 + hi/2`. When an accepted
/// Newton step is shorter than `δ(x_b)`, the **closing evaluation** is made instead, at
/// `δ(x_b)` from `x_b` towards the far end of the bracket, which closes the bracket to at most
/// `2δ` if the root is that close (one-sided Newton iterates shrink the bracket from one side
/// only). Every evaluated point becomes an end of the bracket, so the bracket always holds a sign
/// change of the computed `f`; `f′` only steers the steps.
///
/// **Iteration counting.** One call of the closure, which returns `f` and `f′` together, is one
/// evaluation; every evaluation counts towards [`evaluations`](RootResult::evaluations) and the
/// cap. An **iteration** is every evaluation after the two ends and the seed: Newton points,
/// bisections and closing evaluations alike, so repeated closing evaluations cannot postpone a
/// forced bisection. Since widths never grow, in any 5 consecutive iterations either the first 4
/// halve the bracket or the 5th is a forced bisection.
///
/// The other rules are those of [`bisect`](crate::bisect): the closure is only called with finite
/// points strictly inside the current bracket (the ends apart); stopping rules on each evaluation
/// in the order NaN of `f` ([`Termination::NanEncountered`]), exact zero, residual, bracket width
/// (`hi/2 − lo/2 ≤ δ(x̂)`), cap. Signs are tested by comparing each value of `f` with zero, never
/// by a product of values. A NaN, zero or infinite `f′` is not an error: the iteration is a
/// bisection. Infinite values of `f` are signs like any other but never start a Newton step.
///
/// **Error bound.** On [`Termination::BracketWidth`] the bracket holds a sign change of the
/// computed `f` and `x̂` is one of its ends, so `|x̂ − x*| ≤ 2δ(x̂) + w` with `w = E_f/|f′(x*)|`,
/// where `E_f` bounds the absolute evaluation error of the caller's `f` near the root (ADR-0009).
/// The error of the caller's `f′` affects only the speed, never the bracket.
///
/// **Cap.** The default cap is the guaranteed bound `5(N + 2) + 4`: every window of 5 iterations
/// halves the bracket, so `N + 2` windows bring it below `2δ_min` even with the rounding of the
/// midpoints, plus f(a), f(b), the seed and 1 of slack (ADR-0009).
/// `N = ⌈log₂((b − a)/(2δ_min))⌉` is computed as N̂ from binary exponents (`N ≤ N̂ ≤ N + 1`,
/// `N̂ ≤ 2046`), so the default cap is at most 10 244 and is reached only if the bound fails.
/// A caller's [`Options::max_evals`] replaces it.
///
/// Deterministic (NUM-015): for the same inputs and a deterministic closure, the same points are
/// evaluated and the result is bit-identical on every target. Nothing panics or allocates.
///
/// ```
/// use ferro_fidelity_roots::{Options, Termination, newton_bracketed};
///
/// // x² − 2 on [1, 2] from the seed 1.5, to the full f64 resolution.
/// let r = newton_bracketed(|x: f64| (x * x - 2.0, 2.0 * x), 1.0, 2.0, Some(1.5), &Options::default());
/// assert!(matches!(r.termination, Termination::BracketWidth | Termination::ExactZero));
/// assert!((r.root - core::f64::consts::SQRT_2).abs() <= 4.0 * f64::EPSILON);
/// assert!(r.evaluations <= r.cap);
/// let (lo, hi) = (r.bracket.lo, r.bracket.hi);
/// assert!(lo <= hi && r.bracket.f_lo <= 0.0 && r.bracket.f_hi >= 0.0);
/// ```
pub fn newton_bracketed<T: Real, F: FnMut(T) -> (T, T)>(
    mut f_df: F,
    a: T,
    b: T,
    seed: Option<T>,
    opts: &Options<T>,
) -> RootResult<T> {
    // f′ of the last two evaluations, so that the shared end evaluation can be reused.
    let derivative = Cell::new((nan::<T>(), nan::<T>()));
    let f = |x: T| {
        let (v, d) = f_df(x);
        derivative.set((derivative.get().1, d));
        v
    };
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
    run.cap = cap_in_force(lo, hi, opts, default_cap);
    if run.cap_reached() {
        return run.without_root(ordered(a, b, nan(), nan()), Termination::IterationCap);
    }
    let br = match evaluate_ends(&mut run, a, b) {
        Ends::Done(result) => return result,
        Ends::Bracket(br) => br,
    };
    let (df_a, df_b) = derivative.get();
    let (df_lo, df_hi) = if b < a { (df_b, df_a) } else { (df_a, df_b) };
    let h = half_width(br.lo, br.hi);
    let seed = seed.filter(|&s| Real::is_finite(s) && br.lo < s && s < br.hi);
    let mut newton = Newton {
        run,
        lo: Point {
            x: br.lo,
            f: br.f_lo,
            df: df_lo,
        },
        hi: Point {
            x: br.hi,
            f: br.f_hi,
            df: df_hi,
        },
        lo_positive: classify(br.f_lo) == Class::Positive,
        // Before the first step both steps are the width of the bracket (half of it stored).
        last_half: h,
        before_last_half: h,
        widths: [nan(); 4],
        iterations: 0,
    };
    newton.solve(seed, &derivative)
}
