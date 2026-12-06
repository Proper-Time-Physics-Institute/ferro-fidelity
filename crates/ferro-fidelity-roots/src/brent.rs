// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Brent's method: the procedure `zero` of Brent 1971 (ADR-0009, NUM-012, NUM-014).
//!
//! Implemented from the paper (R. P. Brent, "An algorithm with guaranteed convergence for finding
//! a zero of a function", The Computer Journal 14(4), 422-425, 1971, doi:10.1093/comjnl/14.4.422;
//! the author's scan recorded in ADR-0009): the description of its Sections 3 (the step, the
//! forced bisection), 4 (inverse quadratic interpolation and the 3/4 acceptance test) and 6 (the
//! tolerance), and the ALGOL 60 procedure `zero` of its Appendix, whose labels `int` and `ext`
//! the comments below use. No other implementation was read.
//!
//! **Tolerance.** The paper takes `tol = 2·macheps·|b| + t` at the current best point `b` and
//! stops when `|m| ≤ tol`, `m = (c − b)/2`, i.e. when `|c − b| ≤ 2·tol` (Section 6). Here `tol`
//! is δ(x̂) of ADR-0009, `δ(x) = max(abs, 2⁻¹⁰²²) + max(rel, EPSILON)·|x|`, at x̂ = b; with
//! `rel = 2·macheps` and `abs = t` (above the floors) this is the paper's `tol` exactly, and the
//! same δ is used wherever the procedure uses `tol` (the forced-bisection test `|e| < tol`, the
//! acceptance test, the minimum step).
//!
//! Departures, all on inputs where the paper's arithmetic is undefined or on exact ties
//! (ADR-0009):
//! * signs are compared one value at a time (the procedure's own test `fb > 0 ≡ fc > 0`), never by
//!   a product; NaN, exact zero, residual, bracket width and cap are checked in the order of
//!   ADR-0009;
//! * at a tie `|f(c)| = |f(b)|` the lower end becomes `b` (the procedure keeps `b`), so that `b`
//!   is always the reported x̂ (ties: `lo`) and the result does not depend on the order of `a`
//!   and `b`;
//! * the bisection point is the midpoint `lo/2 + hi/2` of ADR-0009 (the procedure takes
//!   `b + m`, which can differ by a rounding), and `m` is formed as `c/2 − b/2` (no overflow);
//! * a step that would use an infinite function value is a bisection, and a trial point that is
//!   not finite, or that rounding leaves outside the open bracket, is replaced by the midpoint,
//!   so that `f` is only evaluated at finite points strictly inside the bracket.

use crate::bisect::{Ends, Run, cap_in_force, evaluate_ends, nan, ordered};
use crate::cap::{Class, classify, half_width, midpoint};
use crate::types::{Bracket, Options, RootResult, Termination};
use ferro_fidelity_real::Real;

/// Halvings beyond N in the default cap: `N + 1` bisections bring the width below `2δ_min` even
/// with the rounding of the midpoints (the factor 1.96 of ADR-0009 is below 2).
const EXTRA_HALVINGS: u32 = 1;

/// End evaluations in the default cap: f(a) and f(b).
const END_EVALS: u32 = 2;

/// The default cap `2(N̂ + 1)² + 2` (ADR-0009, ROOTS-BOUND-BRENT-EVALS): at most `2(N + 1)` steps
/// between two bisections (Brent 1971 Section 3) and at most `N + 1` bisections, plus the two
/// ends. `N̂ ≤ 2046` keeps it below 2³².
const fn default_cap(n_hat: u32) -> u32 {
    let k = n_hat + EXTRA_HALVINGS;
    2 * k * k + END_EVALS
}

/// A point with its function value as evaluated.
#[derive(Clone, Copy)]
struct Point<T> {
    x: T,
    f: T,
}

/// The state of the procedure `zero`: `b` the best point so far, `c` the other end of the
/// bracket (`f(b)` and `f(c)` of opposite signs, `|f(b)| ≤ |f(c)|` after `ext`), `a` the
/// previous `b`, `d` the last step and `e` the step before it (Brent 1971 Section 3).
struct Zero<'o, T, F> {
    run: Run<'o, T, F>,
    a: Point<T>,
    b: Point<T>,
    c: Point<T>,
    d: T,
    e: T,
}

/// Every value finite (an infinite function value takes no part in interpolation, ADR-0009).
fn all_finite<T: Real>(values: &[T]) -> bool {
    values.iter().all(|&v| Real::is_finite(v))
}

impl<T: Real, F: FnMut(T) -> T> Zero<'_, T, F> {
    /// The bracket `[b, c]` as reported, ordered.
    fn bracket_now(&self) -> Bracket<T> {
        if self.c.x < self.b.x {
            Bracket {
                lo: self.c.x,
                hi: self.b.x,
                f_lo: self.c.f,
                f_hi: self.b.f,
            }
        } else {
            Bracket {
                lo: self.b.x,
                hi: self.c.x,
                f_lo: self.b.f,
                f_hi: self.c.f,
            }
        }
    }

    /// Label `int` of the procedure: the new `b` and the old `b` (now `a`) have the same sign, so
    /// the other end becomes `a`: `c := a; fc := fa; d := e := b − a`.
    fn int(&mut self) {
        self.c = self.a;
        let step = self.b.x - self.a.x;
        self.d = step;
        self.e = step;
    }

    /// Label `ext`: if `|fc| < |fb|`, exchange so that `b` is the best point (`a := b; b := c;
    /// c := a`); at a tie the lower end becomes `b` (see the module notes).
    fn ext(&mut self) {
        let (fb, fc) = (Real::abs(self.b.f), Real::abs(self.c.f));
        if fc < fb || (fc == fb && self.c.x < self.b.x) {
            self.a = self.b;
            self.b = self.c;
            self.c = self.a;
        }
    }

    /// The step `d` of Sections 3-4 for the tolerance `tol` and `m = (c − b)/2`, and whether it
    /// is a bisection. A bisection is forced if `|e| < tol` or `|f(a)| ≤ |f(b)|` (the step before
    /// last was too small, or the last one did not reduce |f|), or if a value is infinite;
    /// otherwise linear interpolation (`a = c`) or inverse quadratic interpolation through `a`,
    /// `b`, `c` gives `p/q`, accepted only if `2p < 3mq − |tol·q|` (the point lies between `b`
    /// and `b + 3m/2`, Section 4) and `p < |e q/2|` (the step is less than half the step before
    /// last, Section 3).
    fn step(&mut self, m: T, tol: T) -> Option<T> {
        let (a, b, c) = (self.a, self.b, self.c);
        if Real::abs(self.e) < tol
            || Real::abs(a.f) <= Real::abs(b.f)
            || !all_finite(&[a.f, b.f, c.f])
        {
            // "See if a bisection is forced": d := e := m.
            self.d = m;
            self.e = m;
            return None;
        }
        let s = b.f / a.f;
        let (mut p, mut q) = if a.x == c.x {
            // Linear interpolation: p := 2ms; q := 1 − s.
            (T::TWO * m * s, T::ONE - s)
        } else {
            // Inverse quadratic interpolation: q := fa/fc; r := fb/fc;
            // p := s(2mq(q − r) − (b − a)(r − 1)); q := (q − 1)(r − 1)(s − 1).
            let q = a.f / c.f;
            let r = b.f / c.f;
            let p = s * (T::TWO * m * q * (q - r) - (b.x - a.x) * (r - T::ONE));
            (p, (q - T::ONE) * (r - T::ONE) * (s - T::ONE))
        };
        // if p > 0 then q := −q else p := −p.
        if p > T::ZERO {
            q = -q;
        } else {
            p = -p;
        }
        // s := e; e := d.
        let e_old = self.e;
        self.e = self.d;
        // if 2p < 3mq − |tol·q| ∧ p < |0.5·s·q| then d := p/q else d := e := m. (A NaN anywhere
        // fails both comparisons and gives a bisection.)
        let three = T::from_i32(3);
        if T::TWO * p < three * m * q - Real::abs(tol * q)
            && p < Real::abs(Real::scale(e_old * q, 0.5))
        {
            let d = p / q;
            self.d = d;
            Some(d)
        } else {
            self.d = m;
            self.e = m;
            None
        }
    }

    /// The procedure from `ext` on; returns only through a stopping rule.
    fn solve(&mut self) -> RootResult<T> {
        loop {
            // ext: make b the best point.
            self.ext();
            let br = self.bracket_now();
            // tol := 2·macheps·|b| + t, here δ(b); m := 0.5(c − b), here c/2 − b/2.
            let tol = self.run.opts.tol.delta(self.b.x);
            let m = Real::scale(self.c.x, 0.5) - Real::scale(self.b.x, 0.5);
            // if |m| > tol ∧ fb ≠ 0 (fb = 0 has already stopped the run as an exact zero).
            if half_width(br.lo, br.hi) <= tol {
                return self.run.at_best(br, Termination::BracketWidth);
            }
            if self.run.cap_reached() {
                return self.run.at_best(br, Termination::IterationCap);
            }
            let interpolated = self.step(m, tol);
            // b := b + (if |d| > tol then d else if m > 0 then tol else −tol); a bisection is the
            // midpoint of [b, c].
            let mut x = match interpolated {
                None => midpoint(br.lo, br.hi),
                Some(d) => {
                    if Real::abs(d) > tol {
                        self.b.x + d
                    } else if m > T::ZERO {
                        self.b.x + tol
                    } else {
                        self.b.x - tol
                    }
                }
            };
            if !(Real::is_finite(x) && br.lo < x && x < br.hi) {
                // Rounding left the point on or outside an end (exact arithmetic would not): the
                // midpoint, strictly inside while the bracket is wider than 2δ (ADR-0009).
                x = midpoint(br.lo, br.hi);
            }
            // a := b; fa := fb; fb := f(b).
            self.a = self.b;
            let fx = self.run.eval(x);
            let class = classify(fx);
            match class {
                Class::Nan => return self.run.at_best(br, Termination::NanEncountered),
                Class::Zero => return self.run.exact_zero(x, fx),
                Class::Positive | Class::Negative => {}
            }
            self.b = Point { x, f: fx };
            // go to if fb > 0 ≡ fc > 0 then int else ext.
            if class == classify(self.c.f) {
                self.int();
            }
            if self.run.residual_met(fx) {
                return self.run.at_best(self.bracket_now(), Termination::Residual);
            }
        }
    }
}

/// Find a sign change of `f` in the bracket `[a, b]` with Brent's method, the procedure `zero` of
/// Brent 1971 (ADR-0009; NUM-012, NUM-014, API-003).
///
/// Each step costs one evaluation: inverse quadratic interpolation through the last three points,
/// or linear interpolation through two, accepted only when the new point lies in the first three
/// quarters of the way from the best point `b` to the other end `c` and the step is less than half
/// the step before last; otherwise, and whenever the step before last was shorter than δ or the
/// last step did not reduce `|f|`, a bisection. Steps shorter than δ are lengthened to δ. The
/// order of convergence to a simple zero is at least 1.618 (Brent 1971 Section 5).
///
/// The rules are those of [`bisect`](crate::bisect): `a` and `b` in either order (the result does
/// not depend on it), `f(a)` evaluated first, then `f(b)`; every evaluation counts towards
/// [`evaluations`](RootResult::evaluations) and the cap; `f` is only called with finite points
/// strictly inside the current bracket (the ends apart); stopping rules on each evaluation in the
/// order NaN, exact zero, residual, bracket width (`hi/2 − lo/2 ≤ δ(x̂)`), cap. Signs are tested by
/// comparing each value with zero, never by a product of values. Infinite function values are
/// signs like any other but take no part in interpolation: a step that would use one is a
/// bisection.
///
/// **Error bound.** On [`Termination::BracketWidth`] the bracket holds a sign change of the
/// computed `f` and `x̂` is one of its ends, so `|x̂ − x*| ≤ 2δ(x̂) + w` with `w = E_f/|f′(x*)|`,
/// where `E_f` bounds the absolute evaluation error of the caller's `f` near the root (ADR-0009).
///
/// **Cap.** The default cap is the guaranteed bound `2(N + 1)² + 2`: a bisection is done at least
/// once in every `2·log₂(|b − c|/δ)` consecutive steps (Brent 1971 Section 3), so at most
/// `2(N + 1)` steps separate two bisections, and `N + 1` bisections bring the bracket below
/// `2δ_min` even with the rounding of the midpoints, plus f(a) and f(b) (ADR-0009). The bound is
/// loose (Brent 1971 Section 2: "about (log₂((b − a)/δ))²"); it is a backstop, not a prediction.
/// `N = ⌈log₂((b − a)/(2δ_min))⌉` is computed as N̂ from binary exponents (`N ≤ N̂ ≤ N + 1`,
/// `N̂ ≤ 2046`), so the default cap is at most 8 380 420 and is reached only if the bound fails.
/// A caller's [`Options::max_evals`] replaces it.
///
/// **Paper's tolerance.** The paper's `tol = 2·macheps·|b| + t` is δ(x̂) with `rel = 2·macheps`
/// and `abs = t`, and its stopping test `|m| ≤ tol` is the width test `hi − lo ≤ 2δ(x̂)` (Brent
/// 1971 Section 6), which is also APS 1995 criterion (25); this is how the f64 test vectors
/// compare with the Brent counts of APS 1995 Tables IV-VI.
///
/// Deterministic (NUM-015): for the same inputs and a deterministic `f`, the same points are
/// evaluated and the result is bit-identical on every target. Nothing panics or allocates.
///
/// ```
/// use ferro_fidelity_roots::{Options, Termination, brent};
///
/// // x² − 2 on [1, 2], to the full f64 resolution.
/// let r = brent(|x: f64| x * x - 2.0, 1.0, 2.0, &Options::default());
/// assert!(matches!(r.termination, Termination::BracketWidth | Termination::ExactZero));
/// assert!((r.root - core::f64::consts::SQRT_2).abs() <= 4.0 * f64::EPSILON);
/// assert!(r.evaluations <= r.cap);
/// ```
pub fn brent<T: Real, F: FnMut(T) -> T>(f: F, a: T, b: T, opts: &Options<T>) -> RootResult<T> {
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
    let lo = Point {
        x: br.lo,
        f: br.f_lo,
    };
    let hi = Point {
        x: br.hi,
        f: br.f_hi,
    };
    // fa := f(a); fb := f(b); int: c := a; fc := fa; d := e := b − a. The ends are taken in
    // their order (b = hi, a = lo), so that the run does not depend on the order given.
    let mut zero = Zero {
        run,
        a: lo,
        b: hi,
        c: lo,
        d: T::ZERO,
        e: T::ZERO,
    };
    zero.int();
    zero.solve()
}
