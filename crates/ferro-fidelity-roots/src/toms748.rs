// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! TOMS 748: Algorithm 4.2 of Alefeld, Potra & Shi 1995 (ADR-0009, NUM-012, NUM-014), the default
//! solver [`find_root`].
//!
//! Implemented from the paper's description (G. E. Alefeld, F. A. Potra & Y. Shi, "Algorithm 748:
//! Enclosing zeros of continuous functions", ACM TOMS 21(3), 327-344, 1995,
//! doi:10.1145/210089.210111; the PDF recorded in ADR-0009): the subroutines *bracket* and
//! *Newton-Quadratic* of its Section 2, *ipzero* (inverse cubic interpolation) of Section 3,
//! Algorithm 4.2 of Section 4 with μ = 0.5, and the modified *bracket* subroutine of Section 6
//! with λ = 0.7, with the tolerance δ of ADR-0009 in place of the paper's `tole`. Its published
//! Fortran was not used. Step numbers in the comments (4.2.1, 4.1.6, …) are the paper's.
//!
//! Departures, all on inputs where the paper's arithmetic is undefined or where it relies on exact
//! arithmetic (ADR-0009): signs are compared one value at a time (never by a product such as
//! `f(a)f(c) < 0` or `A f(a) > 0`), and the distinctness test `Π_{i≠j}(f_i − f_j) ≠ 0` of steps
//! 4.2.3 and 4.2.5 is evaluated as pairwise inequalities (a product of differences can underflow);
//! a step that would use an infinite function value is replaced by a bisection; and a trial point
//! that is not finite, or that rounding leaves outside the open bracket, is replaced by the
//! midpoint, so that `f` is only evaluated at finite points strictly inside the bracket.

use crate::bisect::{Ends, Run, best, cap_in_force, evaluate_ends, nan, ordered};
use crate::cap::{Class, classify, half_width, midpoint};
use crate::types::{Bracket, Options, RootResult, Termination};
use core::ops::ControlFlow;
use ferro_fidelity_real::Real;

/// λ of the modified subroutine *bracket* (APS 1995 Section 6: "in our experiments we took
/// λ = 0.7").
const LAMBDA: f64 = 0.7;

/// μ of Algorithm 4.2 (APS 1995 Sections 2 and 4: "usually chosen as μ = 0.5"), the factor by which
/// one iteration must shrink the bracket before the closing bisection is skipped.
const MU: f64 = 0.5;

/// Evaluations per halving iteration in the default cap (APS 1995 Section 4: Algorithm 4.2
/// "requires at most 4" function evaluations per iteration).
const EVALS_PER_ITERATION: u32 = 4;

/// Halving iterations beyond N in the default cap: N + 2 iterations bring the width below 2δ even
/// with the rounding of the midpoints (ADR-0009, ROOTS-BOUND-TOMS748-EVALS).
const EXTRA_ITERATIONS: u32 = 2;

/// Evaluations before the first iteration: f(a), f(b) and the secant point of steps 4.2.1-4.2.2.
const START_EVALS: u32 = 3;

/// The default cap `4(N̂ + 2) + 3` (ADR-0009, ROOTS-BOUND-TOMS748-EVALS).
const fn default_cap(n_hat: u32) -> u32 {
    EVALS_PER_ITERATION * (n_hat + EXTRA_ITERATIONS) + START_EVALS
}

/// A point with its function value as evaluated.
#[derive(Clone, Copy)]
struct Point<T> {
    x: T,
    f: T,
}

/// A run of Algorithm 4.2: the bracket `[a, b]` (`a < b`, `f(a)` and `f(b)` of opposite signs)
/// and the point `d` outside it that the last call of *bracket* discarded (APS 1995 Section 2:
/// `f(a)f(d) > 0` if `d < a`, `f(d)f(b) > 0` if `d > b`).
struct Toms<'o, T, F> {
    run: Run<'o, T, F>,
    a: Point<T>,
    b: Point<T>,
    d: Point<T>,
    /// The class (sign) of `f(a)`; `f(b)` has the other sign.
    a_class: Class,
}

/// Every value finite (an infinite function value takes no part in interpolation, ADR-0009).
fn all_finite<T: Real>(values: &[T]) -> bool {
    values.iter().all(|&v| Real::is_finite(v))
}

/// The first divided difference `f[p, q] = (f(q) − f(p))/(q − p)`.
fn divided_difference<T: Real>(p: Point<T>, q: Point<T>) -> T {
    (q.f - p.f) / (q.x - p.x)
}

/// The four values pairwise distinct: the test `Π_{i≠j}(f_i − f_j) ≠ 0` of steps 4.2.3 and 4.2.5,
/// written without the product (which can underflow to zero for distinct values).
fn distinct<T: Real>(f: [T; 4]) -> bool {
    let [f1, f2, f3, f4] = f;
    f1 != f2 && f1 != f3 && f1 != f4 && f2 != f3 && f2 != f4 && f3 != f4
}

/// Subroutine *Newton-Quadratic*(a, b, d, r, k) of APS 1995 Section 2: `k` Newton steps (4) on the
/// quadratic `P(x) = f(a) + f[a, b](x − a) + f[a, b, d](x − a)(x − b)` interpolating f at a, b and
/// d, from the end where `P` is convex towards the zero (`r₀ = a` if `A f(a) > 0`, else `b`). A
/// step that would use an infinite value is a bisection (ADR-0009); a non-finite result is
/// replaced by the midpoint in [`Toms::bracket`].
fn newton_quadratic<T: Real>(a: Point<T>, b: Point<T>, d: Point<T>, k: u32) -> T {
    if !all_finite(&[a.f, b.f, d.f]) {
        return midpoint(a.x, b.x);
    }
    // Set A = f[a, b, d], B = f[a, b].
    let big_b = divided_difference(a, b);
    let big_a = (divided_difference(b, d) - big_b) / (d.x - a.x);
    // If A = 0, then r = a − B⁻¹ f(a) (the secant point).
    if big_a == T::ZERO {
        return a.x - a.f / big_b;
    }
    // If A f(a) > 0, then r₀ = a, else r₀ = b: the signs are compared, not multiplied.
    let same_sign = (big_a > T::ZERO && a.f > T::ZERO) || (big_a < T::ZERO && a.f < T::ZERO);
    let mut r = if same_sign { a.x } else { b.x };
    // For i = 1, …, k: r_i = r_{i−1} − P(r_{i−1})/P′(r_{i−1}), P′(x) = B + A(2x − a − b), eq. (4).
    for _ in 0..k {
        let p = a.f + big_b * (r - a.x) + big_a * (r - a.x) * (r - b.x);
        let dp = big_b + big_a * (T::TWO * r - a.x - b.x);
        r -= p / dp;
    }
    r
}

/// Subroutine *ipzero*(a, b, c, d, x) of APS 1995 Section 3: `x = IP(0)`, the zero of the inverse
/// cubic interpolation polynomial (5) through `(f(a), a)`, `(f(b), b)`, `(f(c), c)`, `(f(d), d)`,
/// by the modified Aitken-Neville scheme of the paper (quantities `Q₁₁` to `Q₃₃`). The caller has
/// checked that the four function values are finite and pairwise distinct.
fn ipzero<T: Real>(a: Point<T>, b: Point<T>, c: Point<T>, d: Point<T>) -> T {
    let q11 = (c.x - d.x) * (c.f / (d.f - c.f));
    let q21 = (b.x - c.x) * (b.f / (c.f - b.f));
    let q31 = (a.x - b.x) * (a.f / (b.f - a.f));
    let d21 = (b.x - c.x) * (c.f / (c.f - b.f));
    let d31 = (a.x - b.x) * (b.f / (b.f - a.f));
    let q22 = (d21 - q11) * (b.f / (d.f - b.f));
    let q32 = (d31 - q21) * (a.f / (c.f - a.f));
    let d32 = (d31 - q21) * (c.f / (c.f - a.f));
    let q33 = (d32 - q22) * (a.f / (d.f - a.f));
    a.x + (q31 + q32 + q33)
}

impl<T: Real, F: FnMut(T) -> T> Toms<'_, T, F> {
    /// The bracket as reported, ordered.
    fn bracket_now(&self) -> Bracket<T> {
        Bracket {
            lo: self.a.x,
            hi: self.b.x,
            f_lo: self.a.f,
            f_hi: self.b.f,
        }
    }

    /// The trial point of steps 4.2.3 and 4.2.5: inverse cubic interpolation through a, b, d and
    /// e (*ipzero*) when e exists and the four values are finite and pairwise distinct and the
    /// result lies strictly inside `(a, b)` (the test `(c − a)(c − b) < 0`, written as
    /// `a < c < b`); otherwise *Newton-Quadratic* with `k` steps.
    fn interpolate(&self, e: Option<Point<T>>, k: u32) -> T {
        let (a, b, d) = (self.a, self.b, self.d);
        if !all_finite(&[a.f, b.f, d.f]) {
            // The step would use an infinite value: a bisection (ADR-0009).
            return midpoint(a.x, b.x);
        }
        if let Some(e) = e {
            if Real::is_finite(e.f) && distinct([a.f, b.f, d.f, e.f]) {
                let c = ipzero(a, b, d, e);
                if a.x < c && c < b.x {
                    return c;
                }
            }
        }
        newton_quadratic(a, b, d, k)
    }

    /// The modified subroutine *bracket*(a, b, c, ā, b̄, d) of APS 1995 Section 6, with the stopping
    /// rules of ADR-0009 checked before the evaluation (bracket width, then the cap; the paper
    /// checks `b̄ − ā ≤ 2·tole(ā, b̄)` after each call, which stops at the same evaluation count).
    ///
    /// With `s = λ·δ(x̂)` (the paper's `δ = λ·tole(a, b)`): if `b − a ≤ 4s`, `c` is the midpoint;
    /// if `c ≤ a + 2s`, `c = a + 2s`; if `c ≥ b − 2s`, `c = b − 2s`. Then f(c) is evaluated: NaN
    /// stops the run (`NanEncountered`, the last bracket reported), an exact zero stops it
    /// (`ExactZero`), otherwise the end of the same sign is replaced by c and becomes d. Widths are
    /// compared as half widths (`hi/2 − lo/2`), which cannot overflow.
    fn bracket(&mut self, trial: T) -> ControlFlow<RootResult<T>> {
        let (a, b) = (self.a.x, self.b.x);
        let half = half_width(a, b);
        let (x_hat, _) = best(&self.bracket_now());
        let delta = self.run.opts.tol.delta(x_hat);
        if half <= delta {
            return ControlFlow::Break(
                self.run
                    .at_best(self.bracket_now(), Termination::BracketWidth),
            );
        }
        if self.run.cap_reached() {
            return ControlFlow::Break(
                self.run
                    .at_best(self.bracket_now(), Termination::IterationCap),
            );
        }
        let s = T::from_f64(LAMBDA) * delta;
        let two_s = Real::scale(s, 2.0);
        let mut c = trial;
        if half <= two_s || !Real::is_finite(c) {
            // b − a ≤ 4s (or no usable trial point): the midpoint.
            c = midpoint(a, b);
        } else if c <= a + two_s {
            c = a + two_s;
        } else if c >= b - two_s {
            c = b - two_s;
        }
        if !(a < c && c < b) {
            // Rounding left c on or outside an end (exact arithmetic would not): the midpoint,
            // which is strictly inside while the bracket is wider than 2δ (ADR-0009).
            c = midpoint(a, b);
        }
        let fc = self.run.eval(c);
        let class = classify(fc);
        match class {
            Class::Nan => {
                return ControlFlow::Break(
                    self.run
                        .at_best(self.bracket_now(), Termination::NanEncountered),
                );
            }
            Class::Zero => return ControlFlow::Break(self.run.exact_zero(c, fc)),
            Class::Positive | Class::Negative => {}
        }
        let new = Point { x: c, f: fc };
        if class == self.a_class {
            // f(b)f(c) < 0: ā = c, b̄ = b, d = a.
            self.d = self.a;
            self.a = new;
        } else {
            // f(a)f(c) < 0: ā = a, b̄ = c, d = b.
            self.d = self.b;
            self.b = new;
        }
        if self.run.residual_met(fc) {
            return ControlFlow::Break(self.run.at_best(self.bracket_now(), Termination::Residual));
        }
        ControlFlow::Continue(())
    }

    /// Algorithm 4.2 from step 4.2.1 on; returns only through a stopping rule of
    /// [`bracket`](Self::bracket).
    fn solve(&mut self) -> ControlFlow<RootResult<T>> {
        // 4.2.1 (= 4.1.1): c₁ = a₁ − f[a₁, b₁]⁻¹ f(a₁), the secant point (a bisection if a value
        // is infinite).
        let c = if all_finite(&[self.a.f, self.b.f]) {
            self.a.x - self.a.f / divided_difference(self.a, self.b)
        } else {
            midpoint(self.a.x, self.b.x)
        };
        // 4.2.2 (= 4.1.2): bracket(a₁, b₁, c₁, a₂, b₂, d₂).
        self.bracket(c)?;
        // e_n, the d of the iteration before; none for n = 2.
        let mut e: Option<Point<T>> = None;
        // For n = 2, 3, …
        loop {
            let start_half = half_width(self.a.x, self.b.x);
            // 4.2.3: c_n by ipzero(a_n, b_n, d_n, e_n), or Newton-Quadratic(a_n, b_n, d_n, c_n, 2)
            // for n = 2, for values that are not distinct, or for a point outside (a_n, b_n).
            let c = self.interpolate(e, 2);
            // 4.2.4: ē_n = d_n; bracket(a_n, b_n, c_n, ā_n, b̄_n, d̄_n).
            let e_bar = self.d;
            self.bracket(c)?;
            // 4.2.5: c̄_n as in 4.2.3, from ā_n, b̄_n, d̄_n, ē_n with 3 Newton steps.
            let c = self.interpolate(Some(e_bar), 3);
            // 4.2.6: bracket(ā_n, b̄_n, c̄_n, ā_n, b̄_n, d̄_n).
            self.bracket(c)?;
            // 4.2.7 (= 4.1.5): u_n is ā_n if |f(ā_n)| < |f(b̄_n)|, else b̄_n.
            let u = if Real::abs(self.a.f) < Real::abs(self.b.f) {
                self.a
            } else {
                self.b
            };
            // 4.2.8 (= 4.1.6): c̄_n = u_n − 2 f[ā_n, b̄_n]⁻¹ f(u_n), the double-length secant step.
            // 4.2.9 (= 4.1.7): ĉ_n = c̄_n, or the midpoint if |c̄_n − u_n| > 0.5(b̄_n − ā_n) (or if
            // a value is infinite).
            let half = half_width(self.a.x, self.b.x);
            let c = if all_finite(&[self.a.f, self.b.f]) {
                let c = u.x - Real::scale(u.f / divided_difference(self.a, self.b), 2.0);
                if Real::abs(c - u.x) > half {
                    midpoint(self.a.x, self.b.x)
                } else {
                    c
                }
            } else {
                midpoint(self.a.x, self.b.x)
            };
            // 4.2.10 (= 4.1.8): bracket(ā_n, b̄_n, ĉ_n, â_n, b̂_n, d̂_n).
            let d_bar = self.d;
            self.bracket(c)?;
            // 4.2.11 (= 4.1.9): if b̂_n − â_n < μ(b_n − a_n), the iteration has shrunk the bracket
            // enough: e_{n+1} = d̄_n; otherwise e_{n+1} = d̂_n and
            // bracket(â_n, b̂_n, 0.5(â_n + b̂_n), a_{n+1}, b_{n+1}, d_{n+1}).
            if half_width(self.a.x, self.b.x) < Real::scale(start_half, MU) {
                e = Some(d_bar);
            } else {
                e = Some(self.d);
                self.bracket(midpoint(self.a.x, self.b.x))?;
            }
        }
    }
}

/// Find a sign change of `f` in the bracket `[a, b]` with TOMS 748, Algorithm 4.2 of Alefeld,
/// Potra & Shi 1995 (ADR-0009; NUM-012, NUM-014, API-003). The default solver, also available as
/// [`find_root`].
///
/// Each iteration takes two interpolation steps (inverse cubic interpolation, or Newton steps on an
/// interpolating quadratic), a double-length secant step and, unless these have halved the
/// bracket, a bisection: at most 4 evaluations per iteration and asymptotically 3, with R-order
/// 2 + √7 ≈ 4.646 for a simple zero of a C⁴ function (APS 1995 Theorem 5.5, Corollary 5.6). Trial
/// points are kept at least `2·λ·δ` (λ = 0.7) inside the bracket, and a bracket at most `4·λ·δ`
/// wide is bisected (the modified bracket subroutine of APS 1995 Section 6).
///
/// The rules are those of [`bisect`](crate::bisect): `a` and `b` in either order, `f(a)` evaluated
/// first, then `f(b)`; every evaluation counts towards [`evaluations`](RootResult::evaluations) and
/// the cap; `f` is only called with finite points strictly inside the current bracket (the ends
/// apart); stopping rules on each evaluation in the order NaN, exact zero, residual, bracket width
/// (`hi/2 − lo/2 ≤ δ(x̂)`), cap. Signs are tested by comparing each value with zero, never by a
/// product of values. Infinite function values are signs like any other but take no part in
/// interpolation: a step that would use one is a bisection.
///
/// **Error bound.** On [`Termination::BracketWidth`] the bracket holds a sign change of the
/// computed `f` and `x̂` is one of its ends, so `|x̂ − x*| ≤ 2δ(x̂) + w` with `w = E_f/|f′(x*)|`,
/// where `E_f` bounds the absolute evaluation error of the caller's `f` near the root (ADR-0009).
///
/// **Cap.** The default cap is the guaranteed bound `4(N + 2) + 3`: for n ≥ 2 each iteration at
/// least halves the bracket (APS 1995 Section 5, with μ = 0.5), so `N + 2` iterations of at most 4
/// evaluations bring it below `2δ_min` even with the rounding of the midpoints, plus f(a), f(b)
/// and the first secant point (ADR-0009). `N = ⌈log₂((b − a)/(2δ_min))⌉` is computed as N̂ from
/// binary exponents (`N ≤ N̂ ≤ N + 1`, `N̂ ≤ 2046`), so the default cap is at most 8195 and is
/// reached only if the bound fails. A caller's [`Options::max_evals`] replaces it.
///
/// **Paper's stopping criterion.** With `rel = 2·macheps` and `abs = tol`, `δ(x̂)` is the paper's
/// `tole(a, b) = 2|u|·macheps + tol` and the width test is its criterion (25), `b − a ≤ 2·tole`;
/// this is how the f64 test vectors reproduce the counts of APS 1995 Tables IV-VI.
///
/// Deterministic (NUM-015): for the same inputs and a deterministic `f`, the same points are
/// evaluated and the result is bit-identical on every target. Nothing panics or allocates.
///
/// ```
/// use ferro_fidelity_roots::{Options, Termination, toms748};
///
/// // x² − 2 on [1, 2], to the full f64 resolution.
/// let r = toms748(|x: f64| x * x - 2.0, 1.0, 2.0, &Options::default());
/// assert!(matches!(r.termination, Termination::BracketWidth | Termination::ExactZero));
/// assert!((r.root - core::f64::consts::SQRT_2).abs() <= 4.0 * f64::EPSILON);
/// assert!(r.evaluations <= r.cap);
/// ```
pub fn toms748<T: Real, F: FnMut(T) -> T>(f: F, a: T, b: T, opts: &Options<T>) -> RootResult<T> {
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
    let mut toms = Toms {
        run,
        a: lo,
        b: hi,
        // No d before step 4.2.2 sets it; never read before then.
        d: hi,
        a_class: classify(br.f_lo),
    };
    match toms.solve() {
        ControlFlow::Break(result) => result,
        // `solve` loops until a stopping rule breaks out of it.
        ControlFlow::Continue(()) => toms
            .run
            .at_best(toms.bracket_now(), Termination::IterationCap),
    }
}

/// Find a sign change of `f` in the bracket `[a, b]` with the default solver, TOMS 748
/// ([`toms748`], APS 1995 Algorithm 4.2; ADR-0009). Same arguments, rules, error bound and cap.
///
/// ```
/// use ferro_fidelity_roots::{DoubleDouble, Options, Real, find_root};
///
/// // cos x = x in double-double, at full resolution.
/// let r = find_root(
///     |x: DoubleDouble| Real::cos(x) - x,
///     DoubleDouble::ZERO,
///     DoubleDouble::ONE,
///     &Options::default(),
/// );
/// assert!(r.converged() && r.evaluations <= r.cap);
/// let width = r.bracket.hi - r.bracket.lo;
/// assert!(width <= DoubleDouble::TWO * Options::default().tol.delta(r.root));
/// ```
pub fn find_root<T: Real, F: FnMut(T) -> T>(f: F, a: T, b: T, opts: &Options<T>) -> RootResult<T> {
    toms748(f, a, b, opts)
}
