// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Gauss–Legendre nodes and weights at run time, by Newton's method on `P_n`, and the fixed
//! Gauss–Legendre rule (ADR-0010 option B1, NUM-016, API-004).
//!
//! The method is the one stated in Bailey, Jeyabalan & Li 2005, Section 3 (their QUADGS): `P_n`
//! and `P_(n−1)` by the three-term recurrence, the derivative from them, and the starting values
//! `cos(π (j − 1/4)/(n + 1/2))`.

use crate::types::{Integrand, Point, RuleSum};
use ferro_fidelity_real::{Neumaier, Real};

/// The most Newton steps per node before it is reported as not converged (ADR-0010). The extra
/// step taken after the stopping test is met is not counted against this limit.
pub const MAX_NEWTON_STEPS: u32 = 100;

/// The stopping test of the Newton iteration: a correction of at most
/// `NEWTON_STOP_EPSILONS·EPSILON·max(|x|, NEWTON_STOP_SCALE)` (ADR-0010 as corrected on
/// 2026-12-06: `2·EPSILON·max(|x|, 1/8)`), after which one more step is taken.
pub const NEWTON_STOP_EPSILONS: f64 = 2.0;

/// The scale `s = 1/8` below which the Newton stopping test is absolute (ADR-0010, corrected by
/// maintainer decision of 2026-12-06): `|Δx| ≤ 2·EPSILON·max(|x|, s)`.
///
/// The purely relative test `|Δx| ≤ 2·EPSILON·|x|` of the ADR as first written cannot be met by a
/// node near 0, whose Newton correction stalls at the rounding level of `P_n/P_n′` (absolute, a
/// fraction of EPSILON): in f64, n = 124 had a node at x ≈ 0.0126 that never met it. Why `1/8`:
/// (a) the accuracy claim is absolute (`2·EPSILON` f64, `4·EPSILON` double-double, on
/// `[−1, 1]`), and below `|x| = 1/8` the test asks for `|Δx| ≤ EPSILON/4` absolute, 8 times
/// tighter than the f64 claim, followed by one more step; (b) measured over f64 n ≤ 1000 and
/// double-double n ≤ 256, the stalled corrections near 0 need a scale of at most 0.04 (f64; none
/// in double-double), so `1/8` leaves a factor 3; (c) a power of two, so the scale is exact; a
/// scale proportional to `1/n` would not do (the measured need reaches `7.9/n`). For `|x| ≥ 1/8`
/// the test is the ADR's relative one, unchanged.
pub const NEWTON_STOP_SCALE: f64 = 0.125;

/// The largest order accepted by [`gauss_legendre_nodes`], `(2³¹ − 3)/4` rounded down: `4n + 2`,
/// the integer denominator of the starting values, must be an `i32` (larger orders are reported
/// as [`NodeStatus::OrderTooLarge`]).
pub const MAX_ORDER: usize = 536_870_911;

/// The outcome of [`gauss_legendre_nodes`] (ADR-0010: a node that has not met the stopping test
/// is reported, never hidden).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeStatus {
    /// Every node met the Newton stopping test.
    Converged,
    /// At least one node did not meet the stopping test within [`MAX_NEWTON_STEPS`] (or its
    /// iteration left the finite numbers); its last iterate is written anyway and reported in
    /// [`NodeReport::first_unconverged`].
    NotConverged,
    /// A buffer is shorter than `n`; nothing was written.
    BufferTooShort,
    /// `n` exceeds [`MAX_ORDER`]; nothing was written.
    OrderTooLarge,
}

/// The report of [`gauss_legendre_nodes`].
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeReport {
    /// The order `n` requested.
    pub n: usize,
    /// The nodes and weights written to the front of the buffers (`n`, or 0 if nothing was
    /// written).
    pub written: usize,
    /// The outcome.
    pub status: NodeStatus,
    /// The number of computed nodes `x > 0` whose iteration did not meet the stopping test (each
    /// also gives its mirror image `−x`).
    pub unconverged: usize,
    /// The index (in the ascending output) of the first positive node that did not meet the
    /// stopping test, if any.
    pub first_unconverged: Option<usize>,
    /// The most Newton steps any node took, the extra step included.
    pub max_steps: u32,
}

impl NodeReport {
    /// True when every node met the stopping test ([`NodeStatus::Converged`]).
    #[must_use]
    pub fn converged(&self) -> bool {
        self.status == NodeStatus::Converged
    }
}

/// `(P_n(x), P_(n−1)(x))` by the three-term recurrence
/// `(k + 1) P_(k+1) = (2k + 1) x P_k − k P_(k−1)` from `P_0 = 1`, `P_1 = x` (`n ≥ 1`).
fn legendre_pair<T: Real>(n: i32, x: T) -> (T, T) {
    let mut prev = T::ONE;
    let mut cur = x;
    for k in 1..n {
        let next = (T::from_i32(2 * k + 1) * x * cur - T::from_i32(k) * prev) / T::from_i32(k + 1);
        prev = cur;
        cur = next;
    }
    (cur, prev)
}

/// `(1 − x)(1 + x)`, the form of `1 − x²` without cancellation near `±1` (ADR-0010).
fn one_minus_square<T: Real>(x: T) -> T {
    (T::ONE - x) * (T::ONE + x)
}

/// `P_n′(x) = n (P_(n−1)(x) − x P_n(x))/((1 − x)(1 + x))` and `(1 − x)(1 + x)`.
fn derivative<T: Real>(n: i32, x: T) -> (T, T, T) {
    let (p, q) = legendre_pair(n, x);
    let c = one_minus_square(x);
    (p, T::from_i32(n) * (q - x * p) / c, c)
}

/// The weight `2/((1 − x)(1 + x) P_n′(x)²)` at the node `x`.
fn weight<T: Real>(n: i32, x: T) -> T {
    let (_, dp, c) = derivative(n, x);
    T::TWO / (c * dp * dp)
}

/// Newton's method on `P_n` from `x`: returns the last iterate, whether the stopping test was
/// met, and the steps taken (the extra step included).
fn newton<T: Real>(n: i32, mut x: T) -> (T, bool, u32) {
    let stop = Real::scale(T::EPSILON, NEWTON_STOP_EPSILONS);
    let mut met = false;
    let mut steps = 0;
    while met || steps < MAX_NEWTON_STEPS {
        let (p, dp, _) = derivative(n, x);
        let dx = p / dp;
        x -= dx;
        steps += 1;
        if met || !Real::is_finite(x) {
            break;
        }
        met = Real::abs(dx) <= stop * Real::max(Real::abs(x), T::from_f64(NEWTON_STOP_SCALE));
    }
    (x, met && Real::is_finite(x), steps)
}

/// The `n`-point Gauss–Legendre nodes and weights on `[−1, 1]`, computed at run time in `T` by
/// Newton's method on `P_n` (ADR-0010, NUM-016), written in ascending order of the nodes to
/// `x[..n]` and `w[..n]`.
///
/// For `j = 1, …, ⌊n/2⌋` the `j`-th largest root starts from `cos(π (j − 1/4)/(n + 1/2))`;
/// `P_n` and `P_(n−1)` come from the three-term recurrence, `P_n′ = n (P_(n−1) − x P_n)/((1 −
/// x)(1 + x))`, and the iteration stops once a correction is at most
/// `2·EPSILON·max(|x|, 1/8)` ([`NEWTON_STOP_SCALE`]), after one more step (at most [`MAX_NEWTON_STEPS`] steps before the test is met). The weight is
/// `2/((1 − x)(1 + x) P_n′(x)²)` at the final node. The negative nodes are the exact mirror
/// images of the positive ones, with the same weights, and for odd `n` the middle node is the
/// exact root 0 (`P_n` is odd), with its weight from the same formula. Cost `O(n²)` per rule; no
/// allocation.
///
/// **Accuracy** (engineering target, ADR-0010; pre-registered in
/// `tests/vectors/quadrature.toml`): for `n ≤ 128`, nodes within `2·EPSILON` (f64) and
/// `4·EPSILON` (double-double) absolute, weights within `(n²/4 + 16)·EPSILON` (f64) and
/// `(n²/2 + 16)·EPSILON` (double-double) relative, against the reference table of ROADMAP
/// sub-step 6.1. The weight error grows like `n²` because the weight's sensitivity to its node
/// does near `±1`; where a committed Kronrod table exists it is the more accurate source.
///
/// Never panics. A buffer shorter than `n` ([`NodeStatus::BufferTooShort`]) or an order above
/// [`MAX_ORDER`] ([`NodeStatus::OrderTooLarge`]) writes nothing; `n = 0` writes nothing and
/// converges trivially.
///
/// ```
/// use ferro_fidelity_quad::{DoubleDouble, Real, gauss_legendre_nodes};
///
/// let mut x = [DoubleDouble::ZERO; 10];
/// let mut w = [DoubleDouble::ZERO; 10];
/// let report = gauss_legendre_nodes(10, &mut x, &mut w);
/// assert!(report.converged());
/// assert_eq!(report.written, 10);
/// // Symmetric nodes; weights summing to 2.
/// assert_eq!(x[0], -x[9]);
/// let sum = w.iter().fold(DoubleDouble::ZERO, |s, &v| s + v);
/// assert!(Real::abs(sum - DoubleDouble::TWO) < Real::scale(DoubleDouble::EPSILON, 16.0));
/// ```
pub fn gauss_legendre_nodes<T: Real>(n: usize, x: &mut [T], w: &mut [T]) -> NodeReport {
    let mut report = NodeReport {
        n,
        written: 0,
        status: NodeStatus::Converged,
        unconverged: 0,
        first_unconverged: None,
        max_steps: 0,
    };
    if n > MAX_ORDER {
        report.status = NodeStatus::OrderTooLarge;
        return report;
    }
    let (Some(xs), Some(ws)) = (x.get_mut(..n), w.get_mut(..n)) else {
        report.status = NodeStatus::BufferTooShort;
        return report;
    };
    let Ok(ni) = i32::try_from(n) else {
        report.status = NodeStatus::OrderTooLarge;
        return report;
    };
    let denominator = T::from_i32(4 * ni + 2);
    let half = n / 2;
    for j in 1..=half {
        // j ≤ n/2 ≤ MAX_ORDER/2, so 4j − 1 fits an i32.
        let ji = i32::try_from(j).unwrap_or(i32::MAX);
        let start = Real::cos(T::PI * T::from_i32(4 * ji - 1) / denominator);
        let (node, met, steps) = newton(ni, start);
        report.max_steps = report.max_steps.max(steps);
        let hi_index = n - j;
        if !met {
            report.unconverged += 1;
            if report.first_unconverged.is_none() {
                report.first_unconverged = Some(hi_index);
            }
            report.status = NodeStatus::NotConverged;
        }
        let wt = weight(ni, node);
        if let (Some(xh), Some(wh)) = (xs.get_mut(hi_index), ws.get_mut(hi_index)) {
            *xh = node;
            *wh = wt;
        }
        if let (Some(xl), Some(wl)) = (xs.get_mut(j - 1), ws.get_mut(j - 1)) {
            *xl = -node;
            *wl = wt;
        }
    }
    if n - 2 * half == 1 {
        if let (Some(xm), Some(wm)) = (xs.get_mut(half), ws.get_mut(half)) {
            *xm = T::ZERO;
            *wm = weight(ni, T::ZERO);
        }
    }
    report.written = n;
    report
}

/// How a piece of the interval maps the rule's nodes `ξ ∈ (−1, 1)` to abscissae.
#[derive(Clone, Copy)]
enum Piece<T> {
    /// `[lo, hi]` finite, with the half-length `H = hi/2 − lo/2`.
    Finite { lo: T, hi: T, h: T },
    /// `[a, ∞)` by `x = a + (1 − s)/s`, `s = (1 + ξ)/2` (ADR-0010 F1).
    Upper { a: T },
    /// `(−∞, b]` by `x = b − (1 − s)/s`.
    Lower { b: T },
}

/// The point of node `xi` on `piece`, and the factor of its weight; `None` when the abscissa is
/// not strictly inside the interval (or not finite), so the rule is not applied. `inf_a`/`inf_b`:
/// the original ends are infinite (their distances are `+∞`).
fn point<T: Real>(
    piece: Piece<T>,
    xi: T,
    inf_a: bool,
    inf_b: bool,
    uses_distances: bool,
) -> Option<(Point<T>, T)> {
    let inf = T::from_f64(f64::INFINITY);
    let (p, factor, a, b) = match piece {
        Piece::Finite { lo, hi, h } => {
            // The far distance exceeds MAX only on intervals wider than MAX, where it overflows
            // (to NaN in double-double arithmetic): it is +∞ then, as in f64.
            let overflow = |d: T| {
                if Real::is_nan(d) && !Real::is_nan(xi) {
                    inf
                } else {
                    d
                }
            };
            let to_a = overflow(h * (T::ONE + xi));
            let to_b = overflow(h * (T::ONE - xi));
            let x = if xi < T::ZERO { lo + to_a } else { hi - to_b };
            (Point { x, to_a, to_b }, T::ONE, Some(lo), Some(hi))
        }
        Piece::Upper { a } => {
            let s = Real::scale(T::ONE + xi, 0.5);
            let r = Real::scale(T::ONE - xi, 0.5) / s;
            let to_b = inf;
            let p = Point {
                x: a + r,
                to_a: if inf_a { inf } else { r },
                to_b,
            };
            (p, T::ONE / (s * s), Some(a), None)
        }
        Piece::Lower { b } => {
            let s = Real::scale(T::ONE + xi, 0.5);
            let r = Real::scale(T::ONE - xi, 0.5) / s;
            let p = Point {
                x: b - r,
                to_a: inf,
                to_b: if inf_b { inf } else { r },
            };
            (p, T::ONE / (s * s), None, Some(b))
        }
    };
    let positive = p.to_a > T::ZERO && p.to_b > T::ZERO;
    let inside = Real::is_finite(p.x)
        && a.is_none_or(|a| p.x > a || (uses_distances && !inf_a))
        && b.is_none_or(|b| p.x < b || (uses_distances && !inf_b));
    (positive && inside && Real::is_finite(factor)).then_some((p, factor))
}

/// One application of the rule `(x, w)` on `piece`: `(Σ wᵢ fᵢ·factorᵢ, Σ |…|, evaluations)`
/// without the piece's overall scale, or `None` if a node is not strictly inside.
fn apply_piece<T: Real, I: Integrand<T>>(
    f: &mut I,
    piece: Piece<T>,
    x: &[T],
    w: &[T],
    inf_a: bool,
    inf_b: bool,
) -> Option<(T, T, u32)> {
    // Every abscissa is checked before f is evaluated at all.
    if x.iter()
        .any(|&xi| point(piece, xi, inf_a, inf_b, I::USES_DISTANCES).is_none())
    {
        return None;
    }
    let mut sum = Neumaier::<T>::new();
    let mut abs_sum = T::ZERO;
    let mut evaluations: u32 = 0;
    for (&xi, &wi) in x.iter().zip(w) {
        let (p, factor) = point(piece, xi, inf_a, inf_b, I::USES_DISTANCES)?;
        let term = wi * f.eval(&p) * factor;
        evaluations = evaluations.saturating_add(1);
        sum.add(term);
        abs_sum += Real::abs(term);
    }
    Some((sum.total(), abs_sum, evaluations))
}

/// The rule sum on `[lo, hi]`, `lo < hi`, either end possibly infinite.
fn apply_ordered<T: Real, I: Integrand<T>>(
    f: &mut I,
    lo: T,
    hi: T,
    x: &[T],
    w: &[T],
) -> Option<RuleSum<T>> {
    let inf_a = !Real::is_finite(lo);
    let inf_b = !Real::is_finite(hi);
    let (value, abs_sum, evaluations) = match (inf_a, inf_b) {
        (false, false) => {
            let h = Real::scale(hi, 0.5) - Real::scale(lo, 0.5);
            let (s, a, e) = apply_piece(f, Piece::Finite { lo, hi, h }, x, w, false, false)?;
            (h * s, h * a, e)
        }
        (false, true) => {
            let (s, a, e) = apply_piece(f, Piece::Upper { a: lo }, x, w, false, true)?;
            (Real::scale(s, 0.5), Real::scale(a, 0.5), e)
        }
        (true, false) => {
            let (s, a, e) = apply_piece(f, Piece::Lower { b: hi }, x, w, true, false)?;
            (Real::scale(s, 0.5), Real::scale(a, 0.5), e)
        }
        (true, true) => {
            // Split at 0 (ADR-0010 F1): (−∞, 0] first, then [0, ∞). Both pieces are checked
            // before f is evaluated.
            let left = Piece::Lower { b: T::ZERO };
            let right = Piece::Upper { a: T::ZERO };
            let ok = |piece| {
                x.iter()
                    .all(|&xi| point(piece, xi, true, true, I::USES_DISTANCES).is_some())
            };
            if !ok(left) || !ok(right) {
                return None;
            }
            let (s1, a1, e1) = apply_piece(f, left, x, w, true, true)?;
            let (s2, a2, e2) = apply_piece(f, right, x, w, true, true)?;
            (
                Real::scale(s1, 0.5) + Real::scale(s2, 0.5),
                Real::scale(a1, 0.5) + Real::scale(a2, 0.5),
                e1.saturating_add(e2),
            )
        }
    };
    Some(RuleSum {
        value,
        abs_sum,
        evaluations,
    })
}

/// One application of the fixed rule with nodes `x` and weights `w` on `[−1, 1]` (for example
/// from [`gauss_legendre_nodes`]) to `∫_a^b f` (ADR-0010, API-004, NUM-016).
///
/// On a finite interval the rule is mapped with the half-length `H = b/2 − a/2` (no overflow for
/// any finite ends): a node `ξ` is at the distance `H(1 + ξ)` from `a` and `H(1 − ξ)` from `b`,
/// and `x = a + H(1 + ξ)` for `ξ < 0`, `x = b − H(1 − ξ)` otherwise, so the nearer end is the
/// origin; the value is `H·Σ wᵢ f(xᵢ)`. An infinite interval is mapped as in ADR-0010 F1:
/// `[a, ∞)` by `x = a + (1 − s)/s`, `s = (1 + ξ)/2`, with the Jacobian `1/s²` and the distance to
/// `a` formed as `((1 − ξ)/2)/s`; `(−∞, b]` mirrored; `(−∞, ∞)` split at 0, `(−∞, 0]` first
/// (`2·len` evaluations). The nodes are evaluated in the order of the slices; the sum is
/// Neumaier's compensated sum. The rule is exact up to rounding for polynomials of degree at most
/// `2n − 1` on a finite interval.
///
/// **Input rules** (API-004): `a > b` integrates over `[b, a]` with the same evaluation points
/// and returns the bitwise negation of the value (`abs_sum` and `evaluations` unchanged);
/// `a == b` (two equal infinities included) returns `+0` with no evaluation; a NaN end, slices
/// of different lengths, or a node whose abscissa is not strictly inside the interval (with a
/// plain closure: `x` equal to a finite end, as for nodes too close to an end to be resolved;
/// with a point closure: a distance not positive; with either: `x` not finite) returns value and
/// `abs_sum` NaN with **no evaluation**: `f` is never evaluated at a finite end or at an
/// infinite abscissa. A NaN or infinite value of `f` propagates into the value as a non-finite
/// value (an infinity becomes NaN through the compensated sum); a fixed rule has no termination
/// reason, the integrators report it. These choices are recorded in API-004's notes.
///
/// ```
/// use ferro_fidelity_quad::{Real, gauss_legendre_nodes, gauss_legendre_rule};
///
/// // ∫_0^1 x^9 dx = 1/10, exact for the 5-point rule (degree ≤ 9).
/// let (mut x, mut w) = ([0.0_f64; 5], [0.0_f64; 5]);
/// assert!(gauss_legendre_nodes(5, &mut x, &mut w).converged());
/// let s = gauss_legendre_rule(|t: f64| Real::powi(t, 9), 0.0, 1.0, &x, &w);
/// assert_eq!(s.evaluations, 5);
/// assert!((s.value - 0.1).abs() < 1e-16);
/// // Reversed ends: the bitwise negation, from the same points.
/// let r = gauss_legendre_rule(|t: f64| Real::powi(t, 9), 1.0, 0.0, &x, &w);
/// assert_eq!(r.value.to_bits(), (-s.value).to_bits());
/// ```
pub fn gauss_legendre_rule<T: Real, I: Integrand<T>>(
    mut f: I,
    a: T,
    b: T,
    x: &[T],
    w: &[T],
) -> RuleSum<T> {
    let nan = T::from_f64(f64::NAN);
    let invalid = RuleSum {
        value: nan,
        abs_sum: nan,
        evaluations: 0,
    };
    if Real::is_nan(a) || Real::is_nan(b) || x.len() != w.len() {
        return invalid;
    }
    if a == b {
        return RuleSum {
            value: T::ZERO,
            abs_sum: T::ZERO,
            evaluations: 0,
        };
    }
    if a < b {
        apply_ordered(&mut f, a, b, x, w).unwrap_or(invalid)
    } else {
        apply_ordered(&mut f, b, a, x, w).map_or(invalid, |s| RuleSum {
            value: -s.value,
            ..s
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrence_gives_low_order_polynomials() {
        let x = 0.5_f64;
        assert_eq!(legendre_pair(1, x), (x, 1.0));
        let (p2, p1) = legendre_pair(2, x);
        assert_eq!(p1, x);
        assert_eq!(p2, (3.0 * x * x - 1.0) / 2.0);
    }

    #[test]
    fn order_limits_are_reported() {
        let mut x = [0.0_f64; 3];
        let mut w = [0.0_f64; 2];
        let r = gauss_legendre_nodes(3, &mut x, &mut w);
        assert_eq!(r.status, NodeStatus::BufferTooShort);
        assert_eq!(r.written, 0);
        let r = gauss_legendre_nodes(MAX_ORDER + 1, &mut x, &mut w);
        assert_eq!(r.status, NodeStatus::OrderTooLarge);
        assert!(i32::try_from(4 * MAX_ORDER + 2).is_ok());
        assert!(i32::try_from(4 * (MAX_ORDER + 1) + 2).is_err());
        let r = gauss_legendre_nodes(0, &mut x, &mut w);
        assert!(r.converged());
        assert_eq!(r.written, 0);
    }
}
