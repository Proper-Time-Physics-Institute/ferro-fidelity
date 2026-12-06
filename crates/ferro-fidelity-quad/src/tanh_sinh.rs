// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! Tanh–sinh quadrature with level refinement (ADR-0010 options A1, B1, E1, F1, G1, H1; NUM-018,
//! NUM-019, API-004).
//!
//! Takahasi & Mori 1974 (not opened), as described in Bailey, Jeyabalan & Li 2005, Sections 3-5:
//! on `[−1, 1]`, `x = tanh((π/2)·sinh t)` with nodes `t = k·h`, `h = 2⁻ᵐ` at level `m` (odd `k`
//! only for `m > 0`, so the levels nest). Each node is computed at run time from two `exp` calls,
//! with the complement `1 − |x| = 2q/(1 + q)`, `q = exp(−π·sinh|t|)`, never `1 − x` by
//! subtraction, so that the distance of every node to its nearer end is formed without
//! cancellation.

use crate::adaptive::{Geometry, Node, Piece, Segment, node, overflow_to_inf};
use crate::types::{Integrand, Options, QuadResult, Termination};
use ferro_fidelity_real::{Neumaier, Real};

/// The rounding term of the tanh–sinh estimate in units of [`Real::EPSILON`]:
/// `64·EPSILON·h·hw·Σ|terms|` (ADR-0010, E1).
pub const TS_ROUNDING_EPSILONS: f64 = 64.0;

/// The first level at which a tanh–sinh run may report [`Termination::Converged`] (ADR-0010;
/// Bailey, Jeyabalan & Li 2005 set the estimate to 1 for the first two levels).
pub const TS_MIN_CONVERGENCE_LEVEL: u32 = 3;

/// The highest level that a run can start (an implementation limit). A level above it is counted
/// as more nodes than any `u32` budget, whatever its end cuts, so a run with a larger
/// [`Options::max_level`] stops with [`Termination::EvaluationBudget`] before level 30 even when
/// heavy cuts would leave fewer than `u32::MAX` nodes. Without cuts level 30 has more than
/// `2·3.8·2³⁰ > u32::MAX` nodes per piece on every backend; the limit also keeps
/// `k ≤ 6·2²⁹ < 2³²`.
pub const TS_MAX_COUNTED_LEVEL: u32 = 29;

/// `t = 6` bounds the truncation search: `q = exp(−π sinh 6) ≈ 10⁻²⁷⁴` is below `EPSILON²` on
/// every backend (`2⁻²²⁴` for f128).
const SEARCH_T_LIMIT: u32 = 6;

/// `2⁻ᵐ` as an exact binary64 number (`m ≤` [`TS_MAX_COUNTED_LEVEL`]).
fn step(level: u32) -> f64 {
    f64::from_bits(u64::from(1023 - level.min(TS_MAX_COUNTED_LEVEL)) << 52)
}

/// The node `t = k·2⁻ᵐ` (exact: `k < 2³²`, `m ≤ 29`).
fn abscissa<T: Real>(k: u32, level: u32) -> T {
    T::from_f64(f64::from(k) * step(level))
}

/// One tanh–sinh node `t > 0`: the complement `1 − |x|`, the weight and `q`.
#[derive(Debug, Clone, Copy)]
struct TsNode<T> {
    complement: T,
    weight: T,
    q: T,
}

/// `e = exp(t)`, `s = (π/2)(e − 1/e)/2`, `q = exp(−2s)`; the complement `2q/(1 + q)` and the
/// weight `(π/2)·cosh t·4q/(1 + q)²` (ADR-0010).
fn ts_node<T: Real>(t: T) -> TsNode<T> {
    let e = Real::exp(t);
    let inv = Real::recip(e);
    let s = T::FRAC_PI_2 * Real::scale(e - inv, 0.5);
    let q = Real::exp(-Real::scale(s, 2.0));
    let one_q = T::ONE + q;
    let cosh = Real::scale(e + inv, 0.5);
    TsNode {
        complement: Real::scale(q, 2.0) / one_q,
        weight: T::FRAC_PI_2 * cosh * Real::scale(q, 4.0) / (one_q * one_q),
        q,
    }
}

/// True when the node `k` of level `level` passes the truncation test `q ≥ EPSILON²`.
fn above_truncation<T: Real>(k: u32, level: u32) -> bool {
    k == 0 || ts_node(abscissa::<T>(k, level)).q >= T::EPSILON * T::EPSILON
}

/// The largest `k` in `[lo, hi]` with `ok(k)`, given `ok(lo)` (a bisection on a test that is
/// monotone in `k`: true up to a point, false beyond).
fn last_true(mut lo: u32, mut hi: u32, mut ok: impl FnMut(u32) -> bool) -> u32 {
    if ok(hi) {
        return hi;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if ok(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `K_m`: the largest `k` of level `m ≤ 29` with `q(k·2⁻ᵐ) ≥ EPSILON²`.
fn truncation<T: Real>(level: u32) -> u32 {
    let level = level.min(TS_MAX_COUNTED_LEVEL);
    last_true(0, SEARCH_T_LIMIT << level, |k| {
        above_truncation::<T>(k, level)
    })
}

/// The node count of level `level` of tanh–sinh on one finite piece, `1 + 2·K_m` with `K_m` the
/// number of nodes per side that pass the truncation test `q ≥ EPSILON²` (ADR-0010: 61, 123, 245,
/// 489, 979, 1959 at levels 3-8 in f64; 73, 145, …, 9257 at levels 3-10 in double-double).
///
/// Levels nest, so this is also the number of evaluations of levels `0..=level` together, and
/// the guaranteed bound of a run that ends at that level (NUM-019). Saturated to `u32::MAX`
/// (every level above [`TS_MAX_COUNTED_LEVEL`]).
#[must_use]
pub fn tanh_sinh_node_count<T: Real>(level: u32) -> u32 {
    if level > TS_MAX_COUNTED_LEVEL {
        return u32::MAX;
    }
    let k = u64::from(truncation::<T>(level));
    u32::try_from(1 + 2 * k).unwrap_or(u32::MAX)
}

/// The default budget: the node count of `max_level` times the pieces (NUM-019).
fn default_budget<T: Real>(max_level: u32, pieces: usize) -> u32 {
    let per_piece = u64::from(tanh_sinh_node_count::<T>(max_level));
    let p = u64::try_from(pieces).unwrap_or(u64::MAX);
    u32::try_from(per_piece.saturating_mul(p)).unwrap_or(u32::MAX)
}

/// The two sides of a piece, in sweep order: towards the upper end first (`t > 0`), then
/// towards the lower end.
const SIDES: [bool; 2] = [true, false];

/// The node `k` of level `level` on one side of `piece` (or the center, `k = 0`) with its
/// weight, or `None` when it is not strictly inside (plain closure: an abscissa equal to a
/// finite end; point closure: a distance not positive; either: an abscissa not finite).
fn side_node<T: Real>(
    piece: &Piece<T>,
    upper: bool,
    k: u32,
    level: u32,
    uses_distances: bool,
) -> Option<(Node<T>, T)> {
    let whole = Segment::EMPTY;
    if k == 0 {
        let n = node(piece, &whole, piece.h, T::ZERO, T::ONE, uses_distances)?;
        return Some((n, T::FRAC_PI_2));
    }
    let tn = ts_node(abscissa::<T>(k, level));
    let xi = if upper { T::ONE } else { -T::ONE };
    let n = node(piece, &whole, piece.h, xi, tn.complement, uses_distances)?;
    Some((n, tn.weight))
}

/// The state of one piece: its map, the last usable node of each side at the top level, and
/// the Neumaier sums of `w·f` and `|w·f|` over every node evaluated so far.
#[derive(Debug, Clone, Copy)]
struct PieceState<T: Real> {
    piece: Piece<T>,
    /// `[upper side, lower side]`: the largest `k` at the top level such that the nodes `1..=k`
    /// are strictly inside (the end test of ADR-0010, known before `f` is called).
    limit: [u32; 2],
    sum: Neumaier<T>,
    abs_sum: Neumaier<T>,
}

/// The value and estimate of the last completed level.
#[derive(Debug, Clone, Copy)]
struct Completed<T> {
    value: T,
    estimate: T,
    level: u32,
}

/// Why a level stopped early.
#[derive(Debug, Clone, Copy)]
enum Fault {
    Nan,
    NonFinite,
}

/// Evaluate the nodes of one side of one level; returns the outermost term's magnitude and
/// whether a node had to be refused before the precomputed limit.
fn sweep<T: Real, I: Integrand<T>>(
    f: &mut I,
    state: &mut PieceState<T>,
    upper: bool,
    last_k: u32,
    level: u32,
    evaluations: &mut u32,
    last_x: &mut T,
) -> Result<(T, bool), Fault> {
    let stride = if level == 0 { 1 } else { 2 };
    let mut outer = T::ZERO;
    let mut k = 1;
    while k <= last_k {
        let Some((n, weight)) = side_node(&state.piece, upper, k, level, I::USES_DISTANCES) else {
            return Ok((outer, true));
        };
        outer = evaluate(f, state, &n, weight, evaluations, last_x)?;
        k += stride;
    }
    Ok((outer, false))
}

/// Evaluate `f` at one node and add its term; returns `|w·f|`.
fn evaluate<T: Real, I: Integrand<T>>(
    f: &mut I,
    state: &mut PieceState<T>,
    n: &Node<T>,
    weight: T,
    evaluations: &mut u32,
    last_x: &mut T,
) -> Result<T, Fault> {
    let fx = f.eval(&n.point);
    *evaluations = evaluations.saturating_add(1);
    *last_x = n.point.x;
    if Real::is_nan(fx) {
        return Err(Fault::Nan);
    }
    if !Real::is_finite(fx) {
        return Err(Fault::NonFinite);
    }
    // The Jacobian 1/s² of a ray, applied as two divisions so that f = 0 stays 0.
    let v = n.s.map_or(fx, |s| (fx / s) / s);
    let term = weight * v;
    let magnitude = Real::abs(term);
    state.sum.add(term);
    state.abs_sum.add(magnitude);
    Ok(magnitude)
}

/// The nodes level `level` evaluates on every piece (the truncation and end tests only, known
/// before `f` is called); `u64::MAX` above [`TS_MAX_COUNTED_LEVEL`].
fn level_count<T: Real>(states: &[PieceState<T>], level: u32, top: u32) -> u64 {
    if level > top {
        return u64::MAX;
    }
    let shift = top - level;
    states
        .iter()
        .map(|s| {
            let center = u64::from(level == 0);
            let sides: u64 = s
                .limit
                .iter()
                .map(|&j| {
                    let j = u64::from(j >> shift);
                    if level == 0 { j } else { j.div_ceil(2) }
                })
                .sum();
            center + sides
        })
        .sum()
}

/// Tanh–sinh on `[lo, hi]`, `lo < hi`.
#[allow(
    clippy::too_many_lines,
    reason = "one driver loop with its stopping tests in the order of ADR-0010"
)]
fn drive<T: Real, I: Integrand<T>>(f: &mut I, lo: T, hi: T, o: &Options<T>) -> QuadResult<T> {
    let nan = T::from_f64(f64::NAN);
    let inf = T::from_f64(f64::INFINITY);
    let geometry = Geometry::new(lo, hi);
    let pieces = geometry.pieces.get(..geometry.count).unwrap_or(&[]);
    let max_level = o.max_level_in_force();
    let top = max_level.min(TS_MAX_COUNTED_LEVEL);
    let max_evals = o
        .max_evals
        .unwrap_or_else(|| default_budget::<T>(max_level, geometry.count));
    let k_top = truncation::<T>(top);
    // Per piece and side, the last node at the top level that is strictly inside: the end test
    // is monotone in k (the distance to the end decreases), so a bisection finds it; every node
    // is still checked again before f is called.
    let mut states = [PieceState {
        piece: geometry.pieces[0],
        limit: [0, 0],
        sum: Neumaier::new(),
        abs_sum: Neumaier::new(),
    }; 2];
    let mut center_inside = true;
    for (state, piece) in states.iter_mut().zip(pieces) {
        state.piece = *piece;
        center_inside &= side_node(piece, true, 0, top, I::USES_DISTANCES).is_some();
        for (limit, upper) in state.limit.iter_mut().zip(SIDES) {
            *limit = if k_top == 0 {
                0
            } else {
                last_true(0, k_top, |k| {
                    k == 0 || side_node(piece, upper, k, top, I::USES_DISTANCES).is_some()
                })
            };
        }
    }
    let states = states.get_mut(..geometry.count).unwrap_or(&mut []);
    let mut evaluations: u32 = 0;
    let mut last_x = nan;
    let subintervals = u32::try_from(geometry.count).unwrap_or(u32::MAX);
    let result =
        |value: T, estimate: T, level: u32, evaluations: u32, last_x: T, termination| QuadResult {
            value,
            error_estimate: estimate,
            tolerance: o.tol.tau(value),
            evaluations,
            max_evals,
            subintervals,
            level,
            last_x,
            termination,
        };
    // The last completed level (none yet: value NaN, estimate +∞).
    let mut done: Option<Completed<T>> = None;
    let report = |done: &Option<Completed<T>>, evaluations: u32, last_x: T, termination| {
        let (value, estimate, level) =
            done.map_or((nan, inf, 0), |d| (d.value, d.estimate, d.level));
        result(value, estimate, level, evaluations, last_x, termination)
    };
    let mut cut_edge = T::ZERO;
    for level in 0..=max_level {
        // (1) The whole level must fit within the budget, else it is not started.
        let count = level_count(states, level, top);
        if u64::from(evaluations).saturating_add(count) > u64::from(max_evals) {
            return report(&done, evaluations, last_x, Termination::EvaluationBudget);
        }
        // (2) A center that is not strictly inside: the interval has no usable node.
        if level == 0 && !center_inside {
            return report(&done, evaluations, last_x, Termination::IntervalResolution);
        }
        // (3) Evaluate: center (level 0), the upper side outwards, the lower side outwards.
        let shift = top - level;
        let level_k = k_top >> shift;
        let mut edge = Neumaier::<T>::new();
        let mut edge_cut = Neumaier::<T>::new();
        let h = step(level);
        for state in states.iter_mut() {
            let hw = state.piece.h;
            if level == 0 {
                let Some((n, weight)) = side_node(&state.piece, true, 0, level, I::USES_DISTANCES)
                else {
                    return report(&done, evaluations, last_x, Termination::IntervalResolution);
                };
                if let Err(fault) = evaluate(f, state, &n, weight, &mut evaluations, &mut last_x) {
                    return report(&done, evaluations, last_x, termination_of(fault));
                }
            }
            for (side, upper) in SIDES.into_iter().enumerate() {
                let last_k = state.limit.get(side).map_or(0, |&j| j >> shift);
                let swept = sweep(
                    f,
                    state,
                    upper,
                    last_k,
                    level,
                    &mut evaluations,
                    &mut last_x,
                );
                let (outer, refused) = match swept {
                    Ok(v) => v,
                    Err(fault) => {
                        return report(&done, evaluations, last_x, termination_of(fault));
                    }
                };
                let e = Real::scale(hw * outer, h);
                edge.add(e);
                if refused || last_k < level_k {
                    edge_cut.add(e);
                }
            }
        }
        // (4) S_m = h·hw·T_m and the estimate E_m (ADR-0010, E1).
        let mut value = Neumaier::<T>::new();
        let mut abs_sum = Neumaier::<T>::new();
        for state in states.iter() {
            value.add(Real::scale(state.piece.h * state.sum.total(), h));
            abs_sum.add(Real::scale(state.piece.h * state.abs_sum.total(), h));
        }
        let value = value.total();
        let rounding = Real::scale(T::EPSILON, TS_ROUNDING_EPSILONS) * abs_sum.total();
        let estimate = match done {
            Some(d) => overflow_to_inf(Real::abs(value - d.value) + edge.total() + rounding),
            None => inf,
        };
        if !Real::is_finite(value) || (level > 0 && !Real::is_finite(estimate)) {
            // An overflow of the sums from finite values of f: no further level can make the
            // sum finite (as the Gauss–Kronrod driver).
            let estimate = if Real::is_nan(estimate) {
                inf
            } else {
                estimate
            };
            return result(
                value,
                estimate,
                level,
                evaluations,
                last_x,
                Termination::NonFiniteValue,
            );
        }
        // (5) Convergence from level 3.
        if level >= TS_MIN_CONVERGENCE_LEVEL && estimate <= o.tol.tau(value) {
            return result(
                value,
                estimate,
                level,
                evaluations,
                last_x,
                Termination::Converged,
            );
        }
        cut_edge = edge_cut.total();
        done = Some(Completed {
            value,
            estimate,
            level,
        });
    }
    // (6) The maximum level completed without convergence: interval resolution when the
    // outermost terms of the cut sides alone exceed tau, level limit otherwise.
    let value = done.map_or(nan, |d| d.value);
    let termination = if cut_edge > o.tol.tau(value) {
        Termination::IntervalResolution
    } else {
        Termination::LevelLimit
    };
    report(&done, evaluations, last_x, termination)
}

/// The termination reason of a fault.
fn termination_of(fault: Fault) -> Termination {
    match fault {
        Fault::Nan => Termination::NanEncountered,
        Fault::NonFinite => Termination::NonFiniteValue,
    }
}

/// `∫_a^b f(x) dx` by tanh–sinh with level refinement (ADR-0010 E1, F1, G1; NUM-018, NUM-019,
/// API-004): the method for integrands with **endpoint singularities** (inverse-square-root,
/// logarithmic, infinite derivatives at an end) and for smooth integrands on rays.
///
/// **When to use it.** Tanh–sinh converges double-exponentially for integrands analytic inside
/// the interval, whatever they do at the ends: on the registered endpoint-singular cases on finite
/// intervals it reaches 10⁻¹² (f64) with 56-123 evaluations and 10⁻²⁸ (double-double) with
/// 145-289, where the adaptive Gauss–Kronrod driver ([`integrate`](crate::integrate)) needs
/// thousands and, in double-double, more than its default 256 segments. It is **not adaptive in
/// x**: an interior
/// peak, kink or jump is not resolved, and the run ends with [`Termination::LevelLimit`] (with an
/// estimate that need not cover the error). Use [`integrate`](crate::integrate) for smooth
/// integrands on finite intervals (fewer evaluations) and for interior difficulties, or split the
/// interval at them.
///
/// **Algorithm.** On each finite piece `[a, b]` (half-length `H = b/2 − a/2`) the nodes are
/// `x = tanh((π/2) sinh t)` at `t = k·h`, `h = 2⁻ᵐ`: level 0 evaluates the center and every
/// integer `k`, level `m > 0` the odd `k` only, so earlier evaluations are reused. Each node comes
/// from two `exp` calls (`e = exp(t)`, `q = exp(−π(e − 1/e)/2)`), with the complement
/// `1 − |x| = 2q/(1 + q)` and the weight `(π/2) cosh t · 4q/(1 + q)²`; its distance to the nearer
/// end is `H·(1 − |x|)` (never `1 − x` by subtraction) and to the far end `(H − d) + H`. Nodes are
/// used while `q ≥ EPSILON²` (`t ≤ 3.8268` in f64, `4.5196` in double-double, independent of
/// `f`), so a level has `1 + 2⌊t_max·2ᵐ⌋` nodes per piece ([`tanh_sinh_node_count`]). The terms
/// `w·f` are summed by Neumaier summation in the order center, upper side outwards, lower side
/// outwards, and `S_m = h·H·Σ w·f`. Infinite ends use the map `x = a + (1 − s)/s` of
/// [`integrate`](crate::integrate) with the Jacobian `1/s²` and `x − a = d/s` formed from the
/// distance `d = 1 − s`; `(−∞, ∞)` is split at 0 into two pieces (`(−∞, 0]` first).
///
/// **Estimate** (conservative, E1): `E_m = |S_m − S_(m−1)| + h·H·(|w·f| at the outermost node
/// evaluated on each side at level m) + 64·EPSILON·h·H·Σ|w·f|`. `|S_m − S_(m−1)|` is essentially
/// the error of `S_(m−1)`; under double-exponential convergence it overestimates the error of
/// `S_m` by orders of magnitude, at the cost of one extra level.
///
/// **Stopping tests**, at each level `m = 0, 1, …, max_level` ([`Options::max_level_in_force`]:
/// 8 in f64, 10 in double-double), in this order: (1) the nodes the level would evaluate (known
/// before `f` is called) do not fit within the budget: [`Termination::EvaluationBudget`], the
/// level is not started; (2) the center of a piece is not strictly inside (an interval with no
/// usable node): [`Termination::IntervalResolution`]; (3) a NaN or `±∞` from `f` stops the run at
/// once: [`Termination::NanEncountered`] or [`Termination::NonFiniteValue`]; (4) `S_m` or `E_m`
/// overflows: [`Termination::NonFiniteValue`], reporting that sum, whose value may be NaN rather
/// than `±∞` (an infinite term inside a Neumaier sum gives NaN; for example `f = 1` on
/// `[−f64::MAX, f64::MAX]`); (5) `m ≥ 3` and `E_m ≤ τ`:
/// [`Termination::Converged`], reporting `S_m` and `E_m`. After `max_level`:
/// [`Termination::IntervalResolution`] when a side was cut at an end (below) and the outermost
/// terms of the cut sides alone exceed `τ`, else [`Termination::LevelLimit`]. A stop before a
/// level reports the last completed level (`value` NaN and `error_estimate` `+∞` before level 0
/// completes; `error_estimate` `+∞` after level 0 alone, which has no estimate) and the
/// abscissa that stopped it in `last_x`.
///
/// **Closures and the ends.** `f` is never evaluated at a finite end in distance terms, nor at an
/// infinite abscissa. With a plain closure a node whose abscissa is not distinct from an end ends
/// the sweep on that side, decided by the equality of the backend's `a + d` or `b − d` with the
/// end (in double-double the double-word sum, so an end with a zero low word such as `±1` cuts
/// nothing until `d` underflows, while `FRAC_PI_2`, whose low word is non-zero, cuts nodes much
/// earlier). In f64 the nodes within half an ulp of a non-zero end are cut, so a plain closure
/// cannot integrate an inverse-square-root singularity at a non-zero end below about √ulp and the
/// run ends with [`Termination::IntervalResolution`]; in double-double it stalls near 10⁻²⁶
/// relative ([`Termination::LevelLimit`]). **Write such integrands with
/// [`WithDistances`](crate::WithDistances)**, which receives the exact distances to both ends
/// (`to_a`, `to_b`, `+∞` for an infinite end); its abscissa may round to the end, its distances
/// stay positive.
///
/// **Budget** (NUM-019): the default is the guaranteed bound, the node count of `max_level`
/// times the pieces (1959 per piece in f64, 9257 in double-double), so that with the defaults
/// the budget never stops a run. By an implementation limit a level above
/// [`TS_MAX_COUNTED_LEVEL`] is never started: it is reported as [`Termination::EvaluationBudget`]
/// whatever the budget and its end cuts, and the default budget saturates to `u32::MAX`. The
/// counter never exceeds the budget in force.
///
/// **Error bound and domain.** No estimate is a bound for a black-box `f` (ADR-0010):
/// [`Termination::Converged`] means `E_m ≤ τ` with `τ = abs′ + rel′·|Î|`
/// ([`Tolerance`](crate::Tolerance)). On the pre-registered test suite (Bailey, Jeyabalan & Li 2005
/// problems 1-14, the apsidal-type integrals with distances, Runge's function, `e^(−x²)` on
/// `(−∞, ∞)`; `rel = 10⁻¹²` in f64 and `10⁻²⁸` in double-double) every run converges with
/// `|Î − I| ≤ B·τ`, `B = 1 + R/τ` and `R = 64·EPSILON·∫|f|` (f64) or `256·EPSILON·∫|f|`
/// (double-double) for `f`'s own evaluation error, and with `|Î − I| ≤ Ê`
/// (`tests/vectors/quadrature.toml`, the TS rows). Domain: `a`, `b` any non-NaN values, finite or
/// infinite; `f` analytic inside the interval (singularities at the ends allowed if integrable).
///
/// **Input rules** (API-004): `a > b` integrates over `[b, a]` from the same points and negates
/// the value bitwise (every other field unchanged); `a == b` gives `+0`, estimate 0 and
/// [`Termination::Converged`] with no evaluation; a NaN end gives [`Termination::InvalidInput`],
/// value NaN, estimate `+∞`, with no evaluation. `subintervals` is the number of pieces (1, or 2
/// for `(−∞, ∞)`) and `level` the last completed level. No allocation; the same inputs and a
/// deterministic `f` give the same evaluation points and bit-identical results on every target
/// (NUM-020).
///
/// ```
/// use ferro_fidelity_quad::{DoubleDouble, Options, Point, Real, WithDistances, tanh_sinh};
///
/// // ∫_1^3 dx/√((x − 1)(3 − x)) = π in double-double, with the distances to the ends.
/// let o = Options::with_tol(DoubleDouble::ZERO, DoubleDouble::from_f64(1e-28));
/// let f = WithDistances(|p: &Point<DoubleDouble>| Real::recip(Real::sqrt(p.to_a * p.to_b)));
/// let r = tanh_sinh(f, DoubleDouble::ONE, DoubleDouble::from_f64(3.0), &o);
/// assert!(r.converged());
/// assert!(Real::abs(r.value - DoubleDouble::PI) <= r.error_estimate);
/// assert!(r.evaluations <= 289);
///
/// // ∫_0^∞ e^(−t)/√t dt = √π in f64 (a ray with a singular end).
/// let f = |t: f64| Real::exp(-t) / Real::sqrt(t);
/// let r = tanh_sinh(f, 0.0, f64::INFINITY, &Options::with_tol(0.0, 1e-12));
/// assert!(r.converged());
/// assert!((r.value - Real::sqrt(core::f64::consts::PI)).abs() <= r.error_estimate);
/// ```
pub fn tanh_sinh<T: Real, I: Integrand<T>>(mut f: I, a: T, b: T, o: &Options<T>) -> QuadResult<T> {
    let nan = T::from_f64(f64::NAN);
    let pieces = usize::from(!(Real::is_finite(a) || Real::is_finite(b))) + 1;
    let empty = |value: T, estimate: T, termination| QuadResult {
        value,
        error_estimate: estimate,
        tolerance: o.tol.tau(value),
        evaluations: 0,
        max_evals: o
            .max_evals
            .unwrap_or_else(|| default_budget::<T>(o.max_level_in_force(), pieces)),
        subintervals: 0,
        level: 0,
        last_x: nan,
        termination,
    };
    if Real::is_nan(a) || Real::is_nan(b) {
        return empty(nan, T::from_f64(f64::INFINITY), Termination::InvalidInput);
    }
    if a == b {
        return empty(T::ZERO, T::ZERO, Termination::Converged);
    }
    if a < b {
        drive(&mut f, a, b, o)
    } else {
        let r = drive(&mut f, b, a, o);
        QuadResult {
            value: -r.value,
            ..r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_exact_powers_of_two() {
        for m in 0..=TS_MAX_COUNTED_LEVEL {
            let expected = Real::powi(2.0_f64, -i32::try_from(m).unwrap_or(0)); // lint: allow-literal(2^-m, the step of level m)
            assert_eq!(step(m).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn last_true_finds_the_boundary() {
        for boundary in 0..20_u32 {
            assert_eq!(last_true(0, 19, |k| k <= boundary), boundary.min(19));
        }
    }
}
