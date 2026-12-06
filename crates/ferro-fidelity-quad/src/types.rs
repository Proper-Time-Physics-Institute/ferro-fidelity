// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The options, closure and result types shared by every rule and integrator (ADR-0010, API-004,
//! NUM-019).

use crate::kronrod::KronrodPair;
use ferro_fidelity_real::Real;

/// The smallest absolute tolerance in force, `2⁻¹⁰²²` (the smallest positive normal binary64
/// number): a smaller `abs` is raised to it (ADR-0010, API-004).
pub const ABS_TOL_FLOOR: f64 = f64::MIN_POSITIVE;

/// The relative tolerance floor in units of [`Real::EPSILON`]: a smaller `rel` is raised to
/// `4·EPSILON` (ADR-0010, API-004). Four, not one, because the value is a sum: the global sum's
/// own rounding is a few `EPSILON·Σ|I_i|`.
pub const REL_TOL_FLOOR_EPSILONS: f64 = 4.0;

/// The largest absolute or relative tolerance in force, `f64::MAX`: a larger one (`+∞`) is
/// lowered to it, so that both parts in force are finite (ADR-0010, API-004, as ADR-0009).
pub const TOL_MAX: f64 = f64::MAX;

/// `2⁻⁶⁰`: backends whose [`Real::EPSILON`] is at least this (binary64) default to the pair
/// [`KronrodPair::G7K15`] and the tanh–sinh level 8; finer backends (double-double, f128) to
/// [`KronrodPair::G15K31`] and level 10 (ADR-0010).
const COARSE_EPSILON_LIMIT: f64 = f64::from_bits(((1023 - 60) as u64) << 52);

/// Default maximum tanh–sinh level for a binary64-like backend (ADR-0010).
const DEFAULT_MAX_LEVEL_COARSE: u32 = 8;
/// Default maximum tanh–sinh level for double-double and f128 (ADR-0010).
const DEFAULT_MAX_LEVEL_FINE: u32 = 10;

/// Absolute and relative tolerance on the value of an integral.
///
/// The tolerance in force for an estimate `Î` is `τ = abs′ + rel′·|Î|` with
/// `abs′ = max(abs, 2⁻¹⁰²²)` ([`ABS_TOL_FLOOR`]) and `rel′ = max(rel, 4·EPSILON)`
/// ([`REL_TOL_FLOOR_EPSILONS`]), `EPSILON` = [`Real::EPSILON`] (`2⁻⁵²` for `f64`, `2⁻¹⁰⁴` for
/// double-double). Values below the floors (including zero, negative values and NaN) are raised
/// to them and `+∞` is lowered to [`TOL_MAX`] (ADR-0010, API-004).
///
/// The default, `abs = rel = 0`, means both floors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance<T> {
    /// Absolute tolerance on the value (raised to [`ABS_TOL_FLOOR`] = `2⁻¹⁰²²`).
    pub abs: T,
    /// Relative tolerance on the value (raised to `4·EPSILON`).
    pub rel: T,
}

impl<T: Real> Tolerance<T> {
    /// A tolerance with the given absolute and relative parts (floors applied when used).
    #[must_use]
    pub const fn new(abs: T, rel: T) -> Self {
        Self { abs, rel }
    }

    /// The absolute tolerance in force, `max(abs, 2⁻¹⁰²²)` clamped to at most [`TOL_MAX`] (a NaN
    /// or negative `abs` gives the floor, `+∞` gives [`TOL_MAX`]).
    #[must_use]
    pub fn abs_in_force(&self) -> T {
        Real::min(
            Real::max(self.abs, T::from_f64(ABS_TOL_FLOOR)),
            T::from_f64(TOL_MAX),
        )
    }

    /// The relative tolerance in force, `max(rel, 4·EPSILON)` clamped to at most [`TOL_MAX`] (a
    /// NaN or negative `rel` gives the floor, `+∞` gives [`TOL_MAX`]).
    #[must_use]
    pub fn rel_in_force(&self) -> T {
        Real::min(
            Real::max(self.rel, Real::scale(T::EPSILON, REL_TOL_FLOOR_EPSILONS)),
            T::from_f64(TOL_MAX),
        )
    }

    /// `τ = abs′ + rel′·|Î|`, the tolerance in force for the estimate `i_hat`. Both parts in
    /// force are finite, so for a non-NaN `i_hat` the result is never NaN: an overflow gives
    /// `+∞` (double-double arithmetic can turn an overflow into NaN; that is mapped to `+∞`).
    #[must_use]
    pub fn tau(&self, i_hat: T) -> T {
        let t = self.abs_in_force() + self.rel_in_force() * Real::abs(i_hat);
        if Real::is_nan(t) && !Real::is_nan(i_hat) {
            T::from_f64(f64::INFINITY)
        } else {
            t
        }
    }
}

impl<T: Real> Default for Tolerance<T> {
    /// `abs = rel = 0`: both floors.
    fn default() -> Self {
        Self::new(T::ZERO, T::ZERO)
    }
}

/// Options of an integrator (ADR-0010, API-004).
///
/// Used by the adaptive Gauss–Kronrod driver ([`integrate`](crate::integrate), which reads
/// `tol`, `pair` and `max_evals`) and by tanh–sinh ([`tanh_sinh`](crate::tanh_sinh), which reads
/// `tol`, `max_evals` and `max_level`); the fixed rules take no options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options<T> {
    /// Tolerance on the value; see [`Tolerance`].
    pub tol: Tolerance<T>,
    /// The Kronrod pair of the adaptive driver. `None` (the default) is [`KronrodPair::G7K15`]
    /// when `EPSILON ≥ 2⁻⁶⁰` (f64) and [`KronrodPair::G15K31`] otherwise; see
    /// [`Options::pair_in_force`].
    pub pair: Option<KronrodPair>,
    /// The evaluation budget. `None` (the default) is the method's guaranteed bound, so that with
    /// the defaults the budget is never what stops a run; a lower budget is reported as
    /// [`Termination::EvaluationBudget`] (NUM-019).
    pub max_evals: Option<u32>,
    /// The maximum tanh–sinh level. `None` (the default) is 8 when `EPSILON ≥ 2⁻⁶⁰` (f64) and 10
    /// otherwise; see [`Options::max_level_in_force`]. Ignored by the Gauss–Kronrod driver.
    pub max_level: Option<u32>,
}

impl<T: Real> Options<T> {
    /// Options with the tolerance `abs`, `rel` and every other field at its default.
    #[must_use]
    pub fn with_tol(abs: T, rel: T) -> Self {
        Self {
            tol: Tolerance::new(abs, rel),
            ..Self::default()
        }
    }

    /// The Kronrod pair in force: [`Options::pair`], or the backend's default (ADR-0010).
    #[must_use]
    pub fn pair_in_force(&self) -> KronrodPair {
        self.pair.unwrap_or(if coarse_backend::<T>() {
            KronrodPair::G7K15
        } else {
            KronrodPair::G15K31
        })
    }

    /// The maximum tanh–sinh level in force: [`Options::max_level`], or the backend's default
    /// (8 for f64, 10 for double-double and f128; ADR-0010).
    #[must_use]
    pub fn max_level_in_force(&self) -> u32 {
        self.max_level.unwrap_or(if coarse_backend::<T>() {
            DEFAULT_MAX_LEVEL_COARSE
        } else {
            DEFAULT_MAX_LEVEL_FINE
        })
    }
}

impl<T: Real> Default for Options<T> {
    /// Both tolerance floors, the backend's default pair and level, the guaranteed budget.
    fn default() -> Self {
        Self {
            tol: Tolerance::default(),
            pair: None,
            max_evals: None,
            max_level: None,
        }
    }
}

/// True for a backend with `EPSILON ≥ 2⁻⁶⁰` (binary64).
fn coarse_backend<T: Real>() -> bool {
    Real::to_f64(T::EPSILON) >= COARSE_EPSILON_LIMIT
}

/// Why an integrator stopped (ADR-0010, API-004, NUM-019).
///
/// `#[non_exhaustive]`: the nine reasons below are fixed by ADR-0010, but further reasons may be
/// added before 0.1.0 (ADR-0006), so a `match` needs a wildcard arm. Only
/// [`Converged`](Self::Converged) is convergence; every limit is its own reason, never silent.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Termination {
    /// The error estimate is at most `τ` ([`QuadResult::tolerance`]). This does not bound the
    /// true error of a black-box integrand (ADR-0010, error model).
    Converged,
    /// The next step would exceed the evaluation budget in force.
    EvaluationBudget,
    /// No free segment for the next bisection (Gauss–Kronrod driver).
    CapacityExhausted,
    /// The maximum level completed without convergence (tanh–sinh).
    LevelLimit,
    /// The next segment or node would no longer be distinct from an end.
    IntervalResolution,
    /// The worst segment's `|K − G|` is at or below its rounding floor.
    RoundoffLimited,
    /// `f` returned NaN; [`QuadResult::last_x`] is the point.
    NanEncountered,
    /// `f` returned `±∞`; [`QuadResult::last_x`] is the point.
    NonFiniteValue,
    /// A NaN end (NaN tolerances are raised to the floors instead).
    InvalidInput,
}

/// The result of an integrator, returned for every input (API-004, NUM-019).
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadResult<T> {
    /// The estimate `Î` of the integral (NaN for [`Termination::InvalidInput`], and when the
    /// first rule application failed).
    pub value: T,
    /// The error estimate `Ê` (an estimate, not a bound; `+∞` when there is none).
    pub error_estimate: T,
    /// The tolerance `τ = abs′ + rel′·|Î|` in force (see [`Tolerance::tau`]).
    pub tolerance: T,
    /// Evaluations of `f` used.
    pub evaluations: u32,
    /// The evaluation budget in force (the caller's [`Options::max_evals`], or the method's
    /// guaranteed bound).
    pub max_evals: u32,
    /// Segments in use (Gauss–Kronrod) or pieces (tanh–sinh).
    pub subintervals: u32,
    /// The last completed level (tanh–sinh); 0 for Gauss–Kronrod.
    pub level: u32,
    /// The last abscissa at which `f` was evaluated (NaN if none).
    pub last_x: T,
    /// Why the integrator stopped.
    pub termination: Termination,
}

impl<T> QuadResult<T> {
    /// True when the run converged, [`Termination::Converged`]: the error estimate is at most
    /// the tolerance in force.
    #[must_use]
    pub fn converged(&self) -> bool {
        self.termination == Termination::Converged
    }
}

/// One application of a fixed rule (ADR-0010): no error estimate, and the type says so.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuleSum<T> {
    /// The rule's value `S = Σ wᵢ f(xᵢ)` scaled to the interval (NaN for an invalid input).
    pub value: T,
    /// `Σ |wᵢ f(xᵢ)|` with the same scaling, never negated (a measure of cancellation in `S`).
    pub abs_sum: T,
    /// Evaluations of `f` used.
    pub evaluations: u32,
}

/// The point at which an integrand is evaluated: the abscissa and its distances to both ends of
/// the original interval, computed without cancellation (G1 of ADR-0010).
///
/// A distance to an infinite end is `+∞`. Near a finite end `a`, `to_a` carries the offset to
/// full relative precision even where `x` itself can no longer resolve it, so an integrand with
/// an endpoint singularity at a non-zero end should be written in terms of the distances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point<T> {
    /// The abscissa.
    pub x: T,
    /// `x − a`, the distance to the lower end `a` (`+∞` if `a = −∞`).
    pub to_a: T,
    /// `b − x`, the distance to the upper end `b` (`+∞` if `b = +∞`).
    pub to_b: T,
}

/// An integrand: a plain closure `FnMut(T) -> T` (through the blanket implementation) or a point
/// closure wrapped in [`WithDistances`] (API-004, G1 of ADR-0010).
///
/// The ends `a`, `b` of [`Point`] are those of the interval as the caller passed it, after
/// ordering (`a < b`); for reversed ends the rule runs on `(b, a)`.
///
/// **Plain closures** see only the abscissa, so they are never evaluated at an abscissa that
/// rounds to a finite end: nodes within half an ulp of a finite end cannot be used. Near a large
/// finite end this ends a run early with
/// [`Termination::IntervalResolution`](crate::Termination::IntervalResolution) (in f64,
/// `∫_(10¹⁴)^∞ x⁻² dx` with no evaluation at all), never with a silent result. Integrands
/// singular at a non-zero end, rays from large finite ends and intervals only a few ulps wide
/// should use [`WithDistances`], which receives the exact offsets from the ends.
pub trait Integrand<T> {
    /// True for a point closure, which reads the distances of [`Point`].
    const USES_DISTANCES: bool;
    /// `f` at the point `p`.
    fn eval(&mut self, p: &Point<T>) -> T;
}

impl<T: Real, F: FnMut(T) -> T> Integrand<T> for F {
    const USES_DISTANCES: bool = false;
    fn eval(&mut self, p: &Point<T>) -> T {
        self(p.x)
    }
}

/// A point closure `FnMut(&Point<T>) -> T`, which receives the abscissa with its distances to
/// both ends (G1 of ADR-0010).
///
/// ```
/// use ferro_fidelity_quad::{Point, Real, WithDistances, gauss_legendre_nodes, gauss_legendre_rule};
///
/// // ∫_1^3 dx / √((x − 1)(3 − x)) = π, written with the distances to the ends.
/// let (mut x, mut w) = ([0.0_f64; 20], [0.0_f64; 20]);
/// let _ = gauss_legendre_nodes(20, &mut x, &mut w);
/// let s = gauss_legendre_rule(
///     WithDistances(|p: &Point<f64>| 1.0 / Real::sqrt(p.to_a * p.to_b)),
///     1.0,
///     3.0,
///     &x,
///     &w,
/// );
/// assert_eq!(s.evaluations, 20);
/// assert!((s.value - core::f64::consts::PI).abs() < 0.1);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct WithDistances<F>(pub F);

impl<T: Real, F: FnMut(&Point<T>) -> T> Integrand<T> for WithDistances<F> {
    const USES_DISTANCES: bool = true;
    fn eval(&mut self, p: &Point<T>) -> T {
        (self.0)(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarse_limit_is_two_to_the_minus_sixty() {
        assert_eq!(
            COARSE_EPSILON_LIMIT.to_bits(),
            Real::powi(2.0_f64, -60).to_bits() // lint: allow-literal(2^-60, ADR-0010 default switch)
        );
    }
}
