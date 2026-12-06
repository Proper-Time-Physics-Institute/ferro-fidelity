// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
// SPDX-License-Identifier: Apache-2.0
//! The options and result types shared by every solver (ADR-0009, API-003, NUM-014).

use ferro_fidelity_real::Real;

/// The smallest absolute tolerance in force, `2⁻¹⁰²²` (the smallest positive normal binary64
/// number): a smaller `abs` is raised to it (ADR-0009, API-003).
pub const ABS_TOL_FLOOR: f64 = f64::MIN_POSITIVE;

/// The largest absolute or relative tolerance in force, `f64::MAX`: a larger one (`+∞`) is
/// lowered to it, so that both parts are finite and `δ(x)` is never NaN (ADR-0009, API-003).
/// `δ(x)` itself may still overflow to `+∞` (for example `rel = f64::MAX` at `|x| > 1`); a run
/// then stops by width as soon as it has a bracket.
pub const TOL_MAX: f64 = f64::MAX;

/// Absolute and relative tolerance on `x`.
///
/// The tolerance in force at `x` is
/// `δ(x) = max(abs, 2⁻¹⁰²²) + max(rel, EPSILON)·|x|`, where `EPSILON` is
/// [`Real::EPSILON`] (`2⁻⁵²` for `f64`, `2⁻¹⁰⁴` for double-double). Values below the floors
/// (including zero, negative values and NaN) are raised to them, and `+∞` is lowered to
/// [`TOL_MAX`], so `δ(x)` is never below two
/// units of the backend's resolution at `x` and every finite bracket has a finite cap. A bracketing
/// run converges by width when its bracket is at most `2δ(x̂)` wide.
///
/// The default, `abs = rel = 0`, means both floors: full resolution of the backend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance<T> {
    /// Absolute tolerance on `x` (raised to [`ABS_TOL_FLOOR`] = `2⁻¹⁰²²`).
    pub abs: T,
    /// Relative tolerance on `x` (raised to [`Real::EPSILON`]).
    pub rel: T,
}

impl<T: Real> Tolerance<T> {
    /// A tolerance with the given absolute and relative parts (floors applied when used).
    #[must_use]
    pub const fn new(abs: T, rel: T) -> Self {
        Self { abs, rel }
    }

    /// The absolute tolerance in force, `max(abs, 2⁻¹⁰²²)` clamped to at most [`TOL_MAX`] (a NaN
    /// `abs` gives the floor, `+∞` gives [`TOL_MAX`]).
    #[must_use]
    pub fn abs_in_force(&self) -> T {
        Real::min(
            Real::max(self.abs, T::from_f64(ABS_TOL_FLOOR)),
            T::from_f64(TOL_MAX),
        )
    }

    /// The relative tolerance in force, `max(rel, EPSILON)` clamped to at most [`TOL_MAX`] (a NaN
    /// `rel` gives the floor, `+∞` gives [`TOL_MAX`]), so that `rel·|x|` is never `∞·0`.
    #[must_use]
    pub fn rel_in_force(&self) -> T {
        Real::min(Real::max(self.rel, T::EPSILON), T::from_f64(TOL_MAX))
    }

    /// `δ(x) = max(abs, 2⁻¹⁰²²) + max(rel, EPSILON)·|x|`, the tolerance in force at `x`, for a
    /// finite `x`. Both parts in force are finite, so the result is never NaN: an overflow gives
    /// `+∞` (double-double arithmetic can turn an overflow into NaN; that is mapped to `+∞`).
    #[must_use]
    pub fn delta(&self, x: T) -> T {
        let d = self.abs_in_force() + self.rel_in_force() * Real::abs(x);
        if Real::is_nan(d) && !Real::is_nan(x) {
            T::from_f64(f64::INFINITY)
        } else {
            d
        }
    }
}

impl<T: Real> Default for Tolerance<T> {
    /// `abs = rel = 0`: both floors, the full resolution of the backend.
    fn default() -> Self {
        Self::new(T::ZERO, T::ZERO)
    }
}

/// Options of a solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options<T> {
    /// Tolerance on `x`; see [`Tolerance`].
    pub tol: Tolerance<T>,
    /// Residual tolerance: a run stops with [`Termination::Residual`] at a point with
    /// `|f(x)| ≤ f_tol`, but only when `f_tol > 0`. The default, 0, never stops on the residual.
    pub f_tol: T,
    /// The cap on evaluations, ends included. `None` (the default) is the solver's guaranteed
    /// bound (bisection: `N + 4`, see [`bisect`](crate::bisect); TOMS 748: `4(N + 2) + 3`, see
    /// [`toms748`](crate::toms748); Brent: `2(N + 1)² + 2`, see [`brent`](crate::brent);
    /// safeguarded Newton: `5(N + 2) + 4`, see [`newton_bracketed`](crate::newton_bracketed)),
    /// so that the cap is reached
    /// only if that bound fails; a caller may set a lower cap, and reaching it is reported as
    /// [`Termination::IterationCap`] with the bracket reached.
    pub max_evals: Option<u32>,
}

impl<T: Real> Options<T> {
    /// Options with the tolerance `abs`, `rel` on `x`, no residual tolerance and the default cap.
    #[must_use]
    pub fn with_tol(abs: T, rel: T) -> Self {
        Self {
            tol: Tolerance::new(abs, rel),
            ..Self::default()
        }
    }
}

impl<T: Real> Default for Options<T> {
    /// Full resolution (both floors), no residual tolerance, the solver's guaranteed cap.
    fn default() -> Self {
        Self {
            tol: Tolerance::default(),
            f_tol: T::ZERO,
            max_evals: None,
        }
    }
}

/// Why a solver stopped (ADR-0009, API-003, NUM-014).
///
/// `#[non_exhaustive]`: the six reasons below are fixed by API-003, but further reasons may be
/// added before 0.1.0 (ADR-0006), so a `match` needs a wildcard arm. Precedence when one
/// evaluation meets several: [`NanEncountered`](Self::NanEncountered), then
/// [`ExactZero`](Self::ExactZero), then [`Residual`](Self::Residual), then
/// [`BracketWidth`](Self::BracketWidth), then [`IterationCap`](Self::IterationCap).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Termination {
    /// Converged: the bracket is at most `2δ(x̂)` wide and holds a sign change of the computed
    /// `f` (end values of opposite signs, as evaluated).
    BracketWidth,
    /// Converged: `|f(x̂)| ≤ f_tol`, with `f_tol > 0` given by the caller.
    Residual,
    /// Converged: `f(x̂) == 0` (either signed zero) at an evaluated point; the bracket is
    /// `[x̂, x̂]`.
    ExactZero,
    /// Not converged: the evaluations reached the cap in force; the bracket reached is reported.
    IterationCap,
    /// Not converged: a non-finite end, `a == b` with `f(a) ≠ 0`, or end values without a sign
    /// change (for example at a root of even multiplicity).
    InvalidBracket,
    /// Not converged: `f` returned NaN. At an end, the input bracket is reported; inside, the
    /// last bracket with known signs, and [`RootResult::last_x`] is the point that gave NaN.
    NanEncountered,
}

/// A bracket `[lo, hi]` with `lo ≤ hi` and its end values as evaluated (NaN for an end not
/// evaluated).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bracket<T> {
    /// Lower end.
    pub lo: T,
    /// Upper end.
    pub hi: T,
    /// `f(lo)` as evaluated (NaN if not evaluated).
    pub f_lo: T,
    /// `f(hi)` as evaluated (NaN if not evaluated).
    pub f_hi: T,
}

/// The result of a solver, returned for every input (API-003, NUM-014).
///
/// `root` (x̂) is the bracket end with the smaller `|f|` (ties: `lo`); for
/// [`Termination::ExactZero`] it is the zero and the bracket is `[x̂, x̂]`. For
/// [`Termination::InvalidBracket`], for [`Termination::NanEncountered`] at an end, and for a cap
/// reached before both ends are evaluated, `root` and `f_root` are NaN and the bracket is the
/// input, ordered, with the end values evaluated so far.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootResult<T> {
    /// The estimate x̂ (NaN if there is none).
    pub root: T,
    /// `f(x̂)` as evaluated (NaN if there is none).
    pub f_root: T,
    /// The bracket reached, ordered `lo ≤ hi`, with its end values.
    pub bracket: Bracket<T>,
    /// Evaluations of `f` used, ends included (for safeguarded Newton, calls of the closure that
    /// returns `f` and `f′` together).
    pub evaluations: u32,
    /// The cap in force (the caller's [`Options::max_evals`], or the solver's guaranteed bound).
    pub cap: u32,
    /// The last point at which `f` was evaluated (NaN if none).
    pub last_x: T,
    /// Why the solver stopped.
    pub termination: Termination,
}

impl<T> RootResult<T> {
    /// True when the run converged: [`Termination::BracketWidth`], [`Termination::Residual`] or
    /// [`Termination::ExactZero`].
    #[must_use]
    pub fn converged(&self) -> bool {
        matches!(
            self.termination,
            Termination::BracketWidth | Termination::Residual | Termination::ExactZero
        )
    }
}
