<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-quad

Quadrature over the `Real` trait, in `f64` and double-double (layer L2 of ferro-fidelity;
[ADR-0010](../../docs/adr/0010-quadrature.md)). Not published yet (pre-0.1).

**Contents** (ROADMAP sub-steps 6.2 to 6.4 and 6.6): the result, option and closure types of every
integrator, Gauss–Legendre nodes and weights computed at run time, the fixed Gauss–Legendre rule,
the Gauss–Kronrod pairs as committed tables, the fixed Gauss–Kronrod rule, the globally
adaptive Gauss–Kronrod driver and tanh–sinh with level refinement.

**Which integrator.** Endpoint singularities (inverse-square-root, logarithmic, infinite
derivatives at an end) and rays: `tanh_sinh`, with the point closure `WithDistances` when the
singular end is not 0. Smooth integrands on finite intervals and interior peaks, kinks or jumps:
`integrate` (tanh–sinh is not adaptive in x; split the interval at known interior
singularities).

```rust
use ferro_fidelity_quad::{DoubleDouble, Real, gauss_legendre_nodes, gauss_legendre_rule};

let mut x = [DoubleDouble::ZERO; 20];
let mut w = [DoubleDouble::ZERO; 20];
assert!(gauss_legendre_nodes(20, &mut x, &mut w).converged());
let s = gauss_legendre_rule(|t: DoubleDouble| Real::exp(t), DoubleDouble::ZERO, DoubleDouble::ONE, &x, &w);
assert_eq!(s.evaluations, 20);
```

* **Gauss–Legendre nodes at run time** (`gauss_legendre_nodes`, NUM-016): Newton's method on
  P_n in `T`, with P_n and P_(n−1) from the three-term recurrence, P_n′ = n (P_(n−1) − x P_n)/((1 −
  x)(1 + x)), the starting values cos(π (j − 1/4)/(n + 1/2)) of Bailey, Jeyabalan & Li 2005,
  Section 3, the stopping test |Δx| ≤ 2·EPSILON·max(|x|, 1/8) (ADR-0010 as corrected on 2026-12-06)
  followed by one more step (at most 100 steps),
  and the weights 2/((1 − x)(1 + x) P_n′(x)²). Any n (up to `MAX_ORDER`), into caller buffers,
  O(n²), no allocation; the `NodeReport` names any node that did not meet the stopping test.
  Pre-registered engineering targets for n ≤ 128: nodes within 2·EPSILON (f64) and 4·EPSILON
  (double-double) absolute, weights within (n²/4 + 16)·EPSILON and (n²/2 + 16)·EPSILON relative,
  against the mpmath reference table `tests/vectors/golden/gauss_legendre.csv` and the Gauss nodes
  of the committed Kronrod tables. Measured: nodes at most 0.43·EPSILON (f64) and 0.13·EPSILON
  (double-double), weights at most 0.64 and 0.10 of their bounds, over n = 5..128.
* **Fixed Gauss–Legendre rule** (`gauss_legendre_rule`): one application on [a, b], returning a
  `RuleSum` (value, Σ|w f|, evaluations) and no error estimate. Finite intervals use the
  half-length H = b/2 − a/2 and the nearer end as origin; infinite ones the map x = a + (1 − s)/s
  of ADR-0010 (F1), (−∞, ∞) split at 0. Reversed ends give the bitwise negation from the same
  points, equal ends +0, a NaN end or a node not strictly inside NaN, both without evaluating f.
* **Gauss–Kronrod tables** (`KronrodPair`, `KronrodPair::table`): G7K15, G10K21, G15K31, G20K41,
  G25K51 and G30K61, nodes ascending with their complements 1 − |x|, Kronrod and Gauss weights,
  each entry the normalised double word nearest to a 45-digit reference. `src/kronrod_tables.rs`
  is generated from `tests/vectors/golden/gauss_kronrod.csv` by
  `cd tools && uv run python -m vectors_gen rust-kronrod ../tests/vectors/golden/gauss_kronrod.csv --out ../crates/ferro-fidelity-quad/src/kronrod_tables.rs`
  (`--check <file>` compares) and never edited by hand.
* **Adaptive Gauss–Kronrod driver** (`integrate`, `integrate_with_workspace`; NUM-017,
  NUM-019): global bisection of the segment with the largest estimate E = |K − G| + ρ,
  ρ = (m + 2)·EPSILON·hw·Σ|w f| (no QUADPACK scaling), until the Neumaier sum of the estimates is
  at most τ; G7K15 in f64 and G15K31 in double-double by default. Segments are a max-heap (total
  tie-break) in a caller-supplied slice of `Segment`s, or in an internal stack array of 256
  (`integrate`); each is stored as offsets from the end of the interval it is nearer to, so a
  point closure sees the distance to a singular end to full relative precision. Infinite ends by
  x = a + (1 − s)/s with x − a = (1 − s)/s formed from the distance 1 − s. The default budget is
  the guaranteed bound m(2C − 1) (saturated in `u32`), so with the defaults a run ends by
  convergence, capacity (`CapacityExhausted`), resolution (`IntervalResolution`, a half-width of
  2¹²·EPSILON·|x| for plain closures) or rounding (`RoundoffLimited`); NaN or ±∞ from f stops it
  at once. Every GK, GKPLAIN and GK256 row of `tests/vectors/quadrature.toml` passes in f64 and
  double-double (largest |Î − I|/τ 0.16 on the converging runs); the evaluation counts match the
  calibration model `tools/quad_calibration.py` on every registered run (the model's heap tie-break
  was aligned with ADR-0010 on 2026-12-06).
  `gauss_kronrod_rule` is one application of a pair, returning K (as a `RuleSum`) and G.

```rust
use ferro_fidelity_quad::{DoubleDouble, Options, Point, Real, Segment, WithDistances};
use ferro_fidelity_quad::integrate_with_workspace;

// ∫_1^3 dx/√((x − 1)(3 − x)) = π in double-double, with the distances to the ends.
let mut ws = vec![Segment::<DoubleDouble>::EMPTY; 1024];
let o = Options::with_tol(DoubleDouble::ZERO, DoubleDouble::from_f64(1e-28));
let f = WithDistances(|p: &Point<DoubleDouble>| Real::recip(Real::sqrt(p.to_a * p.to_b)));
let r = integrate_with_workspace(f, DoubleDouble::ONE, DoubleDouble::from_f64(3.0), &o, &mut ws);
assert!(r.converged());
```

* **Tanh–sinh** (`tanh_sinh`; NUM-018, NUM-019): x = tanh((π/2) sinh t) at t = k·2⁻ᵐ, level 0
  all integers k and level m > 0 the odd k only, so the levels nest; each node from two `exp`
  calls with the complement 1 − |x| = 2q/(1 + q), q = exp(−π sinh|t|), never 1 − x by
  subtraction; nodes used while q ≥ EPSILON² (`tanh_sinh_node_count`: 1959 per piece at level 8
  in f64, 9257 at level 10 in double-double); Neumaier sums in the order center, upper side
  outwards, lower side outwards; the conservative estimate E_m = |S_m − S_(m−1)| + the outermost
  terms + 64·EPSILON·h·hw·Σ|terms|, convergence from level 3. With a plain closure a node whose
  abscissa equals an end (the backend's a + d or b − d, double-word in double-double) ends the
  sweep on that side, and a run that then fails reports `IntervalResolution` when the cut sides'
  outermost terms exceed τ. The default budget is the node count of the maximum level per
  piece, so the defaults end a run by convergence, the level limit or resolution. Every TS and
  TSPLAIN row of `tests/vectors/quadrature.toml` passes in f64 and double-double (largest
  |Î − I|/τ below 10⁻³ on the converging runs, every registered estimate at least 47 times the
  error), with the calibration model's evaluations, level and termination on every run.

```rust
use ferro_fidelity_quad::{DoubleDouble, Options, Point, Real, WithDistances, tanh_sinh};

// ∫_1^3 dx/√((x − 1)(3 − x)) = π in double-double, 145 evaluations.
let o = Options::with_tol(DoubleDouble::ZERO, DoubleDouble::from_f64(1e-28));
let f = WithDistances(|p: &Point<DoubleDouble>| Real::recip(Real::sqrt(p.to_a * p.to_b)));
let r = tanh_sinh(f, DoubleDouble::ONE, DoubleDouble::from_f64(3.0), &o);
assert!(r.converged());
```

* **Types** (API-004, NUM-019): `QuadResult` (value, error estimate, tolerance in force,
  evaluations, budget, subintervals, level, last abscissa, termination) with the
  `#[non_exhaustive]` `Termination` of nine reasons; `Options` (tolerance, Kronrod pair, budget,
  maximum level); `Tolerance` with τ = abs′ + rel′·|Î|, abs′ = max(abs, 2⁻¹⁰²²),
  rel′ = max(rel, 4·EPSILON), NaN and negative values raised to the floors and +∞ lowered to
  `f64::MAX`.
* **Closures**: a plain `FnMut(T) -> T`, or a point closure `WithDistances(|p: &Point<T>| …)`
  receiving x with its distances to both ends computed without cancellation, for integrands
  singular at a non-zero end.

`no_std` without `alloc`, features `std` (default) and `libm` forwarded to `ferro-fidelity-real`,
neither changing a result; builds for wasm32 (DEP-010). Tests: `tests/` (rows of
`tests/vectors/quadrature.toml`, the golden tables, the source scan of NUM-006/NUM-020).

**Determinism** (NUM-020): the same inputs and a deterministic f give the same evaluation points
and result bits on every target. The digest test `tests/reproducibility_digest.rs` (digest set
QUAD, ROADMAP sub-step 6.6) runs the Gauss–Legendre nodes and fixed rule, every Gauss–Kronrod
pair, `integrate`, `integrate_with_workspace` and `tanh_sinh` (plain and point closures) on every
case of the GK and TS rows and on behaviour cases (rays, reversed, equal and NaN ends, NaN and +∞
from f, default options, budgets, a small workspace, a low maximum level; all nine termination
reasons), hashes every evaluation point (with both distances for a point closure) and every result
field with SHA-256, and compares with the regression pins QUAD-F64-REPRO-DIGEST and
QUAD-DD-REPRO-DIGEST of `tests/vectors/reproducibility-digest.toml`; CI runs it on x86_64 with both
feature sets and in the `digest (aarch64)` job. Its inputs avoid the open double-double defects
(division by +0 and overflow near ±MAX, #26; sin and cos of large arguments, #28), so that their
fixes do not move the frozen set.
