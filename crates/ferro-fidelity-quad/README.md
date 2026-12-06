<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-quad

Quadrature over the `Real` trait, in `f64` and double-double (layer L2 of ferro-fidelity;
[ADR-0010](../../docs/adr/0010-quadrature.md)). Not published yet (pre-0.1).

**Contents** (ROADMAP sub-step 6.2): the result, option and closure types of every integrator,
Gauss–Legendre nodes and weights computed at run time, the fixed Gauss–Legendre rule, and the
Gauss–Kronrod pairs as committed tables. The globally adaptive Gauss–Kronrod driver (6.3) and
tanh–sinh (6.4) follow.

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
