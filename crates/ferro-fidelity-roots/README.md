<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-roots

Generic root finding over the `Real` trait, in `f64` and double-double (layer L2 of
ferro-fidelity; [ADR-0009](../../docs/adr/0009-root-finding.md)). Not published yet (pre-0.1).

**Contents so far** (ROADMAP sub-step 5.2): the result and option types and **bisection**
(`bisect`). TOMS 748 (Alefeld, Potra & Shi 1995, Algorithm 4.2; the default `find_root`), Brent's
method (Brent 1971) and safeguarded Newton on a bracket follow in later sub-steps.

```rust
use ferro_fidelity_roots::{Options, Termination, bisect};

let r = bisect(|x: f64| x * x - 2.0, 1.0, 2.0, &Options::default());
assert!(r.converged());
assert!(matches!(r.termination, Termination::BracketWidth | Termination::ExactZero));
assert!(r.evaluations <= r.cap);
```

* **Result for every input** (API-003, NUM-014): `RootResult` holds x̂ and f(x̂), the `Bracket`
  reached (ordered, with its end values as evaluated), the evaluations used (ends included), the
  cap in force, the last point evaluated and a `Termination` reason: `BracketWidth`, `Residual`,
  `ExactZero`, `IterationCap`, `InvalidBracket` or `NanEncountered` (`#[non_exhaustive]`; match
  with a wildcard arm). No `Result` error path, no panic, no allocation.
* **Tolerance**: δ(x) = max(abs, 2⁻¹⁰²²) + max(rel, EPSILON)·|x| (EPSILON = 2⁻⁵² for f64,
  2⁻¹⁰⁴ for double-double); a run converges by width when the bracket is at most 2δ(x̂) wide,
  tested as hi/2 − lo/2 ≤ δ(x̂) so that [−MAX, MAX] does not overflow. The residual tolerance
  `f_tol` stops a run only when the caller sets it above 0.
* **Sign test**: NaN first, then an exact zero (either signed zero), then the sign by comparison
  with zero; function values are never multiplied (a product of tiny values underflows).
* **Cap**: the default is the guaranteed bound, N + 4 evaluations for bisection, with
  N = ⌈log₂((b − a)/(2δ_min))⌉ computed from binary exponents (N ≤ 2046 for every finite bracket),
  so reaching it means the bound failed; a caller may set a lower cap, which is reported as
  `IterationCap` with the bracket reached.
* **Error bound**: on `BracketWidth`, |x̂ − x*| ≤ 2δ(x̂) + E_f/|f′(x*)|, where E_f bounds the
  evaluation error of the caller's f near the root. Pre-registered per test problem in
  `tests/vectors/root-finding.toml` (APS 1995 Table I and stress cases), checked against the
  closed-form roots and the mpmath golden table `tests/vectors/golden/aps_roots.csv`.
* **Determinism** (NUM-015): fixed evaluation order and no platform logarithm, so the same inputs
  and a deterministic f give the same evaluation points and result bits on every target.
* `no_std` without `alloc`, features `std` (default) and `libm` as in `ferro-fidelity-real`
  (neither changes a result); builds for wasm32. Its only dependency is `ferro-fidelity-real`
  (DEP-009).

Licence: Apache-2.0.
