<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-roots

Generic root finding over the `Real` trait, in `f64` and double-double (layer L2 of
ferro-fidelity; [ADR-0009](../../docs/adr/0009-root-finding.md)). Not published yet (pre-0.1).

**Contents** (ROADMAP sub-steps 5.2-5.6): the result and option types, **bisection**
(`bisect`), **TOMS 748** (`toms748`, also the default `find_root`): Algorithm 4.2 of Alefeld,
Potra & Shi 1995 with μ = 0.5 and the modified bracket subroutine of its Section 6 (λ = 0.7),
implemented from the paper, and **Brent's method** (`brent`): the procedure `zero` of Brent 1971
(linear and inverse quadratic interpolation, the 3/4 acceptance test and the forced bisection),
implemented from the paper, and **safeguarded Newton on a bracket** (`newton_bracketed`), ADR-0009's
design, for a closure returning `(f(x), f′(x))` and an optional seed.

```rust
use ferro_fidelity_roots::{Options, Termination, bisect, find_root};

let r = find_root(|x: f64| x * x - 2.0, 1.0, 2.0, &Options::default());
assert!(r.converged());
assert!(matches!(r.termination, Termination::BracketWidth | Termination::ExactZero));
assert!(r.evaluations <= r.cap);
let b = bisect(|x: f64| x * x - 2.0, 1.0, 2.0, &Options::default());
assert!(b.converged() && b.evaluations > r.evaluations);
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
* **Cap**: the default is the guaranteed bound, N + 4 evaluations for bisection, 4(N + 2) + 3
  for TOMS 748 (each iteration at least halves the bracket with at most 4 evaluations, APS 1995
  Sections 4-5) and 2(N + 1)² + 2 for Brent (a bisection at least once in every 2 log₂(|b − c|/δ)
  steps, Brent 1971 Section 3; loose, a backstop) and 5(N + 2) + 4 for safeguarded Newton (every
  window of 5 iterations halves the bracket, plus the ends, the seed and 1 of slack), with
  N = ⌈log₂((b − a)/(2δ_min))⌉ computed from binary exponents (N ≤ 2046 for every finite bracket),
  so reaching it means the bound failed; a caller may set a lower cap, which is reported as
  `IterationCap` with the bracket reached.
* **Error bound**: on `BracketWidth`, |x̂ − x*| ≤ 2δ(x̂) + E_f/|f′(x*)|, where E_f bounds the
  evaluation error of the caller's f near the root. Pre-registered per test problem in
  `tests/vectors/root-finding.toml` (APS 1995 Table I and stress cases), checked against the
  closed-form roots and the mpmath golden table `tests/vectors/golden/aps_roots.csv`.
* **TOMS 748 counts**: with the paper's criterion (25) (abs_tol = 1e-15, rel_tol = 2 × 1.9073486328e-16,
  for which δ is the paper's `tole`) the f64 runs on the APS 1995 suite use the published counts of
  its Tables IV-VI or at most one more; the double-double runs at full resolution need at most two
  evaluations more than the published binary64 counts.
* **Brent counts**: Brent's `tol = 2·macheps·|b| + t` is δ(x̂) with rel_tol = 2·macheps and
  abs_tol = t, and its stop |m| ≤ tol is the width test (Brent 1971 Section 6, APS criterion
  (25)). Under the same tolerances the f64 runs use the published counts of the BR column of APS
  1995 Tables IV-VI or fewer (problem 13 stops on the underflow plateau after 18; problem 6
  takes 12 against 13 because of the documented tie rule, which on |f(0)| = |f(1)| keeps the
  lower end as b, while the paper's literal order takes 13); the
  double-double runs at full resolution need at most two evaluations more than those counts.
* **Safeguarded Newton** (NUM-013): after f(a), f(b) and the seed (evaluated only when finite and
  strictly inside), each step is the Newton point from the seed (first step) or the best end,
  accepted only when it is finite and strictly inside the bracket, f and f′ at the base are finite
  with f′ ≠ 0, the step is at most half the step before last (Brent 1971 Section 3's rule) and the
  bracket is at most half as wide as 4 iterations earlier; otherwise a bisection. A step shorter
  than δ is replaced by the closing evaluation at δ from the iterate towards the far end. One call
  of the closure is one evaluation, and every evaluation after the ends and the seed is an
  iteration (closing evaluations included), so in any 5 consecutive iterations either the first 4
  halve the bracket or the 5th is a bisection. A zero, NaN or infinite f′, or one of the wrong
  sign, only turns steps into bisections: the bracket is kept by f's signs alone. On the APS rows
  that name it, the runs are within the error rows in f64 and double-double; from the registered
  seeds the double-double runs take 7 (problem 5, from 0.5) and 11 (problem 4, from 1.25)
  evaluations against the targets 12 and 15.
* **Determinism** (NUM-015): fixed evaluation order and no platform logarithm, so the same inputs
  and a deterministic f give the same evaluation points and result bits on every target. The
  digest test `tests/reproducibility_digest.rs` (digest set ROOTS, ROADMAP sub-step 5.6) runs every
  solver (Newton unseeded and seeded) on the APS and stress cases of
  `tests/vectors/root-finding.toml` and on behaviour cases (even root, exact zero, NaN at an end
  and inside, infinite end, reversed ends, a = b, a caller's cap, a residual tolerance), hashes
  every evaluation point and every result field with SHA-256, and compares with the regression
  pins ROOTS-F64-REPRO-DIGEST and ROOTS-DD-REPRO-DIGEST of
  `tests/vectors/reproducibility-digest.toml`; CI runs it on x86_64 with both feature sets and in
  the `digest (aarch64)` job.
* `no_std` without `alloc`, features `std` (default) and `libm` as in `ferro-fidelity-real`
  (neither changes a result); builds for wasm32. Its only dependency is `ferro-fidelity-real`
  (DEP-009).

Licence: Apache-2.0.
