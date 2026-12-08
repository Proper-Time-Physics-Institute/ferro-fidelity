<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-lsq

Dense least squares, Cholesky and a small symmetric eigen-solver over the `Real` trait, in `f64`
and double-double (layer L2 of ferro-fidelity; [ADR-0011](../../docs/adr/0011-least-squares.md)).
Not published yet (pre-0.1).

**Contents** (ROADMAP sub-step 7.3): Cholesky factorization, its solve and the Hager–Higham
condition estimate; the result, status, option and workspace types of the least-squares solver
(7.4) and of the eigen-solver (7.6), which those sub-steps fill in.

```rust
use ferro_fidelity_lsq::{CholeskyStatus, SolveStatus, cholesky, cholesky_solve, cholesky_work_len};

// A = [[4, 2], [2, 5]], column-major; only the upper triangle is read.
let mut a = [4.0, 0.0, 2.0, 5.0];
let mut work = [0.0; 4];
assert_eq!(cholesky_work_len(2), work.len());
let res = cholesky(&mut a, 2, &mut work);
assert_eq!(res.status, CholeskyStatus::Factored);
let mut b = [8.0, 12.0];
assert_eq!(cholesky_solve(&a, 2, &mut b), SolveStatus::Solved);
assert_eq!(b, [1.0, 2.0]);
```

* **Cholesky** (`cholesky`, NUM-024): unpivoted `A = RᵀR` in place on the upper triangle of a
  column-major slice (the strict lower triangle is neither read nor written), column by column,
  every inner product in increasing index, stopping at the first pivot `d_j` that is not positive
  with its column and value (`NotPositiveDefinite`), a non-finite pivot being `Overflow`. Reports
  the smallest ratio `r_jj²/a_jj` and `κ̂₁(A) = ‖A‖₁·est(‖A⁻¹‖₁)`. Stated bounds (Higham 2002,
  Thms 10.3 and 10.7, cited; to be verified against the 2nd edition): `|R̂ᵀR̂ − A| ≤
  γ_(n+1)|R̂ᵀ||R̂|` componentwise, and completion whenever `λ_min(D⁻¹AD⁻¹) > nγ_(n+1)/(1 −
  γ_(n+1))`, `γ_k = ku/(1 − ku)`, `u = 2⁻⁵³` (f64) or `10·2⁻¹⁰⁶` (double-double).
* **Solve** (`cholesky_solve`, NUM-024): `R̂ᵀy = b`, `R̂x = y`, with `|b − Ax̂| ≤
  γ_(3n+1)|R̂ᵀ||R̂||x̂|` componentwise (Higham 2002, Thm 10.4, cited).
* **Condition estimate** (ADR-0011 D1): Hager's 1-norm estimator in Higham's form (Hager 1984;
  Higham 1988), at most 5 iterations plus Higham's alternative vector, with `A⁻¹x` by the two
  triangular substitutions; a lower estimate of `κ₁` in exact arithmetic, not a bound.
* **API** (API-005): generic over `T: Real`, caller slices, a workspace sized by
  `cholesky_work_len` (`2n` reals), a status for every input (`InvalidInput`, `WorkspaceTooSmall`,
  `NonFiniteInput` checked before any work, the slice untouched), no panic, no allocation; no
  `Factored` or `Solved` result carries a non-finite value.

**Measured** on the pre-registered CHOL rows of `tests/vectors/least-squares.toml` (63 runs in f64
and double-double; `tests/num024_cholesky.rs`, evaluated exactly): every status and breakdown
column as registered; largest `-CHOL-BWD` measure 0.151 of its bound (f64) and 0.021
(double-double), `-CHOL-SOLVE` 0.091 and 0.0060, every `-COND` ratio inside its target.

`no_std` without `alloc`, with the `std` and `libm` features of `ferro-fidelity-real` (neither
changes a result), building for wasm32 (DEP-011).
