<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity-lsq

Dense least squares, Cholesky and a small symmetric eigen-solver over the `Real` trait, in `f64`
and double-double (layer L2 of ferro-fidelity; [ADR-0011](../../docs/adr/0011-least-squares.md)).
Not published yet (pre-0.1).

**Contents** (ROADMAP sub-steps 7.3 to 7.6): the least-squares solver (Householder QR with column
pivoting on the equilibrated design, diagonal weights with row sorting, rank, status, residuals and
condition estimate; 7.4), the unscaled covariance and the whitening by a full observation
covariance (7.5), Cholesky factorization, its solve and the Hager–Higham condition estimate (7.3),
and the symmetric eigen-solver `symmetric_eigen` (cyclic Jacobi with Demmel & Veselić's relative
stopping test, n ≤ 64, eigenvalues ascending and optional eigenvectors; 7.6, NUM-025).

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

* **Least squares** (`solve_least_squares`, NUM-021, NUM-022): `min ‖W^(1/2)(b − Ax)‖₂` by
  Householder QR with column pivoting (column norms recomputed at every step by a two-pass scaled
  sum, lowest index on ties) on the design with each column scaled exactly by a power of two to a
  computed norm in `[3/4, 3/2)`; diagonal weights as row scaling by `√w_i`, the rows of positive
  weight sorted by decreasing `∞`-norm, rows of weight 0 left out of the fit and reported as
  prediction residuals; the rank test `|r_kk| > τ_r·|r_11|` (default `max(m_used, n)·EPSILON`),
  the basic solution when rank-deficient, the raw residuals `b − Ax̂` from the original data,
  `rss`, `dof` and `κ̂₁(R_s)`; `FullRank`, `IllConditioned` (`κ̂₁·ε_T ≥ 1/2`, `ε_T = √n·γ_(N_T)`,
  `N_T = n(5m + 32) + 2`) or `RankDeficient`. Stated bound (ADR-0011 Appendix A, Theorem A7,
  proved): the computed scaled solution solves exactly a problem perturbed by at most `γ_(N_T)` in
  each column and in `b`; forward and residual errors by Wedin's theorem (Higham 2002, Thm 20.1,
  cited). Workspace `m·n + 2m + 4n` reals and `m + n` indices (`lsq_workspace_len`).
* **Cholesky** (`cholesky`, NUM-024): unpivoted `A = RᵀR` in place on the upper triangle of a
  column-major slice (the strict lower triangle is neither read nor written), column by column,
  every inner product in increasing index, stopping at the first pivot `d_j` that is not positive
  with its column and value (`NotPositiveDefinite`, also for a non-finite pivot). Reports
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

**Measured** on the pre-registered least-squares rows of `tests/vectors/least-squares.toml` (the
WELL, GRADED, NEARRANK, RANKDEF, KAHAN, TRENDHARM and NIST runs, 61 in f64 and 79 in double-double,
22 of them on the regenerated full tables; `tests/num021_num022_least_squares.rs`,
`tests/full_tables.rs`, evaluated against the tables' 45-digit references): every status and rank
as registered (the double-double ones were provisional calibrations); largest `-FWD` measure
2.4·10⁻³ of its bound (f64) and 1.0·10⁻³ (double-double), `-RES` 2.6·10⁻³ and 4.3·10⁻⁴, the
NIST certificate rows (double-double) at most 0.89 of their tolerance, every `-COND` ratio inside
its target, `-BWD` (evaluated by `tools/tests/test_lsq_bwd_export.py`) at most 2.6·10⁻³ of its
bound (f64) and 2.4·10⁻⁴ (double-double), the operation counts at most 0.812 of their bound.

**Measured** on the pre-registered CHOL rows of `tests/vectors/least-squares.toml` (63 runs in f64
and double-double; `tests/num024_cholesky.rs`, evaluated exactly): every status and breakdown
column as registered; largest `-CHOL-BWD` measure 0.151 of its bound (f64) and 0.021
(double-double), `-CHOL-SOLVE` 0.091 and 0.0060, every `-COND` ratio inside its target.

`no_std` without `alloc`, with the `std` and `libm` features of `ferro-fidelity-real` (neither
changes a result), building for wasm32 (DEP-011).
