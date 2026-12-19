---
status: proposed
date: 2026-12-06
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Dense least squares, Cholesky and a small symmetric eigen-solver

## Context and Problem Statement
ROADMAP step 7 (package D of FerroAstro's solvers scoping proposal, split as decided in the design
review of 2026-11-23) is "weighted least squares, full covariance, condition estimate,
rank-deficiency reporting, Cholesky, a small symmetric eigen-solver; generic over `Real`. The
Park-2017 estimator stays in FerroAstro." ADR-0001 pre-places the crate name `ferro-fidelity-lsq`
in L2 ("weighted least squares, covariance and small dense linear algebra") and requires an ADR, a
requirement and a pre-registered vector file before the crate exists. It needs only
`ferro-fidelity-real` (step 1).

**Consumer requirement.** FerroAstro filed **issue #32** (`consumer:ferroastro`, `layer:L2`), in mathematical
terms: overdetermined dense linear
least squares min ‖W^(1/2)(b − Ax)‖₂ in f64 and double-double, with the parameter covariance, the
residuals, the numerical rank and a condition estimate reported with every solution. The sizes are
small in n and moderate in m: trend-plus-harmonics designs (columns 1, t, t², sin νᵢt, cos νᵢt)
with m ≈ 80 to 8300 rows today (about 12 500 at most) and n ≤ 31, refitted with blocks of rows
deleted (4 to 20 times) or about 60 times in a one-parameter scan; straight lines (n = 2, m from 7
to 10⁴). Some harmonic pairs are nearly collinear, so a design may be ill-conditioned while of full
rank. A fitted slope must be reproducible to about 10⁻¹¹ relative in f64; double-double is wanted
for reference fits at 25-30 digits. Outputs consumed: coefficients, the full covariance (today one
diagonal entry times rss/(m − n)), residuals and their sum of squares, degrees of freedom, rank
with the columns set aside, a condition estimate and a reason whenever the solution is not
full-rank and well-conditioned. Also: diagonal weights spanning many orders of magnitude; a full
observation covariance V for small m (whitening by its Cholesky factor); Cholesky with a failure
report; a symmetric eigen-solver of order up to a few dozen, relatively accurate for positive
definite matrices; caller-provided storage; stated backward-error bounds and pre-registered rows on
a published suite. Today FerroAstro solves these problems with its own unpivoted Householder QR
with column equilibration and rejects a design whose relative pivot after equilibration is below
10⁻¹²; that behaviour is to be preserved or improved, never hidden. The requirements NUM-021 to
NUM-026, API-005 and DEP-011 cite issue #32.

This ADR decides the scope, the algorithms (least squares, weights and whitening, rank, condition
estimate, covariance, Cholesky, the eigen-solver), the storage without allocation, the result types
and their statuses, the stated error bounds with their constants in f64 and double-double, the test
oracle and the test families, the ROADMAP sub-steps and the requirements. It writes no code and
**registers no vector values**: unlike ADR-0010, the vector file is produced by the generator of
sub-step 7.1 and committed in sub-step 7.2, before any implementation (TST-002). This ADR names the
rows, their quantities, their bound formulas and their targets.

## Decision Drivers
* **Backward stability with a stated bound.** Each algorithm comes with a theorem from the
  literature that bounds its backward error, quoted with its constant; forward errors are then
  bounded through a stated perturbation theorem and the problem's condition number. Where the
  literature leaves a constant unspecified, this ADR derives one (the least-squares constant,
  Appendix A) or labels the constant it chooses an engineering target.
* Never silent: rank deficiency, ill-conditioning, a breakdown of Cholesky, an eigen-solver that
  did not meet its stopping test and non-finite or invalid inputs are statuses of the result, never
  a panic and never a result that looks normal (as ADR-0009 and ADR-0010).
* Generic over `Real` (ADR-0002): one implementation for f64, double-double and f128.
* L2 rules (ADR-0001): `no_std` without `alloc`, wasm32, depends only on L0-L2.
* Determinism (NUM-006): same inputs, same pinned commit, same result bits on every target.
* Clean room (ADR-0004, AGENTS.md rule 7): algorithms from papers and books; no LAPACK, LINPACK,
  EISPACK, GSL or Numerical Recipes source, and no source of a Rust linear-algebra crate, was read
  (see More Information).

## Considered Options

### A. Least-squares method
* **A1. Householder QR with column pivoting (Businger & Golub 1965) on the column-equilibrated
  design, column norms recomputed at every step.**
* A2. Normal equations AᵀWAx = AᵀWb solved by Cholesky.
* A3. Householder QR without pivoting (FerroAstro's present method), rank tested on |r_kk|.
* A4. Singular value decomposition (Golub & Reinsch 1970) or one-sided Jacobi.
* A5. Modified Gram–Schmidt.

### B. Weights
* **B1. Diagonal weights by row scaling with √wᵢ and rows sorted by decreasing ∞-norm before the
  QR (Powell & Reid 1969; Cox & Higham 1998); a full observation covariance V by whitening with its
  Cholesky factor, V = R_VᵀR_V, solving R_Vᵀ[Ã, b̃] = [A, b].**
* B2. Diagonal weights by row scaling without sorting.
* B3. Full covariance by Paige's generalized least squares (Paige 1979), avoiding R_V⁻¹.

### C. Rank determination
* **C1. Numerical rank k = the number of leading pivots with |r_jj| > τ_r·|r_11| on the
  equilibrated design, τ_r = max(m, n)·EPSILON by default (caller-settable); factorization stops at
  the first pivot that fails; the basic solution with the set-aside columns at zero.**
* C2. A fixed relative pivot threshold (FerroAstro's 10⁻¹²).
* C3. A rank-revealing refinement (strong RRQR, or the SVD of R) before deciding the rank.

### D. Condition estimate
* **D1. Hager's 1-norm estimator in Higham's form (Hager 1984; Higham 1988, at most 5 iterations,
  plus Higham's alternative vector) applied to R_s⁻¹ through triangular solves, giving
  κ̂₁ = ‖R_s‖₁·est(‖R_s⁻¹‖₁), a lower estimate of κ₁(R_s).**
* D2. κ₁(R_s) computed from the explicit inverse R_s⁻¹.
* D3. The ratio |r_11|/|r_kk| of the pivots.

### E. Covariance
* **E1. The unscaled covariance C = (AᵀWA)⁻¹ = P D (R_sᵀR_s)⁻¹ D Pᵀ formed from R_s⁻¹ (triangular
  inversion, then R_s⁻¹R_s⁻ᵀ), written into a caller slice, with the residual variance
  s² = rss/(m_used − k) reported separately; the caller chooses C or s²C.**
* E2. Only the diagonal of C (FerroAstro's present output).
* E3. C always scaled by s².

### F. Cholesky
* **F1. Unpivoted Cholesky A = RᵀR in place on the upper triangle, column by column (the inner
  products in a fixed order), stopping at the first pivot that is not positive and finite and
  reporting its column and value; a solve by two triangular substitutions; a condition estimate by
  D1.**
* F2. Cholesky with diagonal pivoting (positive semidefinite matrices).
* F3. LDLᵀ without square roots.

### G. Symmetric eigen-solver
* **G1. Cyclic two-sided Jacobi by rows with Rutishauser's rotation and Demmel & Veselić's relative
  stopping test |h_ij| ≤ tol·√|h_ii|·√|h_jj|, for n ≤ 64, eigenvectors accumulated optionally,
  eigenvalues sorted ascending.**
* G2. Householder tridiagonalization followed by implicit QL/QR.
* G3. One-sided Jacobi on a Cholesky factor (positive definite only).

### H. Storage and API error path
* **H1. Column-major caller slices for every matrix, a caller workspace of real numbers and of
  indices sized by public functions; results are `#[must_use]` structs with a `#[non_exhaustive]`
  status enum, for every input, without `Result` and without panic (as ADR-0009 D1 and ADR-0010
  H1).**
* H2. Const-generic fixed-size matrices on the stack.
* H3. An `alloc` feature returning owned matrices.

## Decision Outcome
Chosen: **A1, B1, C1, D1, E1, F1, G1, H1**, as follows.

### Scope
In scope, for a real m×n design A (any m ≥ 1, n ≥ 1), data b and optional weights: the weighted
linear least-squares solution with column pivoting, its numerical rank, the basic solution when
rank-deficient, a condition estimate, the residuals (b − Ax̂ from the original data), the residual
sum of squares, the degrees of freedom and the unscaled parameter covariance; generalized least
squares with a full symmetric positive definite m×m observation covariance by whitening; Cholesky
factorization, solve and condition estimate of a symmetric positive definite n×n matrix; and the
eigenvalues and optionally eigenvectors of a symmetric matrix of order n ≤ 64. In f64 and
double-double with stated bounds; f128 builds, without stated bounds (as ADR-0010).

Out of scope: nonlinear least squares (Gauss–Newton, Levenberg–Marquardt); sparse problems; large
dense problems (no blocking, no cache tiling, no parallelism: the work is O(mn²) and is meant for
n up to a few dozen and m up to about 10⁵); the minimum-norm solution of a rank-deficient problem
(a complete orthogonal decomposition; a later ADR may add it); updating and downdating a
factorization when rows are added or deleted (a refit is a new solve); constrained and total least
squares; iterative refinement (a caller who needs more digits runs the double-double backend);
Paige's method for an ill-conditioned V (B3, a later ADR); the SVD; nonsymmetric and generalized
eigenproblems; and anything astrodynamical: the Park-2017 estimator itself (its frame, passages,
frequencies, jack-knife and reports) stays in FerroAstro (ADR-0001, AGENTS.md rule 8).

### Crate
`ferro-fidelity-lsq`, layer L2, `no_std` without `alloc`, the same `std`/`libm` features as
`ferro-fidelity-real`, building for wasm32 in both feature sets (DEP-011). Its only run-time
dependency is `ferro-fidelity-real`.

### Arithmetic model and the constants γ_k
**Verification of citations.** Higham 2002 was not opened while drafting: every theorem, lemma,
section and equation number quoted from it in this ADR, and the constant quoted with it, is **to be
verified against the 2nd edition** before acceptance (Confirmation). Where a reviewer could not
confirm a citation, it is marked so again in place. The backward error of the least-squares
algorithm (Householder QR, back substitution) does **not** rest on those numbers: Appendix A
derives it from the model below, line by line, and the Higham numbers next to it are pointers only.

All bounds use the standard model of Higham 2002, §2.2: fl(x op y) = (x op y)(1 + δ), |δ| ≤ u, for
op ∈ {+, −, ×, ÷} and √, with no underflow or overflow, and

  γ_k = k·u / (1 − k·u), defined for k·u < 1 (Higham 2002, eq. (3.8) and Lemma 3.1).

* **f64:** u = 2⁻⁵³ (= EPSILON/2), so γ_k = k·2⁻⁵³ / (1 − k·2⁻⁵³).
* **Double-double:** the backend is not correctly rounded, but each basic operation has a proved
  relative error bound in units of 2⁻¹⁰⁶ (already registered in `tests/vectors/real-backends.toml`):
  3 (add, sub; Joldes, Muller & Popescu 2017, Thm 3.1), 5 (mul, Thm 5.4), 9.8 (div, Thm 7.2) and
  3.125 (sqrt; Lefèvre et al. 2023, Thm 3.6). The standard model therefore holds with
  **u = 10·2⁻¹⁰⁶** (= 2.5·EPSILON for EPSILON = 2⁻¹⁰⁴), and γ_k = 10k·2⁻¹⁰⁶ / (1 − 10k·2⁻¹⁰⁶).
  The bound is conservative for algorithms dominated by additions and multiplications. `mul_add`
  is not used by these algorithms (its bound, 8·2⁻¹⁰⁶(|ab| + |c|), would also fit the inner-product
  analysis).
* `hypot` is **not** in the standard model: the f64 `hypot` is the pinned `libm` crate's, with an
  engineering bound of 2 ulp (REAL-F64-HYPOT-ULP, not proved), and the double-double `hypot` has a
  derived bound of 8·2⁻¹⁰⁶ (REAL-DD-HYPOT-REL-ERR). None of the algorithms below uses `hypot`, so
  that every operation they perform is a basic operation or a square root covered by u. Negation,
  |x|, comparisons, the sign test and multiplication by a power of two are exact in both backends
  (within the domain below).
* Higham writes γ̃_k = c·k·u / (1 − c·k·u) for "a small integer constant c whose exact value is
  unimportant" (§3.4). This ADR uses **no** γ̃: for the least-squares algorithm exactly as specified
  below, Appendix A derives (maintainer decision DP-2, Q2b) that the computed solution is the exact
  solution of a problem perturbed by at most γ_(N_T) per column, with
  **N_T = n(5m + 32) + 2**, i.e. Higham's γ̃_mn with c = 5 + (32n + 2)/(mn) (at most 6.1 for
  m ≥ 32). N_T also fixes the `FullRank`/`IllConditioned` boundary through ε_T = √n·γ_(N_T).
* Domain of the stated bounds: no underflow or overflow in the computation (assumption (N) of
  Appendix A). The double-double
  backend loses relative accuracy where the low word becomes subnormal (below about 2⁻⁹⁶⁹), so its
  bounds are stated for data whose nonzero entries, after the power-of-two scalings below, lie in
  [2⁻⁴⁰⁰, 2⁴⁰⁰]; the tests use [2⁻⁶⁰, 2⁶⁰], as the backend's own property tests.

For scale: m = 512, n = 31 gives N_T = 80 354, γ_(N_T) ≈ 8.9·10⁻¹² and ε_T ≈ 5.0·10⁻¹¹ (f64),
9.9·10⁻²⁷ and 5.5·10⁻²⁶ (double-double).

### Least squares (A1; NUM-021)
**Equilibration.** Column j of A (after the row weights) is multiplied by d_j = 2^(−e_j), where e_j
is decided on the **computed** norm σ̂_j (the two-pass scaled sum of step (1) below): with
σ̂_j = f·2^p, f ∈ [1/2, 1) its floating-point significand and exponent, e_j = p if f ≥ 3/4 and
e_j = p − 1 otherwise, so the scaled columns have norms σ̂_j·d_j in [3/4, 3/2). *Corrected
2026-12-07 after the ROADMAP 7.1 generator:* the draft rule "the power of two nearest to 1/‖a_j‖₂,
rounded down in the exponent on a tie" puts its boundaries at 2^(k+1/2), where common exact norms
lie (a column of ones of m = 2·4^k rows): the column of ones of the m = 512 TRENDHARM design has
norm √512 = 2^4.5, its rounded norms fall on either side, and the f64 model chose e = 5 where the
double-double model chose e = 4. A boundary at a power of two (scaled norms in [1/2, 1)) was tried
and rejected: unit-norm columns, as in Kahan's matrix or any normalised data, then straddle it
(norm 1 against 1 − ε), which halves some columns and not others and changed KAHAN's pivot order.
The boundary (3/2)·2^k is the cheapest that avoids both: it is dyadic, so the decision is an
exponent extraction and one exact comparison of the significand with 3/4, with no rounded operation
and no rounded constant such as √2; it is far from 1 and from √2 (normalised columns, columns of
ones of m = 2·4^k rows); and the exact norms that lie on it ((3/2)·2^k, for example a column of ones
of m = 9·4^j rows) are computed exactly by the two-pass sum when M divides the entries into dyadic
quotients, so every backend agrees there. The oracle decides e_j exactly from ‖a_j‖₂², and the
generator's model check fails if the f64 or the double-double model's exponent differs from the
oracle's on any registered row. A power-of-two scaling is exact (no rounding and no change of significand), so
the computed factorization of A_s = A D is the computed factorization of A with every column scaled
exactly, and the bounds below are stated for A_s and the scaled unknowns D⁻¹x. By van der Sluis
(1969; Higham 2002, Thm 7.5), exactly equal column norms would put κ₂(A_s) within a factor √n of the
smallest condition number over all column scalings; with norms in [3/4, 3/2), whose ratio is below 2,
the factor is **2√n**, and the scaling makes the rank test scale-invariant. A
zero column is not scaled (d_j = 1) and is set aside by the rank test.

**Factorization.** For k = 1, 2, …: (1) recompute the 2-norms of the remaining columns k..n over
rows k..m (a two-pass scaled sum of squares: the largest |entry| first, then the sum of squares of
the entries divided by it, in row order, so it can neither overflow nor underflow for the domain
above); (2) choose the column with the largest norm, the lowest index on ties, and swap it to
position k (Businger & Golub 1965); (3) rank test (C1, below); (4) form the Householder reflector
I − βvvᵀ of the pivot column x (rows k..m, length L = m − k + 1) with the sign that avoids
cancellation (Higham 2002, §19.1; Golub & Van Loan 2013, Alg. 5.1.1), **exactly as follows**:
σ̂ is the norm of x already computed in step (1) (not recomputed); v_1 = fl(x_1 + sign(x_1)·σ̂)
(sign(0) = +1), v_i = x_i for i ≥ 2 (copied, not rounded); β = fl(1/fl(σ̂·|v_1|)), which is 2/vᵀv
in exact arithmetic (vᵀv = 2σ|v_1|); for every other remaining column y and for b,
s = fl(vᵀy) (increasing row index), t = fl(β·s), y_i ← fl(y_i − fl(t·v_i)); the pivot column itself
is not transformed but set to r_kk = −sign(x_1)·σ̂ and exact zeros below.
Norms are recomputed rather than downdated: downdating saves O(mn²/2) operations but its
cancellation is a documented source of wrong rank decisions (Drmač & Bujanović 2008); recomputation
also keeps the pivot order a function of computed values only. Then x̂_s = R_s⁻¹(Qᵀb)₁..k by back
substitution (row i: s = c_i, then s ← fl(s − fl(r_ij·x_j)) for j = i + 1, …, k, then
x_i = fl(s/r_ii)), x̂ = P D x̂_s, and the residuals r̂ = b − Ax̂ are recomputed from the **original** A and
b (not from the transformed b), so they are the residuals of the returned x̂; rss = ‖r̂‖₂² (weighted
in the whitened norm when weights are given).

**Stated bounds.**
* **Backward error (derived in Appendix A, Theorem A7; the analogue of Higham 2002, Thm 20.3 with
  Thm 19.4 and Lemma 19.3, with an explicit constant; column permutations, row sorting and
  power-of-two scalings are exact):** let m be the number of rows in the factorization (rows of
  positive weight). If N_T·u < 1 and nothing underflows or overflows, the computed x̂_s is an exact
  least-squares solution of min ‖(A_s + ΔA)y − (b + Δb)‖₂ (over the accepted columns) with

    ‖Δa_j‖₂ ≤ γ_(N_T)‖a_j‖₂ for every column j,  ‖Δb‖₂ ≤ γ_(N_T)‖b‖₂,  **N_T = n(5m + 32) + 2**,

  where A_s, b are the exactly weighted, equilibrated data (the +2 covers the rounding of the
  weights). Per reflector application the error is at most γ_(5L+31) (Lemma A4), so to first order
  ‖Δa_j‖₂/‖a_j‖₂ ≤ N_T·u ≈ 5mn·u. Normwise, ‖ΔA‖₂ ≤ ‖ΔA‖_F ≤ γ_(N_T)‖A_s‖_F ≤ √n·γ_(N_T)‖A_s‖₂.
  Define **ε_T = √n·γ_(N_T)**. This is a proved bound, rigorous (not first order).
  **When the condition fails:** the solver evaluates N_T·u; if N_T·u > 1/2 it sets ε_T = +∞, so a
  full-rank solve is `IllConditioned`, never `FullRank`. At the consumer's sizes the condition holds
  with a wide margin: m = 12 500, n = 31 gives N_T = 1 938 494, N_T·u = 2.2·10⁻¹⁰ (f64) and
  2.4·10⁻²⁵ (double-double); it would fail in f64 only for mn above about 9·10¹⁴. ε_T at
  FerroAstro's sizes (n = 31):

  | m | N_T | ε_T f64 | ε_T double-double | 1/(2ε_T) f64 |
  |---|---|---|---|---|
  | 8 300 | 1 287 494 | 8.0·10⁻¹⁰ | 8.8·10⁻²⁵ | 6.3·10⁸ |
  | 12 500 | 1 938 494 | 1.2·10⁻⁹ | 1.3·10⁻²⁴ | 4.2·10⁸ |

* **Forward error (Wedin; Higham 2002, Thm 20.1):** if A_s has full rank and κ₂(A_s)·ε < 1, a
  perturbation with ‖ΔA‖₂ ≤ ε‖A_s‖₂, ‖Δb‖₂ ≤ ε‖b‖₂ changes the solution and residual by

    ‖y − x_s‖₂/‖x_s‖₂ ≤ κ₂ε/(1 − κ₂ε) · (2 + (κ₂ + 1)·‖r‖₂/(‖A_s‖₂‖x_s‖₂)),
    ‖s − r‖₂/‖b‖₂ ≤ (1 + 2κ₂)·ε,   with κ₂ = κ₂(A_s).

  With ε = ε_T this is **W_x** (the unit of the forward-error rows) and **W_r** (the first term of
  the residual unit U_r below). The κ₂² term
  multiplies the relative residual: on a consistent problem (r = 0) the error is O(κ₂u), otherwise
  O(κ₂²u·‖r‖/(‖A‖‖x‖)); this is a property of the problem, not of the method. The theorem is
  quoted, not re-derived in this ADR; as quoted it is a rigorous (not first-order) perturbation
  bound, and its statement is among the Higham citations to be verified. With Theorem A7 supplying
  ε = ε_T rigorously, W_x is a proved bound resting on that one cited theorem.
* **Residual of the returned solution (derived here).** Let y = x̂_s be the exact solution of the
  perturbed problem, s = (b + Δb) − (A_s + ΔA)y its residual and r = b − A_s x_s the exact one. The
  residual of the returned x̂ in exact arithmetic is b − A_s y = s − Δb + ΔA·y, so
  r(x̂) − r = (s − r) − Δb + ΔA·y and ‖r(x̂) − r‖₂ ≤ (1 + 2κ₂)ε_T‖b‖₂ + ε_T‖b‖₂ + ε_T‖A_s‖₂‖x̂_s‖₂.
  Forming b − Ax̂ in floating point (s = b_i, then s ← fl(s − fl(a_ij·x̂_j)), j increasing) adds at
  most γ_(n+1)(|b| + |A||x̂|) componentwise (Lemma A2's counting: b_i carries n roundings, each
  product at most n + 1), and ‖ |A_s||x̂_s| ‖₂ ≤ ‖A_s‖_F‖x̂_s‖₂ ≤ √n‖A_s‖₂‖x̂_s‖₂ (A x̂ = A_s x̂_s
  exactly, D being powers of two). Hence the unit of the residual rows (rigorous, given Theorem A7
  and the cited Wedin bound on ‖s − r‖₂),

    **U_r = (2 + 2κ₂)·ε_T‖b‖₂ + ε_T‖A_s‖₂‖x̂_s‖₂ + γ_(n+1)(‖b‖₂ + √n‖A_s‖₂‖x̂_s‖₂)**,

  on ‖r̂ − r‖₂ (absolute; in the weighted or whitened norm when the problem is). The ‖A_s‖‖x̂_s‖
  terms dominate when ‖A_s‖₂‖x_s‖₂ ≫ ‖b‖₂, as for Filip (7.6·10⁷ against 7.7).

**Why A1 over A2.** The normal equations square the condition number: their computed solution
satisfies a bound of order κ₂(A)²u even when r = 0 (Higham 2002, §20.4), and forming AᵀA can lose
the information in A outright once κ₂(A) ≥ u^(−1/2) (about 10⁸ in f64), which the nearly collinear
harmonic pairs of the consumer can reach. QR costs about twice as much (2mn² − 2n³/3 against
mn² + n³/3 operations) at the consumer's sizes, which is well under a millisecond per fit.
**Over A3:** without pivoting the rank test on |r_kk| can miss a dependency that pivoting
exposes, and the solution's set-aside columns are not the smallest ones; with pivoting |r_kk| is
non-increasing. **Over A4:** the SVD is the reliable rank revealer but needs an iterative
bidiagonal SVD (more code, a convergence cap and its own bounds) for a need that A1 meets; one-sided
Jacobi on R (Demmel & Veselić 1992, Section 4) is a natural later addition with G1's machinery.
**Over A5:** MGS is backward stable for least squares only in a subtler sense (Higham 2002, §20.3)
and its R is equivalent to Householder's; no gain.

### Weights and whitening (B1; NUM-021)
**Diagonal weights** w_i ≥ 0 are inverse variances: row i of [A, b] is multiplied by √w_i
(one sqrt and one product per entry, a relative row perturbation of at most γ_2, absorbed in the
row's data error); a row with w_i = 0 is excluded from the fit and counted out of m_used; a negative
weight is `InvalidInput`, and a NaN or infinite weight is `NonFiniteInput`, like every other
non-finite input. **Residual convention:** the raw residual b_i − (Ax̂)_i is reported for **every**
row, including the rows with w_i = 0, which are therefore prediction residuals of rows left out of
the fit (what a delete-one-block jack-knife needs); rss, the degrees of freedom and s² use only the
rows with w_i > 0, weighted. Before the QR, the rows are sorted by decreasing ∞-norm of the
weighted row (a stable sort on the computed norms with the original index as tie-break, into the
index workspace). *Made precise 2026-12-07 after the ROADMAP 7.1 generator (as its model does):* the
sort is done only with diagonal weights (`Weights::Diagonal`), never without weights or with a full
V; it covers the rows of positive weight; its key for row i is max_j |fl(fl(√w_i)·a_ij)| over the
design row only (the weighted data b_i is not part of the key), from the computed weighted entries,
with no further rounding (|x| and comparisons are exact); decreasing key, ties by increasing
original row index. **Why sorting (B1 over B2):** with weights spanning many orders of magnitude,
column-pivoted Householder QR is row-wise backward stable when the rows are sorted by decreasing
norm (or pivoted), and can be unstable otherwise (Powell & Reid 1969; Cox & Higham 1998, cited
through Higham 2002, §19.4; the section number could not be confirmed by the referee and is **to be
verified against the 2nd edition**, as are the claims attributed to these two papers, which were not
opened). Their row-wise bound involves a growth factor that is exponential in
n in the worst case and small in practice; this ADR therefore registers no row-wise unit. The
stiff-weight rows of GRADED use the same normwise units (ε_T, W_x, U_r) as every other row, and,
with the condition of the `-FWD` and `-RES` rows (κ₂(A_s)·ε_T < 1 with the oracle's κ₂; Evidence),
those are proved for either row order: the columnwise analysis of Appendix A does not depend on the
order of the rows. A stiff-weight row whose κ₂ε_T ≥ 1 registers its status and rank only. What sorting buys (row-wise accuracy of the lightly weighted rows) is observed in
those rows, not claimed.

**Full observation covariance** V (m×m, symmetric positive definite; the upper triangle is read):
V = R_VᵀR_V by F1, then R_Vᵀ[Ã, b̃] = [A, b] by forward substitution, then A1 on [Ã, b̃]. The
residuals are reported both whitened (r̃ = b̃ − Ãx̂, whose ‖r̃‖₂² is the χ² of the fit) and raw
(b − Ax̂, from the original data). Overflow in the whitening (R_V⁻ᵀ applied to A or b) is detected
by the finiteness checks below and reported as `Overflow`. Cost m³/3 + m²n + O(m²) operations and m² storage, so it is for
small m (hundreds); a caller with a banded or block-diagonal V should whiten itself.
*Clarified 2026-12-08 (ROADMAP 7.5, at the referee's review of PR #48):* the implementation forms the whitened residual r̃ = b̃ − Ãx̂ by repeating the same forward substitutions for b̃ and each column of Ã (bit-identical values), at a cost of +m²n, so the whitening costs m³/3 + 2m²n + O(m²). This is a choice, not a necessity: R_V uses only the upper triangle of its m² storage, so the strict lower triangle could hold Ã when n ≤ (m − 1)/2 (every registered GLS run, m = 64, n = 4); recomputing keeps one code path for every shape and `lsq_workspace_len` unchanged. F and the registered `-OPS` rows are unchanged. A Cholesky
breakdown of V is `CovarianceNotPositiveDefinite`, with the column and pivot reported in
`v_breakdown_column` and `v_breakdown_pivot`, and no solution. **Accuracy (derived here, first order).** Write R = R_V and Ã = R⁻ᵀA. (i) The computed factor
satisfies R̂ᵀR̂ = V + ΔV with |ΔV| ≤ γ_(m+1)|R̂ᵀ||R̂| (Thm 10.3), so ‖ΔV‖₂ ≤ m·γ_(m+1)‖V‖₂ (as
‖|R|‖₂ ≤ √m‖R‖₂). With R̂ = R + δR, E = R⁻ᵀΔV R⁻¹ = F + Fᵀ for the lower triangular F = R⁻ᵀδRᵀ, so
F is the lower triangle of E with its diagonal halved and ‖F‖₂ ≤ ‖F‖_F ≤ ‖E‖_F/√2 ≤ √(m/2)·‖E‖₂ ≤
√(m/2)·m·γ_(m+1)·κ₂(V). The whitening by R̂ is R⁻ᵀ followed by (I + F)⁻¹, which moves every whitened
column c of [Ã, b̃] by at most ‖F‖₂‖c‖₂. (ii) Each forward substitution satisfies
(R̂ᵀ + ΔR_j)c_j = a_j with |ΔR_j| ≤ γ_m|R̂ᵀ| (Thm 8.5), moving c_j by at most
γ_m·cond₂(Rᵀ)‖c_j‖₂ with cond₂(Rᵀ) = ‖ |R⁻ᵀ||Rᵀ| ‖₂. Together, the whitening is a columnwise relative
perturbation of the whitened problem of at most

  **ε_W = √(m/2)·m·γ_(m+1)·κ₂(V) + γ_m·cond₂(R_Vᵀ)**,

which adds to the QR's. ε_W bounds each column; as for ε_T = √n·γ_(N_T), moving it to the 2-norm of
the n-column matrix costs √n (‖ΔÃ‖₂ ≤ ‖ΔÃ‖_F ≤ ε_W‖Ã‖_F ≤ √n·ε_W‖Ã‖₂), while the data b̃ is a single
column and needs no √n. So the GLS rows use **ε_G = ε_T + √n·ε_W** in place of ε_T in the `-BWD`
unit (backward error measured on the exact whitened problem), in W_x and in the ‖A_s‖₂‖x̂_s‖₂ terms
of U_r, and ε_T + ε_W in the ε‖b‖₂ terms of U_r (the residual rows measure the whitened residual). The oracle computes κ₂(V) and cond₂(R_Vᵀ) exactly. On the f64 AR(1)
rows with m = 64 (n = 4: N_T = 1410, ε_T = 3.1·10⁻¹³): ρ = 0.5, κ₂(V) = 9.0, ε_W = 2.3·10⁻¹¹; ρ = 0.9, κ₂(V) = 319,
ε_W = 8.3·10⁻¹⁰; **ρ = 0.999, κ₂(V) = 1.25·10⁵, cond₂(R_Vᵀ) = 351, ε_W = 3.3·10⁻⁷**; with n = 4,
ε_G = 4.7·10⁻¹¹, 1.7·10⁻⁹ and **6.5·10⁻⁷** for the three ρ. ε_W is dominated by
term (i), which is pessimistic by the factors √(m/2)·m. Comparing instead with the exact solution of
the implementation's own computed whitened problem would allow ε_T alone, but would leave the
whitening itself unchecked; this ADR keeps the comparison with the exact GLS solution and the
derived ε_W, which is a true first-order statement: the GLS rows are therefore first-order
engineering targets, although their ε_T part is proved. The result reports κ̂₁(R_V) (D1) so the caller
can see an ill-conditioned V.
**B3 rejected for now:** Paige's method is stable for ill-conditioned V but needs a generalized QR
and more storage; no consumer use needs it yet.

### Rank and statuses (C1; NUM-022)
The rank test is applied at step (3) of the factorization: pivot k is accepted when
|r_kk| > τ_r·|r_11| (|r_11| is the largest column norm of A_s, in [3/4, 3/2)), otherwise the
factorization stops with rank k − 1 and the remaining columns are **set aside**: their coefficients
are 0 (the basic solution: maintainer decision DP-4, Q4a), their covariance rows and columns NaN, and their indices are the tail of
the reported pivot order. A zero design (|r_11| = 0) has rank 0. Default τ_r = max(m, n)·EPSILON
(1.8·10⁻¹² for m = 8300 in f64; close to FerroAstro's 10⁻¹² only for m ≈ 4500-8300; maintainer decision DP-1, Q1a); the caller may set any τ_r ≥ 0; NaN
or negative is replaced by the default and +∞ makes every design rank 0 (documented). The status:

* `FullRank`: k = n and κ̂₁·ε_T < 1/2, with ε_T = √n·γ_(N_T) of Theorem A7 (m the rows used; +∞
  when N_T·u > 1/2); at n = 31 the boundary is κ̂₁ = 6.3·10⁸ for m = 8300 and 4.2·10⁸ for
  m = 12 500 in f64.
* `IllConditioned`: k = n but κ̂₁·ε_T ≥ 1/2: the Wedin bound with κ₂ ≈ κ̂₁ is no longer below one, so
  the solution is returned but no digit of it is assured by the stated bound.
* `RankDeficient`: k < n (this includes m_used < n).
* `CovarianceNotPositiveDefinite`, `NonFiniteInput` (a NaN or ±∞ in A, b, a weight or V; checked
  before any work), `InvalidInput` (m or n zero, slice lengths that do not match m and n, a negative
  weight), `WorkspaceTooSmall`, and `Overflow` (below). For these five, x and the requested outputs
  are filled with NaN and the rank is reported as 0; the first four are detected before the
  factorization (no further work is done), while `Overflow` is detected partway through, at one of
  the checks below, and the work done up to that point is discarded.

**Overflow (all three solvers).** For finite inputs in the stated domain no intermediate overflows;
outside it, the solvers check finiteness at fixed points and report `Overflow` (a variant of each
of the four status enums) instead of a normal status: the weighted
rows (√w_i·a_ij), the whitened columns and data (R_V⁻ᵀA, R_V⁻ᵀb), every pivot |r_kk| and column norm,
x̂, every residual, rss (the square of the scaled residual norm, which overflows once ‖r‖₂ exceeds
about 1.3·10¹⁵⁴ in f64), every covariance entry, the Cholesky pivots and solution, and the Jacobi
diagonal, off-diagonal measure and eigenvectors at the end of each sweep. Norms are computed with
scaling (two passes), so they cannot overflow by themselves, and the one place where an overflow
could be absorbed silently (a Jacobi ζ = ∞, giving t = 0) is handled explicitly (below; what
counts as ζ = ∞ is clarified in G1, 2026-12-18). A final
scan guarantees that no `FullRank`, `IllConditioned`, `RankDeficient`, `Factored` or `Converged`
result carries a non-finite output (the NaN entries of set-aside columns excepted, as stated).
*Clarified 2026-12-08 (ROADMAP 7.3, maintainer decision at the review of PR #39):* "the Cholesky
pivots" in the list above means the check of F1: a pivot d_j that is not positive and finite,
including ±∞ or NaN, stops the factorization with `NotPositiveDefinite` (for V,
`CovarianceNotPositiveDefinite`), reporting j and d_j, never `Overflow`. With finite inputs d_j can
become non-finite only if Σ fl(r_pj²) overflows, which a positive definite matrix cannot cause
(r_pj² ≤ a_jj), so a non-finite pivot is evidence of indefiniteness. The final scan applies to
the other Cholesky outputs: a completed factorization whose minimum pivot ratio or condition
estimate is not finite is `Overflow` (column 0, the factor complete in the slice).

*Clarified 2026-12-08 (ROADMAP 7.4, at the referee's review of PR #43):* (i) In C1 and in
ε_T, m is the number of **rows used** (the rows of positive weight, m_used), as in the
calibration model: the default is τ_r = max(m_used, n)·EPSILON and `rank_tolerance` reports it.
(ii) The `FullRank`/`IllConditioned` test is evaluated **conservatively** in the backend's
arithmetic, so that rounding can only move a run towards `IllConditioned`: `FullRank` is reported
only when fl(fl(κ̂₁·ε̂_T)·fl(1 + 8u)) < 1/2, ε̂_T the computed ε_T; the factor 1 + 8u covers the
five roundings of ε̂_T and of the product and the two of the safeguard itself (the derivation is
in the source, `conservatively_below_half`), so this implies κ̂₁·ε_T < 1/2 for the exact ε_T and
the Error-model guarantee ("`IllConditioned` whenever the rank is n and κ̂₁ε_T ≥ 1/2") holds. No
registered status lies near the boundary. (iii) A rank-0 `RankDeficient` result (zero design,
every pivot rejected, no row used) reports `cond_estimate = +∞` with 0 estimator iterations, as
the calibration model does: there is no factor to estimate. It is an exception to the final scan
("no non-finite output"), like the NaN entries of set-aside columns and the NaN s² when
m_used = k. (iv) A result without a solution (`InvalidInput`, `NonFiniteInput`,
`WorkspaceTooSmall`, `Overflow`, and later `CovarianceNotPositiveDefinite`) reports
`rows_used = 0` and `dof = 0` besides rank 0 and NaN outputs; the calibration model's failure
result (`_failed`) records rows_used = m instead. No row registers either field for those
statuses.

**Why C1 over C2:** a fixed threshold ignores m and the precision (10⁻¹² is meaningless in
double-double). The default ties the threshold to the size and the backend, in the convention of
SVD-based rank (σ_max·max(m, n)·EPSILON) applied to the equilibrated pivots. **Over C3:** strong
rank-revealing QR or an SVD of R would catch the matrices on which column pivoting fails to reveal
the rank, such as Kahan's (Kahan 1966; Higham 2002, §8.3 as the referee placed it, **to be verified against
the 2nd edition**; Golub & Van Loan 2013, §5.4), at the
price of more code; C1 is honest about that case instead: the condition estimate of D1 still sees
it and the status becomes `IllConditioned`. The rows LSQ-*-KAHAN-* register this known limitation.

### Condition estimate (D1; NUM-022)
κ̂₁ = ‖R_s‖₁ · est, where est estimates ‖R_s⁻¹‖₁ for the leading k×k block by Hager's method in
Higham's form (Hager 1984; Higham 1988; Higham 2002, §15.3): x = (1/k, …, 1/k); repeat at most 5
times: y = R_s⁻¹x, ξ = sign(y) (sign(0) = +1), z = R_s⁻ᵀξ; stop if ‖z‖∞ ≤ zᵀx or ξ repeats; else
x = e_j with j the first index of max |z_j|; est = ‖y‖₁. Then Higham's extra estimate with
x_i = (−1)^(i+1)(1 + (i − 1)/(k − 1)) (x = (1) for k = 1), est₂ = 2‖R_s⁻¹x‖₁/(3k), and
est = max(est, est₂). In exact arithmetic est is a lower bound on ‖R_s⁻¹‖₁ (it is ‖R_s⁻¹v‖₁ for
some ‖v‖₁ = 1); it is usually exact or within a small factor, and counterexamples exist (Higham
2002, §15.3). The result reports κ̂₁ and the iterations used. Cost: at most 12 triangular solves,
O(k²) each. Since κ₂(A_s) = κ₂(R_s) and n⁻¹κ₁ ≤ κ₂ ≤ n·κ₁ for an n×n matrix, κ̂₁ is a proxy, not a
bound, for the κ₂ of the forward-error theorem. **Why D1 over D2:** the covariance may not be
requested, and D1 costs O(n²) against O(n³); one code path serves the least-squares solver,
Cholesky and whitening. **Over D3:** the pivot ratio can underestimate κ by an exponential factor
(Kahan's matrix).

### Covariance (E1; NUM-023)
When requested, with k = n: X = R_s⁻¹ by column-oriented back substitution (Higham 2002, §14.2,
method 1 for triangular inversion: (R + ΔR_j)x̂_j = e_j with |ΔR_j| ≤ γ_n|R| for each column, by
Thm 8.5), then C_s = XXᵀ (inner products in a fixed order), then C = P D C_s D Pᵀ (exact: powers of
two and a permutation), written to the caller's n×n slice (both triangles). The residual variance
s² = rss/(m_used − k) is reported (NaN when m_used = k); the caller forms s²C when the weights
were only relative. With weights that are true inverse variances, C itself is the covariance.
**Stated bound (first order, engineering):** a backward perturbation of A_s of relative size ε
moves (A_sᵀA_s)⁻¹ by at most about 2κ₂²ε relative in the 2-norm (the inverse of a matrix with
condition κ₂² perturbed by 2ε relative), and the inversion and product add about (n + 1)γ_n·κ₂²;
the rows take **W_C = (2κ₂² + 2n·κ₂²)·ε_T** on ‖D⁻¹(Ĉ − C)D⁻¹‖₂/‖D⁻¹CD⁻¹‖₂, labelled a first-order
engineering target. For rank k < n the leading k×k block is formed for the k accepted columns and
the rest is NaN (status `RankDeficient` says so). **E2 rejected:** issue #32 asks for correlations,
which need the off-diagonal. **E3 rejected:** with true inverse-variance weights the scaled matrix
is the wrong answer.

### Cholesky (F1; NUM-024)
In place on the upper triangle of a column-major n×n slice (the strict lower triangle is neither
read nor written): for j = 1..n, r_ij = (a_ij − Σ_(p<i) r_pi r_pj)/r_ii for i < j, then
d_j = a_jj − Σ_(p<j) r_pj² and r_jj = √d_j, every sum in increasing p. If d_j is not positive or not
finite, stop with `NotPositiveDefinite`, reporting j and d_j; columns before j hold the factor of the
leading (j − 1)×(j − 1) block. **Stated bounds (proved constants):**
* Higham 2002, **Thm 10.3:** if Cholesky runs to completion, R̂ᵀR̂ = A + ΔA with
  |ΔA| ≤ γ_(n+1)|R̂ᵀ||R̂|.
* Higham 2002, **Thm 10.4:** the computed solution of Ax = b by R̂ᵀy = b, R̂x = y satisfies
  (A + ΔA)x̂ = b with |ΔA| ≤ γ_(3n+1)|R̂ᵀ||R̂|; so |b − Ax̂| ≤ γ_(3n+1)|R̂ᵀ||R̂||x̂| componentwise, which
  the oracle evaluates exactly from the computed R̂ and x̂.
* Higham 2002, **Thm 10.7** (after Demmel 1989): with H = D⁻¹AD⁻¹, D = diag(a_ii^(1/2)), Cholesky
  runs to completion if λ_min(H) > n·γ_(n+1)/(1 − γ_(n+1)). Rows whose matrix satisfies this must
  report `Factored`; below it, the registered status is the calibration model's.
The result reports the status, the failing column and pivot, the smallest ratio r_jj²/a_jj seen,
and κ̂₁(A) = ‖A‖₁·est(‖A⁻¹‖₁) by D1 with solves by R̂ (when factored). **F2 and F3 rejected:**
issue #32 asks for positive definite matrices with a failure report; diagonal pivoting answers a
different question (rank of a semidefinite matrix), and LDLᵀ saves square roots that cost nothing
at these sizes.

### Symmetric eigen-solver (G1; NUM-025)
Input: a symmetric n×n matrix (upper triangle read, the slice overwritten), n ≤ **N = 64** (maintainer decision DP-3, Q3a)
(`DimensionTooLarge` above). Cyclic Jacobi by rows, pairs (i, j), i < j, in the order
(1,2), (1,3), …, (1,n), (2,3), …: a pair is skipped when h_ij = 0 or
|h_ij| ≤ tol·√|h_ii|·√|h_jj| (square roots taken separately, so the test neither overflows nor
underflows), tol = EPSILON; otherwise the rotation of Demmel & Veselić 1992, Algorithm 3.1 (after
Rutishauser 1966): ζ = (h_jj − h_ii)/(2h_ij); if |ζ| ≤ 2⁵⁰⁰, t = sign(ζ)/(|ζ| + √(1 + ζ²))
(sign(0) = +1; ζ² ≤ 2¹⁰⁰⁰ cannot overflow), otherwise t = 1/(2ζ) (its relative error against the
exact root is below ζ⁻² ≤ 2⁻¹⁰⁰⁰, and an infinite ζ gives t = 0 with h_ij still set to 0, a
documented edge case covered by a behaviour row); c = 1/√(1 + t²) (|t| ≤ 1), s = c·t. Only basic
operations and √ are used, so the arithmetic model (3.1) of Demmel & Veselić holds with the u above
(`hypot` was considered and rejected: it is not in that model);
h_ii ← h_ii − t·h_ij, h_jj ← h_jj + t·h_ij, h_ij ← 0, the rest of rows and columns i, j and the
optional eigenvector matrix rotated. Convergence: a full sweep with every pair skipped. Default cap
**50 sweeps** (`SweepLimit` reports the sweeps, the rotations and the largest |h_ij|/√|h_ii h_jj|
reached). Eigenvalues are the diagonal, sorted ascending by `total_cmp` (stable on the original
index), with the eigenvector columns permuted alike.
*Clarified 2026-12-18 (ROADMAP 7.7, as recorded at the review of PR #67):* ζ above is the
mathematical quotient (h_jj − h_ii)/(2h_ij) of the current entries, and "an infinite ζ" (here and
in Overflow) means that this true quotient overflows, not that an intermediate of its evaluation
does. When the entries are finite but h_jj − h_ii or 2h_ij overflows, the implementation forms the
same ζ from exactly halved operands, (h_jj/2 − h_ii/2)/h_ij (halving is exact unless an entry is
subnormal, and then its rounding is far below that of the difference), and rotates with it; if the
rotated entries are then beyond the range, the finiteness check at the end of the sweep reports
`Overflow`. Likewise a non-finite quotient of finite operands is not taken for ζ = ∞ before both
operands are scaled by an exact power of two, which leaves the true quotient unchanged (d the
denominator, 2h_ij, or h_ij with halved operands): by 2⁶⁰⁰ when |d| < 2⁻⁵⁰⁰ (in double-double the
division is a product with 1/d, which overflows for |d| < 2⁻¹⁰²⁴ whatever the quotient), and by
2⁻⁶⁰⁰ beforehand when |d| > 2⁵⁰⁰ (so that the double-double reciprocal stays normal). t = 0 is taken only when the quotient of the scaled
operands is still not finite, or when the scaled numerator overflows (then |ζ| > 2⁹²⁴, and the
dropped rotation is below 2⁻⁹²⁵ rad). Taking an overflowed intermediate for ζ = ±∞ (t = 0) or for
ζ = 0 (t = 1) would apply a wrong rotation, which could end as `Converged` with wrong eigenvalues;
the final scan cannot see that, since it checks finiteness only. So the guarantee that no wrong
`Converged` is reported for finite entries near the overflow threshold rests on this path, not on
the final scan; the behaviour test `overflowing_rotation_operands_are_rescaled` checks it against
the closed form of the 2 × 2 case. Known limitation (double-double): the backend's bounds hold only
for entries in [2⁻⁴⁰⁰, 2⁴⁰⁰], and within a small factor of the overflow threshold its error-free
transformations can overflow to NaN where f64 stays finite, so such a run may be `Overflow` in
double-double and `Converged` in f64 (never a wrong `Converged`); `symmetric_eigen` documents it.
The stated bounds, the caps and the registered rows are unchanged.

**Stated bounds.**
* **Positive definite H (proved, first order; Demmel & Veselić 1992, Thm 3.2 and Cor. 3.4):** write
  H_m = D_m A_m D_m with D_m = diag(H_m)^(1/2) for the iterates; after M rotations,

    |λ_j − λ̂_j| / λ_j ≤ (u·M·(182·√(2n − 4) + 104) + n·tol) · max_(0≤m≤M) κ(A_m),

  to first order in u, where u is the precision of their model (3.1), which the double-double
  backend meets with the u above. κ(A_0) is at most n times the best condition number over diagonal
  scalings (van der Sluis), so tiny eigenvalues of a graded matrix are computed to high relative
  accuracy, which tridiagonalization-based methods (G2) cannot do (their bound has κ(H) instead).
  max_m κ(A_m)/κ(A_0) is not bounded by a theorem: in Demmel & Veselić's random tests it stayed
  below 1.82, and isolated examples near 8 are reported (their Section 1 and Section 7.4). The rows
  therefore use **8·κ(A_0)** in place of max_m κ(A_m), and say that the factor is empirical.
* **Eigenvectors (Demmel & Veselić 1992, Thm 3.11):** ‖v̂_i − v_i‖₂ ≤ ((n − 1)^(1/2)(n·tol +
  M·(182√(2n − 4) + 104)u)·κ̄)/relgap_i + 46·M·u, with κ̄ = max_m κ(A_m) and relgap_i the relative gap
  of λ_i; registered only for SPD rows with simple eigenvalues, with 8κ(A_0) for κ̄.
* **Any symmetric H (engineering):** Jacobi is backward stable (Demmel & Veselić 1992, Section 1),
  with absolute errors p(n)·u·‖H‖₂ for an unspecified slowly growing p; the rows take
  max_j |λ̂_j − λ_j| ≤ S·n·u·‖H‖₂, ‖V̂ᵀV̂ − I‖₂ ≤ S·n·u and ‖HV̂ − V̂Λ̂‖₂ ≤ S·n·u·‖H‖₂, S the sweeps
  used, as engineering targets.

**Why G1 over G2:** relative accuracy on positive definite matrices is what issue #32 asks for
(principal axes of a covariance whose eigenvalues span many orders of magnitude), and Jacobi is far
simpler to write and verify; G2's advantage (about 9n³ operations in all against about 6n³ per
Jacobi sweep) is a constant factor at n ≤ 64. A sweep is n(n − 1)/2 rotations of about 12n
operations each with eigenvectors, so about **6n³ ≈ 1.6·10⁶ operations at n = 64**; 6-12 sweeps
are typical (10⁷ to 2·10⁷ operations), and the default cap of 50 sweeps bounds a call by about
8·10⁷. **Over G3:**
Cholesky followed by one-sided Jacobi is the accurate route for SPD (Demmel & Veselić, Section 4.3)
but does not cover indefinite symmetric matrices; it may be added later. **Why N = 64:** it bounds
the work of a call (50 × 1.6·10⁶ ≈ 8·10⁷ operations at n = 64) and the size on which the bounds
are tested; the issue asks
for "up to a few dozen". A larger N is a later decision with its own rows.

### API (H1; API-005)
A sketch (names may change in review; the statuses and reported fields may not):

```rust
pub enum Weights<'a, T> { None, Diagonal(&'a [T]), Covariance(&'a [T]) } // w_i = 1/sigma_i^2; V m×m
pub struct LsqOptions<T> { pub rank_tol: Option<T> }           // default max(m, n)·EPSILON
pub struct LsqOutputs<'a, T> {
    pub x: &'a mut [T],                         // n coefficients (set-aside columns 0)
    pub pivots: &'a mut [usize],                // n column indices, accepted first
    pub residuals: Option<&'a mut [T]>,         // m raw residuals b − A·x, every row (zero-weight too)
    pub whitened_residuals: Option<&'a mut [T]>,// m, with Weights::Covariance
    pub covariance: Option<&'a mut [T]>,        // n×n unscaled (AᵀWA)⁻¹, column-major
}
pub struct LsqWorkspace<'a, T> { pub reals: &'a mut [T], pub indices: &'a mut [usize] }
pub fn lsq_workspace_len(m: usize, n: usize, weights: WeightsKind) -> (usize, usize);
#[non_exhaustive]
pub enum LsqStatus { FullRank, IllConditioned, RankDeficient, CovarianceNotPositiveDefinite,
                     NonFiniteInput, InvalidInput, WorkspaceTooSmall, Overflow }
#[must_use]
pub struct LsqResult<T> {
    pub status: LsqStatus, pub rank: usize, pub rows_used: usize, pub dof: usize,
    pub rss: T, pub residual_variance: T,       // rss / dof, NaN if dof = 0
    pub cond_estimate: T, pub estimator_iterations: u32,
    pub rank_tolerance: T,                      // tau_r in force
    pub cov_cond_estimate: T,                   // kappa_1 estimate of R_V (NaN without V)
    pub v_breakdown_column: usize,              // CovarianceNotPositiveDefinite: column j (1-based), else 0
    pub v_breakdown_pivot: T,                   // the pivot d_j that failed, else NaN
}
pub fn solve_least_squares<T: Real>(a: &[T], m: usize, n: usize, b: &[T], w: Weights<'_, T>,
    o: &LsqOptions<T>, out: LsqOutputs<'_, T>, ws: LsqWorkspace<'_, T>) -> LsqResult<T>;

#[non_exhaustive]
pub enum CholeskyStatus { Factored, NotPositiveDefinite, NonFiniteInput, InvalidInput,
                          WorkspaceTooSmall, Overflow }
#[must_use]
pub struct CholeskyResult<T> { pub status: CholeskyStatus, pub column: usize, pub pivot: T,
                               pub min_pivot_ratio: T, pub cond_estimate: T }
pub fn cholesky_work_len(n: usize) -> usize;               // 2n reals (the estimator's vectors)
pub fn cholesky<T: Real>(a: &mut [T], n: usize, work: &mut [T]) -> CholeskyResult<T>;
#[non_exhaustive]
pub enum SolveStatus { Solved, InvalidInput, NonFiniteInput, Overflow }
pub fn cholesky_solve<T: Real>(r: &[T], n: usize, b: &mut [T]) -> SolveStatus;

#[non_exhaustive]
pub enum EigenStatus { Converged, SweepLimit, NonFiniteInput, InvalidInput, DimensionTooLarge,
                       Overflow }
pub struct EigenOptions { pub max_sweeps: Option<u32> }   // default 50
#[must_use]
pub struct EigenResult<T> { pub status: EigenStatus, pub sweeps: u32, pub rotations: u64,
                            pub off_measure: T }          // max |h_ij|/sqrt(|h_ii h_jj|) at the end
pub fn symmetric_eigen<T: Real>(a: &mut [T], n: usize, values: &mut [T],
    vectors: Option<&mut [T]>, o: &EigenOptions) -> EigenResult<T>;
```

`cholesky` with a `work` slice shorter than `cholesky_work_len(n)` returns `WorkspaceTooSmall`
without touching `a`; `n = 0` or `a.len() < n²` is `InvalidInput`. `cholesky_solve` takes a factor
from a `Factored` result: `Solved`; `InvalidInput` for n = 0, slices shorter than n² and n, or a
diagonal entry of r that is zero, negative or not finite (b untouched); `NonFiniteInput` for a
non-finite b (b untouched); `Overflow` if the solution is not finite (b then holds NaN).
Matrices are column-major with leading dimension m (or n), matching the column operations of
Householder QR and the consumer's present column layout. The input design A and data b are read
only (the factorization works on a copy in the workspace), so the raw residuals come from the
original data and a refit with other weights needs no copy by the caller. Workspace: m·n + 2m + 4n
reals and m + n indices without V; m² + m·n + 2m + 4n reals with V (the exact formula is
`lsq_workspace_len`'s). **H2 rejected:** m is a run-time quantity in the thousands; **H3 rejected:**
it breaks the `no_std`-without-`alloc` rule of the L2 crates and lets feature unification change
behaviour (ADR-0010 C3).

### Determinism (NUM-026)
NUM-006's rules (round-to-nearest-even, no fast-math, no reassociation, no FMA unless written, a
fixed order of every sum, no CPU-feature dispatch, exact constants). Every inner product and norm
runs in increasing index order; pivot, row-sort and eigenvalue-sort ties go to the lowest original
index; the condition estimator's choices depend on computed values only. So for the same inputs and
pinned commit every output and result field is bit-identical on every target. A digest set LSQ
pins them (ROADMAP 7.7).

### Error model: guaranteed, proved, engineering
* **Guaranteed** (any input): no panic, no allocation; every result field means what it says; a
  status other than `FullRank`, `Factored`, `Solved` or `Converged` for every condition listed
  above: `IllConditioned` whenever the rank is n and κ̂₁ε_T ≥ 1/2, `RankDeficient`, the input and
  workspace statuses, and an overflow during the computation (`Overflow`); no NaN or ∞ in a `FullRank`,
  `IllConditioned`, `Factored`, `Solved` or `Converged` output (a final scan); termination within the stated caps
  (factorization: n steps; estimator: 5 iterations; Jacobi: max_sweeps); determinism.
* **Proved constants:** the least-squares `-BWD` rows (**proved bound, rigorous**: Theorem A7,
  derived in Appendix A from the arithmetic model alone); the least-squares `-FWD` and `-RES` rows
  (**proved bound, rigorous**, resting on Theorem A7 and on Wedin's perturbation theorem as cited,
  which this ADR quotes and does not re-derive), registered only on rows where the oracle's exact
  κ₂(A_s) satisfies κ₂(A_s)·ε_T < 1 (where W_x and U_r are defined and Wedin's theorem applies;
  `FullRank` does not imply it, as κ₂ can reach n·κ₁ and κ̂₁ underestimates κ₁), on every non-GLS
  family including the GRADED stiff-weight rows (normwise units, any row order); a row without
  that condition registers its status and rank only; the Cholesky rows (Thms 10.3, 10.4, 10.7 with
  γ_(n+1) and γ_(3n+1), cited); and the first-order Jacobi relative bound (Cor. 3.4, with the
  empirical factor 8 named in the row).
* **Engineering targets:** the `-COV` rows (W_C, a first-order argument), the GLS rows (ε_W is
  first order, so ε_G is), the `-SIGMA` rows (first order, built on W_C and on a linearisation of
  √C_jj, so not a proved bound), the absolute Jacobi rows, the condition estimator's ratio, the
  sweep counts and the operation counts.
* **Not guaranteed:** that the rank equals the rank of the exact matrix (Kahan's matrix; the rows
  register it), that κ̂₁ is within a fixed factor of κ₁, or anything about data whose entries are
  themselves inexact (the bounds are for the computation on the data given).

### Evidence (to be registered in `tests/vectors/least-squares.toml`, sub-step 7.2)
**Oracle.** A generator under `tools/vectors_gen/` (ROADMAP 7.1, merged first, TST-006) builds every
test problem and computes its reference in mpmath (used as a black box) by two independent routes
that must agree to 45 significant digits before anything is written: the least-squares solution by
mpmath's QR at 256 and 384 bits, and by the normal equations at 768 bits (κ² costs at most 80
digits there); κ₂ of A_s and of the equilibrated SPD matrices from singular values at 256 bits;
eigenvalues and eigenvectors by mpmath's symmetric eigen-solver at 256 and 384 bits; exact rational
arithmetic (`fractions.Fraction`) for integer test matrices (exact ranks, exact Cholesky factors).
Inputs whose double-double rows need more than 53 bits are stored as normalised double-word pairs;
f64 rows use binary64 inputs, which every backend represents exactly. **Two kinds of reference,
never mixed:** every accuracy row (`-BWD`, `-FWD`, `-RES`, `-COV`, `-SIGMA`) compares with the exact
solution **of the rounded data the solver actually receives** (the binary64 inputs for f64 rows,
the double-word inputs for double-double rows); only the NIST certificate rows compare with the
exact solution of the **exact decimal data**. The two differ by the data's own rounding, which the
generator computes and records per data set (for the binary64 Filip design, each power of the
rounded abscissa rounded once, the largest relative coefficient shift is 2.5·10⁻⁸; for Wampler2,
6.3·10⁻¹⁴; for Longley, 1.9·10⁻¹⁵), so no f64 row is asked to reproduce NIST's digits. The generator also contains
the **calibration model** (as ADR-0010's `quad_calibration.py`): the algorithms of this ADR in
mpmath at 53 and 106 bits with every operation correctly rounded, used to register the statuses,
ranks, sweep counts and estimator ratios that no theorem fixes; each calibrated row records the
model's SHA-256, its command and its value.

**Size of the golden tables (decided in 7.2; added 2026-12-07 after the ROADMAP 7.1 generator).**
The full tables are large: `lsq_well` 453 816 rows (34 MB), `lsq_trendharm` 430 522 rows, the
other eight together about 69 000 rows (`lsq_gls` 19 738, `lsq_graded` 18 360, `lsq_eig` 9 818,
`lsq_nist` 6 282, `lsq_nearrank` 5 800, `lsq_chol` 5 498, `lsq_kahan` 2 980, `lsq_rankdef` 420),
mostly the inputs and residual vectors of the m = 512 and m = 12 500 problems. 7.2 chooses one of:
(a) commit them as they are; (b) commit them compressed; (c) commit a stratified subset (every
small problem, the inputs and references of a sample of the large ones) and run the full
byte-for-byte regeneration in CI, as for `gauss_legendre`; (d) commit only the SHA-256 of each
full table plus its regeneration command, the CI job regenerating and comparing the hashes.
*Decided 2026-12-08 (ROADMAP 7.2; maintainer decision relayed 2026-12-08): option (c); revised
the same day at the referee's review of PR #37 (stratum by precision, every large problem's x and
TRENDHARM's data committed).* The rule is written in the generator
(`vectors_gen.lsq_vectors.keep_row`) and reads only a table's `# problem:` lines: every row of
every problem with m ≤ 128 and of every Cholesky and eigen problem; for a problem with m > 128,
its scalar references (`kappa2`, `norm_As`, `norm_xs`, `norm_b`, `norm_r`), equilibration
exponents `e` and solution `x` always, the data `b` of every TRENDHARM problem (the Rust test forms
the design from the grid and the frequencies, above), and every other row only for the sampled
problems, never TRENDHARM's design `A`. The sample takes, in each stratum (family, m, precision)
of the large problems with m ≤ 4096, the one problem whose SHA-256 of
`"20261207:lsq-subset:<problem>"` is smallest (`WELL-512X31-K1E1-R5E-1-F64`,
`WELL-512X31-K1E12-R0-DD` and `TRENDHARM-M512-BOTH`); the m = 12 500 stratum is not sampled (it
keeps `b` and `x`, not its residual vector `r`, about 1 MB). Eight tables are therefore committed
whole and `lsq_well` (71 192 of 453 816 rows) and `lsq_trendharm` (14 154 of 430 522 rows) as
subsets that carry four `# subset` header lines (the rule, the sample, the full row count and the
full table's content SHA-256, the hash of the table without its `generator_source_sha256` line).
Committed: 10 807 622 bytes for the ten tables; the maintainer's aim of about 5 MB is not
reachable while every small problem is committed whole (the problems with m ≤ 128 alone are about
7.3 MB). Each committed file is pinned by its SHA-256 and row count (`LSQ-GOLDEN-<TABLE>-ROWS`),
each full table that is not committed by its content SHA-256 and row count
(`LSQ-GOLDEN-WELL-FULL-ROWS`, `LSQ-GOLDEN-TRENDHARM-FULL-ROWS`). The CI job `lsq generator`
(`vectors_gen lsq-verify`) regenerates every full table, compares each committed file byte for
byte with the rule's rows of it (the generator hash line excepted), and regenerates the vector
file, whose pins carry the full tables' hashes and row counts; the pytest pin check regenerates
the header and the rows of the problems with m ≤ 128 (every byte of the eight whole tables) and
leaves `lsq_trendharm`, which has no such problem, to that job. What runs offline: every row of
every problem with committed inputs, which includes both TRENDHARM m = 12 500 runs except their
`-RES` rows (`r` is not committed). What does not: every row of the 22 WELL m = 512 problems not
sampled (their inputs `A`, `b` and their `r`, `C` exist only in the full table; their `x` is
committed) and the two TRENDHARM m = 12 500 `-RES` rows. **Entry condition for those rows (ROADMAP
7.4):** a Rust test reads the regenerated full tables, after checking each against its
`LSQ-GOLDEN-*-FULL-ROWS` pin (row count and content SHA-256); it runs in a required status check,
either because `lsq generator (full check, TST-006)` becomes required in the Protect Main ruleset or
because the test runs in a job that is already required, in place before 7.4 merges (*decided 2026-12-08:* the maintainer
made `lsq generator (full check, TST-006)` a required check before 7.4 merged), and when the tables are absent it fails, it never
skips.

**Figures quoted from the generator (added 2026-12-07 at the referee's review).** Every number this
ADR quotes from the 7.1 generator is listed below; `vectors_gen lsq-verify` (the CI job `lsq
generator`) recomputes each one and fails unless it rounds to the digits written (`N_T` exactly),
and a pytest check does the same for the figures that are cheap to compute. A change of the
generator that moves a figure therefore needs this block, and the prose that quotes it, to change
with it.

```adr-figures
N_T m=512 n=31 = 80354
N_T m=8300 n=31 = 1287494
N_T m=12500 n=31 = 1938494
N_T m=82 n=11 = 4864
N_T m=64 n=4 = 1410
N_T u F64 m=12500 n=31 = 2.2e-10
N_T u DD m=12500 n=31 = 2.4e-25
eps_T F64 m=512 n=31 = 5.0e-11
eps_T DD m=512 n=31 = 5.5e-26
eps_T F64 m=8300 n=31 = 8.0e-10
eps_T DD m=8300 n=31 = 8.8e-25
eps_T F64 m=12500 n=31 = 1.2e-9
eps_T DD m=12500 n=31 = 1.3e-24
eps_T F64 m=64 n=4 = 3.1e-13
1/(2 eps_T) F64 m=8300 n=31 = 6.3e8
1/(2 eps_T) F64 m=12500 n=31 = 4.2e8
Filip F64 kappa2 = 4.7e9
Filip F64 eps_T = 1.8e-12
Filip F64 kappa2 eps_T = 8.4e-3
Filip F64 n kappa2 eps_T = 0.092
Filip F64 norm_r = 0.028
Filip F64 norm_As norm_xs = 7.6e7
Filip F64 norm_b = 7.7
Filip F64 1/kappa2 = 2.1e-10
Filip F64 residual term = 1.7
Filip F64 W_x = 3.2e-2
Filip DD eps_T = 2.0e-27
Filip DD W_x = 3.5e-17
Filip F64 shift = 2.5e-8
Wampler2 F64 shift = 6.3e-14
Longley F64 shift = 1.9e-15
GLS rho=0.5 kappa2_V = 9.0
GLS rho=0.5 F64 eps_W = 2.3e-11
GLS rho=0.5 F64 eps_G = 4.7e-11
GLS rho=0.9 kappa2_V = 319
GLS rho=0.9 F64 eps_W = 8.3e-10
GLS rho=0.9 F64 eps_G = 1.7e-9
GLS rho=0.999 kappa2_V = 1.25e5
GLS rho=0.999 cond2_RVT = 351
GLS rho=0.999 F64 eps_W = 3.3e-7
GLS rho=0.999 F64 eps_G = 6.5e-7
KAHAN F64 min pivot ratio/tau_r = 3.1
KAHAN DD min pivot ratio/tau_r = 3.0
KAHAN F64 sigma_min/sigma_max = 2.9e-23
KAHAN DD sigma_min/sigma_max = 2.8e-39
KAHAN F64 pivot ratio |r_11/r_nn| = 4.9e13
KAHAN DD pivot ratio |r_11/r_nn| = 2.2e29
KAHAN F64 kappa2/kappa1 estimate = 2.2
KAHAN DD kappa2/kappa1 estimate = 2.9
KAHAN F64 kappa1 estimate eps_T = 5.2e10
KAHAN DD kappa1 estimate eps_T = 4.6e11
appendix step = 0.162
appendix pivot = 0.0337
appendix qr_col = 0.0155
appendix b = 0.0131
appendix backsub = 0.227
appendix ls_total = 0.00828
appendix quick step = 0.238
ops GLS count/F max = 0.88
ops GLS count/bound max = 0.69
ops other count/F max (F > 1e5) = 1.04
ops count/bound max = 0.81
```

**The double-double calibration model (added 2026-12-07 at the referee's review).** The model's
double-double is mpmath at 106 bits with every operation correctly rounded, **not** the
double-word algorithms of the backend, and it reads every input rounded to 106 bits (a double
word holds up to 107 significant bits, more when the low word is far below the high one: 282 of
the 900 entries of the double-double KAHAN design need between 107 and 113 bits). Its statuses,
ranks, Jacobi sweep counts and estimator iteration counts for double-double rows are therefore
calibrated on an approximation: each such registered row carries that caveat in its provenance,
and 7.2 verifies it against the Rust double-double output (the status, rank, sweep and iteration
of every double-double row taken from the Rust run and compared with the model's), never against
the model alone. The f64 model is exact binary64 (equal to mpmath at 53 bits on every registered
row, which never underflows), so the f64 rows are not affected. *Corrected 2026-12-08 (ROADMAP
7.2; maintainer decision relayed 2026-12-08):* 7.2 lands no Rust, so it cannot make that
comparison. The double-double statuses, ranks, columns and sweep counts are registered in 7.2 as
provisional calibrations, each row saying so in its notes, and the comparison with the Rust
double-double output moves to the sub-step that lands each solver: 7.3 (Cholesky), 7.4 (least
squares), 7.5 (GLS) and 7.6 (eigen); a difference goes through the golden-change route. Likewise
for the `-BWD` rows below: 7.2 defines the export format (`ferro-fidelity-lsq-bwd-export/1`) and
its consumer (`vectors_gen.lsq_vectors.bwd_export_findings`, tested on the model's own
solutions); the check of the Rust export runs in 7.4 (7.5 for GLS). The model file keeps its
docstring, which still says 7.2, so that its SHA-256, recorded by every calibrated row, does not
change.

**Test families** (the ADR fixes the families and sizes; the generator fixes the entries):
* `WELL`: A = U·diag(σ)·Vᵀ with U, V products of Householder reflectors from fixed vectors,
  σ geometric with κ₂ = 10, 10⁴, 10⁸ (f64 and double-double) and 10¹² , 10²⁰ (double-double),
  m×n = 20×5, 100×10, 512×31; consistent (r = 0) and inconsistent (‖r‖/‖b‖ = 10⁻³ and 0.5) data.
* `GRADED`: the WELL matrices with columns scaled by 2^(±40) (tests equilibration: errors must not
  grow) and with rows scaled by weights spanning 10^(±12) (stiff weights; Powell & Reid's ordering
  issue), each with sorted and reverse-sorted row order. `-FWD` and `-RES` only where the oracle's
  κ₂(A_s)·ε_T < 1 (then proved for their normwise units, for either row order); otherwise status
  and rank only.
* `NEARRANK`: σ_min/σ_max = 10·τ_r and τ_r/10 (expected full rank and rank n − 1).
* `RANKDEF`: integer matrices with an exact dependency (a column the sum of two others, a duplicate
  column, a zero column, m_used < n by zero weights): exact rank from rational arithmetic.
* `KAHAN`: Kahan's matrix (n = 30, with the usual small diagonal perturbation that keeps its column
  order under pivoting, its parameter chosen so that σ_min is below τ_r while every pivot is above
  it): registers that C1 reports full rank and that the status is `IllConditioned`. *Corrected
  2026-12-07 after the ROADMAP 7.1 generator:* the construction is R = diag(1 − ρ(i − 1))·
  diag(s^(i−1))·(I − c·U) (U the strict upper triangle of ones, s = sin θ, c = cos θ, b = 1),
  ρ = 10⁻¹⁰: a row scaling, which keeps the column order under pivoting (every column has unit norm
  before it, and the scaling breaks the ties at every step) without moving σ_min by more than the
  factor 1 − 3·10⁻⁹. θ is chosen so that the smallest pivot s^29 sits just above τ_r (rank test
  passed with a margin of about 3): θ = 0.344 in f64 (τ_r = 30·2⁻⁵² = 6.7·10⁻¹⁵) and θ = 0.0974 in
  double-double (τ_r = 30·2⁻¹⁰⁴ = 1.5·10⁻³⁰). *Corrected again 2026-12-07 at the referee's review:
  the earlier "σ_min/σ_max about 1/8 of the smallest pivot, a narrow window" was an error in the
  author's own side calculation (the generator's `kahan_problems` is unchanged) and is
  withdrawn.* What the rows register, with the generator's
  numbers (`adr-figures` block): the calibration model keeps the column order and accepts all 30
  pivots, the smallest |r_kk|/|r_11| being 3.1·τ_r (f64) and 3.0·τ_r (double-double), so C1
  reports **rank 30**, although σ_min/σ_max of the rounded A_s is 2.9·10⁻²³ (f64) and 2.8·10⁻³⁹
  (double-double), about 10⁸·τ_r below the tolerance; the pivot ratio |r_11|/|r_nn| (4.9·10¹³ and
  2.2·10²⁹) underestimates κ₂(A_s) (3.5·10²² and 3.6·10³⁸) by about 10⁹, while κ̂₁ of D1 is within a
  factor 2.2 (f64) and 2.9 (double-double) of κ₂, so κ̂₁ε_T = 5.2·10¹⁰ and 4.6·10¹¹ and the status is
  **`IllConditioned`** in both precisions. The tests check every one of these statements.
* `TRENDHARM`: columns 1, t, t², sin ν_i t, cos ν_i t (i = 1..14, two pairs of nearly equal
  frequencies), n = 31, t on a uniform binary64 grid in [−1, 1], ν_i binary64 with |ν_i t| ≤ 10³;
  the consumer's shape, generic. Sizes **m = 512** and **m = 12 500** (the consumer's largest). The
  design is not tabulated: each entry is RN₅₃(sin ν_i t_j) or RN₅₃(cos ν_i t_j), which the Rust test
  forms as the leading word of the double-double `sin`/`cos`, and the generator checks that every
  correctly rounded value lies farther from a binary64 rounding boundary than the registered
  double-double sin/cos error bound for its argument, so both sides get the same binary64 numbers
  (an entry that fails the check is reported and the frequency set changed). The m = 12 500 row
  registers the status, rank, κ̂₁ ratio, `-FWD`, `-RES` and `-OPS` (no `-BWD`: m > 128); its
  threshold κ̂₁ for `IllConditioned` is 1/(2ε_T) ≈ 4.2·10⁸ in f64 (ε_T = 1.2·10⁻⁹, N_T = 1 938 494).
* `NIST`: the NIST StRD linear regression data sets, public domain, with NIST's certified values
  (estimates, their standard deviations, the residual standard deviation, R²; computed by NIST in
  500-digit arithmetic and given to 15 digits): **Norris** (lower difficulty; 2 parameters, 36
  observations), **Pontius** (lower; 3, 40), **NoInt1** (average; 1, 11, no intercept), **NoInt2**
  (average; 1, 3), **Filip** (higher; 11, 82; a degree-10 polynomial), **Longley** (higher; 7, 16;
  Longley 1967), **Wampler1** to **Wampler5** (higher; 6, 21; a degree-5 polynomial; **Wampler1 and Wampler2
  are exact fits**, with certified residual standard deviation 0). The generator pins each `.dat` file's SHA-256 and
  checks that its own 45-digit solution of the exact decimal data rounds to NIST's 15 certified
  digits. *Corrected 2026-12-07 after the ROADMAP 7.1 generator:* the 11 files are committed unmodified
  under `tests/vectors/nist-strd/` (28 318 bytes, retrieved 2026-12-07; works of the US Government,
  public domain, REUSE annotation `LicenseRef-NIST-Public-Domain` with each file's source URL and
  SHA-256), so no test needs the network; the CI job `lsq generator` downloads them once more and
  compares them with the pins, as a drift check. **Filip in f64** (computed by the 7.1 generator from the binary64 design, with the
  equilibration as corrected on 2026-12-07; `vectors_gen lsq-figures`, checked against the
  `adr-figures` block below): κ₂(A_s) = 4.7·10⁹, N_T = 4864, ε_T = √11·γ_4864 = 1.8·10⁻¹²,
  κ₂ε_T = 8.4·10⁻³, ‖r‖₂ = 0.028, ‖A_s‖₂‖x_s‖₂ = 7.6·10⁷, ‖b‖₂ = 7.7.
  Rank: every |r_kk| ≥ σ_min(A_s) and |r_11| ≤ ‖A_s‖₂, so |r_kk|/|r_11| ≥ 1/κ₂ = 2.1·10⁻¹⁰, far above
  τ_r = 1.8·10⁻¹⁴: rank 11. Status: κ̂₁ ≤ κ₁(R_s) ≤ n·κ₂ = 5.2·10¹⁰ (up to rounding), so
  κ̂₁ε_T ≤ 0.092 < 1/2: **`FullRank`**. Bound (proved, with the derived constant of Appendix A):
  W_x = 3.2·10⁻² (the κ₂² residual term contributes 1.7 of the factor 3.7), so the stated bound
  assures about one digit of D⁻¹x in f64 (in double-double, ε_T = 2.0·10⁻²⁷ and W_x = 3.5·10⁻¹⁷); the
  registered row is `-FWD` ≤ 1 in units of W_x against the rounded-data reference (2.5·10⁻⁸ from the
  exact-data solution, so f64 Filip is not compared with NIST). **Double-double NIST rows** compare
  each estimate, standard deviation and the residual standard deviation with the certificate with
  the explicit tolerance |v̂ − v_NIST| ≤ 5·10⁻¹⁵·|v_NIST| + U_v + Δ_v, where 5·10⁻¹⁵ is half a unit in
  the 15th significant digit relative to the value, U_v the row's double-double unit (W_x‖D⁻¹x‖₂
  scaled back to the coefficient, or U_σ,j, below) and Δ_v the generator's computed difference
  between the double-word-data and exact-data references; for a certified value of 0 (the standard
  deviations and residual standard deviation of Wampler1 and Wampler2) the first term is 0.
* `GLS`: m = 64, n = 4, V the AR(1) covariance V_ij = ρ^|i−j|, ρ = 0.5, 0.9, 0.999 (its Cholesky
  factor has a closed form, an exact check of the whitening), and a non-positive-definite V; the
  accuracy units use ε_G = ε_T + √n·ε_W (Weights and whitening; ε_W = 3.3·10⁻⁷ and ε_G = 6.5·10⁻⁷
  for ρ = 0.999 in f64), and ε_T + ε_W in the ε‖b‖₂ terms of U_r.
* `CHOL`: Pascal matrices n = 4..16 (integer, SPD, with the integer binomial Cholesky factor),
  Hilbert matrices n = 4..12 (rounded to binary64 and to double-word, κ up to 10¹⁶), WELL-type SPD
  matrices with κ = 10..10²⁴, a matrix just inside Thm 10.7's success condition, indefinite integer
  matrices with the breakdown column known exactly, a zero pivot.
* `EIG`: graded SPD matrices H = DAD with D spanning 10^(±10) (Demmel & Veselić's case for
  Jacobi), the 1-2-1 tridiagonal matrix (eigenvalues 2 − 2cos(jπ/(n + 1)), n = 8, 32, 64),
  Wilkinson's W₂₁⁺ (pairs of close eigenvalues), the identity plus a rank-one matrix (a repeated
  eigenvalue), indefinite matrices with prescribed spectra, a diagonal matrix (zero rotations), n =
  1, 2 and 64. *Added 2026-12-09 (issue #38; maintainer decision 2026-12-09), before ROADMAP 7.6:*
  NUM-025's acceptance names Hilbert matrices among the positive definite matrices of the
  `-EIG-REL` rows, but this list had none. The family therefore also has the **Hilbert matrices
  H_ij = 1/(i + j − 1), n = 4, 8 and 12**, rounded once to binary64 (f64) and to the nearest double
  word (double-double), the construction of the CHOL family's Hilbert matrices n = 4..12 at the two
  ends and the middle of that range (`EIG-HILBERT-N<n>-F64`, `-DD`). The generator and the vectors
  index from 0 and write H_ij = 1/(i + j + 1), the same matrix. Why n ≤ 12: a choice, to stay
  within the CHOL family's range 4..12, not a limit of the matrix. An exact rational LDLᵀ finds
  the rounded binary64 Hilbert matrix positive definite up to n = 13 and indefinite from n = 14
  (where no `-EIG-REL` row could be registered); n = 13 (κ(A_0) = 7.7·10¹⁷ in f64) was left out by
  that choice, not because it fails. n = 12 gives κ(A_0) = 6.0·10¹⁵ (f64) and 6.1·10¹⁵
  (double-double), against 7.4·10³ (n = 4) and 5.9·10⁹ (n = 8). κ(A_0) is Demmel & Veselić's scaled condition
  number κ₂(D⁻¹HD⁻¹), D = diag(H)^(1/2), not the plain κ₂(H): for these matrices it is 0.48
  (n = 4), 0.39 (n = 8) and 0.36 (n = 12) times κ₂(H) = 1.6·10⁴, 1.5·10¹⁰ and 1.7·10¹⁶ of the
  rounded binary64 matrix. All sizes are far below the n ≤ 64 cap, and the oracle (eigsy at 256
  and 384 bits, agreeing to 45 digits) resolves every eigenvalue and gives every eigenvector a
  reference. With the model's rotations the Cor. 3.4 unit B is 5.9·10⁻⁸, 0.51 and 1.7·10⁶ in f64
  (n = 4, 8, 12) and 7.5·10⁻²³, 6.7·10⁻¹⁶ and 2.4·10⁻⁹ in double-double. The f64 n = 12 `-EIG-REL`
  and `-EIG-VEC` rows are registered for completeness but do not constrain (B > 1, and every B_i
  of `-EIG-VEC` exceeds 2 ≥ ‖±v̂_i − v_i‖₂ for any M), and the f64 n = 8 `-EIG-REL` row is nearly
  vacuous (B ≈ 0.51 allows a relative eigenvalue error of 51 %); the rows say so in their notes
  and keep their tolerances. The f64 n = 12 `-EIG-ABS`, `-EIG-ORTH`, `-EIG-RESID` and `-SWEEPS`
  rows do constrain. Each of the six runs
  registers `-STATUS`, `-SWEEPS`, `-EIG-REL`, `-EIG-VEC`, `-EIG-ABS`, `-EIG-ORTH` and `-EIG-RESID`
  (42 rows); the double-double `-STATUS` and `-SWEEPS` rows are provisional calibrations to be
  compared with the Rust output in 7.6, like the other double-double rows. The problems come last
  in the family, so every earlier row of `lsq_eig` and of the vector file is unchanged; `lsq_eig`
  grows from 9 818 to 10 574 rows and the ten committed tables from 10 807 622 to 10 865 319 bytes
  (the figures in "Size of the golden tables" are those of 7.2). The calibration model
  (`lsq_model.py`) is unchanged, so the model SHA-256 the calibrated rows cite is unchanged.
* **Behaviour** (exact rows): NaN or ±∞ in A, b, a weight or V; m or n zero; wrong slice lengths; a
  negative weight; a workspace one short; all-zero design; Wampler1's zero residual (s² = 0, dof
  15); m = n square; m < n; n = 65 eigenproblem; a sweep cap of 1; overflow (entries near 2¹⁰⁰⁰
  whose squares or products overflow, a residual above 10¹⁵⁴ in f64, a whitening that overflows, a
  Jacobi matrix whose update overflows) giving `Overflow`; a Jacobi pair with ζ = ∞.

**Per row** (f64 and double-double; ids `LSQ-F64-…` and `LSQ-DD-…`): the status
(`LSQ-STATUS-MISMATCHES`, a count that must be 0) and the rank; `-BWD`: the normwise backward
error of x̂_s = D⁻¹x̂ for (A_s, b), η_F = min{‖[ΔA, Δb]‖_F : x̂_s solves
min ‖(A_s + ΔA)y − (b + Δb)‖₂} (Waldén, Karlson & Sun 1995, with their weight θ = 1; Higham 2002,
§20.7), divided by ‖[A_s, b]‖_F, in units of γ_(N_T), bound 1 (for m ≤ 128, where the oracle can
afford the m×(n + m) singular values; D is the solver's power-of-two scaling, which the oracle
reproduces). **Proved, rigorous:** Theorem A7 exhibits a perturbation with
‖[ΔA, Δb]‖_F² ≤ γ_(N_T)²(‖A_s‖_F² + ‖b‖₂²). *How 7.2 evaluates it (added 2026-12-07 after the
ROADMAP 7.1 generator):* η_F needs high precision, so the Rust test does not compute it. A 7.2
test exports the Rust solution x̂ of every `-BWD` row (f64 and double-double, exact as hex double
words) to a file; the generator (`vectors_gen.lsq_reference.backward_error`, at 256 bits, with σ_min
of [A_s, φ(I − r̂r̂ᵀ/‖r̂‖²)] taken on the invariant subspace span(A_s, r̂) and φ² on its complement)
evaluates η_F/‖[A_s, b]‖_F/γ_(N_T) for each exported x̂ and a pytest check requires it ≤ 1, as the
quadrature rows compared the implementation with the calibration model. The generator already
reports this ratio for the model's own solutions (`vectors_gen lsq-model`; at most 5.7·10⁻³ of the
bound on the registered rows); `-FWD`: ‖D⁻¹(x̂ − x)‖₂/‖D⁻¹x‖₂ in units
of W_x, bound 1 (**proved, rigorous**, given Wedin's theorem as cited); `-RES`: ‖r̂ − r‖₂ in units
of U_r (derived above), bound 1 (**proved, rigorous**, likewise). `-FWD` and `-RES` are registered,
and proved, **only where the oracle's exact κ₂(A_s) gives κ₂(A_s)·ε_T < 1**: W_x and U_r are
defined, and Wedin's theorem applies, only then, and status `FullRank` does not imply it (κ₂ can
be up to n·κ₁, and κ̂₁ underestimates κ₁; GRADED rows with weights beyond 10^(±12) can break it).
Any other row registers its status and rank only (and `-BWD` where m ≤ 128); `-COV`: in units of W_C, bound 1
(**engineering target**, first order); `-COND`: κ̂₁/κ₁(R_s), target in [1/10, 1 + 2n·γ_n]; `-SIGMA` (**engineering
target**: first order, inherits W_C and linearises √C_jj): max_j |σ̂_j − σ_j|/U_σ,j, bound 1, an
**absolute** unit so that it holds when s = 0 (Wampler1 and Wampler2 are exact fits of the decimal
data; on the rounded data Wampler1 stays exact and Wampler2 is nearly so):
with σ_j = s·√C_jj, s = ‖r‖₂/√dof, to first order

  |ŝ − s| ≤ U_s = U_r/√dof + γ_(m+2)·ŝ   (the residual error and the rounding of the norm, the
  division and the square root),
  |Ĉ_jj − C_jj| ≤ d_j²·W_C·‖C_s‖₂   (one diagonal entry is bounded by the normwise error of C_s; the
  factor ‖C_s‖₂/C_s,jj, which can be as large as κ₂², is evaluated exactly by the oracle per j),

  **U_σ,j = √C_jj·(U_s + ŝ·W_C·‖C_s‖₂/(2·C_s,jj))**, with d_j the power-of-two scale of column j; `-CHOL-BWD` and `-CHOL-SOLVE` (proved, units of γ_(n+1) and γ_(3n+1), bound
1); `-EIG-REL` (SPD, units of the Cor. 3.4 bound with M the reported rotations), `-EIG-VEC`, and
`-EIG-ABS`, `-EIG-ORTH`, `-EIG-RESID` (engineering); `-SWEEPS` (at most the model's count plus 2);
`-OPS`: the floating-point operations counted by a test-only `Real` backend that wraps f64 and
counts +, −, ×, ÷, √, at most **1.25·F + 64(m + n²)**, where F sums every term of order mn², n³, m²n
and mn of the algorithm as specified here: reflector application 2mn² − 2n³/3 (a dot product and an
update, 4L operations per column of length L); recomputed norms by the two-pass scaled sum, three
operations per entry (a division, a product, a sum), 1.5mn² − n³/2; Qᵀb 4mn; weights 2mn;
residual 2mn; covariance 2n³/3; Cholesky n³/3; whitening m³/3 + m²n **+ 12m²** (the estimator of
κ̂₁(R_V): at most 12 triangular solves of order m, m² operations each; *added 2026-12-07 after the
ROADMAP 7.1 generator:* without it the GLS counts were 1.28·F at m = 64, n = 4, inside the bound only
through the additive term, at 0.99 of it; with it the model's GLS counts are 0.88·F and 0.69 of the
bound, and the largest count/F over the other problems with F > 10⁵ is 1.04 (WELL and TRENDHARM at m = 512), every count staying below 0.81 of its bound); Jacobi 12n per
rotation with vectors (6n without). Counting the division of the norm pass in F is what keeps the margin honest:
without it, F would be 3mn² and the true count about 1.17·F, leaving 7 % for everything of lower
order; with it, the 25 % margin covers only the O(m + n²) terms (reflector formation, back
substitution, estimator, sorting), and the additive 64(m + n²) covers small problems where those
dominate. Timing is not registered (no benchmark gate).
*Clarified 2026-12-08 (ROADMAP 7.5, at the referee's review of PR #48):* F is unchanged, although the implementation spends m²n more on the whitening than F counts (it forms the whitened residual r̃ by repeating the forward substitutions; Weights and whitening, B1): the Rust GLS counts, measured with the residuals, the whitened residuals and the covariance requested, are 0.771 of the bound (0.99·F), against the model's 0.69 of the bound; the registered rows are unchanged.

**How 7.2 registered the rows (added 2026-12-08, ROADMAP 7.2).** `tests/vectors/least-squares.toml`
is generated (`vectors_gen lsq-vectors`) from the committed tables and the calibration model, never
edited by hand, and `vectors_gen lsq-verify` regenerates it byte for byte. Choices made there that
this section did not fix, each stated in the rows concerned:
* Error rows carry the bound in their own unit as `tolerance.abs` (rounded up to binary64), the
  unit's formula and inputs in `source`. U_r replaces ‖x̂_s‖₂ by its upper bound (1 + W_x)‖x_s‖₂
  (from the `-FWD` bound) and U_σ,j replaces ŝ by (s + U_r/√dof)/(1 − γ_(m+2)), so that the units
  are fixed before the run; the `-SIGMA` row is written as one row per j (`-SIGMA-J<j>`), whose
  conjunction is the max over j above. The GLS `-BWD` unit is γ_(N_T) + ε_W = ε_G/√n.
* The eigen rows depend on the rotations M or the sweeps S that the run reports, so they are
  written in units of their formula (bound 1); `-EIG-VEC` takes relgap_i = min_(k≠i)
  |λ_k − λ_i|/√(λ_iλ_k), to be verified against Demmel & Veselić's Theorem 3.11 with the other
  citations; n = 1 registers no `-EIG-ABS`, `-EIG-ORTH`, `-EIG-RESID` or `-EIG-VEC` (zero units;
  a behaviour row requires its exact result instead).
* `-COV` is registered on the rows that have `-FWD` (its first-order argument needs κ₂ε < 1) and
  only where the table resolves C_s well enough: the 7.1 generator writes an entry of C as 0 when
  it is below 10⁻⁴⁵ of the largest |C_ij| in the original coordinates, which after the scaling by
  D can be a significant entry. The row is registered only when n·10⁻⁴⁵·2^(2(e_max − e_min)), a
  bound on that floor relative to max|C_s,ij| computed from the exponents alone, is at most 1 % of
  W_C. On the GRADED column-scaled rows (exponents from −45 to 39) this excludes seven of the
  eight; `LSQ-F64-GRADED-100X10-K1E8-COLS-COV` is registered, its W_C being large enough.
  TRENDHARM m = 12 500 registers no `-COV`, as listed above.
* `-COND` of the Cholesky rows (NUM-024): κ̂₁(A)/κ₁(A) against the exact κ₁(A) of the table, with
  the target [1/10, 1 + 2nγ_n·κ₁(A)]: the estimate is formed by solves with the computed factor,
  whose rounding moves it by about κ₁(A)u relative (the unscaled 1 + 2nγ_n is exceeded by the
  model on the double-double κ = 10²⁴ row). On the ill-conditioned rows the upper end is vacuous
  (about 1293 for the f64 Hilbert n = 12 row); only the lower end 1/10 then constrains.
  *Known risk, target unchanged:* the least-squares `-COND` upper end 1 + 2nγ_n compares the
  estimate with κ₁ of the computed factor; where the estimate is attained, its own rounding (about
  κ₁u relative) can exceed 2nγ_n on an ill-conditioned row in 7.4 (the model stays inside on every
  registered row). Such a failure is examined against the model before anything changes.
* `-OPS` is registered for the f64 least-squares runs only: F is defined for least squares
  (NUM-021), and ADR-0011 gives no operation formula for Cholesky or Jacobi.
* `-BWD` is registered for m ≤ 128 and full rank (rank n), as Theorem A7 is stated for the accepted
  columns of a full-rank solve.
* "Wampler1's zero residual (s² = 0, dof 15)" is read as the reference: the rounded data are an
  exact fit (reference residual and standard deviations 0), while the computed s² is tiny but not
  0 (3.1·10⁻²⁰ in the f64 model); the behaviour row requires rows used 21, rank 6 and dof 15, and
  the `-RES` and `-SIGMA` rows judge s².
* The model's outputs satisfy every registered error row (`vectors_gen.lsq_vectors.model_findings`,
  run by `lsq-verify` on every run and by pytest on its subset; the largest ratio seen when the
  file was generated is 0.89 of a `-CERT` tolerance, Filip in double-double). This is a sanity
  check of the registered numbers, not evidence about the Rust.

**Digest set LSQ** (ROADMAP 7.7): every entry point on every family and behaviour case, f64 and
double-double, hashing every output and result field.
*Clarified 2026-12-18 (ROADMAP 7.7):* "every family" means every problem of the committed golden
tables whose inputs are committed, named in the test as a frozen list (so a problem added to a
table later does not join the set); the 22 WELL m = 512 problems that the committed subset does not
sample are not in it (their inputs exist only in the regenerated full tables). As for the set QUAD,
the double-double runs avoid the open defects of the double-double backend (issue #26: the
reciprocal of +0 and spurious overflow near ±MAX), so that their fixes cannot move the frozen set:
the behaviour cases that reach the overflow threshold (every `Overflow` status, the near-threshold
Jacobi inputs of the review of PR #67, ζ = ∞) or lie outside the backend's range [2⁻⁴⁰⁰, 2⁴⁰⁰]
(subnormal off-diagonals) run in f64 only. Besides the output slices and result fields, the set
hashes the workspace contents the least-squares solver documents on return (the transformed design
holding R_s and, with V, R_V). Vectors `LSQ-F64-REPRO-DIGEST`, `LSQ-DD-REPRO-DIGEST` and their run
counts, regression pins set when the set lands (NUM-026).

### Differences from FerroAstro's current solver
FerroAstro's solver (unpivoted Householder QR on columns divided by their norms, a relative pivot
threshold of 10⁻¹² and an error for any degenerate design) will not be reproduced bit for bit:
* **Column pivoting.** The order of elimination differs, so the coefficients differ in the last bits
  (both within the stated bounds); results are not bit-identical to today's.
* **Power-of-two scaling** instead of division by the column norm: no rounding in the scaling, norms
  in [3/4, 3/2) instead of 1.
* **Rank deficiency** returns a status and the basic solution (DP-4), where FerroAstro
  returns an error and no solution.
* **m = n and zero columns** are accepted (FerroAstro requires m > n and rejects a zero column): m = n
  gives dof = 0 and s² = NaN; a zero column is set aside with status `RankDeficient`.
* **The rank tolerance scales with m:** τ_r = max(m, n)·EPSILON is 1.6·10⁻¹⁵ at m = 7, 1.8·10⁻¹⁴ at
  m = 80, 1.0·10⁻¹² at m ≈ 4500 and 1.8·10⁻¹² at m = 8300 (f64), against a fixed 10⁻¹²: the small
  fits (m of a few dozen) accept nearly dependent designs that FerroAstro would reject today.
* **A new `IllConditioned` status:** at m = 8300, n = 31, ε_T = 8.0·10⁻¹⁰ (Appendix A), so designs
  with κ̂₁ ≥ 1/(2ε_T) ≈ 6.3·10⁸ are flagged, although FerroAstro accepts them today (its test passes up to
  a pivot ratio of 10⁻¹², roughly κ up to 10¹²). Such a fit is still returned; the caller decides.
* **Reproducibility.** The consumer's 10⁻¹¹ reproducibility of a slope comes from determinism
  (NUM-026: same bits for the same inputs and pinned commit on every target), **not** from the
  error bounds, which at κ₂ = 10⁵ are at least 1.6·10⁻⁴ in f64 (W_x ≥ 2κ₂ε_T with ε_T = 8.0·10⁻¹⁰) and say how far
  the result may be from the exact solution, not how far two runs differ.

### Decided points (maintainer decisions, relayed 2026-12-06)
The four points left open by the draft were decided by the maintainer (relayed 2026-12-06, "Q-lsq");
the options considered are kept below each decision.
* **DP-1 (was OPEN-1), rank tolerance default: (a) τ_r = max(m, n)·EPSILON**, caller-settable.
  Maintainer decision, relayed 2026-12-06 (Q1a). Options considered: (a) τ_r = max(m, n)·EPSILON;
  (b) FerroAstro's fixed 10⁻¹²; (c) τ_r tied to the backward error, e.g. ε_T·√n. Consequences: (a)
  scales with size and precision and matches the SVD-rank convention, but is close to 10⁻¹² only for
  m ≈ 4500-8300 in f64 (1.6·10⁻¹⁵ at m = 7, 1.8·10⁻¹⁴ at m = 80), so small fits accept nearly
  dependent designs; (b) keeps today's decisions in f64 but is meaningless in double-double and
  ignores m; (c) is the most conservative (about 4·10⁻⁹ at m = 8300, n = 31, with the derived
  constant of Appendix A), rejecting designs that today succeed. A caller is free to pass 10⁻¹².
* **DP-2 (was OPEN-2), the constant in γ̃: (b) derive an explicit provable constant before anything
  ships; c = 1 is not used, not even as an engineering target.** Maintainer decision, relayed
  2026-12-06 (Q2b). Options considered: (a) c = 1 as an engineering target; (b) a provable constant
  derived from the Householder analysis for the algorithm specified here. Done in Appendix A: per
  reflector application γ_(5L+31); for the solve N_T = n(5m + 32) + 2, i.e. c = 5 + (32n + 2)/(mn)
  in γ̃_mn. Consequences, as foreseen: the `-BWD`, `-FWD` and `-RES` rows are proved (Error model);
  the `FullRank`/`IllConditioned` boundary 1/(2ε_T) moves down by a factor of about 5 (at m = 8300,
  n = 31 in f64 from 3.1·10⁹ to 6.3·10⁸), so more fits are flagged; every least-squares unit is
  about 5 times looser than with c = 1. The numerical check of Appendix A, as repeated by the 7.1 generator
  (corrected 2026-12-07), observed at most 0.162 of the per-reflector bound γ_(5L+31) (about 6
  times below it; 0.238 on the smaller matrices of the pytest subset), 0.0155 of the per-QR-column
  bound γ_(j(5m+31)), 0.00828 of the whole-solve bound γ_(n(5m+32)) and 0.227 of the
  back-substitution bound γ_k.
* **DP-3 (was OPEN-3), eigen-solver order cap: (a) a hard cap N = 64, `DimensionTooLarge` above.**
  Maintainer decision, relayed 2026-12-06 (Q3a). Options considered: (a) a hard cap; (b) no cap,
  bounds tested only up to 64; (c) a larger cap such as 128. Consequences: a sweep costs about 6n³
  operations, 1.6·10⁶ at n = 64, so a call costs 10⁷-2·10⁷ typically and at most 8·10⁷ (50
  sweeps); (b) would allow untested sizes and calls of 50 × 6n³ (6·10⁸ at n = 128, 5·10⁹ at
  n = 256); (c) would need its own rows.
* **DP-4 (was OPEN-4), the result of a rank-deficient solve: (a) the basic solution** (set-aside
  columns 0, their covariance NaN) with status `RankDeficient`; the minimum-norm solution is
  deferred. Maintainer decision, relayed 2026-12-06 (Q4a). Options considered: (a) the basic
  solution; (b) no solution, status only (x and outputs NaN), today's FerroAstro behaviour; (c) the
  minimum-norm solution by a complete orthogonal decomposition, deferred to a later ADR.
  Consequences: (a) gives the caller a usable fit of the accepted columns and the pivot order shows
  which were dropped, but a caller that ignores the status gets numbers; (b) cannot be misused but
  discards the diagnostic fit; (c) is the canonical answer but needs more code and its own bounds.

### Consequences
* Good: one backward-stable method with column pivoting and equilibration covers full-rank,
  ill-conditioned and rank-deficient designs and says which it was; weights and whitening reuse it.
* Good: Cholesky rows rest on proved bounds with explicit constants; the eigen-solver is relatively
  accurate on positive definite matrices and its bound is the published one.
* Good: no allocation; the raw residuals and the covariance come from the original data.
* Bad: about twice the work of the normal equations, plus about 50 % for recomputed column norms.
* Good: the least-squares backward error has an explicit constant derived line by line in this ADR
  (Appendix A), so the `-BWD`, `-FWD` and `-RES` rows are proved bounds, not engineering targets.
* Bad: that constant (about 5mn·u) is a worst-case count: in the check of Appendix A the largest
  observed error was 0.162 of the per-reflector bound (about 6 times below it; 0.238 on the
  smaller pytest matrices), 0.0155 of the per-QR-column bound (about 65 times), 0.00828 of the
  whole-solve bound and 0.227 of the back-substitution bound (measured by the 7.1 generator,
  corrected 2026-12-07); it lowers the `IllConditioned` boundary by about 5 against c = 1.
  The Jacobi bound keeps an empirical factor 8 and the covariance and GLS units stay first order;
  both are labelled, and a failure would be a golden-change with its reason.
* Bad: whitening by Cholesky is inaccurate for an ill-conditioned V (reported, not prevented); QR
  with column pivoting can miss a rank deficiency (Kahan), which only the condition estimate shows.

### Confirmation
Today, review of this ADR and of the draft requirements NUM-021 to NUM-026, API-005 and DEP-011;
the maintainer's decisions DP-1 to DP-4 are recorded (relayed 2026-12-06). Before 7.2, a
separate-context referee checks Appendix A line by line (it is the basis of the proved
least-squares rows), and the generator of 7.1 repeats its numerical check.
Before acceptance, the theorem and section numbers quoted from Higham 2002 are checked against the
second edition (the book was not opened while drafting; see More Information). With the
implementation: the generator and its pytest checks (TST-006, ROADMAP 7.1) before the vector file;
the vector file and golden tables (7.2) before any Rust; the tests citing NUM-021 to NUM-026 and
API-005 against the registered rows; `tools/check_layers.py` with the crate in L2 (DEP-005,
DEP-011); the wasm32 job building the crate in both feature sets; the LSQ digest set in the
`digest (aarch64)` job (NUM-026).

## Pros and Cons of the Options

### A. Least-squares method
* A1: good, backward stable, rank exposed, scale-invariant; bad, twice the work of A2.
* A2: good, fastest, simplest; bad, squares κ, loses the problem at κ ≈ u^(−1/2).
* A3: good, what the consumer has; bad, the rank test can miss dependencies.
* A4: good, the reliable rank; bad, an iterative SVD to write and bound.
* A5: good, no reflectors; bad, subtler stability, no gain.

### B. Weights
* B1: good, row-wise stable for stiff weights; V supported; bad, a sort, and V costs m³/3.
* B2: good, simple; bad, can be unstable for stiff weights.
* B3: good, stable for ill-conditioned V; bad, a generalized QR and more storage.

### C. Rank
* C1: good, scales with m and the precision; bad, a default the maintainer must accept.
* C2: good, the consumer's present behaviour; bad, wrong in double-double and for large m.
* C3: good, reveals Kahan-type rank; bad, more code.

### D. Condition estimate
* D1: good, O(n²), one path for every factor; bad, an estimate (a lower one).
* D2: good, exact up to rounding; bad, O(n³) and only with the inverse.
* D3: good, free; bad, can be exponentially wrong.

### E. Covariance
* E1: good, full matrix, the caller chooses the scaling; bad, an n×n slice.
* E2: good, smallest; bad, no correlations.
* E3: good, one number fewer; bad, wrong for true inverse-variance weights.

### F. Cholesky
* F1: good, proved componentwise bounds, failure column reported; bad, SPD only.
* F2: good, semidefinite; bad, a different question.
* F3: good, no square roots; bad, no gain here.

### G. Eigen-solver
* G1: good, relative accuracy for SPD, simple, published bounds; bad, O(n³) per sweep, n ≤ 64.
* G2: good, fastest for large n; bad, only absolute accuracy, more code.
* G3: good, best for SPD; bad, SPD only.

### H. Storage
* H1: good, no allocation, any size, works with `Vec`; bad, workspace sizing for the caller.
* H2: good, simple; bad, sizes fixed at compile time and large stack arrays.
* H3: good, ergonomic; bad, breaks no-alloc.

## More Information
Sources **opened** for this ADR (retrieved 2026-12-06):
* Demmel, J. & Veselić, K. 1992, "Jacobi's method is more accurate than QR", SIAM J. Matrix Anal.
  Appl. 13(4), 1204-1245, doi:10.1137/0613074 (DOI checked with Crossref); opened as the authors'
  LAPACK Working Note 15 (netlib.org/lapack/lawnspdf/lawn15.pdf, a paper, not LAPACK code), sha256
  ac46d5bd65fc5c644ff129f5feafa3275c23b348347ce3d184a2af750fc82ddf. Used: Section 1, Theorem 2.3,
  Algorithm 3.1 (rotation and stopping test), Theorem 3.2 (bound (3.3)), Corollary 3.4 (bound
  (3.5)), Theorem 3.11 (bound (3.12)), the arithmetic model (3.1), Section 7.4. The journal version
  was not opened; the working note's numbering is the one quoted.
* NIST Statistical Reference Datasets, linear least squares regression
  (itl.nist.gov/div898/strd/lls/lls.shtml): the list of the 11 data sets with their difficulty,
  parameters and observations; Longley.dat (sha256
  fc4b0c824f8f0b834eb8e7d1c4c7e0b3cebdd7987bcb085e8f5e1007582480ea) and Filip.dat (sha256
  403b34689e401d915cb28bd69311d3ca5c3007d88d3b670b00e3203042315072): the file format and the
  certified values. The generator of 7.1 pins every file's hash again.
* Not re-opened, cited as recorded in `tests/vectors/real-backends.toml`: Joldes, Muller & Popescu
  2017 and Lefèvre et al. 2023 (the double-double operation bounds).

Sources **cited but not opened while drafting** (DOIs checked with Crossref; the theorem numbers
must be checked before acceptance, see Confirmation): Higham, N. J. 2002, *Accuracy and Stability
of Numerical Algorithms*, 2nd ed., SIAM, doi:10.1137/1.9780898718027 (§2.2 and §3.1-3.4: the model,
γ_k and γ̃_k; Thm 7.5: van der Sluis; Thm 8.5: triangular systems; §10.1, Thms 10.3, 10.4, 10.7:
Cholesky; §14.2: triangular inversion; §15.3: Hager's estimator; §19.1-19.4, Lemma 19.3, Thm 19.4:
Householder QR and row-wise stability; §20.1-20.7, Thms 20.1, 20.3: least squares, the normal
equations, Kahan's matrix, backward error); Golub, G. H. & Van Loan, C. F. 2013, *Matrix
Computations*, 4th ed., Johns Hopkins (Alg. 5.1.1, §5.4); Businger, P. & Golub, G. H. 1965, Numer.
Math. 7(3), 269-276, doi:10.1007/BF01436084; van der Sluis, A. 1969, Numer. Math. 14(1), 14-23,
doi:10.1007/BF02165096; Hager, W. W. 1984, SIAM J. Sci. Stat. Comput. 5(2), 311-316,
doi:10.1137/0905023; Higham, N. J. 1988, ACM TOMS 14(4), 381-396, doi:10.1145/50063.214386 (the
paper; its Fortran codes were not read); Waldén, B., Karlson, R. & Sun, J.-G. 1995, Numer. Linear
Algebra Appl. 2(3), 271-286, doi:10.1002/nla.1680020308; Paige, C. C. 1979, SIAM J. Numer. Anal.
16(1), 165-171, doi:10.1137/0716012; Drmač, Z. & Bujanović, Z. 2008, ACM TOMS 35(2),
doi:10.1145/1377612.1377616; Rutishauser, H. 1966, Numer. Math. 9(1), 1-10,
doi:10.1007/BF02165223; Kahan, W. 1966, Canad. Math. Bull. 9(5), 757-801,
doi:10.4153/CMB-1966-083-2; Golub, G. H. & Reinsch, C. 1970, Numer. Math. 14(5), 403-420,
doi:10.1007/BF02163027; Longley, J. W. 1967, J. Amer. Statist. Assoc. 62(319), 819-841,
doi:10.1080/01621459.1967.10500896; Powell, M. J. D. & Reid, J. K. 1969 (Proc. IFIP Congress 1968)
and Cox, A. J. & Higham, N. J. 1998 (Numerical Analysis 1997, Pitman Research Notes 380), both
cited through Higham 2002, §19.4; Demmel, J. 1989 (cited through Higham 2002, Thm 10.7). No
implementation was read for this ADR: not LAPACK, LINPACK or EISPACK (whether or not permissively
licensed), not GSL, not Numerical Recipes, not the source of any Rust linear-algebra crate, and
not mpmath's sources (used only as a black box by the generator). The consumer's own solver was
read only to record the requirement (its sizes, outputs and present rank threshold).

Related: ADR-0001 (layers, growth rule), ADR-0002 (`Real`), ADR-0003 (vectors), ADR-0004 (clean
room), ADR-0008 (reproducibility rules), ADR-0009 and ADR-0010 (result-type pattern, termination
reporting, calibration model); ROADMAP step 7; requirements NUM-021 to NUM-026, API-005, DEP-011,
TST-006; issue #32 (the consumer requirement).

## Appendix A. The least-squares backward error, derived
Maintainer decision DP-2 (Q2b) asks for a provable constant for the algorithm specified in "Least
squares (A1)" before anything ships. This appendix derives it from the arithmetic model alone, so
that it can be checked line by line without Higham 2002 (which was not available while drafting;
the proof follows the usual arrangement of a Householder backward error analysis, and the Higham
numbers elsewhere in this ADR are pointers, not premises).

**Model.** u = 2⁻⁵³ (f64) or 10·2⁻¹⁰⁶ (double-double, which covers every registered operation
bound of `tests/vectors/real-backends.toml`: add and sub 3, mul 5, div and recip 9.8, sqrt 3.125, in
units of 2⁻¹⁰⁶, each proved for normalised double-word operands, which every backend result is).
For op ∈ {+, −, ×, ÷}, fl(x op y) = (x op y)(1 + δ) and fl(√x) = √x·(1 + δ) with |δ| ≤ u. Negation,
|x|, comparisons, the sign test, copying and multiplication by a power of two are exact. **(N)** No
operation underflows or overflows (in double-double, no low word is subnormal). For real p ≥ 1 with
pu < 1, γ_p = pu/(1 − pu); p need not be an integer.

**Lemma A1 (accumulating roundings).** Let I_p = [(1 − u)^p, (1 − u)^(−p)].
* (a) |δ| ≤ u implies 1 + δ ∈ I_1 and 1/(1 + δ) ∈ I_1. [(1 + u)(1 − u) ≤ 1 gives 1 + u ≤ (1 − u)⁻¹,
  and 1/(1 + u) ≥ 1 − u.]
* (b) z ∈ I_p and z' ∈ I_q imply zz' ∈ I_(p+q), 1/z ∈ I_p and √z ∈ I_(p/2). [The exponents add,
  change sign, halve.]
* (c) I_p is an interval containing 1. So if z_i ∈ I_p and t_i ≥ 0, not all 0, then
  Σt_iz_i/Σt_i ∈ I_p; and 1 + λ(z − 1) ∈ I_p for z ∈ I_p and λ ∈ [0, 1].
* (d) If p ≥ 1, pu < 1 and z ∈ I_p, then |z − 1| ≤ γ_p. [Bernoulli: (1 − u)^p ≥ 1 − pu for p ≥ 1,
  so (1 − u)^(−p) − 1 ≤ 1/(1 − pu) − 1 = γ_p, and 1 − (1 − u)^p ≤ pu ≤ γ_p.]
* (e) For p, q ≥ 1 with (p + q)u < 1: γ_p ≤ γ_q when p ≤ q; (1 + γ_p)(1 + γ_q) ≤ 1 + γ_(p+q),
  because (1 − pu)(1 − qu) ≥ 1 − (p + q)u, so γ_p + γ_q(1 + γ_p) ≤ γ_(p+q); 2γ_p ≤ γ_(2p);
  u ≤ γ_1; and (1 + γ_p)^r − 1 ≤ γ_(rp) for an integer r ≥ 1 with rpu < 1, because
  (1 − pu)^r ≥ 1 − rpu.

**Lemma A2 (sums in a fixed order).** (i) If s_1 = fl(a_1b_1) and s_i = fl(s_(i−1) + fl(a_ib_i)) for
i = 2, …, L, then s_L = Σ_i a_ib_iz_i with every z_i ∈ I_L: term 1 carries one product and L − 1
additions, term i ≥ 2 one product and L − i + 1 additions. So |s_L − Σ_i a_ib_i| ≤ γ_L·Σ_i|a_ib_i|,
and s_L/Σa_ib_i ∈ I_L when every a_ib_i ≥ 0 (A1(c)). (ii) If s_0 = c and
s_j = fl(s_(j−1) − fl(a_jb_j)) for j = 1, …, q, write s_j = (s_(j−1) − a_jb_j(1 + ε_j))(1 + δ_j).
Forward form: s_q = c·z_0 − Σ_j a_jb_jz_j with z_0 ∈ I_q and z_j ∈ I_(q−j+2) ⊂ I_(q+1). Backward
form: dividing the j-th relation by Π_(l≤j)(1 + δ_l) and summing (it telescopes),
s_q·w_0 = c − Σ_j a_jb_jw_j with w_0 = 1/Π_(l≤q)(1 + δ_l) ∈ I_q and w_j = (1 + ε_j)/Π_(l<j)(1 + δ_l)
∈ I_j. The residual b − Ax̂ uses (ii) forward with q = n: error at most γ_(n+1)(|b| + |A||x̂|).

**Lemma A3 (the norm).** Let x ∈ ℝ^L be nonzero floating-point numbers, σ = ‖x‖₂, M = max_i|x_i|
(exact), q_i = fl(x_i/M), Ŝ the sum of fl(q_i·q_i) in the order of A2(i), σ̂ = fl(fl(√Ŝ)·M). Then
**σ̂/σ ∈ I_(p_σ), p_σ = (L + 6)/2.** [fl(q_i·q_i) = (x_i/M)²(1 + δ)²(1 + δ'), a factor in I_3; the
sum adds at most L − 1 factors, so every term carries a factor in I_(L+2) and, the terms being
≥ 0, Ŝ/S ∈ I_(L+2) with S = σ²/M² (A1(c)); the square root halves the exponent and adds one
rounding, the product by M one more: (L + 2)/2 + 2.]

**Lemma A4 (one reflector application).** Let x ∈ ℝ^L (L = m − k + 1) be the computed pivot column at
step k, rows k..m, x ≠ 0, s_x = sign(x_1) (sign(0) = +1), σ = ‖x‖₂, v = x + s_xσe_1,
β = 1/(σ|v_1|) and P = I − βvvᵀ. As vᵀv = 2σ² + 2σ|x_1| = 2σ|v_1|, β = 2/vᵀv: P is symmetric and
orthogonal, Px = −s_xσe_1, and β‖v‖₂² = 2. The algorithm computes σ̂ (A3), v̂_1 = fl(x_1 + s_xσ̂),
v̂_i = x_i (i ≥ 2), β̂ = fl(1/fl(σ̂·|v̂_1|)), and for a column y ∈ ℝ^L (rows k..m of another
remaining column, or of b) ŝ = fl(v̂ᵀy) (A2(i)), t̂ = fl(β̂·ŝ), ŷ'_i = fl(y_i − fl(t̂·v̂_i)).
**Claim:** ‖ŷ' − Py‖₂ ≤ γ_(5L+31)‖y‖₂, and the stored pivot column −s_xσ̂e_1 satisfies
‖−s_xσ̂e_1 − Px‖₂ ≤ γ_(p_σ)‖x‖₂ ≤ γ_(5L+31)‖x‖₂.
1. v̂_1 = v_1(1 + ε_1) with 1 + ε_1 ∈ I_(p_σ+1). [x_1 and s_xσ̂ have the same sign, so
   |x_1 + s_xσ̂| = |x_1| + σ̂, and (|x_1| + σ̂)/(|x_1| + σ) = 1 + λ(σ̂/σ − 1) with
   λ = σ/(|x_1| + σ) ∈ (0, 1], in I_(p_σ) by A3 and A1(c); the addition adds I_1.] Let
   p_1 = p_σ + 1 = (L + 8)/2; |ε_1| ≤ γ_(p_1).
2. β̂ = β(1 + ε_β) with 1 + ε_β = (1 + δ_b)/[(1 + δ_a)·(σ̂/σ)·(1 + ε_1)], δ_a and δ_b the roundings
   of the product and the quotient. [β̂ = (1 + δ_b)/(σ̂|v̂_1|(1 + δ_a)) and β = 1/(σ|v_1|).]
3. Let w = βv(vᵀy), so Py = y − w, and ŵ_i = fl(t̂·v̂_i). By A2(i), ŝ = v̂ᵀy + e_s with
   |e_s| ≤ γ_L‖v̂‖₂‖y‖₂, and ŵ_i = β̂ŝ(1 + δ_t)v̂_i(1 + δ_i) = βv_i(1 + g_i)ŝ, where
   1 + g_i = (1 + ε_β)(1 + δ_t)(1 + δ_i)·v̂_i/v_i (g_i = 0 when v_i = 0, as then ŵ_i = w_i = 0).
   For i = 1 the factor 1 + ε_1 cancels: 1 + g_1 = (1 + δ_b)(1 + δ_t)(1 + δ_1)/[(1 + δ_a)(σ̂/σ)]
   ∈ I_(p_σ+4). For i ≥ 2, v̂_i = v_i and 1 + g_i ∈ I_(4+p_σ+p_1) = I_(L+11). So |g_i| ≤ γ_(L+11)
   for every i (A1(d), (e)).
4. ŵ_i − w_i = βv_iE_i with E_i = g_iŝ + (v̂ − v)ᵀy + e_s and (v̂ − v)ᵀy = ε_1v_1y_1. With
   ‖v̂‖₂ ≤ (1 + γ_(p_1))‖v‖₂ and |ŝ| ≤ (1 + γ_L)‖v̂‖₂‖y‖₂, |E_i| ≤ ‖v‖₂‖y‖₂·X where
   X = γ_(L+11)·Y + (Y − 1), Y = (1 + γ_L)(1 + γ_(p_1)) ≤ 1 + γ_(L+p_1) (A1(e)). Hence
   X ≤ (1 + γ_(L+11))(1 + γ_(L+p_1)) − 1 ≤ γ_(2L+11+p_1) = γ_((5L+30)/2).
5. ‖ŵ − w‖₂ = β(Σ_i v_i²E_i²)^(1/2) ≤ β‖v‖₂²‖y‖₂X = 2X‖y‖₂ ≤ γ_(5L+30)‖y‖₂ (A1(e)).
6. ŷ'_i = (y_i − ŵ_i)(1 + δ'_i), so ŷ' − Py = (w − ŵ) + diag(δ')(y − ŵ), with
   ‖y − ŵ‖₂ ≤ ‖Py‖₂ + ‖ŵ − w‖₂ = ‖y‖₂ + ‖ŵ − w‖₂. Hence
   ‖ŷ' − Py‖₂ ≤ [(1 + u)(1 + γ_(5L+30)) − 1]‖y‖₂ ≤ γ_(5L+31)‖y‖₂ (A1(e), u ≤ γ_1).
7. Pivot column: Px = −s_xσe_1 and |σ̂ − σ| ≤ γ_(p_σ)σ (A3, A1(d); p_σ ≥ 7/2).

To first order the claim reads ‖ŷ' − Py‖₂ ≤ (5L + 31)u‖y‖₂: twice (β‖v‖₂² = 2) the sum of L + 11
(β̂ and v̂_i: two norms, the formation of v̂_1 and four roundings), L (the inner product) and
(L + 8)/2 (v̂_1 inside the inner product), plus 1 (the subtraction).

**Lemma A5 (a sequence of orthogonal steps).** Let P_1, …, P_r be orthogonal, ẑ_0 = z and
ẑ_l = P_lẑ_(l−1) + f_l with ‖f_l‖₂ ≤ δ‖ẑ_(l−1)‖₂. Then ẑ_r = P_r⋯P_1(z + Δz) with
‖Δz‖₂ ≤ ((1 + δ)^r − 1)‖z‖₂; with δ = γ_K this is at most γ_(rK) (A1(e)). [‖ẑ_l‖₂ ≤ (1 + δ)‖ẑ_(l−1)‖₂,
so ‖f_l‖₂ ≤ δ(1 + δ)^(l−1)‖z‖₂; ẑ_r = P_r⋯P_1z + Σ_l P_r⋯P_(l+1)f_l, so take
Δz = Σ_l P_1ᵀ⋯P_lᵀf_l, and Σ_l δ(1 + δ)^(l−1) = (1 + δ)^r − 1.]

**Lemma A6 (back substitution; the analogue of Higham 2002, Thm 8.5).** For R̂ upper triangular of
order k with nonzero diagonal and the order of "Least squares" (row i: s = c_i,
s ← fl(s − fl(r_ij·x_j)) for j = i + 1, …, k, x_i = fl(s/r_ii)), the computed x̂ satisfies
(R̂ + ΔR)x̂ = c with |ΔR| ≤ γ_k|R̂| entrywise. [Row i has q = k − i terms; x̂_i = s_q(1 + δ)/r_ii, so
by A2(ii) backward, r_iix̂_i·w_0/(1 + δ) + Σ_j r_ijx̂_jw_j = c_i with w_0/(1 + δ) ∈ I_(q+1) and
w_j ∈ I_j ⊂ I_q; q + 1 ≤ k, so every factor is within γ_k of 1 (A1(d)).]

**Theorem A7 (backward error of the least-squares solve).** Let m be the rows in the factorization
(the rows of positive weight), n the columns, k ≤ n the accepted pivots, A_s and b the exactly
weighted, equilibrated design and data, and **N_T = n(5m + 32) + 2**. If (N) holds and N_T·u < 1,
the computed x̂_s minimises ‖(A_s + ΔA)y − (b + Δb)‖₂ over the k accepted columns, with
**‖Δa_j‖₂ ≤ γ_(N_T)‖a_j‖₂** for each accepted column and **‖Δb‖₂ ≤ γ_(N_T)‖b‖₂**; hence
‖ΔA‖₂ ≤ ‖ΔA‖_F ≤ γ_(N_T)‖A_s‖_F ≤ ε_T‖A_s‖₂ and ‖Δb‖₂ ≤ ε_T‖b‖₂ with ε_T = √n·γ_(N_T).
1. Weights: every computed weighted entry is fl(fl(√w_i)·a_ij) = √w_i·a_ij·z with z ∈ I_2, so the
   computed design Ã and data b̃ differ from A_s and b by at most γ_2 relatively in every entry,
   hence in every column norm (without weights, Ã = A_s and b̃ = b). Row sorting, column swaps and
   the power-of-two equilibration are exact.
2. Let P_l be the exact reflector of Lemma A4 for the computed pivot column of step l, acting on
   rows l..m (the identity on rows 1..l − 1), and Q = P_1⋯P_k, orthogonal. The column that becomes
   pivot j is transformed at steps 1..j (j − 1 times as another column, once as the pivot); at each
   step rows 1..l − 1 are untouched by both the algorithm and P_l, and on rows l..m Lemma A4 gives
   an error at most γ_(5L+31) ≤ γ_(5m+31) times the column's norm. After step j its rows j + 1..m
   are exact zeros, which every later P_l leaves unchanged, as does the algorithm. By Lemma A5 the
   final column j of R̂ (with its zeros) is Qᵀ(ã_j + Δ_j), ‖Δ_j‖₂ ≤ γ_(j(5m+31))‖ã_j‖₂ ≤
   γ_(n(5m+31))‖ã_j‖₂, and the transformed data are ĉ = Qᵀ(b̃ + Δ_b), ‖Δ_b‖₂ ≤ γ_(n(5m+31))‖b̃‖₂.
3. The accepted pivots are nonzero (|r_kk| > τ_r|r_11| ≥ 0), so Lemma A6 applies to the leading k×k
   block R̂_11: (R̂_11 + ΔR)x̂_s = ĉ_(1..k) with |ΔR| ≤ γ_k|R̂_11|, so ‖ΔR e_j‖₂ ≤ γ_n‖r̂_j‖₂ =
   γ_n‖ã_j + Δ_j‖₂ ≤ γ_n(1 + γ_(n(5m+31)))‖ã_j‖₂.
4. Put ΔÃ = [Δ_j] + Q[ΔR; 0]. Then Qᵀ(Ã_k + ΔÃ) = [R̂_11 + ΔR; 0] and
   ‖(Ã_k + ΔÃ)y − (b̃ + Δ_b)‖₂ = ‖[(R̂_11 + ΔR)y − ĉ_(1..k); −ĉ_(k+1..m)]‖₂ ≥ ‖ĉ_(k+1..m)‖₂, with
   equality at y = x̂_s: x̂_s is a least-squares solution of the perturbed problem. Its columns
   satisfy ‖Δã_j‖₂ ≤ [γ_(n(5m+31)) + γ_n(1 + γ_(n(5m+31)))]‖ã_j‖₂ ≤ γ_(n(5m+32))‖ã_j‖₂ (A1(e)).
5. Relative to A_s and b (step 1): ‖ã_j − a_j + Δã_j‖₂ ≤ [γ_2 + γ_(n(5m+32))(1 + γ_2)]‖a_j‖₂ ≤
   γ_(n(5m+32)+2)‖a_j‖₂ = γ_(N_T)‖a_j‖₂, and likewise ‖Δb‖₂ ≤ γ_(n(5m+31)+2)‖b‖₂ ≤ γ_(N_T)‖b‖₂.
   Every γ subscript used is at most N_T, so N_T·u < 1 makes every step valid.

To first order ‖Δa_j‖₂/‖a_j‖₂ ≤ N_T·u ≈ 5mn·u, that is Higham's γ̃_mn with
c = 5 + (32n + 2)/(mn).

**What the constant does not use.** It bounds every column length L by m, every column by n
reflectors (column j sees only j) and adds the worst cases of all roundings without cancellation;
a count with Σ_(l≤j)(5(m − l + 1) + 31) would be smaller by about 5n²/2 in N_T, and a count against
the exact reflector of the computed v̂ (whose β error is one norm, not two) would give about 3L per
reflector. Neither is claimed here. (N) is an assumption of the bound: the solver does not detect
underflow, so the generator of 7.1 checks that the calibration model sees none on every
registered row. In the norm pass an underflowed square would be harmless (S ≥ 1, as the largest
term is exactly 1), but elsewhere a gradual underflow adds an absolute error that the relative
model does not cover.

**When N_T·u < 1 fails, and the consumer's sizes.** The solver uses ε_T only when N_T·u ≤ 1/2 and
otherwise sets ε_T = +∞ (status `IllConditioned` for a full-rank solve, never `FullRank`). At
m = 12 500, n = 31, N_T = 1 938 494 and N_T·u = 2.2·10⁻¹⁰ in f64, 2.4·10⁻²⁵ in double-double; f64
would need mn above about 9·10¹⁴ to fail. ε_T: 8.0·10⁻¹⁰ (f64) and 8.8·10⁻²⁵ (double-double) at
m = 8300; 1.2·10⁻⁹ and 1.3·10⁻²⁴ at m = 12 500.

**Numerical check (evidence, not proof).** *Corrected 2026-12-07: the figures below are those of
the check as ROADMAP 7.1 added it to the generator (`tools/vectors_gen/lsq_appendix.py`,
`vectors_gen lsq-appendix-a`), which replace the figures of the drafting script.* The algorithm is
run in binary64 exactly as specified (the calibration model's QR, Python floats, round to nearest
even, correctly rounded square root), and every computed quantity is compared in mpmath at 256 bits
with the exact reflectors of the computed pivot columns: matrices with seeded uniform entries in
[−1, 1) (in place of the drafting script's Gaussian ones) 20×5, 100×10, 512×31 and 2000×31; the
monomials t⁰..t¹⁰ at 82 points of [−9, −3] (a Filip-like design); trend plus harmonics 2000×31
with two nearly equal frequency pairs; rows scaled by weights over 10^(±12), sorted and reversed
(200×8); Kahan's matrix of order 30; 1000×6 columns of nearly equal entries (the worst case for the
recursive sums); 1500×8 entries 1 + k·2⁻⁵² of alternating sign; pivot columns with x_1 = 0; and the
worst of 200 seeded 12×4 matrices with entries from {±1, ±(1 + 2⁻⁵²), ±(1 − 2⁻⁵³), ±3, ±1/3}.
Largest observed/bound ratios: one reflector application (`step`) against γ_(5L+31), **0.162** (the
nearly equal columns; **0.238** for the 200×6 nearly equal columns of the pytest subset); the pivot
column (`pivot`) against γ_(5L+31), 0.0337; QR column j (`qr_col`) against γ_(j(5m+31)),
**0.0155**; Δb (`b`) against γ_(n(5m+31)), 0.0131; back substitution (`backsub`, the
Oettli–Prager componentwise backward error) against γ_k, 0.227; the whole solve (`ls_total`),
(‖Δ_j‖₂ + ω‖r̂_j‖₂)/‖a_j‖₂ against γ_(n(5m+32)), **0.00828** (with the equilibration as corrected;
`vectors_gen lsq-verify` checks these figures against the `adr-figures` block). No ratio came near 1; the generator's
tests fail if one reaches it. (The drafting script had reported 0.16, 0.034, 0.016, 0.015, 0.23
and 0.0081.)
