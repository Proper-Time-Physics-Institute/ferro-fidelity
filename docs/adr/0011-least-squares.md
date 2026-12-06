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
  literature leaves a constant unspecified, the constant chosen here is labelled an engineering
  target.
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
confirm a citation, it is marked so again in place.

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
  that every operation they perform is a basic operation or a square root covered by u.
* γ̃_k = c·k·u / (1 − c·k·u) is Higham's notation for "a small integer constant c whose exact value
  is unimportant" (§3.4). Where a theorem below is stated with γ̃, the registered rows take
  **c = 1 as an engineering target**, not a proved constant (OPEN-2); rows with proved constants say
  so. c also fixes the `FullRank`/`IllConditioned` boundary through ε_T.
* Domain of the stated bounds: no underflow or overflow in the computation. The double-double
  backend loses relative accuracy where the low word becomes subnormal (below about 2⁻⁹⁶⁹), so its
  bounds are stated for data whose nonzero entries, after the power-of-two scalings below, lie in
  [2⁻⁴⁰⁰, 2⁴⁰⁰]; the tests use [2⁻⁶⁰, 2⁶⁰], as the backend's own property tests.

For scale: m = 512, n = 31 gives γ_mn ≈ 1.8·10⁻¹² (f64) and 2.0·10⁻²⁷ (double-double).

### Least squares (A1; NUM-021)
**Equilibration.** Column j of A (after the row weights) is multiplied by d_j = 2^(−e_j), the power
of two nearest to 1/‖a_j‖₂ (rounded down in the exponent on a tie), so the scaled columns have
norms in [1/√2, √2). A power-of-two scaling is exact (no rounding and no change of significand), so
the computed factorization of A_s = A D is the computed factorization of A with every column scaled
exactly, and the bounds below are stated for A_s and the scaled unknowns D⁻¹x. By van der Sluis
(1969; Higham 2002, Thm 7.5), exactly equal column norms would put κ₂(A_s) within a factor √n of the
smallest condition number over all column scalings; with norms in [1/√2, √2), whose ratio is below
2, the factor is **2√n**, and the scaling makes the rank test scale-invariant. A
zero column is not scaled (d_j = 1) and is set aside by the rank test.

**Factorization.** For k = 1, 2, …: (1) recompute the 2-norms of the remaining columns k..n over
rows k..m (a two-pass scaled sum of squares: the largest |entry| first, then the sum of squares of
the entries divided by it, in row order, so it can neither overflow nor underflow for the domain
above); (2) choose the column with the largest norm, the lowest index on ties, and swap it to
position k (Businger & Golub 1965); (3) rank test (C1, below); (4) form the Householder reflector
I − βvvᵀ with the sign that avoids cancellation, v_1 = x_1 + sign(x_1)‖x‖₂ (sign(0) = +1), β = 2/vᵀv
(Higham 2002, §19.1; Golub & Van Loan 2013, Alg. 5.1.1); apply it to the remaining columns and to b.
Norms are recomputed rather than downdated: downdating saves O(mn²/2) operations but its
cancellation is a documented source of wrong rank decisions (Drmač & Bujanović 2008); recomputation
also keeps the pivot order a function of computed values only. Then x̂_s = R_s⁻¹(Qᵀb)₁..k by back
substitution, x̂ = P D x̂_s, and the residuals r̂ = b − Ax̂ are recomputed from the **original** A and
b (not from the transformed b), so they are the residuals of the returned x̂; rss = ‖r̂‖₂² (weighted
in the whitened norm when weights are given).

**Stated bounds.**
* **Backward error (Higham 2002, Thm 20.3, from Thm 19.4 and Lemma 19.3; column permutations and
  power-of-two scalings are exact):** the computed x̂_s is the exact least-squares solution of
  min ‖(A_s + ΔA)y − (b + Δb)‖₂ with ‖Δa_j‖₂ ≤ γ̃_mn‖a_j‖₂ for every column j and
  ‖Δb‖₂ ≤ γ̃_mn‖b‖₂. Normwise, ‖ΔA‖₂ ≤ ‖ΔA‖_F ≤ γ̃_mn‖A_s‖_F ≤ √n·γ̃_mn‖A_s‖₂. Define
  **ε_T = √n·γ_mn** (c = 1).
* **Forward error (Wedin; Higham 2002, Thm 20.1):** if A_s has full rank and κ₂(A_s)·ε < 1, a
  perturbation with ‖ΔA‖₂ ≤ ε‖A_s‖₂, ‖Δb‖₂ ≤ ε‖b‖₂ changes the solution and residual by

    ‖y − x_s‖₂/‖x_s‖₂ ≤ κ₂ε/(1 − κ₂ε) · (2 + (κ₂ + 1)·‖r‖₂/(‖A_s‖₂‖x_s‖₂)),
    ‖s − r‖₂/‖b‖₂ ≤ (1 + 2κ₂)·ε,   with κ₂ = κ₂(A_s).

  With ε = ε_T this is **W_x** (the unit of the forward-error rows) and **W_r** (the first term of
  the residual unit U_r below). The κ₂² term
  multiplies the relative residual: on a consistent problem (r = 0) the error is O(κ₂u), otherwise
  O(κ₂²u·‖r‖/(‖A‖‖x‖)); this is a property of the problem, not of the method.
* **Residual of the returned solution (derived here).** Let y = x̂_s be the exact solution of the
  perturbed problem, s = (b + Δb) − (A_s + ΔA)y its residual and r = b − A_s x_s the exact one. The
  residual of the returned x̂ in exact arithmetic is b − A_s y = s − Δb + ΔA·y, so
  r(x̂) − r = (s − r) − Δb + ΔA·y and ‖r(x̂) − r‖₂ ≤ (1 + 2κ₂)ε_T‖b‖₂ + ε_T‖b‖₂ + ε_T‖A_s‖₂‖x̂_s‖₂.
  Forming b − Ax̂ in floating point adds at most γ_(n+1)(|b| + |A||x̂|) componentwise (Higham 2002,
  §3.1, inner products), and ‖ |A_s||x̂_s| ‖₂ ≤ ‖A_s‖_F‖x̂_s‖₂ ≤ √n‖A_s‖₂‖x̂_s‖₂ (A x̂ = A_s x̂_s
  exactly, D being powers of two). Hence the unit of the residual rows, to first order,

    **U_r = (2 + 2κ₂)·ε_T‖b‖₂ + ε_T‖A_s‖₂‖x̂_s‖₂ + γ_(n+1)(‖b‖₂ + √n‖A_s‖₂‖x̂_s‖₂)**,

  on ‖r̂ − r‖₂ (absolute; in the weighted or whitened norm when the problem is). The ‖A_s‖‖x̂_s‖
  terms dominate when ‖A_s‖₂‖x_s‖₂ ≫ ‖b‖₂, as for Filip (8.4·10⁷ against 7.7).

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
index workspace). **Why sorting (B1 over B2):** with weights spanning many orders of magnitude,
column-pivoted Householder QR is row-wise backward stable when the rows are sorted by decreasing
norm (or pivoted), and can be unstable otherwise (Powell & Reid 1969; Cox & Higham 1998, cited
through Higham 2002, §19.4; the section number could not be confirmed by the referee and is **to be
verified against the 2nd edition**, as are the claims attributed to these two papers, which were not
opened). Their row-wise bound involves a growth factor that is exponential in
n in the worst case and small in practice; this ADR therefore registers the stiff-weight rows as
engineering targets (below), not as proved bounds.

**Full observation covariance** V (m×m, symmetric positive definite; the upper triangle is read):
V = R_VᵀR_V by F1, then R_Vᵀ[Ã, b̃] = [A, b] by forward substitution, then A1 on [Ã, b̃]. The
residuals are reported both whitened (r̃ = b̃ − Ãx̂, whose ‖r̃‖₂² is the χ² of the fit) and raw
(b − Ax̂, from the original data). Overflow in the whitening (R_V⁻ᵀ applied to A or b) is detected
by the finiteness checks below and reported as `Overflow`. Cost m³/3 + m²n + O(m²) operations and m² storage, so it is for
small m (hundreds); a caller with a banded or block-diagonal V should whiten itself. A Cholesky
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

which adds to the QR's. ε_W bounds each column; as for ε_T = √n·γ_mn, moving it to the 2-norm of
the n-column matrix costs √n (‖ΔÃ‖₂ ≤ ‖ΔÃ‖_F ≤ ε_W‖Ã‖_F ≤ √n·ε_W‖Ã‖₂), while the data b̃ is a single
column and needs no √n. So the GLS rows use **ε_G = ε_T + √n·ε_W** in place of ε_T in the `-BWD`
unit (backward error measured on the exact whitened problem), in W_x and in the ‖A_s‖₂‖x̂_s‖₂ terms
of U_r, and ε_T + ε_W in the ε‖b‖₂ terms of U_r (the residual rows measure the whitened residual). The oracle computes κ₂(V) and cond₂(R_Vᵀ) exactly. On the f64 AR(1)
rows with m = 64 (ε_T = 5.7·10⁻¹⁴): ρ = 0.5, κ₂(V) = 9.0, ε_W = 2.3·10⁻¹¹; ρ = 0.9, κ₂(V) = 319,
ε_W = 8.3·10⁻¹⁰; **ρ = 0.999, κ₂(V) = 1.25·10⁵, cond₂(R_Vᵀ) = 351, ε_W = 3.3·10⁻⁷**; with n = 4,
ε_G = 4.7·10⁻¹¹, 1.7·10⁻⁹ and **6.5·10⁻⁷** for the three ρ. ε_W is dominated by
term (i), which is pessimistic by the factors √(m/2)·m. Comparing instead with the exact solution of
the implementation's own computed whitened problem would allow ε_T alone, but would leave the
whitening itself unchecked; this ADR keeps the comparison with the exact GLS solution and the
derived ε_W, which is a true first-order statement. The result reports κ̂₁(R_V) (D1) so the caller
can see an ill-conditioned V.
**B3 rejected for now:** Paige's method is stable for ill-conditioned V but needs a generalized QR
and more storage; no consumer use needs it yet.

### Rank and statuses (C1; NUM-022)
The rank test is applied at step (3) of the factorization: pivot k is accepted when
|r_kk| > τ_r·|r_11| (|r_11| is the largest column norm of A_s, in [1/√2, √2)), otherwise the
factorization stops with rank k − 1 and the remaining columns are **set aside**: their coefficients
are 0 (the basic solution; OPEN-4), their covariance rows and columns NaN, and their indices are the tail of
the reported pivot order. A zero design (|r_11| = 0) has rank 0. Default τ_r = max(m, n)·EPSILON
(1.8·10⁻¹² for m = 8300 in f64; close to FerroAstro's 10⁻¹² only for m ≈ 4500-8300, see OPEN-1); the caller may set any τ_r ≥ 0; NaN
or negative is replaced by the default and +∞ makes every design rank 0 (documented). The status:

* `FullRank`: k = n and κ̂₁·ε_T < 1/2.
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
could be absorbed silently (a Jacobi ζ = ∞, giving t = 0) is handled explicitly (below). A final
scan guarantees that no `FullRank`, `IllConditioned`, `RankDeficient`, `Factored` or `Converged`
result carries a non-finite output (the NaN entries of set-aside columns excepted, as stated).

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
Input: a symmetric n×n matrix (upper triangle read, the slice overwritten), n ≤ **N = 64** (OPEN-3)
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
* **Proved constants:** the Cholesky rows (Thms 10.3, 10.4, 10.7 with γ_(n+1) and γ_(3n+1)) and the
  first-order Jacobi relative bound (Cor. 3.4, with the empirical factor 8 named in the row).
* **Engineering targets:** every row built on γ̃ with c = 1 (least-squares backward and forward
  errors, residuals, covariance, the GLS rows with ε_W), the `-SIGMA` rows (first order, built on
  W_C and on a linearisation of √C_jj, so not a proved bound), the stiff-weight rows, the absolute Jacobi rows, the condition
  estimator's ratio, the sweep counts and the operation counts.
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

**Test families** (the ADR fixes the families and sizes; the generator fixes the entries):
* `WELL`: A = U·diag(σ)·Vᵀ with U, V products of Householder reflectors from fixed vectors,
  σ geometric with κ₂ = 10, 10⁴, 10⁸ (f64 and double-double) and 10¹² , 10²⁰ (double-double),
  m×n = 20×5, 100×10, 512×31; consistent (r = 0) and inconsistent (‖r‖/‖b‖ = 10⁻³ and 0.5) data.
* `GRADED`: the WELL matrices with columns scaled by 2^(±40) (tests equilibration: errors must not
  grow) and with rows scaled by weights spanning 10^(±12) (stiff weights; Powell & Reid's ordering
  issue), each with sorted and reverse-sorted row order.
* `NEARRANK`: σ_min/σ_max = 10·τ_r and τ_r/10 (expected full rank and rank n − 1).
* `RANKDEF`: integer matrices with an exact dependency (a column the sum of two others, a duplicate
  column, a zero column, m_used < n by zero weights): exact rank from rational arithmetic.
* `KAHAN`: Kahan's matrix (n = 30, with the usual small diagonal perturbation that keeps its column
  order under pivoting, its parameter chosen so that σ_min is below τ_r while every pivot is above
  it): registers that C1 reports full rank and that the status is `IllConditioned`.
* `TRENDHARM`: columns 1, t, t², sin ν_i t, cos ν_i t (i = 1..14, two pairs of nearly equal
  frequencies), n = 31, t on a uniform binary64 grid in [−1, 1], ν_i binary64 with |ν_i t| ≤ 10³;
  the consumer's shape, generic. Sizes **m = 512** and **m = 12 500** (the consumer's largest). The
  design is not tabulated: each entry is RN₅₃(sin ν_i t_j) or RN₅₃(cos ν_i t_j), which the Rust test
  forms as the leading word of the double-double `sin`/`cos`, and the generator checks that every
  correctly rounded value lies farther from a binary64 rounding boundary than the registered
  double-double sin/cos error bound for its argument, so both sides get the same binary64 numbers
  (an entry that fails the check is reported and the frequency set changed). The m = 12 500 row
  registers the status, rank, κ̂₁ ratio, `-FWD`, `-RES` and `-OPS` (no `-BWD`: m > 128); its
  threshold κ̂₁ for `IllConditioned` is 1/(2ε_T) ≈ 2.1·10⁹ in f64.
* `NIST`: the NIST StRD linear regression data sets, public domain, with NIST's certified values
  (estimates, their standard deviations, the residual standard deviation, R²; computed by NIST in
  500-digit arithmetic and given to 15 digits): **Norris** (lower difficulty; 2 parameters, 36
  observations), **Pontius** (lower; 3, 40), **NoInt1** (average; 1, 11, no intercept), **NoInt2**
  (average; 1, 3), **Filip** (higher; 11, 82; a degree-10 polynomial), **Longley** (higher; 7, 16;
  Longley 1967), **Wampler1** to **Wampler5** (higher; 6, 21; a degree-5 polynomial; **Wampler1 and Wampler2
  are exact fits**, with certified residual standard deviation 0). The generator downloads each `.dat` file, pins its SHA-256, and
  checks that its own 45-digit solution of the exact decimal data rounds to NIST's 15 certified
  digits. **Filip in f64** (computed for this ADR in mpmath from the binary64 design): κ₂(A_s) =
  5.2·10⁹, ε_T = 3.3·10⁻¹³, κ₂ε_T = 1.7·10⁻³, ‖r‖₂ = 0.028, ‖A_s‖₂‖x_s‖₂ = 8.4·10⁷, ‖b‖₂ = 7.7.
  Rank: every |r_kk| ≥ σ_min(A_s) and |r_11| ≤ ‖A_s‖₂, so |r_kk|/|r_11| ≥ 1/κ₂ = 1.9·10⁻¹⁰, far above
  τ_r = 1.8·10⁻¹⁴: rank 11. Status: κ̂₁ ≤ κ₁(R_s) ≤ n·κ₂ = 5.7·10¹⁰ (up to rounding), so
  κ̂₁ε_T ≤ 0.019 < 1/2: **`FullRank`**. Bound (with c = 1, OPEN-2): W_x = 6.5·10⁻³ (the κ₂² residual term
  contributes 1.7 of the factor 3.7), so the stated bound assures about two digits of D⁻¹x in f64; the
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
  1, 2 and 64.
* **Behaviour** (exact rows): NaN or ±∞ in A, b, a weight or V; m or n zero; wrong slice lengths; a
  negative weight; a workspace one short; all-zero design; Wampler1's zero residual (s² = 0, dof
  15); m = n square; m < n; n = 65 eigenproblem; a sweep cap of 1; overflow (entries near 2¹⁰⁰⁰
  whose squares or products overflow, a residual above 10¹⁵⁴ in f64, a whitening that overflows, a
  Jacobi matrix whose update overflows) giving `Overflow`; a Jacobi pair with ζ = ∞.

**Per row** (f64 and double-double; ids `LSQ-F64-…` and `LSQ-DD-…`): the status
(`LSQ-STATUS-MISMATCHES`, a count that must be 0) and the rank; `-BWD`: the normwise backward
error of x̂ (Waldén, Karlson & Sun 1995; Higham 2002, §20.7) in units of ε_T, bound 1 (for m ≤ 128,
where the oracle can afford the m×(n + m) singular values); `-FWD`: ‖D⁻¹(x̂ − x)‖₂/‖D⁻¹x‖₂ in units
of W_x, bound 1; `-RES`: ‖r̂ − r‖₂ in units of U_r (derived above), bound 1; `-COV`: in units of
W_C, bound 1; `-COND`: κ̂₁/κ₁(R_s), target in [1/10, 1 + 2n·γ_n]; `-SIGMA` (**engineering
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
residual 2mn; covariance 2n³/3; Cholesky n³/3; whitening m³/3 + m²n; Jacobi 12n per rotation with
vectors (6n without). Counting the division of the norm pass in F is what keeps the margin honest:
without it, F would be 3mn² and the true count about 1.17·F, leaving 7 % for everything of lower
order; with it, the 25 % margin covers only the O(m + n²) terms (reflector formation, back
substitution, estimator, sorting), and the additive 64(m + n²) covers small problems where those
dominate. Timing is not registered (no benchmark gate).

**Digest set LSQ** (ROADMAP 7.7): every entry point on every family and behaviour case, f64 and
double-double, hashing every output and result field.

### Differences from FerroAstro's current solver
FerroAstro's solver (unpivoted Householder QR on columns divided by their norms, a relative pivot
threshold of 10⁻¹² and an error for any degenerate design) will not be reproduced bit for bit:
* **Column pivoting.** The order of elimination differs, so the coefficients differ in the last bits
  (both within the stated bounds); results are not bit-identical to today's.
* **Power-of-two scaling** instead of division by the column norm: no rounding in the scaling, norms
  in [1/√2, √2) instead of 1.
* **Rank deficiency** returns a status and, pending OPEN-4 below, the basic solution, where FerroAstro
  returns an error and no solution.
* **m = n and zero columns** are accepted (FerroAstro requires m > n and rejects a zero column): m = n
  gives dof = 0 and s² = NaN; a zero column is set aside with status `RankDeficient`.
* **The rank tolerance scales with m:** τ_r = max(m, n)·EPSILON is 1.6·10⁻¹⁵ at m = 7, 1.8·10⁻¹⁴ at
  m = 80, 1.0·10⁻¹² at m ≈ 4500 and 1.8·10⁻¹² at m = 8300 (f64), against a fixed 10⁻¹²: the small
  fits (m of a few dozen) accept nearly dependent designs that FerroAstro would reject today.
* **A new `IllConditioned` status:** at m = 8300, n = 31, ε_T = 1.6·10⁻¹⁰, so designs with
  κ̂₁ ≥ 1/(2ε_T) ≈ 3.1·10⁹ are flagged, although FerroAstro accepts them today (its test passes up to
  a pivot ratio of 10⁻¹², roughly κ up to 10¹²). Such a fit is still returned; the caller decides.
* **Reproducibility.** The consumer's 10⁻¹¹ reproducibility of a slope comes from determinism
  (NUM-026: same bits for the same inputs and pinned commit on every target), **not** from the
  error bounds, which at κ₂ = 10⁵ are at least 3·10⁻⁵ in f64 (W_x with ε_T = 1.6·10⁻¹⁰) and say how far
  the result may be from the exact solution, not how far two runs differ.

### Open points (maintainer decisions)
* **OPEN-1, rank tolerance default.** Options: (a) τ_r = max(m, n)·EPSILON (proposed); (b) FerroAstro's
  fixed 10⁻¹²; (c) τ_r tied to the backward error, e.g. ε_T·√n. Consequences: (a) scales with size
  and precision and matches the SVD-rank convention, but is close to 10⁻¹² only for m ≈ 4500-8300 in
  f64 (1.6·10⁻¹⁵ at m = 7, 1.8·10⁻¹⁴ at m = 80), so small fits accept nearly dependent designs; (b)
  keeps today's decisions in f64 but is meaningless in double-double and ignores m; (c) is the most
  conservative (about 10⁻⁹ at m = 8300, n = 31), rejecting designs that today succeed. Recommended: (a),
  with the caller free to pass 10⁻¹².
* **OPEN-2, the constant c in γ̃.** Options: (a) c = 1 as an engineering target (proposed); (b) derive
  an explicit provable c from Higham's Householder lemmas before 7.2. Consequences: c sets every
  least-squares unit **and** the `FullRank`/`IllConditioned` boundary through ε_T = √n·γ_mn (status
  `IllConditioned` when κ̂₁ε_T ≥ 1/2): a provable c, likely larger, makes the rows proved but moves the
  boundary down by the same factor (more fits flagged) and loosens every unit. Recommended: (a) now,
  (b) as a later golden-change if the derivation is done.
* **OPEN-3, eigen-solver order cap N = 64.** Options: (a) a hard cap, `DimensionTooLarge` above
  (proposed); (b) no cap, bounds tested only up to 64; (c) a larger cap such as 128. Consequences: a
  sweep costs about 6n³ operations, 1.6·10⁶ at n = 64, so a call costs 10⁷-2·10⁷ typically and at
  most 8·10⁷ (50 sweeps); (b) allows untested sizes and calls of 50 × 6n³ (6·10⁸ at n = 128,
  5·10⁹ at n = 256); (c) needs its own rows. Recommended: (a).
* **OPEN-4, the result of a rank-deficient solve.** Options: (a) the basic solution (set-aside
  columns 0, their covariance NaN) with status `RankDeficient` (proposed); (b) no solution, status
  only (x and outputs NaN), today's FerroAstro behaviour; (c) the minimum-norm solution by a complete
  orthogonal decomposition, deferred to a later ADR. Consequences: (a) gives the caller a usable fit
  of the accepted columns and the pivot order shows which were dropped, but a caller that ignores
  the status gets numbers; (b) cannot be misused but discards the diagnostic fit; (c) is the
  canonical answer but needs more code and its own bounds. Recommended: (a).

### Consequences
* Good: one backward-stable method with column pivoting and equilibration covers full-rank,
  ill-conditioned and rank-deficient designs and says which it was; weights and whitening reuse it.
* Good: Cholesky rows rest on proved bounds with explicit constants; the eigen-solver is relatively
  accurate on positive definite matrices and its bound is the published one.
* Good: no allocation; the raw residuals and the covariance come from the original data.
* Bad: about twice the work of the normal equations, plus about 50 % for recomputed column norms.
* Bad: the least-squares bounds take c = 1 in γ̃ and the Jacobi bound an empirical factor 8; both are
  labelled, and a failure would be a golden-change with its reason.
* Bad: whitening by Cholesky is inaccurate for an ill-conditioned V (reported, not prevented); QR
  with column pivoting can miss a rank deficiency (Kahan), which only the condition estimate shows.

### Confirmation
Today, review of this ADR and of the draft requirements NUM-021 to NUM-026, API-005 and DEP-011;
the maintainer's decisions on OPEN-1 to OPEN-4.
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
