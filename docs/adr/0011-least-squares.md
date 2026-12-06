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

**Consumer requirement.** FerroAstro filed **issue #32** (`consumer:ferroastro`, `layer:L2`; the
number is assigned when the issue is filed), in mathematical terms: overdetermined dense linear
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
* γ̃_k = c·k·u / (1 − c·k·u) is Higham's notation for "a small integer constant c whose exact value
  is unimportant" (§3.4). Where a theorem below is stated with γ̃, the registered rows take
  **c = 1 as an engineering target**, not a proved constant; rows with proved constants say so.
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
(1969; Higham 2002, Thm 7.5), equal column norms make κ₂(A_s) within a factor √n of the smallest
condition number over all column scalings, and the scaling makes the rank test scale-invariant. A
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

  With ε = ε_T this is **W_x** and **W_r**, the bound units of the forward-error rows. The κ₂² term
  multiplies the relative residual: on a consistent problem (r = 0) the error is O(κ₂u), otherwise
  O(κ₂²u·‖r‖/(‖A‖‖x‖)); this is a property of the problem, not of the method.
* **Explicit residual:** forming b − Ax̂ adds at most γ_(n+1)(|b| + |A||x̂|) componentwise (Higham
  2002, §3.1, inner products), included in the residual rows' unit.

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
row's data error); a row with w_i = 0 is excluded and counted out of m_used; a negative, NaN or
infinite weight is `InvalidInput`. Before the QR, the rows are sorted by decreasing ∞-norm of the
weighted row (a stable sort on the computed norms with the original index as tie-break, into the
index workspace). **Why sorting (B1 over B2):** with weights spanning many orders of magnitude,
column-pivoted Householder QR is row-wise backward stable when the rows are sorted by decreasing
norm (or pivoted), and can be unstable otherwise (Powell & Reid 1969; Cox & Higham 1998, cited
through Higham 2002, §19.4). Their row-wise bound involves a growth factor that is exponential in
n in the worst case and small in practice; this ADR therefore registers the stiff-weight rows as
engineering targets (below), not as proved bounds.

**Full observation covariance** V (m×m, symmetric positive definite; the upper triangle is read):
V = R_VᵀR_V by F1, then R_Vᵀ[Ã, b̃] = [A, b] by forward substitution, then A1 on [Ã, b̃]. The
residuals are reported both whitened (r̃ = b̃ − Ãx̂, whose ‖r̃‖₂² is the χ² of the fit) and raw
(b − Ax̂, from the original data). Cost m³/3 + m²n + O(m²) operations and m² storage, so it is for
small m (hundreds); a caller with a banded or block-diagonal V should whiten itself. A Cholesky
breakdown of V is `CovarianceNotPositiveDefinite`, with the column and pivot reported, and no
solution. **Accuracy:** each whitened column carries the backward error of Cholesky and of a
triangular solve (Higham 2002, Thms 10.3 and 8.5: (T + ΔT)x̂ = b with |ΔT| ≤ γ_m|T|), so the
whitened problem is perturbed by about γ_m·κ(R_V) relative: harmless for a well-conditioned V,
harmful when V is nearly singular. The result reports κ̂₁(R_V) (D1) so the caller can see it.
**B3 rejected for now:** Paige's method is stable for ill-conditioned V but needs a generalized QR
and more storage; no consumer use needs it yet.

### Rank and statuses (C1; NUM-022)
The rank test is applied at step (3) of the factorization: pivot k is accepted when
|r_kk| > τ_r·|r_11| (|r_11| is the largest column norm of A_s, in [1/√2, √2)), otherwise the
factorization stops with rank k − 1 and the remaining columns are **set aside**: their coefficients
are 0 (the basic solution), their covariance rows and columns NaN, and their indices are the tail of
the reported pivot order. A zero design (|r_11| = 0) has rank 0. Default τ_r = max(m, n)·EPSILON
(1.8·10⁻¹² for m = 8300 in f64, close to FerroAstro's 10⁻¹²); the caller may set any τ_r ≥ 0; NaN
or negative is replaced by the default and +∞ makes every design rank 0 (documented). The status:

* `FullRank`: k = n and κ̂₁·ε_T < 1/2.
* `IllConditioned`: k = n but κ̂₁·ε_T ≥ 1/2: the Wedin bound with κ₂ ≈ κ̂₁ is no longer below one, so
  the solution is returned but no digit of it is assured by the stated bound.
* `RankDeficient`: k < n (this includes m_used < n).
* `CovarianceNotPositiveDefinite`, `NonFiniteInput` (a NaN or ±∞ in A, b, weights or V; checked
  before any work), `InvalidInput` (m or n zero, slice lengths that do not match m and n, a bad
  weight), `WorkspaceTooSmall`. For these four, x and the requested outputs are filled with NaN, the
  rank is 0 and nothing else is computed.

**Why C1 over C2:** a fixed threshold ignores m and the precision (10⁻¹² is meaningless in
double-double). The default ties the threshold to the size and the backend, in the convention of
SVD-based rank (σ_max·max(m, n)·EPSILON) applied to the equilibrated pivots. **Over C3:** strong
rank-revealing QR or an SVD of R would catch the matrices on which column pivoting fails to reveal
the rank, such as Kahan's (Kahan 1966; Higham 2002, §20.6; Golub & Van Loan 2013, §5.4), at the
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
Input: a symmetric n×n matrix (upper triangle read, the slice overwritten), n ≤ **N = 64**
(`DimensionTooLarge` above). Cyclic Jacobi by rows, pairs (i, j), i < j, in the order
(1,2), (1,3), …, (1,n), (2,3), …: a pair is skipped when h_ij = 0 or
|h_ij| ≤ tol·√|h_ii|·√|h_jj| (square roots taken separately, so the test neither overflows nor
underflows), tol = EPSILON; otherwise the rotation of Demmel & Veselić 1992, Algorithm 3.1 (after
Rutishauser 1966): ζ = (h_jj − h_ii)/(2h_ij), t = sign(ζ)/(|ζ| + hypot(1, ζ)) (sign(0) = +1; hypot
in place of √(1 + ζ²), which would overflow for |ζ| > 2⁵¹¹), c = 1/hypot(1, t), s = c·t,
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
simpler to write and verify; G2's O(n³) advantage is irrelevant for n ≤ 64 (a sweep is about
6n³ operations with vectors, 400 000 operations at n = 64; 6-12 sweeps are typical). **Over G3:**
Cholesky followed by one-sided Jacobi is the accurate route for SPD (Demmel & Veselić, Section 4.3)
but does not cover indefinite symmetric matrices; it may be added later. **Why N = 64:** it bounds
the work of a call (cap × sweep cost) and the size on which the bounds are tested; the issue asks
for "up to a few dozen". A larger N is a later decision with its own rows.

### API (H1; API-005)
A sketch (names may change in review; the statuses and reported fields may not):

```rust
pub enum Weights<'a, T> { None, Diagonal(&'a [T]), Covariance(&'a [T]) } // w_i = 1/sigma_i^2; V m×m
pub struct LsqOptions<T> { pub rank_tol: Option<T> }           // default max(m, n)·EPSILON
pub struct LsqOutputs<'a, T> {
    pub x: &'a mut [T],                         // n coefficients (set-aside columns 0)
    pub pivots: &'a mut [usize],                // n column indices, accepted first
    pub residuals: Option<&'a mut [T]>,         // m raw residuals b − A·x (0 for zero-weight rows)
    pub whitened_residuals: Option<&'a mut [T]>,// m, with Weights::Covariance
    pub covariance: Option<&'a mut [T]>,        // n×n unscaled (AᵀWA)⁻¹, column-major
}
pub struct LsqWorkspace<'a, T> { pub reals: &'a mut [T], pub indices: &'a mut [usize] }
pub fn lsq_workspace_len(m: usize, n: usize, weights: WeightsKind) -> (usize, usize);
#[non_exhaustive]
pub enum LsqStatus { FullRank, IllConditioned, RankDeficient, CovarianceNotPositiveDefinite,
                     NonFiniteInput, InvalidInput, WorkspaceTooSmall }
#[must_use]
pub struct LsqResult<T> {
    pub status: LsqStatus, pub rank: usize, pub rows_used: usize, pub dof: usize,
    pub rss: T, pub residual_variance: T,       // rss / dof, NaN if dof = 0
    pub cond_estimate: T, pub estimator_iterations: u32,
    pub rank_tolerance: T,                      // tau_r in force
    pub cov_cond_estimate: T,                   // kappa_1 estimate of R_V (NaN without V)
    pub cholesky_column: usize,                 // V breakdown column, or 0
}
pub fn solve_least_squares<T: Real>(a: &[T], m: usize, n: usize, b: &[T], w: Weights<'_, T>,
    o: &LsqOptions<T>, out: LsqOutputs<'_, T>, ws: LsqWorkspace<'_, T>) -> LsqResult<T>;

#[non_exhaustive]
pub enum CholeskyStatus { Factored, NotPositiveDefinite, NonFiniteInput, InvalidInput }
#[must_use]
pub struct CholeskyResult<T> { pub status: CholeskyStatus, pub column: usize, pub pivot: T,
                               pub min_pivot_ratio: T, pub cond_estimate: T }
pub fn cholesky<T: Real>(a: &mut [T], n: usize, work: &mut [T]) -> CholeskyResult<T>;
pub fn cholesky_solve<T: Real>(r: &[T], n: usize, b: &mut [T]) -> SolveStatus;

#[non_exhaustive]
pub enum EigenStatus { Converged, SweepLimit, NonFiniteInput, InvalidInput, DimensionTooLarge }
pub struct EigenOptions { pub max_sweeps: Option<u32> }   // default 50
#[must_use]
pub struct EigenResult<T> { pub status: EigenStatus, pub sweeps: u32, pub rotations: u64,
                            pub off_measure: T }          // max |h_ij|/sqrt(|h_ii h_jj|) at the end
pub fn symmetric_eigen<T: Real>(a: &mut [T], n: usize, values: &mut [T],
    vectors: Option<&mut [T]>, o: &EigenOptions) -> EigenResult<T>;
```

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
  status other than `FullRank`, `Factored` or `Converged` for every condition listed above; no NaN or
  ∞ in a `FullRank`, `Factored` or `Converged` output; termination within the stated caps
  (factorization: n steps; estimator: 5 iterations; Jacobi: max_sweeps); determinism.
* **Proved constants:** the Cholesky rows (Thms 10.3, 10.4, 10.7 with γ_(n+1) and γ_(3n+1)) and the
  first-order Jacobi relative bound (Cor. 3.4, with the empirical factor 8 named in the row).
* **Engineering targets:** every row built on γ̃ with c = 1 (least-squares backward and forward
  errors, residuals, covariance), the stiff-weight rows, the absolute Jacobi rows, the condition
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
f64 rows use binary64 inputs, which every backend represents exactly. The generator also contains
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
  frequencies), t on a uniform grid of m = 512 points, n = 31; the consumer's shape, generic.
* `NIST`: the NIST StRD linear regression data sets, public domain, with NIST's certified values
  (estimates, their standard deviations, the residual standard deviation, R²; computed by NIST in
  500-digit arithmetic and given to 15 digits): **Norris** (lower difficulty; 2 parameters, 36
  observations), **Pontius** (lower; 3, 40), **NoInt1** (average; 1, 11, no intercept), **NoInt2**
  (average; 1, 3), **Filip** (higher; 11, 82; a degree-10 polynomial), **Longley** (higher; 7, 16;
  Longley 1967), **Wampler1** to **Wampler5** (higher; 6, 21; a degree-5 polynomial, Wampler1 an
  exact fit with zero residual). The generator downloads each `.dat` file, pins its SHA-256, and
  checks that its own 45-digit solution rounds to NIST's 15 certified digits. Filip in f64 is
  expected to be `IllConditioned` or `RankDeficient` (the model decides the registered status); its
  double-double rows must match the certified values.
* `GLS`: m = 64, n = 4, V the AR(1) covariance V_ij = ρ^|i−j|, ρ = 0.5, 0.9, 0.999 (its Cholesky
  factor has a closed form, an exact check of the whitening), and a non-positive-definite V.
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
  15); m = n square; m < n; n = 65 eigenproblem; a sweep cap of 1.

**Per row** (f64 and double-double; ids `LSQ-F64-…` and `LSQ-DD-…`): the status
(`LSQ-STATUS-MISMATCHES`, a count that must be 0) and the rank; `-BWD`: the normwise backward
error of x̂ (Waldén, Karlson & Sun 1995; Higham 2002, §20.7) in units of ε_T, bound 1 (for m ≤ 128,
where the oracle can afford the m×(n + m) singular values); `-FWD`: ‖D⁻¹(x̂ − x)‖₂/‖D⁻¹x‖₂ in units
of W_x, bound 1; `-RES`: ‖r̂ − r‖₂/‖b‖₂ in units of W_r plus the residual term, bound 1; `-COV`:
in units of W_C, bound 1; `-COND`: κ̂₁/κ₁(R_s), target in [1/10, 1 + 2n·γ_n]; `-SIGMA` (NIST):
relative error of each standard deviation against NIST in units of W_C/2 plus 5·10⁻¹⁵ for the
certificate's rounding; `-CHOL-BWD` and `-CHOL-SOLVE` (proved, units of γ_(n+1) and γ_(3n+1), bound
1); `-EIG-REL` (SPD, units of the Cor. 3.4 bound with M the reported rotations), `-EIG-VEC`, and
`-EIG-ABS`, `-EIG-ORTH`, `-EIG-RESID` (engineering); `-SWEEPS` (at most the model's count plus 2);
`-OPS`: the floating-point operations counted by a test-only `Real` backend that wraps f64 and
counts +, −, ×, ÷, √, at most 1.25 times the leading-term formula: QR with recomputed norms
3mn² − n³; solve and residual 4mn; covariance 2n³/3; estimator 12n²; Cholesky n³/3; whitening
m³/3 + m²n; Jacobi 12n per rotation with vectors. Timing is not registered (no benchmark gate).

**Digest set LSQ** (ROADMAP 7.7): every entry point on every family and behaviour case, f64 and
double-double, hashing every output and result field.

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
Today, review of this ADR and of the draft requirements NUM-021 to NUM-026, API-005 and DEP-011.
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
