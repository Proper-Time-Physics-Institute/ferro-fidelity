---
status: proposed
date: 2026-12-24
decision-makers: PTPI founder (interpolation first, 2026-12-23; "Interpolation ADR" as next work and decisions A1, D1, E1, caller node order, no truncation estimate, 2026-12-24, maintainer session questionnaires); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Interpolation

Related: [ADR-0001](0001-charter-scope-and-layering.md) (layers, growth rules; amended below), [ADR-0002](0002-real-scalar-and-precision-modes.md) (`Real`), [ADR-0003](0003-test-vector-provenance-format.md) (vector provenance), [ADR-0005](0005-evidence-gated-merges-and-ratchet.md) (evidence-gated merges), [ADR-0013](0013-dual-number-real-backend.md) (`Dual<R, N>`), [ADR-0014](0014-high-precision-oracle.md) (the oracle), [ADR-0018](0018-vector-harness.md) (the vector harness). Consumer: FerroAstro ADR-0021 §7 and OREKIT-PORT-PLAN.md phase O1.

## Context and Problem Statement
FerroAstro's Orekit port lane (FerroAstro ADR-0021) ports Orekit on top of ferro-fidelity's clean-room numerics. Its §7 maps "Interpolation (including Hermite), polynomials" to a ferro-fidelity request. OREKIT-PORT-PLAN.md lists interpolation (Hermite, bilinear, splines) and polynomials among the phase O1 pieces. Phase O2 (time, time interpolation) names "ferro-fidelity interpolation" as a prerequisite, and O3 (EOP history and interpolation, transforms with rates and their interpolation) depends on it through O2. The founder decided on 2026-12-23 that ferro-fidelity builds interpolation first, then 3D vectors and rotations (ADR-0020, drafted in parallel), and chose this ADR as next work on 2026-12-24.

ferro-fidelity has no interpolation crate. Dense output inside `ferro-fidelity-ode` (ADR-0012) is a solver-specific continuous extension, not a general interpolator.

By FerroAstro ADR-0021 D-5 and ferro-fidelity's clean-room rule ([ADR-0004](0004-clean-room-and-consumer-contributions.md)), the methods here are written **from papers and textbooks only**. Hipparchus is never a reference, and no Orekit source is read in this repository. What the consumer needs is stated in mathematical terms below; how Orekit behaves is the port lane's parity question, not this ADR's.

This ADR decides the scope, the error bounds and how each is established, the API, the crate, the evidence plan and the requirements.

## Decision Drivers
* **Stated accuracy.** Every method has a stated rounding-error bound, proved and cited or derived here and re-derived at registration, plus a calibrated target (the ADR-0012/0013/0015 convention). Truncation error depends on the unknown function; it is documented as the classical remainder and exercised on registered smooth functions, never claimed for caller data.
* **Generic over `Real`.** f64, double-double, f128 and `Dual<R, N>`, so that the consumer's `Field` twins collapse into one generic item (FerroAstro ADR-0021, "`Field<T>` twins → one generic item").
* **Reproducibility.** NUM-006: fixed operation order, no FMA, no CPU dispatch, digest set pinned on x86_64 and aarch64.
* **No allocation, no panics.** Caller-owned buffers, errors as values, as in `lsq`, `fft` and `rng`.
* **The consumer's needs, in order.** O2 needs Hermite interpolation with derivatives (time-stamped samples carrying values and their derivatives) and Lagrange interpolation; O3 and the Earth models need grid interpolation (bilinear) and cubic splines.

## Decision (founder, 2026-12-24)
The founder answered this ADR's questions in the maintainer session questionnaire of 2026-12-24. Answers as given:
* **Scope:** "Full set (Recommended)", that is A1.
* **Splines:** "Natural + clamped (Recommended)", that is D1.
* **Outside range:** "Error unless opted in (Recommended)", that is E1.
* **Nodes/error:** "Caller order, no estimate (Recommended)". This covers question 4 (a), the caller's node order for Hermite with the bound stated for that order, and question 5 (a), the classical remainder documented and checked on registered smooth functions only, with no a-posteriori estimate.

B1 (first barycentric form) and F1 (no FMA) were not asked; they are this ADR's engineering choices, recorded under Pros and Cons.

## Considered Options

### A. Scope of the first version
* **A1.** Polynomial evaluation (Horner, with derivatives), Lagrange interpolation in barycentric form, Hermite interpolation with repeated nodes (Newton form), cubic splines with natural and clamped end conditions, and bilinear interpolation on rectilinear grids.
* **A2.** Hermite and Lagrange only; splines and grids later.
* **A3.** A1 plus Chebyshev series evaluation (Clenshaw).

### B. Lagrange form
* **B1.** The first barycentric ("modified Lagrange") form, with weights computed once per node set.
* **B2.** The second ("true") barycentric form.
* **B3.** Neville's algorithm.

### C. Hermite algorithm
* **C1.** Confluent Newton divided differences with the nodes in the caller's order, evaluated by the nested (Horner-like) Newton scheme with its derivatives.
* **C2.** Reduce to Lagrange with derivative data by a linear solve.

### D. Spline end conditions
* **D1.** Natural and clamped.
* **D2.** D1 plus not-a-knot and periodic.

### E. Outside the data range
* **E1.** Evaluation outside the node or knot range is an error unless the call opts in.
* **E2.** Always allowed.

### F. FMA
* **F1.** None (an empty `FMA_SITES` list, as in ADR-0012 and ADR-0015).

## Decision Outcome
Chosen: **A1, B1, C1, D1, E1, F1**, with the caller's node order for Hermite and no truncation estimate (founder decisions 2026-12-24, below).

### Scope
In scope (A1):
1. **Polynomials.** Evaluation of p(x) = Σ aᵢ xⁱ by Horner's rule, and of p and its first k derivatives by the repeated (synthetic-division) Horner scheme.
2. **Lagrange interpolation**, barycentric form (B1), on caller-supplied distinct nodes.
3. **Hermite interpolation** (C1): at each node xᵢ the caller gives f(xᵢ) and its first mᵢ − 1 derivatives; the result is the unique polynomial of degree < N = Σ mᵢ matching them, with its value and first k derivatives at x.
4. **Cubic splines** on strictly increasing knots, natural or clamped (D1): value and first and second derivatives.
5. **Bilinear interpolation** on a rectilinear grid (strictly increasing x and y axes, values in row-major order): value, and the two first partial derivatives.

Out of scope, for later ADRs: Chebyshev and Clenshaw (A3, unless the founder chooses it), not-a-knot and periodic splines (D2), tensor-product splines and bicubic interpolation, rational (Floater–Hormann) interpolation, multivariate scattered data, shape-preserving (monotone) interpolation, and least-squares fitting (`lsq`).

### Crate
New L2 crate **`ferro-fidelity-interp`**, depending only on `ferro-fidelity-real` (DEP-020). `no_std` without alloc, no unsafe, both wasm32 builds. The name is pre-placed in `tools/check_layers.py`'s `LAYERS` at 13.3, when the crate lands.

### Notation
u is the unit roundoff (2^(−53) in f64), γₖ = ku/(1 − ku). Bounds are under the standard model with no underflow or overflow; hypotheses at the edges are stated per method and registered as behaviour rows. Double-double does not satisfy the standard model with u = 2^(−106): its constants are derived at registration from the registered double-word operation bounds (REAL-DD-ADD-REL-ERR, REAL-DD-SUB-REL-ERR, REAL-DD-MUL-REL-ERR, REAL-DD-DIV-REL-ERR), as the double-double FFT constants were (ADR-0015).

### Error bounds (NUM-046): what is cited, what is derived, what is calibrated
Every cited statement below is recalled here and **checked against its source at registration (13.1)**, before any row rests on it, as ADR-0015 did for Higham's Theorem 24.2. A recalled constant that does not match its source is corrected in the row and in an amendment of this ADR.

**1. Horner.** For p̂(x) computed by Horner's rule, |p(x) − p̂(x)| ≤ γ₂ₙ Σ |aᵢ||x|ⁱ (Higham 2002, §5.1, eq. (5.3), p. 95; source check below). The derivative scheme is a sequence of Horner evaluations of the deflated polynomials; its bound for the j-th derivative is derived at 13.1 in the same form, γ₂₍ₙ₋ⱼ₎ times the matching absolute sum, with the exact factor j! applied by repeated exact scaling where it is a power of two and by one rounded product otherwise (counted in the bound).

**2. Lagrange, barycentric (B1).** With weights wⱼ = 1/Πₖ≠ⱼ (xⱼ − xₖ) and ℓ(x) = Πⱼ (x − xⱼ), the first barycentric form p(x) = ℓ(x) Σⱼ wⱼ fⱼ/(x − xⱼ) is backward stable, and its forward error satisfies |p(x) − p̂(x)| ≤ γ₅ₙ₊₅ Σⱼ |ℓⱼ(x)||fⱼ| (Higham 2004, IMA J. Numer. Anal. 24, 547–556; the exact constant γ₅ₙ₊₅ and its theorem number are still an entry check, source check below). The weights are computed once per node set in a fixed order and their own rounding is inside that constant. The second (true) barycentric form (B2) is forward stable only for node sets with a small Lebesgue constant (same paper, §3.2); it is not used, because the consumer's nodes are arbitrary sample times. Neville (B3) is O(n²) per point with no better bound. At x = xⱼ exactly, the method returns fⱼ exactly (a registered behaviour row).

**3. Hermite, confluent Newton (C1).** The divided-difference table is built in the caller's node order with confluent entries f[xᵢ, …, xᵢ] = f⁽ʳ⁾(xᵢ)/r!, and evaluated by the nested Newton scheme. The forward error of divided differences depends on the node order and can exceed the conditioning of the problem (Higham 2002, §5.3, and the references there). No ordering-independent bound is claimed. The stated bound is derived at 13.1 for the computed table as a function of the node order and the data, in the form |c − ĉ| ≤ γ_K · (the table built from |·| of the data and |xᵢ − xⱼ| in the same order), with K the table depth; the evaluation then adds the Newton-form Horner bound. The row's registered value is that expression evaluated per registered case in mpmath. The factorials 1/r! are exact for r ≤ 2 and one rounded product above, counted in K.

**4. Cubic splines (D1).** The second-derivative (moment) system is tridiagonal and strictly diagonally dominant for natural and clamped end conditions on strictly increasing knots, so Gaussian elimination without pivoting is stable for it (Higham 2002, Theorem 9.12, and Higham 1990, SIAM J. Matrix Anal. Appl. 11(4), for diagonally dominant tridiagonal systems; source check below). The solve's backward error and the local cubic evaluation's Horner bound compose into the stated bound, derived at 13.1. Truncation, documented only: for a clamped cubic spline of f ∈ C⁴, ‖f − s‖∞ ≤ (5/384) h⁴ ‖f⁽⁴⁾‖∞ with h the largest knot spacing (Hall and Meyer 1976, J. Approx. Theory 16(2), 105–122, where the constant is best possible; source check below). de Boor, *A Practical Guide to Splines*, ch. IV–V, is background for the end conditions only. Natural splines lose this order near the ends unless f″ vanishes there, and the docs say so.

**5. Bilinear.** On a cell [x₀, x₁] × [y₀, y₁] with t = (x − x₀)/(x₁ − x₀) and s likewise, the value (1 − t)(1 − s)f₀₀ + t(1 − s)f₁₀ + (1 − t)s f₀₁ + t s f₁₁ is computed in a fixed order, and its rounding bound is derived directly at 13.1 (a few γ's times Σ|weights·f|, the weights' own rounding from t and s included). Truncation, documented only: |f − p| ≤ (h_x² ‖f_xx‖∞ + h_y² ‖f_yy‖∞)/8 for f ∈ C².

**Cell search.** Splines and grids find the interval by bisection on the knot array, with a fixed tie rule: x equal to an interior knot uses the interval to its right, and the last knot uses the last interval. This is exact and deterministic, so it adds no rounding.

**Calibrated targets.** Per method, backend and registered case, the target is 4 × the error that a model observes, rounded up to two significant digits. The model is an mpmath replay of the exact operation order at 53 and 106 bits, with every base operation moved by its registered bound (sampled sign patterns, stated as lower bounds). This is the convention of ADR-0012, ADR-0013 and ADR-0015. Both the stated bound and the target are registered; a result above either fails.

### Dual numbers (ADR-0013)
`Dual<R, N>` implements `Real`, so every method runs on dual data without change. All five methods are linear in the data f for fixed nodes and a fixed abscissa. When the nodes, knots, grid axes and x carry zero derivative parts, each derivative component of the output is therefore the same method applied to that component of the data. It is computed by the same operations, except where ADR-0013's zero-direction rule skips a term. Registered rows compare it with the value path applied to the derivative data, word by word, with zeros of either sign treated as equal. When x or the nodes carry derivatives (for example, the derivative of an interpolated value with respect to the evaluation time), the result follows ADR-0013's per-rule accuracy, and no composite bound is stated. Those cases are calibrated only, and the rows say so.

### API (API-014; sketch, names may change in review, behaviour may not)
```rust
pub fn horner<T: Real>(coeffs: &[T], x: T) -> Result<T, InterpError>;
pub fn horner_derivs<T: Real>(coeffs: &[T], x: T, out: &mut [T]) -> Result<(), InterpError>; // out[j] = p^(j)(x)

pub struct Lagrange<'a, T: Real> { /* nodes, values, weights */ }
impl<'a, T: Real> Lagrange<'a, T> {
    pub fn new(nodes: &'a [T], values: &'a [T], weights: &'a mut [T]) -> Result<Self, InterpError>;
    pub fn eval(&self, x: T, range: Range) -> Result<T, InterpError>;
}

pub struct Hermite<'a, T: Real> { /* nodes, multiplicities, Newton coefficients */ }
impl<'a, T: Real> Hermite<'a, T> {
    /// `data` holds, per node in order, f, f', …, f^(m_i − 1).
    pub fn new(nodes: &'a [T], mult: &'a [usize], data: &[T], coeffs: &'a mut [T]) -> Result<Self, InterpError>;
    pub fn eval(&self, x: T, out: &mut [T], range: Range) -> Result<(), InterpError>; // out[j] = p^(j)(x), j < out.len()
}

pub enum End<T> { Natural, Clamped { left: T, right: T } }
pub fn spline_work_len(n: usize) -> Option<usize>;
pub struct CubicSpline<'a, T: Real> { /* knots, values, moments */ }
impl<'a, T: Real> CubicSpline<'a, T> {
    pub fn new(knots: &'a [T], values: &'a [T], end: End<T>, moments: &'a mut [T], work: &mut [T]) -> Result<Self, InterpError>;
    pub fn eval(&self, x: T, range: Range) -> Result<[T; 3], InterpError>; // s, s', s''
}

pub fn bilinear<T: Real>(xs: &[T], ys: &[T], grid: &[T], x: T, y: T, range: Range) -> Result<[T; 3], InterpError>; // f, f_x, f_y

pub enum Range { Inside, Extrapolate }          // E1: Inside is the documented default
#[non_exhaustive]
pub enum InterpError { Empty, LengthMismatch, BufferShort, NotIncreasing, DuplicateNode, NotFinite, OutOfRange, TooManyDerivatives }
```
* All validation happens before any write. Errors are values, and no input panics or allocates.
* Nodes for Lagrange and Hermite must be distinct (`DuplicateNode`); Hermite expresses repetition through `mult`, never by repeating a node.
* `OutOfRange` (E1) is returned for x outside [min node, max node], or outside the knot or grid range, unless `Range::Extrapolate` is passed.
* Non-finite nodes, knots or axes are `NotFinite`. Non-finite data propagate by IEEE arithmetic.

### Determinism (NUM-047)
NUM-006's rules apply: round to nearest even; no fast-math or reassociation; each method's fixed operation order above (weights, tables and sums in index order); no FMA (F1, a source scan with an empty `FMA_SITES`); no CPU-feature dispatch. A digest set INTERP pins every method's outputs on the registered cases in f64 and double-double, also in the `digest (aarch64)` job.

### Evidence (pre-registered in `tests/vectors/interp.toml` before any Rust; TST-006)
* **Generator first.** `tools/vectors_gen/interp_vectors.py` computes the references with mpmath at ≥ 256 bits: exact polynomial values, interpolants built in exact rational arithmetic where the data are dyadic, and the bound expressions per case. It is committed first, as TST-006 requires; a `verify` subcommand regenerates the file byte for byte.
* **Rows per method and backend:** known-answer values; the stated bound and the calibrated target (`-BOUND`, `-TARGET`); behaviour rows (exact node hits, the cell-search tie rule, every error variant, extrapolation off and on, ±0 and non-finite propagation); truncation rows on registered smooth functions (sin, exp, the Runge function on equispaced and Chebyshev nodes) that check the documented remainder holds where it applies; and the Dual rows above.
* **Golden tables** use an existing ADR-0018 format id (`golden-csv/1`), so that the harness reads them unchanged.
* **Entry checks at 13.1:** every constant marked "entry check" in the source-check table below is checked against its primary source, with the page cited in the row. Where the primary source cannot be read, the bound is derived here instead and labelled derived.

### Source checks (2026-12-24)
Each cited constant, checked against what published statements could be read on 2026-12-24. "Confirmed" means the statement and constant were read in at least one published source that states them; "entry check" means it is still recalled and must be checked at 13.1. The primary texts of Higham 2002 and Higham 2004 could not be read (the author's eprint of the 2004 paper refused access), so every Higham item is confirmed at most through papers that quote it.

| Item | Constant as used here | Status | Where read |
|---|---|---|---|
| Horner forward error | \|p − p̂\| ≤ γ₂ₙ Σ\|aᵢ\|\|x\|ⁱ | **Confirmed (secondary):** equation number, form and γ₂ₙ = 2nu/(1 − 2nu) | Higham 2002 eq. (5.3), §5.1, p. 95, as quoted by Rump, Bünger and Jeannerod 2014 and by arXiv:2101.09605; book text at 13.1 |
| Horner derivatives | γ₂₍ₙ₋ⱼ₎ times the absolute sum, plus the j! product | **Derived** here; re-derived at 13.1 | — |
| Barycentric, first form: backward stability | relative data perturbations of about 5nu | **Confirmed (secondary):** backward stable with perturbations "no greater than about 5nu"; the second form only forward stable | Higham 2004, as stated by Webb, Trefethen and Gonnet, SIAM J. Sci. Comput. 2012 (Oxford preprint 2011), §3 |
| Barycentric, first form: forward bound | γ₅ₙ₊₅ Σ\|ℓⱼ(x)\|\|fⱼ\| | **Entry check:** the constant and theorem number are recalled; the 5n order agrees with the secondary statement above | Higham 2004 (primary) at 13.1 |
| Tridiagonal solve without pivoting | stable for diagonally dominant tridiagonal matrices | **Confirmed (secondary):** theorem number and the diagonally dominant case; the theorem's exact constant is an **entry check** | Higham 2002, Theorem 9.12 (p. 175), as cited for the Thomas algorithm; Higham 1990, SIAM J. Matrix Anal. Appl. 11(4) (abstract) |
| Clamped cubic spline truncation | ‖f − s‖∞ ≤ (5/384) h⁴ ‖f⁽⁴⁾‖∞, best possible | **Confirmed:** constant, the clamped (and second-derivative-clamped) end conditions, h the largest spacing; the citation is Hall and Meyer 1976, not Hall 1968 as first drafted | Stated as Lemma 2 with that reference in arXiv:2507.05083 (2025); the same constant in university lecture notes |
| Bilinear truncation | (h_x² ‖f_xx‖∞ + h_y² ‖f_yy‖∞)/8 | **Derived** here from the one-dimensional linear remainder h²/8 ‖f″‖∞ applied in each direction; re-derived at 13.1 | — |
| Hermite divided differences, bilinear rounding, spline composition | as written above | **Derived** at 13.1 | — |


### Consequences
* Good: unblocks FerroAstro O2 (Hermite and Lagrange) and the grid and spline uses of O3 and the Earth models, with stated bounds and one generic implementation for f64, double-double and `Dual`.
* Good: the barycentric and Newton forms are cheap to re-evaluate. Building the table or weights is O(N²) once; each evaluation is O(N).
* Bad: Hermite divided differences have no order-independent bound. The stated bound depends on the caller's node order, and the docs advise ordering nodes by distance from the evaluation region (Higham 2002, §5.3).
* Bad: extrapolation is opt-in (E1). A caller that today extrapolates silently must say so.

### Confirmation
The 13.x sub-steps land in order; each is reviewed under ADR-0005. Registration (13.2) precedes the crate (13.3), and the digest set (13.4) pins it. FerroAstro confirms the API covers O2 before 13.3 merges.

## Pros and Cons of the Options
* **A1** covers every use the port plan names for O2 and O3. A2 delays O3's grid and spline uses. A3 adds Chebyshev, which FerroAstro already evaluates for its ephemerides, so moving it is a separate decision.
* **B1** is backward stable for any distinct nodes (Higham 2004; confirmed through Webb, Trefethen and Gonnet); B2 is slightly cheaper but only forward stable for well-placed nodes; B3 costs O(n²) per point.
* **C1** handles any multiplicity with one table and gives derivatives by the nested scheme. C2 needs a confluent Vandermonde-type solve, which is worse conditioned.
* **D1** keeps the moment system strictly diagonally dominant, so it needs no pivoting and gets the stable tridiagonal result. D2's not-a-knot and periodic systems need pivoting or a cyclic solve, each with its own analysis.
* **E1** makes extrapolation, whose error grows without bound, a visible choice. E2 is simpler but silent.
* **F1** is the repository rule (NUM-006).

## Amendment of ADR-0001 (proposed with this ADR)
ADR-0001's L2 row gains "interpolation (polynomial evaluation, barycentric Lagrange, confluent Hermite, cubic splines, bilinear grids; ADR-0019)", with the crate `ferro-fidelity-interp`. The growth rule asks for a consumer requirement: FerroAstro files it as an issue labelled `consumer:ferroastro`, stated in mathematical terms, before 13.3 merges.

## Founder questions (decided 2026-12-24; see Decision)
1. **Scope of the first version (A).**
   * (a) **A1:** polynomials, barycentric Lagrange, confluent Hermite with derivatives, natural and clamped cubic splines, and bilinear grids. **Recommended:** it covers every O2 and O3 use the port plan names, with one ADR and one crate.
   * (b) **A2:** Hermite and Lagrange only now; splines and grids in a later ADR.
   * (c) **A3:** A1 plus Chebyshev series evaluation (Clenshaw), so FerroAstro could move its own Chebyshev code later.
2. **Spline end conditions (D).**
   * (a) **D1:** natural and clamped only. **Recommended:** strictly diagonally dominant, no pivoting, a cited stability result.
   * (b) **D2:** D1 plus not-a-knot and periodic. More coverage, but two more systems, each with its own analysis.
3. **Outside the data range (E).**
   * (a) **E1:** an error by default; the caller opts in to extrapolation. **Recommended:** extrapolation error is unbounded, so it should be a visible choice.
   * (b) **E2:** always allowed, with the growth documented.
4. **Hermite node order and its bound (C1).**
   * (a) Use the caller's node order, state the bound for that order, and document the advice to order nodes by distance from the evaluation point. **Recommended:** predictable, reproducible, and the bound is honest about its dependence.
   * (b) Reorder the nodes internally (for example, by distance from the centre of the data), for a smaller typical error. The bound is still order-dependent, and results then depend on a hidden permutation.
5. **Truncation error.**
   * (a) Document the classical remainder and register checks on known smooth functions only; never claim it for caller data. **Recommended:** the remainder depends on derivatives of the unknown function.
   * (b) Also provide an a-posteriori error estimate (for example, the difference between degree n and n − 1 interpolants). More API, and only a heuristic.
