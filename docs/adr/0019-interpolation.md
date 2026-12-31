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
* **Generic over `Real`.** f64, double-double and `Dual<R, N>` with stated bounds; f128 runs through the same code with no stated bound yet (as in the other crates, f128 bounds are a later ADR). The consumer's `Field` twins then collapse into one generic item (FerroAstro ADR-0021, "`Field<T>` twins → one generic item").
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
Chosen: **A1, B1, C1, D1, E1, F1**, with the caller's node order for Hermite and no truncation estimate (founder decisions 2026-12-24, above). Engineering decision within A1 (refuting check of 2026-12-24): `Lagrange` does not support an abscissa or nodes that carry derivative parts. A derivative with respect to x comes from `Hermite`, which with every mᵢ = 1 builds the same interpolant and returns p′ from the Newton scheme, valid at and near nodes (Dual numbers, below). This removes no use the port plan names: O2's derivative of an interpolated value with respect to time is served by `Hermite`.

### Scope
In scope (A1):
1. **Polynomials.** Evaluation of p(x) = Σ aᵢ xⁱ by Horner's rule, and of p and its first k derivatives by the repeated (synthetic-division) Horner scheme.
2. **Lagrange interpolation**, barycentric form (B1), on caller-supplied distinct nodes.
3. **Hermite interpolation** (C1): at each node xᵢ the caller gives f(xᵢ) and its first mᵢ − 1 derivatives; the result is the unique polynomial of degree < N = Σ mᵢ matching them, with its value and first k derivatives at x.
4. **Cubic splines** on strictly increasing knots, natural or clamped (D1): value and first and second derivatives.
5. **Bilinear interpolation** on a rectilinear grid (strictly increasing x and y axes, values in row-major order): value, and the two first partial derivatives.

Out of scope, for later ADRs: Chebyshev and Clenshaw (A3, unless the founder chooses it), not-a-knot and periodic splines (D2), tensor-product splines and bicubic interpolation, rational (Floater–Hormann) interpolation, multivariate scattered data, shape-preserving (monotone) interpolation, and least-squares fitting (`lsq`).

### Crate
New L2 crate **`ferro-fidelity-interp`**, depending only on `ferro-fidelity-real` at run time and on `ferro-fidelity-dual` as a dev-dependency for the Dual rows (DEP-020). `no_std` without alloc, no unsafe, both wasm32 builds. 13.3 adds the name to `tools/check_layers.py`'s `LAYERS` in the PR that creates the crate.

### Notation
u is the unit roundoff (2^(−53) in f64), γₖ = ku/(1 − ku). **n** is the polynomial degree: Horner evaluates a polynomial with n + 1 coefficients a₀ … aₙ; Lagrange interpolates at n + 1 nodes x₀ … xₙ (Higham's convention); Hermite has N = Σ mᵢ conditions and degree N − 1; a spline has n + 1 knots and n intervals. Bounds are under the standard model with no underflow or overflow; the edges are stated per method (Validation and edges, below) and registered as behaviour rows. Double-double does not satisfy the standard model with u = 2^(−106): its constants are derived at registration from the registered double-word operation bounds (REAL-DD-ADD-REL-ERR, REAL-DD-SUB-REL-ERR, REAL-DD-MUL-REL-ERR, REAL-DD-DIV-REL-ERR), as the double-double FFT constants were (ADR-0015).

### Error bounds (NUM-046): what is cited, what is derived, what is calibrated
Every cited statement below is recalled here and **checked against its source at registration (13.1)**, before any row rests on it, as ADR-0015 did for Higham's Theorem 24.2. A recalled constant that does not match its source is corrected in the row and in an amendment of this ADR.

**1. Horner.** For p̂(x) computed by Horner's rule, |p(x) − p̂(x)| ≤ γ₂ₙ Σ |aᵢ||x|ⁱ (Higham 2002, §5.1, eq. (5.3), p. 95; source check below). **Derivatives.** The synthetic-division scheme (Higham 2002, §5.2) computes yⱼ = p⁽ʲ⁾(x)/j! for j ≤ k by the updates yᵢ ← x·yᵢ + yᵢ₋₁ in a fixed order. Each outer pass applies at most one update, so at most 2 roundings, along any path from a coefficient to yⱼ, and a coefficient sees at most n passes. Hence |yⱼ − ŷⱼ| ≤ γ₂ₙ Σᵢ₌ⱼⁿ C(i, j)|aᵢ||x|ⁱ⁻ʲ, **uniform in j** (derived here; Higham 2002 §5.2 is believed to state the same γ₂ₙ, an entry check). The earlier draft's γ₂₍ₙ₋ⱼ₎ was false: with aₙ = 0.75·2⁻⁵², aₙ₋₁ = 1, x = 1 and j = n − 1, the error reaches 4u at n = 8 and 8u at n = 16. That case becomes a registered row. The output p⁽ʲ⁾ = j!·yⱼ multiplies by j!, adding one rounding: γ₂ₙ₊₁. The constant j! is exact for j ≤ 22 in f64 and j ≤ 36 in double-double; above that it is the correctly rounded constant, which still fits γ₂ₙ₊₁ because the longest path into yⱼ has at most 2n − j roundings (amendment of 2026-12-26). j! overflows f64 for j ≥ 171; `horner_derivs` returns `TooManyDerivatives` for k ≥ 171 (and for k > n the higher outputs are exact zeros).

**2. Lagrange, barycentric (B1).** With weights wⱼ = 1/Πₖ≠ⱼ (xⱼ − xₖ) and ℓ(x) = Πⱼ (x − xⱼ), the first barycentric form p(x) = ℓ(x) Σⱼ wⱼ fⱼ/(x − xⱼ) is backward stable, and its forward error satisfies |p(x) − p̂(x)| ≤ γ₅ₙ₊₅ Σⱼ |ℓⱼ(x)||fⱼ| over the n + 1 nodes (Higham 2004, IMA J. Numer. Anal. 24, 547–556; the exact constant γ₅ₙ₊₅ and its theorem number are still an entry check, source check below). The weights are computed once per node set in a fixed order, and their own rounding is inside that constant. The second (true) barycentric form (B2) is forward stable only for node sets with a small Lebesgue constant (same paper); it is not used, because the consumer's nodes are arbitrary sample times. Neville (B3) is O(n²) per point with no better bound. At x = xⱼ exactly (+0 and −0 equal), the method returns fⱼ exactly (a registered behaviour row).

**3. Hermite, confluent Newton (C1).** The divided-difference table is built in the caller's node order. Confluent entries are f[xᵢ, …, xᵢ] = f⁽ʳ⁾(xᵢ)/r!, computed by **dividing by the exactly represented r!** (exact for r ≤ 22 in f64; r ≤ 2 adds no rounding, larger r one rounding; `TooManyDerivatives` for r ≥ 23 in f64; in double-double r! is exact for r ≤ 36, so `TooManyDerivatives` for r ≥ 37, amendment of 2026-12-26). A non-confluent entry (c_b − c_a)/(x_k − x_i) takes **three roundings**: the node difference, the value difference and the division. The forward error of divided differences depends on the node order and can exceed the conditioning of the problem (Higham 2002, §5.3). No order-independent bound is claimed. **Bound (derived here, re-derived at 13.1):** let |T| be the table built in the same order from |data| with entries (|c_a| + |c_b|)/|x_k − x_i| (the absolute table **adds** the two entries). Then every computed coefficient of depth d satisfies |c − ĉ| ≤ γ_{c_d} · |T|, with c_d ≤ 3d the coefficient's longest rounding path through the table (a confluent division counts one, for r ≥ 3); γ₃d₊₁ is a valid but looser form. Compare Higham 2002 §5.3, which gives γ's of order 3n for divided differences (resolved at 13.1: derived and enclosure-proved). The earlier draft's γ_K, with K the table depth, undercounted: two distinct nodes reached 2.85u against γ₁, and the confluent case (x₀, x₀, x₁) 4.02u against γ₂, in the refuting check's 200 000-draw search; the registered rows (a seeded 4000-draw search, ROADMAP 13.1) reach 2.63u and 3.45u. **Evaluation.** The nested Newton scheme q ← cₖ + (x − xₖ)·q takes three roundings per level (the difference, the product, the sum), and the derivative recurrences the same. So the evaluation adds γ₃₍N₋₁₎ applied to Σₖ |ĉₖ| Πᵢ<ₖ |x − xᵢ| and its derivative analogues: a Newton-form bound, not Horner's γ₂ₙ. The registered value of each row is the complete expression evaluated per case in mpmath.

**4. Cubic splines (D1).** Every rounding source is counted in the bound derived at 13.1:
* the spacings hᵢ = xᵢ₊₁ − xᵢ (one rounding each);
* the right-hand side: the divided differences dᵢ = (yᵢ₊₁ − yᵢ)/hᵢ (two roundings beyond hᵢ), 6(dᵢ − dᵢ₋₁) (the difference and the product by 6, two roundings), and the clamped end rows 6(d₀ − f′(x₀)) and 6(f′(xₙ) − dₙ₋₁);
* the matrix: off-diagonals hᵢ, diagonals 2(hᵢ₋₁ + hᵢ) (one rounding; the factor 2 is exact);
* the solve: Gaussian elimination without pivoting on this tridiagonal matrix A, stable because A is strictly diagonally dominant for natural and clamped end conditions on strictly increasing knots (Higham 2002, Theorem 9.12, and Higham 1990, SIAM J. Matrix Anal. Appl. 11(4); source check below);
* the moment-to-polynomial conversion and the evaluation, below.

**Conditioning.** With D the diagonal of A, every row of D⁻¹A has off-diagonal sum at most 1/2: (hᵢ₋₁ + hᵢ)/(2(hᵢ₋₁ + hᵢ)) in the interior, and h/(2h) in the clamped end rows. So ‖I − D⁻¹A‖∞ ≤ 1/2 and ‖(D⁻¹A)⁻¹‖∞ ≤ 2, which bounds how the backward errors of the right-hand side and of the solve become forward errors in the moments M̂.

**Evaluation.** On [xᵢ, xᵢ₊₁], with a = x − xᵢ and b = xᵢ₊₁ − x each computed **directly from x** (never b = h − a):
* s = (Mᵢ b³ + Mᵢ₊₁ a³)/(6h) + (yᵢ/h − Mᵢ h/6) b + (yᵢ₊₁/h − Mᵢ₊₁ h/6) a;
* s′ = (Mᵢ₊₁ a² − Mᵢ b²)/(2h) + dᵢ − (Mᵢ₊₁ − Mᵢ) h/6;
* s″ = (Mᵢ b + Mᵢ₊₁ a)/h.

Each formula is evaluated in a fixed order, and its bound is γₖ times the same formula with every term in absolute value (k counted at 13.1), plus the moment error ‖M̂ − M‖∞ propagated through the |·| coefficients of Mᵢ and Mᵢ₊₁. This gives three stated bounds, one each for s, s′ and s″.

**Truncation, documented only:** for a clamped cubic spline of f ∈ C⁴, ‖f − s‖∞ ≤ (5/384) h⁴ ‖f⁽⁴⁾‖∞, with h the largest knot spacing (Hall and Meyer 1976, J. Approx. Theory 16(2), 105–122; the constant is best possible; source check below). de Boor, *A Practical Guide to Splines*, ch. IV–V, is background for the end conditions only. Natural splines lose this order near the ends unless f″ vanishes there, and the docs say so.

**5. Bilinear.** On a cell [x₀, x₁] × [y₀, y₁]:
* the weights are formed in a pinned order (NUM-047), with each complement computed **directly**, never as 1 − t:
  * hₓ = x₁ − x₀ and h_y = y₁ − y₀;
  * t = (x − x₀)/hₓ and t̄ = (x₁ − x)/hₓ;
  * s = (y − y₀)/h_y and s̄ = (y₁ − y)/h_y;
* the value is t̄s̄·f₀₀ + ts̄·f₁₀ + t̄s·f₀₁ + ts·f₁₁, summed in that order.

Each of t, t̄, s and s̄ carries a relative error of at most γ₃ (the difference, hₓ or h_y, and the division). Each weight carries at most γ₇ (two factors and their product), each term γ₈, and the three additions bring the total to |p − p̂| ≤ γ₁₁ Σ |wₖ fₖ|, with wₖ the exact weights (derived here, re-derived at 13.1).

The earlier draft took 1 − t from the computed t, which fails. With x₀ = 0.10107761905709256, x₁ = 3.0033228968137826, x = 3.00332289681152, s = 0, f₀₀ = 10²⁰ and the other corners 0, the error reaches 2.4·10¹² u; the direct complement gives 2.3u. That case becomes a registered row.

**Partials.** fₓ = (s̄(f₁₀ − f₀₀) + s(f₁₁ − f₀₁))/hₓ and f_y = (t̄(f₀₁ − f₀₀) + t(f₁₁ − f₁₀))/h_y, in that order. The bound is |f̂ₓ − fₓ| ≤ γ₈ (s̄(|f₁₀| + |f₀₀|) + s(|f₁₁| + |f₀₁|))/|hₓ|, and likewise for f_y (derived here, re-derived at 13.1; the first draft's γ₉ is valid but looser).

**Truncation, documented only, and only inside the cell:** |f − p| ≤ (hₓ² ‖f_xx‖∞ + h_y² ‖f_yy‖∞)/8 for f ∈ C².

**Cell search.** Splines and grids find the interval by bisection on the knot array, with a fixed tie rule: x equal to an interior knot uses the interval to its right, and the last knot uses the last interval. This is exact and deterministic, so it adds no rounding. Under `Domain::Extrapolate`, x below the first knot uses the first interval or cell and x above the last uses the last one: a spline **continues its end cubic** (no linear or natural extension), the bilinear form continues its edge cell, and Lagrange and Hermite evaluate their polynomial directly. Outside the data the stated rounding bounds still hold for the formulas evaluated, but the truncation remainders do not.

**Calibrated targets.** Per method, backend and registered case, the target is 4 × the error that a model observes, rounded up to two significant digits. The model is an mpmath replay of the exact operation order at 53 and 106 bits, with every base operation moved by its registered bound (sampled sign patterns, stated as lower bounds). This is the convention of ADR-0012, ADR-0013 and ADR-0015. Both the stated bound and the target are registered; a result above either fails.

### Dual numbers (ADR-0013)
`Dual<R, N>` implements `Real`, so every method runs on dual data. All five methods are linear in the data f for fixed nodes and a fixed abscissa. When the nodes, knots, grid axes and x carry zero derivative parts, each derivative component of the output is therefore the same method applied to that component of the data. It is computed by the same operations, except where ADR-0013's zero-direction rule skips a term. Registered rows compare it with the value path applied to the derivative data, word by word, with zeros of either sign treated as equal.

**An abscissa or nodes that carry derivatives:**
* **`Lagrange`: not supported.** Its exact-hit branch returns fⱼ at x = xⱼ, whose derivative part is 0. With nodes 0, 1, 2, 3, f = 1, 3, −2, 5 and x = Dual(1, 1), it returns 0 where −4.6667 is correct. Near a node, ℓ′g + ℓg′ cancels, giving a relative error of 2.2·10⁻³ at 1 + 2⁻⁴⁵.
  * The API docs state the restriction. A registered behaviour row records the wrong result at a node, so the limitation stays visible.
  * Derivatives with respect to x come from `Hermite` instead.
* **`Hermite`:** the nested Newton scheme has no branch on x and no division by x − xᵢ. A Dual x therefore gives the derivative of the computed polynomial, and `eval` also returns p′ explicitly, at and near nodes alike.
* **`horner`, `CubicSpline` and `bilinear`:** a Dual x has the same property, and the cell search compares value parts only.

In all of these cases the result follows ADR-0013's per-rule accuracy. No composite bound is stated; the rows are calibrated only and say so.

### API (API-014; sketch, names may change in review, behaviour may not)
```rust
pub fn horner<T: Real>(coeffs: &[T], x: T) -> Result<T, InterpError>;
pub fn horner_derivs<T: Real>(coeffs: &[T], x: T, out: &mut [T]) -> Result<(), InterpError>; // out[j] = p^(j)(x)

pub struct Lagrange<'a, T: Real> { /* nodes, values, weights */ }
impl<'a, T: Real> Lagrange<'a, T> {
    pub fn new(nodes: &'a [T], values: &'a [T], weights: &'a mut [T]) -> Result<Self, InterpError>;
    pub fn eval(&self, x: T, domain: Domain) -> Result<T, InterpError>; // x and nodes without derivative parts (Dual numbers)
}

pub struct Hermite<'a, T: Real> { /* nodes, multiplicities, Newton coefficients */ }
impl<'a, T: Real> Hermite<'a, T> {
    /// `data` holds, per node in order, f, f', …, f^(m_i − 1).
    pub fn new(nodes: &'a [T], mult: &'a [usize], data: &[T], coeffs: &'a mut [T]) -> Result<Self, InterpError>;
    pub fn eval(&self, x: T, out: &mut [T], domain: Domain) -> Result<(), InterpError>; // out[j] = p^(j)(x), j < out.len()
}

pub enum End<T> { Natural, Clamped { left: T, right: T } }
pub fn spline_work_len(k: usize) -> Option<usize>; // k knots
pub struct CubicSpline<'a, T: Real> { /* knots, values, moments */ }
impl<'a, T: Real> CubicSpline<'a, T> {
    pub fn new(knots: &'a [T], values: &'a [T], end: End<T>, moments: &'a mut [T], work: &mut [T]) -> Result<Self, InterpError>;
    pub fn eval(&self, x: T, domain: Domain) -> Result<[T; 3], InterpError>; // s, s', s''
}

pub fn bilinear<T: Real>(xs: &[T], ys: &[T], grid: &[T], x: T, y: T, domain: Domain) -> Result<[T; 3], InterpError>; // f, f_x, f_y

pub enum Domain { Inside, Extrapolate }         // E1: Inside is the documented default (not core::ops::Range)
#[non_exhaustive]
pub enum InterpError { Empty, LengthMismatch, BufferShort, NotIncreasing, DuplicateNode, ZeroMultiplicity, NotFinite, SpanOverflow, WeightRange, IntermediateRange, OutOfRange, TooManyDerivatives }
```
* All validation happens before any write. Errors are values, and no input panics or allocates.
**Validation and edges** (API-014). Every check runs before any write, in a fixed order:
* **Nodes must be distinct** (`DuplicateNode`), with +0 and −0 the same node. Hermite expresses repetition through `mult`, never by repeating a node. A multiplicity mᵢ = 0 is `ZeroMultiplicity`.
* **Non-finite nodes, knots or axes** are `NotFinite`. So is a NaN or ±∞ x or y, under either `Domain`. A NaN would otherwise pass the `Inside` test, since every comparison with it is false, and ±∞ under `Extrapolate` would give NaN.
* **Non-finite data** (values, derivatives, grid entries) propagate by IEEE arithmetic.
* **Spans:** if any difference the method forms (max − min of the nodes, any hᵢ, hₓ or h_y) is not finite, the construction, or the bilinear call, returns `SpanOverflow`.
* **Barycentric weights:** if any product of node differences is ±∞, 0 or subnormal (overflow, or underflow below the normal range, which the bounds assume away), or its reciprocal is not finite, `Lagrange::new` returns `WeightRange`. If ℓ(x) or the sum is non-finite, or ℓ(x) underflows to 0 while x is not a node, `eval` returns `IntermediateRange` instead of a silently wrong value. (Widened by the amendment of 2026-12-29: any partial product of ℓ(x) below the backend's floor.)
* **Range (E1):** `OutOfRange` is returned for x outside [min node, max node], or outside the knot or grid range, unless `Domain::Extrapolate` is passed. The cell used outside the data is stated under "Cell search".

### Determinism (NUM-047)
NUM-006's rules apply: round to nearest even; no fast-math or reassociation; each method's fixed operation order above (weights, tables and sums in index order); no FMA (F1, a source scan with an empty `FMA_SITES`); no CPU-feature dispatch. A digest set INTERP pins every method's outputs on the registered cases in f64 and double-double, also in the `digest (aarch64)` job.

### Evidence (pre-registered in `tests/vectors/interp.toml` before any Rust; TST-006)
* **Generator first.** `tools/vectors_gen/interp_vectors.py` computes the references with mpmath at ≥ 256 bits: exact polynomial values, interpolants built in exact rational arithmetic where the data are dyadic, and the bound expressions per case. It is committed first, as TST-006 requires; a `verify` subcommand regenerates the file byte for byte.
* **Rows per method and backend:** known-answer values; the stated bound and the calibrated target (`-BOUND`, `-TARGET`); behaviour rows (exact node hits, the cell-search tie rule and the end cells under `Extrapolate`, every error variant, ±0 nodes, NaN and ±∞ abscissae, span overflow and weight range, non-finite data propagation, the Lagrange Dual-x limitation); a no-panic property row (API-014: a seeded run of at least 10⁵ random inputs per entry point, including non-finite values and short buffers, returns `Ok` or `Err` and never panics); the refuting-check reproducers (Horner derivatives, the two divided-difference cases, the bilinear complement case); truncation rows on registered smooth functions (sin, exp, the Runge function on equispaced and Chebyshev nodes) that check the documented remainder holds where it applies; and the Dual rows above.
* **Golden tables** use an existing ADR-0018 format id (`golden-csv/1`), so that the harness reads them unchanged.
* **Entry checks at 13.1:** every constant marked "entry check" in the source-check table below is checked against its primary source, with the page cited in the row. Where the primary source cannot be read, the bound is derived here instead and labelled derived.

### Source checks (2026-12-24)
Each cited constant, checked against what published statements could be read on 2026-12-24. "Confirmed" means the statement and constant were read in at least one published source that states them; "entry check" means it is still recalled and must be checked at 13.1. The primary texts of Higham 2002 and Higham 2004 could not be read (the author's eprint of the 2004 paper refused access), so every Higham item is confirmed at most through papers that quote it.

| Item | Constant as used here | Status | Where read |
|---|---|---|---|
| Horner forward error | \|p − p̂\| ≤ γ₂ₙ Σ\|aᵢ\|\|x\|ⁱ | **Confirmed (secondary):** equation number, form and γ₂ₙ = 2nu/(1 − 2nu) | Higham 2002 eq. (5.3), §5.1, p. 95, as quoted by Rump, Bünger and Jeannerod 2014 and by arXiv:2101.09605; book text at 13.1 |
| Horner derivatives | γ₂ₙ uniform in j for yⱼ = p⁽ʲ⁾/j!, γ₂ₙ₊₁ after the exact j! product | **Derived** here (the earlier γ₂₍ₙ₋ⱼ₎ was false, refuting check 2026-12-24); Higham 2002 §5.2 believed to agree, an **entry check** | — |
| Barycentric, first form: backward stability | relative data perturbations of about 5nu | **Confirmed (secondary):** backward stable with perturbations "no greater than about 5nu"; the second form only forward stable | Higham 2004, as stated by Webb, Trefethen and Gonnet, SIAM J. Sci. Comput. 2012 (Oxford preprint 2011), §3 |
| Barycentric, first form: forward bound | γ₅ₙ₊₅ Σ\|ℓⱼ(x)\|\|fⱼ\| | **Entry check:** the constant and theorem number are recalled; the 5n order agrees with the secondary statement above | Higham 2004 (primary) at 13.1 |
| Tridiagonal solve without pivoting | stable for diagonally dominant tridiagonal matrices | **Confirmed (secondary):** theorem number and the diagonally dominant case; the theorem's exact constant is an **entry check** | Higham 2002, Theorem 9.12 (p. 175), as cited for the Thomas algorithm; Higham 1990, SIAM J. Matrix Anal. Appl. 11(4) (abstract) |
| Clamped cubic spline truncation | ‖f − s‖∞ ≤ (5/384) h⁴ ‖f⁽⁴⁾‖∞, best possible | **Confirmed:** constant, the clamped (and second-derivative-clamped) end conditions, h the largest spacing; the citation is Hall and Meyer 1976, not Hall 1968 as first drafted | Stated as Lemma 2 with that reference in arXiv:2507.05083 (2025); the same constant in university lecture notes |
| Bilinear truncation | (h_x² ‖f_xx‖∞ + h_y² ‖f_yy‖∞)/8 | **Derived** here from the one-dimensional linear remainder h²/8 ‖f″‖∞ applied in each direction; re-derived at 13.1 | — |
| Hermite divided differences | γ_{c_d} (c_d ≤ 3d, the longest path) times the additive absolute table; Newton evaluation γ₃₍N₋₁₎ | **Derived** here (the earlier γ_K undercounted); Higham 2002 §5.3's order-3n constant an **entry check** | — |
| Bilinear value and partials | γ₁₁ Σ\|wₖfₖ\|; γ₈ for each partial, with the direct complements | **Derived** here (the earlier 1 − t form failed); re-derived at 13.1 | — |
| Spline moments and s, s′, s″ | the listed sources, ‖(D⁻¹A)⁻¹‖∞ ≤ 2 | **Derived** at 13.1 (the conditioning bound is elementary, from the row sums) | — |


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

## Amendment (ROADMAP 13.1, 2026-12-26)
Engineering amendment at registration, within the founder decisions of 2026-12-24 (none changes). The generator is `tools/vectors_gen/interp_vectors.py` with the `interp-*` modes (ROADMAP 13.1).

**Entry checks.** The primary texts of Higham 2002 and Higham 2004 still could not be read. As this ADR's Evidence section allows, every constant marked "entry check" is therefore **derived here** (below) and **proved per registered case**: each method runs on outward-rounded intervals in which every operation carries its registered relative error interval [1 − e, 1 + e] (f64: e = u; double-double: the REAL-DD-ADD/SUB/MUL/DIV-REL-ERR rows). The enclosure contains every result the standard model allows, so a stated bound at or above the enclosure's error holds for that case. Every registered case passes; the calibration model's errors and the correctly rounded result also stay within the stated bounds.

| Constant | Resolution |
|---|---|
| Horner γ₂ₙ (Higham 2002 eq. 5.3) | derived (one product and one sum per step; aₙ sees 2n roundings) and enclosure-proved |
| Horner derivatives γ₂ₙ uniform in j (§5.2) | derived (at most two roundings per pass on any path) and enclosure-proved |
| Barycentric γ₅ₙ₊₅ (Higham 2004) | derived: weights 2n (n differences, n − 1 products, one division), each term +3, the sum n, ℓ(x) 2n + 1, the final product 1 |
| Tridiagonal solve (Theorem 9.12) | re-derived for the pinned order: \|ΔA\| ≤ γ₄\|L̂\|\|Û\|, and \|L̂\|\|Û\| = L̂Û ≤ \|Â\|/(1 − γ₁) for the positive moment matrix |
| Divided differences, order 3n (§5.3) | derived: three roundings per level, one per confluent division: γ₃d₊₁ |

**Pinned orders and counts (re-derived).**
* **Horner.** y ← x·y + aᵢ (product, then sum). In the derivative scheme the first write of each yⱼ is a copy of yⱼ₋₁ (no rounding). The output j!·yⱼ is exact for j ≤ 2 and one rounded product for j ≥ 3. The constant j! is exact for j ≤ 22 in f64 and j ≤ 36 in double-double (its odd part fits 53 or 106 bits); above that, up to the 170 that `TooManyDerivatives` allows, the method multiplies by the **correctly rounded constant** (a table value or an exact conversion, never a running product). That adds one rounding, but the longest path into yⱼ has at most 2n − j roundings, so 2n − j + 2 ≤ 2n + 1 and the stated γ₂ₙ₊₁ still holds; the model uses the rounded constant. Bound: j!·γ₂ₙ·Sⱼ for j ≤ 2 and j!·γ₂ₙ₊₁·Sⱼ for j ≥ 3, with Sⱼ = Σᵢ C(i, j)|aᵢ||x|ⁱ⁻ʲ. `horner` and `horner_derivs` give the same value bits.
* **Lagrange.** Each weight's product starts from its first difference; a single node has w = 1 with no operation. At a node the result is fⱼ with bound 0 (a registered case).
* **Hermite.** The stated bounds use each coefficient's **exact longest rounding path** cₖ through the table, by the table's own recurrence: 0 at depth 0; a confluent entry 0 for r ≤ 2 (exact) and 1 for r ≥ 3 (one division); otherwise 3 plus the longer of its two inputs. So cₖ ≤ 3k, and §3's γ₃d₊₁ remains valid but loose by one. Coefficient bound γ_{c_d}|T|_d. Value and derivatives: p⁽ʲ⁾ is bounded by j!·Σₖ γ_{Pₖ (+1 for j ≥ 3)} |T|ₖ e_{k−j}(|x − z₀|, …, |x − z_{k−1}|), with Pₖ = cₖ + evalₖ, evalₖ = 3k + 1 for k < N − 1 and 3(N − 1) for the top coefficient. This is the composition of §3's two statements, path by path.
* **Spline moments.** With exact A and r: |Â − A| ≤ γ₂|A| (spacings and the diagonal sums); |r̂ − r| ≤ γ₅ρ, ρᵢ = 6(|dᵢ| + |dᵢ₋₁|) (clamped ends: 6(|d₀| + |f′₀|) and its mirror); the solve gives (Â + ΔA₁)M̂ = r̂ with |ΔA₁| ≤ γ₄|L̂||Û|. Hence (A + ΔA)M̂ = r + Δr with |ΔA| ≤ η|A|, η = γ₂ + γ₄(1 + γ₂)/(1 − γ₁), and with ‖(I − |N|)⁻¹‖∞ ≤ 2 and row sums of |A| at most 3/2 of the diagonal: ‖M̂ − M‖∞ ≤ δM = (2R + 3η‖M‖∞)/(1 − 3η), R = maxᵢ γ₅ρᵢ/Dᵢᵢ.
* **Spline evaluation.** Per-term counts: s: 12, 8 and 7 (the cubic term, the b term, the a term); s′: 9, 5 and 5; s″: 5. The bound is these γ's times the terms in absolute value, with |Mᵢ| replaced by |Mᵢ| + δM, plus δM times the moments' absolute coefficients.
* **Bilinear.** Value γ₁₁; the partials count 8 (§5 and the table now say γ₈); the first draft's γ₉ remains a valid, looser bound.
* **Double-double.** e is the largest registered operation bound (the division row, 9.8 u²). No intermediate may fall below 2⁻⁹⁶⁰ (as in ADR-0015).

**Underflow edge** (review of #110). Every stated bound assumes no intermediate result below the normal binary64 range (2⁻⁹⁶⁰ for double-double); the model counts such results, and the registered bound cases have none. The behaviour row BILINEAR-UNDERFLOW-EDGE records what happens otherwise: with xs = [−2⁶⁰⁰, 2⁻⁶⁰⁰], (x, y) = (0, 0) and f₀₀ = 2⁷⁰⁰, the complement t̄ underflows to 0, the computed value is 0 where the exact value is 2⁻⁵⁰⁰, and γ₁₁Σ|wₖfₖ| does not hold.

**Validation order.** Pinned as Empty, LengthMismatch, NotFinite (nodes, axes, abscissae), ZeroMultiplicity, TooManyDerivatives, DuplicateNode or NotIncreasing, SpanOverflow, WeightRange, OutOfRange, then, at evaluation, IntermediateRange (ℓ(x) zero or not finite, or the sum or the result not finite; superseded by the amendment of 2026-12-29, which adds BufferShort and the ℓ(x) floor). The generator holds the order as data (`ORDER`, one tuple per method), and a behaviour row with two errors pins every adjacent pair, so any swap fails a row. The derivative limits are literal: k = 170 is accepted and 171 is `TooManyDerivatives`; multiplicity 23 (f64) and 37 (double-double) are accepted, 24 and 38 are not. `BufferShort` concerns caller buffers only and is registered with the crate (13.2, 13.3).

**Worst-path cases.** A stated count can only be tested by a case whose enclosure reaches it, so 13.1 adds cases that do:
* HORNER-LEADING-8 (x⁸ at 3/4: the leading coefficient's 2n-rounding path; enclosure = bound);
* HERMITE-EVAL-C0, HERMITE-EVAL-TOP and HERMITE-COEFFS-M4 (one confluent node, so each isolates one path: c₀'s add, the top coefficient's 3(N − 1), the r = 3 division), and HERMITE-DD-REPRO-2NODES also in double-double (a difference quotient: two subtractions and the division row, so the largest-bound unit is testable);
* SPLINE-EVAL-M1-NEAR-X0, SPLINE-EVAL-M0-NEAR-X1, SPLINE-EVAL-M1-EXTRAPOLATE and SPLINE-EVAL-VALUES: the evaluation with **given** moments (no solve, so no moment error), each isolating terms: the 7, 8 and 12 counts of s, the 9 and both 5 counts of s′, and s″'s 5 (enclosures within 0.4 % of the bound in f64). These are generator cases; 13.2 registers them only if the crate exposes evaluation from given moments;
* SPLINE-MOMENTS-ALT-CLAMPED-32 and SPLINE-MOMENTS-QUAD-CLAMPED-32: the solved moments against δM (alternating data reaches 0.75 of δM in f64, x² data 0.30).

**Mutation harness.** `tools/interp_mutants.py` holds every mutant as an exact text replacement and restores the source after each run (`uv run python interp_mutants.py [behaviour|count]` from `tools/`, about an hour). The behaviour family (67 mutants: model, constant and pinning mutants, and one swap of every adjacent pair in `ORDER`) runs the interp test file; every mutant is killed. The count family (32 count-lowering mutants) runs the enclosure check alone, not the formula test, with bytecode off: every count that is a true worst path is killed by some case (22 killed, 10 survivors, listed in the harness as `EXPECTED_COUNT_SURVIVORS`; the harness fails if the survivors differ). The survivors are justified:
* the +1 for the rounded j! (Horner's γ₂ₙ₊₁ and Hermite's γ_{Pₖ+1} for j ≥ 3) is conservative by construction: the longest path into yⱼ has at most 2n − j roundings, so 2n − j + 2 ≤ 2n + 1;
* the ingredients of δM (γ₄ in η, 2R, γ₅ in R, the 1/(1 − 3η) factor) and the δM coefficients of the evaluation bounds rest on norm inequalities ((I − |N|)⁻¹ ≤ 2, row sums ≤ 3/2 of the diagonal) that no single case attains with aligned errors: a case's moment enclosure reaches at most 0.75 of δM, so a weakening of less than about 25 % cannot be separated by a case; the 1/(1 − 3η) factor differs from 1 by about 10⁻¹⁵. They stand on the derivation above;
* the substitution of |Mᵢ| + δM for |Mᵢ| inside the evaluation γ terms adds only γₖ·δM terms, second order beside the separate δM term, so no case can separate it.

The correctly rounded result is also checked to lie inside every enclosure.

**Reproducer rows.** HORNER-DERIV-REPRO-8 and -16; HERMITE-DD-REPRO-2NODES and HERMITE-DD-REPRO-CONFLUENT (a seeded search of 4000 draws: 2.63u and 3.45u, beyond the withdrawn γ₁ and γ₂); BILINEAR-COMPLEMENT-REPRO; SPLINE-COMPLEMENT-REPRO (new: the same data on a spline, where b = h − a would miss the bound by many decades); the LAGRANGE-DUAL-AT-NODE behaviour row.

**Truncation.** On uniform knots x⁴ gives the clamped spline error h⁴f⁽⁴⁾/384 (the cubic Hermite term), a fifth of the 5/384 bound; the best-possible constant is cited (Hall and Meyer 1976), not pinned by a row.

**References** (AGENTS.md rule 7): Higham 2002 (the standard model, Lemma 3.1 and the γₖ notation; the bounds of §5.1–5.3 and Theorem 9.12 re-derived, not copied); Higham 1990, SIAM J. Matrix Anal. Appl. 11(4) (tridiagonal elimination; the solve's backward error re-derived); Higham 2004 (forms only); Hall and Meyer 1976; Joldes, Muller and Popescu 2017 through the registered REAL-DD-* rows; mpmath's interval arithmetic. No GPL, LGPL, Hipparchus or Orekit source was read.

## Amendment (ROADMAP 13.2, 2026-12-29)
Registration of `tests/vectors/interp.toml`, with one founder decision and engineering choices within the decisions of 2026-12-24. The file and its golden tables `interp_cases.csv` and `interp_behaviour.csv` are written by `tools/vectors_gen/interp_register.py` (mode `interp-vectors`) from the 13.1 model; `interp-vectors-verify` and pytest regenerate all three byte for byte.

**Subnormal ℓ(x) (founder decision, 2026-12-29: "Refuse subnormal l(x) (Recommended)").** The review of 13.1 found that a subnormal ℓ(x) passes every evaluation check while the result loses the stated bound: with nodes 0, 1/2, 1/4, f = 0, 2, 3 and x = 1.2345·2⁻¹⁰⁴⁰, ℓ(x), the sum and the result are all finite and non-zero, and the result's relative error is 1.9·10⁻¹⁰, far outside γ₅ₙ₊₅. `IntermediateRange` therefore also covers ℓ(x) below the range the stated bounds assume. Behaviour row: LAGRANGE-ELL-SUBNORMAL (the founder's case), refused only by this check. This paragraph alone carries the founder-decision label; the two rules below are the maintainer's.

**Partial products and the floors (maintainer engineering choice, not a founder decision; the founder accepted both as engineering choices on 2026-12-30).** How the founder decision is applied:
* **Every partial product.** The check covers **every partial product** of ℓ(x) (the product starts from its first difference x − x₀), not only the final one: any partial product below the backend's floor is refused. The review of this step found nodes 0.3, 0, 2¹⁰⁰, f = 0, 2, 3 and the same x, where (x − 0.3)·x is subnormal and rounds while the final ℓ(x) ≈ 4·10⁻²⁸⁴ is normal, giving a relative error of 6.3·10⁻¹¹. Behaviour row: LAGRANGE-ELL-PARTIAL-SUBNORMAL (only a partial product is below the floor), refused only by this rule.
* **The floors.** The floor is the backend's: 2⁻¹⁰²² in binary64 (the floor `WeightRange` applies to the weights' products) and 2⁻⁹⁶⁰ in double-double, the range below which the double-double bounds are not stated ("Double-double" above). LAGRANGE-ELL-AT-FLOOR and LAGRANGE-ELL-BELOW-FLOOR pin the binary64 floor (computed |ℓ(x)| = 2⁻¹⁰²² accepted, the largest subnormal refused), and the two -DD rows pin 2⁻⁹⁶⁰ (accepted at it, refused one binary64 step below it, where binary64 would accept). These rows use nodes 1, 0, so ℓ(x) = (x − 1)·x = x² − x, whose exact magnitude is just below x; the computed value is −x, at the floor, only through rounding. In binary64, x − 1 rounds to −1. In double-double, x − 1 = −1 + x is held exactly, and the product's low word x² = 2⁻¹⁹²⁰ underflows to 0 (it is below the smallest binary64 subnormal, 2⁻¹⁰⁷⁴), so the computed ℓ(x) is exactly −2⁻⁹⁶⁰. An implementation that kept that low word would return |ℓ(x)| = 2⁻⁹⁶⁰ − 2⁻¹⁹²⁰, below the floor, and refuse AT-FLOOR-DD.
* **Mutants.** The mutation harness has mutants that drop the check, keep only the final product, loosen or halve the floor, and use the binary64 floor in double-double; each is killed by these rows.

**Not refused: subnormal data.** A non-zero data value fⱼ below the normal range (or a product wⱼfⱼ/(x − xⱼ) that underflows) is not refused: data are not validated beyond the ADR's rule that non-finite data propagate, and refusing them would be a new decision. Such inputs are outside the domain of the stated bounds, like the underflow edge of the amendment of 2026-12-26 (for example nodes 0, ½, ¼, f = 1.2345·2⁻¹⁰⁶⁰, 0, 0 and x = 0.3 give a relative error of about 5·10⁻⁵). `WeightRange` keeps the binary64 floor 2⁻¹⁰²² in double-double, as 13.1 decided; whether it should use 2⁻⁹⁶⁰ there is left to the review of 13.3.

**Validation order, as registered.** Empty, LengthMismatch, BufferShort, NotFinite (nodes, axes, abscissae), ZeroMultiplicity, TooManyDerivatives, DuplicateNode or NotIncreasing, SpanOverflow, WeightRange, OutOfRange, then, at evaluation, IntermediateRange (ℓ(x) zero or not finite, any partial product of ℓ(x) below the backend's floor, or the sum or the result not finite). For the methods with a constructor and an `eval`, the constructor runs its checks in this order, then `eval` runs those on x (NotFinite, OutOfRange, IntermediateRange) in this order. The single order of `ORDER` agrees with that on every behaviour row: LAGRANGE-NAN-DUPLICATE now carries its NaN in a node (in 13.1 it was in x, which `Lagrange::new` cannot see).

**Caller buffers (`BufferShort`).** Checked after LengthMismatch: `Lagrange::new` needs `weights.len() >= nodes.len()`, `Hermite::new` needs `coeffs.len() >= N = Σ mᵢ`, `CubicSpline::new` needs, for k = n + 1 knots, `moments.len() >= k` and `work.len() >= spline_work_len(k)`. `spline_work_len(k)` (already in the API sketch; its value is fixed here) is `Some(k)` for k ≥ 2 knots and `None` below, pinned by INTERP-BEHAVIOUR-SPLINE-WORK-LEN: one entry per unknown for the elimination's pivots, its right-hand side kept in the moments buffer. Behaviour rows pin both adjacent pairs (LengthMismatch before BufferShort, BufferShort before NotFinite) for Lagrange, Hermite and splines, each short buffer alone, and the exact lengths accepted (SPLINE-BUFFERS-EXACT). An empty `out` for `horner_derivs` or `Hermite::eval` asks for nothing, so it is not an error.

**The rounded j! path.** The review of 13.1 found no registered case reaching the correctly rounded j! constant. HORNER-ROUNDED-FACT-38 (degree 38, every derivative) reaches it for j ≥ 23 in f64 and j ≥ 37 in double-double; HERMITE-ROUNDED-FACT-M23 (multiplicities 23 and 15, so divisions by r! up to 22!, the last exact one in f64, and outputs up to j = 37) reaches it in both backends; HERMITE-ROUNDED-FACT-M37-DD (multiplicity 37, divisions up to 36!, double-double only, since f64 refuses it) reaches it at j = 37. Every stated bound of these cases is proved by its enclosure. The count mutants that drop the +1 for the rounded j! still survive, as the 13.1 amendment explains: the longest path into yⱼ has at most 2n − j roundings, so the +1 is conservative by construction.

**What the file holds.**
* The inputs: in `interp_cases.csv` (`float.hex()` values, decimal integers and words, plus each evaluation's `Domain`: `Inside` within the data, otherwise `Extrapolate`) and `interp_behaviour.csv` (raw bit patterns `f64:<16 hex digits>` for NaN and infinities), both `ferro-fidelity-golden-csv/1`, each pinned by a `-ROWS` row.
* Per case and output, the exact value (40 significant digits). Per case, backend and output, a -BOUND row (the stated bound, rounded up to three digits) and a -TARGET row (4 × the model, rounded up to two digits and **capped at the stated bound**, as ADR-0015's targets are; a target is 0 only where the enclosure is a single point). The solved-moment cases register the largest moment error against δM.
* The SPLINE-EVAL-* cases of 13.1 are not registered: the API evaluates only from moments it solved, not from given ones. The Hermite coefficient and spline moment cases are read from the caller's `coeffs` and `moments` buffers after construction.
* The dual-number rows: for every case of `horner`, `Hermite`, `CubicSpline` and `bilinear`, the derivative part of the value with x (and, for `bilinear`, y) carrying the derivative part 1, against the exact derivative with a calibrated target only (a `DualX` model, ADR-0013's rules over the perturbed model). For every method and backend, a -MISMATCHES row: on `Dual<R, 2>` data (the case's own and the same reversed), each derivative component equals the value path on that component word for word.
* The behaviour rows (every row of `BEHAVIOUR`, with its call), INTERP-LAGRANGE-DUAL-AT-NODE, INTERP-BILINEAR-UNDERFLOW-EDGE, one no-panic row per entry point (at least 10⁵ seeded inputs) and the truncation rows (the observed sup error, and the documented remainder where one is claimed).
* **`generated_by` is a partial pin.** 319 of the 1104 rows carry `generated_by = "tools/vectors_gen@7e64be84d7de94b550bc46e241cf9ffe1b1fd215"`, the merge of 13.1: the 277 exact values (the eight truncation -OBSERVED rows among them), the 40 -DUAL-X and -DUAL-Y rows, and the two golden-table -ROWS pins. That commit has the 13.1 methods that compute these values in exact arithmetic, but not `interp_register.py`, the `interp-vectors` mode, the 13.2 changes to `interp_vectors.py`, or the three cases added in 13.2 (HORNER-ROUNDED-FACT-38, HERMITE-ROUNDED-FACT-M23, HERMITE-ROUNDED-FACT-M37-DD: 120 of the 319 rows). Checking it out therefore does not regenerate the file; the file is reproduced byte for byte by `interp-vectors-verify` at the registering commit. The other 785 rows carry no `generated_by`: the -BOUND and -TARGET rows record the SHA-256 of the model's sources and the bounds they read, the behaviour, -MISMATCHES and -PANICS rows and the two edge rows (INTERP-LAGRANGE-DUAL-AT-NODE, INTERP-BILINEAR-UNDERFLOW-EDGE) are specifications (class exact), and the -REMAINDER rows are analytic.

**Mutation harness.** The behaviour family gains the five ℓ(x)-floor mutants and the order swaps for BufferShort's new position, and loses 13.1's "ell underflow ignored" mutant, which the floor check now subsumes (an ℓ(x) of 0 is below the floor, and a non-finite ℓ(x) makes the result non-finite), so it is equivalent (74 mutants). The new mutants, and the swap that LAGRANGE-NAN-DUPLICATE pins, were run at registration and are killed; the two count mutants for the rounded j! still survive, as listed in `EXPECTED_COUNT_SURVIVORS`.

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
