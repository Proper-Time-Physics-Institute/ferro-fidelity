---
status: proposed
date: 2026-12-06
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Quadrature

## Context and Problem Statement
ROADMAP step 6 (package C of FerroAstro's solvers scoping proposal, split as decided in the design
review of 2026-11-23) is quadrature in L2: "Gauss–Legendre and Gauss–Kronrod with nodes generated
in double-double, tanh–sinh for endpoint singularities, an adaptive driver with an error estimate,
Clenshaw–Curtis". ADR-0001 pre-places the crate name `ferro-fidelity-quad` in L2 and requires an
ADR, a requirement and a pre-registered vector file before the crate exists. Packages A (ADR-0008)
and B (ADR-0009) are complete apart from their recorded open items, so `Real` has the full
elementary set in f64 and double-double and the root finders exist.

**Consumer requirement.** FerroAstro filed **issue #21** (`consumer:ferroastro`, `layer:L2`), in
mathematical terms: definite integrals of smooth real functions in f64 and double-double with a
reported error estimate, for apsidal angles (inverse-square-root singularities at both turning
points, so an endpoint-aware rule such as tanh–sinh), perihelion-advance and proper-time integrals
(smooth on a finite interval: Gauss–Legendre and Gauss–Kronrod), and reference values at 30-50
digits now computed outside Rust; rules generic over `Real` with nodes and weights generated or
verified in double-double; an adaptive driver with an error estimate, absolute and relative
tolerances, an evaluation budget and an honest report of the estimate reached and why it stopped,
never failing silently (as ADR-0009); pre-registered accuracy and evaluation bounds on a published
test suite. The requirements NUM-016 to NUM-020, API-004 and DEP-010 cite issue #21.

This ADR decides the scope, the rules and how their nodes are obtained, the adaptive driver and its
storage without allocation, the error estimates and tolerances, infinite intervals and endpoint
singularities, non-finite integrand values, determinism, the result type, and the evidence
(pre-registered in `tests/vectors/quadrature.toml`). It writes no code.

## Decision Drivers
* **Honesty about what an estimate is.** For a black-box f no quadrature error estimate is a bound
  ("Rigorous error bounds are not possible for any quadrature scheme without such knowledge",
  Bailey, Jeyabalan & Li 2005, Section 5, after Davis & Rabinowitz). The result always reports the
  estimate, the error estimate, the evaluations, the subintervals or level used and why it stopped;
  what *is* checked is pre-registered per case.
* Never silent: a budget, a capacity or a resolution limit reached is a termination reason, never
  convergence (as ADR-0009).
* Generic over `Real` (ADR-0002): one algorithm per method for f64, double-double and f128.
* L2 rules (ADR-0001): `no_std` without `alloc`, wasm32, depends only on L0-L2.
* Determinism (NUM-006, NUM-015): same inputs, same f, same pinned commit, same evaluation points
  and result bits on every target.
* Clean room (ADR-0004, AGENTS.md rule 7): algorithms from papers; no GPL, LGPL or non-free code
  read (in particular no GSL, no Numerical Recipes). QUADPACK is in the public domain and could be
  read, but neither its sources nor its book were opened for this ADR (see More Information).

## Considered Options

### A. Rules
* **A1. Gauss–Legendre (fixed n) and Gauss–Kronrod pairs G_n K_(2n+1) for n = 7, 10, 15, 20, 25,
  30, plus tanh–sinh with level refinement; Clenshaw–Curtis deferred.**
* A2. A1 plus Clenshaw–Curtis now.
* A3. Gauss–Kronrod only (no double-exponential rule).
* A4. Tanh–sinh only.

### B. Nodes and weights in double-double
* **B1. Committed tables (normalised double-word pairs, with the complements 1 − |x|) for the
  Gauss–Kronrod pairs, produced by an mpmath generator merged first (TST-006), checked by tests;
  Gauss–Legendre nodes for any n computed at run time by Newton's method on P_n in `T`; tanh–sinh
  nodes computed at run time from `exp`.**
* B2. Everything at run time (Newton for Gauss, an eigenvalue method for Kronrod).
* B3. Everything from committed tables, including Gauss–Legendre for a fixed list of n.

### C. Adaptive driver storage
* **C1. Global adaptive subdivision with a binary max-heap in a caller-supplied slice of segments;
  a convenience entry point with a fixed internal stack array of 256 segments.**
* C2. A const-generic capacity `integrate::<N>` only.
* C3. An `alloc` feature with a growable heap.
* C4. Recursive (local) adaptive subdivision without a global queue.

### D. Error estimate of a Gauss–Kronrod segment
* **D1. |K − G| plus a rounding floor ρ, without QUADPACK's scaling.**
* D2. QUADPACK's scaled estimate (Piessens et al. 1983, as described by Gonnet 2010, Section 2.4,
  eq. (26)).
* D3. A null-rule or interpolation-based estimate (Berntsen & Espelid; Gonnet 2010, Section 4).

### E. Error estimate of tanh–sinh
* **E1. |S_m − S_(m−1)| plus the outermost terms plus a rounding floor (conservative).**
* E2. Bailey, Jeyabalan & Li 2005's projection 10^d with d = max(d1²/d2, 2 d1, d3, d4).

### F. Infinite intervals
* **F1. One rational map for every rule: [a, ∞) by x = a + (1 − s)/s, s ∈ (0, 1], with the
  Jacobian 1/s², computed from the distance 1 − s; (−∞, b] mirrored; (−∞, ∞) split at 0.**
* F2. Rule-specific maps (exp–sinh and sinh–sinh double-exponential transforms for tanh–sinh;
  QUADPACK-style map for Gauss–Kronrod).

### G. Endpoint information for the integrand
* **G1. Two closure kinds: plain `FnMut(T) -> T`, and a point closure receiving x together with
  its distances to both ends computed without cancellation.**
* G2. Plain closures only.

### H. API error path
* **H1. A result struct for every input with a `#[non_exhaustive]` termination enum (no
  `Result`, no panic), as ADR-0009 D1.**
* H2. `Result<Value, Error>`.

## Decision Outcome
Chosen: **A1, B1, C1, D1, E1, F1, G1, H1**, as follows.

### Scope
In scope: ∫_a^b f(x) dx for a real f of one real variable, a and b finite or infinite, in f64 and
double-double (f128 builds, without stated bounds): fixed Gauss–Legendre rules, Gauss–Kronrod rule
pairs, the globally adaptive Gauss–Kronrod driver, and tanh–sinh with level refinement. Out of
scope for this ADR: Clenshaw–Curtis (deferred, below), multidimensional and vector-valued
integrals, Cauchy principal values, weight functions (Gauss–Jacobi, Gauss–Laguerre, Gauss–Hermite),
oscillatory integrals on infinite intervals (Fourier integrals; Bailey, Jeyabalan & Li 2005's
problem 15, ∫_0^∞ sin t/t dt, defeats all three of their schemes at 400 digits), extrapolation
(Wynn's ε-algorithm as in QUADPACK's QAGS), caller-supplied break points (a caller splits the
interval at known interior singularities and adds the results), interval or directed-rounding
enclosures, and anything astrodynamical: the apsidal-angle and clock integrands, their turning
points and their substitutions stay in FerroAstro (ADR-0001, AGENTS.md rule 8).

### Crate
`ferro-fidelity-quad`, layer L2, `no_std` without `alloc`, the same `std`/`libm` features as
`ferro-fidelity-real`, building for wasm32 in both feature sets (DEP-010). Its only run-time
dependency is `ferro-fidelity-real`: the driver needs no root finder (turning points are the
caller's), so the same-layer edge to `ferro-fidelity-roots` that ROADMAP step 6 allows is not used.

### API (H1, G1; API-004)
A sketch (names may change in review; the fields and reasons may not):

```rust
pub struct Tolerance<T> { pub abs: T, pub rel: T }   // tau = abs' + rel'·|I_hat|, floors below
pub struct Point<T> { pub x: T, pub to_a: T, pub to_b: T } // distances to the ends (inf if infinite)
pub trait Integrand<T> { fn eval(&mut self, p: &Point<T>) -> T; const USES_DISTANCES: bool; }
// blanket impl for F: FnMut(T) -> T (plain); wrapper WithDistances<F: FnMut(&Point<T>) -> T>.
pub enum KronrodPair { G7K15, G10K21, G15K31, G20K41, G25K51, G30K61 }
pub struct Options<T> {
    pub tol: Tolerance<T>,
    pub pair: Option<KronrodPair>,  // default: G7K15 when EPSILON >= 2^-60 (f64), else G15K31
    pub max_evals: Option<u32>,     // default: the method's guaranteed bound (below)
    pub max_level: Option<u32>,     // tanh–sinh; default 8 (f64), 10 (double-double, f128)
}
#[non_exhaustive]
pub enum Termination {
    Converged,          // error estimate <= tau
    EvaluationBudget,   // the next step would exceed max_evals
    CapacityExhausted,  // no free segment for the next bisection (Gauss–Kronrod)
    LevelLimit,         // max_level completed without convergence (tanh–sinh)
    IntervalResolution, // the next segment or node would no longer be distinct from an end
    RoundoffLimited,    // the worst segment's |K − G| is at or below its rounding floor
    NanEncountered,     // f returned NaN (last_x is the point)
    NonFiniteValue,     // f returned ±inf (last_x is the point)
    InvalidInput,       // a NaN end (NaN tolerances are raised to the floors, below)
}
#[must_use]
pub struct QuadResult<T> {
    pub value: T, pub error_estimate: T, pub tolerance: T, // I_hat, E_hat and tau in force
    pub evaluations: u32, pub max_evals: u32,
    pub subintervals: u32,       // segments in use (Gauss–Kronrod) or pieces (tanh–sinh)
    pub level: u32,              // last completed level (tanh–sinh), 0 for Gauss–Kronrod
    pub last_x: T,               // the last abscissa evaluated
    pub termination: Termination,
}
impl<T> QuadResult<T> { pub fn converged(&self) -> bool; }   // termination == Converged

pub struct RuleSum<T> { pub value: T, pub abs_sum: T, pub evaluations: u32 } // no estimate
pub fn gauss_legendre_nodes<T: Real>(n: usize, x: &mut [T], w: &mut [T]) -> NodeReport<T>;
pub fn gauss_legendre_rule<T, I>(f: I, a: T, b: T, x: &[T], w: &[T]) -> RuleSum<T>;
pub fn gauss_kronrod_rule<T, I>(f: I, a: T, b: T, pair: KronrodPair) -> (RuleSum<T>, T); // (K, G)
pub fn integrate<T: Real, I: Integrand<T>>(f: I, a: T, b: T, o: &Options<T>) -> QuadResult<T>;
pub fn integrate_with_workspace<T, I>(f: I, a: T, b: T, o: &Options<T>,
                                       ws: &mut [Segment<T>]) -> QuadResult<T>;
pub fn tanh_sinh<T: Real, I: Integrand<T>>(f: I, a: T, b: T, o: &Options<T>) -> QuadResult<T>;
```

Fixed rules return a `RuleSum`, not a `QuadResult`: a single rule application has no error
estimate, and the type says so. `Termination` is `#[non_exhaustive]` as in ADR-0009 (ADR-0006
pre-0.1 policy).

**Input rules.** a > b integrates over [b, a] and negates the value (the result for (b, a) is the
bitwise negation of the result for (a, b), with the same evaluation points); a == b (including two
equal infinities) returns +0 with estimate 0, `Converged` and no evaluation; a NaN end returns
`InvalidInput` with value NaN and no evaluation. f is never evaluated at a finite end in
distance terms nor at an infinite abscissa: every node is strictly inside, with both distances to
the ends positive. A plain closure sees only x, so its nodes must also be distinct from the ends as
numbers (a node whose x rounds to a finite end is not used, see Resolution below); a point closure
may receive an x that rounds to a finite end, with its distance to that end positive and exact
(in f64 on [1, 1 + EPSILON], 8 of the 15 nodes of G7K15 have x = 1.0; clarified in the review of
ROADMAP 6.3). Tolerances: abs′ = max(abs, 2⁻¹⁰²²), rel′ =
max(rel, 4·EPSILON), with EPSILON = `Real::EPSILON` (2⁻⁵² f64, 2⁻¹⁰⁴ double-double); negative or
NaN tolerances are raised to the floors, +∞ lowered to `f64::MAX` (as ADR-0009 and API-003); τ =
abs′ + rel′·|Î|. The relative floor is 4·EPSILON, not EPSILON, because the value is a sum: the
global sum's own rounding is a few EPSILON·∑|I_i|.

### Rules and their nodes (A1, B1; NUM-016)
* **Gauss–Legendre, any n, at run time.** Newton's method on P_n in `T`, with P_n and P_(n−1) by
  the three-term recurrence (k + 1) P_(k+1) = (2k + 1) x P_k − k P_(k−1), the derivative P_n′ =
  n (P_(n−1) − x P_n)/((1 − x)(1 + x)) and the starting values cos(π (j − 1/4)/(n + 1/2)), all as
  stated in Bailey, Jeyabalan & Li 2005, Section 3 (QUADGS); 1 − x² is formed as (1 − x)(1 + x).
  Weights w_j = 2/((1 − x_j)(1 + x_j) P_n′(x_j)²). Newton stops when the correction is at most
  2·EPSILON·max(|x|, 1/8), then takes one more step; at most 100 steps per node, and a node that
  has not met the test is reported (`NodeReport`), never hidden. **Correction (maintainer
  decision of 2026-12-06, ROADMAP 6.2):** this ADR first stated the purely relative test
  2·EPSILON·|x|, which a node near 0 cannot meet (its Newton correction stalls at the absolute
  rounding level of P_n/P_n′; in f64, n = 124 had such a node at x ≈ 0.0126, and 47 orders up to
  n = 1000 did). Below |x| = 1/8 the test is now absolute, EPSILON/4: eight times tighter than
  the absolute f64 accuracy claim below, measured to need a scale of at most 0.04 (f64, n ≤ 1000;
  none in double-double, n ≤ 256), and a power of two (a scale ∝ 1/n would not do: the need
  reaches 7.9/n). With it no order reports a stalled node for n ≤ 1000 (f64) and n ≤ 256
  (double-double), and the measured node and weight errors are unchanged. Cost O(n²) per rule; the caller supplies
  the buffers (no allocation). **Accuracy claim (engineering target):** for n ≤ 128, nodes within
  2·EPSILON (f64) and 4·EPSILON (double-double) absolute, weights within (n²/4 + 16)·EPSILON (f64)
  and (n²/2 + 16)·EPSILON (double-double) relative, against the reference table of ROADMAP 6.1.
  The weight error grows like n² because the weight's sensitivity to its node grows like n² near
  ±1 (a node error of 0.3·EPSILON gave a weight error of 1300·EPSILON at n = 128 in the binary64
  part of the calibration model, below); this is why the committed tables are preferred where they exist.
  Golub & Welsch 1969 (nodes as eigenvalues of the Jacobi matrix) is the alternative; it needs a
  symmetric tridiagonal eigensolver, which ferro-fidelity does not yet have (ROADMAP step 7), and
  its source was not opened.
* **Gauss–Kronrod, committed tables.** The pairs G7K15, G10K21, G15K31, G20K41, G25K51 and G30K61
  (chosen here, from 15 to 61 points; G_n is exact to degree 2n − 1 and K_(2n+1) to degree 3n + 1,
  Gonnet 2010, Section 2.4). For each
  pair the table holds the K nodes x_k ∈ (−1, 1) in ascending order, the complements c_k = 1 − |x_k|,
  the K weights and the G weights (on the G nodes, which are the odd-indexed K nodes), each as the
  normalised double-word pair nearest to a 45-digit reference (|lo| ≤ ulp(hi)/2), so each entry is
  within 2⁻¹⁰⁶ relative of the reference; f64 uses the leading words. The complement is stored, not
  computed, so the distance of a node to the nearer end of its segment is hw·c_k without
  cancellation. **Generator (ROADMAP 6.1, merged before the tables):** in mpmath, the Stieltjes
  polynomial E_(n+1) (monic, orthogonal to x^k P_n for k = 0..n) is found by solving its
  orthogonality conditions **exactly in rational arithmetic** (`fractions.Fraction`; Legendre
  moments are rationals); its roots and those of P_n are refined at 256 bits and again at 384 bits,
  both rounding to the same 45 digits; the weights come from the exactness conditions ∑ w x^k =
  ∫ x^k for k = 0..2n (K) and k = 0..n − 1 (G), solved at both precisions; the generator checks
  interlacing, positivity and exactness up to degree 3n + 1 (K) and 2n − 1 (G) at 384 bits. Kronrod 1965 is the origin of the rules and Laurie 1997 the standard algorithm (a
  Jacobi–Kronrod matrix); neither was opened, and this generator does not use Laurie's method, so
  no claim rests on them. The Rust tests check each table against the run-time Gauss–Legendre
  nodes (two independent derivations of the Gauss nodes), exactness in `T`, symmetry and
  positivity.
* **Tanh–sinh** (Takahasi & Mori 1974; as described in Bailey, Jeyabalan & Li 2005, Sections 3
  and 4). On [−1, 1], x = tanh(π/2 · sinh t), nodes t = kh with h = 2⁻ᵐ at level m (level 0: all
  integers k; level m > 0: the odd k only, so levels nest and earlier evaluations are reused).
  Each node is computed at run time from two `exp` calls: e = exp(|t|), s = (π/2)(e − 1/e)/2,
  q = exp(−2s); then 1 − |x| = 2q/(1 + q) (the complement, never 1 − x by subtraction; BJL 2005
  store 1 − x_j for the same reason) and the weight (π/2) cosh t · 4q/(1 + q)². A node is used
  while q ≥ EPSILON² (an f-independent truncation: t ≤ 3.8268 for f64, 4.5196 for double-double),
  so that an integrand growing like (1 − |x|)^(−1/2) contributes terms of order EPSILON at the
  last node (BJL 2005's "secondary epsilon" ε₂ = ε₁² serves the same purpose). With a plain
  closure, a node whose abscissa is not distinct from an end ends the sweep on that side (the
  integrand cannot be evaluated closer to that end). **The cut rule depends on the backend and is
  decided here explicitly:** in f64 the abscissa is the binary64 number a + d or b − d, so nodes
  with d below half an ulp of the end are cut (on [−1, 1], 1 − |x| < 2⁻⁵⁴: five nodes per side with
  t ≥ 3.25 at level 3); **in double-double a node is cut when the double-word end ± d, formed by
  exact two_sum, equals the end** (decided on the double-word, never by 106-bit rounding of 1 ± d).
  For an end whose low word is zero (a binary64 number such as 0, ±1, 3 or 1 + 2⁻²⁰) two_sum keeps
  d in the low word and the node is cut only once d underflows; for an end with a non-zero low word
  the cut comes much earlier: b = FRAC_PI_2 in double-double has a low word of about 6·10⁻¹⁷, so
  b − d equals b once d < about 6·10⁻³³, and nodes are cut in the double-double runs of BJL03,
  BJL09 and BJL10 (BJL03 evaluates 268 of the 289 nodes of level 5). An implementation must apply
  the equality test itself, never a threshold on d: evaluating f at x == b would break "never
  evaluated at a finite end" (for BJL10, cos(b) < 0 gives NaN). A run that then fails to converge reports
  `IntervalResolution` when the outermost terms of a cut side alone exceed τ (the missing end is
  the reason; the caller should pass distances, G1), and `LevelLimit` otherwise. Nodes are not tabulated: a
  table of the 9257 double-double nodes of level 10 would be about 300 KiB, and `exp` is part of
  the reproducibility contract already. Level counts per finite piece: 1 + 2⌊t_max·2ᵐ⌋, so 61, 123,
  245, 489, 979, 1959 at levels 3-8 (f64) and 73, 145, 289, 579, 1157, 2315, 4629, 9257 at levels
  3-10 (double-double).
* **Clenshaw–Curtis: deferred (A1 over A2).** Issue #21 does not ask for it; its run-time weights
  without allocation cost O(N²) cosine evaluations per level (or a caller buffer and an FFT,
  ROADMAP step 8), and its role (a nested rule with a level-difference estimate) is covered by
  tanh–sinh. ROADMAP sub-step 6.5 is kept as a placeholder; a later ADR may add it with its own
  vectors. Clenshaw & Curtis 1960 was not opened.

**Why A1.** Gauss–Kronrod is the right rule for smooth integrands (fastest on BJL 2005's problems
1-4 in their Table 1) and is what an adaptive driver needs (a nested estimate per segment);
tanh–sinh handles endpoint singularities, including the inverse-square-root singularities of
issue #21, at full precision with tens to hundreds of evaluations where bisection-based
Gauss–Kronrod needs thousands (BJL 2005, Tables 1-3, Section 8: their Gaussian scheme reached only
10⁻⁵ on problems 7, 10 and 12 while tanh–sinh reached the target). A3 fails the apsidal use; A4
fails interior peaks (the PEAK and DISC rows: tanh–sinh is not adaptive in x).

**Why B1.** Kronrod nodes at run time need either an eigensolver (Laurie 1997) or a root finder on
a polynomial whose coefficients must themselves be computed accurately; a table generated once in
exact rational plus multiprecision arithmetic, checked by independent tests, is simpler and more
accurate (one rounding per entry). NUM-006 already requires constants to be exact binary64 values
or normalised double-word pairs. Gauss–Legendre for arbitrary n cannot be tabulated, so Newton on
P_n stays at run time (B3 would restrict n); tanh–sinh nodes are cheap from `exp` (B2's cost is
only in the Kronrod case).

### Adaptive driver (C1, D1; NUM-017)
**Algorithm.** Globally adaptive subdivision (as QUADPACK's QAG, described in Gonnet 2010,
Section 2.4): apply the pair to the whole interval (or to each piece of an infinite one); then
repeatedly bisect the segment with the largest error estimate, until the summed estimate is at most
τ or a limit is reached. Each step: (1) Î = ∑ I_i and Ê = ∑ E_i by Neumaier summation over the
segments in workspace order (recomputed from scratch each step, so no running update drifts);
(2) Ê ≤ τ: `Converged`; (3) the worst segment (heap top; on equal estimates the lower piece goes
first, then the segment whose offsets are measured from the lower end of its piece (a, or s = 0
on a ray; the whole piece before either), then the smaller offset, so the order is total;
decided explicitly in the review of ROADMAP 6.3) has |K − G| ≤ ρ: `RoundoffLimited`; (4) it cannot be bisected
(below): `IntervalResolution`; (5) no free segment: `CapacityExhausted`; (6) the two children would
exceed max_evals: `EvaluationBudget`; (7) otherwise evaluate both children and replace the parent.
A NaN or infinite value stops the run at once (`NanEncountered`, `NonFiniteValue`), reporting the
totals of the last complete state (before the failing split; value NaN and estimate +∞ if the first
rule application failed) and the offending abscissa in `last_x`. Within a rule the nodes are
evaluated in ascending table order (x from −1 to 1). **Overflow of the sums (review of ROADMAP
6.3):** when every segment is finite but Î or Ê is not (an overflow, for example two spikes each
holding more than half of the largest finite number), the run stops at step (1) with
`NonFiniteValue`, reporting the non-finite sum (an Ê that is NaN as +∞); bisection cannot make
the sum finite, and without this test a value of +∞ would meet τ = +∞ and report `Converged`.

**Segment estimate (D1).** E = |K − G| + ρ (Piessens' 1973 estimate, eq. (24) of Gonnet 2010,
also used by Matlab's quadgk according to Gonnet), with ρ = (m + 2)·EPSILON·hw·∑|w_k f(x_k)| (m = number of
K nodes): the a priori bound on the rounding of an m-term sum, so that the estimate never claims
more accuracy than the arithmetic carries. **No QUADPACK scaling (D1 over D2):** as reported by
Gonnet (arXiv:1003.4629, Section 2.4, eq. (26) and Fig. 1; QUADPACK itself, its book and its
sources, was not opened), QUADPACK's QAG replaces |G − K| by Ĩ·min(1, (200|G − K|/Ĩ)^(3/2)), whose
break-even point is fixed at about 1.25·10⁻⁶ and which is "increasingly optimistic for error
estimates below that threshold"; Gonnet's tests attribute QUADPACK's false positives partly to this
scaling (Section 5). Every statement here about QUADPACK's estimate is Gonnet's report, not a
reading of QUADPACK. In double-double, where tolerances go down to 10⁻³⁰, a fixed scaling
calibrated for single precision would be far too optimistic. |K − G| estimates the error of G, so
it overestimates the error of the reported K for smooth f; the cost is extra subdivision (more
evaluations than QAG would use), which is why every evaluation count here is an engineering target,
not a published count. D3 (Berntsen–Espelid null rules, Gonnet's interpolation estimates) is better
founded but more code; Gonnet 2010 reports that no estimator is free of false positives; a later
ADR may add one.

**Workspace (C1).** A segment is (piece, origin end, offsets u0 < u1 from that end, K, E, |K − G|,
ρ): six `T` values and two small integers (about 112 bytes in double-double). Segments live in a
binary max-heap on E inside the caller's `&mut [Segment<T>]`: no allocation, any capacity, and a
caller with `std` can pass a `Vec`'s slice. `integrate` uses an internal stack array of **256
segments** (about 28 KiB in double-double, 15 KiB in f64), and this default stays at 256: a larger
stack array is a problem for `no_std` targets and for wasm32's small default stack (maintainer
decision of 2026-12-06). **Cases that need more segments use `integrate_with_workspace` with a
caller-supplied slice** (from a static, a larger stack frame the caller controls, or a `Vec` under
`std`). C2 (const generics only) puts large
arrays on the caller's stack with no way to use heap memory; C3 (an `alloc` feature) breaks the
`no_std`-without-`alloc` rule of the L2 crates (DEP-009) and lets Cargo feature unification change
behaviour silently; C4 (local recursion) cannot apply a global tolerance and needs a recursion
depth bound in place of a capacity. **Trade-off stated:** with 256 segments, a double-double run on
an integrand with inverse-square-root singularities at both ends exhausts the capacity before
reaching 10⁻²⁸ (rows QUAD-DD-APSIDAL1-GK256-EST and -EVALS): bisection gains a factor √2 per level at each end,
so about 190 levels per end are needed. The double-double rows for the endpoint-singular cases
(BJL05-BJL10, BJL12, APSIDAL1-3) therefore run with a caller-supplied slice of 1024 segments, not
with the default, and say so; tanh–sinh does the same work with 145-289 evaluations.

**Guaranteed bound and default budget (NUM-019).** Starting from p pieces (1 or 2), every
bisection adds one segment, so with capacity C there are at most C − p bisections and at most
m(2C − p) ≤ m(2C − 1) evaluations. The default max_evals is m(2C − 1) (7665 for G7K15 and 256
segments, 15841 for G15K31). Counts are `u32`, and m(2C − 1) exceeds `u32::MAX` once C > about
(2³² / m + 1)/2 (35 million segments for G30K61): the default is computed in `u64` and saturated
to `u32::MAX`, and the evaluation counter never exceeds max_evals, so no count overflows. So with the defaults `EvaluationBudget` cannot occur and a run ends by
convergence, capacity, resolution or rounding; a caller may set a lower budget.

**End-relative offsets (G1).** A piece is described by its half-length H = b/2 − a/2, which is
finite for any finite ends (b − a overflows for a = −MAX, b = MAX; the half-width form is ADR-0009's),
and b − a is never formed. Each segment stores offsets from the original end it is nearer to: the
first bisection of a piece produces [0, H] measured from a and [0, H] measured from b, and later
bisections keep the origin. With the stored complements c_k, every node's distance to its nearer end
is u0 + hw·c_k or u1 − hw·c_k, and to the far end (H − u) + H ≥ H, both without cancellation or
overflow; x = a + u or b − u is formed only for the closure's x. The rounding of H is made once and
moves the integral by at most 2·EPSILON·|f(m)|·H, inside ρ. **Resolution:** with a plain closure a
segment is not bisected once hw ≤ 2¹²·EPSILON·max(|x_lo|, |x_hi|): in f64 its nodes would no longer
be distinct binary64 numbers; in double-double they stay distinct double-words (the low word holds
the offset), but the offset reaches the closure only to 53 bits, so the limit is kept as a policy
that bounds the work rather than as a representability limit. With a point closure the limit is
hw ≤ 2¹²·EPSILON·u0 (u0 > 0), and always hw < 2⁻⁹⁶⁰; its x may then round to the end (the
distances do not), as stated in the input rules. With a plain closure a node whose x would round
to a finite end is never used: a half with such a node is not bisected (`IntervalResolution`),
which on a ray from a large finite end can happen in the first application (f64,
∫ from 10¹⁴ to ∞ of x⁻²: no evaluation) or after it ([4·10¹³, ∞): one application). This is the decisive point for apsidal
integrals. **In f64** a plain closure cannot see the integrand closer than one ulp of a non-zero
end, where an inverse-square-root singularity still holds a mass of order √ulp (about 10⁻⁸); the
plain rows of APSIDAL1 and BJL07 register that the driver stops with `IntervalResolution` and an
estimate that still covers the error, and that tanh–sinh stops with `IntervalResolution` (its
cut terms exceed τ). **In double-double** there is no √ulp stall: the abscissa end ± d is held
exactly as a double-word, but x − a is recovered with a relative error up to about 2⁻⁵³ for offsets
near 2⁻⁵³|a| (the low word holds d to 53 bits), so a plain closure integrates an inverse-square-root
singularity at a non-zero end only to about 10⁻²⁶ relative: the calibration model ends the plain
tanh–sinh rows with `LevelLimit` near 10⁻²⁶ (estimate not required to cover the error) and the
plain Gauss–Kronrod rows with `IntervalResolution` (the policy above). The point-closure rows
converge to 10⁻²⁸ in both precisions.

### Tanh–sinh driver (E1; NUM-018)
Levels m = 0, 1, …, max_level. T_m = ∑ (weight × value) over all nodes so far, by Neumaier
summation in the order center, right side outwards, left side outwards; S_m = h·hw·T_m (h a power of
two, so only the multiplication by hw rounds). **Estimate (E1):** E_m = |S_m − S_(m−1)| +
h·hw·(|term| at the outermost node of each side at level m) + 64·EPSILON·h·hw·∑|terms|; convergence
is allowed from level 3 (BJL 2005 set the estimate to 1 for the first two levels): `Converged` at
the first m ≥ 3 with E_m ≤ τ, reporting S_m and E_m. |S_m − S_(m−1)| is essentially the error of
S_(m−1); for the double-exponential convergence BJL 2005 observe (correct digits roughly doubling
per level, their Table 3) it overestimates the error of S_m by orders of magnitude, so the reported
estimate is conservative and costs one extra level. **E2 rejected for the reported estimate:** BJL
2005's projection 10^(d1²/d2) assumes that doubling and is within "four orders of magnitude" of the
actual error in their tests (Section 8), in both directions; it is not an upper estimate. A level
is started only if all the nodes it would evaluate fit within max_evals (`EvaluationBudget`); that
count uses the q test and the end-cut test above, both known before f is called; after max_level,
`LevelLimit` (or `IntervalResolution`, above). Default budget: the guaranteed bound, the node count
of max_level (1959 f64, 9257 double-double per finite piece).

### Infinite intervals (F1)
[a, ∞) maps to s ∈ (0, 1] by x = a + (1 − s)/s, dx = ds/s² (the map s = 1/(t + 1) of BJL 2005,
Section 6, for their problems 11-14); (−∞, b] by x = b − (1 − s)/s; (−∞, ∞) is split at 0 into two
pieces. Both drivers apply their rules in s and form x − a = d/s from the node's distance d = 1 − s
to the end s = 1, so the finite end is approached without cancellation (a point closure receives
to_a = d/s and to_b = +∞). An integrand decaying like x^(−p) becomes s^(p − 2) near s = 0: integrable
for p > 1, singular for 1 < p < 2 (tanh–sinh handles it, Gauss–Kronrod bisects towards s = 0), and
divergent for p ≤ 1, which the drivers report as non-convergence. F2's double-exponential maps
(Mori & Sugihara 2001, not opened) converge faster on some integrands but double the code paths; a
later ADR may add them.

### Endpoint singularities, interior difficulties, non-finite values
Endpoint singularities: tanh–sinh with a point closure is the recommended method (rows
QUAD-*-APSIDAL*-TS-*, BJL05-BJL10, BJL12); the Gauss–Kronrod driver converges by bisection towards
the end at higher cost, with a point closure for singularities at non-zero ends. Interior
singularities and discontinuities: the caller splits the interval; the driver handles a jump by
bisection (DISC rows) and tanh–sinh does not (it reports `LevelLimit`). A NaN or ±∞ from f stops the
run with `NanEncountered` or `NonFiniteValue`; nothing is skipped or replaced silently.

### Error model: what is guaranteed and what is pre-registered
* **Guaranteed** (for any f): termination within the stated evaluation bounds; the reported
  fields mean what they say; `Converged` only when Ê ≤ τ; no NaN or ∞ in a `Converged` value;
  determinism (NUM-020). For polynomials of degree at most 2n − 1 (G_n) or 3n + 1 (K_(2n+1)) a
  single rule application is exact up to rounding and table errors (the QUAD-*-POLY rows).
* **Not guaranteed:** that Ê ≥ |Î − I| for a black-box f, or that `Converged` means |Î − I| ≤ τ.
  The rows QUAD-*-BLIND-BUMP-* register a case where both drivers report `Converged` with value 0
  and estimate 0 although the integral is 2.4·10⁻⁶ (a Gaussian bump of width 2⁻²⁰ that no node of
  the first applications sees). The evaluation error of f itself (E_f) is invisible to any
  estimate: |Î − I| ≤ Ê + ∑ w|ε_f| at best.
* **Pre-registered on the test suite**, per case, method and precision: the termination reason;
  for runs expected to converge, the achieved error |Î − I| ≤ B·τ with B = 1 + R/τ (rounded up to a
  tenth), where 1 stands for Ê ≤ τ on convergence and R = 64·EPSILON·∫|f| (f64) or
  256·EPSILON·∫|f| (double-double) is the allowance for f's own evaluation error (the functions of
  ADR-0008 have bounds of 1-2 ulp in f64 and up to 256 u² = 64·EPSILON in double-double); whether
  the estimate must bound the true error on that case (EST rows: |Î − I| ≤ Ê), marked "no" where
  the literature or the calibration model says it can fail (discontinuities, Gonnet 2010 Section 5;
  tanh–sinh on interior peaks); and evaluation counts.

### Determinism, no allocation, no_std (NUM-020, API-004, DEP-010)
NUM-006's rules (round-to-nearest-even, no fast-math, no reassociation, FMA only where written,
fixed order, no CPU-feature dispatch, exact constants). Fixed node order within a rule, fixed sweep
order in tanh–sinh, Neumaier sums in a fixed order, a heap with a total tie-break, and stopping
tests on computed values only, so the sequence of evaluation points and every result field are
bit-identical across targets for a deterministic f. A digest set QUAD pins them when the crate
lands (ROADMAP 6.6). All state is on the stack or in the caller's slice; closures are generic, so
there is no boxing.

### Evidence (pre-registered in `tests/vectors/quadrature.toml`)
* **Test integrals.** Bailey, Jeyabalan & Li 2005, Section 6, problems 1-14 with their closed-form
  values (problem 15 is out of scope, above): smooth (1-4), infinite derivative at an end (5, 6),
  integrable endpoint singularities (7-10; problems 9 and 10 written with u = π/2 − t so the
  singularity sits at 0), infinite intervals (11-14, with BJL's map). The double-double BJL10 rows
  (√(cos u/sin u)) rely on the double-double `sin` being relative-accurate for small arguments
  (REAL-DD-SIN-SMALL-REL-ERR, 64 u² on |x| ≤ π/4) and on `cos` near π/2 being reduced by the
  three-word π/2 to that same small-argument kernel, which makes cos relative-accurate next to π/2
  down to the precision of the three-word constant; nodes closer to π/2 than that carry integrand
  values far below τ. Chosen here, with closed
  forms: the apsidal-type ∫_1^3 dx/√((x − 1)(3 − x)) = π, ∫_1^3 dx/(x√((x − 1)(3 − x))) = π/√3 and
  the narrow ∫_1^(1+2⁻²⁰) of the same = π/√(1 + 2⁻²⁰) (inverse-square-root singularities at both
  ends); a peak 1/((x − 5/16)² + 2⁻²⁰) on [0, 1]; an oscillatory e^x cos 100x on [0, 1] (∫|f|/|I| ≈
  80); Runge's 1/(1 + 25x²) on [−1, 1]; e^(−x²) on (−∞, ∞); a jump at the binary64 number nearest
  1/3; monomials for the fixed rules; and behaviour cases (blind bump, NaN, ±∞, a NaN end, equal and
  reversed ends, a divergent integral, a caller's budget). Kahaner's 1971 test set and the
  QUADPACK book's test families were considered and not opened; no row rests on them. Every exact
  value has a closed form, so no golden table of integrals is needed; the generator of ROADMAP 6.1
  produces the node tables and also checks every closed form numerically.
* **Per run:** the error row (B·τ), the EST row where the estimate must bound the error, the
  evaluation row (engineering target), the termination in QUAD-TERMINATION-MISMATCHES, the
  guaranteed bounds QUAD-BOUND-GK-EVALS and QUAD-BOUND-TS-EVALS, and the exact behaviour rows.
* **Calibration, stated plainly.** The evaluation targets and the "estimate must bound" flags were
  calibrated on the calibration model `tools/quad_calibration.py`, a model of these algorithms in mpmath at 53 and 106 bits
  (each operation correctly rounded, so an approximation of binary64 and double-word arithmetic,
  not a bit-exact model; the Kronrod tables computed by the method above at 80 digits), not on the
  Rust implementation, which does not exist. It is committed so that the calibration is
  reproducible (maintainer decision of 2026-12-06): `cd tools && uv run python quad_calibration.py`
  prints the termination, evaluations, segments or level and error ratios of every registered run
  (`--gauss-legendre` the binary64 Gauss–Legendre figures); every calibrated row records the
  model's SHA-256, that command and the model's count and termination, and
  `tools/tests/test_quad_calibration.py` checks the hash and re-runs a subset. It produces no
  table. The model ends the double-double OSC Gauss–Kronrod run with `RoundoffLimited` (τ =
  10⁻²⁸|I| is below the rounding floor of a sum with ∫|f|/|I| ≈ 80), and that is the registered
  termination. Targets are about twice the model's counts plus
  one rule application (Gauss–Kronrod) or the next level's count (tanh–sinh). They are engineering
  targets, not published counts: BJL 2005 publish levels and times at 400 and 1000 digits, not
  binary64 or double-double counts.

### Consequences
* Good: every result says what it reached and why it stopped; budgets are justified by guaranteed
  bounds; the apsidal case has a path to full double-double accuracy (tanh–sinh with distances).
* Good: one generic implementation per method for f64, double-double and f128; Kronrod tables with
  one rounding per entry and an independent check.
* Good: the error model separates what the estimate covers from what it cannot (f's evaluation
  error, features no node sees), and registers a known false convergence instead of hiding it.
* Bad: the unscaled |K − G| costs evaluations; the point-closure API is a second way to call each
  driver; Clenshaw–Curtis and extrapolation are not provided.
* Bad: the targets are calibrated on a model, not on the implementation, and may need a
  golden-change if the implementation differs; the f64 node tables duplicate the double-double ones' leading words.

### Confirmation
Today, review: this ADR, the requirements (NUM-016 to NUM-020, API-004, DEP-010) and
`tests/vectors/quadrature.toml` land before any implementation (TST-002, commit order checked in
review); `trace.py --check` validates the vector file. With the implementation: the generator and its
pytest checks (TST-006, ROADMAP 6.1) before the tables; the tests citing NUM-016 to NUM-020 and
API-004 against the registered rows; `tools/check_layers.py` with the crate in L2 (DEP-005,
DEP-010); the wasm32 job building the crate in both feature sets; the QUAD digest set in the
`digest (aarch64)` job (NUM-020).

## Pros and Cons of the Options

### A. Rules
* A1: good, covers smooth and endpoint-singular integrands as issue #21 asks; bad, two drivers.
* A2: good, the full roadmap list; bad, O(N²) weights or a buffer API for no requested use.
* A3: good, one driver; bad, thousands of evaluations and a resolution limit at singular ends.
* A4: good, one driver, best on singular ends; bad, fails on interior peaks and jumps.

### B. Nodes
* B1: good, one rounding per table entry, independent checks, arbitrary n for Gauss–Legendre;
  bad, a generator to maintain and tables to review.
* B2: good, no tables; bad, an eigensolver or polynomial root finding for Kronrod at run time.
* B3: good, best accuracy; bad, a fixed list of n.

### C. Storage
* C1: good, no allocation, caller decides memory, works with `Vec`; bad, a capacity to choose.
* C2: good, simple; bad, stack only.
* C3: good, no capacity limit; bad, breaks no-alloc and feature hygiene.
* C4: good, no queue; bad, no global tolerance.

### D. Segment estimate
* D1: good, conservative and precision-independent; bad, more evaluations.
* D2: good, fewer evaluations, decades of use; bad, optimistic below 1.25·10⁻⁶, calibrated for
  single precision.
* D3: good, better founded; bad, more code; still not a bound.

### E. Tanh–sinh estimate
* E1: good, conservative; bad, one extra level.
* E2: good, saves a level; bad, can under-estimate by orders of magnitude.

### F. Infinite intervals
* F1: good, one map, BJL 2005's own; bad, slower than double-exponential maps on some integrands.
* F2: good, faster; bad, more code paths; source not opened.

### G. Endpoint information
* G1: good, full accuracy at singular non-zero ends; bad, a second closure kind.
* G2: good, simple; bad, the apsidal integrals stop at about √ulp in f64 and about 10⁻²⁶ in
  double-double.

### H. API error path
* H1: good, the estimate reached is always reported; bad, callers must check `termination`.
* H2: good, idiomatic; bad, loses the estimate on failure.

## More Information
Sources **opened** for this ADR (retrieved 2026-12-06):
* Bailey, D. H., Jeyabalan, K. & Li, X. S. 2005, "A comparison of three high-precision quadrature
  schemes", Experimental Mathematics 14(3), 317-329, doi:10.1080/10586458.2005.10128931 (DOI checked
  with Crossref); the first author's copy (davidhbailey.com/dhbpapers/quadrature-em.pdf), sha256
  dccc1fe258020e78a70ce1ea218d046a55f9e13b08140ac1b9e3a4a285c65e05. Used: Sections 3-8 (QUADGS,
  QUADTS, the complement 1 − x_j, h = 2⁻ᵏ levels, the error estimate of Section 5, the 15 test
  problems of Section 6 and their closed forms, Tables 1-3).
* Gonnet, P. 2010, "A review of error estimation in adaptive quadrature", arXiv:1003.4629v2
  (published as ACM Computing Surveys 44(4), 2012, doi:10.1145/2333112.2333117, DOI checked with
  Crossref; the published version was not opened), sha256
  63946f35ef2907f30db5402eaf4d5f7da4432039b0882b28cbe84e9ccbe4c863. Used: Section 2.4 (QUADPACK's
  QAG estimate and its scaling, eq. (26), Fig. 1), Section 5 (false positives), Section 6.
* Not re-opened, cited as recorded in `tests/vectors/real-backends.toml` and
  `tests/vectors/elementary-functions.toml`: the operation and function bounds used in the budgets.

Sources **considered but not opened** (no claim here rests on them; DOIs checked with Crossref):
Golub, G. H. & Welsch, J. H. 1969, Math. Comp. 23(106), 221-230, doi:10.1090/S0025-5718-69-99647-1;
Kronrod, A. S. 1965, *Nodes and Weights of Quadrature Formulas*, Consultants Bureau; Laurie, D. P.
1997, Math. Comp. 66(219), 1133-1145, doi:10.1090/S0025-5718-97-00861-2; Takahasi, H. & Mori, M.
1974, Publ. RIMS Kyoto Univ. 9(3), 721-741, doi:10.2977/prims/1195192451; Mori, M. & Sugihara, M.
2001, J. Comput. Appl. Math. 127(1-2), 287-296, doi:10.1016/S0377-0427(00)00501-X; Piessens, R., de
Doncker-Kapenga, E., Überhuber, C. W. & Kahaner, D. K. 1983, *QUADPACK*, Springer Series in
Computational Mathematics 1, doi:10.1007/978-3-642-61786-7 (public domain; neither the book nor the
Fortran sources were opened; QAG's estimate is cited through Gonnet 2010); Clenshaw, C. W. &
Curtis, A. R. 1960, Numer. Math. 2, 197-205, doi:10.1007/BF01386223; Kahaner, D. K. 1971 (test
set, cited through Gonnet 2010); Davis, P. J. & Rabinowitz, P. 1984 (quoted through BJL 2005). No
implementation, permissive or otherwise, was read for this ADR (in particular not GSL, not mpmath's
sources, which are used only as a black box by the generator).

Related: ADR-0001 (layers, growth rule), ADR-0002 (`Real`), ADR-0003 (vectors), ADR-0004 (clean
room), ADR-0008 (reproducibility rules, function bounds), ADR-0009 (result-type pattern, tolerance
floors, termination reporting); ROADMAP step 6; requirements NUM-016 to NUM-020, API-004, DEP-010,
TST-006; issue #21 (the consumer requirement).
