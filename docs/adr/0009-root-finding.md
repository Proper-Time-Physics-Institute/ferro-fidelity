---
status: proposed
date: 2026-12-06
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Generic root finding

## Context and Problem Statement
ROADMAP step 5 (package B of FerroAstro's solvers scoping proposal, split as decided in the
design review of 2026-11-23) is generic root finding in L2: "bisection, Brent or TOMS 748,
safeguarded Newton; every solver returns the bracket or residual it reached and never silently
hits an iteration cap. Kepler solvers stay in FerroAstro." ADR-0001 pre-places the crate name
`ferro-fidelity-roots` in L2 and requires an ADR, a requirement and a pre-registered vector file
before the crate exists. Package A (ADR-0008) is complete apart from the f64 benchmark of ROADMAP
4.1b, so the `Real` trait now has the full elementary set in f64 and double-double.

**Consumer requirement.** ADR-0001's growth rule says L1 and L2 grow only on requirements filed by
consumers as `consumer:*` issues. When this ADR was first drafted no such issue named root
finding (issue #3 asks for elementary and special functions only). FerroAstro's requirement is now
filed as **issue #13** (`consumer:ferroastro`, `layer:L2`), in mathematical terms: real roots of a
scalar function on a bracket with a sign change, in f64 and double-double, for turning-point and
event location, perihelion passage times and the endpoints of apsidal-angle integrals, by
bracketing (bisection and a superlinear method such as TOMS 748) and safeguarded Newton with a
bracket, generic over `Real`; every solver returns the bracket and residual reached, the
evaluations used and why it stopped, never silently hits an iteration cap, and has pre-registered
error and evaluation bounds; Kepler's equation stays in FerroAstro. The requirements NUM-012 to
NUM-015, API-003 and DEP-009 cite issue #13 in their `source`. Step 5 is the current package after
package A (ROADMAP).

This ADR decides the scope, the API shape, the algorithms, the tolerance and sign semantics in
double-double, the termination reasons and caps, and the evidence (pre-registered in
`tests/vectors/root-finding.toml`). It writes no code.

## Decision Drivers
* A solver never claims more than it reached: the bracket, the residual and the reason it stopped
  are always reported, and an iteration cap is never silent (ROADMAP step 5).
* Every solver states a guaranteed bound on its evaluations, and the cap is justified by it.
* Generic over `Real` (ADR-0002): one algorithm per method for f64, double-double and f128.
* L2 rules: depends only on L0, L1 and L2 (ADR-0001); `no_std`, no allocation, wasm32.
* Determinism: same inputs, same f, same pinned commit, same iterates on every target (NUM-006).
* Clean room (ADR-0004, AGENTS.md rule 7): algorithms from papers; no GPL, LGPL or non-free code
  read (in particular no Numerical Recipes, no GSL).

## Considered Options

### A. Default bracketing algorithm
* A1. Bisection only.
* A2. Brent's method (Brent 1971; Dekker's method with guaranteed convergence).
* **A3. TOMS 748 (Alefeld, Potra & Shi 1995, Algorithm 4.2) as the default; bisection always
  available; Brent as an alternative.**
* A4. Illinois (modified regula falsi).
* A5. Ridders' method.
* A6. Dekker's method (Dekker 1969).

### B. Newton
* **B1. Safeguarded Newton on a bracket: bisection fallback, bracket kept, closing step.**
* B2. Plain Newton from a seed, no bracket.
* B3. No Newton (derivative-free only).

### C. Tolerance semantics
* **C1. Absolute plus relative tolerance on x, δ(x) = abs + rel·|x|, with floors; stop when the
  bracket is at most 2δ(x̂) wide (Brent's 2δ criterion).**
* C2. Residual tolerance on |f| only.
* C3. A fixed iteration count.

### D. API error path
* **D1. A result struct for every input, with a termination-reason enum (no `Result`, no
  panic).**
* D2. `Result<Root, Error>` with the bracket only on success.

## Decision Outcome
Chosen: **A3, B1, C1, D1**, as follows.

### Scope
In scope: a real root of a scalar function f: ℝ → ℝ on a bracket [a, b] across which the computed
f changes sign (bisection, Brent, TOMS 748), and the same with f′ supplied (safeguarded Newton,
which also needs a bracket). Out of scope: complex roots, polynomial root finders (all roots of a
polynomial), systems of equations, minimisation, roots of even multiplicity (no sign change; the
solvers report `InvalidBracket`), Newton without a bracket, Halley's and higher-order methods, root
polishing for multiple roots, interval or directed-rounding enclosures (excluded by issue #2), and
**Kepler's equation** and every other astrodynamics-specific solver, which stay in FerroAstro
(ADR-0001, AGENTS.md rule 8). A consumer solves Kepler's equation with its own code, which may call
these generic solvers.

### Crate
`ferro-fidelity-roots`, layer L2, `no_std` without `alloc`, the same `std`/`libm` features as
`ferro-fidelity-real`, building for wasm32 in both feature sets (DEP-009). Its only run-time
dependency is `ferro-fidelity-real`; no special function is needed. Quadrature (step 6) may depend
on it (same layer, acyclic; ADR-0001).

### API (D1; API-003)
A sketch (names may change in review; the fields and reasons may not):

```rust
pub struct Tolerance<T> { pub abs: T, pub rel: T }        // δ(x) = abs + rel·|x|, floors below
pub struct Options<T> {
    pub tol: Tolerance<T>,
    pub f_tol: T,                 // residual tolerance; default 0 = never stop on residual
    pub max_evals: Option<u32>,   // default None = the solver's guaranteed bound
}
#[non_exhaustive]
pub enum Termination {
    BracketWidth,   // bracket ≤ 2δ(x̂) wide and holds a sign change of the computed f
    Residual,       // |f(x̂)| ≤ f_tol, f_tol > 0 given by the caller
    ExactZero,      // f(x̂) == 0 (either sign of zero) at an evaluated point
    IterationCap,   // evaluations reached the cap; the bracket reached is reported
    InvalidBracket, // a non-finite end, a == b with f(a) ≠ 0, or no sign change
    NanEncountered, // f returned NaN; the last bracket with known signs is reported
}
pub struct Bracket<T> { pub lo: T, pub hi: T, pub f_lo: T, pub f_hi: T }
#[must_use]
pub struct RootResult<T> {
    pub root: T, pub f_root: T,           // x̂ and f(x̂) as evaluated (NaN if none)
    pub bracket: Bracket<T>,              // the bracket reached, ordered lo ≤ hi
    pub evaluations: u32, pub cap: u32,   // evaluations used and the cap in force
    pub last_x: T,                        // the last point evaluated
    pub termination: Termination,
}
impl<T> RootResult<T> { pub fn converged(&self) -> bool; } // BracketWidth | Residual | ExactZero

pub fn toms748<T: Real, F: FnMut(T) -> T>(f: F, a: T, b: T, opts: &Options<T>) -> RootResult<T>;
pub fn brent<T: Real, F: FnMut(T) -> T>(f: F, a: T, b: T, opts: &Options<T>) -> RootResult<T>;
pub fn bisect<T: Real, F: FnMut(T) -> T>(f: F, a: T, b: T, opts: &Options<T>) -> RootResult<T>;
pub fn newton_bracketed<T: Real, F: FnMut(T) -> (T, T)>(
    f_df: F, a: T, b: T, seed: Option<T>, opts: &Options<T>) -> RootResult<T>;
pub fn find_root<...>(...) -> RootResult<T>;  // = toms748
```

`Termination` is `#[non_exhaustive]`: the six reasons are fixed by API-003, but further reasons
may be added before 0.1.0 without breaking callers' `match` statements (they must have a wildcard
arm), in line with the pre-0.1 stability policy of ADR-0006 (maintainer decision of 2026-12-06).

Rules: a and b may come in either order; f(a) is evaluated first, then f(b); every evaluation,
ends included, counts towards `evaluations` and the cap. x̂ is the bracket end with the smaller
|f| (ties: `lo`); for `ExactZero` it is the zero and the bracket is [x̂, x̂]. For `InvalidBracket`
and for `NanEncountered` at an end, x̂ and f(x̂) are NaN and the bracket is the input, with the
end values evaluated so far (NaN for an end not evaluated). For `NanEncountered` inside, the
bracket is the last one with known signs and `last_x` the point that gave NaN. Precedence on each
evaluation: NaN, then exact zero, then residual, then bracket width, then cap. Nothing panics,
nothing allocates, and the closure is called only with finite points inside the bracket. Infinite
function values are signs like any other, but take no part in interpolation: a step that would use
one is replaced by a bisection.

### Algorithms (A3, B1)
* **Bisection** (always available; NUM-012). Midpoint lo/2 + hi/2, which cannot overflow and has
  at most one rounding (the halvings are exact unless they underflow). The width b − a overflows
  for brackets wider than the largest finite value (for example [−MAX, MAX]), so every solver forms
  the half width hi/2 − lo/2 instead and compares it with δ (the stopping test hi − lo ≤ 2δ
  written as hi/2 − lo/2 ≤ δ); the cap's N is computed from the same half width.
* **TOMS 748, the default** (`find_root`). Algorithm 4.2 of APS 1995 (Section 4) with μ = 0.5,
  the subroutines bracket, Newton-Quadratic and ipzero of its Sections 2-3, and the modified
  bracket subroutine of its Section 6 (with s = λ·tole, λ = 0.7: a bracket at most 4s wide is
  bisected, and a trial point closer than 2s to an end is moved to 2s inside), with our δ (C1) in
  place of the paper's tole. Asymptotically 3 evaluations per iteration with R-order 2 + √7 ≈ 4.646 for a simple zero
  of a C⁴ function (Theorem 5.5, Corollary 5.6). Implemented from the paper's description; its
  published Fortran is not used.
* **Brent** (alternative). Brent 1971 (the ALGOL 60 procedure `zero` of its appendix: linear and
  inverse quadratic interpolation with the forced-bisection rule of its Section 3 and the 3/4
  acceptance test of its Section 4), with δ(x̂) in place of `tol = 2·macheps·|b| + t`. One
  evaluation per step, order at least 1.618 (Section 5).
* **Safeguarded Newton** (NUM-013). From the current best end x_b (or the caller's seed, evaluated
  first), the Newton point x_b − f/f′ is accepted only when it is finite and strictly inside the
  bracket, the step is at most half the step before last (Brent's Section 3 rule applied to
  Newton steps), and the bracket is at most half as wide as it was 4 iterations earlier; otherwise
  the step is a bisection. One-sided Newton iterates shrink the bracket from one side only, so when
  a Newton step is shorter than δ the next evaluation is at δ from the iterate towards the far end,
  which closes the bracket to at most 2δ if the root is that close. **An iteration is every
  evaluation after the two ends and the seed**: Newton points, bisections and closing evaluations
  alike all count in the 4-iteration window, so repeated closing evaluations cannot postpone a
  forced bisection. Since widths never grow, in any 5 consecutive iterations either the first 4
  halve the bracket or the 5th is a forced bisection, so w_(k+5) ≤ w_k/2 up to the midpoint
  rounding (see the caps below).

**Why A3.** TOMS 748 is the only option with a published bound on the *bracket* (not only on the
iterate): for n ≥ 2 the bracket shrinks at least by μ₁ = max(μ, ½) per iteration (APS 1995,
Section 5, first sentence), with at most 4 evaluations per iteration, and the paper states that its
second method needs at most four times the evaluations of bisection (Section 1). It also has the
best efficiency index of the twelve methods compared and the fewest evaluations at small
tolerances (Tables II-III), and per-case published counts (Tables IV-VI) that give evaluation
targets a published basis. Bisection stays because it is the reference everything else is bounded
by, the fallback inside the other methods, and the right choice for discontinuous or very noisy f.
Brent is kept as an alternative because it costs one evaluation per step (cheaper for expensive f
at loose tolerances; Table VI has cases where it wins), is widely known, and its published counts
give a second check. A1 alone is too slow (about 100 evaluations to double-double resolution).
A4 (Illinois) and A5 (Ridders) keep a bracket but have no published bound on the bracket width
comparable to TOMS 748's; their sources (Dowell & Jarratt 1971; Ridders 1979) were not opened, so
no claim rests on them. A6 can need about (b − a)/δ evaluations (Brent 1971, Section 2, with an
example), which is what Brent's modification removes; APS 1995 also reports Dekker's method
failing problem 13 within 1000 iterations.

**Why B1.** Newton with a bracket keeps the guarantee of bisection and the speed of Newton where f′
is available. B2 cannot report a bracket and can diverge or cycle; B3 ignores a cheap derivative
that consumers often have.

### Tolerances and sign tests in double-double (C1)
* δ(x) = abs′ + rel′·|x| with abs′ = max(abs, 2⁻¹⁰²²) and rel′ = max(rel, EPSILON), where EPSILON
  is `Real::EPSILON`: 2⁻⁵² for f64, 2⁻¹⁰⁴ for double-double (2⁻¹¹² for f128, with no stated
  bound). Termination by bracket width when hi − lo ≤ 2δ(x̂), as in Brent 1971 Section 6 and APS
  1995 criterion (25). With rel = 2·macheps and abs = tol this **is** the paper's criterion, which
  the f64 vectors use to reproduce the published counts.
* **Minimum meaningful width.** Double-double has no uniform ulp (1 + 2⁻¹⁰⁰⁰ is representable), so
  ulp_dd(x) is taken as EPSILON·|x| = 2⁻¹⁰⁴|x|; a midpoint is computed with relative error at most
  3u² = 3·2⁻¹⁰⁶ (REAL-DD-ADD-REL-ERR), so a bracket at least 2·2⁻¹⁰⁴|x| wide always has its computed
  midpoint strictly inside, and narrower brackets cannot be halved reliably. The floors make
  2δ ≥ 2 ulp_dd(x) (≥ 2 ulps in f64) and give a finite N for every finite bracket.
* **Error statement.** On `BracketWidth` the bracket holds a sign change of the *computed* f and x̂
  is one of its ends, so |x̂ − x_c| ≤ 2δ(x̂) for the computed sign change x_c, and
  |x̂ − x*| ≤ 2δ + w for the true root x*, where w = E_f/|f′(x*)| and E_f bounds the absolute
  evaluation error of f near x*. The solver controls 2δ; the caller's f controls w. The vectors
  register 3 + w/δ (one δ of slack for second-order terms and the rounded stopping test) per case,
  with E_f from the registered bounds of the functions f uses. In double-double w often dominates:
  for APS problem 12 the two `cbrt` calls (64 u² each) give w ≈ 15δ, so the registered bound is
  18.2δ, not 3δ (ROOTS-DD-APS-P12N3-ERR).
* **Sign test.** Each value is first checked for NaN (`is_nan`, giving `NanEncountered`); then the
  zero test is `v == ZERO` (true for both signed zeros, giving `ExactZero`), and otherwise the sign
  is `v > ZERO` or `v < ZERO`. For double-double the
  trait's ordering compares the leading word and, when it is zero, the trailing word, which is the
  sign of hi, or of lo when hi = 0 (for a normalised pair hi = 0 implies lo = 0, so the second case
  only guards unnormalised input). −0 and +0 are zero (exact zero). **No solver multiplies function
  values to test signs**: f(a)·f(b) underflows to −0 for |f| ≈ 2⁻⁷⁰⁰ and would reject a valid bracket
  (ROOTS-*-TINY-SCALE-ERR). A NaN compares neither way and gives `NanEncountered`.
* **Residual tolerance.** f_tol defaults to 0, so a run stops on the residual only when the caller
  asks; an exact zero is reported as `ExactZero`, not as residual convergence.

### Non-monotone and discontinuous functions
A bracketing solver finds *a* sign change of the computed f in the bracket; with several roots it
returns one of them (deterministically, but which one is not specified). For discontinuous f the
sign change may be a pole or a jump: 1/(x − 1) on [0, 2.5] converges to 1 with `BracketWidth` and a
residual of at least 1/(2δ), which is how the caller tells (ROOTS-*-POLE-ERR). Where f underflows
(APS problem 13, x e^(−1/x²) is exactly 0 in binary64 for |x| < 0.0367) the solver stops at an exact
zero of the computed f away from the mathematical root, and says so (`ExactZero`, ROOTS-*-APS-P13-ERR);
APS 1995 Section 6 reports the same effect on its machine. A root of even multiplicity gives no
sign change and `InvalidBracket` (ROOTS-EVEN-ROOT-EVALS). A root of odd multiplicity is found, more
slowly (ROOTS-*-CUBIC-*); under cancellation the computed sign change can lie anywhere in a band of
width (E_f)^(1/3) around a triple root, and the bound says so (ROOTS-DD-CUBIC-EXPANDED-ERR, 2⁻³³).

### Guaranteed bounds and caps (NUM-014)
N = ⌈log₂((b − a)/(2δ_min))⌉ with δ_min = abs′ + rel′·min over [a, b] of |x|; for any finite
bracket N ≤ log₂(2¹⁰²⁵/2⁻¹⁰²¹) = 2046. N is computed from binary exponents (an over-estimate by at
most 1; the implementation compares the binary significands of the computed half width and δ_min
exactly in integers, with a relative slack of 4·2⁻⁵² on each that covers their rounding, so that
the estimate never falls short of N; this replaces the wording "at most 2 near a power of two" of
the first implementation, corrected on 2026-12-06 after review; over-counting only raises the
caps, which stay upper bounds), never with a platform logarithm (NUM-015). The default cap is the solver's guaranteed
bound:

| Solver | Default cap (evaluations) | Justification | Class |
|---|---|---|---|
| Bisection | N + 4 | N + 2 midpoints (one halving each, with the rounding factor 1.96 below), 2 ends | published-derived (elementary; Brent 1971 §1) |
| TOMS 748 | 4(N + 2) + 3 | bracket halves per iteration for n ≥ 2 (N + 2 iterations with the rounding factor), ≤ 4 evaluations each, plus f(a), f(b) and the first secant point (APS 1995 §§4-5; the "four times bisection" statement of §1) | published-derived |
| Brent | 2(N + 1)² + 2 | a bisection in every 2 log₂(\|b − c\|/δ) steps (Brent 1971 §3), "about (log₂((b − a)/δ))²" (§2); N + 1 bisections suffice since the rounding factor is below 2 | engineering bound from the paper's rule |
| Safeguarded Newton | 5(N + 2) + 4 | w_(k+5) ≤ w_k/2 with every evaluation counted as an iteration (N + 2 windows with the rounding factor), plus 2 ends, the seed and 1 of slack | engineering bound by construction |

**Rounding of the midpoint.** lo/2 + hi/2 has an absolute error of at most 3u²|x| in double-double
(REAL-DD-ADD-REL-ERR: relative to |x|, not to the width) and u|x| in f64. While a run has not
stopped, the width exceeds 2δ ≥ 2·EPSILON·|x| = 8u²|x| (double-double), so at the k-th halving
before the end the error is at most 3/(4·2ᵏ) of the half width, and the widths exceed the ideal
w₀·2⁻ʲ by at most ∏ₖ(1 + 3/(4·2ᵏ)) ≈ 1.96 (f64: ∏ₖ(1 + 1/2ᵏ⁺¹) ≈ 1.59). One halving more than N
therefore leaves only about 2 % to spare (1.96 against 2), which is why the bisection, TOMS 748 and
Newton caps allow N + 2 halvings (a factor of about 2 to spare). The first registration (N + 3,
4(N + 1) + 3, 5(N + 1) + 4) was widened on 2026-12-06, before any implementation, after the
referee's review; the ROOTS-BOUND rows record the old values.

With the default cap, `IterationCap` is therefore unreachable unless a bound fails, and the
ROOTS-BOUND-*-EVALS rows test exactly that. A caller may set a lower cap; reaching it returns
`IterationCap` with the bracket reached (ROOTS-CAP-BISECT-*). Brent's bound is loose (about 8.4
million evaluations at N = 2046); it is a backstop, not a prediction.

### Determinism, no allocation, no_std (NUM-015, API-003, DEP-009)
The solvers follow NUM-006's rules (round-to-nearest-even, no fast-math, no reassociation, FMA only
where written, fixed order, no CPU-feature dispatch, exact constants). Given a deterministic f, the
sequence of evaluation points and every result field are therefore bit-identical across targets;
a digest test (set ROOTS) pins them when the crate lands. All state lives on the stack in a few
`T` values; the closure is `FnMut` and generic, so there is no boxing and no `alloc`.

### Evidence (pre-registered in `tests/vectors/root-finding.toml`)
* **Test problems**: APS 1995 Table I, at the 17 parameter sets for which Tables IV-VI give
  per-case counts at tol = 10⁻¹⁵ (problems 1-15; 2 with n = 2, 3 with a = −100, b = −2, 4 with
  n = 4, a = 1 on [0, 5], 6 with n = 20, 7, 8 with n = 10, 9 with n = 1, 10 with n = 5, 11 with
  n = 20, 12 with n = 3, 14 with n = 10 and 30, 15 with n = 30 and 500). Closed-form roots (3, 4,
  5, 7, 11, 12, 13, 15) are registered now; the others (1, 2, 6, 8, 9, 10, 14) come from an mpmath
  golden table whose generator is merged first (ROADMAP 5.1, TST-006).
* **Stress cases** chosen here: the Horner form of (x − 1)³ (cancellation at a triple root), the
  factored (x − 1)³, the pole 1/(x − 1), 2⁻⁷⁰⁰(3x − 1) (an underflowing product of end values),
  x − (1 + 2⁻⁸⁰) (double-double resolution), (x − 1)² (no sign change), f(x) = x on [0, 1] (exact
  zero at an end), ln x on [−1, 2] (NaN at an end), a NaN hole inside the bracket, an infinite end,
  and a caller's cap.
* **Pre-registered per run**: the root error in units of δ(x*) (and, in the quantity text, of
  EPSILON·|x*|), the termination reason, and the evaluation count: in f64 the published count of
  Tables IV-VI with the paper's own criterion (25) and a margin max(4, ⌈25 %⌉), labelled
  published-derived; in double-double 2c + 8 from the published binary64 count c, labelled an
  engineering target; for safeguarded Newton two engineering targets from a pure-Newton step count;
  for every run the guaranteed bounds above. The behaviour rows (even root, exact zero, NaN, cap,
  invalid end) are exact specifications.

### Out of scope (later ADRs)
Polynomial root finders (all roots, deflation, companion matrices), complex roots, systems
(Newton–Krylov, Broyden), minimisation (Brent's `localmin`, golden section), roots of even
multiplicity, interval enclosures, f128 bounds, and a vectorised or batched API.

### Consequences
* Good: every result says what it reached and why it stopped; caps are justified, finite and
  reported; the default solver has a published bracket bound and published counts to test against.
* Good: one generic implementation per method serves f64, double-double and f128.
* Good: the error statement separates what the solver controls (2δ) from what the caller's f
  controls (w), so double-double users see why a root is no better than their f.
* Bad: three bracketing methods to maintain instead of one; Brent's guaranteed bound is loose.
* Bad: the evaluation targets in double-double are engineering targets (no published double-double
  counts exist), and the f64 counts compare against a 1995 machine with a different macheps.

### Confirmation
Today, review: this ADR, the requirements (NUM-012 to NUM-015, API-003, DEP-009) and
`tests/vectors/root-finding.toml` land before any implementation (TST-002 pre-registration, commit
order checked in review); `trace.py --check` validates the vector file against the schema. With the
implementation: the tests citing NUM-012 to NUM-015 and API-003 against the registered rows and the
golden table; `tools/check_layers.py` with the crate in L2 (DEP-005, DEP-009); the wasm32 job
building the crate in both feature sets; the ROOTS digest set in the `digest (aarch64)` job
(NUM-015).

## Pros and Cons of the Options

### A. Default bracketing algorithm
* A1: good, simplest, exact bound; bad, about 100 evaluations to double-double resolution.
* A2: good, well known, one evaluation per step; bad, only an iterate-convergence result and a
  quadratic worst case.
* A3: good, published bracket-shrink bound and best published efficiency; bad, more code (inverse
  cubic interpolation, three subroutines).
* A4: good, simple, superlinear; bad, no bracket-width bound; source not opened.
* A5: good, bracket kept, simple; bad, two evaluations per step, no bracket-width bound; source not
  opened.
* A6: good, the ancestor of A2; bad, can need about (b − a)/δ evaluations.

### B. Newton
* B1: good, fast with a derivative and still guaranteed; bad, needs a bracket and a safeguard.
* B2: good, simplest; bad, no bracket, can diverge.
* B3: good, smaller API; bad, wastes an available derivative.

### C. Tolerance
* C1: good, matches the published criteria, so published counts are comparable; bad, the floors
  must be documented.
* C2: good, simple; bad, |f| small says nothing about x when f is flat or badly scaled.
* C3: good, fixed cost; bad, silent about what was reached.

### D. API error path
* D1: good, the bracket and residual are reported even on failure; bad, callers must check
  `termination` (hence `#[must_use]` and `converged()`).
* D2: good, idiomatic; bad, loses the bracket reached on failure, which ROADMAP step 5 forbids.

## More Information
Sources **opened** for this ADR (retrieved 2026-12-06):
* Alefeld, G. E., Potra, F. A. & Shi, Y. 1995, "Algorithm 748: Enclosing zeros of continuous
  functions", ACM TOMS 21(3), 327-344, doi:10.1145/210089.210111 (DOI checked with Crossref); PDF
  from the first author's institute (na.math.kit.edu), sha256
  7284306ed6b47e43de7cedf1111a2c127b37c02a9da2f9177a9cd5cbbbc308a6. Used: Sections 1-6, Algorithm
  4.2, Theorem 4.3, Theorem 5.5, Corollary 5.6, criterion (25), the modified bracket subroutine,
  Tables I, IV, V, VI, the remark on problem 13.
* Brent, R. P. 1971, "An algorithm with guaranteed convergence for finding a zero of a function",
  The Computer Journal 14(4), 422-425, doi:10.1093/comjnl/14.4.422 (DOI checked with Crossref);
  the author's scan (maths-people.anu.edu.au/~brent/pd/rpb005.pdf), sha256
  15e5313c100a5ad8d1009acab362c26e803f03a9b4d93607ac0e5efda3dbbbbd. Used: Sections 1-7 and the
  ALGOL 60 procedure `zero`.
* The author's page for Brent 1973 (abstract, erratum, review; pub011), which states that the 1971
  algorithm is also described in Chapter 4 of the book.
* Not re-opened, cited as recorded in `tests/vectors/real-backends.toml`: Joldes, Muller & Popescu
  2017, doi:10.1145/3121432 (double-word operation bounds).

Sources **considered but not opened** (no claim in this repository rests on them): Brent, R. P.
1973, *Algorithms for Minimization without Derivatives*, Prentice-Hall, Chapter 4 (the book; its
algorithm is taken from the 1971 paper above); Dekker, T. J. 1969, "Finding a zero by means of
successive linear interpolation", in Dejon & Henrici (eds.), *Constructive Aspects of the
Fundamental Theorem of Algebra*, Wiley (cited through Brent 1971 and APS 1995 only); Dowell, M. &
Jarratt, P. 1971 (Illinois method); Ridders, C. 1979 (Ridders' method); Bus & Dekker 1975 and Le 1985
(compared in APS 1995). No implementation, permissive or otherwise, was read for this ADR.

Related: ADR-0001 (layers, growth rule), ADR-0002 (`Real`), ADR-0003 (vectors), ADR-0004 (clean
room), ADR-0008 (reproducibility rules, function bounds used in the budgets); ROADMAP step 5;
requirements NUM-012 to NUM-015, API-003, DEP-009; issues #2, #3 and #13 (the consumer requirement).
