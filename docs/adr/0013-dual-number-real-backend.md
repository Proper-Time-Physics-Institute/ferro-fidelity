---
status: proposed
date: 2026-12-13
decision-makers: PTPI founder (placement in ferro-fidelity L0, 2026-12-13); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Dual-number `Real` backend

Related: [ADR-0001](0001-charter-scope-and-layering.md) (layers), [ADR-0002](0002-real-scalar-and-precision-modes.md) (`Real`), [ADR-0003](0003-test-vector-provenance-format.md) (vectors), [ADR-0004](0004-clean-room-and-consumer-contributions.md) (clean room), [ADR-0007](0007-fixed-point-separate-from-real.md) (when a type may implement `Real`), [ADR-0008](0008-elementary-and-special-functions.md) (the base functions and their bounds), [ADR-0012](0012-generic-ode-solvers.md) (variational augmentation, which takes caller Jacobians), NUM-006 (reproducibility), NUM-034…NUM-036, API-007, DEP-013 (new, draft). Consumer side: FerroAstro ADR-0020, decisions D-C (dual-number Jacobians of the 1PN, Lense–Thirring and tidal terms in production) and D-F (the type comes from ferro-fidelity L0).

## Context and Problem Statement
FerroAstro computes the Jacobians of some force terms by forward-mode automatic differentiation: it evaluates its `Real`-generic force code on dual numbers (FerroAstro ADR-0020, D-C). On 2026-12-13 the founder decided that the production dual-number type lives in ferro-fidelity at L0, as a generic dual-number `Real` backend, and not in FerroAstro. Dual numbers are generic mathematics: first-order truncated Taylor arithmetic, x + Σⱼ dⱼ εⱼ with εᵢεⱼ = 0. They are not the higher-order Taylor jets that ADR-0001 keeps out.

This ADR decides:
* the shape of the type;
* whether it implements `Real`, and what that means for existing generic code;
* the derivative rule of every `Real` operation, with its stated accuracy and its convention where the function is not differentiable;
* the layer rules;
* the oracle and the evidence to pre-register.

## Decision Drivers
* **The value part must be bit-identical to the base arithmetic.** Evaluating code on a dual must not change the results that code computes on the base type. Consumers rely on this so that asking for derivatives never moves a trajectory.
* Every derivative rule has a stated accuracy, tested against an independent oracle (AGENTS.md rule 3).
* L0 rules: `no_std` with a `libm` feature, wasm32 in both feature sets, no `unsafe`, no allocation, no panics on input (AGENTS.md rule 5).
* Existing `Real`-generic code (roots, quadrature, least squares, consumers' force models) should run on duals without change. Where it cannot carry derivatives correctly, that must be visible.
* Pre-registered vectors with provenance (ADR-0003); nothing here is a measured number.

## Considered Options

### A. Directions
* A1: N directions per value, a const generic `Dual<R, const N: usize>` with the derivative part as an array `[R; N]` (chosen).
* A2: one direction per value, `Dual<R>`; a Jacobian with n columns takes n evaluations.
* A3: a run-time number of directions, with heap or caller storage.

### B. Relation to `Real`
* B1: `Dual<R, N>` implements `Real` for every `R: Real` (chosen).
* B2: a separate trait (`DualReal`) that generic code opts into.
* B3: both: implement `Real`, plus a marker trait for code that wants to refuse duals.

### C. Operations that leave the `Real` world
These are `to_f64`, `to_parts`, comparisons and `is_*` predicates.
* C1: they act on the value part, and the derivative part is dropped or ignored, as documented (chosen).
* C2: they panic or return NaN when the derivative part is non-zero.

### D. Non-differentiable points
* D1: a fixed, documented one-sided convention per function, registered as behaviour rows (chosen).
* D2: NaN derivatives there.

### E. Crate
* E1: a new L0 crate `ferro-fidelity-dual`, depending on `ferro-fidelity-real` (chosen).
* E2: a module inside `ferro-fidelity-real`.

## Decision Outcome
Chosen: **A1, B1, C1, D1, E1.**

### Type
`Dual<R: Real, const N: usize> { v: R, d: [R; N] }`, where v is the value and dⱼ is the derivative along direction j. The type is `Copy` and lives on the stack, with no allocation.

The constructors are:
* `constant(v)`, with every dⱼ = 0;
* `variable(v, j)`, with dⱼ = 1 and the others 0;
* `new(v, d)`.

The accessors are `value()` and `derivative()`. A helper `jacobian_chunked(f, x, out)` seeds directions in chunks of N, evaluates f on duals once per chunk and writes the n × m Jacobian into a caller slice. A Jacobian with more columns than N therefore needs ⌈n/N⌉ evaluations and no allocation. N = 0 is allowed and behaves exactly like R.

`f128` builds behind its feature, without stated bounds, as elsewhere.

### Relation to `Real` (B1, C1) and to ADR-0007
ADR-0007 keeps fixed point out of `Real` because `Real` promises floating-point behaviour (relative error, NaN, ∞, transcendentals), which Q formats do not have. A dual's value part *is* that behaviour, bit for bit (below). So ADR-0007's criterion admits the dual and B1 follows the same rule rather than an exception to it.

With B1, every `Real`-generic algorithm compiles for duals. How the `Real` items behave on a dual:
* **Arithmetic and elementary functions:** they propagate derivatives by the rules below.
* **Constants** (`ZERO`, `ONE`, `PI`, …, `EPSILON`): R's value with zero derivatives. `NAME` is `"dual"`.
* **`from_f64`, `from_parts`, `from_i32`:** constants.
* **`to_f64` and `to_parts`:** return the value part's conversion and **drop the derivatives**.
* **`PartialEq`, `PartialOrd`, `total_cmp`, `is_finite`, `is_nan`:** act on the value part only. Two duals with equal values compare equal whatever their derivatives.

Consequences for existing generic code (stated in `Real`'s documentation by an amendment of ADR-0002, item below):
* Code that branches on comparisons differentiates the branch actually taken, which is the standard forward-mode semantics.
* Code that passes a value through `to_f64` and back (for example a step-size controller computed in f64, as in ADR-0012) loses the derivative on that path. That is intended for controllers and wrong for anything the caller wants differentiated.
* A consumer that needs derivatives through a code path is responsible for keeping that path inside `Real`. The tests in item "Evidence" include a central-difference cross-check, which exposes a dropped derivative.

**Amendment to ADR-0002 (proposed with this ADR).** `Real`'s documentation gains a paragraph: an implementation may carry more than a value (the dual backend). Operations that leave `Real` (`to_f64`, `to_parts`, comparisons, predicates) see the value only. The stated bounds of a backend apply to its value. No method is added to `Real` and no existing backend changes.

### Value part bit-identical to the base arithmetic
For every operation, the value part of the result is computed by exactly the base operation on the value parts: the same function of `R`, the same arguments, nothing fused or reordered. The value of an expression on `Dual<R, N>` is therefore bit-identical to the same expression on `R`. That holds for every N, every target and both feature sets, because R's own arithmetic is deterministic by NUM-006. Derivative computations never feed back into value computations.

### Derivative rules and their accuracy
For a unary f, the rule is d(f(x)) = f′(x)·dx. f′ is evaluated with R's own functions at the value v, reusing the computed f(v) where the rule allows (for example √ and exp). For binary operations, the product and quotient rules apply. For example:
* d(x·y) = x·dy + y·dx;
* d(x/y) = (dx − (x/y)·dy)/y;
* d(√x) = dx/(2√x);
* d(exp x) = exp(x)·dx;
* d(ln x) = dx/x;
* d(sin x) = cos(x)·dx;
* d(atan2(y, x)) = (x·dy − y·dx)/(x² + y²);
* d(hypot(x, y)) = (x·dx + y·dy)/hypot(x, y);
* d(powf(x, y)) = y·x^(y−1)·dx + ln(x)·x^y·dy;
* d(powi(x, n)) = n·x^(n−1)·dx;
* d(mul_add(x, a, b)) = a·dx + x·da + db;
* `scale` by an exact factor.

Every `Real` method gets a rule, including the hyperbolic functions and their inverses, `cbrt`, `exp2`, `log2`, `log10`, `exp_m1`, `ln_1p` and `tan`. ADR-0008's list is the authority. A rule is written so that no new cancellation appears, for example d(exp_m1 x) = exp(x)·dx, not (exp_m1(x) + 1)·dx.

**Stated accuracy, per operation and per direction.** For an input whose derivative parts are exact, each derivative component of the result has a relative error against the exact f′(v)·dⱼ bounded as follows:
* in f64, the ulp bound of the base functions used in the rule plus the few roundings of the rule;
* in double-double, the corresponding multiple of u².

The bound is stated per function in the vector file before the code (registered as `DUAL-F64-<FN>-DERIV-ERR` and `DUAL-DD-<FN>-DERIV-REL-ERR`), on the function's stated domain from ADR-0008. Near a zero of f′ (cos near π/2 for sin, for example) the bound is absolute, scaled by |dⱼ|, as the base function's own bound is near its zeros. Outside a base function's stated domain the derivative has no stated bound either. Errors in a composition accumulate like the value's do and are not bounded by this ADR. The evidence registers composed test functions with measured targets (below).

### Non-differentiable points (D1)
Conventions, each registered as an exact behaviour row:
* **`abs`:** at ±0, derivative sign(+0)·dx = dx.
* **`max` and `min`:** on a tie, the derivatives of the argument R's own `max`/`min` returns. Otherwise the selected argument's derivatives.
* **`floor`, `round`:** derivative 0.
* **`rem_euclid(x, y)`:** dx − n·dy, with n the integer quotient used for the value.
* **`sqrt` at +0:** derivative +∞·dx, NaN where dx = 0.
* **`hypot(0, 0)`:** derivative 0.
* **`atan2(0, 0)`:** derivative 0.
* **`acos`, `asin` at ±1; `acosh` at 1; `atanh` at ±1:** ±∞ by the formula's sign, NaN where the derivative part is 0.
* **`powf(0, y)`:** by the formula's limits; the cases y ≤ 1 are registered.
* **NaN or ∞ values:** derivatives follow IEEE arithmetic of the rule.

These follow the usual forward-mode conventions; none is claimed as mathematically unique.

### Crate (E1) and layer rules
`ferro-fidelity-dual`, layer L0, depending on `ferro-fidelity-real` only (a same-layer edge, allowed and acyclic). It is `no_std` without `alloc`, with the `std` (default) and `libm` features of `ferro-fidelity-real` forwarded and changing no result. It builds for wasm32-unknown-unknown in both feature sets. No `unsafe`, no `unwrap` in library code, no panics. The name is pre-placed at L0 in `tools/check_layers.py` by this planning PR, as ADR-0001 does for planned crates; placing it creates nothing.

**ADR-0001 layer table (amended with this ADR):** L0 gains "a dual-number `Real` backend (first-order forward-mode derivatives, ADR-0013)", crate `ferro-fidelity-dual`.

### Oracle and evidence (to be pre-registered in `tests/vectors/dual.toml` before any Rust)
* **Per-operation derivative rows.** For each `Real` method, a grid on its ADR-0008 domain, in f64 and double-double. The exact derivative is computed by mpmath at ≥ 256 bits from the closed-form f′ at the exact input. The error is reported in ulps (f64) or u² (double-double) against the stated bound. These are golden tables generated under `tools/vectors_gen/` (TST-006).
* **Value bit-identity rows.** For every method on the same grids, the count of results whose value part differs from the plain R result (expected 0), plus a randomised property test.
* **Behaviour rows** for each non-differentiable convention, exact.
* **Composition rows.** Closed-form test functions are evaluated on duals and compared with their mpmath derivatives at high precision. Their targets are calibrated on an mpmath model at 53 and 106 bits, as in ADR-0010. The functions are:
  * a rational function;
  * a product of transcendentals;
  * the inverse-square law r̂/r² with its Jacobian 3r rᵀ/r⁵ − I/r³;
  * an Arenstorf-type right-hand side.
* **Smoke check.** Central differences of the same functions with a registered step h = ε^(1/3)·max(1, |x|) per component (the textbook balance of truncation and rounding for central differences). Agreement within a registered band is checked. This catches a dropped derivative on paths that leave `Real`. It is not an accuracy oracle.
* **Determinism.** Digest set DUAL (f64 and double-double) in the `digest (aarch64)` job. It covers value and derivative bits on the grids.

### Consequences
* Good: every `Real`-generic algorithm can be differentiated without change, and its values are unchanged by doing so.
* Good: derivative accuracy is stated per operation against an independent high-precision oracle, like the base functions.
* Bad: generic code that leaves `Real` drops derivatives silently. This is documented and cross-checked by central differences, not prevented by the type system.
* Bad: N directions make every operation O(N) in cost and size. Large Jacobians need chunking, which the helper provides.
* Bad: `Real`'s documentation changes (an ADR-0002 amendment) and gains a third kind of backend to keep in mind.
* Neutral: the f128 dual builds without stated bounds.

### Confirmation
Today, review: this ADR, the ADR-0001 and ADR-0002 amendments, and NUM-034…NUM-036, API-007 and DEP-013 land before any vector or code. Then, in order:
1. the generator and its pytest checks (TST-006);
2. `tests/vectors/dual.toml` (TST-002);
3. the crate, with `tools/check_layers.py` placing it at L0 (DEP-005, DEP-013);
4. tests citing the requirements against the registered rows;
5. the wasm32 builds;
6. the DUAL digest set in the `digest (aarch64)` job.

## Pros and Cons of the Options

### A. Directions
* A1 (chosen). Good: one evaluation gives up to N columns, the value is computed once, and there is no allocation. Bad: N is fixed at compile time, so large Jacobians need chunking.
* A2. Good: simplest. Bad: n evaluations for n columns, each recomputing the value.
* A3. Bad: storage outside the stack contradicts L0's no-allocation rule, or needs caller buffers threaded through every operation.

### B. Relation to `Real`
* B1 (chosen). Good: existing generic code works unchanged, which is the point of the consumer's decision. Bad: paths that leave `Real` drop derivatives silently.
* B2. Good: explicit opt-in. Bad: every generic algorithm and every consumer's force model would need a second bound or a rewrite.
* B3. Good: an opt-out for code that must not see duals. Bad: a marker no one checks is decoration; it can be added later if a need appears.

### C. Leaving `Real`
* C1 (chosen). Good: controllers and output code work as on R. Bad: silent loss of derivatives on those paths.
* C2. Bad: f64 controllers (ADR-0012) and reporting code would panic or poison results, against the no-panic rule.

### D. Non-differentiable points
* D1 (chosen). Good: defined, testable behaviour. Bad: conventions, not truths.
* D2. Bad: NaN would poison whole Jacobians at measure-zero points.

### E. Crate
* E1 (chosen). Good: as for fixed point (ADR-0007), the real crate stays small; the dual crate has its own requirements and evidence. Bad: a same-layer edge.
* E2. Bad: mixes a backend with a consumer of the backend.

## Open questions for the founder
* **Placement in the ROADMAP.** The current order is: finish step 7, then step 10 (ODE), then 8 (FFT), then 9 (RNG). This ADR adds step 11.
  * The recommendation is to take step 11 **immediately after step 10, before 8 and 9**. FerroAstro's M5 Jacobians (D-C) need both the ODE layer and the dual backend, and neither FFT nor RNG blocks M5.
  * Taking it before step 10 is possible, because it depends only on step 1 and is smaller. That would unblock FerroAstro's dual-path Jacobian work in parallel with the ODE layer.

  The founder decides.

## More Information
* Forward-mode AD with dual numbers: Griewank & Walther, *Evaluating Derivatives*, 2nd ed., SIAM 2008, Ch. 3 (tangent mode). Rall 1981, *Automatic Differentiation: Techniques and Applications*, LNCS 120. Bibliographic details are recalled and confirmed at registration.
* Clean room (ADR-0004): no GPL or LGPL AD library is read. The rules are textbook calculus.
