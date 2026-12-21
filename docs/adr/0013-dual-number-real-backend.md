---
status: proposed
date: 2026-12-13
decision-makers: PTPI founder (placement in ferro-fidelity L0 and ROADMAP position, founder decision 2026-12-13, recorded in the maintainer session's questionnaire, recorded as D-F in FerroAstro ADR-0020 (FerroAstro #86, merged 2d6f716)); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Dual-number `Real` backend

Related: [ADR-0001](0001-charter-scope-and-layering.md) (layers), [ADR-0002](0002-real-scalar-and-precision-modes.md) (`Real`), [ADR-0003](0003-test-vector-provenance-format.md) (vectors), [ADR-0004](0004-clean-room-and-consumer-contributions.md) (clean room), [ADR-0007](0007-fixed-point-separate-from-real.md) (when a type may implement `Real`), [ADR-0008](0008-elementary-and-special-functions.md) (the base functions and their bounds), [ADR-0012](0012-generic-ode-solvers.md) (variational augmentation, which takes caller Jacobians), NUM-006 (reproducibility), NUM-034…NUM-036, API-007, DEP-013 (new, draft). Consumer side: FerroAstro ADR-0020, decision D-C (dual-number Jacobians of the 1PN, Lense–Thirring and tidal terms in production). Placement of the type in ferro-fidelity L0: founder decision 2026-12-13, recorded in the maintainer session's questionnaire, recorded as D-F in FerroAstro ADR-0020 (FerroAstro #86, merged 2d6f716).

## Context and Problem Statement
FerroAstro computes the Jacobians of some force terms by forward-mode automatic differentiation: it evaluates its `Real`-generic force code on dual numbers (FerroAstro ADR-0020, D-C). On 2026-12-13 the founder decided that the production dual-number type lives in ferro-fidelity at L0, as a generic dual-number `Real` backend, and not in FerroAstro (recorded as stated under Related above). Dual numbers are generic mathematics: first-order truncated Taylor arithmetic, x + Σⱼ dⱼ εⱼ with εᵢεⱼ = 0. They are not the higher-order Taylor jets that ADR-0001 keeps out.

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
* D1: zero-direction terms skipped everywhere (below), and at the remaining non-differentiable points a fixed, documented convention per function, registered as behaviour rows (chosen).
* D2: NaN derivatives at every non-differentiable point, and plain IEEE evaluation of every term of every rule.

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
* **`PartialEq`, `PartialOrd`, `total_cmp`, `is_finite`, `is_nan`:** act on the value part only. Two duals with equal values compare equal whatever their derivatives. Generic code that tests convergence by equality of successive iterates therefore stops on the value alone, with whatever derivatives the last iterate carries; the crate documentation says so.

Consequences for existing generic code (stated in `Real`'s documentation by an amendment of ADR-0002, item below):
* Code that branches on comparisons differentiates the branch actually taken, which is the standard forward-mode semantics.
* Code that passes a value through `to_f64` and back (for example a step-size controller computed in f64, as in ADR-0012) loses the derivative on that path. That is intended for controllers and wrong for anything the caller wants differentiated.
* A consumer that needs derivatives through a code path is responsible for keeping that path inside `Real`. The tests in item "Evidence" include a central-difference cross-check, which exposes a dropped derivative.

**Amendment to ADR-0002 (proposed with this ADR).** `Real`'s documentation gains a paragraph: an implementation may carry more than a value (the dual backend). Operations that leave `Real` (`to_f64`, `to_parts`, comparisons, predicates) see the value only. The stated bounds of a backend apply to its value. No method is added to `Real` and no existing backend changes.

### Value part bit-identical to the base arithmetic
For every operation, the value part of the result is computed by exactly the base operation on the value parts: the same function of `R`, the same arguments, nothing fused or reordered. The value of an expression on `Dual<R, N>` is therefore bit-identical to the same expression on `R`. That holds for every N, every target and both feature sets, because R's own arithmetic is deterministic by NUM-006. Derivative computations never feed back into value computations.

Bit identity is claimed for non-NaN results, including the sign of zero and infinities. Where the R result is NaN, the dual's value part is NaN; its payload and sign bit are not claimed (as NUM-006 canonicalises NaN in digests).

### Derivative rules and their accuracy
For a unary f, the rule is d(f(x)) = f′(x)·dx. f′ is evaluated with R's own functions at the value v, reusing the computed f(v) where the rule allows (for example √ and exp). For binary operations, the product and quotient rules apply. For example:
* d(x·y) = x·dy + y·dx;
* d(x/y) = (dx − (x/y)·dy)/y;
* d(√x) = dx/(2√x);
* d(exp x) = exp(x)·dx;
* d(ln x) = dx/x;
* d(sin x) = cos(x)·dx;
* d(atan2(y, x)) = ((x/h)·dy − (y/h)·dx)/h with h = hypot(x, y), so that x² + y² is never formed: it would overflow for |x|, |y| above about 1e154 and underflow below about 1e−154 in f64;
* d(hypot(x, y)) = (x·dx + y·dy)/hypot(x, y);
* d(powf(x, y)) = y·(x^y/x)·dx + ln(x)·x^y·dy, with x^y the computed value reused in both terms; at x = 0 the dx-term follows D1 (the formula's limits) (amended 2026-12-20: was y·x^(y−1)·dx, which rounds y − 1; see the amendment below);
* d(powi(x, n)) = n·x^(n−1)·dx, with n converted exactly by `from_i32`. For n = 0 the derivative is 0 (x⁰ ≡ 1). For n = i32::MIN, n − 1 does not fit in i32; the factor x^(n−1) is computed as powi(x, n)/x from the computed value instead, with no integer overflow and no panic (behaviour row DUAL-CONV-POWI-MIN, bound registered with the powi rows);
* d(mul_add(x, a, b)) = a·dx + x·da + db;
* `scale` by an exact factor.

Every `Real` method gets a rule, including the hyperbolic functions and their inverses, `cbrt`, `exp2`, `log2`, `log10`, `exp_m1`, `ln_1p` and `tan`. ADR-0008's list is the authority. A rule is written so that no new cancellation appears, for example d(exp_m1 x) = exp(x)·dx, not (exp_m1(x) + 1)·dx.

**Zero-direction terms are skipped.** A rule is a sum of terms, each a coefficient times one direction component of one argument (dx_j, dy_j, da_j, …). For each component j, a term whose direction component is exactly zero (+0 or −0) contributes exactly 0 and is not evaluated: its coefficient is not formed for that component, so a coefficient that is ±∞ or NaN at the value cannot turn 0 into NaN. A component all of whose terms are skipped is +0. This is the derivative of a function that does not depend on that input along that direction, which is exact. Examples: √x at x = +0 with dx_j = 0 gives 0 (not 0·∞); powf(−2, 3) with dx = 1, dy = 0 gives 3·(−2)²·1 = 12 (the ln(x) term is skipped); a constant has zero derivatives even where its value is NaN or ∞. Skipping touches only derivative parts, never the value part.

**Stated accuracy: a normalised bound per rule and per direction.** A relative bound cannot hold for the rules with more than one term (mul, div, atan2, hypot, mul_add, powf, rem_euclid): their terms can cancel because of the directions, not because of f′. For example x·dy + y·dx with x = y = 1, dx = −1, dy = 1 is exactly 0, and near such points the relative error of the f64 result is unbounded (errors of order 1e−3 measured in review). The bound is therefore normalised by the sum of the magnitudes of the rule's terms, as ADR-0008 does for tan (REAL-DD-TAN-NORM-ERR). For an input whose derivative parts are exact, each derivative component j of the result satisfies

  |computed − exact| ≤ k_FN · u · Σ_i w_ij,

where exact is the exact directional derivative Σ_i f′_i(v)·d_ij, t_ij = f′_i(v)·d_ij are the exact terms of the rule (one term for a unary function), w_ij = |t_ij|, except that w_ij = c_i·|d_ij| where the coefficient f′_i is computed by a base function whose ADR-0008 bound is absolute with scale c_i (for example c = 1 for cos in d(sin x) = cos(x)·dx near the zeros of cos), u is the unit roundoff (2⁻⁵³ in f64; in double-double the bound is stated in units of u² = 2⁻¹⁰⁶), and k_FN is a constant per rule and backend. For a one-term rule this is a relative bound. k_FN covers the base functions used in the rule (their ADR-0008 bounds) and the roundings of the rule; each row states its weights w. Each k_FN is **to be measured on the calibration model and pre-registered** in the vector file before the code (rows `DUAL-F64-<FN>-DERIV-NORM-ERR` and `DUAL-DD-<FN>-DERIV-NORM-ERR`), on the function's stated domain from ADR-0008. No value of k is stated here. Outside a base function's stated domain the derivative has no stated bound either. Errors in a composition accumulate like the value's do and are not bounded by this ADR. The evidence registers composed test functions with measured targets (below).

### Non-differentiable points (D1)
Zero-direction terms are skipped first (above), so the conventions below apply only to components whose direction part is nonzero. Each is a behaviour row, exact, **to be pre-registered** in `tests/vectors/dual.toml` (rows `DUAL-CONV-*`):
* **`abs`:** at ±0, derivative sign(+0)·dx = dx.
* **`max` and `min`:** the value is R's own `max`/`min`, unchanged. If the values compare unequal, the derivatives are those of the selected argument. If they compare equal (a tie, including +0 against −0 and equal nonzero values), the derivatives are those of the first argument (`self`), whichever bit pattern R returns. If one value is NaN, the derivatives are those of the argument R returns.
* **`floor`, `round`:** derivative 0.
* **`rem_euclid(x, y)`:** dx − n·dy, with n the integer quotient used for the value.
* **`sqrt` at ±0, dx ≠ 0:** ±∞ with the sign of dx; −0 is treated as +0 by the derivative rule, the value √(−0) = −0 is unchanged (amended 2026-12-20).
* **`hypot(0, 0)`, nonzero directions:** derivative 0.
* **`atan2(0, 0)`, nonzero directions:** derivative 0.
* **`acos`, `asin` at ±1; `acosh` at 1; `atanh` at ±1, nonzero direction:** ±∞ by the formula's sign.
* **`powi(x, 0)`, `powf(x, 0)`:** the dx-term is 0 for every x, including 0 (x⁰ ≡ 1).
* **`powf(0, y)`, dx ≠ 0:** by the formula's limits for y ≠ 0 (0 for y > 1, dx for y = 1, ±∞ for y < 1); registered in ROADMAP 11.2 (rows DUAL-CONV-POWF-ZERO-BASE-DX-*, amendment of 2026-12-21).
* **`powf(0, y)`, dy ≠ 0:** the dy-term is 0 for y > 0 (0^y ≡ 0 there); for y ≤ 0 it follows the formula (±∞ or NaN); registered in ROADMAP 11.2 (rows DUAL-CONV-POWF-ZERO-BASE-DY-*, amendment of 2026-12-21).
* **`powf(x, y)` with x < 0, dy ≠ 0:** NaN. x^y is not real for non-integer y, so no real derivative along y exists. With dy = 0 the term is skipped and the dx-term is exact (above).
* **`ln`, `log2`, `log10` at +0, `ln_1p` at −1, dx ≠ 0:** ±∞ by the formula.
* **NaN or ∞ values, nonzero direction:** derivatives follow IEEE arithmetic of the rule.

These follow the usual forward-mode conventions; none is claimed as mathematically unique. NaN derivatives remain only where no real derivative exists along a nonzero direction (or the input is already NaN or ∞), and only in the components that have that direction.

### Crate (E1) and layer rules
`ferro-fidelity-dual`, layer L0, depending on `ferro-fidelity-real` only (a same-layer edge, allowed and acyclic). It is `no_std` without `alloc`, with the `std` (default) and `libm` features of `ferro-fidelity-real` forwarded and changing no result. It builds for wasm32-unknown-unknown in both feature sets. No `unsafe`, no `unwrap` in library code, no panics. The name is pre-placed at L0 in `tools/check_layers.py` by this planning PR, as ADR-0001 does for planned crates; placing it creates nothing.

**ADR-0001 layer table (amended with this ADR):** L0 gains "a dual-number `Real` backend (first-order forward-mode derivatives, ADR-0013)", crate `ferro-fidelity-dual`.

### Oracle and evidence (to be pre-registered in `tests/vectors/dual.toml` before any Rust)
* **Per-operation derivative rows.** For each `Real` method, a grid on its ADR-0008 domain, in f64 and double-double. The exact derivative is computed by mpmath at ≥ 256 bits from the closed-form f′ at the exact input. The error is reported normalised by u·Σ_i w_ij (f64) or u²·Σ_i w_ij (double-double), against the registered k. Each multi-term rule's grid includes points where its terms cancel, among them exact cancellation. These are golden tables generated under `tools/vectors_gen/` (TST-006).
* **Value bit-identity rows.** For every method on the same grids, the count of results whose value part differs from the plain R result (expected 0), plus a randomised property test.
* **Behaviour rows** for each non-differentiable convention and for zero-direction skipping (the sqrt, powf and powi cases above), exact.
* **Composition rows.** Closed-form test functions are evaluated on duals and compared with their mpmath derivatives at high precision. Their targets are calibrated on an mpmath model at 53 and 106 bits, as in ADR-0010. The functions are:
  * a rational function;
  * a product of transcendentals;
  * the inverse-square law −r̂/r² (attraction) with its Jacobian 3r rᵀ/r⁵ − I/r³ (amended 2026-12-20: the function was written r̂/r², whose Jacobian has the opposite sign);
  * an Arenstorf-type right-hand side.
* **Smoke check.** Central differences of the same functions with a step h = ε^(1/3)·max(1, |x|) per component (the textbook balance of truncation and rounding for central differences), where ε is the backend's `EPSILON`: 2⁻⁵² for f64 and 2⁻¹⁰⁴ (f64::EPSILON², the double-double backend's `EPSILON`) for double-double. The step and the agreement band are registered in sub-step 11.2 (rows DUAL-<B>-CD-STEP-CBRT-EPS and DUAL-<B>-<FID>-CD-DEV, amendment of 2026-12-21). This catches a dropped derivative on paths that leave `Real`. It is not an accuracy oracle.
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
* D1 (chosen). Good: defined, testable behaviour; zero-direction skipping gives the exact derivative where plain IEEE evaluation of a rule would give 0·∞ or ln(x)·0 = NaN (√ at 0 with dx = 0, powf with a negative base and a constant exponent, powi(0, 0)). Bad: conventions at kinks, not truths; one test per term in the rules.
* D2. Bad: NaN at kinks (abs, max, min, floor, round, rem_euclid, atan2 and hypot at the origin) would poison whole Jacobians at measure-zero points, and plain IEEE evaluation of the rules would also give NaN where the derivative exists (the D1 examples), most often for a constant exponent.

### E. Crate
* E1 (chosen). Good: as for fixed point (ADR-0007), the real crate stays small; the dual crate has its own requirements and evidence. Bad: a same-layer edge.
* E2. Bad: mixes a backend with a consumer of the backend.

## Amendment 2026-12-20: findings of the 11.1 generator

The generator of ROADMAP 11.1 (PR #83) measured every rule on the calibration model and listed 13 findings for 11.2 (ROADMAP 11.1). The founder decided findings 1, 2, 4, 5, 9 and 10 in the maintainer session's questionnaires on 2026-12-20, recorded in [PR #86 comment 7901649458](https://github.com/Proper-Time-Physics-Institute/ferro-fidelity/pull/86#issuecomment-7901649458) and in the maintainer's sign-off comment on PR #83; the others are recorded here as the basis 11.2 registers on.

**Founder decisions (questionnaire, 2026-12-20).**
* **Finding 9, inverse-square sign.** The composition function is the attracting law −r̂/r² = −r/|r|³. Its Jacobian 3r rᵀ/r⁵ − I/r³ is unchanged; it was already the Jacobian of −r/|r|³ (checked by hand and by the generator).
* **Finding 4, powf's dx-coefficient.** The rule is y·(powf(x, y)/x)·dx, reusing the computed value, as `powi` at i32::MIN does. The literal form y·powf(x, y − 1) rounds y − 1 and loses up to 43 u² correctly rounded in double-double, against about 2 u² for the reuse form; the generator keeps the literal form only as a reported comparison. At x = 0 the dx-term follows D1 (0 for y > 1, dx for y = 1, ±∞ for y < 1, nothing for y = 0), never powf(0, y)/0. The dx bound applies where powf(x, y) and its quotient by x are both finite and normal: for x near the underflow or overflow threshold the reuse form can give 0 or ±∞ where y·x^(y−1) is finite (for example x = 10⁻³⁰⁰, y = 1.5 gives 0 against 1.5·10⁻¹⁵⁰); the stated powf domains (REAL-F64-POWF-ULP, REAL-DD-POWF-REL-ERR) stay far from both thresholds. For x < 0 the value powf(x, y) is NaN unless y is an integer, and so is the dx-term; zero-direction skipping still applies (powf(−2, 3) with dy = 0 gives 12).
* **Finding 5, tan near its poles.** In double-double the derivative's bound is stated only for |tan x| ≤ 1. At the registered tan bound (REAL-DD-TAN-NORM-ERR, an absolute error up to B·(1 + t²) in t, B = 256 u²) the coefficient 1 + t² is off by about 2B·|t|·(1 + t²), so the normalised error grows like 2B·|t| and has no finite constant near the poles. On |tan x| ≤ 1 the model's largest normalised error at the bounds is 484 u² on the generator's grid (printed by `python -m vectors_gen dual-verify` as `DUAL-MODEL tan DD … at bound`), comparable to tanh (530 u²). No bound is stated outside, as for the narrower derivative domains below. The f64 rule needs no restriction (its tan bound is relative; at most 4.5 at the bounds on the grid).
* **Finding 10, sqrt at −0.** For a nonzero direction component, the derivative of `sqrt` at −0 treats −0 as +0: ±∞ with the sign of dx, as at +0 (behaviour row DUAL-CONV-SQRT-MINUS-ZERO). The formula dx/(2√x) with the computed √(−0) = −0 would give −∞ for dx = 1; the rule instead uses +0 in the denominator, as `abs` treats both zeros as +0 (D1), since the only derivative that exists at 0 is the one from the right. Only the derivative rule treats −0 as +0: the value part is R's own `sqrt`, and `ferro-fidelity-real`'s sqrt(−0) = −0 (IEEE 754, unchanged by the issue #26 fix) stays bit-identical.
* **Findings 1 and 2, double-double NaN.** Issue #26 (double-double 1/(±0) gives NaN and addition can overflow spuriously) is fixed in `ferro-fidelity-real` before 11.2, with its own pre-registered rows, so that the double-double convention rows (22 cases pass a division by zero or an infinite operand) are registered for both backends. The same fix covers the double-double `powf` cases that are NaN today because it is exp(y·ln x): the example powf(−2, 3) with dx = 1 (12, by the reuse form: exactly in f64; in double-double within the k of DUAL-DD-POWF-DERIV-NORM-ERR, because double-double powf is not exact, amendment of 2026-12-21) and powf(0, 0) along dy (expected −∞).

**Recorded for 11.2 (no decision needed).**
* **Finding 3, formulas ADR-0013 left open.** The adopted formulas are the generator's (`tools/vectors_gen/dual_model.py`, `RULES`), each written so that no new cancellation appears: recip −((1/x)·dx)/x; cbrt dx/(3c²) with c = cbrt(x) reused; exp2 exp2(x)·ln 2·dx (value reused); log2 dx/(x·ln 2); log10 dx/(x·ln 10); ln_1p dx/(1 + x); cos −sin(x)·dx; `sin_cos` each part from the other part of the pair; tan (1 + t²)·dx with t = tan(x) reused; asin dx/√((1 − x)(1 + x)); acos its negative; atan dx/(1 + x²); sinh cosh(x)·dx; cosh sinh(x)·dx; tanh dx/cosh²(x); asinh dx/hypot(1, x); acosh dx/(√(x − 1)·√(x + 1)); atanh dx/((1 − x)(1 + x)). Each k is measured with these formulas; another formula is a new rule and needs new rows.
* **Finding 6, ln 10.** ln 10 (and ln 2) are constants of the dual crate, correctly rounded to the backend: f64's `LN_10`, and in double-double the pair (hi, lo) with hi = ln 10 rounded to binary64 and lo = (ln 10 − hi) rounded, registered with their provenance in 11.2. They are not computed by `ln` at run time.
* **Finding 7, `rem_euclid`'s n.** `Real::rem_euclid` does not return its quotient, so the crate recomputes n = ⌊x/y⌋ (y > 0) exactly. The derivative is stated for |x/y| ≤ 2⁴⁰, where the generator's grid lies and n is an exact integer of the backend; no bound is stated outside.
* **Finding 8, `powi`.** ADR-0008 has no `powi` row, so its derivative's k is measured with the arithmetic bounds of the repeated squaring that `powi` performs (`dd::powi_by_squaring`, which f64 also uses), as the generator does.
* **Finding 11.** powf's two terms cannot cancel exactly with representable directions (ln x is irrational for representable x ≠ 1), so its grid has near cancellation only.
* **Finding 12, derivative domains narrower than the function's.** atan |x| ≤ 2⁵⁰¹ in f64 and 2⁴³¹ in double-double (the derivative's low word stays normal); tanh |x| ≤ 300 (cosh² finite); double-double asinh |x| ≤ 2²⁰¹; tan in double-double as above. Each row states its domain; no bound is stated outside.
* **Finding 13.** The composition error is measured row-normalised (for each output i, max_j |J_model,ij − J_ij| divided by u times max_j |J_ij|; u² in double-double), and the central-difference deviation at the step above is measured relative to the same row maximum (at most 1.1·10⁻⁹ in f64 and 1.1·10⁻¹⁹ in double-double on the model); 11.2 registers the band from it. Both are as the generator (`dual_compose.py`) defines them.
* **Sampled worst cases (review of PR #83).** Above 8 moving base operations the generator samples the sign patterns instead of enumerating them (double-double `powf`'s literal comparison form and `powi`). A row whose at-bound figure comes from sampled patterns says that the figure is a lower bound of the worst case.

Clean room (rule 7): this amendment and the generator changes use no reference beyond this repository and mpmath (BSD-3-Clause).

## Amendment 2026-12-21: registration (ROADMAP 11.2)

`tests/vectors/dual.toml` and the golden tables `tests/vectors/golden/dual_derivatives.csv` and `dual_compositions.csv` register the evidence above (maintainer, at the review of ROADMAP 11.2):
* **Derivative rows.** k_FN = 4 times the calibration model's largest normalised error with every base operation moved by its registered bound, rounded up to two significant digits (the repository's calibration convention, as ROADMAP 10.2); 0 where the rule rounds nothing.
* **Conventions in double-double.** The rules are exact in f64, but the double-double `powf` is not correctly rounded: in the Rust backend powf(−2, 3) = −8 − 6.0·10⁻³², so the reuse form gives 12 + 9.0·10⁻³² for DUAL-CONV-POWF-NEG-BASE's first component (found by the review of 11.2 with a probe of the Rust backend; the other 50 cases are exact there). A double-double convention component whose rule passes such a powf is registered within the k of the operation's double-double derivative row (|computed − expected| ≤ k·u²·|expected|), named in the row; every other component, and every f64 component, stays exact.
* **Compositions at the bounds.** The composition targets (-JAC-ERR) are calibrated with every base operation of the whole evaluation moved by its registered bound, over sampled sign patterns (all +, all −, alternating and 32 fixed pseudo-random patterns per point), so each figure is a lower bound of the worst case.
* **Central-difference band.** -CD-DEV = 4 times the model's largest deviation with the function values at the bounds (a pattern at x + h, its opposite at x − h), plus the rounding floor 2·√N·EPSILON·Y/h relative to the row's largest Jacobian entry (N the operations of one evaluation of f, Y the larger of |f_i(x ± h e_j)|), rounded up to two significant digits: ADR-0012's forward-difference floor of 2026-12-19 applied to the central difference, so that one ulp of f cannot dominate the band.

## Amendment 2026-12-21: the Jacobian helper's signature (ROADMAP 11.3)

The helper is `jacobian_chunked(f, x, xd, yd, jac)` rather than `jacobian_chunked(f, x, out)`: `f(xd, yd)` evaluates on the caller's dual work slices `xd` (length n) and `yd` (length m), each output reset to 0 before every evaluation, and `jac` (length m·n) is row-major, `jac[i·n + j] = ∂f_i/∂x_j`. The work slices are forced by the no-allocation rule (maintainer, engineering; no decision changes).

## Decided points
* **Placement in the ROADMAP (founder decision 2026-12-13, recorded in the maintainer session's questionnaire, recorded as D-F in FerroAstro ADR-0020 (FerroAstro #86, merged 2d6f716)).** Step 11 comes right after step 10. The order is: finish step 7, then step 10 (ODE), then step 11 (dual-number backend), then step 8 (FFT), then step 9 (RNG). This was the recommendation of the first version of this ADR. Taking it before or alongside step 10 was the alternative and was not chosen.

## More Information
* Forward-mode AD with dual numbers: Griewank & Walther, *Evaluating Derivatives*, 2nd ed., SIAM 2008, Ch. 3 (tangent mode). Rall 1981, *Automatic Differentiation: Techniques and Applications*, LNCS 120. Bibliographic details are recalled and confirmed at registration.
* Clean room (ADR-0004): no GPL or LGPL AD library is read. The rules are textbook calculus.
