---
status: proposed
date: 2026-12-14
decision-makers: ferro-fidelity maintainer (plan approved with amendments, 2026-12-14; the decisions are recorded in https://github.com/Proper-Time-Physics-Institute/ferro-fidelity/pull/61#issuecomment-7721426552)
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# The high-precision oracle

Related: [ADR-0001](0001-charter-scope-and-layering.md) (L3 tooling), [ADR-0002](0002-real-scalar-and-precision-modes.md) (`Real`, double-double), [ADR-0003](0003-test-vector-provenance-format.md) (vectors), [ADR-0004](0004-clean-room-and-consumer-contributions.md) (clean room), [ADR-0007](0007-fixed-point-separate-from-real.md) (fixed point is not `Real`; its Confirmation names this crate), [ADR-0008](0008-elementary-and-special-functions.md) (ulp bounds of the f64 and double-double functions), NUM-006 (reproducibility), NUM-037…NUM-039, API-008, DEP-014 (new, draft). ROADMAP step 3, the oracle half; the vector harness (`ferro-fidelity-vectors`) gets its own ADR later.

## Context and Problem Statement
ADR-0001 places at L3 "the high-precision oracle, which evaluates an L1 function or a user-supplied fixed-point kernel in higher precision and reports the error in ulps or LSBs". No such crate exists yet. Each crate's tests measure errors with their own helpers, written against astro-float or against an exact rational reference, and they do not agree:

* `crates/ferro-fidelity-real/tests/dep012_ulp_bounds.rs` `ulp_err`: the error divided by `2^(e−53)`, where `[2^(e−1), 2^e)` is the binade of the **exact** value, with an unbounded exponent; NaN in gives NaN, an infinite error gives +∞, an exact zero with a nonzero error gives +∞.
* `crates/ferro-fidelity-special/tests/common/mod.rs` `ulp_err`: the same scaling, but a non-finite **computed** value gives +∞ (also for NaN).
* `crates/ferro-fidelity-quad/tests/num016_kronrod_tables.rs` `ulp`: the spacing of binary64 numbers at the binade of the **computed** value (next value away from zero minus the value).

Below the normal range the first two report errors against a step smaller than the real subnormal spacing (2⁻¹⁰⁷⁴), so they report more ulps than the IEEE spacing would. That is conservative for checking a bound, and it is what the registered bounds were measured with.

ADR-0007 also leaves one test to this crate: that `Fixed<I, F>` does not satisfy a `Real` bound.

This ADR decides what the oracle measures and how each measure is defined, including its edge cases. It also decides the reference arithmetic the oracle trusts and how that trust is checked, the crate's dependencies and layer, and the evidence to pre-register. It writes no code and migrates no existing test.

## Decision Drivers
* Every measure is defined exactly, in the API and here, so a reported number has one meaning.
* The default f64 measure must use the same definition as the measurements behind the existing pins, so that a later migration of a crate's tests to the oracle keeps every registered bound. A measured value may move only by the rounding difference stated under B1.
* The oracle must not make a bound look better than it is.
* The oracle's correctness rests on its reference arithmetic. That reference must be checked against something independent, and the known answers must not come from it.
* Layers: L3 may depend on every lower layer; nothing below L3 may depend on L3, not even as a dev-dependency (DEP-005).
* Pre-registered vectors with provenance (ADR-0003).

## Considered Options

### A. Default f64 ulp measure
* A1: the error over `2^(e−53)` for the exact value's binade `[2^(e−1), 2^e)`, with an unbounded exponent (chosen; the real-crate definition).
* A2: the IEEE spacing of binary64 at the exact value: `2^max(e−53, −1074)`, the subnormal spacing below the normal range.
* A3: the spacing at the computed value's binade (the quad num016 helper; Goldberg's ulp of the computed result).

### B. Rounding of a reported error
* B1: the exact ratio, computed at the oracle's precision, rounded once to the nearest binary64, ties to even (chosen).
* B2: rounded toward +∞, so a reported error never understates the computed ratio.

### C. Reference arithmetic
* C1: astro-float (MIT), a normal dependency of the oracle only, pinned exactly, cross-checked against exact rational arithmetic (chosen).
* C2: the oracle's own arbitrary-precision floating-point arithmetic.

### D. Exact rational arithmetic for fixed point
* D1: a copy, in the oracle, of the 320-bit exact reference of ferro-fidelity-fixed's tests (chosen), with the duplication stated.
* D2: move the reference into the oracle and have ferro-fidelity-fixed's tests use it.

### E. The compile-time check that fixed point is not `Real`
* E1: a `compile_fail` doctest in the oracle (chosen).
* E2: a trybuild test.

## Decision Outcome
Chosen: **A1 (with A2 as a second, explicit measure), B1, C1, D1, E1.**

### Measures
All are free functions of the oracle. The f64 and double-double measures take the exact value as an `astro_float::BigFloat` (re-exported by the oracle at its pinned version). The reported value is the exact ratio computed at `P = 384` bits, then rounded once to the nearest binary64 with ties to even (B1). **Consequence:** the reported error can understate the true error by at most a relative 2⁻⁵³, from that one rounding (the 384-bit subtraction adds at most a relative 2⁻³⁸⁴). A test that compares a reported error with a bound therefore relies on that bound's slack: a result exactly at a bound can be reported a hair below it. The registered ulp and u² bounds have slack far above 2⁻⁵³ relative.

**How this differs from the existing helpers.** The `to_f64` helpers in `crates/ferro-fidelity-real/tests/dep012_ulp_bounds.rs` and `crates/ferro-fidelity-special/tests/common/mod.rs` do not round once. They truncate the ratio to its leading 64-bit limb and then round that to binary64. This is a double rounding. It gives a different answer from the oracle's single rounding only when the truncated value lies exactly on a binary64 midpoint while the true ratio is above it, and then the difference is one binary64 ulp of the ratio (about 1e−16 relative). The special copy also scales by `2^e` in one step, so a ratio below about 2⁻¹⁰⁷⁴ is flushed to zero; the real copy scales in two steps and does not flush. Neither difference can touch a registered bound, which has far more slack. Each migration PR must show that its pins are unchanged.

**`ulps_binade(computed: f64, exact) -> f64`, the default (A1).** It returns `|computed − exact| / 2^(e−53)`, where `e` is the exponent of the exact value with `|exact| ∈ [2^(e−1), 2^e)`. The exponent is unbounded: it is not clamped at the subnormal range or at the top of the binary64 range. **This is not the IEEE spacing.** Below 2⁻¹⁰²² it divides by less than the subnormal spacing and so reports more ulps than A2. That is conservative for checking a bound: below 2¹⁰²⁴ it never reports fewer ulps than the true spacing. For `|exact| ≥ 2^1024` it divides by `2^(e−53) > 2^971` and so reports fewer ulps than `ulps_spacing`, by the factor `2^(e−1024)`. The name says "binade" so that it is not mistaken for the spacing.

Edge cases, exactly:
* `computed` is NaN, or `exact` is NaN: NaN.
* `computed − exact` is exactly 0: 0, including when both are 0.
* `exact` is 0 and `computed` is not: +∞ (the ulp of an exact zero is undefined, and any nonzero error is infinitely many units of it).
* `computed` is ±∞ and `exact` is finite: +∞, including an exact value beyond the binary64 range (`|exact| ≥ 2^1024`), which `computed = ±∞` does not represent.
* `exact` is finite beyond the binary64 range and `computed` is finite: the formula as written, with `e > 1024`. The answer is finite and usually large.
* `exact` is ±∞: NaN, whatever `computed` is. An infinite exact value has no binade, so the error is undefined. (Decided with the crate, in #65.)
* Sign: the result is a magnitude, never negative.

**`signed_ulps_binade(computed: f64, exact) -> f64`.** The same, with the sign of `computed − exact`: positive when the computed value is above the exact one. Edge cases as above, except that the result for an infinite error and for an exact zero is ±∞ with the sign of `computed − exact`. NaN stays NaN.

**`ulps_spacing(computed: f64, exact) -> f64` (A2), the IEEE spacing, explicit.** It returns `|computed − exact| / 2^max(e−53, −1074)` for `|exact| < 2^1024`. For `|exact| ≥ 2^1024` it divides by `2^971`, the spacing of the top binade. Edge cases are as for `ulps_binade`. It equals `ulps_binade` wherever `2^−1022 ≤ |exact| < 2^1024`. Below that range it reports fewer ulps than `ulps_binade`, and above it more.

**The third definition is not adopted.** That is A3: the spacing at the computed value's binade (Goldberg 1991, the definition the quad num016 helper uses). It depends on the computed value, so two results with the same error can report different ulps across a binade edge. The oracle does not offer it. num016 keeps its local helper, which measures the rounding of a table, not an error bound.

Muller, *On the definition of ulp(x)*, INRIA RR-5504 (2005), compares these and the other published definitions (Kahan's, Harrison's, Goldberg's). A1 is a binade-of-the-exact-value definition with the exponent range removed. A2 is the binade-of-the-exact-value definition with the binary64 range, as in Muller's discussion of Goldberg's and Harrison's definitions for an exact value that is not a floating-point number. The exact correspondences are checked against RR-5504 at registration.

**`rel_u2(computed: DoubleDouble, exact) -> f64`.** It returns `|hi + lo − exact| / |exact| / 2⁻¹⁰⁶`, the relative error of a double-double result in units of u² = 2⁻¹⁰⁶, as the existing rel_u2 helpers do. `hi + lo` is formed exactly. Edge cases:
* NaN in `hi` or `exact` gives NaN. NaN in `lo` gives NaN unless `hi` is infinite (next item).
* An error of exactly 0 gives 0.
* An exact value of 0 with a nonzero error gives +∞.
* An infinite `hi` with a finite exact value gives +∞, **whatever `lo` is**. The infinite `hi` is checked before a NaN `lo`, because `(±∞, NaN)` is the normal double-word result of an overflow: the error-free transformation that forms `lo` computes ∞ − ∞. An infinite `lo` with a finite `hi` also gives +∞. (Decided with the crate, in #65.)
* An infinite exact value gives NaN, as for `ulps_binade`.

The result is a magnitude. A signed variant `signed_rel_u2` carries the sign of `computed − exact`.

**`lsb_error<T: FixedPoint>(computed: T, exact: &Rational) -> Rational`.** It returns `|raw − exact·2^F|`, the error of a fixed-point result in least-significant bits of its format, exactly, as a rational. `lsb_error_f64` rounds that rational toward +∞ to a binary64, so a reported LSB error never understates. **Why this differs from the f64 and u² measures:** fixed-point bounds are small exact numbers (½ LSB, 1 LSB) that a correct result often meets with no slack at all (a tie lands exactly on ½ LSB). A downward rounding could hide a result just over such a bound, and rounding toward +∞ cannot make a correct result fail it, because every small exact bound is a binary64. There are also no existing LSB pins to keep, so nothing argues for nearest-even here. `signed_lsb_error` returns `raw − exact·2^F`. The caller passes the representable result it got (checked, saturated or wrapped); the oracle does not judge overflow.

### Sweeps
`sweep` functions run a function or kernel over an input set and return a report: the largest measure, the input that produced it, the number of inputs, and the number of NaN measures. For fixed point there is one report per rounding mode. They assert nothing: a test compares the report with a registered vector.

Input sets are exhaustive for unary fixed-point kernels on formats of up to 16 bits and for binary kernels on formats of up to 8 bits. Otherwise the caller supplies a grid, or asks for SplitMix64 draws with a seed and a count. The draws are SplitMix64 as in the digest tests. A sweep is deterministic: the same inputs give the same report, bit for bit, on every target (NUM-039).

### Reference arithmetic (C1)
astro-float is a normal dependency of the oracle **only**, pinned exactly (`=0.9.6`, the version already in the lock). The workspace entry in `Cargo.toml` is `"=0.9.6"` (this PR changes it from the caret requirement `"0.9.6"`), so every crate that uses astro-float inherits the exact pin. The lock does not change. `cargo deny` must pass, as for every dependency. The oracle uses a small set of its operations: exact conversion from binary64, addition and subtraction, absolute value, exponent read and set, multiplication and division at P bits, comparison, and conversion to binary64 with ties to even.

Because the oracle's answers rest on that one library, two rules hold:
* **The known-answer vectors of the oracle are computed by hand or in exact rational arithmetic, never by astro-float.**
* **A cross-check test** compares every astro-float operation the oracle uses against exact rational arithmetic (the copied 320-bit reference, D1) on a few hundred inputs, chosen to include binade edges, subnormals, cancellation and both rounding directions of the final conversion. Every comparison must be exact.

### Exact rational arithmetic (D1)
The oracle carries a copy of the exact reference that ferro-fidelity-fixed's tests use: rational arithmetic on 320-bit integers, our own code (clean-room, ADR-0004). It is **copied, not moved**. ferro-fidelity-fixed is L0 and must not depend on the oracle, not even as a dev-dependency (DEP-005). Its test copy stays until a later decision. The duplication is deliberate and stated here and in the oracle copy's header. The fixed crate's copy is left unchanged, header included, so that D1 changes nothing in ferro-fidelity-fixed. A test in the oracle checks that the code of the two copies is identical, and a change to one copy is reviewed against the other.

### Fixed point is not `Real` (E1)
ADR-0007's Confirmation places in this crate a check that `Fixed<I, F>` does not satisfy a `Real` bound. It is a `compile_fail` doctest that calls a function with a `Real` bound on `Fixed<1, 15>` and on `UFixed<0, 16>`. Its error code (E0277) is checked by nightly rustdoc only, as for the other compile_fail doctests. A doctest needs no new crate in the lock.

### Crate and layer rules
`ferro-fidelity-oracle`, layer L3, already placed in `tools/check_layers.py`.
* **Dependencies:** `ferro-fidelity-real` (the `Real` trait and `DoubleDouble`), `ferro-fidelity-fixed` (the `FixedPoint` trait) and astro-float. The approved plan also named `ferro-fidelity-special`. The oracle does not need it, because it measures the caller's functions against references the caller writes in astro-float, so it is left out. It can be added when the oracle offers ready-made references for L1 functions.
* **`std`:** allowed, since this is tooling, not a numerical crate.
* **Code rules:** no `unsafe`, and no panic on NaN or infinite input to a measure.
* **Who may depend on it:** no crate below L3, under any dependency kind.
* **Migration:** the existing tests' helpers move to the oracle in later PRs, one crate at a time. Each must show that its pins are unchanged. Moving to the oracle is a change of instrument: a measured value can move by the B1 rounding difference (one rounding at a near-tie), so the PR reruns every measurement, shows each pin unchanged and lists any measured value that moved.
* **Other references in the repo.** The oracle does not replace the golden tables that `tools/vectors_gen` computes with mpmath. Those stay the independent reference for function values. The oracle measures a computed value against an exact value that the caller supplies, and the caller may take that value from a golden table. The lsq crate's astro-float evaluation of its backward-error and residual measures stays in its tests until its own migration PR.

### Evidence (to be pre-registered in `tests/vectors/oracle.toml` before any Rust)
All rows are exact known answers, computed by hand or in exact rational arithmetic:
* `ulps_binade(next_up(1), 1) = 1`.
* At a binade edge, below 2: the binary64 just below 2 against an exact 2. Against the exact value 1 − 2⁻⁵⁴ (an exact value just below a power of two, binade `[2⁻¹, 1)`).
* A subnormal exact value, where `ulps_binade` and `ulps_spacing` differ by the stated factor.
* An exact value beyond the binary64 range against `f64::MAX`.
* The NaN, infinite and exact-zero rows of every measure, and the signs of the signed variants.
* `rel_u2` on a constructed double word with a known error.
* `lsb_error` on Q15 values against exact rationals: at a tie and at ±½ LSB, in every rounding mode's result.
* The astro-float cross-check: a count of mismatches, 0.
* The compile_fail doctest: its count.

**Determinism.** Digest set ORACLE hashes the reports of fixed sweeps of the measures, in the `digest (aarch64)` job (NUM-039).

### Consequences
* Good: one definition per measure, named in the API, with every edge case stated; the existing pins keep their meaning.
* Good: the reference library is checked against exact arithmetic, and the known answers do not depend on it.
* Good: ADR-0007's compile-time confirmation gets its place.
* Bad: two copies of the 320-bit reference until a later decision.
* Bad: the public API exposes astro-float's `BigFloat`, so an astro-float upgrade is an oracle API change. It is pinned exactly, and upgrades take the golden-change route.
* Neutral: `ulps_binade` reports more ulps than the IEEE spacing below 2⁻¹⁰²². That is stated, and `ulps_spacing` is there for anyone who wants the spacing.

### Confirmation
Today, review: this ADR and NUM-037…NUM-039, API-008 and DEP-014 land before any vector or code. Then three PRs, in order: A (this ADR and the requirements), B (step 1) and C (steps 2 to 4). Digest set ORACLE lands in PR C with the crate, not in a PR of its own:
1. `tests/vectors/oracle.toml`, by hand, with no generator (TST-002);
2. the crate, with the cross-check test, the compile_fail doctest, tests citing the requirements against the registered rows, and the wasm32/msrv/AGENTS lists where they apply;
3. digest set ORACLE in the `digest (aarch64)` job;
4. the ROADMAP status.

## Pros and Cons of the Options

### A. Default f64 ulp measure
* A1 (chosen). Good: the definition behind the existing pins; below 2¹⁰²⁴ it never reports fewer ulps than the true spacing; one formula at every magnitude, including beyond the binary64 range. Bad: not the IEEE spacing below 2⁻¹⁰²², which the name must flag.
* A2. Good: the IEEE spacing. Bad: as the default it would report fewer ulps than the existing helpers on subnormal results, so migrating a test could make a bound pass that failed before. Offered as an explicit second measure.
* A3. Bad: depends on the computed value; across a binade edge two equal errors report different ulps.

### B. Rounding of a reported error
* B1 (chosen). Good: one correctly rounded result. It differs from the existing helpers' truncate-then-round only near binary64 midpoints, by one ulp of the ratio, so migration keeps every registered bound. Bad: the reported ratio can be below the computed ratio by half a binary64 ulp of the ratio, about 1e−16 relative, far inside every registered bound's margin.
* B2. Good: never understates. Bad: migrating a test could move a measured value by one binary64 ulp of the ratio and touch a pin through the ratchet. It is used for the LSB measure, where there are no existing pins to keep and the bounds are small exact numbers.

### C. Reference arithmetic
* C1 (chosen). Good: a mature, MIT, pure-Rust library already in use by every crate's tests. Bad: the oracle's correctness rests on it, which the cross-check test and hand-computed vectors address.
* C2. Bad: a new arbitrary-precision implementation to write and verify, for no gain over a checked library.

### D. Exact rational arithmetic
* D1 (chosen). Good: keeps the layer rule (no L0 edge to L3) and changes nothing in ferro-fidelity-fixed. Bad: duplication.
* D2. Bad: ferro-fidelity-fixed's tests would need a dev-dependency on an L3 crate, which DEP-005 forbids.

### E. Compile-time check
* E1 (chosen). Good: no new dependency. Bad: the error code is checked on nightly only; on stable, any compile error passes.
* E2. Bad: a new third-party crate in the lock, for one test.

## More Information
* J.-M. Muller, *On the definition of ulp(x)*, INRIA Research Report RR-5504, 2005.
* D. Goldberg, "What every computer scientist should know about floating-point arithmetic", *ACM Computing Surveys* 23(1), 1991, doi:10.1145/103162.103163.
* astro-float 0.9.6 (MIT), <https://crates.io/crates/astro-float>.
* SplitMix64: G. L. Steele, D. Lea, C. H. Flood, "Fast splittable pseudorandom number generators", OOPSLA 2014, doi:10.1145/2660193.2660195.
* Bibliographic details are recalled and confirmed at registration.
* Clean room (ADR-0004): the measures are definitions; the exact reference is our own code; no GPL or LGPL library is read.
