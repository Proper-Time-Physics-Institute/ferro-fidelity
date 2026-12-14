---
status: proposed
date: 2026-11-30
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# `Real` scalar trait and precision modes

**Provenance.** Imported from FerroAstro ADR-0002 ("`Real` scalar trait and precision modes",
status proposed there, dated 2026-10-14) at commit 2dafac1. The decision is restated for this
repository; FerroAstro-specific motivation is kept as context. **The move of `ferroastro-real`
into this repository as `ferro-fidelity-real` is pending its own PR**
([MOVE-PLAN-ferroastro-real.md](../governance/MOVE-PLAN-ferroastro-real.md)); until it lands, the
implementation lives in FerroAstro and this ADR describes the contract the moved crate keeps.

## Context and Problem Statement
Long runs and reference reproduction need more precision than f64 (FerroAstro's Journal #4: f64
round-off on Mercury is 2.47 m over 40 years), while speed needs f64. Rust has no stable 80-bit
type, and `f128` is nightly-only. The same need appears in the oracle, which must measure f64 and
fixed-point kernels against something more precise.

## Decision Outcome
A crate-owned `Real` trait in L0 with backends **f64** (default), **double-double** (FMA-based
TwoProd; arithmetic algorithms with published error proofs, Joldes, Muller and Popescu 2017) and
**f128** (nightly-only feature, compiled out on stable). Precision is a type parameter, not a
runtime switch. Error-free transformations and compensated (Neumaier) summation live in the same
crate. `rug`/GMP is excluded (LGPL, no wasm32). `Real` is a floating-point trait (sqrt,
transcendental functions, NaN behaviour); fixed-point types do not implement it (ADR-0007).

### Consequences
* Good: algorithms in L1 and L2 are written once, generic over `Real`, and run in any precision.
* Bad: the f128 backend depends on a pinned nightly and needs its own CI job, which is enabled
  with the crate (a commented template is in `.github/workflows/ci.yml`).

### Confirmation
When `ferro-fidelity-real` arrives: property tests against an arbitrary-precision reference
(FerroAstro uses `astro-float`, MIT) with documented ulp bounds (FerroAstro DEP-012), the
monomorphisation tests across backends (FerroAstro NUM-006), and the f128 job on a pinned nightly
with `--no-tests=fail`. Today no code implements this ADR, so nothing in this repository confirms
it yet.

## Amendment 2026-12-13 (proposed, with ADR-0013)
An implementation of `Real` may carry more than a value: the dual-number backend `Dual<R, N>` of
[ADR-0013](0013-dual-number-real-backend.md) carries first-order derivatives. For such a
backend, the operations that leave `Real` (`to_f64`, `to_parts`, comparisons, `total_cmp`,
`is_finite`, `is_nan`) see the value part only, and `to_f64`/`to_parts` drop the derivatives;
a backend's stated bounds apply to its value part (the dual's value is bit-identical to its base
backend's). `Real`'s documentation gains a paragraph saying so. No method is added to `Real`
and no existing backend changes. The precision backends stay f64, double-double and f128;
`Dual<R, N>` is a derived wrapper over one of them, with no precision mode of its own. Nesting
(`Dual<Dual<R, N>, M>`) is permitted by the types and carries mixed second-order terms by the
same rules, but no bound is stated for it and no vector covers it.
