<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NUM: numerical methods

Scope: numerical properties of the code: precision modes, error bounds, reproducibility. Changes
to `statement` or `acceptance` in this file need a maintainer's approval through the ratchet
(ORG-008), because values and tolerances live there. Seeded only with the requirement that the
workspace lint table enforces; numerical requirements arrive with the crates (ROADMAP).

### NUM-001 — Floating-point lints

```yaml
id: NUM-001
title: "Exact float comparison, lossy casts and lossy literals are denied workspace-wide"
status: draft
criticality: high
verification: test
statement: >-
  The workspace lint table SHALL deny clippy's float_cmp, float_cmp_const,
  cast_precision_loss, cast_possible_truncation, cast_sign_loss and
  lossy_float_literal, and SHALL keep suboptimal_flops at warn (never
  allow), so that no fused multiply-add is introduced without a visible
  decision.
acceptance: >-
  tools/tests/test_repo_meta.py checks each level in Cargo.toml; clippy -D
  warnings (STD-002) then enforces them.
source: >-
  FerroAstro root Cargo.toml lint table and docs/validation/float-reproducibility.md
  at commit 2dafac1.
parent: null
related: [API-001]
notes: >-
  The reproducibility contract itself (fixed summation order, FMA only where
  written) becomes a NUM requirement with ferro-fidelity-real.
```

### NUM-002 — Extended precision validated against an arbitrary-precision oracle

```yaml
id: NUM-002
title: "Real backends property-tested against an arbitrary-precision oracle with stated bounds"
status: draft
criticality: high
verification: test
statement: >-
  The f64 and double-double backends of ferro-fidelity-real SHALL be
  validated against an arbitrary-precision oracle (astro-float, pure Rust,
  MIT) in property tests covering +, −, ×, ÷, scale, mul_add, reciprocal,
  sqrt, hypot and every elementary function of the `Real` trait, each with
  a pre-registered error bound in tests/vectors/real-backends.toml.
acceptance: >-
  The property tests in crates/ferro-fidelity-real/tests/dep012_ulp_bounds.rs
  pass for every listed operation at its pre-registered bound. Bounds for
  double-word (double-double) results are stated in units of u² = 2⁻¹⁰⁶,
  where u = 2⁻⁵³ is the binary64 unit roundoff, relative unless marked
  absolute; f64 bounds are in ulp of binary64. Proved bounds cite their
  theorem (Joldes, Muller & Popescu 2017; Lefèvre et al. 2023); engineering
  bounds for the elementary functions are labelled as such.
source: >-
  Derived from FerroAstro DEP-012 at commit 2dafac1 (statement and
  acceptance, restricted to this crate); moved with ferro-fidelity-real
  (docs/governance/MOVE-PLAN-ferroastro-real.md, condition 1).
parent: null
related: [NUM-003, DEP-007]
notes: >-
  FerroAstro keeps DEP-012 with a cross-reference to this requirement and a
  thin test that its pinned ferro-fidelity commit still meets it. The
  operation list here is the one the moved tests cover; FerroAstro's wording
  ("every transcendental the force model uses") is consumer-specific and is
  not carried over. The REAL-DD-EXP-REL-ERR test domain is [−600, 700]
  (the trailing word underflows below about −634.8; bound unchanged).
```

### NUM-003 — Arithmetic generic over a `Real` trait

```yaml
id: NUM-003
title: "A Real trait with f64, double-double and optional f128 backends, chosen by monomorphisation"
status: draft
criticality: high
verification: test
statement: >-
  ferro-fidelity-real SHALL provide a `Real` scalar trait with backends
  f64, double-double (FMA-based error-free transformations) and an optional
  f128. The precision mode SHALL be a type parameter resolved by
  monomorphisation, not a runtime switch; the f64 backend SHALL compile to
  the inherent f64 operations (zero-cost f64); nothing SHALL depend on x87
  80-bit arithmetic.
acceptance: >-
  Generic code compiles and runs with each backend by monomorphisation:
  crates/ferro-fidelity-real/tests/num006_backends.rs runs one generic
  Newton iteration in f64 and double-double, each converging to within 4
  epsilons of its own precision, and (on the pinned nightly, f128 job)
  checks f128 against double-double; the unit tests in src/ (error-free
  transformations, double-double, compensated summation) and the property
  tests citing this requirement pass.
source: >-
  Derived from the arithmetic part of FerroAstro NUM-006 at commit 2dafac1;
  moved with ferro-fidelity-real
  (docs/governance/MOVE-PLAN-ferroastro-real.md, condition 1).
parent: null
related: [NUM-001, NUM-002, DEP-007]
notes: >-
  FerroAstro keeps the rest of NUM-006: its f64-path benchmark band
  (NUM006-F64-BENCH-RATIO) and the tests in its other crates that cite it.
  Test file names keep their FerroAstro names (num006_backends.rs,
  dep012_ulp_bounds.rs) so that history follows them.
```
