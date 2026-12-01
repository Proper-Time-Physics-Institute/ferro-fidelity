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
