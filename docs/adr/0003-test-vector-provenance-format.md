---
status: proposed
date: 2026-11-30
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Test-vector provenance format

**Provenance.** Imported from FerroAstro ADR-0004 ("Test-vector provenance format") at commit
2dafac1, including its revisions of 2026-10-20 (`blocked_by`) and 2026-10-21 (`provisional`) as
schema fields. `tests/vectors/schema.json` is copied from FerroAstro with its `$id`, title,
requirement-ID pattern and one description changed; its `$comment` records this.

## Context and Problem Statement
An error bound is only evidence if the expected value and the tolerance were fixed, with their
source, before the code that meets them, and cannot be loosened quietly. Every consumer needs this
(FerroAstro calls it its evidence gates).

## Decision Outcome
Expected values live in `tests/vectors/*.toml`, validated against `tests/vectors/schema.json`. Each
vector has `id`, `requirement`, `quantity`, `value`, `unit`, `kind` (defined | measured |
computed-reference | analytic), `source`, `citation`, `retrieved`, `tolerance` (abs/rel),
`tolerance_rationale` and `verified_by`. `computed-reference` vectors also record `generated_by`
(script@sha) and the engine version and settings. Tests load values by `id`, so bare numeric
literals in tests are rejected. Vectors are **pre-registered**: committed before the code they
test, and no crate is added without one. UNVERIFIED or secondary-source values are rejected by the
schema. The optional `blocked_by` and `provisional` fields are kept for format compatibility with
FerroAstro; neither may be used here until an open-item list exists (by ADR).

For fixed point, `unit` is the Q format and tolerances are in LSBs; for floating point, ulps or a
relative bound.

### Consequences
* Good: the same format as FerroAstro, so vectors move between the repositories with only their
  requirement IDs changed.
* Bad: pre-registration (commit order) is checked by review, not by a tool.

### Confirmation
`tools/trace.py --check` validates every vector file against the schema and rejects duplicate ids
(TST-002); `tools/lint_literals.py` rejects bare literals in tests (TST-001); the `ratchet` check
requires the maintainer-applied `golden-change` label and new evidence for a changed value or
tolerance (TST-003, ADR-0005).
