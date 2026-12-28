<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ferro-fidelity requirements catalogue

Testable SHALL statements, each with an acceptance criterion and a source. The catalogue is seeded
only with the governance requirements that this repository's own gates verify; numerical
requirements arrive as consumers file them (see [ADR-0001](../adr/0001-charter-scope-and-layering.md)).
Every requirement starts in `draft`.

`TRACE.md` (requirement → tests → vector files) is **generated** by `tools/trace.py`. Never edit
it by hand (ORG-004). The format, status lattice and gate-evidence rules below are copied from
FerroAstro's `docs/requirements/README.md` at commit 2dafac1, with this repository's prefixes.

## ID scheme

IDs have the form `<PREFIX>-NNN`. Each ID is unique and stable. **IDs are never renumbered or
reused.** A requirement that is no longer wanted moves to `retired`. New requirements take the
next free number in their prefix.

| Prefix | Meaning | File |
|---|---|---|
| `ORG` | Organisation, governance, traceability, contribution policy | [ORG.md](ORG.md) |
| `STD` | Engineering standards: Rust, Python, commits, Actions | [STD.md](STD.md) |
| `DEP` | Dependencies, portability (no_std, wasm32, MSRV) and layering | [DEP.md](DEP.md) |
| `TST` | Test discipline, test-vector provenance and the ratchet | [TST.md](TST.md) |
| `API` | Public library API | [API.md](API.md) |
| `NUM` | Numerical methods: precision, error bounds, reproducibility | [NUM.md](NUM.md) |

## Requirements from consumers

Consumers file requirements as issues labelled `consumer:ferroastro` or `consumer:dss`, stated in
**mathematical terms only** (for example "Q1.15 reciprocal for inputs in [0.5, 1),
round-half-even, error at most 1 LSB against the oracle"), never by a consumer's product, block
or customer name (AGENTS.md rule 11). Accepted issues become `draft` blocks here.

## Requirement format

Each prefix file has an SPDX header, a scope paragraph, and one section per requirement:

````markdown
### NUM-001 — Title

```yaml
id: NUM-001
title: "…"
status: draft            # draft | approved | implemented | verified | retired
criticality: high        # high | medium | low
verification: test       # test | analysis | inspection | demonstration
statement: >-            # the SHALL text
  …
acceptance: >-           # concrete pass criterion, with numbers and tolerances
  …
source: >-               # paper or permissive reference, decision record
  …
parent: null             # parent requirement ID, or null
related: []              # cross-references
notes: >-
  …
verified_by_gate: "ci/rust/cargo deny check"   # optional; see below
```
````

**`verified_by_gate` (optional).** `verified_by_gate: <workflow>/<job>[/<step>]` names the CI gate
that enforces the requirement: `workflow` is a file stem under `.github/workflows/`, `job` a job
id, and the optional `step` a step `name` or `id`. The key is **human-owned**: only a maintainer
adds, changes or removes it (ORG-008; the ratchet flags it). `trace.py --check` fails when the
key appears on a requirement outside STD-001…005, ORG-001/002 and DEP-001/003/004 (never NUM or
API), or when the named workflow, job or step does not exist. A `crit:high` requirement's gate
counts as evidence only once it is a required check pinned to the default branch by a ruleset;
until then TRACE.md shows it as `gate (unpinned)`. `crit:medium` and `crit:low` gates count.
These rules come from FerroAstro ADR-0010 and are recorded here in
[ADR-0005](../adr/0005-evidence-gated-merges-and-ratchet.md).

## Status lifecycle

```
draft → approved → implemented → verified → retired
```

| Status | Meaning | Who moves it |
|---|---|---|
| `draft` | Proposed. Wording, numbers or sources may still change. | Anyone, by PR |
| `approved` | Accepted by a maintainer. From this point `trace.py --check` requires at least one citing test when `verification: test`. | Maintainer approval: the `ratchet` check fails any `status` change until a maintainer approves the PR head (ORG-008, TST-004) |
| `implemented` | Code exists and the citing tests are present. | PR that adds the implementation |
| `verified` | The acceptance criterion passed in CI (or the inspection/analysis/demonstration record exists), with evidence linked from TRACE.md. | CI evidence plus maintainer |
| `retired` | No longer applies. The ID stays reserved and is never reused. | Maintainer, with a reason in `notes` |

## Criticality

| Criticality | Applied to | What it demands |
|---|---|---|
| `high` | Numerical correctness (error bounds, rounding definitions) and licence/legal obligations (licences, DCO, contribution statements, clean room) | A test against an independent oracle (exact rational arithmetic, a published value or the high-precision oracle) where one exists. |
| `medium` | Infrastructure whose failure degrades evidence or reproducibility | At least one automated test or a recorded inspection. |
| `low` | Conveniences and documentation hygiene | Inspection is enough. |

## How tests cite requirements

Tests name the requirement they verify in a doc comment or comment that `tools/trace.py` greps for:

```rust
/// Verifies: NUM-003, DEP-007
#[test]
fn generic_newton_iteration_converges_in_each_backend() { /* … */ }
```

```python
# Verifies: DEP-005
def test_clean_graph_passes() -> None: ...
```

- Several IDs may be listed, comma-separated: `/// Verifies: NUM-001, API-001`.
- Test-vector files (`tests/vectors/*.toml`) also carry a `requirement = [...]` list (TST-002),
  which `trace.py` joins in.
- CI fails when an `approved` requirement with `verification: test` has no citing test (and no
  counted `verified_by_gate` evidence), or when a test cites an unknown ID (ORG-004).

## Summary

| Prefix | Count |
|---|---:|
| ORG | 11 |
| STD | 6 |
| DEP | 22 |
| TST | 10 |
| API | 15 |
| NUM | 50 |
| **Total** | **114** |

All 114 are `draft`. NUM-030 to NUM-033 (generic ODE solvers, ADR-0012) were added on 2026-12-13, and NUM-034 to NUM-036, API-007 and DEP-013 (dual-number `Real` backend, ADR-0013) the same day; NUM-037 to NUM-039, API-008 and DEP-014 (the high-precision oracle, ADR-0014) on 2026-12-14; API-009 and DEP-015 (ODE, ROADMAP 10.2) on 2026-12-18; NUM-040, NUM-041, API-010 and DEP-016 (FFT, ADR-0015) on 2026-12-21; NUM-042, NUM-043, API-011 and DEP-017 (random numbers, ADR-0016) on 2026-12-23; NUM-044, NUM-045, TST-008, API-013 and DEP-019 (the in-house statistical battery, ADR-0017) on 2026-12-23; and TST-007, API-012 and DEP-018 (the vector harness, ADR-0018) the same day; NUM-046, NUM-047, API-014 and DEP-020 (interpolation, ADR-0019) on 2026-12-24; NUM-050 to NUM-052, API-016 and DEP-022 (3D vectors and rotations, ADR-0020) the same day; TST-009, TST-010 and DEP-023 (the formal-verification pilot, ADR-0021) on 2026-12-26. NUM-048, NUM-049, API-015 and DEP-021 are unused.
