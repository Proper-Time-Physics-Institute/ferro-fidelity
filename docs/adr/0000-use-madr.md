---
status: proposed
date: 2026-11-30
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Use MADR for decisions

## Context and Problem Statement
A foundation shared by several consumers, built partly by agents, needs decisions that humans and
agents can find, parse and trust. FerroAstro solved this with MADR (its ADR-0000, at commit
2dafac1), and this repository copies that choice.

## Decision Outcome
Chosen: MADR 4.0.0 Markdown records in `docs/adr/`, named `NNNN-title-with-dashes.md`, each with
YAML front matter carrying `status` and `date`, and a **Confirmation** section naming the CI check
or test that enforces it (or saying that review does). Statuses: `proposed`, `accepted`,
`deprecated`, or a note "superseded by NNNN". The maintainer accepts an ADR by merging it with
`status: accepted`; every ADR in the initial skeleton is `proposed`.

### Consequences
* Good: plain text, diffable, readable by agents; same format as FerroAstro, so ADRs can be
  cross-referenced and imported.
* Bad: the template is only partly checked (front matter, Confirmation heading, index).

### Confirmation
`tools/tests/test_repo_meta.py::test_adrs_are_madr_with_status_and_confirmation_and_indexed`
(ORG-011) checks each ADR's front-matter status, its Confirmation heading and its row in
`docs/adr/README.md`.
