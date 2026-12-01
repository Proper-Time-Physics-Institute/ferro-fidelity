<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# API: public library API

Scope: properties every public crate API must have. Seeded only with the requirement the
workspace lint table enforces; API requirements for real crates arrive with them.

### API-001 — Safe, documented, panic-averse library code

```yaml
id: API-001
title: "unsafe is forbidden, public items are documented, and library code does not unwrap"
status: draft
criticality: high
verification: test
statement: >-
  The workspace SHALL forbid unsafe code (`unsafe_code = "forbid"`), deny
  missing documentation (`missing_docs = "deny"`) and deny `unwrap` in
  library code (`clippy::unwrap_used = "deny"`), and every crate SHALL
  inherit the workspace lint table (`[lints] workspace = true`). Tests may
  unwrap (clippy.toml).
acceptance: >-
  tools/tests/test_repo_meta.py checks the three lint levels and that every
  crate under crates/ has `[lints] workspace = true`; clippy -D warnings
  (STD-002) then enforces them.
source: >-
  FerroAstro AGENTS.md rule 5, docs/standards/rust.md, API-002.
parent: null
related: [STD-002, NUM-001]
notes: >-
  The test checks the configuration, not that the lints bite; FerroAstro's
  compile-fail lint canary (tools/lint_canary.py) is not carried over yet.
```
