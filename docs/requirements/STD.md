<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# STD: engineering standards

Scope: formatting, lints, documentation, Python tooling, commit titles and GitHub Actions hygiene
(docs/standards/). Seeded with the requirements that CI gates verify.

### STD-001 — rustfmt

```yaml
id: STD-001
title: "Rust code is formatted with the committed rustfmt.toml"
status: draft
criticality: low
verification: test
statement: >-
  All Rust code SHALL be formatted by `cargo fmt` with the committed
  rustfmt.toml, which uses stable options only.
acceptance: >-
  `cargo fmt --all --check` passes in the `rust` job.
source: >-
  FerroAstro STD-001.
parent: null
related: []
notes: >-
  Gate evidence.
verified_by_gate: "ci/rust/cargo fmt --all --check"
```

### STD-002 — clippy with warnings denied

```yaml
id: STD-002
title: "clippy passes with -D warnings and the workspace lint table"
status: draft
criticality: medium
verification: test
statement: >-
  Every crate SHALL inherit the workspace lint table, and `cargo clippy
  --workspace --all-targets --all-features -- -D warnings` SHALL pass.
acceptance: >-
  The `cargo clippy` step of the `rust` job passes.
source: >-
  FerroAstro STD-002/003.
parent: null
related: [API-001, NUM-001]
notes: >-
  Gate evidence. That each crate inherits the table is tested under API-001.
verified_by_gate: "ci/rust/cargo clippy"
```

### STD-003 — rustdoc with warnings denied

```yaml
id: STD-003
title: "Documentation builds with -D warnings"
status: draft
criticality: low
verification: test
statement: >-
  `cargo doc --no-deps --workspace` SHALL build with RUSTDOCFLAGS="-D
  warnings", and doctests SHALL pass.
acceptance: >-
  The `cargo doc` and `cargo nextest + doctests` steps of the `rust` job pass.
source: >-
  FerroAstro STD-004.
parent: null
related: [API-001]
notes: >-
  Gate evidence.
verified_by_gate: "ci/rust/cargo doc"
```

### STD-004 — Python tooling standards

```yaml
id: STD-004
title: "Python under tools/ is ruff-clean, mypy-strict and tested"
status: draft
criticality: medium
verification: test
statement: >-
  Python under tools/ SHALL be a uv project with a committed uv.lock, pass
  `ruff check`, `ruff format --check` and `mypy` in strict mode, and pass
  pytest.
acceptance: >-
  The `python` job of .github/workflows/ci.yml passes.
source: >-
  FerroAstro STD-009.
parent: null
related: [DEP-006]
notes: >-
  Gate evidence.
verified_by_gate: "ci/python"
```

### STD-005 — Conventional Commits PR titles

```yaml
id: STD-005
title: "PR titles follow Conventional Commits 1.0.0"
status: draft
criticality: low
verification: test
statement: >-
  The title of every pull request SHALL be a Conventional Commits 1.0.0
  header, because the squash-merge title becomes the commit on main.
acceptance: >-
  The `title` job of .github/workflows/pr-title.yml fails a PR whose title
  does not match.
source: >-
  FerroAstro STD-011 (title part).
parent: null
related: [ORG-002]
notes: >-
  Gate evidence. Commit messages inside a PR are not linted.
verified_by_gate: "pr-title/title"
```

### STD-006 — GitHub Actions hygiene and GitHub-hosted runners

```yaml
id: STD-006
title: "Workflows pin actions by SHA, avoid pull_request_target and run on GitHub-hosted runners only"
status: draft
criticality: high
verification: test
statement: >-
  Every workflow SHALL declare a top-level permissions block, SHALL NOT use
  pull_request_target, SHALL pin every third-party action to a full commit
  SHA, and every job SHALL run on a GitHub-hosted runner: runs-on SHALL be
  one literal ubuntu-*, macos-* or windows-* label (no list, group,
  expression or self-hosted label), and no workflow SHALL read the
  organisation runner variable (vars.CI_RUNNER). The repository's own jobs
  use ubuntu-24.04.
acceptance: >-
  tools/lint_workflows.py (run by `trace.py --check` and by
  tools/tests/test_repo_meta.py) reports no finding on .github/workflows/,
  and test_repo_meta.py checks that every job's runs-on is ubuntu-24.04 or
  ubuntu-latest; tools/tests/test_lints.py shows each violation is caught.
source: >-
  FerroAstro STD-012; founder decision that the organisation's self-hosted
  runners never serve public repositories.
parent: null
related: [ORG-008]
notes: >-
  Not in the gate-evidence scope (it is test-verified).
```
