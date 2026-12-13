<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Contributing to ferro-fidelity

Thank you for helping build an open numerics foundation whose error bounds can be checked.
Adapted from FerroAstro's CONTRIBUTING.md at commit 2dafac1.

## Sign-off (DCO)
Every commit must carry a [Developer Certificate of Origin](https://developercertificate.org/)
sign-off:
```
Signed-off-by: Your Name <you@example.org>
```
Use `git commit -s`. CI's `dco` job fails a PR with a commit that lacks it (ORG-002). For commits
written by AI agents, the person operating the agent signs off and is responsible for the
contribution. There is no CLA. Commit signing with a key registered in `.github/signing/` is
checked by the `signed-commits` job, which runs in report mode for now: it warns and does not
fail (ORG-005, ADR-0005).

## Contributions from a consumer organisation
If you contribute on behalf of an organisation that consumes this repository, AGENTS.md rule 11
applies in full (ADR-0004): generic mathematics only, written fresh for this repository, naming no
consumer product, component, customer or performance figure anywhere, signed off by a person authorised to
contribute for the organisation. Before the organisation's first contribution, a signed copy of
[docs/governance/CONTRIBUTION-STATEMENT-TEMPLATE.md](docs/governance/CONTRIBUTION-STATEMENT-TEMPLATE.md)
is added under `docs/governance/` by a maintainer-reviewed PR. An organisation under common
ownership with the Institute needs no statement while the common ownership lasts, and signs off with
the maintainer identity, certified by the founder (ADR-0004, amended 2026-12-12). Requirements are filed as issues in
mathematical terms only; a maintainer labels them `consumer:ferroastro` or `consumer:dss`.

## Before you open a PR
- Run every command in [AGENTS.md](AGENTS.md#commands-all-must-pass-before-a-pr).
- Cite the requirement(s) your change verifies (`Verifies: <ID>`), and add or update requirement
  YAML if needed.
- Expected values come from `tests/vectors/*.toml` with full provenance, committed before the code
  that meets them (ADR-0003).
- A new crate or layer, and any significant design choice, gets an ADR in `docs/adr/`.
- PR titles follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
  (`feat:`, `fix:`, `docs:` …); the `pr-title` check enforces it (STD-005).

## Clean-room policy
Implement from papers and permissively licensed references. Do not read GPL, LGPL or non-free
numerical source (GSL, Numerical Recipes, GPL or LGPL libm, FFT or multiprecision code) for
implementation work (AGENTS.md rule 7, ADR-0004). Name your references in the PR.

## Licensing
Contributions are licensed under Apache-2.0. New files need SPDX headers (`reuse lint`).
