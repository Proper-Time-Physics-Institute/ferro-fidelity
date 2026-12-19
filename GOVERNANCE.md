<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Governance

## Roles

- **Founder.** The PTPI founder owns the repository through the Proper-Time-Physics-Institute
  organisation, sets its scope and can overrule any decision.
- **Maintainer.** The founder's designated maintainer decides what merges, accepts ADRs (by merging
  them as `accepted`), moves requirement statuses, applies the `golden-change` label and clears
  holds. Since 2026-12-18 the label is applied by the founder, or by the reviewer App under the
  rule in "Residual risk" below. The maintainer is identified by GitHub account, not by a session
  or terminal name. The maintainer accounts are listed in
  [.github/governance/maintainers.txt](.github/governance/maintainers.txt) and
  [.github/CODEOWNERS](.github/CODEOWNERS); today that is `@temoTxt` alone. A pytest check
  keeps the two files in step (ORG-008).
- **Contributors**, including consumer organisations (AGENTS.md rule 11) and AI agents operated by
  a person who signs off their commits.

## How decisions are made

- **Scope.** A new crate, a new layer, or (after 0.1.0) a breaking change needs a MADR ADR in
  [docs/adr/](docs/adr/) ([ADR-0001](docs/adr/0001-charter-scope-and-layering.md),
  [ADR-0006](docs/adr/0006-versioning-pinning-and-deprecation-shims.md)). The maintainer
  decides; the founder can overrule.
- **Requirements** arrive as issues labelled `consumer:ferroastro` or `consumer:dss`, in
  mathematical terms only. L1 and L2 grow only on filed requirements, and no crate is added
  without a requirement and a pre-registered vector file.
- **Merges** are evidence-gated ([ADR-0005](docs/adr/0005-evidence-gated-merges-and-ratchet.md)):
  a PR merges when every required check passes. A maintainer's approval is needed when the PR
  touches the meta surface in `.github/CODEOWNERS` or the `ratchet` check flags it.

## What is enforced today, and what is intended

The repository has not been published yet. Nothing below is enforced by GitHub until the
maintainer applies the settings after the repository is created.

| Control | In the repository now | Intended setting (not yet applied) |
|---|---|---|
| CI checks (`rust`, `msrv`, `wasm32`, `python`, `reuse lint`, `dco`, `pr-title`, `hold`, `ratchet`, `ratchet (test count)`, `signed-commits`) | Workflows exist under `.github/workflows/` | Required status checks on `main`, pinned by a ruleset |
| Code Owner review | `.github/CODEOWNERS` lists the meta surface, owner `@temoTxt` | **"Require review from Code Owners" ON from day one**, as soon as a separate PR-author account exists; 0 approvals required otherwise; dismiss stale approvals on push |
| PR authorship | — | PRs are opened by a separate PR-author account (not a maintainer account), so that Code Owner review and the maintainer-only checks mean something; agents never run under a maintainer account |
| Signed commits | `signed-commits` runs in `report` mode (warnings only); no key registered | Switch `.github/signing/delegations.toml` to `enforce` once contributors' keys are registered |
| Actions token | Every workflow declares read-only `permissions:` | Default `GITHUB_TOKEN` permission set to read; Actions may not create or approve PRs |
| Runners | Every job uses `runs-on: ubuntu-24.04`; `tools/lint_workflows.py` accepts only literal `ubuntu-*`/`macos-*`/`windows-*` labels | The organisation's self-hosted runner groups are not made available to this public repository |
| Labels | `.github/labels.yml` | Created by hand, including `hold`, `golden-change`, `consumer:ferroastro`, `consumer:dss` |

FerroAstro started without the separate author account and Code Owner review, which left gates
that the author could not satisfy; this repository intends to start with both.

## Residual risk

Every maintainer-only rule identifies people by GitHub login. If an agent runs under the
maintainer's account, it can approve, label and clear holds as the maintainer, and none of the
checks bind it.

*Update 2026-12-08 (owner decision).* Two GitHub Apps of the organisation now carry the agent
roles. **ptpi-builder** opens agents' PRs, so a PR's author is never a maintainer login.
**ptpi-reviewer** posts referee reports and approves. It is listed in
[maintainers.txt](.github/governance/maintainers.txt) as `ptpi-reviewer[bot]`, so its approval of
the current head counts for the ratchet's `approval` findings. The rule it follows is a working
rule, not a permission boundary:
- it approves only from a session that did not author the PR;
- its approval text cites a separate-context referee verdict at the same head SHA;
- it never applies or removes the `hold` label. Because it is listed as a maintainer,
  `tools/governance.py` would count such a label event as a maintainer's, and the App's
  `pull_requests: write` permission is enough to label. Holds stay with the human maintainer.
- it may apply `golden-change`, under the rule below (founder decision, 2026-12-18; before that
  date golden changes also stayed with the human maintainer).

*Update 2026-12-18 (founder decision).* **Who applies `golden-change`.** The founder may apply it
at any time. The ptpi-reviewer App may apply it to a PR only when all of these hold:
1. the session applying it did not author the PR, and the PR was not opened from that session;
2. the App's approving review is on the PR's current head SHA and meets the approval rule above
   (it cites a separate-context referee verdict at that SHA);
3. that review names the reviewing session and the session that authored the PR, and has a
   section headed "Golden change verified" which names each changed value or pin and states, for
   each, what was re-derived independently: unchanged values byte-identical, new or changed values
   regenerated or recomputed by the reviewer, the new evidence present in the same PR, and no
   tolerance widened without a stated reason (TST-003, TST-004);
4. the label event comes after that review's `submitted_at`.

**Head binding (enforced).** `tools/governance.py` counts `golden-change` only when its last
`labeled` event, by a listed maintainer login, comes after the PR's current head arrived (the
earliest check suite GitHub created for the head SHA on the PR's head branch). With no such suite
the label does not count (fail closed). Any later push, including a merge of `main`, makes the
label stale, and it must be applied again: by the founder, or by the App after a new review that
satisfies 2 to 4. This binds the founder's labels too. Known gaps: a force-push of the head branch
back to an older commit that already had suites on that branch restores that commit's earlier
arrival time, so a label applied after it counts again (the repository's rules never force-push);
and suites are matched on the head branch name only, not on the head repository, so for a PR from
a fork the name is the fork's branch name. A fork's author cannot set a suite's `created_at`, so
this matching normally makes the arrival time later, not earlier; the contrived exception is an
older commit that already had suites on a same-named branch of this repository, reused as the
fork PR's head, whose earlier suites then count. `tools/tests/test_governance.py` drives
`cmd_flags` end to end for the fail-closed and head-bound cases (TST-003).

The authoring session never applies the label. Removing a wrongly applied label, by the founder or
the App, is always allowed. `hold` stays human-only. Items 1 to 4 are working rules: the checker
does not read review text or know which session holds the shared key, so they depend on the
reviewer session following them, as with approvals. Item 3 makes them auditable after the fact
through the PR's label events and the cited review.

The residual risk becomes this: any session holding the reviewer key can approve. The key is
readable by two local accounts, so the rule depends on those sessions following it. Every
approval names its verdict and SHA, which makes it auditable after the fact.
