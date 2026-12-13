---
status: proposed
date: 2026-11-30
decision-makers: PTPI founder (one-off contribution statement, no CLA); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Clean-room rule and consumer-contribution rule

## Context and Problem Statement
Two different risks need two different rules.

1. **Licence contamination.** FerroAstro's AGENTS.md rule 7 forbids reading REBOUND, REBOUNDx,
   ASSIST or Swiftest source when implementing integrators or force models (its DEP-008), to keep
   GPL code out of an Apache-2.0 codebase. It is not about any consumer. A numerics foundation
   faces the same risk from a larger body of copyleft and non-free numerical code.
2. **Provenance and disclosure.** A consumer organisation (DSS) will contribute generic
   mathematics. A shared owner does not make that organisation and PTPI one legal entity: a
   contribution under Apache-2.0 carries the copyright and patent grant of whoever owns the code.
   And a public repository must not reveal a consumer's products, customers or performance figures.

The first draft of the design mixed the two; the design review (revision 2, 2026-11-23)
separated them.

## Decision Outcome
**Rule 7, widened (clean room).** Do not read GPL, LGPL or non-free numerical source when
implementing anything here: for example GSL, Numerical Recipes, GPL or LGPL libm, FFT or
multiprecision code. Work from papers and permissively licensed references (MIT, BSD,
Apache-2.0), and name them in the PR. Running a copyleft tool as an external oracle that produces
files is not reading its source, but its output must still carry provenance (ADR-0003).

**Rule 11, contributions from a consumer organisation.** A contribution from an organisation that
consumes this repository:
* is **generic mathematics** only;
* is **written fresh** for this repository, never copied from a file that holds product context;
* **names no consumer product, component, customer or performance figure** anywhere: code, tests, docs,
  commit messages, issues. The organisation keeps its list of banned terms private (a public lint
  would publish it); the contributor runs a pre-post checklist before every push or post;
* carries a **DCO sign-off by a person authorised to contribute for that organisation**;
* is preceded by a **one-off contribution statement** signed by the organisation and kept on file
  under `docs/governance/` (template: `docs/governance/CONTRIBUTION-STATEMENT-TEMPLATE.md`).
  There is **no CLA** (founder ruling, 2026-11-23); FerroAstro's ADR-0005 "DCO now, CLA later"
  stance is not adopted here for consumer organisations;
* is **reviewed like any other contribution**.

*Amended 2026-12-12 (founder decision).* An organisation under **common ownership** with the
Institute (both owned by its founder) needs **no contribution statement** while that common
ownership lasts. The two remain separate legal entities (Context above); the statement is waived
because both are owned by the same person, who decides that a statement between them is
unnecessary. Its commits carry the repository's **maintainer identity and DCO sign-off**
(`ferro-fidelity maintainer <f2538c750eac43fb@users.noreply.github.com>`), which the founder
authorises for that purpose and certifies; no separate account is created. Every other bullet above still
applies unchanged: generic mathematics only, written fresh, no product, component, customer or
performance figure anywhere, the contributor's private pre-post checklist before every push or post,
and review like any other contribution. Such PRs are opened as the Institute's ptpi-builder GitHub App
like every agent PR and are refereed and approved by a session that did not author them. If the
common ownership ends, the statement requirement applies again before the next contribution;
contributions merged under the exception stay as merged, granted by the common owner at the time.
The template stays for any other organisation.

Requirements from consumers are issues labelled `consumer:ferroastro` or `consumer:dss`, in
mathematical terms only.

### Consequences
* Good: the Apache-2.0 grant of an organisational contribution is documented once, in the
  repository, without a CLA process.
* Good: the clean-room rule covers the numerical literature that matters here.
* Bad: neither rule can be checked by CI; both rest on contributors' honesty and on review.

### Confirmation
Partly automated: `tools/tests/test_repo_meta.py` (ORG-009) checks that AGENTS.md carries rule 7
with its named sources and rule 11, and that the contribution-statement template exists and names
no organisation. `cargo deny check` bans the copyleft numerical crates by name (DEP-002). The
clean-room and disclosure conditions themselves are confirmed by review only.
