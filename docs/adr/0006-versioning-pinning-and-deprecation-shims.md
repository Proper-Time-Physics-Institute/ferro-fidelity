---
status: proposed
date: 2026-11-30
decision-makers: ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Versioning, pinning and the deprecation-shim policy

## Context and Problem Statement
Consumers need reproducible builds: FerroAstro guarantees bit-for-bit results for its kernels, and
that guarantee will depend on this repository's code. The first draft of the move plan proposed a
compatibility shim "for one release", but neither repository has released anything (both are at
0.0.0), so "one release" has no meaning.

## Decision Outcome
* **Before 0.1.0**: every crate is version 0.0.0 and unpublished. Consumers depend on a **git
  commit** (`git = "...", rev = "<full SHA>"`), never a branch or tag, and record the SHA in their
  own lockfile. A consumer's reproducibility claims hold for the pinned commit only.
* **From 0.1.0**: crates are published on crates.io and follow semver. A **breaking change needs
  an ADR**, naming the affected consumers and the migration. Raising the MSRV is a minor-version
  change.
* **Deprecation shims.** When code moves (into this repository, or between crates here), the old
  location may keep a shim. A shim is a pure `pub use` re-export with no code of its own. Its life
  is defined by **a calendar date or a named consumer milestone**, written in the shim's documentation and in the ADR that creates it,
  never by "one release" or another release count. First application: the `ferroastro-real` shim
  in FerroAstro is removed when FerroAstro's milestone M3 exits (maintainer decision of
  2026-11-30; docs/governance/MOVE-PLAN-ferroastro-real.md).

### Consequences
* Good: consumers can always reproduce a past build; shim removal has an unambiguous trigger.
* Bad: before 0.1.0, consumers must bump a SHA by hand to get fixes.

### Confirmation
Review: ADRs that create a shim must state its end date or milestone. No tool checks shim
lifetimes or consumer pins today; when crates are published, a semver check (e.g.
cargo-semver-checks) is to be added by its own ADR.
