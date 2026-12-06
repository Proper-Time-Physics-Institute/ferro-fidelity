<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Move plan: `ferroastro-real` → `ferro-fidelity-real`

**Status: done in ferro-fidelity at merge `596876b06686b03d388d902500e8d00fbab66f35` (branch `feat/import-ferroastro-real`,
not yet merged to `main`); FerroAstro side pending.** The move needs a PR here, a PR in FerroAstro with
its own ADR, and the maintainer's approvals in both repositories. Facts below are from FerroAstro
`origin/main` at commit `2dafac1931f6c7c4366ba2ed642ea177331eefd9` (2026-11-30). Sources: the
design review (revision 2, 2026-11-23, which accepted the five conditions below), ADR-0002,
ADR-0006.

## Import record (2026-11-30)

* Source: FerroAstro `2dafac1931f6c7c4366ba2ed642ea177331eefd9`, filtered with `git filter-repo`
  (`--path crates/ferroastro-real/ --path tests/vectors/real-backends.toml --path-rename
  crates/ferroastro-real/:crates/ferro-fidelity-real/`). The imported range holds the six commits
  listed below plus one FerroAstro pull-request merge commit that filter-repo keeps because both
  of its parents survive the filter.
* Maintainer decisions of 2026-11-30 that amend the commands below: author, committer and
  `Signed-off-by` identities of the imported commits are rewritten to the project maintainer
  identity (`--name-callback`, `--email-callback`, `--message-callback`); `#32` references in their
  messages become `FerroAstro#32`; `Co-Authored-By` trailers and all other message text are kept.
  The merge commit is made under the same identity with a DCO sign-off; it is not GPG-signed.
* Re-count at the imported commit: unchanged (DEP-007 2 tests, DEP-012 8, NUM-006 9). New IDs here:
  DEP-012 → NUM-002, NUM-006 (arithmetic part) → NUM-003, DEP-007 (f128 clause) → DEP-007.

## What moves

| FerroAstro path | Destination | Notes |
|---|---|---|
| `crates/ferroastro-real/` (`build.rs`, `Cargo.toml`, `src/{lib,f64_impl,f64_math,dd,dd_math,eft,compensated,f128_impl}.rs`, `tests/{dep012_ulp_bounds,num006_backends}.rs`, `tests/common/mod.rs`) | `crates/ferro-fidelity-real/` | The crate has no workspace dependencies; its tests read their vector file directly (to avoid a dev-dependency cycle through `ferroastro-vectors`), so it moves cleanly. |
| `tests/vectors/real-backends.toml` | `tests/vectors/real-backends.toml` | The `REAL-*` vectors. Their `requirement` lists change to this repository's IDs; values and tolerances do not change, so no `golden-change` finding arises. |

Dev-dependencies `astro-float` (MIT; the arbitrary-precision reference, and the seed of the oracle),
`proptest` and `toml` come with it and must pass this repository's `cargo deny check`.

History of these paths on `main`: five commits touch the crate (`c84ed97`, `37808e5`, `3466ef6`,
`c5fd5a0`, `746a394`) and four touch the vector file (`c84ed97`, `37808e5`, `c5fd5a0`, `4fa7936`).
None of them is signed (`%G?` = `N`).

## The five conditions (all required before the import PR merges)

1. **Requirement trace.** The crate's own tests cite FerroAstro requirements. Counted at
   2dafac1 by `Verifies:` lines inside `crates/ferroastro-real`: **DEP-007** 2 tests, **DEP-012**
   8 tests, **NUM-006** 9 tests (3 unit tests in `src/` and 6 in `tests/`). Re-count at the commit
   actually imported. Decision per requirement (design review, revision 2):
   * **DEP-012** (extended precision validated against an arbitrary-precision oracle, ulp bounds)
     **moves**: a new NUM requirement here takes its statement and acceptance, and the moved tests
     cite it. FerroAstro keeps DEP-012 with a cross-reference and a thin test that the pinned
     commit still meets it.
   * **NUM-006** (arithmetic generic over a `Real` trait): **the arithmetic part moves** (a NUM
     requirement here, cited by the moved `src/` unit tests and backend tests). The FerroAstro
     part (its benchmark band, `NUM006-F64-BENCH-RATIO`, and the tests in other FerroAstro crates
     that cite NUM-006) stays.
   * **DEP-007** (core components generic over `Real`, including the f128 feature): stays in
     FerroAstro, where some 30 tests in other crates still cite it. The two moved tests
     (`f128_backend_agrees_with_double_double`, `generic_kepler_solve_converges_in_each_backend`)
     cite a new requirement here; FerroAstro's DEP-007 keeps its other citations.
   `trace.py --check` must pass in both repositories after the move.
2. **Gates first.** Before the import, this repository must already run every gate the crate has
   in FerroAstro. Present in this skeleton: no_std + libm wasm32 build, MSRV 1.85, cargo-deny,
   REUSE, the ratchet and its test count. **Missing: the f128 nightly job**, left as a commented
   template in `.github/workflows/ci.yml` because there is no f128 code to test yet. It is enabled
   in the import PR itself, with `--no-tests=fail`, so the PR fails if the f128 test is compiled
   out.
3. **FerroAstro ratchet approval.** Removing the crate's tests lowers FerroAstro's executed nextest
   count and deletes `#[test]` functions under `crates/`, so FerroAstro's `ratchet` and
   `ratchet (test count)` checks report approval findings. They pass only with the approval of a
   FerroAstro maintainer on the PR head. That approval must come from an account other than the
   PR author's (the separate PR-author account the founder chose on 2026-11-23), or, if the
   maintainer decides otherwise, a recorded per-PR bypass.
4. **Shim life by milestone (decided).** FerroAstro keeps `crates/ferroastro-real` as a shim: a
   pure `pub use ferro_fidelity_real::*;` with no code of its own (ADR-0006). It is **removed when
   FerroAstro's milestone M3 exits** (maintainer decision of 2026-11-30); never "one release" (FerroAstro is at 0.0.0 and has
   never released).
5. **History and signatures.** `git filter-repo` keeps authorship, dates and `Signed-off-by`
   trailers but rewrites every SHA, so commit signatures, where any exist, no longer verify. Import
   the filtered history as **one signed merge commit** on top of this repository's `main`, and do
   not require `signed-commits` on the imported range (its commits are listed in
   `.github/signing/delegations.toml` `grandfathered` if the check is in `enforce` mode by then).

## Commands (to run in the import PR, not now)

```sh
# 1. Fresh clone of FerroAstro; filter-repo must run on a clone, never on a working repository.
git clone --no-local https://github.com/Proper-Time-Physics-Institute/FerroAstro.git /tmp/fa-real
cd /tmp/fa-real
git checkout --detach <FerroAstro commit agreed for the move>

# 2. Keep only the crate and its vector file, and rename the crate directory.
git filter-repo \
  --path crates/ferroastro-real/ \
  --path tests/vectors/real-backends.toml \
  --path-rename crates/ferroastro-real/:crates/ferro-fidelity-real/ \
  --refs HEAD --force

# 3. Merge the unrelated filtered history into a branch of ferro-fidelity as ONE signed merge.
cd /path/to/ferro-fidelity
git switch -c feat/import-real
git fetch /tmp/fa-real HEAD:refs/heads/fa-real-filtered
git merge --allow-unrelated-histories --no-ff -S --signoff \
  -m "feat(real): import ferroastro-real from FerroAstro <sha> with history" fa-real-filtered

# 4. Follow-up commits in the same PR (normal, signed, signed-off):
#    - rename the package to ferro-fidelity-real and its lib to ferro_fidelity_real;
#      workspace dependencies astro-float, proptest, toml added to the root Cargo.toml;
#    - rename generic_kepler_solve_converges_in_each_backend (Kepler solvers are out of scope,
#      ADR-0001) to a neutral name, e.g. generic_newton_iteration_converges_in_each_backend;
#    - the root Cargo.toml here already has the workspace `authors`, `repository`, `license`
#      and `rust-version` keys the moved Cargo.toml inherits; check none is missing;
#    - new NUM requirements here (condition 1), re-cited tests, vectors' requirement lists;
#    - enable the f128 job; add ferro-fidelity-real to both wasm32 build commands;
#    - remove crates/ferro-fidelity-gate, retire or re-cite TST-005, drop the gate from
#      tools/check_layers.py LAYERS;
#    - NOTICE/REUSE: files keep their SPDX headers (same copyright holder, same licence).
```

`git-filter-repo` is MIT-licensed. Check the result with `git log --stat` (only the two paths, with
the five and four commits listed above) before merging.

## FerroAstro side: one ADR (outline)

**Title:** "`Real` scalar moves to ferro-fidelity". **Amends** FerroAstro ADR-0002.

* **Decision.** `ferroastro-real` is replaced by `ferro-fidelity-real` from
  `Proper-Time-Physics-Institute/ferro-fidelity`. FerroAstro keeps a shim crate (pure `pub use`)
  until its milestone M3 exits (maintainer decision of 2026-11-30), then removes it and depends on `ferro-fidelity-real`
  directly.
* **Pinning rule.** Until ferro-fidelity 0.1.0, FerroAstro depends on a full git commit SHA
  (`git = "https://github.com/Proper-Time-Physics-Institute/ferro-fidelity", rev = "<sha>"`);
  bumping the SHA is a normal PR with the full FerroAstro CI. After 0.1.0, a caret requirement on
  the published crate, with breaking changes announced by a ferro-fidelity ADR (ADR-0006 here).
  `deny.toml` in FerroAstro must allow that git source (`[sources] allow-git`), which is itself a
  meta-surface change.
* **Reproducibility.** FerroAstro's bit-for-bit guarantee (`docs/validation/float-reproducibility.md`)
  now depends on the pinned ferro-fidelity commit; the document says so and names the SHA.
* **Requirements.** DEP-012 and the arithmetic part of NUM-006 point to ferro-fidelity's
  requirements, with a thin FerroAstro test that the pinned commit still meets them; DEP-007 and
  the rest of NUM-006 stay.
* **Ratchet.** The PR's test-count drop and deleted tests are approval findings (condition 3).
* **Confirmation.** FerroAstro CI green with the shim; the thin pinned-commit tests; `trace.py
  --check` in both repositories.

## What stays in FerroAstro

Everything outside the two paths above, in particular: the tests in other FerroAstro crates that
exercise `Real` in double-double or f128 (they keep citing DEP-007 and NUM-006); the NUM-006
benchmark band; `docs/validation/float-reproducibility.md`; the solvers package E (jets and the
Taylor integrator), the Kepler solvers (`ferroastro-analytic`) and the Park-2017 estimator
(`ferroastro-precession`). Later moves of generic code (root finding, least squares, the radix-2
FFT) follow the same pattern, each with its own plan.
