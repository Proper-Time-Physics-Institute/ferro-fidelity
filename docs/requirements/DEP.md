<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DEP: dependencies, portability and layering

Scope: what the workspace may depend on, where it must build, and how its crates may depend on
each other. Seeded with the requirements that CI gates verify.

### DEP-001 — FOSS-only, permissive dependencies

```yaml
id: DEP-001
title: "cargo-deny admits only permissive FOSS licences and known sources"
status: draft
criticality: high
verification: test
statement: >-
  Every Rust dependency SHALL carry a licence on the deny.toml allow list
  (permissive FOSS only; no MPL exception), come from crates.io, and have no
  yanked version or unhandled advisory; GPL, LGPL and AGPL crates SHALL NOT
  be added.
acceptance: >-
  `cargo deny check` passes in the `rust` job.
source: >-
  FerroAstro DEP-001..003 and deny.toml at commit 2dafac1.
parent: null
related: [DEP-002, ORG-001]
notes: >-
  Gate evidence, unpinned until a ruleset makes the `rust` job required.
verified_by_gate: "ci/rust/cargo deny check"
```

### DEP-002 — Native and copyleft numerical libraries are banned

```yaml
id: DEP-002
title: "deny.toml bans native-library and copyleft numerical crates"
status: draft
criticality: high
verification: test
statement: >-
  deny.toml SHALL ban, by crate name, the native BLAS/LAPACK/SuiteSparse/
  SUNDIALS/MKL/Accelerate backends and the GPL/LGPL numerical bindings (GSL,
  FFTW, GMP, MPFR, rug), and SHALL ban by feature name the features of
  permissive crates that enable native solvers; none of them SHALL be in
  Cargo.lock.
acceptance: >-
  tools/tests/test_repo_meta.py checks the bans and the lockfile; `cargo deny
  check` enforces them on every dependency change.
source: >-
  FerroAstro DEP-016; AGENTS.md rule 7.
parent: DEP-001
related: [DEP-003]
notes: >-
  A banned crate pulled in by any feature of any dependency fails the check.
```

### DEP-003 — no_std + libm and wasm32 builds for L0 and L1

```yaml
id: DEP-003
title: "Every L0 and L1 crate builds for wasm32, with std and as no_std with libm"
status: draft
criticality: high
verification: test
statement: >-
  Every crate in layers L0 and L1 SHALL build for wasm32-unknown-unknown
  with its default features, and as no_std with `--no-default-features
  --features libm`, using no C or Fortran toolchain.
acceptance: >-
  The `wasm32` job of .github/workflows/ci.yml passes, and lists every L0
  and L1 crate in both build commands.
source: >-
  FerroAstro DEP-006 and the wasm32 job at commit 2dafac1.
parent: null
related: [DEP-005]
notes: >-
  Gate evidence. The job lists ferro-fidelity-real, the only L0/L1 crate
  today; that a new L0/L1 crate is added to the job is checked by review
  (ci.yml is on the meta surface). Since ROADMAP sub-step 4.6 the job also
  builds ferro-fidelity-special (L1), and
  tools/tests/test_repo_meta.py::
  test_wasm32_job_builds_every_l0_and_l1_crate_in_both_feature_sets checks
  that every present L0/L1 crate is in both commands.
verified_by_gate: "ci/wasm32"
```

### DEP-004 — MSRV 1.85

```yaml
id: DEP-004
title: "The workspace builds and tests on its declared rust-version (1.85)"
status: draft
criticality: medium
verification: test
statement: >-
  The workspace SHALL declare rust-version 1.85 (edition 2024) and SHALL
  build and pass its tests on that toolchain; the MSRV SHALL NOT exceed the
  pinned development toolchain minus two minor versions.
acceptance: >-
  The `msrv` job runs `cargo +1.85.0 nextest run --workspace` and passes.
source: >-
  FerroAstro STD-005 and ADR-0006.
parent: null
related: [ORG-011]
notes: >-
  Gate evidence. Raising the MSRV is a minor-version change after 0.1.0
  (ADR-0006).
verified_by_gate: "ci/msrv"
```

### DEP-005 — Layering

```yaml
id: DEP-005
title: "Crates depend only on the same or lower layers, without cycles"
status: draft
criticality: high
verification: test
statement: >-
  Every workspace crate SHALL have a layer in tools/check_layers.py (L0
  arithmetic, L1 functions, L2 algorithms, L3 tooling). A normal, build or
  dev dependency SHALL point to the same or a lower layer, never upward;
  dev-dependencies may also use the test-support crate; the dependency graph
  SHALL have no cycle, within a layer or across layers.
acceptance: >-
  `tools/check_layers.py` (also run by `trace.py --check`) reports no
  finding; tools/tests/test_check_layers.py shows that a same-layer edge
  passes and that upward, cyclic (including same-layer cycles) and unplaced
  cases fail.
source: >-
  ADR-0001; FerroAstro tools/check_layers.py.
parent: null
related: [ORG-011, DEP-003]
notes: >-
  Same-layer dependencies are allowed (maintainer decision of 2026-11-30), e.g. quadrature
  using a root finder within L2; cycles are not.
```

### DEP-006 — No copyleft Python in the tools environment

```yaml
id: DEP-006
title: "The locked tools/ environment contains no GPL, LGPL or AGPL distribution"
status: draft
criticality: high
verification: test
statement: >-
  No distribution in the environment that `uv sync --locked` builds for
  tools/ SHALL declare a GPL, LGPL or AGPL licence. Command-line tools with
  such licences (reuse) are installed outside it.
acceptance: >-
  `tools/license_guard.py` passes in the `python` job;
  tools/tests/test_license_guard.py shows that copyleft metadata is caught.
source: >-
  FerroAstro LIC-001 and tools/license_guard.py.
parent: DEP-001
related: [STD-004]
notes: >-
  There are no exemptions.
```

### DEP-007 — The f128 backend is nightly-only and behind a non-default feature

```yaml
id: DEP-007
title: "f128 backend behind a non-default, nightly-only feature; stable builds unaffected"
status: draft
criticality: high
verification: test
statement: >-
  The binary128 backend of ferro-fidelity-real SHALL sit behind the
  non-default `f128` feature and SHALL compile only on a nightly compiler;
  on a stable compiler the feature SHALL compile to nothing, so that the
  default feature set and `--all-features` build on stable. The generic code
  SHALL run unchanged in each backend.
acceptance: >-
  `cargo clippy --workspace --all-targets --all-features -- -D warnings`
  passes on the pinned stable toolchain; the `f128` job of
  .github/workflows/ci.yml runs f128_backend_agrees_with_double_double on a
  pinned nightly with `--no-tests=fail` and passes;
  generic_newton_iteration_converges_in_each_backend passes in the `rust`
  and `msrv` jobs.
source: >-
  Derived from FerroAstro DEP-007 at commit 2dafac1 (the f128 clause and the
  two moved tests that cite it); moved with ferro-fidelity-real
  (docs/governance/MOVE-PLAN-ferroastro-real.md, condition 1).
parent: null
related: [NUM-003, DEP-003]
notes: >-
  FerroAstro keeps DEP-007 for its own components; only the two moved tests
  cite this requirement. The number matching FerroAstro's is a coincidence
  of "next free number" (requirements README). f128 math on wasm32 is not
  claimed; the f128 backend is native-only for now.
```

### DEP-008 — ferro-fidelity-special is an L1 crate on ferro-fidelity-real only

```yaml
id: DEP-008
title: "ferro-fidelity-special sits in L1, depends at run time only on ferro-fidelity-real, and is no_std with libm"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-special SHALL be placed in layer L1, SHALL have
  ferro-fidelity-real as its only workspace run-time dependency and no
  other run-time dependency besides `libm`, SHALL be no_std with the same
  `std` and `libm` features as ferro-fidelity-real, and SHALL build for
  wasm32-unknown-unknown in both feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present; a
  tools/tests/test_repo_meta.py check reads the crate's Cargo.toml and
  finds only ferro-fidelity-real and libm under [dependencies]; the wasm32
  job lists the crate in both build commands (DEP-003).
source: >-
  ADR-0008 (option A1); ADR-0001 (layers; the name is pre-placed in
  LAYERS).
  Consumer requirement, issue #3 (consumer:ferroastro).
parent: DEP-005
related: [DEP-003, NUM-007]
notes: >-
  Arbitrary-precision crates (astro-float) are dev-dependencies only. The
  crate landed with ROADMAP sub-step 4.6 with ferro-fidelity-real as its
  only dependency (no libm needed); the Cargo.toml check is
  tools/tests/test_repo_meta.py::
  test_special_crate_depends_only_on_real_and_libm_and_has_the_real_features.
```

### DEP-009 — ferro-fidelity-roots is an L2 crate on ferro-fidelity-real only

```yaml
id: DEP-009
title: "ferro-fidelity-roots sits in L2, depends at run time only on ferro-fidelity-real, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-roots SHALL be placed in layer L2, SHALL have
  ferro-fidelity-real as its only run-time dependency, SHALL be no_std
  without the alloc crate, with the same `std` and `libm` features as
  ferro-fidelity-real, and SHALL build for wasm32-unknown-unknown in both
  feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is pre-placed in LAYERS at layer 2); a tools/tests/test_repo_meta.py
  check reads the crate's Cargo.toml and finds only ferro-fidelity-real
  under [dependencies] and no `extern crate alloc` in its sources; the
  wasm32 job lists the crate in both build commands.
source: >-
  ADR-0009; ADR-0001 (layers; L2 may depend on L0, L1 and L2).
  Consumer requirement, issue #13 (consumer:ferroastro).
parent: DEP-005
related: [DEP-003, DEP-008, API-003]
notes: >-
  DEP-003 covers L0 and L1 only; this requirement extends the wasm32 and
  no_std rule to this L2 crate. ferro-fidelity-special is not a run-time
  dependency (the solvers need no special function); the test suite may
  use it, and astro-float or mpmath tables, as dev-dependencies or data.
  The crate landed with ROADMAP sub-step 5.2 with ferro-fidelity-real as
  its only dependency (dev-dependencies astro-float, proptest, toml); the
  check is tools/tests/test_repo_meta.py::
  test_roots_crate_is_l2_depends_only_on_real_has_no_alloc_and_builds_for_wasm32
  (the wasm32 job keeps its name, a required check, while building the
  crate in both feature sets).
```

### DEP-010 — ferro-fidelity-quad is an L2 crate on ferro-fidelity-real only

```yaml
id: DEP-010
title: "ferro-fidelity-quad sits in L2, depends at run time only on ferro-fidelity-real, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-quad SHALL be placed in layer L2, SHALL have
  ferro-fidelity-real as its only run-time dependency, SHALL be no_std
  without the alloc crate, with the same `std` and `libm` features as
  ferro-fidelity-real, and SHALL build for wasm32-unknown-unknown in both
  feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is pre-placed in LAYERS at layer 2); a tools/tests/test_repo_meta.py
  check reads the crate's Cargo.toml and finds only ferro-fidelity-real
  under [dependencies] and no `extern crate alloc` in its sources; the
  wasm32 job lists the crate in both build commands.
source: >-
  ADR-0010; ADR-0001 (layers; L2 may depend on L0, L1 and L2).
  Consumer requirement, issue #21 (consumer:ferroastro).
parent: DEP-005
related: [DEP-003, DEP-009, API-004]
notes: >-
  The same-layer dependency on ferro-fidelity-roots that ROADMAP step 6
  allows is not needed (turning points are the caller's). The test suite
  may use ferro-fidelity-special, astro-float or mpmath tables as
  dev-dependencies or data.
```

### DEP-011 — ferro-fidelity-lsq is an L2 crate on ferro-fidelity-real only

```yaml
id: DEP-011
title: "ferro-fidelity-lsq sits in L2, depends at run time only on ferro-fidelity-real, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-lsq SHALL be placed in layer L2, SHALL have
  ferro-fidelity-real as its only run-time dependency, SHALL be no_std
  without the alloc crate, with the same `std` and `libm` features as
  ferro-fidelity-real, and SHALL build for wasm32-unknown-unknown in both
  feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is pre-placed in LAYERS at layer 2); a tools/tests/test_repo_meta.py
  check reads the crate's Cargo.toml and finds only ferro-fidelity-real
  under [dependencies] and no `extern crate alloc` in its sources; the
  wasm32 job lists the crate in both build commands.
source: >-
  ADR-0011; ADR-0001 (layers; L2 may depend on L0, L1 and L2).
  Consumer requirement, issue #32 (consumer:ferroastro).
parent: DEP-005
related: [DEP-003, DEP-010, API-005]
notes: >-
  The test suite may use mpmath tables and a test-only counting Real
  backend as data and dev code.
```

### DEP-012 — ferro-fidelity-fixed is an L0 crate with no dependency

```yaml
id: DEP-012
title: "ferro-fidelity-fixed sits in L0, has no run-time dependency (in particular not ferro-fidelity-real), is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-fixed SHALL be placed in layer L0, SHALL have no
  run-time or build dependency, SHALL be no_std without the alloc crate,
  with `std` (default) and `libm` features of the same names as
  ferro-fidelity-real that change no result (and a test-only `exhaustive`
  feature that changes no library code), and SHALL build for
  wasm32-unknown-unknown in both feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is pre-placed in LAYERS at layer 0); a tools/tests/test_repo_meta.py
  check reads the crate's Cargo.toml and finds no [dependencies] and no
  build-dependencies, the features std and libm with default ["std"], no
  `extern crate alloc` or `std` in its sources and #![no_std] in lib.rs;
  the wasm32 job lists the crate in both build commands (DEP-003).
source: >-
  ADR-0007 (no dependency on ferro-fidelity-real); ADR-0001 (layers; the
  name is pre-placed in LAYERS); DEP-003.
parent: DEP-005
related: [DEP-003, API-006]
notes: >-
  The test suite uses proptest and toml as dev-dependencies only.
```

### DEP-013 — ferro-fidelity-dual is an L0 crate depending only on ferro-fidelity-real

```yaml
id: DEP-013
title: "ferro-fidelity-dual sits in L0, depends only on ferro-fidelity-real, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-dual SHALL be placed in layer L0, SHALL have
  ferro-fidelity-real as its only run-time dependency and no build
  dependency, SHALL be no_std without the alloc crate, with `std` (default)
  and `libm` features forwarded to ferro-fidelity-real that change no
  result, and SHALL build for wasm32-unknown-unknown in both feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is pre-placed in LAYERS at layer 0); a tools/tests/test_repo_meta.py
  check reads the crate's Cargo.toml and finds ferro-fidelity-real as the
  only [dependencies] entry, no build-dependencies, the features std and
  libm with default ["std"], no `extern crate alloc` or `std` in its sources
  and #![no_std] in lib.rs; the wasm32 job lists the crate in both build
  commands (DEP-003).
source: >-
  ADR-0013; ADR-0001 (layers; same-layer edges allowed); DEP-003.
parent: DEP-005
related: [DEP-003, DEP-012, API-007]
notes: >-
  New 2026-12-13. ROADMAP 11.3 (2026-12-21): the crate exists; checked by
  tools/tests/test_repo_meta.py and listed in both wasm32 commands.
```
### DEP-014 — ferro-fidelity-oracle is an L3 crate that nothing below L3 depends on

```yaml
id: DEP-014
title: "ferro-fidelity-oracle sits in L3, depends on ferro-fidelity-real, ferro-fidelity-fixed and an exactly pinned astro-float, and no lower-layer crate depends on it"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-oracle SHALL be placed in layer L3, SHALL have
  exactly ferro-fidelity-real, ferro-fidelity-fixed and astro-float (MIT,
  pinned with an exact version requirement) as its run-time dependencies
  and no build dependency, MAY use std, and SHALL contain no unsafe code.
  No crate of layers L0 to L2 SHALL depend on it under any dependency
  kind (normal, dev or build).
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is pre-placed in LAYERS at layer 3); a tools/tests/test_repo_meta.py
  check reads the crate's Cargo.toml and finds exactly those dependencies,
  astro-float with an `=` version requirement, and no build-dependencies;
  cargo deny passes.
source: >-
  ADR-0014; ADR-0001 (layers); DEP-005.
parent: DEP-005
related: [DEP-012, API-008, NUM-038]
notes: >-
  New 2026-12-14. ferro-fidelity-special is not a dependency: the oracle
  measures the caller's functions against references the caller writes; it
  can be added when the oracle offers ready-made references.
```

### DEP-015 — ferro-fidelity-ode is an L2 crate on ferro-fidelity-real and ferro-fidelity-roots only

```yaml
id: DEP-015
title: "ferro-fidelity-ode sits in L2, depends at run time only on ferro-fidelity-real and ferro-fidelity-roots, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-ode SHALL be placed in layer L2, SHALL have
  ferro-fidelity-real and ferro-fidelity-roots (events, ADR-0012 E1; a
  same-layer edge) as its only run-time dependencies and no build
  dependency, SHALL be no_std without the alloc crate, with the same `std`
  and `libm` features as ferro-fidelity-real, SHALL contain no unsafe code,
  and SHALL build for wasm32-unknown-unknown in both feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is pre-placed in LAYERS at layer 2); a tools/tests/test_repo_meta.py
  check reads the crate's Cargo.toml and finds exactly ferro-fidelity-real
  and ferro-fidelity-roots under [dependencies], no build-dependencies and
  no `extern crate alloc` in its sources; the wasm32 job lists the crate in
  both build commands (DEP-003).
source: >-
  ADR-0012 (Crate; E1); ADR-0001 (layers; same-layer edges allowed by the
  maintainer decision of 2026-11-30); DEP-005.
parent: DEP-005
related: [DEP-003, DEP-010, DEP-011, API-009, NUM-031]
notes: >-
  New 2026-12-18 (ROADMAP 10.2). The test suite may use mpmath tables and
  the generator's references as data and dev code. Deviation accepted by
  the review of PR #76 (2026-12-19, ROADMAP 10.3): until ROADMAP 10.4 adds
  the events, the crate depends on ferro-fidelity-real only, and the
  tools/tests/test_repo_meta.py check is a subset check; 10.4 adds
  ferro-fidelity-roots and makes it the equality the acceptance states.
  Done in ROADMAP 10.4 (2026-12-19): both dependencies, the check an
  equality, the std and libm features forwarded to both.
```

### DEP-016 — ferro-fidelity-fft is an L2 crate depending only on ferro-fidelity-real

```yaml
id: DEP-016
title: "ferro-fidelity-fft sits in L2, depends at run time only on ferro-fidelity-real, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-fft SHALL be placed in layer L2, SHALL have
  ferro-fidelity-real as its only run-time dependency and no build
  dependency, SHALL be no_std without the alloc crate, with the same `std`
  (default) and `libm` features as ferro-fidelity-real, forwarded and
  changing no result, SHALL contain no unsafe code, and SHALL build for
  wasm32-unknown-unknown in both feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is already placed in LAYERS at layer 2); a
  tools/tests/test_repo_meta.py check reads the crate's Cargo.toml and
  finds exactly ferro-fidelity-real under [dependencies], no
  build-dependencies and no `extern crate alloc` in its sources; the
  wasm32 job lists the crate in both build commands (DEP-003).
source: >-
  ADR-0015 (Crate); ADR-0001 (layers); DEP-005.
parent: DEP-005
related: [DEP-003, DEP-013, API-010]
notes: >-
  New 2026-12-21. ferro-fidelity-dual may be a dev-dependency of the tests
  (the dual property of ADR-0015), never a run-time dependency. ROADMAP
  8.3 (2026-12-22): the crate exists; checked by
  test_fft_crate_is_l2_on_real_only_has_no_alloc_and_builds_for_wasm32 in
  tools/tests/test_repo_meta.py and the wasm32 job.
```
### DEP-017 — ferro-fidelity-rng: L2, ferro-fidelity-real only, no_std without alloc, wasm32

```yaml
id: DEP-017
title: "ferro-fidelity-rng sits in L2, depends at run time only on ferro-fidelity-real, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-rng SHALL be placed in layer L2, SHALL have
  ferro-fidelity-real as its only run-time dependency and no build
  dependency, SHALL be no_std without the alloc crate, with the same `std`
  (default) and `libm` features as ferro-fidelity-real, forwarded and
  changing no result, SHALL contain no unsafe code, and SHALL build for
  wasm32-unknown-unknown in both feature sets.
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is already placed in LAYERS at layer 2); a
  tools/tests/test_repo_meta.py check reads the crate's Cargo.toml and
  finds exactly ferro-fidelity-real under [dependencies], no
  build-dependencies and no `extern crate alloc` in its sources; the
  wasm32 job lists the crate in both build commands (DEP-003).
source: >-
  ADR-0016 (Crate); ADR-0001 (layers); DEP-005.
parent: DEP-005
related: [DEP-003, DEP-016, API-011]
notes: >-
  New 2026-12-23 (design, ROADMAP step 9). ROADMAP 9.3 (2026-12-23): the
  crate exists, with exactly ferro-fidelity-real under [dependencies], no
  build dependency and no build script, the features std (default) and libm
  forwarded, no alloc and no unsafe; it is in both wasm32 build commands
  (AGENTS.md and the wasm32 CI job). Checked by
  tools/tests/test_repo_meta.py
  (test_rng_crate_is_l2_on_real_only_has_no_alloc_and_builds_for_wasm32).
```

### DEP-018 — ferro-fidelity-vectors: L3 test support, dev-dependency only, no workspace dependency

```yaml
id: DEP-018
title: "ferro-fidelity-vectors is L3 test support, used only as a dev-dependency, with no workspace dependency of any kind and only toml and sha2"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-vectors SHALL be placed in layer L3 as test
  support; wherever another workspace crate depends on it, it SHALL do so
  only under [dev-dependencies]; the crate SHALL have no workspace crate
  as a normal, build or dev dependency, SHALL have toml and sha2 as its
  only dependencies and no build dependency, SHALL contain no unsafe
  code, and SHALL NOT be published until a release decision (ADR-0006).
acceptance: >-
  tools/check_layers.py reports no finding with the crate present (the
  name is already in LAYERS at layer 3 and in TEST_SUPPORT); a
  tools/tests/test_repo_meta.py check reads the crate's Cargo.toml
  (exactly toml and sha2 under [dependencies], no workspace crate under
  any dependency table, no build-dependencies, publish = false) and every
  other workspace crate's Cargo.toml (the crate, where present, only under
  [dev-dependencies]).
source: >-
  ADR-0018 (Crate); ADR-0001 (layers); DEP-005.
parent: DEP-005
related: [TST-007, API-012]
notes: >-
  New 2026-12-23 (design, ROADMAP step 3); wording revised the same day
  after a refuting check. No workspace dependency, dev included, because
  every workspace crate will dev-depend on it and check_layers.py rejects
  cycles over dev edges too.
```

### DEP-019 — ferro-fidelity-battery: L3, unpublished, never a dependency below L3

```yaml
id: DEP-019
title: "ferro-fidelity-battery sits in L3 with publish = false, depends only on lower-layer workspace crates, and no crate below L3 depends on it"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-battery SHALL be placed in layer L3, SHALL set
  publish = false, SHALL depend at run time only on ferro-fidelity-rng,
  ferro-fidelity-special and ferro-fidelity-real among workspace crates,
  may use std, and SHALL NOT appear in any dependency table (normal, build
  or dev) of a crate below L3.
acceptance: >-
  tools/check_layers.py places the crate at layer 3 and reports no
  finding; a tools/tests/test_repo_meta.py check reads every crate's
  Cargo.toml and finds the crate only in L3 crates' tables, and finds
  publish = false in its own.
source: >-
  ADR-0017 (founder decision 2026-12-23: F1); ADR-0001 (layers); DEP-005.
parent: DEP-005
related: [DEP-014, DEP-017, API-013]
notes: >-
  New 2026-12-23 (design, ROADMAP step 12).
```

### DEP-020 — ferro-fidelity-interp: L2, ferro-fidelity-real only, no_std without alloc, wasm32

```yaml
id: DEP-020
title: "ferro-fidelity-interp sits in L2, depends only on ferro-fidelity-real among workspace crates, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-interp SHALL be placed in layer L2, SHALL depend
  at run time only on ferro-fidelity-real among workspace crates (with
  ferro-fidelity-dual allowed as a dev-dependency), SHALL be
  no_std without alloc with std and libm features matching
  ferro-fidelity-real's, and SHALL build for wasm32-unknown-unknown with
  both feature sets.
acceptance: >-
  tools/check_layers.py places the crate at layer 2 and reports no
  finding; a tools/tests/test_repo_meta.py check reads its Cargo.toml and
  finds exactly that run-time dependency and those features; both AGENTS.md wasm32
  build commands include the crate and pass.
source: >-
  ADR-0019; ADR-0001 (layers, as amended by ADR-0019); DEP-005.
parent: DEP-005
related: [DEP-017, API-014]
notes: >-
  New 2026-12-24 (design, ROADMAP step 13).
```

### DEP-022 — ferro-fidelity-geom: L2, ferro-fidelity-real only, no_std without alloc, wasm32

```yaml
id: DEP-022
title: "ferro-fidelity-geom sits in L2, depends at run time only on ferro-fidelity-real, is no_std without alloc and builds for wasm32"
status: draft
criticality: high
verification: test
statement: >-
  The crate ferro-fidelity-geom SHALL be placed in layer L2, SHALL depend
  at run time only on ferro-fidelity-real among workspace crates (with
  real's std and libm features passed through, as DEP-017), may use
  ferro-fidelity-dual and ferro-fidelity-oracle only as dev-dependencies,
  SHALL be no_std without alloc, and SHALL build for
  wasm32-unknown-unknown in both feature sets.
acceptance: >-
  tools/check_layers.py places the crate at layer 2 and reports no
  finding; a tools/tests/test_repo_meta.py check reads its Cargo.toml and
  finds exactly that dependency set; the AGENTS.md wasm32 build lines
  include the crate and pass.
source: >-
  ADR-0020 (crate); ADR-0001 (layers); DEP-005; DEP-017.
parent: DEP-005
related: [DEP-017, API-016]
notes: >-
  New 2026-12-24 (design, ROADMAP step 14). ADR-0019 uses DEP-020.
```

### DEP-023 — Verification tools stay out of the run-time graph and pass the licence audit

```yaml
id: DEP-023
title: "Kani, Verus, Lean and their libraries are never run-time dependencies of a published crate, and every tool and library used passes the permissive-licence audit"
status: draft
criticality: high
verification: test
statement: >-
  The tools and libraries of the formal-verification pilot (Kani and its
  CBMC and SAT back ends, Verus with vstd and Z3, Lean 4 with Mathlib,
  Charon and Aeneas) SHALL NOT be run-time or build dependencies of any
  published ferro-fidelity crate; Kani harnesses SHALL compile only under
  cfg(kani), with cfg(kani) declared in the workspace check-cfg list;
  Verus code SHALL live in an unpublished crate excluded from the Cargo
  workspace; Lean sources
  SHALL live under proofs/lean/; and every tool and library used SHALL be
  recorded with its licence, all permissive (no GPL, LGPL or AGPL, and no
  Flocq), before its first use.
acceptance: >-
  cargo deny check passes with the published crates' dependency graphs
  unchanged by the pilot; a tools/tests/test_repo_meta.py check finds the
  Verus crate unpublished and every Kani harness under cfg(kani); the
  licence table in docs/validation/formal-verification-pilot.md lists
  each tool and library with its licence and the commit or version
  checked.
source: >-
  ADR-0021; ADR-0004 (clean room); AGENTS.md rule 6.
parent: DEP-005
related: [TST-009, TST-010]
notes: >-
  New 2026-12-26 (design, ROADMAP step 15). The CBMC licence (BSD-style
  with an attribution clause) and the Charon and Aeneas licences are entry
  checks at 15.1.
```
