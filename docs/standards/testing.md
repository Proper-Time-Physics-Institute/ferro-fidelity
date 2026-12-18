<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Testing standards

Adapted from FerroAstro's docs/standards/testing.md at commit 2dafac1; item 6 is carried over with
IDs renumbered.

1. **Expected values, with provenance.** Expected values come from `tests/vectors/*.toml`
   (ADR-0003). Each has a `source`, `citation`, `retrieved`, `tolerance` and
   `tolerance_rationale`. `kind = "computed-reference"` vectors also record the generating
   script@sha, the engine version and its settings. Vectors are pre-registered: committed before
   the code they test.
2. **Traceability.** Each test cites the requirement(s) it verifies. `tools/trace.py` builds
   `docs/requirements/TRACE.md` and fails on uncovered or unknown IDs (ORG-004).
3. **Tolerance-based float comparison only.** `float_cmp` is denied (NUM-001). Error bounds are
   stated in ulps (floating point) or LSBs (fixed point).
4. **Independent oracles, in priority order:**
   1. analytic formula or exact rational arithmetic (fixed-point rounding modes are defined
      against rationals; small Q formats are tested exhaustively, ADR-0007)
   2. published value or published known-answer vectors
   3. the high-precision oracle (an independent, permissively licensed arbitrary-precision
      implementation)
   4. self-consistency (identities, symmetry, monotonicity)
5. **Tiers:** PR-fast only for now (`.config/nextest.toml` default profile). `#[ignore]`d long
   runs get their own profile when they exist.
6. **Golden changes** need the maintainer-applied `golden-change` label (applied by the founder, or by the
   ptpi-reviewer App under the GOVERNANCE.md rule of 2026-12-18), new evidence in the same PR and a
   CODEOWNERS review through the ORG-008 meta surface (TST-003). The `ratchet` check also fails widened
   tolerances, downgraded oracles, deleted tests, pytest configuration changes, and Rust `#[ignore]`/`cfg`
   gates or Python skip/xfail/collection gates off the allowlist that are new on the test or item they stand
   on (moving a gate onto another test counts), unless a maintainer approves. The ratchet is a heuristic,
   non-adversarial scanner: it detects these forms of test weakening when they are written in ordinary syntax
   (plain Rust attribute paths without `r#` written directly on the item, standard comments and literals,
   statement-level Python definitions, assignments and imports; TST-004 notes define each `detects_*` form and
   "ordinary"), and claims nothing else: a deleted or renamed `#[test]` fn under `crates/` or `test*`
   function/method in a `tools/` test file; a new Rust `ignore`/`cfg`/`cfg_attr` attribute under `crates/` off
   the allowlist; a fall in the nextest executed count; under `tools/`, a new
   `skip`/`skipif`/`xfail`/`importorskip`/unittest-skip name, pytest `exit`, an assignment to
   `pytestmark`/`__test__`/`collect_ignore`/`collect_ignore_glob`, a `def pytest_*` hook or an unparsable file;
   and a pytest configuration change in `pytest.toml`, `.pytest.toml`, `pytest.ini`, `.pytest.ini`, `tox.ini`,
   `setup.cfg` or `pyproject.toml` under `tools/`. Deliberately obfuscated or adversarially encoded code may
   evade it. Any other way of skipping, deselecting, hiding or neutering a test is NOT detected, and pytest has
   no test-count backstop. TST-004 notes give a non-exhaustive list of examples (`known_gap_*`, e.g. a skip
   built at run time, an emptied test body, Rust `#[should_panic]` on a failing test, an empty `parametrize`, a
   test file moved out of `testpaths`, a deleted or hidden Rust doctest). Do not rely on CI for those:
   reviewers check for them, and authors disclose them in the PR (TST-004, ADR-0005).
7. **Exhaustive and property tests.** Where the input space is small enough (e.g. 16-bit fixed
   point), test it exhaustively; otherwise use property tests against the oracle, with the seed
   recorded.
