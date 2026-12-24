---
status: proposed
date: 2026-12-23
decision-makers: PTPI founder (the vector harness as next work and the answers to V1–V5, questionnaires of 2026-12-23); ferro-fidelity maintainer
---
<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# The shared vector harness

Related: [ADR-0001](0001-charter-scope-and-layering.md) (L3 row: "Test-vector harness with provenance (ADR-0003)", crate `ferro-fidelity-vectors`, test support), [ADR-0003](0003-test-vector-provenance-format.md) (the vector format), [ADR-0005](0005-evidence-gated-merges-and-ratchet.md) (ratchet), [ADR-0014](0014-high-precision-oracle.md) (the oracle, the other L3 crate), TST-001 to TST-006, DEP-005, TST-007, API-012 and DEP-018 (new, draft).

## Context and Problem Statement
ROADMAP step 3 says the vector harness gets its own ADR later. The founder chose it as next work on 2026-12-23, after step 9. `tools/check_layers.py` already places `ferro-fidelity-vectors` at L3 and lists it as the only `TEST_SUPPORT` crate. No crate exists yet.

Today every crate's tests read the vector files themselves. Each `tests/common/` module says it is "adapted from" another crate's and that "each crate's tests stand alone". A survey of main at 822b7a7 (11 crates, 17 vector files, 32 golden tables, 3,398 vector rows) finds:

| Helper | Copies | Differences between copies |
|---|---:|---|
| Parse a vector file once, find a row by `id`, panic if absent (`vector`) | 11 | 10 return an owned `toml::Table` by linear search; lsq returns `&'static` from a `BTreeMap`; error texts differ |
| Rows by id prefix or suffix (`ids`, `ids_matching`) | 2 named helpers, plus inline `starts_with` filters in most crates | rng asserts non-empty; lsq does not; inline filters assert nothing |
| Exact count rows, `tolerance.abs`, a numeric `value` (`count`, `abs_tol`, `Bound::load`) | 11 | integer-or-float handling differs; lsq accepts only `i32` integers |
| Golden CSV reader (`ferro-fidelity-golden-csv/1`), its row count and SHA-256 pin (`golden`, `check_pin`) | 9 | the header-skip and blank-line rules are re-implemented each time |
| Hex binary64 parser (`float.hex()` form) | 5 | spellings accepted differ |
| Reproducibility digest `Hasher` (names, u64 words, sizes, reals as two binary64 words, canonical NaN, digest read big-endian) | 11 | none intended; the framing is re-typed each time and checked only by its own pins |
| Seeded test words (SHA-256 counter mode) | 3 (fft, rng twice) | — |

The common modules total 8,233 lines. Most of that is crate-specific (exact measures in astro-float, reference solutions, problem tables); the loading code above is a smaller share, but it is the part every test depends on.

What the copies cost:
* **Fail-closed behaviour is re-proven per crate.** A copy that skips a missing row, accepts an empty prefix set or reads `value` as the wrong type weakens every test that uses it, and nothing outside that crate would notice. Checkers have found such gaps twice in recent steps (9.1: a vacuous tail check; 9.3: a test that compared a value with itself).
* **The digest framing is defined eleven times.** The rule "same encoding as ROOTS/QUAD/LSQ/ODE/DUAL/FFT" is stated in prose; a divergence in one copy changes only that crate's pins and is caught only if a reviewer reads the hasher.
* **New crates start by copying.** Every new step adds another 300–1,300 lines of `common/`.

What is not in question: the vector format (ADR-0003, `schema.json`), schema validation and duplicate-id rejection (`tools/trace.py --check`, TST-002), the literal lint (TST-001), the ratchet (TST-003, TST-004), the generators under `tools/vectors_gen/` (TST-006). The harness reads what those tools already guarantee; it does not replace any of them.

## Considered Options
* **H0. Keep per-crate copies.** No migration risk, no new crate. Every cost above stays.
* **H1. One shared test-support crate (`ferro-fidelity-vectors`) with the loading, golden-table and digest code; each crate migrates its `common/` to it.** Chosen.
* **H2. A build script or macro that turns `tests/vectors/*.toml` into typed Rust constants at compile time.** Typed and fast, but it puts every expected value into generated code, which the literal lint, the ratchet's test scan and review would then have to understand; a value change would no longer be a one-line TOML diff. Rejected.
* **H3. Move the loading into Python and have tests read a generated JSON.** Adds a build step between the registered rows and the tests; rejected for the same reason.

## Decision Outcome
H1. The harness is a library crate used only as a dev-dependency. It returns data, never judgments: it loads, parses, checks counts and hashes; each crate's tests still decide pass or fail against their requirement.

### Crate
* Name `ferro-fidelity-vectors`, layer L3, test support (already in `LAYERS` and `TEST_SUPPORT`). `publish = false` until a release decision (ADR-0006); founder decision V4.
* **No workspace dependency.** Every workspace crate will dev-depend on it, and `check_layers.py` rejects cycles over all edges, dev edges included. So it must not depend on `ferro-fidelity-real` or any other workspace crate: it returns binary64 words, double words as `(hi, lo)` pairs of binary64, and f128 as its 128-bit pattern. Each crate converts these to its own types (`DoubleDouble::from_parts`, `f128::from_bits`) in one line.
* Dependencies: `toml` and `sha2` (both already workspace dependencies, already used by every crate's tests). No `astro-float`: exact measures stay in each crate and in `ferro-fidelity-oracle`, which has its own ADR. No `serde` derive (founder decision V3).
* `std`; not `no_std`, since it runs only in tests. Same MSRV and lints as the workspace, `unsafe` forbidden. It may panic: a missing or malformed row is a test failure, and the panic message names the file, the id and the field.

### API (API-012)
Paths are found from the workspace root (`CARGO_MANIFEST_DIR` of the caller, passed in, or the crate's own manifest directory, two levels up).

* **`Vectors`**, the parsed set of every `tests/vectors/*.toml`, loaded once per test binary (`OnceLock`), indexed by `id`. Ids are unique across all files (TST-002, `trace.py --check`), so lookup is global; the file a row came from is kept for messages.
  * `row(id) -> &Row`: panics if absent.
  * `rows_with_prefix(prefix, expected: usize) -> Vec<&Row>`: panics unless exactly `expected` rows match. There is no form without a count: every group load asserts its size (this closes the "empty prefix set passes" gap).
  * `ids_in(file) -> Vec<&str>`: every id of one file, for the "every row loaded" check below.
* **`Row`**, a thin view over the TOML table with typed getters that panic on the wrong type: `id`, `requirement`, `text(field)`, `value_f64`, `value_u64`, `value_i64`, `value_decimal_limbs` (big unsigned integers written as decimal strings), `value_hex_f64`, `value_dd_words`, `value_f128_bits`, `tol_abs`, `tol_rel`, `exact_count` (panics unless the tolerance is exactly 0 and the value is a non-negative integer), `unit`, `kind`. Integers in TOML and integers spelled as decimal strings both parse; a float where an integer is required panics.
* **Hex floats.** One parser for the `float.hex()` form used by every generator (`[-]0x1.hhhhp±e`, `0x0p+0`, `-0x0p+0`, `inf`, `-inf`, `nan`), exact: it rejects a mantissa with more bits than the target format rather than rounding. f64, double word (two hex fields, as the files already spell it), f128 (113-bit mantissa).
* **Golden tables.** `Golden::load(name)` reads `tests/vectors/golden/<name>.csv` in format `ferro-fidelity-golden-csv/1`: header comment lines, one column-name line, data rows. `Golden::check_pin(row_id)` asserts the data-row count equals the pin row's `exact_count` and the file's SHA-256 equals the hex after `sha256:` in its `source`. Columns by name, typed as above. An unknown format version panics.
* **Digest framing (`ReproHasher`).** The encoding every existing digest set uses, written once: `name(&str)` (UTF-8 bytes, counts a run), `word(u64)`, `size(usize)` (as u64), `words(&[u64])` (length prefix, then the words), `real(hi: f64, lo: f64)` (the two binary64 bit patterns, NaN canonicalised to one pattern, zero sign kept), all little-endian; `finish() -> (digest_decimal: String, runs: u64)` with the SHA-256 read as a big-endian unsigned integer. `check(digest_id, runs_id)` compares both with their rows. Crates hash their own types through `real(hi, lo)`; for f64 `lo = +0.0`.
* **Seeded test words.** `seeded(label, n)`: SHA-256 counter mode, `sha256(label || i as u64 LE)`, as `tools/vectors_gen/rng_model.py`'s `_seeded`.
* **Coverage helper.** `Vectors::track()` records every id a test binary reads; `assert_all_read(file, except: &[&str])` lets a crate prove every row of its file is loaded (the property the 9.3 checker verified by instrumenting by hand).

### What stays in each crate
Exact error measures, reference solutions, problem definitions, tableaux, crate-specific table layouts and anything typed by the crate's own `Real`. The harness has no notion of ulps, LSBs or relative bounds; those are the oracle's (ADR-0014) or the crate's.

### Migration (no golden change)
One crate per PR, in this order (smallest first, the digest-heavy ones once the hasher is proven): fixed, oracle, real, special, roots, quad, dual, fft, rng, ode, lsq. Each migration PR:
1. replaces the crate's loading, golden-table, hex, seeded-word and hasher helpers with the harness and deletes them from `common/`;
2. changes **no** row of any `tests/vectors/*.toml` and no golden CSV (the ratchet's `golden` class must report nothing; `ratchet.py static` is run against the base);
3. keeps every digest pin bit-identical, which proves the shared hasher reproduces that crate's framing;
4. keeps or raises the executed nextest count (no test is deleted; only helper code in `tests/common/`, which holds no `#[test]`, is removed);
5. adds `assert_all_read` for the crate's vector file(s), with any intentionally unread ids listed and justified.

A crate whose digest would change under the shared hasher has a framing difference. The migration stops and the difference is recorded; it is never "fixed" by changing a pin. If a real difference exists, the harness gains an explicit legacy mode for that crate rather than a golden change (founder decision V2).

### trace.py, the literal lint and the ratchet
* **trace.py.** Unchanged. Citations stay in the test files (`Verifies:` comments); the harness is not a test and cites nothing. `trace.py` gains one check: no crate other than the harness reads `tests/vectors/*.toml` directly once its migration is done (a list of migrated crates, extended per PR), so a new copy cannot creep back.
* **Literal lint (TST-001).** The harness is library code under `crates/`, not test code; its few constants (the format version string, the SHA-256 output length) are named. The lint's scope does not change.
* **Ratchet.** No change to its classes. The harness makes one weakening more visible, not less: a group load now states its expected count, so shrinking a group means editing a number in a test, which review sees. The ratchet's test-deletion and executed-count rules cover the migration (step 4 above).

### Requirements (draft, added with this ADR)
* **TST-007** — every test reads registered values through the shared harness: rows by id, fail closed, every group load with its count, every golden table with its pin, every digest through the one framing.
* **API-012** — the harness API above (`Vectors`, `Row`, `Golden`, `ReproHasher`, `seeded`, coverage tracking), panicking with file, id and field on any missing or malformed value.
* **DEP-018** — `ferro-fidelity-vectors` is L3 test support, a dev-dependency only, with no workspace dependency and only `toml` and `sha2`.

### Sub-steps (ROADMAP step 3)
| Sub-step | Content |
|---|---|
| 3.1 | The crate with its own unit tests: every getter on every value spelling found in the 17 files, hex-float edge cases (signed zero, subnormal, too many mantissa bits rejected), the golden-CSV reader on every committed table (pins checked), the hasher against a hand-computed SHA-256 of a framed sample, and negative controls (missing id, wrong type, wrong count, wrong SHA-256 each panic). No crate migrated. `check_layers` and DEP-018's repository check |
| 3.2 | Migrate fixed, oracle, real (the small ones; real's digest proves the hasher on the L0 framing) |
| 3.3 | Migrate special, roots, quad, dual |
| 3.4 | Migrate fft, rng, ode, lsq (the large digest sets) |
| 3.5 | The `trace.py` check that no migrated crate reads vector files directly; TST-007 moves past draft only after 3.4 |

Each of 3.2–3.4 is one PR per crate (founder decision V5).

### Consequences
* Good: fail-closed lookup, group counts and the digest framing are written and tested once; new crates stop copying; the "every row loaded" property becomes a one-line assertion instead of a checker's manual instrumentation.
* Good: the migration is self-verifying: unchanged digest pins prove the shared hasher reproduces each crate's framing bit for bit.
* Bad: every crate's tests depend on one more crate, so a harness bug could affect all of them at once. Mitigated by the harness's own negative controls and by the digest pins, which would move if the hasher changed.
* Bad: about eleven migration PRs of churn in test code, each touching TRACE.md.
* Neutral: no library crate changes; no public API of any numerical crate changes.

### Confirmation
`tools/check_layers.py` (L3, test support, no cycle); a `tools/tests/test_repo_meta.py` check for DEP-018 (dependencies of the crate's Cargo.toml, and that it appears only under `[dev-dependencies]` elsewhere); the harness's own tests (3.1); per migration, unchanged digest pins, no ratchet `golden` finding and no fall in the executed nextest count; after 3.5, the `trace.py` check.

## Decision (founder, 2026-12-23)
The founder took the recommended option on every question (questionnaire of 2026-12-23):
* **V1:** (a) everything shared.
* **V2:** (a) keep the pins, with a named legacy mode.
* **V3:** (a) thin typed getters.
* **V4:** (a) publish = false; FerroAstro keeps its own loaders.
* **V5:** (a) one PR per crate.

The design above already follows these answers. In consequence: the first crate (3.1) holds the loader, the typed getters, hex floats, golden tables, the digest hasher, seeded words and read tracking; a framing difference found during migration gets a named legacy mode in the harness and never a pin change; rows are a thin view over the TOML table, with no `serde` derive; the crate has `publish = false`; and each of 3.2–3.4 is one PR per crate.

## Founder questions (decided 2026-12-23; see the Decision section above)
**V1. Scope of the first crate.**
* (a) Loader, typed getters, hex floats, golden tables, the digest hasher, seeded words and coverage tracking, as above. **Recommended**: every item has three or more copies today, and the hasher is the one whose divergence is hardest to see.
* (b) Loader, getters and hex floats only; golden tables and the hasher later.
* (c) Loader only.

**V2. If a crate's digest framing turns out to differ from the shared hasher during migration.**
* (a) Stop, record the difference, and give the harness an explicit named legacy mode for that crate; no pin changes. **Recommended**: the pins are regression evidence, and a harness refactor is not a reason to move them.
* (b) Move that crate's pins to the shared framing through the golden-change route.

**V3. How rows are typed.**
* (a) A thin view over the TOML table with typed getters that panic on the wrong type. **Recommended**: no new dependency, the schema is already validated by `trace.py`, and each test asks only for the fields it uses.
* (b) Full `serde`-derived structs per file, adding `serde` with `derive`.

**V4. Publication and the consumer.**
* (a) `publish = false`; FerroAstro keeps its own loaders for now. **Recommended**: the crate is test support, and FerroAstro's vector files use the same ADR-0003 format, so adoption there can be its own decision later.
* (b) Publish it with the next release so FerroAstro can dev-depend on it.

**V5. Migration pace.**
* (a) One PR per crate in the order above, each reviewed separately. **Recommended**: small diffs, and each PR's unchanged pins are its proof.
* (b) The three batches 3.2–3.4 as three PRs.
* (c) All crates in one PR.
