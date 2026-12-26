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

Today every crate's tests read the vector files themselves. Each `tests/common/` module says it is "adapted from" another crate's and that "each crate's tests stand alone". A survey of main at 822b7a7, crate by crate from the code (11 crates, 17 vector files, 3,398 vector rows, 32 golden tables, 42 digest rows), finds:

| Helper | Copies | Differences between copies |
|---|---:|---|
| Parse a vector file once, find a row by `id`, panic if absent | 11 `vector()` in `tests/common/`, 5 more `digest_vector()` in the `reproducibility_digest.rs` of fft, dual, ode, rng and lsq, and dual's `registered_sha` | 10 return an owned `toml::Table` by linear search; lsq returns `&'static` from a `BTreeMap`; error texts differ |
| Rows by id prefix or suffix | 2 named helpers (rng `ids`, lsq `ids_matching`), plus inline `starts_with` filters in most crates | rng asserts non-empty; lsq and the inline filters assert nothing |
| Exact count rows, `tolerance.abs`, a numeric `value` | 11 | integer-or-float handling differs; lsq accepts only `i32` integers |
| Golden-table reader with its row-count and SHA-256 pin | 9 | four format ids (below); the header-skip rules are re-implemented each time |
| Hex binary64 parser (`float.hex()` form) | 6 (dual, fft, lsq, rng and special `common/`, ode `num030_tableau.rs`) | spellings accepted differ |
| Other hex cells: raw-bit binary64 (`f64:<16 hex>`, by `from_bits`) and hex integers of any width (`u64`, `u128`, by `from_str_radix`) | raw bits 1 (fixed `num027_golden_table.rs`); hex integers in 5 rng test files | ad hoc at each use |
| Digest hasher | 11 | **eleven different framings** (table below) |
| Digest decimal conversion (`decimal()`, SHA-256 read as a big-endian integer) | 11 | two spellings, the same function; each file has a `#[test] digest_decimal_conversion` |
| SplitMix64 test inputs | 5 in test code (real twice, fixed, special, fft inline) | the same generator (Steele, Lea and Flood 2014); seeds and the conversions to f64 differ per crate |
| SHA-256 counter-mode test words | 1 (rng) | — |

**Digest framings, from each crate's `tests/reproducibility_digest.rs`.** All use SHA-256 over little-endian bytes, canonicalise a NaN binary64 to `f64::NAN.to_bits()` and keep the sign of zero, and all read the digest as a big-endian decimal. Beyond that they differ:

| Crate | Run names | Reals | Integers and sizes | Other items | RUNS pin |
|---|---|---|---|---|---|
| fixed | UTF-8, counted | f64 as **one** word | `i128` (16 bytes); `Option<i128>` as a tag byte 0/1 then the value | wide product: `u8` sign, `u128` magnitude, `u32` fraction bits | yes |
| oracle | UTF-8, counted | f64 as one word | `i128`; `u64` counts | rational: tag byte, then two `i128`; report: f64, tag byte, caller-hashed input, `u64` | yes |
| real | `section`, UTF-8, not counted | `(hi, lo)` two words (f64: `lo = +0.0`); also single words | — | `bool` as one byte; ordering as one byte `<`, `=` or `>` | no |
| special | section, not counted | `(hi, lo)` | — | — | no |
| roots | section, not counted | `(hi, lo)` | `u32` counts | — | no |
| quad | section, not counted | `(hi, lo)` | `u32` counts; **sizes as `u32`** | — | no |
| lsq | UTF-8, counted | `(hi, lo)`; lists **without** a length prefix | `u32`, `u64`; sizes as `u64`; status codes as `u32` | — | yes |
| ode | UTF-8, counted | `(hi, lo)` into a byte buffer flushed per run; lists without a prefix | `u32`; sizes as `u64`; `bool` as `u32` | — | yes |
| dual | UTF-8, counted | `(hi, lo)`; a dual as value then derivatives, no prefix | sizes as `u64` | — | yes |
| fft | UTF-8, counted | `(hi, lo)`; lists **with** a `u64` length prefix | sizes as `u64` | raw UTF-8 text (signal names, error `Debug` texts) | yes |
| rng | UTF-8, counted | `(hi, lo)` | `u64` words; word lists with a `u64` length prefix; sizes as `u64` | raw UTF-8 text | yes |

So the copies do not share "one framing": they share a set of building blocks, combined differently. 16 of the 42 digest rows (real 4, special 8, roots 2, quad 2) have no run-count pin.

**Golden tables.** 26 of the 32 tables are `ferro-fidelity-golden-csv/1`; the others are `ferro-fidelity-dual-csv/1` (2), `ferro-fidelity-fft-csv/1` (1) and `ferro-fidelity-rng-csv/1` (3). All 32 share one container: `#` header lines with `# format: <id>` on line 5, one comma-separated column line, comma-separated data rows with LF endings and no blank lines, and each is pinned by a `*-ROWS` row (data-row count, SHA-256 in `source`); all 32 pins match today. Data rows contain no quote character; 22 tables have `"` in their `#` header lines, which the reader skips as comments.

**Cell spellings, surveyed mechanically.** A script classified every data cell of the 32 tables by column (a 40-line Python script, posted on the ADR's pull request with its output; 3.1c turns it into a `tools/` check run in CI). Where a column's text could be read two ways (`10` as decimal or hex), the column's type is taken from the test code that parses it. The spellings, by column type:

| Spelling | Where |
|---|---|
| binary64 in `float.hex()` form: `[-]0x1.<13 hex>p<±e>`, zero as `0x0.0p+0` (no subnormal, infinity or NaN in this form) | the `*_hi`/`*_lo` columns of the special-function and fft tables; the `hi`/`lo` columns of the lsq tables; rng_uniforms `hi`, `lo`; dual `param` (some rows) |
| binary64 as raw bits: `f64:<16 hex digits>`, including `f64:7ff0000000000000` (+∞), `f64:7ff8000000000000` (NaN) and `f64:fff0000000000000` (−∞), 64 times each | fixed_point `a`, `checked` (2,208 cells) |
| semicolon list of binary64 in `float.hex()` form, each element either one value (f64) or a `hi:lo` double word | dual `args`, `directions` |
| hex `u64` of any width (no leading zeros required) | rng_integers `s`, `value`; rng_uniforms `w0`, `w1` |
| hex `u128` of any width | rng_uniforms `numerator`; rng_normals `k1`, `j2` |
| space-separated list of 16-digit hex `u64` words | rng_normals `words` |
| decimal integer (signed, at most 20 characters) | fixed_point `a`, `b`, `checked`, `saturating`, `wrapping`; dual `param` (some rows); counts and indices (`n`, `index`, `i`, `j`, `draw`, `position`, `exponent`, dual `case`, aps_roots `problem`, …) |
| decimal real (`-d.ddd…[e±N]` or `[E±N]` (lsq_nist `reference` uses an uppercase `E`, 25 cells), or an integer spelling such as `0`, `1` or `-3`) | the reference columns of every table (`rd`, `root`, `node`, `weight`, `reference`, `X_re`, `z1`, `exact_derivative`, …) and aps_roots brackets |
| identifier or other text | names and labels (aps_roots `case`, lsq `problem` such as `GLS-RHO0.9-F64`, `quantity`), backends, ops (`sin_cos.sin`), intervals, Q formats (`S<i>.<f>`, `U<i>.<f>`), `none` |
| placeholder `-` | fixed_point `b`, `fmt_out`, `mode`, `saturating`, `wrapping` |
| empty | dual `param`; gauss_kronrod `gauss_weight`; rng_uniforms `hi`, `lo`, `w1`; lsq `i`, `j`, `hi`, `lo`, `reference` |

**Values.** No TOML `value` is a hex string or an f128 bit pattern: values are 1,568 integers, 1,432 floats and 398 strings (84 decimal integers, 314 high-precision decimal reals). Hex binary64 also appears inside the text of some `quantity` and `notes` fields (dual, fft, rng), which the dual and rng tests parse with their own code; there zero is also spelled `-0x0.0p+0` (dual.toml).

The common modules total 8,233 lines. Most of that is crate-specific (exact measures in astro-float, reference solutions, problem tables); the loading and hashing code is a smaller share, but it is the part every test depends on.

What the copies cost:
* **Fail-closed behaviour is re-proven per crate.** A copy that skips a missing row, accepts an empty prefix set or reads `value` as the wrong type weakens every test that uses it, and nothing outside that crate would notice. Checkers have found such gaps twice in recent steps (9.1: a vacuous tail check; 9.3: a test that compared a value with itself).
* **Each digest framing is written only once, in prose and code, and checked only by its own pins.** The prose "same encoding as ROOTS/QUAD/…" is in fact wrong for several crates (above); a reader cannot see a framing without reading the hasher.
* **New crates start by copying.** Every new step adds another 300–1,300 lines of `common/`.

What is not in question: the vector format (ADR-0003, `schema.json`), schema validation and duplicate-id rejection (`tools/trace.py --check`, TST-002), the literal lint (TST-001), the ratchet (TST-003, TST-004), the generators under `tools/vectors_gen/` (TST-006). The harness reads what those tools already guarantee; it does not replace any of them.

## Considered Options
* **H0. Keep per-crate copies.** No migration risk, no new crate. Every cost above stays.
* **H1. One shared test-support crate (`ferro-fidelity-vectors`) with the loading, golden-table and digest code; each crate migrates to it.** Chosen.
* **H2. A build script or macro that turns `tests/vectors/*.toml` into typed Rust constants at compile time.** Typed and fast, but it puts every expected value into generated code, which the literal lint, the ratchet's test scan and review would then have to understand; a value change would no longer be a one-line TOML diff. Rejected.
* **H3. Move the loading into Python and have tests read a generated JSON.** Adds a build step between the registered rows and the tests; rejected for the same reason.

For the digests, within H1:
* **D1. One framing for every crate.** Would move at least 8 of the 11 crates' pins (sizes as `u32` in quad, unprefixed lists in lsq, ode and dual, single-word f64 in fixed and oracle, …). Contradicts founder decision V2 (keep the pins). Rejected.
* **D2. One shared set of primitives; each crate's framing is a named recipe built from them.** Every pin stays; each framing becomes a short declaration instead of a hand-written hasher. Chosen.

## Decision Outcome
H1 with D2. The harness is a library crate used only as a dev-dependency. It returns data, never judgments: it loads, parses, checks counts and pins and hashes; each crate's tests still decide pass or fail against their requirement.

### Crate
* Name `ferro-fidelity-vectors`, layer L3, test support (already in `LAYERS` and `TEST_SUPPORT`). `publish = false` until a release decision (ADR-0006); founder decision V4.
* **No workspace dependency, of any kind** (normal, build or dev). Every workspace crate will dev-depend on it, and `check_layers.py` rejects cycles over all edges, dev edges included. It returns binary64 values, double words as `(hi, lo)` pairs of binary64 and integers; each crate converts to its own types (`DoubleDouble::from_parts`) in one line.
* Dependencies: `toml` and `sha2` (both already workspace dependencies, already used by every crate's tests). No `astro-float`: exact measures stay in each crate and in `ferro-fidelity-oracle`, which has its own ADR. No `serde` derive (founder decision V3).
* `std`; not `no_std`, since it runs only in tests. Same MSRV and lints as the workspace, `unsafe` forbidden. It may panic: a missing or malformed row is a test failure, and the panic message names the file, the id and the field.

### API (API-012)
Paths are found from the workspace root (two levels above the harness's own manifest directory).

* **`VectorFile::get(name)`**, one parsed `tests/vectors/<name>.toml`, loaded lazily and once per test process (`OnceLock` per file). Under nextest every test runs in its own process, so loading only the files a test asks for avoids parsing all 17 files (6,017,299 bytes; least-squares.toml alone 2,910,509) in every process. The parse time per file is measured and recorded at 3.1c.
  * `row(id) -> &Row`: panics, naming the file and id, if absent.
  * `rows_with_prefix(prefix, expected: usize) -> Vec<&Row>`: panics unless exactly `expected` rows match. There is no form without a count: every group load asserts its size (this closes the "empty prefix set passes" gap).
* **`Row`**, a thin view over the TOML table with typed getters that panic on the wrong type, for the spellings the files use: `id`, `requirement`, `text(field)`, `value_f64` (a TOML float, or an integer exactly representable in binary64), `value_u64`, `value_i64` (a TOML integer or a decimal-integer string), `value_decimal_uint` (a decimal-integer string of any length, as little-endian `u64` limbs), `value_decimal_real` (a decimal real string, syntax-checked and returned as text for the crate's own exact parser), `tol_abs`, `tol_rel`, `exact_count` (panics unless the tolerance is exactly 0 and the value a non-negative integer), `unit`, `kind`. A float where an integer is required panics. There is no hex or f128 getter on `Row`: no TOML value uses them (above).
* **Binary64 and hex parsers.** Free functions, usable on table cells and on values found inside text fields (the structure around them in a `quantity` or `notes` text stays the crate's own parsing), each exact and rejecting any other spelling:
  * `parse_hex_f64(&str)`: the `float.hex()` form, `[-]0x1.<hex>p<±e>` with at most 13 hex digits, `[-]0x0.0p+0`, and the subnormal form `[-]0x0.<hex>p-1022`; it rejects a mantissa wider than 52 bits, an exponent outside binary64 and infinities or NaNs, which this form never spells in the tables;
  * `parse_raw_f64(&str)`: `f64:<exactly 16 hex digits>`, read with `from_bits`, so every bit pattern including ±∞ and every NaN is accepted and kept bit for bit (fixed_point's spelling);
  * `parse_hex_u64(&str)`, `parse_hex_u128(&str)`: hex integers of 1 to 16 (32) digits, no prefix, no sign;
  * f128 is not accepted until a registered table uses it (the f128 nightly job of the RNG follow-up).
* **Golden tables.** `Golden::load(name)` reads `tests/vectors/golden/<name>.csv` in the shared container (above) and accepts the four format ids in use, `ferro-fidelity-golden-csv/1`, `ferro-fidelity-dual-csv/1`, `ferro-fidelity-fft-csv/1` and `ferro-fidelity-rng-csv/1`; any other id panics, and so does a data row with a quote character or the wrong number of cells. `Golden::check_pin(file, row_id)` asserts that the data-row count equals the pin row's `exact_count` and that the file's SHA-256 equals the hex after `sha256:` in its `source`. Columns by name; one getter per spelling in the survey table: `cell_text`, `cell_opt` (empty or the placeholder `-` give `None`), `cell_u64`, `cell_i64`, `cell_i128` (decimal), `cell_hex_u64`, `cell_hex_u128`, `cell_hex_f64`, `cell_raw_f64`, `cell_dd(hi_col, lo_col)`, `cell_decimal_real` (checked text), `cell_value_list(';')` (each element one `float.hex()` value or a `hi:lo` double word, returned as `(hi, lo)` with `lo = +0.0` for a single value) and `cell_hex_words(' ')` (16-digit `u64` words). No table changes.
* **Digest primitives.** A `Frame` writes to SHA-256 or to a byte buffer (ode flushes a buffer per run), with:
  * `bytes(&[u8])` and `text(&str)`: raw, unframed;
  * `u8`, `u32`, `u64`, `i128`, `u128`: little-endian;
  * `tag(present: bool)`: one byte, 0 or 1;
  * `f64(x)`: one binary64 word, NaN canonicalised, sign of zero kept;
  * `dd(hi, lo)`: two such words;
  * lists of `f64`, `dd` or `u64`, each with an explicit prefix choice: none, or a `u64` length;
  * `name(&str)`: the name's UTF-8 bytes; whether it counts a run is the recipe's choice (below), not a second primitive.
* **Recipes.** A `Recipe` fixes the choices that differ between crates: whether names count runs, the width of sizes (`u32` or `u64`), whether real lists carry a length prefix, and how `bool` is written (one byte or `u32`). The harness defines one named recipe per crate from the survey (`Recipe::FIXED`, `::ORACLE`, `::REAL`, `::SPECIAL`, `::ROOTS`, `::QUAD`, `::LSQ`, `::ODE`, `::DUAL`, `::FFT`, `::RNG`). These are the "named legacy modes" of founder decision V2: there is no default framing that some crates deviate from; every crate has its recipe. Composite items that only one crate hashes (fixed's wide product, oracle's rational and report, real's ordering byte, dual's value-and-derivatives) stay in that crate's test as a few lines of primitives. Each crate keeps a thin wrapper around its recipe's `Frame` for what is its own: composite items, and the tallies some crates keep beside the hash (lsq's set of status codes seen, ode's sets of terminations and directions, the word counters); none of these enter the digest except as the primitives they write.
* **Finishing and checking.** `finish() -> Digest` gives the decimal digest (the SHA-256 read as a big-endian unsigned integer, one `decimal()` for all crates) and the run count. `Digest::check(digest_id)` compares the digest with its row; `Digest::check_with_runs(digest_id, runs_id)` also compares the run count. The 16 digest rows without a run-count pin use `check`. Adding run-count rows for real, special, roots and quad would be new vector rows, outside the migration (which changes no vector); it can be its own later change.
* **Test inputs.** `SplitMix64` (Steele, Lea and Flood 2014: `new(seed)`, `next_u64`), the core that five test copies share; each crate keeps its own conversions to f64 and its seeds, so its frozen inputs do not change. `sha256_words(label, n)`: SHA-256 counter mode, `sha256(label || i as u64 LE)`, as rng's helper and `tools/vectors_gen/rng_model.py`'s `_seeded`. The oracle's library `SplitMix64` is library API and is not touched.

### Every row read: a static check, not run-time tracking
The first draft proposed run-time read tracking with an `assert_all_read`. That cannot work: each `tests/*.rs` is its own binary and nextest runs every test in its own process, so no process sees the reads of the others, and `reproducibility-digest.toml` is shared by all 11 crates. Instead, a Python check under `tools/` (with its own pytest tests) scans each migrated crate's test sources: a row counts as read when its id appears as a string literal passed to a harness lookup, or when it matches a literal prefix passed to `rows_with_prefix` (whose count the harness asserts at run time). Each crate owns its vector files and, in `reproducibility-digest.toml`, the ids with its prefix. Every owned row must be read or listed in the check's exception table with a reason. Like the ratchet, it is a heuristic, non-adversarial scan of ordinary syntax: an id built at run time does not count (and so must be listed), and a literal in a test that never runs would count, which the ratchet's gate rules already watch.

*Ownership.* A row is owned by the crate whose id prefix it carries (`REAL-` real, `RNG-` rng, …); `reproducibility-digest.toml` and `real-backends.toml` are shared files whose rows are split by prefix in the same way (`real-backends.toml` is all `REAL-`, owned by real; dual and fft read some of its rows). A row counts as read if any crate's tests read it; an unread row goes in its owner's exception list. *Run-time ids.* At 822b7a7 there are 32 lookups with an id built by `format!` in seven crates (for example `format!("ODE-REF-{pid}-Y{i}")`, the `RNG-{b}-NORMAL-EXACT-TAIL` rows). Each migration converts them to `rows_with_prefix` loads with a count where the ids form a prefix group; the remaining templates are declared in the check's table with the number of rows each covers, which the check verifies against the file, so no exception list grows unbounded.

### What stays in each crate
Exact error measures, reference solutions, problem definitions, tableaux, the conversions of seeded words to its inputs, composite digest items, and anything typed by the crate's own `Real`. The harness has no notion of ulps, LSBs or relative bounds; those are the oracle's (ADR-0014) or the crate's.

### Pre-registration (AGENTS.md rule 4, TST-002)
The harness is a new crate, so it gets a vector file before its code: `tests/vectors/vectors-harness.toml`, with the expected bit patterns of the parser edge cases (`float.hex()`: normal, signed zero, smallest and largest subnormal, largest finite, too-wide mantissas rejected; raw bits: ±∞, a quiet NaN and a NaN payload kept bit for bit; hex integers: 1 and 16 (32) digits, `u64::MAX`, `u128::MAX`, 17 (33) digits rejected) and the SHA-256 digests of framed samples for every primitive and every recipe. The values come from a generator under `tools/vectors_gen/` (Python `float.fromhex` and `hashlib`), merged in an earlier PR than the rows (TST-006's order, the ratchet's `reject` class).

### Migration (no golden change)
One crate per PR (founder decision V5), in this order: fixed, oracle, real, special, roots, quad, dual, fft, rng, ode, lsq. Each migration PR:
1. replaces the crate's loaders, golden-table readers, hex parsers, `decimal()` and hasher, in `tests/common/` and in `tests/reproducibility_digest.rs`, with the harness and that crate's recipe;
2. changes nothing under `tests/vectors/`: `git diff --exit-code <base> -- tests/vectors/` is empty (the ratchet's `golden` class compares TOML values only, not CSV tables, so it is not enough on its own);
3. keeps every digest pin bit-identical, which proves the recipe reproduces that crate's framing;
4. deletes no `#[test]` (each `digest_decimal_conversion` stays, now exercising the harness's conversion) and keeps or raises the executed nextest count;
5. turns on the static every-row-read check for the crate, with any unread ids listed and justified.

If a recipe cannot reproduce a crate's pins, the survey missed a framing detail: the migration stops, the detail is recorded, and the recipe (or a composite item in the crate) is extended. A pin is never changed in a migration (founder decision V2).

### trace.py, the literal lint and the ratchet
* **trace.py.** Citations stay in the test files (`Verifies:` comments); the harness is not a test and cites nothing. 3.5 adds one check: no migrated crate's tests read `tests/vectors/` directly (a list of migrated crates, extended per PR), so a new copy cannot creep back.
* **Literal lint (TST-001).** The harness is library code under `crates/`, not test code; its few constants (format ids, the SHA-256 length) are named. Recipes hold widths and flags, not expected values. The lint's scope does not change.
* **Ratchet.** No change to its classes. A group load now states its expected count, so shrinking a group means editing a number in a test, which review sees. The ratchet's test-deletion and executed-count rules cover the migration (item 4 above); item 2 covers the CSV tables.

### Requirements (draft, added with this ADR)
* **TST-007** — tests read registered values through the shared harness: rows by id, fail closed, every group load with its count, every golden table with its pin, every digest built from the one shared set of primitives with the crate's named recipe, and every owned row read (static check).
* **API-012** — the harness API above (`VectorFile`, `Row`, `Golden`, the digest primitives and recipes, `Digest::check` with or without a run count, `SplitMix64`, `sha256_words`), panicking with file, id and field on any missing or malformed value.
* **DEP-018** — `ferro-fidelity-vectors` is L3 test support: wherever a workspace crate depends on it, only as a dev-dependency; no workspace crate as its own normal, build or dev dependency; only `toml` and `sha2`.

### Sub-steps (ROADMAP step 3)
| Sub-step | Content |
|---|---|
| 3.1a | Generator under `tools/vectors_gen/` for the harness's own rows (hex edge cases, framed samples per primitive and recipe), merged first |
| 3.1b | Pre-registration: `tests/vectors/vectors-harness.toml` from that generator |
| 3.1c | The crate with its own tests against 3.1b's rows: every `Row` getter on every value spelling the vector files use, every cell getter on every spelling of the survey table, with a `tools/` check that reclassifies every cell of every table by column and fails on a spelling no getter covers, every golden table loaded and pin-checked, the parse time per vector file measured and recorded, every primitive and recipe, the 11 recipes each reproducing that crate's current pins (by feeding them from the crate's existing digest code in a test-only comparison, or at the latest at each migration), negative controls (missing id, wrong type, wrong count, unknown format id, wrong SHA-256 each panic); the static every-row-read check (enabled per crate later); `check_layers` and DEP-018's repository check. No crate migrated |
| 3.2 | Migrate fixed, oracle and real, one PR per crate |
| 3.3 | Migrate special, roots, quad and dual, one PR per crate |
| 3.4 | Migrate fft, rng, ode and lsq, one PR per crate |
| 3.5 | The `trace.py` check that no migrated crate reads vector files directly; TST-007 moves past draft only after 3.4 |

### Consequences
* Good: fail-closed lookup, group counts, golden-table pins and the digest building blocks are written and tested once; each crate's framing becomes a visible declaration; new crates stop copying.
* Good: the migration is self-verifying: unchanged digest pins prove each recipe reproduces its crate's framing bit for bit.
* Bad: eleven recipes instead of one framing. This is the honest state of the pins, now written down; a new crate picks an existing recipe or declares its own in the harness.
* Bad: every crate's tests depend on one more crate, so a harness bug could affect all of them at once. Mitigated by the harness's own registered rows and negative controls, and by the digest pins, which would move if a primitive changed.
* Bad: eleven migration PRs of churn in test code, each touching TRACE.md.
* Neutral: no library crate changes; no public API of any numerical crate changes.

### Confirmation
`tools/check_layers.py` (L3, test support, no cycle); a `tools/tests/test_repo_meta.py` check for DEP-018; the harness's own tests against `vectors-harness.toml` (3.1c); per migration, unchanged digest pins, an empty `git diff` under `tests/vectors/`, no fall in the executed nextest count and the static every-row-read check; after 3.5, the `trace.py` check.

## Decision (founder, 2026-12-23)
The founder took the recommended option on every question (questionnaire of 2026-12-23):
* **V1:** (a) everything shared.
* **V2:** (a) keep the pins, with a named legacy mode.
* **V3:** (a) thin typed getters.
* **V4:** (a) publish = false; FerroAstro keeps its own loaders.
* **V5:** (a) one PR per crate.

The design above follows these answers. In consequence: the first crate (3.1c) holds the loader, the typed getters, hex floats, golden tables, the digest primitives and recipes, the test inputs and, as a static check under `tools/`, the every-row-read check (V1); since the survey shows eleven different framings, V2's named legacy mode is one named recipe per crate, built from the shared primitives, and no pin changes; rows are a thin view over the TOML table, with no `serde` derive (V3); the crate has `publish = false` (V4); and each of 3.2–3.4 is one PR per crate (V5).

**Revision of 2026-12-23 (after a refuting check of 3b33154).** The first survey called the eleven digest hashers one framing; read from the code, they differ (sizes as `u32`, unprefixed lists, single-word f64, `i128`, tag bytes, raw text, 16 rows without a run-count pin). Six golden tables use other format ids, no TOML value is hex, and run-time read tracking cannot work under nextest. The design was corrected accordingly (D2 recipes, `check` with or without a run count, four format ids, `Row` getters for the spellings in use, per-file lazy loading, a static every-row-read check, a pre-registered vector file for the harness). The founder decisions are unchanged.

**Second revision of 2026-12-23 (review of def5909).** The cell survey missed two spellings: raw-bit binary64 cells `f64:<16 hex>` in fixed_point.csv (including ±∞ and NaN) and variable-width hex `u64`/`u128` integers in the rng tables. Every cell of the 32 tables was then classified by a script, by column; the survey table, the parsers (`parse_raw_f64`, `parse_hex_u64`, `parse_hex_u128`) and the cell getters now cover every spelling found. Also: row ownership in the shared files and run-time ids in the static check; one `name` primitive, with counting left to the recipe; per-crate wrappers for tallies; the file-size figure corrected and the unmeasured parse time removed (measured at 3.1c); "no quoting" stated for data rows only.

## Amendment 2026-12-24 (ROADMAP 3.1a; engineering, no founder decision)
The generator of sub-step 3.1a (`tools/vectors_gen/harness_model.py` and `harness_cli.py`, modes `harness-parsers`, `harness-frames`, `harness-inputs` and `harness-verify`) fixes the details the API above leaves open; 3.1b registers its outputs and 3.1c implements them:
* **Spellings, exactly.** Hex digits are lowercase in every parser (`float.hex()`, raw bits, hex integers, words), as every table writes them; uppercase is rejected. The `float.hex()` exponent carries its sign and no leading zeros (`p+0`, `p-1022`), and a zero exponent is only `p+0` (`p-0` is rejected); zero is only `[-]0x0.0p+0`, so `0x0.0p-1022` is rejected. A decimal integer is `-?(0|[1-9][0-9]*)` within its type's range (`u64`, `i64` or `i128`), with `-0`, `+1` and leading zeros rejected; the range bounds the length, so there is no separate length rule. A decimal real is `-?(0|[1-9]d*)[.d+][(e|E)(+|-)d+]`: the exponent carries its sign and may have leading zeros (lsq_nist writes `E-03`), the integer part has none, and a spelling whose digits are all zero has no minus sign, so `.5`, `1e5`, `007.5`, `-0`, hex floats and `inf` are rejected; every committed decimal-real cell matches. A `;` list element is one value or `hi:lo`; a word list has single spaces and 16 digits per word.
* **Recipes refuse what their crate never hashes.** Each recipe records four choices read from its crate's `tests/reproducibility_digest.rs`: whether names count runs, the width of sizes (4 or 8 bytes, or none), whether lists carry a `u64` length (or none) and the width of booleans (1 or 4 bytes, or none). A frame asked for an item its recipe has no choice for fails, so `Recipe::FIXED` cannot hash a size. `harness-verify` re-reads the eleven hashers and compares; at 034397c they agree. This is a survey of each hasher's code shape, not a reproduction of its pins: reproducing every crate's pins is 3.1c's job (and, at the latest, each migration's). The refuting check of 3.1a reported replaying instrumented copies of the rng, real and quad hashers through the model's `Frame` and reproducing their nine pins; that replay is not committed and is not evidence this sub-step relies on. The ode crate writes each run into a `Log` byte buffer, interleaved with observer records, and flushes it into the hash afterwards; the model has no buffer, so 3.1c needs nested frames or a buffer the ode recipe flushes. Three pairs of recipes make the same choices (fixed and oracle; lsq and dual; fft and rng) and so hash the same bytes for the same calls; they stay separate names because each crate's composite items differ.
* **Frames refuse out-of-range values.** Every primitive checks its argument against its Rust type (`u8`, `u32`, `u64`, `i128`, `u128`, a 64-bit binary64 pattern, `bool` for `tag`) and fails instead of wrapping or truncating.
* **Outcomes and counts.** 66 parser cases, 35 of them rejected, and 11 recipes; the tests pin the case ids, the counts and the recipes' choices from their own tables. Every parser case records whether it is accepted; the tests check each outcome against a second grammar written from this amendment without the model's regular expressions, check that every spelling this amendment names as rejected is a registered rejected case, and compare the two grammars on seeded mutations of the accepted cases.
* **Samples.** One fixed call script per recipe-free primitive (`bytes`, `text`, `u8`, `u32`, `u64`, `i128`, `u128`, `tag`, `f64`, `dd`; the binary64 samples include both zeros, both infinities, the canonical NaN and two NaN payloads), one script per recipe and five decimal-conversion cases (the three that every crate's `digest_decimal_conversion` tests, the fourth that real's alone adds, `[u8::MAX; 4]`, and the SHA-256 of the empty string). The test inputs: SplitMix64's first four outputs from seeds 0, 1 and 2^64 − 1, and SHA-256 counter-mode words of two labels.
* **Independent checks.** The `float.hex()` parser against Python's `float.fromhex` on its cases and on 20,000 seeded bit patterns (plus subnormals); every cell of the committed tables in the columns the new parsers read (fixed_point raw bits, the rng hex integers and words, lsq_nist's uppercase-`E` reals, dual's lists) accepted; the primitives, every primitive sample digest and every recipe sample digest against byte strings built with `struct` and hashed with `hashlib` in the tests, from the tests' own recipe table; SplitMix64 against the public-domain reference's outputs recorded in `rng_model.py`; the counter-mode words against that model's seeded stream.
* **References (AGENTS.md rule 7).** SplitMix64: Steele, Lea and Flood, "Fast splittable pseudorandom number generators", OOPSLA 2014 (the `mix64variant13` output), and S. Vigna's public-domain `splitmix64.c` reference, whose outputs are recorded in `rng_model.py` (ADR-0016, 9.1). Binary64 and its hexadecimal form: IEEE 754-2019 (the binary64 format, §3.4, and hexadecimal character sequences, §5.12.3) and Python's `float.hex`/`float.fromhex` documentation. The repository's own `tests/reproducibility_digest.rs` files and golden tables, read as data. No other source was used; no GPL, LGPL or non-free code was read.

## Founder questions (decided 2026-12-23; see the Decision section above)
**V1. Scope of the first crate.**
* (a) Loader, typed getters, hex floats, golden tables, the digest hasher, seeded words and coverage tracking, as above. **Recommended**: the loader, the golden readers, the hex parsers and the hasher have six or more copies each, and the hasher is the one whose divergence is hardest to see. (Corrected 2026-12-23: the seeded-word helper has one copy; the shared one is SplitMix64, five copies.)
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
