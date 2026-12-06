<!-- SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# vectors_gen: mpmath golden tables

The generator of the golden tables that [ADR-0008](../../docs/adr/0008-elementary-and-special-functions.md)
(option D1) uses as the oracle for the special functions astro-float lacks: erf, erfc, Φ, Φ⁻¹,
ln Γ, Γ, R_F, R_D, R_J on general arguments, F(φ, k), E(φ, k) and Π(φ, α², k). Requirement:
[TST-006](../../docs/requirements/TST.md). mpmath (BSD-3-Clause, pinned to 1.4.1 in
`tools/pyproject.toml` and checked at run time) is used as a black box through its public API;
its source is not read (clean room, ADR-0004). The generator is a tools dependency only, never a
dependency of a library crate. It also produces the reference roots of the root-finding tests of
[ADR-0009](../../docs/adr/0009-root-finding.md) (table `aps_roots`, ROADMAP sub-step 5.1; see
[below](#the-roots-table-aps_roots)).

**This directory landed before any table it produces** (TST-006). A table is added in a later PR.

## Tables

`uv run python -m vectors_gen list` (from `tools/`) prints the twelve special-function tables,
their functions and domains, and the roots table. The domains are those of the pre-registered bounds in
[`tests/vectors/special-functions.toml`](../../tests/vectors/special-functions.toml).

| Table | Function | mpmath call |
|---|---|---|
| `carlson_rf`, `carlson_rd`, `carlson_rj` | R_F, R_D, R_J | `elliprf`, `elliprd`, `elliprj` |
| `ellip_f`, `ellip_einc`, `ellip_pi` | F(φ, k), E(φ, k), Π(φ, α², k) (modulus k) | `ellipf(φ, k²)`, `ellipe(φ, k²)`, `ellippi(α², φ, k²)` |
| `erf`, `erfc` | erf, erfc | `erf`, `erfc` |
| `ncdf`, `ncdf_inv` | Φ, Φ⁻¹ | `ncdf`; Newton's method on `log(ncdf(x))` |
| `lngamma`, `gamma` | ln \|Γ\|, Γ | `loggamma` (x > 0) or `log(abs(gamma(x)))`; `gamma` |

## Regenerating a table

From `tools/`, run the command recorded in the table's `# command:` line, for example

```sh
uv run python -m vectors_gen generate erf --rows 1024 --seed 20261205 --prec 256 \
    --check-prec 384 --digits 45 --out ../tests/vectors/golden/erf.csv
uv run python -m vectors_gen check ../tests/vectors/golden/erf.csv   # dry mode: regenerate, compare
```

Output is byte-for-byte deterministic: inputs come from integer-seeded `random.Random.getrandbits`
and exact binary64 operations only, and the per-table seed is derived from the base seed and the
table name. `tools/tests/test_vectors_gen.py` checks this, checks the computed functions against
DLMF closed forms and definitions, and, for every committed table, recomputes its SHA-256, checks
its pin and re-runs its recorded command (TST-006 acceptance).

## Format and provenance

`tests/vectors/golden/<table>.csv`: a `#` comment header, one CSV header row, then one row per
input. The header records the format version (`ferro-fidelity-golden-csv/1`), the function, its
DLMF definition, the mpmath call, the vector ids it serves, the domain, the tool and its version
and backend, the working precision (256 bits) and check precision (384 bits), the digits (45
significant), the seed, the row count and the sampling strata with their counts, the SHA-256 of the
generator's Python sources, and the exact command.

* **Inputs** are exact double-word pairs `<arg>_hi, <arg>_lo` written with `float.hex()`, with
  `|lo| < ulp(hi)/4`; the input is `hi + lo` exactly. The fixed edge rows come first (binary64,
  `lo = 0`), then the sampled rows, about half with `lo = 0` (usable for the f64 functions).
* **Values** are mpmath's result at the working precision rounded to nearest at 45 significant
  digits (`-d.ddd…e±N`, or `0` for an exact zero). Each row is evaluated again at the check
  precision and generation fails unless both round to the same string (ADR-0008). 45 digits put
  the rounding error of a reference at most 5·10⁻⁴⁵ relative (about 2⁻⁴¹ u², u = 2⁻⁵³), far below
  the smallest double-double bound, and exceed the 34 digits that identify a 107-bit double-word.
* **Pinning:** each table is pinned by one schema-valid `computed-reference` vector (with
  `generated_by` and `engine`) whose `value` is the table's data-row count and whose `source`
  contains `tests/vectors/golden/<table>.csv sha256:<64 hex digits>` (TST-006, ADR-0008).

## The roots table `aps_roots`

ADR-0009 tests the root finders on the test problems of Alefeld, Potra & Shi 1995 (ACM TOMS
21(3), 327-344, doi:10.1145/210089.210111), Table I, at the parameter sets of
[`tests/vectors/root-finding.toml`](../../tests/vectors/root-finding.toml). The roots with a closed
form are registered there; `aps_roots` holds the others: problems 1, 2 (n = 2), 6 (n = 20),
8 (n = 10), 9 (n = 1), 10 (n = 5) and 14 (n = 10 and 30), eight rows. The problems, their
independent formulations and the solver are in [`roots.py`](roots.py).

```sh
uv run python -m vectors_gen generate aps_roots --prec 256 --check-prec 384 --digits 45 \
    --out ../tests/vectors/golden/aps_roots.csv
```

* **Definitions** were transcribed from the page image of Table I (page 341) of the copy whose
  sha256 the vector file records (7284306e…308a6), not from extracted text, which garbles problems
  2, 13, 14 and 15. The header repeats f, the parameters and the bracket of each case.
* **Solver:** bisection in mpmath on the exact signs of f (no interpolation and no mpmath root
  finder), from the bracket of the vector file, until the bracket is at most 2⁻⁽ᵖʳᵉᶜ⁻⁸⁾|x| wide;
  the root is its midpoint. It runs independently at the working precision (256 bits) and at the
  check precision (384 bits); both results must round to the same 45 digits.
* **Verification:** the printed root d is read back and f must change sign across
  [d − ε, d + ε], ε = 2⁻¹⁴⁶|d|, at both precisions, with the bracket ends on the matching sides.
  ε exceeds the rounding error of 45 digits (at most 5·10⁻⁴⁵|d| < 2⁻¹⁴⁷·⁴|d|), so the interval
  holds the unrounded root, and is 2⁻⁴² of the double-double resolution EPSILON·|d| = 2⁻¹⁰⁴|d|.
* **Digits:** 45 significant, as for the other tables: they identify the nearest double-word
  (34 suffice for 107 bits) except in ties no 45-digit string can resolve.
* **Format:** `ferro-fidelity-golden-csv/1` with the same provenance header (tool, mpmath version
  and backend, precisions, digits, generator source hash, command); `seed: none`, no strata. The
  columns are `case` (the label of the vector ids, for example `P02N2` in
  `ROOTS-F64-APS-P02N2-ERR`), `problem`, `bracket_lo`, `bracket_hi` (the mathematical ends rounded
  to 45 digits; the tests use the brackets of the vector rows) and `root`. `--rows` and `--seed` do
  not apply and are refused. `check` works as for the other tables.
* **Tests** (`tools/tests/test_vectors_gen.py`): determinism (twice in process and in a fresh
  process), the header and the dry-mode check; each f against an independent formulation (sin x as
  Im e^(ix), e^x as a power of e, another summation order or an expanded polynomial) and, for
  rational f, exact rational arithmetic; one sign change on a grid of each bracket; the formulas,
  parameters and brackets against the text of the vector rows; the table's cases against the rows
  awaiting an mpmath root; the solver reproducing every registered closed-form root (problems 3, 4,
  5, 7, 11, 12, 13, 15) to full precision; and negative controls for the verification.

## Changing a table or the generator

Tables never change by hand and never change without the **golden-change route** (TST-003): a PR
with the regenerated table, its new pin (hash and row count), the maintainer's `golden-change`
label and Code Owner review (`tests/vectors/golden/` and this directory are on the CODEOWNERS
meta surface, ORG-008). The dry-mode check compares every byte except the recorded generator
source hash, so an edit of the generator that leaves its output unchanged (a refactor) keeps the
committed tables valid, and the hash in each header still names the revision that produced it. An
edit that changes the output of an existing table makes the check fail for that table; land such
a change so that the tables it would change are regenerated in a later PR through the
golden-change route (TST-006: the generator lands before the values it produces), for example by
adding the new behaviour under a new table name or option rather than changing an existing one.
