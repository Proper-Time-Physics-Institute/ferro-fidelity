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
[below](#the-roots-table-aps_roots)), and the Gauss–Kronrod and Gauss–Legendre references of
[ADR-0010](../../docs/adr/0010-quadrature.md) (tables `gauss_kronrod` and `gauss_legendre`,
ROADMAP sub-step 6.1; see [below](#the-quadrature-tables-gauss_kronrod-and-gauss_legendre)).

**This directory landed before any table it produces** (TST-006); each table was added in a later PR.

## Tables

`uv run python -m vectors_gen list` (from `tools/`) prints the twelve special-function tables,
their functions and domains, the roots table, the two quadrature tables, the least-squares tables and the fixed-point table. The domains are those of the pre-registered bounds in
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

## The quadrature tables `gauss_kronrod` and `gauss_legendre`

ADR-0010 (option B1) commits the Gauss–Kronrod pairs G7K15, G10K21, G15K31, G20K41, G25K51 and
G30K61 to `ferro-fidelity-quad` as double-word tables, and tests the run-time Gauss–Legendre nodes
against a reference table for n = 5..128 (NUM-016). The mathematics is in
[`quadrature.py`](quadrature.py), the tables are written by `golden.py`:

```sh
uv run python -m vectors_gen generate gauss_kronrod --prec 256 --check-prec 384 --digits 45 \
    --out ../tests/vectors/golden/gauss_kronrod.csv
uv run python -m vectors_gen generate gauss_legendre --prec 256 --check-prec 384 --digits 45 \
    --out ../tests/vectors/golden/gauss_legendre.csv      # about a minute
uv run python -m vectors_gen rust-kronrod ../tests/vectors/golden/gauss_kronrod.csv \
    --out ../crates/ferro-fidelity-quad/src/kronrod_tables.rs   # --check <file> compares
uv run python -m vectors_gen closed-forms
```

* **Stieltjes polynomial, exactly.** E_(n+1) is orthogonal to x^k P_n for k = 0..n. It is written
  in the Legendre basis, E = P_(n+1) + Σ a_j P_j (j < n + 1 of the parity of n + 1), and the
  conditions ∫ E P_k P_n = 0 (odd k ≤ n; the others hold by parity) form a square rational system
  whose coefficients ∫ P_j P_k P_n are exact (the product formula with factorials, the square of a
  Wigner 3j symbol with zero projections, times 2). It is solved with `fractions.Fraction`; no
  floating-point number enters until the roots.
* **Nodes.** Gauss nodes by Newton's method on P_n (recurrence, starting values
  cos(π(j − 1/4)/(n + 1/2)), as in Bailey, Jeyabalan & Li 2005, Section 3); Kronrod nodes by
  safeguarded Newton in their interlacing brackets (g_i, g_(i+1)) and (g_last, 1), each of which
  must show a sign change of E. Every root is verified by a sign change across x ± 2^(16 − prec);
  n (Gauss) and n + 1 (Kronrod) verified roots are all the roots, so reality, interlacing and
  completeness follow from the construction. Only x > 0 is computed; the rest by symmetry (0 for
  odd degree), so the tables are exactly symmetric.
* **Weights.** From the exactness conditions of ADR-0010, written in the Legendre basis
  (Σ w_i P_k(x_i) = 2 δ_k0, k = 0..2n for Kronrod, k = 0..n − 1 for Gauss; the same conditions as
  for x^k, far better conditioned), by LU at the working precision. Gauss–Legendre reference
  weights: the closed form 2/((1 − x²) P_n′(x)²).
* **Checks in the generator** (both precisions): strictly increasing nodes in (−1, 1), positive
  weights, Kronrod exact for x^k up to k = 3n + 1 and Gauss up to 2n − 1 against the exact moments
  2/(k + 1) within 2^(24 − prec) Σ|w x^k|, Gauss weights equal to the closed form. Each table is
  computed at 256 bits and again from scratch at 384 bits; both must give the same 45 digits.
* **Format.** `ferro-fidelity-golden-csv/1`, the provenance header as above, `seed: none`.
  `gauss_kronrod`: columns `pair, n, index, node, complement, kronrod_weight, gauss_weight`, all
  2n + 1 nodes ascending (220 rows), the complement 1 − |x| computed at the working precision, the
  Gauss weight on the odd indices (the Gauss nodes) and empty elsewhere. `gauss_legendre`: columns
  `n, index, node, weight`, the nodes x ≥ 0 only (index = position in the full ascending rule;
  4154 rows). Pinned like every table, in `tests/vectors/quad-references.toml`
  (QUAD-GOLDEN-GAUSS-KRONROD-ROWS, QUAD-GOLDEN-GAUSS-LEGENDRE-ROWS; ROADMAP 6.2).
* **Fast pin check of `gauss_legendre`.** Regenerating the whole table takes about a minute, so
  the pytest pin check (`test_committed_golden_tables_are_pinned_and_reproducible`) regenerates
  its header and the orders `LEGENDRE_CHECK_ORDERS` (n = 5..32, 64 and 128) only
  (`golden.check_legendre_subset`) and compares those lines byte for byte; the SHA-256 pin still
  covers every byte, and the python CI job runs the full `vectors_gen check` on the file.
* **Rust tables.** `rust-kronrod` reads the committed reference table and writes, per pair,
  `G<n>K<2n+1>_NODES`, `_COMPLEMENTS`, `_KRONROD_WEIGHTS` and `_GAUSS_WEIGHTS` as `(hi, lo)` pairs:
  each 45-digit decimal read as an exact `Fraction`, `hi` the nearest binary64, `lo` the nearest
  binary64 to the remainder, so each entry is the nearest normalised double word, within 2⁻¹⁰⁶ of
  the reference (QUAD-GK-TABLE-ROUNDING). The header records the reference table's SHA-256, the
  command and the generator hash; `--check` compares everything but the generator hash.
* **Independent checks** (`tools/tests/test_vectors_gen_quadrature.py`): the triple products
  against exact polynomial integration; E_(n+1) against its conditions in exact arithmetic and
  against the calibration model's monomial-basis solve (`tools/quad_calibration.py`; equal as
  rationals); the Gauss nodes against the eigenvalues of the Jacobi matrix (mpmath `eigsy`) and
  against mpmath's own Gauss–Legendre nodes (n = 6, 12, 24, 48, 96); the pairs against the
  calibration model's 80-digit tables (to 10⁻⁶⁰); exactness of the printed 45-digit values;
  the degree being exactly 3n + 1 (the next even power is not integrated exactly); negative
  controls of the verification; determinism (in process and in a fresh process), the header and
  the dry-mode check; and G7K15 and G10K21 against the constants published in QUADPACK
  (`qk15.f`, `qk21.f`, public domain, netlib.org/quadpack, retrieved 2026-12-06; only their data
  statements were read): all 16-digit values equal ours rounded to 16 digits.
* **Closed forms.** Every `-VALUE` row of `tests/vectors/quadrature.toml` has its integrand and
  closed form in `quadrature.py`, with the row's quantity text verbatim (the test compares them).
  `closed-forms` and the tests recompute each integral with `mpmath.quad` (tanh–sinh, 100 digits,
  split at interior features; the inverse-square-root cases with distances to the ends) and
  require 45 digits of agreement with the closed form; the closed form also matches the row's
  printed value within its tolerance, and the calibration model's integrands and closed forms.
* **Sources.** Kronrod 1965, Laurie 1997 and Monegato 1976/1982 were not opened: the method uses
  only the defining orthogonality conditions and the interlacing of Gauss and Kronrod nodes, and
  Laurie's Jacobi–Kronrod algorithm is not used. No QUADPACK code beyond the two data statements
  was read; no GSL.
* **Relation to the calibration model.** `tools/quad_calibration.py` builds its own Kronrod tables
  (monomial-basis Stieltjes solve, `polyroots`, Vandermonde weights, 80 digits) and was not
  changed, so the model hash pinned in the vector rows stays valid. The generator is the source of
  the committed tables; the tests tie the two together (identical rational E_(n+1), nodes and
  weights equal to 10⁻⁶⁰).

## The least-squares generator and calibration model (ADR-0011, ROADMAP 7.1)

[ADR-0011](../../docs/adr/0011-least-squares.md) registers no vector values: its rows are
produced by this generator, which lands **before** any table it produces (TST-006). Sub-step 7.1
committed no table; ROADMAP 7.2 committed the ten tables below (two of them as subsets, see "The
committed tables and the vector file of ROADMAP 7.2") and `tests/vectors/least-squares.toml`.

| Module | Content |
|---|---|
| [`lsq_problems.py`](lsq_problems.py) | the test problems of every family: WELL, GRADED, NEARRANK, RANKDEF, KAHAN, TRENDHARM, GLS, CHOL, EIG |
| [`lsq_nist.py`](lsq_nist.py) | the 11 committed NIST StRD linear regression data sets: SHA-256 pins, parsing, certificate check, rounded problems |
| [`lsq_reference.py`](lsq_reference.py) | references: QR at 256 and 384 bits and normal equations at 768 bits, kappa_2, backward error, exact Cholesky pivots, eigen-decompositions |
| [`lsq_model.py`](lsq_model.py) | the calibration model: the algorithms of ADR-0011 at 53 and 106 bits, with operation counts and an underflow monitor |
| [`lsq_appendix.py`](lsq_appendix.py) | the numerical check of ADR-0011 Appendix A |
| [`lsq_tables.py`](lsq_tables.py) | the table format, the model report and the recomputed figures of the ADR |
| [`lsq_vectors.py`](lsq_vectors.py) | ROADMAP 7.2: the subset rule of the committed tables, the vector file, the `-BWD` export format |

```sh
uv run python -m vectors_gen generate lsq_well --out ../tests/vectors/golden/lsq_well.csv
uv run python -m vectors_gen check ../tests/vectors/golden/lsq_well.csv  # once committed (7.2)
uv run python -m vectors_gen lsq-model          # one line per registered run (--only, --small)
uv run python -m vectors_gen lsq-nist           # verify and certificate-check the 11 files
uv run python -m vectors_gen lsq-appendix-a     # Appendix A, numerically (--quick)
uv run python -m vectors_gen lsq-figures        # N_T, eps_T, Filip, GLS figures of the ADR
uv run python -m vectors_gen lsq-verify         # every table and every check (CI; --small)
uv run python -m vectors_gen lsq-subset <full table> --out ../tests/vectors/golden/lsq_well.csv
uv run python -m vectors_gen lsq-vectors --generated-by <generator commit> \
    [--generated-by <table>=<generator commit> ...] \
    --out ../tests/vectors/least-squares.toml   # runs the whole model (about 10 minutes)
```

* **Tables** `lsq_well`, `lsq_graded`, `lsq_nearrank`, `lsq_rankdef`, `lsq_kahan`,
  `lsq_trendharm`, `lsq_nist`, `lsq_gls`, `lsq_chol`, `lsq_eig`: format
  `ferro-fidelity-golden-csv/1`, the provenance header, one `# problem:` line per problem
  (name, precision, size, construction), and the columns `problem,quantity,i,j,hi,lo,reference`
  (0-based indices; inputs as exact double words, `lo = 0` for binary64; references to 45
  digits). The quantities are listed in [`lsq_tables.py`](lsq_tables.py). `--rows` and `--seed`
  do not apply: every construction draws from `make_rng` seeded with the first 8 bytes of
  SHA-256("20261207:<construction name>") and exact binary64 operations, and every exact value is
  rounded **once** to the data the solver receives (binary64 for f64 problems, the nearest double
  word for double-double problems; precision `BOTH` when the two coincide).
* **Two kinds of reference, never mixed.** Every accuracy reference (`x`, `r`, `C`, `kappa2`, ...)
  is for the rounded data; only `cert_*` (NIST's strings) and `exact_*` (the exact solution of the
  decimal data) refer to the decimal data, and `shift`, `delta_*` record the difference.
* **Agreement.** The coefficients from QR at 256 and 384 bits and from the normal equations at
  768 bits must give the same 45 digits; the residual and the covariance (written from the 384-bit
  route) must give the same digits as the normal equations, components below 10⁻⁴⁵ of their
  vector's scale being written as 0; kappa_2 and the eigen-decompositions agree between 256 and
  384 bits. Any disagreement fails generation.
* **Equilibration.** Column j is scaled by 2^-e_j with the computed norm times 2^-e_j in
  [3/4, 3/2) (ADR-0011 as corrected after 7.1); the reference decides e_j
  exactly from the exact norm², and the model check fails if either model's exponent differs.
* **NIST StRD** (US Government work, public domain): the 11 `.dat` files are **committed**,
  unmodified, under [`tests/vectors/nist-strd/`](../../tests/vectors/nist-strd/) (28 318 bytes;
  retrieved 2026-12-07; REUSE annotation `LicenseRef-NIST-Public-Domain` in `REUSE.toml`, with
  each file's source URL and SHA-256; `.gitattributes` keeps their CRLF bytes). `lsq_nist.load`
  refuses a file whose SHA-256 differs from the pin in `lsq_nist.DATASETS`. Every certified estimate,
  standard deviation, residual standard deviation and R² must equal the exact rational solution
  of the decimal data rounded to 15 digits (a certified 0 exactly 0), and mpmath's QR at 256 bits
  must equal the exact solution to 45 digits. Nothing uses the network except
  `lsq-nist --download-check`, which the CI job `lsq generator` runs as a drift check (each file
  downloaded again and compared with its pin).
* **Calibration model** (`lsq_model.py`, the analogue of `tools/quad_calibration.py`): the
  algorithms exactly as ADR-0011 specifies them, f64 as Python floats (equal to mpmath at 53 bits
  with correct rounding whenever nothing underflows; a test compares them), double-double as
  mpmath at 106 bits. **The double-double model is not the double-word algorithms of the
  backend**: it rounds every operation correctly to 106 bits and reads every input rounded to 106
  bits (282 of the 900 double-double KAHAN entries need up to 113), so its double-double statuses,
  ranks, sweep and iteration counts are an approximation to be verified against the Rust
  output (ADR-0011, Evidence); `lsq-model` marks those lines. *Corrected 2026-12-08 (ROADMAP
  7.2):* 7.2 lands no Rust, so the double-double rows are registered as provisional calibrations
  (each says so in its notes) and the comparison runs in the sub-step that lands each solver:
  7.3 (Cholesky), 7.4 (least squares), 7.5 (GLS), 7.6 (eigen). The model's own docstring still
  says 7.2: it is left unchanged so that its SHA-256, recorded by the calibrated rows, stays. Every +, −, ×, ÷ and √ is counted (the `-OPS` rows), and every result is
  checked against the underflow threshold (2⁻¹⁰²² in f64, 2⁻⁹⁶⁹ in double-double) and for
  overflow, so that assumption (N) of Appendix A is checked on every registered run (`lsq-model`
  reports the findings; `lsq-verify` fails on any). Calibrated rows of 7.2 record this file's
  SHA-256 and the command `cd tools && uv run python -m vectors_gen lsq-model`.
* **Appendix A** (`lsq_appendix.py`): the matrices of the ADR's check (uniform instead of
  Gaussian entries), run by the model's binary64 QR with an observer and compared at 256 bits with
  the exact reflectors of the computed pivot columns; every observed/bound ratio must be below 1.
* **The committed tables and the vector file of ROADMAP 7.2** (ADR-0011 Evidence, "Size of the
  golden tables", option (c), decided 2026-12-08). `lsq_vectors.keep_row` selects the committed
  rows from a table's `# problem:` lines: every row of a problem with m <= 128 and of every
  Cholesky and eigen problem; for m > 128, the scalar references, the exponents `e` and the
  solution `x` of every problem, the data `b` of every TRENDHARM problem, and every other row of
  the sampled problems only (TRENDHARM's design `A` never: the Rust test forms it). The sample is,
  per stratum (family, m, precision) with m <= 4096, the problem with the smallest SHA-256 of
  `"20261207:lsq-subset:<problem>"`. The rows whose data stay in the full tables only (the WELL
  m = 512 problems not sampled, the TRENDHARM m = 12 500 `-RES` rows) have the entry condition of
  ROADMAP 7.4 (a test on the regenerated, pin-checked full tables that runs in a required status
  check, the `lsq generator` job, made required by the maintainer on 2026-12-08 before 7.4 merged;
  it fails, never skips, when
  the tables are absent). `lsq-subset` writes the committed form of
  a full table: unchanged when nothing is dropped (eight tables), otherwise the header, four
  `# subset` lines (rule, sample, full row count, full content SHA-256 = the hash without the
  `generator_source_sha256` line) and the kept rows. Pins: `LSQ-GOLDEN-<TABLE>-ROWS` (the
  committed file) and `LSQ-GOLDEN-<TABLE>-FULL-ROWS` (a full table that is not committed), in
  `tests/vectors/least-squares.toml`. `lsq-vectors` assembles that file from the committed tables
  and every model run (`lsq_vectors.run_rows`; the rows do not depend on whether the tables are
  full or committed). `lsq-verify` (CI job `lsq generator`) regenerates every full table, checks
  each committed file against the rule's rows of it byte for byte (the generator hash line
  excepted), regenerates the vector file byte for byte and checks the model's own outputs against
  every registered error row (`lsq_vectors.model_findings`). The pytest pin check
  (`golden.check_lsq_fast`) regenerates the header and the rows of the problems with m <= 128,
  which is every byte of the eight whole tables, and leaves `lsq_trendharm` to the CI job;
  `tools/tests/test_lsq_vectors.py` recomputes every error row from the committed tables and
  regenerates every row of the pytest runs. **The `-BWD` export** (format
  `ferro-fidelity-lsq-bwd-export/1`: a `# format:` line, the column line `run_id,j,hi,lo`, one
  line per coefficient of the returned x, exact double words in `float.hex()`) is read by
  `lsq_vectors.parse_bwd_export`; `lsq_vectors.bwd_export_findings` evaluates
  eta_F/||[A_s, b]||_F at 256 bits for each `-BWD` row; the Rust test that writes the file comes
  with ROADMAP 7.4 (7.5 for GLS).
* **Ambient precision (found in 7.2).** Two computations of 7.1 run at mpmath's ambient precision
  instead of a fixed one: `geometric(mpf(10) ** k10, n)` evaluates 10^k10 before entering its
  working precision (10^24 needs 56 bits, so `CHOL-SPD-K1E24-DD` changes when `mp.prec` is
  raised), and `lsq_reference.chol_reference` divides the extreme eigenvalues for `kappa2_H`
  outside its working precision, so the committed `kappa2_H` values are binary64 quotients
  printed to 45 digits (no vector row reads `kappa2_H`). The command line runs at the default 53
  bits, as the committed tables assume, and the 7.2 checks (`check_lsq_fast`, `lsq-verify`)
  generate inside `mp.workprec(53)`. Fixing either would change committed tables, so it waits
  for a golden-change PR (TST-006: the generator change lands first).
* **Fast and full checks.** `tools/tests/test_vectors_gen_lsq.py` runs a subset (the small sizes
  of each family, three NIST data sets in the tables, the quick Appendix A matrices, the model
  without the double-double m = 512 runs); the CI job `lsq generator` runs `lsq-verify` on
  everything, including the m = 12 500 problem.

## The ODE generator and calibration model (ADR-0012, ROADMAP 10.1 and 10.2)

[ADR-0012](../../docs/adr/0012-generic-ode-solvers.md) (DOPRI5 and DOP853 with error control,
dense output, events and the variational augmentation) registers its vectors in ROADMAP 10.2;
this generator landed first (10.1, TST-006). In 10.2 it writes the vector file
`tests/vectors/ode.toml` ([`ode_vectors.py`](ode_vectors.py)); it commits no golden table (the
coefficient table is pinned by its content hash in ODE-COEF-TABLEAU-ROWS and lands with the
crate's tables in 10.3). Modes (from `tools/`):

```sh
uv run python -m vectors_gen ode-tableaus [--out ode_tableaus.csv]   # ~2 min
uv run python -m vectors_gen ode-references [--only HO] [--out ode_references.csv]
uv run python -m vectors_gen ode-model [--only DOP853] [--small]
uv run python -m vectors_gen ode-vectors --out ../tests/vectors/ode.toml  # [--jobs N]
uv run python -m vectors_gen ode-verify [--small] [--jobs N]         # every check below
uv run python -m vectors_gen ode-fd-check [--jobs N] [--json F]      # ~1.5 min on 30 CPUs
```

* **Coefficients** ([`ode_tableaus.py`](ode_tableaus.py)). DOPRI5 (Dormand & Prince 1980) is
  held as exact rationals, with Hairer's order-4 dense-output coefficients; its conditions are
  checked **exactly**: row sums, the 17 conditions of order <= 5 of b (and that b is not of
  order 6), the 8 of order <= 4 of b-hat and of the continuous extension at theta = k/8. DOP853
  (Prince & Dormand 1981; HNW I Sec. II.10) starts from the 30-digit decimals transcribed from
  SciPy's BSD-3 table (as FerroAstro's `tools/abm_dp8.py`), which hold only to about 1e-30, short
  of double-double. Coefficients identified as exact elements of Q(sqrt 6) (the nodes, stages 2-8,
  a(11,4), a(11,5), the 3rd-order weights, a(14,13)) are fixed exactly; the others are refined by
  a minimum-norm Gauss-Newton iteration in relative variables on the 200 conditions of order <= 8
  of b, the 17 of order <= 5 of the 5th-order and the 4 of order <= 3 of the 3rd-order embedded
  weights, the row sums, and the 85 conditions of order <= 7 of the continuous extension at seven
  theta. The refinement runs at 256 and at 384 bits (equal to 50 digits); every residual is below
  1e-50 at 384 bits (measured: about 4e-76); the stage and weight coefficients stay within one
  unit of the last digit of their decimals. **Finding:** the decimals of the three extra stages and
  of the dense-output matrix D are not consistent to 30 digits; the nearest consistent table moves
  them by up to 1.6e-28 of their row's largest entry (held to 1e-27). The parameters the
  conditions leave free (3 directions in phase I, 2 in phase II) are fixed by the minimum-norm
  correction from the decimals. Double words: hi the nearest binary64, lo the nearest binary64 to
  the remainder.
* **Problems and references** ([`ode_problems.py`](ode_problems.py)). Closed forms: the
  harmonic oscillator HO (with Phi, dy/d omega and zero crossings), LIN3 y' = A y (exp(A t) by
  mpmath's `expm`), SQR, ECOS (crossings of y = 2) and LOGI (y = 3/4 at ln 3). Nonlinear problems
  without a closed form, with references from `odefun`: LORENZ (Lorenz 1963, short span),
  BRUSSEL (the Brusselator of Prigogine & Lefever 1968) and RIGID (Euler's free rigid body), each
  with parameters chosen here; renamed in 10.2 from LRNZ, BRUS and EULR because the list of HNW
  I's comparisons that ADR-0012 recalled was never checked against the book, so they do not claim
  to be HNW I's problems. The Arenstorf orbit and the Pleiades are left out as orbit problems.
  Every input is a binary64 value. References at 256 and 384 bits must agree to 45 digits; every
  closed form (y, Phi, dy/dp) is cross-checked against `odefun` of the (variational) system, and
  every crossing time is checked as a root of g.
* **Calibration model** ([`ode_model.py`](ode_model.py)). ADR-0012's algorithms in mpmath at 53
  and 106 bits: the scaled RMS norm, DOPRI5's err^(-1/5) and DOP853's combined 5th/3rd-order
  estimate with err^(-1/8), the controller in f64 from the f64 norms, no growth after a rejection,
  HNW I's starting step, the last step landing on t_end, first-same-as-last evaluation counts, the
  variational augmentation excluded from the norm, dense output, and events by bisection on it.
  The controller constants (fac, facmin, facmax; beta = 0) are registered with provenance in
  `tests/vectors/ode.toml` (rows ODE-CTRL-*: the documented defaults of Hairer & Wanner's
  dopri5.f and dop853.f), and a pytest check ties the model's constants to those rows. A
  frozen-step mode (`step_sizes`) replays a given step sequence (the forward-difference rows).
  ±inf from f ends a run with NonFiniteValue, NaN from f with NanEncountered, f's values checked
  before the new state. `ode-model` prints one line per registered run
  (termination, steps, rejections, evaluations, global error and error/tolerance) and the observed
  fixed-step and dense orders on HO.
* **Tests** (`tools/tests/test_vectors_gen_ode.py`): tree counts and densities, the exact DOPRI5
  conditions, the refined DOP853 table (consistency, both precisions, perturbation fails), double
  words, closed forms against `odefun` at t = 1/2, the orders, the model's behaviour, backward
  integration, event location, and the NUM-033 properties of the model (sensitivities excluded
  leave y and the steps bit-identical; the steps follow from the recorded f64 norms with the
  registered constants, not the model's `ORDER`), a rejection clipped at facmin, the event
  direction filter, acceptance at err = 1, the underflow threshold and the landing of the last
  step (an exact landing and a remainder of an ulp), and (10.2) the vector file: its constants
  (the underflow factor too) equal the model's and the test's, its model hash is current, and its
  constant, specification and closed-form reference rows regenerate.
* **Vector file** ([`ode_vectors.py`](ode_vectors.py), ROADMAP 10.2): every row of ADR-0012's
  Evidence in f64 and double-double: the constants with provenance, the coefficient bounds and
  the table pin, 45-digit references, and rows calibrated on the model (orders, error/tolerance
  of every accuracy run with a margin of 4, the proportionality slopes, events, sensitivities,
  behaviour) or specified exactly (bit-identity and behaviour the model does not reach). The model
  jobs run in parallel (`--jobs`, default every CPU). `ode-verify` regenerates the file and
  compares it byte for byte; the CI job `ode generator` runs it.
* **Forward-difference bands** ([`ode_fd_check.py`](ode_fd_check.py), golden change of
  2026-12-19, ROADMAP 10.4): the -FD-ERR bands are 4 times the model's value plus the rounding
  floor 2 sqrt(N) EPSILON Y / delta. `ode-fd-check` measures what the rows' rationale records:
  the measure with the model's starting step moved by -4 to +4 ulps (largest over the model's
  value, over the band, floor over the largest rise), and with one Jacobian entry wrong (sign
  flipped, or times 1 + 1e-2, 1e-4, 1e-6) for every entry of LOGI and BRUSSEL, both methods and
  backends, as a ratio to the band. Its findings: a spread above a band, a floor under 4 times
  the rise, a sign flip not caught. pytest re-measures the f64 rows against `FD_CHECKED`.

## The dual-number generator and calibration model (ADR-0013, ROADMAP 11.1)

[ADR-0013](../../docs/adr/0013-dual-number-real-backend.md) (the dual-number `Real` backend)
registers its vectors in ROADMAP 11.2 (`tests/vectors/dual.toml`); this generator landed first
(11.1, TST-006). Its tables and the vector file are committed by the `dual-vectors` mode of 11.2
([`dual_vectors.py`](dual_vectors.py)). Modes (from `tools/`):

```sh
uv run python -m vectors_gen dual-tables [--only atan2] [--small] [--out dual.csv]
uv run python -m vectors_gen dual-model [--only powf] [--small]
uv run python -m vectors_gen dual-compose [--small]
uv run python -m vectors_gen dual-conventions
uv run python -m vectors_gen dual-vectors [--jobs N]      # writes the three files below (11.2)
uv run python -m vectors_gen dual-verify [--small]        # every check below, about two minutes
```

* **Golden tables** ([`dual_ops.py`](dual_ops.py)). For every operation of `Real` a grid of 48
  points per backend, seeded by SHA-256 of `dual:<op>:<backend>`, inside stated limits (`limits`
  of each `Domain`, checked by pytest) within the domains of its base functions (the rows of
  `tests/vectors/real-backends.toml` and `elementary-functions.toml`; powf's literal coefficient
  argument y - 1 too; the double-double tan derivative only where |tan x| <= 1, ADR-0013 as
  amended 2026-12-20), each point with unit, random and, for every multi-term rule,
  exact- and near-cancellation directions. Per component: the exact derivative sum_i f'_i d_i
  from the closed-form partials at 256 bits (checked at 384 bits) and the weight W of ADR-0013's
  normalised bound (|f'_i d_i|; |d_i| where a double-double coefficient comes from sin or cos
  with an absolute bound: cos always, sin above |x| = pi/4). Columns: `op, backend, case,
  component, args, param, directions, exact_derivative, weight`; binary64 values in hex, double
  words as `hi:lo`.
* **Calibration model** ([`dual_model.py`](dual_model.py)). One set of rules for every operation:
  ADR-0013's formulas where it states them, this model's proposals elsewhere (each listed with
  its formula in `RULES`); zero-direction terms skipped; the D1 conventions. powf's dx-coefficient is the
  reuse form y (powf(x, y)/x) (ADR-0013 as amended 2026-12-20); the literal form y powf(x, y - 1)
  is reported beside it as a comparison only. It runs on mpmath at
  53 and 106 bits, correctly rounded and with every base operation moved by its registered bound
  in every sign pattern (sampled above 8 moving operations), and on IEEE binary64 floats for the
  convention cases. Errors are normalised by u W (u = 2^-53, or u^2 = 2^-106).
* **Compositions** ([`dual_compose.py`](dual_compose.py)): the rational function, the product of
  transcendentals, the inverse-square law -r/|r|^3 and an Arenstorf-type right-hand side, with
  closed-form Jacobians; the model's Jacobian error (row-normalised, in u) and the central
  differences with ADR-0013's step eps^(1/3) max(1, |x|).
* **Conventions** ([`dual_conv.py`](dual_conv.py)): the D1 and zero-direction cases with the
  values transcribed from ADR-0013; the f64 and double-double models must equal them (the
  double-double base operations follow IEEE 754 at zero divisors and infinities since the fix of
  issue #26, PR #87, checked in Rust by REAL-DD-DUAL-BASE-OPS-MISMATCHES); the cases that pass
  through a division by zero or an infinite operand are listed for information.
* **Pre-registration** ([`dual_vectors.py`](dual_vectors.py), ROADMAP 11.2): `dual-vectors`
  writes `tests/vectors/dual.toml` and the golden tables `tests/vectors/golden/dual_derivatives.csv`
  (every grid point, direction, exact derivative and weight) and `dual_compositions.csv` (the
  composition points and exact Jacobians). Rows: the two table pins; `DUAL-*-VALUE-BITS-MISMATCHES`
  (NUM-034); one `DUAL-<B>-<FN>-DERIV-NORM-ERR` per operation and backend, k_FN = 4 times the
  model's error at the bounds, rounded up to two digits (0 where the rule rounds nothing), a
  sampled figure stated as a lower bound; the 51 `DUAL-CONV-*` rows (both backends; the case in a
  fixed parseable form in notes; a double-double component whose rule passes an inexact
  double-double powf is registered within its derivative row's k, as `dd_within` names, and
  checked against the Rust probe recorded in `dual_conv.DD_RUST_PROBE`); `-JAC-ERR` (every base
  operation at its bound, sampled patterns: a lower bound) and `-CD-DEV` (4 times the deviation at
  the bounds plus the rounding floor 2 sqrt(N) EPSILON Y/h) per composition; the step factor
  EPSILON^(1/3) and the constants ln 2, ln 10 (f64 and the double-double hi, lo). Every
  calibrated row records the SHA-256 of the model's sources, `dual_vectors.py` and the registered
  bounds the model reads, which pytest checks.
* **Checks** (`dual-verify`, pytest on the small grids): every closed-form partial and Jacobian
  against a central difference of the function at three times the precision; two precisions; the model's correctly rounded errors below a sanity
  ceiling (a wrong rule, planted in pytest, gives errors of order 1/u); the conventions on both
  backends; the examples of NUM-035's acceptance read from `docs/requirements/NUM.md`; and, without
  `--small`, the regeneration of the three 11.2 files byte for byte (the python CI job).

## The FFT generator and calibration model (ADR-0015, ROADMAP 8.1)

[ADR-0015](../../docs/adr/0015-fft.md) (the FFT) registers its vectors in ROADMAP 8.2
(`tests/vectors/fft.toml` and the golden DFT table); this generator landed first (8.1, TST-006),
and [`fft_vectors.py`](fft_vectors.py) assembles the registered files from it (8.2). Modes (from
`tools/`):

```sh
uv run python -m vectors_gen fft-tables [--backend F64] [--n 12] [--small] [--out fft.csv]
uv run python -m vectors_gen fft-plans [--small]
uv run python -m vectors_gen fft-model [--small] [--jobs 24]
uv run python -m vectors_gen fft-bounds
uv run python -m vectors_gen fft-verify [--small] [--jobs 24]
uv run python -m vectors_gen fft-vectors [--jobs 24] [--full-out full.csv]
uv run python -m vectors_gen fft-vectors-verify [--jobs 24] [--full DIR]
```

* **Lengths** ([`fft_model.py`](fft_model.py)): radix-2 n = 2^k, k = 0..16 (f64) and 0..12
  (double-double); Bluestein n = 3, 5, 6, 7, 12, 100, 1000, 1009, 1025, 4095, plus 65521 (f64)
  and 4093 (double-double).
* **Signals**, exactly representable in the backend (rounded to 53 or 106 bits): seeded uniform
  complex data (seed SHA-256 of `fft:data:<n>:<backend>`), impulses at 0 and at n // 3, the
  constant 3/4 - i/2, an on-grid and an off-grid tone, the conjugate chirp (Bluestein's worst case
  for growth) and a cancellation signal (1 + 2^-20 times a tone). Angles are reduced exactly in
  integers, so exact zeros and ones are exact.
* **Reference.** The DFT of the given input by the same two algorithms at 320 bits with correctly
  rounded twiddles and chirps (Theorem 24.2 at u = 2^-320 bounds its relative error by 3e-96 to 2.3e-94, about 2^-311, over the registered lengths; the direct-sum check enforces 2^-280), cross-checked by
  direct summation at 400 bits (every index up to n = 64, else 0, 1, n - 1 and 16 seeded indices)
  and by Parseval's identity. The table prints it
  on the grid 2^-256 max|X| to 40 digits, with the input as hex words.
* **Plans** as ADR-0015 builds them: the angle reduced exactly to an octant and theta = (pi/4)
  p'/den, formed as pi_DD x (p'/(4 den)) in double-double, `sin_cos` modelled correctly rounded
  to 106 bits or moved by REAL-DD-SIN-SMALL-REL-ERR and REAL-DD-COS-ABS-ERR, converted by
  `from_parts`; B the double-double radix-2 transform of the conjugate chirp. Measured: mu
  (twiddles, chirps), beta, G_n = max|B_k|/sqrt(n) of the exact B (checked against its lower bound
  sqrt(2 - 1/n) and the review of PR #91), the no-overflow limit, and the f64 replay at the limit.
* **Calibration model.** f64 is an exact replay in Python's binary64 (round to nearest even, one
  product site, no FMA, overflow and subnormals included; pytest compares it bit for bit with the
  same order on 53-bit integer arithmetic), so it is "every operation at its bound" for correctly
  rounded f64 arithmetic. Double-double is binary floating point at 106 bits on Python integers,
  each addition, subtraction, multiplication and division moved by its whole registered bound in a
  sampled sign pattern (all +, all -, alternating, three seeded: lower bounds), plans included.
  The f64 at-bound runs move only the plan's double-double theta and sin_cos before rounding.
  Forward and round-trip errors in the relative 2-norm; target = 4 x the model rounded up to two
  digits (ADR-0012 and ADR-0013 convention).
* **Bounds.** Theorem 24.2 (Higham 2002) as ADR-0015 recalls it; the Bluestein bound in full,
  e3 = kappa + e2 (1 + kappa) + (beta + sqrt2 g2 (1 + beta))(1 + kappa)(1 + e2),
  e4 = e3 + e2 (1 + e3), eps_B = G_n (1 + kappa) e4 + kappa (first order equal to ADR-0015's);
  inverse (1 + eps)(1 + sigma) - 1; round trip eps_f + eps_i (1 + eps_f). The double-double
  constants are derived from the registered rows (u_DD the largest of REAL-DD-ADD/SUB/MUL-REL-ERR;
  ADR-0015 amendment of 2026-12-22, F-6), and `fft_model.tau` is the absolute term of the
  no-underflow hypothesis.
* **`fft-verify`** runs every check above and requires every model run within the stated bounds,
  the f64 replay finite at the no-overflow limit, no value below the normal range for the
  registered signals and lengths (f64: every product of every step and the 2^-log2 m scale;
  double-double: every model result below 2^-960, the lower end of REAL-DD-RANGE-MISMATCHES's
  sweep and specification sentence, whose cases near 2^-960 are quotients only),
  and the table identical when generated twice.
* **Registration (ROADMAP 8.2).** `fft-vectors` writes `tests/vectors/fft.toml` (pins, stated
  bounds and calibrated targets per backend and length, plan rows, exact, property and behaviour
  rows) and `tests/vectors/golden/fft_transforms.csv`, the committed subset of the golden table
  (every length n <= 128). The full table of every registered length (about 1.79 million rows,
  243 MB) is not committed: it is generated to pin it (FFT-GOLDEN-FULL-ROWS, row count and
  SHA-256) and written with `--full-out`. `fft-vectors-verify` regenerates both files byte for
  byte (so the full table too, through its pin), checks that the committed table is the full
  table's rows with n <= 128, and writes the full table into `--full DIR` (CI job
  `fft generator`; ROADMAP 8.3's Rust test reads it there). The full model takes about 6.5
  minutes with 24 jobs (74 CPU-minutes).

## The fixed-point table `fixed_point` (ADR-0007)

Exact references for `ferro-fidelity-fixed` (NUM-027 to NUM-029) on sixteen Q formats of 8, 16,
32 and 64 bits, signed and unsigned, with the extreme splits. The definitions and the sampling
are in [`fixed_point.py`](fixed_point.py); mpmath is not used.

```sh
uv run python -m vectors_gen generate fixed_point --out ../tests/vectors/golden/fixed_point.csv
```

* **Arithmetic**: Python `fractions` and integers only. Every rounding is computed twice, through
  the floor of a `Fraction` and through `divmod` on sign and magnitude, and generation fails
  unless both agree (the counterpart of the check precision). A binary64 result is CPython's
  correctly rounded `float(Fraction)`, checked against its two neighbours exactly, then moved to
  the neighbour the mode selects.
* **Rows**: per format the edge raw integers (ends, zero, ±1 LSB, halves of the range) and four
  random ones (`random.Random(20261212)`, fixed per construction, so `--rows` and `--seed` are
  refused); add, sub and neg on shuffled pairs; mul and div in every mode; rounding to an
  integer; conversion to and from binary64 (ties, ends, NaN, infinities, subnormals); and
  requantization into the next four formats. The table's `# command:` line records the
  precision options at their defaults (`--prec 256 --check-prec 384 --digits 45`) for uniformity
  with the other tables; they do not apply to exact arithmetic.
* **Columns**: `op,mode,fmt,fmt_out,a,b,checked,saturating,wrapping`; raw integers in decimal,
  binary64 numbers as `f64:` and the 16 hex digits of the bit pattern, `none` for an overflow of
  the checked form, `-` where a column does not apply.
* **Tests** (`tools/tests/test_vectors_gen_fixed.py`): both formulations against a brute-force
  rounding on every rational with a denominator of at most 16, the overflow rules, the binary64
  neighbour rule, determinism and the command-line round trip, and every rounded row re-derived
  from its inputs.

## Changing a table or the generator

Tables never change by hand and never change without the **golden-change route** (TST-003): a PR
with the regenerated table, its new pin (hash and row count), the maintainer's `golden-change`
label and Code Owner review (`tests/vectors/golden/`, this directory and its tests are on the
CODEOWNERS meta surface, ORG-008). The dry-mode check compares every byte except the recorded generator
source hash, so an edit of the generator that leaves its output unchanged (a refactor) keeps the
committed tables valid, and the hash in each header still names the revision that produced it. An
edit that changes the output of an existing table makes the check fail for that table; land such
a change so that the tables it would change are regenerated in a later PR through the
golden-change route (TST-006: the generator lands before the values it produces), for example by
adding the new behaviour under a new table name or option rather than changing an existing one.

## The random-number generator model and known answers (ADR-0016, ROADMAP 9.1)

[ADR-0016](../../docs/adr/0016-random-numbers.md) (random numbers) registers its vectors in
ROADMAP 9.2 (`tests/vectors/rng.toml`, below); this generator landed first (9.1, TST-006). Modes (from `tools/`):

```sh
uv run python -m vectors_gen rng-kat
uv run python -m vectors_gen rng-streams [--small]
uv run python -m vectors_gen rng-keys
uv run python -m vectors_gen rng-conversions
uv run python -m vectors_gen rng-integers
uv run python -m vectors_gen rng-normal [--small]
uv run python -m vectors_gen rng-verify [--small]   # about 1 min without --small
# --numpy needs NumPy, which is not a project dependency:
uv run --with numpy==2.2.6 python -m vectors_gen rng-streams --numpy
uv run --with numpy==2.2.6 python -m vectors_gen rng-verify --numpy
```

* **Philox4x64-R** ([`rng_model.py`](rng_model.py)) in Python integers from Salmon et al. 2011
  (multipliers from its section 5, the Weyl constants of its ARS key schedule), checked against
  the six `philox4x64` records (rounds 7 and 10) of Random123's `tests/kat_vectors`
  (D. E. Shaw Research, BSD-3-Clause; commit 9545ff64, SHA-256 aab5ebab…, retrieved 2026-12-23;
  the records are transcribed with their line numbers, the file is not committed).
* **Cross-check:** three streams of 2^20 blocks (keys zero, the KAT's pi digits, a seeded key)
  and four of 4096 blocks crossing a carry into counter words 1, 2 and 3 and the 2^256 wrap; each
  stream's SHA-256 (little-endian words) is recorded and was found equal to NumPy 2.2.6's
  `numpy.random.Philox` (BSD-3-Clause), whose counter is set to the case's counter − 1 because
  NumPy increments before each block. pytest checks the short streams against the record;
  `--numpy` repeats the NumPy comparison.
* **SplitMix64** key derivation S(x) = Mix13(x + γ): known answers from running the public-domain
  reference (S. Vigna; https://prng.di.unimi.it/splitmix64.c redirects to splitmix.c, SHA-256
  920282fc…; gcc 13.3.0, 2026-12-23), the inverse
  S⁻¹ (every step inverted), and `Key::from_seed` for chosen pairs. γ is the paper's
  GOLDEN_GAMMA; Mix13 is the paper's `mix64variant13`, not its `nextLong` mix (finding F-7).
* **Conversions:** per backend (f64 53 bits, double-double 106, f128 113) and interval ([0, 1),
  (0, 1], (0, 1) with one bit fewer) the number of values, the smallest and largest, exactness
  and interval membership on boundary and seeded words (double-double on the full Fast2Sum pair,
  since a value just below 1 is (1.0, −2^-106)), and the real conversion code counted
  exhaustively on reduced word widths (every numerator of the interval, each with the same
  number of preimages).
* **Integers:** Lemire 2019, Algorithm 5: the real function run on every word, for every 8-bit
  size and chosen 16-bit sizes, counted exhaustively (each value has ⌊2^L/s⌋ accepted preimages, 2^L mod s words are rejected), and the
  64-bit thresholds of chosen s.
* **Normal variates:** Box–Muller with the exact octant reduction of 2πu₂ into [0, π/4], the
  model at 53 and 106 bits correctly rounded and with every operation at its registered bound
  (every sign pattern), against an mpmath reference at 320 bits and the stated per-output bound
  composed from REAL-F64-LN-ULP, REAL-F64-SQRT-ULP, REAL-DD-LN/SQRT/MUL-REL-ERR,
  REAL-DD-SIN-SMALL-REL-ERR and REAL-DD-COS-ABS-ERR (registered rounded up to eight digits);
  every measurement at 320 bits. The exact tail √(−2 ln 2^-p) bounds the exact transform;
  computed outputs are checked against the tail times (1 + bound u). The √½ case at odd
  multiples of π/4 is checked structurally.

### Pre-registration (ROADMAP 9.2)

```sh
uv run python -m vectors_gen rng-vectors          # writes tests/vectors/rng.toml and 3 tables
uv run python -m vectors_gen rng-vectors-verify   # regenerates all four byte for byte (~30 s)
```

[`rng_vectors.py`](rng_vectors.py) assembles `tests/vectors/rng.toml` (116 rows) and the golden
tables `rng_uniforms.csv` (input words, exact numerator and exponent, binary64 words),
`rng_integers.csv` (Lemire draws on a Philox stream: value and position) and `rng_normals.csv`
(Box-Muller inputs as stream words, exact transform at 320 bits, 40 digits) from the 9.1 model;
it adds no reference. `rng-vectors-verify` runs in the python CI job; `vectors_gen check` and the
pytest pin check regenerate the tables. Calibrated and derived rows carry the SHA-256 of
`rng_model.py`, `rng_cli.py`, `rng_vectors.py`, `fft_model.py`, `fft_vectors.py`, `fft_cli.py`,
`dual_model.py` (every vectors_gen module it imports, directly or not) and the bounds they read,
which pytest checks.

## The statistical-battery generator (ADR-0017, ROADMAP 12.1)

```sh
uv run python -m vectors_gen battery-verify          # every check below (~4 min)
uv run python -m vectors_gen battery-canaries --small  # the canary probe at 2^16 bytes
```

[`battery_model.py`](battery_model.py) and [`battery_cli.py`](battery_cli.py) are the independent
side of the in-house battery's evidence; ROADMAP 12.2 registers `tests/vectors/battery.toml` from
them, and nothing they print is committed in 12.1.

* **Nulls:** binomial, collision occupancy (Knuth 1997, section 3.3.2 I) and its convolution over
  sub-runs, GF(2) rank (Kovalenko 1972), linear complexity (Rueppel 1986) and its seven NIST
  classes for finite M, gap lengths (Knuth section 3.3.2 C), and a +-1 walk's final position and
  maximum excursion (reflection principle), each against exhaustive enumeration at small
  parameters (`battery-nulls`).
* **Tails** (ADR-0017 B1): chi^2 with even nu, Poisson and binomial tails summed in log space with
  the stop and drop rules, modelled at 256 bits against mpmath's incomplete gamma and exact sums,
  with the stated bound on ln p accumulated operation by operation from REAL-DD-EXP/LN/ADD/MUL-
  REL-ERR and SPECIAL-DD-LNGAMMA-ERR, and every case rerun with each operation moved by its full
  bound (five sign patterns) within that bound (`battery-tails`).
* **NIST SP 800-22 Rev. 1a worked examples** (the publication text only, pinned by SHA-256): raw
  counts recomputed exactly, printed derived values through a test-only reference path of NIST's
  formulas, exact-null values beside them (`battery-nist`).
* **Sizes:** the size-to-parameter map, validity conditions, caps and cost model of every family at
  every size 2^20..2^40 bytes, and the judgement count K (`battery-sizes`).
* **Keys:** the run, calibration and follow-up seeds, and the calibration quantile
  (`battery-keys`).
* **Canaries:** Philox4x64 at 1-4 rounds, a counter, the low 16 bits of a 32-bit LCG, RANDU and a
  short-period stream, packed LSB first, through a Python probe of the cheap families; the
  Philox4x64-10 control must pass (`battery-canaries`).

Clean room (ADR-0004): papers and publication text only; no battery source code was read.

## The vector-harness generator model (ADR-0018, ROADMAP 3.1a)

ROADMAP 3.1b registers `tests/vectors/vectors-harness.toml` from this model; this generator
landed first (3.1a, TST-006). Modes (from `tools/`):

```sh
uv run python -m vectors_gen harness-parsers   # the parser edge cases and their outcomes
uv run python -m vectors_gen harness-frames    # primitive and recipe sample digests, decimals
uv run python -m vectors_gen harness-inputs    # SplitMix64 and SHA-256 counter-mode samples
uv run python -m vectors_gen harness-verify    # all of the above plus the independent checks
```

`harness_model.py` holds the exact parsers of ADR-0018's API (`float.hex()` binary64, raw-bit
binary64, hex `u64`/`u128`, decimal integers and reals, `;` value lists and space-separated
words) with each edge case's accept or reject outcome, the digest primitives (`Frame`), the
eleven per-crate recipes and the test inputs (`SplitMix64`, `sha256_words`). `harness-verify`
checks the `float.hex()` parser against `float.fromhex` on a seeded sweep, each recipe against
the code shape of the hasher in its crate's `tests/reproducibility_digest.rs` (not its pins,
which 3.1c reproduces), SplitMix64 against the public-domain reference's outputs and the
counter-mode words against `rng_model.py`'s seeded stream. `tools/tests/test_vectors_gen_harness.py`
also checks every outcome against a second, independently written grammar and reads every cell
of the committed tables in the columns the new parsers handle. Only Python's `struct`, `hashlib`
and `float.fromhex` are used.

## The interpolation generator model and vectors (ADR-0019, ROADMAP 13.1 and 13.2)

```sh
uv run python -m vectors_gen interp-cases          # bound cases and their exact outputs
uv run python -m vectors_gen interp-bounds         # bound, enclosure, model, target, rounded
uv run python -m vectors_gen interp-behaviour      # error variants, Dual limitation, underflow edge
uv run python -m vectors_gen interp-truncation     # truncation rows and their remainders
uv run python -m vectors_gen interp-entry-checks   # how each ADR-0019 entry check was resolved
uv run python -m vectors_gen interp-verify         # every check (about 20 s of CPU)
uv run python -m vectors_gen interp-vectors        # write interp.toml and its two tables (13.2)
uv run python -m vectors_gen interp-vectors-verify # interp-verify, then regenerate all three
uv run python interp_mutants.py [behaviour|count]   # the mutation harness (about an hour)
```

`interp_vectors.py` writes every ADR-0019 method once, in its pinned operation order, over an
abstract arithmetic, and runs it on exact rationals (the reference: every registered input is a
binary64 value), on p-bit round to nearest (`Rounded`, equal to Python's binary64 on every case),
on the calibration model (every operation moved by its registered bound, sampled sign patterns),
and on outward-rounded intervals with each operation's relative error interval. The interval
enclosure contains every result the standard model allows, so a stated bound at or above it is
proved for that case, as long as no intermediate falls below the normal range (the bounds assume
no underflow, and the model counts results below the floor); 13.1 checks every derived bound that way, because the primary texts of the
cited Higham constants could not be read (ADR-0019 amendment of 2026-12-26).

`interp_register.py` (ROADMAP 13.2) writes `tests/vectors/interp.toml` and the golden tables
`interp_cases.csv` and `interp_behaviour.csv` (the inputs, `ferro-fidelity-golden-csv/1`) from the
model: known answers, -BOUND and -TARGET rows per case, backend and output, the dual-number rows
(the abscissa rows calibrated on the `DualX` model), behaviour, no-panic and truncation rows
(ADR-0019 amendment of 2026-12-29). Every calibrated row records the SHA-256 of
`interp_vectors.py`, `interp_register.py` and the registered double-word bounds, which pytest
checks by regenerating the file.

## The geometry error model (ADR-0020, ROADMAP 14.1)

`geom_model.py` and `geom_cli.py` hold the error model of the 3D vectors and rotations: the
per-backend constants built from the registered rows, every bound as the closed form proved in
`docs/validation/geom-error-model-14.1.md`, the thresholds, the algorithms in the operation order
the crate follows, and three arithmetics (the 256-bit reference, binary64 with correctly rounded
functions, and the perturbed model that moves every operation by its full registered bound).
ROADMAP 14.2 registers `tests/vectors/geom.toml` from them (below).
`uv run python geom_mutants.py` (from `tools/`) runs the mutant set against the tests; every mutant
must fail them.

```sh
uv run python -m vectors_gen geom-bounds        # every closed form and threshold per backend
uv run python -m vectors_gen geom-conventions   # the conventions, checked exactly
uv run python -m vectors_gen geom-dot2          # Dot2 and cross_accurate against exact rationals
uv run python -m vectors_gen geom-model [--small]
uv run python -m vectors_gen geom-sources       # ADR-0020's source entry checks and their outcome
uv run python -m vectors_gen geom-verify [--small]   # all of the above, about 20 s
```

### Pre-registration (ROADMAP 14.2)

```sh
uv run python -m vectors_gen geom-vectors          # writes tests/vectors/geom.toml and 3 tables
uv run python -m vectors_gen geom-vectors-verify   # regenerates all four byte for byte (~10 s)
```

[`geom_vectors.py`](geom_vectors.py) assembles `tests/vectors/geom.toml` (98 rows) and the golden
tables `geom_cases.csv` (3040 rows: per backend and operation the inputs as binary64 words or hi:lo
double words, the exact result at 256 bits to 40 digits and the scale the error is divided by),
`geom_behaviour.csv` (185 rows: known answers, every `GeomError`, the branch rules and threshold
probes with their expected outcome) and `geom_dual.csv` (1136 rows: the `Dual` derivative functions'
points and exact Jacobians) from the 14.1 model; it adds no bound. Every case is run through the
binary64 and perturbed models when the files are generated, and a measured error above its bound
stops the generation. `geom-vectors-verify` runs in the python CI job; `vectors_gen check` and the
pytest pin check regenerate the tables. Derived and calibrated rows carry the SHA-256 of
`geom_model.py`, `geom_vectors.py` and the bounds they read, which pytest checks.
