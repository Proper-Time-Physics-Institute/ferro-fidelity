# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Golden-table generator for ADR-0008 (special functions), ADR-0009 (roots), ADR-0010 (TST-006).

Produces, for one function of :data:`vectors_gen.specs.SPECS`, a deterministic table of exact
inputs and mpmath reference values, as a CSV file with a ``#`` comment header that records its
provenance. Tables live in ``tests/vectors/golden/<name>.csv``; each is pinned by one
``computed-reference`` vector whose ``value`` is the row count and whose ``source`` holds the
table's SHA-256 (ADR-0008, TST-006). This module only generates and checks tables; it never
writes a vector and is never a dependency of a library crate.

Precision and digits (ADR-0008: at least 256 bits, at least 40 significant digits):

* Every value is evaluated at the working precision (default 256 bits) and again at the check
  precision (default 384 bits); both are rounded to nearest at the stated number of significant
  digits (default 45) and must give the same string, or generation fails. 45 digits bound the
  rounding error of a reference value by 5e-45 relative, about 2^-147 = 2^-41 u^2 (u = 2^-53):
  negligible against the smallest double-double bound (128 u^2), so a measured error is the error
  of the function under test. 45 digits also exceed the 34 digits that identify a double-word
  value of 107 significant bits, so the decimal string rounds correctly to the nearest
  double-word (and binary64) value except in ties no 45-digit string can resolve.
* The working precision leaves about 100 bits beyond the printed digits for mpmath's internal
  error; the check precision confirms that this margin was enough for every row.

Inputs are exact double-word pairs ``(hi, lo)`` written with ``float.hex()``; about half the
sampled rows have ``lo = 0`` (binary64 inputs, for the f64 functions), the other half a random
low word. Usage (from ``tools/``)::

    uv run python -m vectors_gen list
    uv run python -m vectors_gen generate erf --out ../tests/vectors/golden/erf.csv
    uv run python -m vectors_gen check ../tests/vectors/golden/erf.csv

The table ``aps_roots`` (ADR-0009, ROADMAP sub-step 5.1) is of another kind: no sampled inputs,
one row per APS 1995 test problem without a closed form, with its bracket and its reference root
(:mod:`vectors_gen.roots`; :func:`generate_roots`). It takes no ``--rows`` or ``--seed``::

    uv run python -m vectors_gen generate aps_roots --out ../tests/vectors/golden/aps_roots.csv

The tables ``gauss_kronrod`` and ``gauss_legendre`` (ADR-0010, ROADMAP sub-step 6.1) hold the
45-digit references of the Gauss-Kronrod pairs and of the Gauss-Legendre rules n = 5..128
(:mod:`vectors_gen.quadrature`; :func:`generate_kronrod`, :func:`generate_legendre`); they take no
``--rows`` or ``--seed`` either. ``rust-kronrod`` turns the Kronrod reference table into the Rust
double-word tables of ``ferro-fidelity-quad`` (:mod:`vectors_gen.kronrod_rust`), and
``closed-forms`` recomputes every closed form of ``tests/vectors/quadrature.toml`` by quadrature::

    uv run python -m vectors_gen generate gauss_kronrod --out gauss_kronrod.csv
    uv run python -m vectors_gen closed-forms
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath
from mpmath import mp

from vectors_gen import (
    battery_cli,
    dual_cli,
    dual_vectors,
    fft_cli,
    fft_vectors,
    fixed_point,
    geom_cli,
    geom_vectors,
    harness_cli,
    interp_cli,
    interp_register,
    kronrod_rust,
    lsq_appendix,
    lsq_figures,
    lsq_nist,
    lsq_tables,
    lsq_vectors,
    ode_cli,
    quadrature,
    rng_cli,
    rng_vectors,
    roots,
)
from vectors_gen.sampling import DD, make_rng, to_dd
from vectors_gen.specs import SPECS, MpReal, Spec

FORMAT = "ferro-fidelity-golden-csv/1"
PINNED_MPMATH = "1.4.1"
DEFAULT_SEED = 20261205
DEFAULT_ROWS = 1024
MIN_PREC = 256
DEFAULT_PREC = 256
MIN_CHECK_MARGIN = 64
DEFAULT_CHECK_PREC = 384
MIN_DIGITS = 40
DEFAULT_DIGITS = 45
MAX_TRIES = 10_000
PACKAGE_DIR = Path(__file__).resolve().parent
COMMAND_PREFIX = "cd tools && uv run python -m vectors_gen"
GOLDEN_REL = "tests/vectors/golden"
PIN_RE = re.compile(
    r"tests/vectors/golden/(?P<file>[A-Za-z0-9_.-]+\.csv)\s+sha256:(?P<sha>[0-9a-f]{64})"
)


ROOTS_TABLE = "aps_roots"
# Half-width of the interval across which every root's sign change is verified, as a power of two
# relative to the printed root d: 2^-146 |d| exceeds the rounding error of 45 significant digits
# (at most 5e-45 |d| < 2^-147.2 |d|), so the interval contains the unrounded root, and it is 2^-42
# of the double-double resolution EPSILON |d| = 2^-104 |d| (ADR-0009).
ROOTS_EPS_LOG2 = -146
GK_TABLE = "gauss_kronrod"
GL_TABLE = "gauss_legendre"
# The orders of ``gauss_legendre`` that the pytest pin check regenerates (n <= 32, 64 and 128):
# the whole table takes about a minute, so pytest checks this subset and CI also runs the full
# byte-for-byte ``vectors_gen check`` on the file (TST-006).
LEGENDRE_CHECK_ORDERS: tuple[int, ...] = (*range(5, 33), 64, 128)
# The ADR-0011 least-squares tables (ROADMAP 7.1; not committed before 7.2): their seeds are
# fixed per construction (vectors_gen.lsq_problems.LSQ_SEED), so they take no --rows or --seed.
LSQ_TABLES = lsq_tables.FAMILY_TABLES
# The fixed-point table (ADR-0007): exact rational arithmetic, its sampling seed fixed per
# construction (vectors_gen.fixed_point.SEED), so it takes no --rows or --seed either.
FIXED_TABLE = fixed_point.TABLE
# Tables with one row per mathematical object and no sampled inputs: no --rows, no --seed.
UNSAMPLED = (ROOTS_TABLE, GK_TABLE, GL_TABLE, *LSQ_TABLES, FIXED_TABLE)
TABLES = (*sorted(SPECS), *UNSAMPLED)

SOURCE_HASH_RE = re.compile(r"^# generator_source_sha256: [0-9a-f]{64}$", re.MULTILINE)


class GoldenError(RuntimeError):
    """A table cannot be generated or checked."""


@dataclass(frozen=True)
class Params:
    """Everything that determines a table's bytes (besides the generator source and mpmath)."""

    table: str
    rows: int = DEFAULT_ROWS
    seed: int = DEFAULT_SEED
    prec: int = DEFAULT_PREC
    check_prec: int = DEFAULT_CHECK_PREC
    digits: int = DEFAULT_DIGITS

    def validate(self) -> None:
        """Reject parameters outside ADR-0008's limits."""
        if self.table not in TABLES:
            msg = f"unknown table {self.table!r}; known: {', '.join(TABLES)}"
            raise GoldenError(msg)
        if self.table in UNSAMPLED and (self.rows, self.seed) != (DEFAULT_ROWS, DEFAULT_SEED):
            msg = f"{self.table} has no sampled rows: --rows and --seed do not apply"
            raise GoldenError(msg)
        if self.rows < 0:
            msg = "rows must be non-negative"
            raise GoldenError(msg)
        if self.prec < MIN_PREC:
            msg = f"working precision {self.prec} < {MIN_PREC} bits (ADR-0008)"
            raise GoldenError(msg)
        if self.check_prec < self.prec + MIN_CHECK_MARGIN:
            msg = f"check precision must exceed the working precision by >= {MIN_CHECK_MARGIN}"
            raise GoldenError(msg)
        if self.digits < MIN_DIGITS:
            msg = f"{self.digits} digits < {MIN_DIGITS} significant digits (ADR-0008)"
            raise GoldenError(msg)

    def command(self) -> str:
        """Return the canonical command that reproduces the table (recorded in its header)."""
        if self.table in UNSAMPLED:
            return (
                f"{COMMAND_PREFIX} generate {self.table} --prec {self.prec} "
                f"--check-prec {self.check_prec} --digits {self.digits} "
                f"--out ../{GOLDEN_REL}/{self.table}.csv"
            )
        return (
            f"{COMMAND_PREFIX} generate {self.table} --rows {self.rows} --seed {self.seed} "
            f"--prec {self.prec} --check-prec {self.check_prec} --digits {self.digits} "
            f"--out ../{GOLDEN_REL}/{self.table}.csv"
        )


def source_sha256() -> str:
    """SHA-256 over the generator's Python sources (name, NUL, bytes, NUL; sorted by name)."""
    h = hashlib.sha256()
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def table_seed(seed: int, table: str) -> int:
    """Per-table seed: the first 8 bytes of SHA-256("<seed>:<table>"), big-endian."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{table}".encode()).digest()[:8], "big")


def _exact(row: tuple[DD, ...]) -> tuple[Fraction, ...]:
    return tuple(Fraction(hi) + Fraction(lo) for hi, lo in row)


def stratum_counts(spec: Spec, rows: int) -> list[int]:
    """Split ``rows`` over the strata in proportion to their weights; remainder to the first."""
    total = sum(s.weight for s in spec.strata)
    counts = [rows * s.weight // total for s in spec.strata]
    for i in range(rows - sum(counts)):
        counts[i % len(counts)] += 1
    return counts


def sample(spec: Spec, rows: int, seed: int) -> list[tuple[DD, ...]]:
    """Return the edge rows (binary64, ``lo = 0``) followed by the sampled rows."""
    out: list[tuple[DD, ...]] = []
    for edge in spec.edges:
        row = tuple((x, 0.0) for x in edge)
        if not spec.in_domain(_exact(row)):
            msg = f"{spec.name}: edge {edge} is outside the domain"
            raise GoldenError(msg)
        out.append(row)
    rng = make_rng(table_seed(seed, spec.name))
    for stratum, count in zip(spec.strata, stratum_counts(spec, rows), strict=True):
        for _ in range(count):
            with_lo = bool(rng.getrandbits(1))
            for _ in range(MAX_TRIES):
                if stratum.draw_dd is not None:
                    row = stratum.draw_dd(rng)
                elif stratum.draw is not None:
                    row = to_dd(rng, stratum.draw(rng), with_lo=with_lo)
                else:
                    msg = f"{spec.name}: stratum {stratum.text!r} has no draw"
                    raise GoldenError(msg)
                if spec.in_domain(_exact(row)):
                    out.append(row)
                    break
            else:
                msg = f"{spec.name}: stratum {stratum.text!r} found no input in the domain"
                raise GoldenError(msg)
    return out


def format_value(v: MpReal, digits: int) -> str:
    """Round an mpmath real to ``digits`` significant digits: ``-d.ddd...e+N``, or ``0``."""
    if not isinstance(v, mpmath.mpf) or not mp.isfinite(v):
        msg = f"reference value {v!r} is not a finite real"
        raise GoldenError(msg)
    if v == 0:
        return "0"
    return str(
        mp.nstr(v, digits, min_fixed=0, max_fixed=0, strip_zeros=False, show_zero_exponent=True)
    )


def reference(spec: Spec, row: tuple[DD, ...], prec: int, digits: int) -> str:
    """Evaluate ``spec`` at the exact inputs ``row`` with ``prec`` bits; return the digits."""
    with mp.workprec(prec):
        # Exact sums, kept at full length even where hi and lo are far apart (p = 1 - 2^-890).
        args = [mp.fadd(hi, lo, exact=True) for hi, lo in row]
        return format_value(spec.evaluate(args), digits)


def check_mpmath() -> None:
    """Refuse to run with an mpmath other than the pinned version (ADR-0008)."""
    if mpmath.__version__ != PINNED_MPMATH:
        msg = f"mpmath {mpmath.__version__} found; the generator is pinned to {PINNED_MPMATH}"
        raise GoldenError(msg)


def generate(params: Params) -> str:
    """Return the complete table text (header and rows) for ``params``."""
    params.validate()
    check_mpmath()
    if params.table == ROOTS_TABLE:
        return generate_roots(params)
    if params.table == GK_TABLE:
        return generate_kronrod(params)
    if params.table == GL_TABLE:
        return generate_legendre(params)
    if params.table in LSQ_TABLES:
        return generate_lsq(params)
    if params.table == FIXED_TABLE:
        return generate_fixed(params)
    spec = SPECS[params.table]
    rows = sample(spec, params.rows, params.seed)
    out = io.StringIO()
    w = out.write
    _header_start(w)
    w("# golden-change route and a new pin (TST-003, TST-006, ADR-0008).\n")
    w(f"# format: {FORMAT}\n")
    w(f"# table: {spec.name}\n")
    w(f"# function: {spec.function}\n")
    w(f"# definition: {spec.definition}\n")
    w(f"# reference: {spec.reference}\n")
    w(f"# vectors: {spec.vectors}\n")
    w(f"# domain: {spec.domain}\n")
    w(f"# tool: mpmath {mpmath.__version__} (BSD-3-Clause), backend {mpmath.libmp.BACKEND}\n")
    w(f"# working_precision_bits: {params.prec}\n")
    w(
        f"# check_precision_bits: {params.check_prec} (every row re-evaluated; both results "
        "round to the same digits)\n"
    )
    w(f"# digits: {params.digits} significant, rounded to nearest (mpmath.nstr)\n")
    w("# inputs: exact double-word pairs <arg>_hi, <arg>_lo in float.hex(); value = hi + lo\n")
    seed_text = f'first 8 bytes of SHA-256("{params.seed}:{spec.name}")'
    w(f"# seed: {params.seed} (table seed: {seed_text})\n")
    edges = f"{len(spec.edges)} edge rows with lo = 0"
    w(f"# rows: {len(rows)} ({edges}, then {params.rows} sampled)\n")
    for stratum, count in zip(spec.strata, stratum_counts(spec, params.rows), strict=True):
        w(f"# stratum ({count} rows): {stratum.text}\n")
    w(f"# generator_source_sha256: {source_sha256()}\n")
    w(f"# command: {params.command()}\n")
    w(",".join([*(f"{a}_{part}" for a in spec.args for part in ("hi", "lo")), spec.output]))
    w("\n")
    for row in rows:
        value = reference(spec, row, params.prec, params.digits)
        check = reference(spec, row, params.check_prec, params.digits)
        if value != check:
            msg = (
                f"{spec.name}: {row}: {params.prec} bits give {value}, {params.check_prec} bits "
                f"give {check}; raise the working precision"
            )
            raise GoldenError(msg)
        w(",".join([*(x.hex() for pair in row for x in pair), value]))
        w("\n")
    return out.getvalue()


def _header_start(w: Callable[[str], object]) -> None:
    # REUSE-IgnoreStart (these lines write the header of a generated table)
    w("# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute\n")
    w("# SPDX-License-Identifier: Apache-2.0\n")
    # REUSE-IgnoreEnd
    w("# Golden table generated by tools/vectors_gen; never edit by hand. A change needs the\n")


def root_digits(case: roots.Case, params: Params) -> str:
    """Solve ``case`` at both precisions and verify the printed root; return its digits.

    The bisection runs independently at the working and at the check precision; both roots must
    round to the same digits. The printed decimal d is then re-read at the check precision and f
    must change sign across [d - eps, d + eps], eps = 2^ROOTS_EPS_LOG2 |d|, at both precisions,
    with the bracket ends on the matching sides (:func:`vectors_gen.roots.verify_sign_change`).
    """
    try:
        value = format_value(roots.bisect(case, params.prec), params.digits)
        check = format_value(roots.bisect(case, params.check_prec), params.digits)
        if value != check:
            msg = (
                f"{case.case}: {params.prec} bits give {value}, {params.check_prec} bits give "
                f"{check}; raise the working precision"
            )
            raise GoldenError(msg)
        with mp.workprec(params.check_prec):
            printed = mp.mpf(value)
        for prec in (params.check_prec, params.prec):
            roots.verify_sign_change(case, printed, ROOTS_EPS_LOG2, prec)
    except roots.RootError as exc:
        raise GoldenError(str(exc)) from exc
    return value


def generate_roots(params: Params) -> str:
    """Return the complete ``aps_roots`` table text (header and rows) for ``params``."""
    cases = roots.TABLE_CASES
    out = io.StringIO()
    w = out.write
    _header_start(w)
    w("# golden-change route and a new pin (TST-003, TST-006, ADR-0009).\n")
    w(f"# format: {FORMAT}\n")
    w(f"# table: {ROOTS_TABLE}\n")
    w(
        "# function: roots x* of the test problems of Alefeld, Potra & Shi 1995 (ACM TOMS 21(3),"
        " 327-344, doi:10.1145/210089.210111), Table I, without a closed form\n"
    )
    w(
        "# definition: f(x*) = 0 with a sign change of f at x*, x* in the bracket [a, b]; f, the"
        " parameters and the bracket per case below, from the page image of Table I\n"
    )
    w(
        "# reference: bisection in mpmath on exact signs of f (no interpolation, no mpmath root"
        " finder) until the bracket is at most 2^-(prec - 8) |x| wide; x* = its midpoint\n"
    )
    w(
        "# verification: x* found independently at both precisions, same digits required; then f"
        f" changes sign across [d - eps, d + eps], d = the printed x*, eps = 2^{ROOTS_EPS_LOG2} |d|"
        " (above the 45-digit rounding, 2^-42 of 2^-104 |d|), at both precisions, the bracket"
        " ends on the matching sides\n"
    )
    w("# vectors: tests/vectors/root-finding.toml, the rows named per case below\n")
    w("# domain: the brackets of tests/vectors/root-finding.toml\n")
    w(f"# tool: mpmath {mpmath.__version__} (BSD-3-Clause), backend {mpmath.libmp.BACKEND}\n")
    w(f"# working_precision_bits: {params.prec}\n")
    w(
        f"# check_precision_bits: {params.check_prec} (every root re-solved; both results "
        "round to the same digits)\n"
    )
    w(f"# digits: {params.digits} significant, rounded to nearest (mpmath.nstr)\n")
    w(
        "# columns: case (the vector-id label), problem (APS 1995 Table I number), bracket_lo,"
        " bracket_hi (the mathematical ends rounded to the same digits), root\n"
    )
    w("# seed: none (no sampling)\n")
    w(f"# rows: {len(cases)} (one per case)\n")
    for c in cases:
        with_params = f" with {c.parameters}" if c.parameters else ""
        w(
            f"# case {c.case}: problem {c.problem}{with_params}, {c.formula}, bracket {c.bracket};"
            f" vectors {c.vectors}\n"
        )
    w(f"# generator_source_sha256: {source_sha256()}\n")
    w(f"# command: {params.command()}\n")
    w("case,problem,bracket_lo,bracket_hi,root\n")
    for c in cases:
        with mp.workprec(params.prec):
            ends = [format_value(end(), params.digits) for end in (c.lo, c.hi)]
        w(",".join([c.case, str(c.problem), *ends, root_digits(c, params)]))
        w("\n")
    return out.getvalue()


def generate_fixed(params: Params) -> str:
    """Return the complete ``fixed_point`` table text (ADR-0007; :mod:`vectors_gen.fixed_point`).

    The references are exact (Python fractions); the precision options are recorded in the
    command for uniformity with the other tables and do not apply.
    """

    def header(w: Callable[[str], object], count: int) -> None:
        _header_start(w)
        w("# golden-change route and a new pin (TST-003, TST-006, ADR-0007).\n")
        w(f"# format: {FORMAT}\n")
        w(f"# table: {FIXED_TABLE}\n")
        w(fixed_point.DESCRIPTION)
        w("# vectors: tests/vectors/fixed-point.toml (FIXED-GOLDEN-MISMATCHES)\n")
        w(f"# rows: {count}\n")
        w(f"# generator_source_sha256: {source_sha256()}\n")
        w(f"# command: {params.command()}\n")

    return fixed_point.generate_text(header)


def _same_digits(
    what: str, work: Sequence[MpReal], check: Sequence[MpReal], params: Params
) -> list[str]:
    """Format both precisions' values; fail unless they give the same digits."""
    with mp.workprec(params.check_prec):
        a = [format_value(mp.mpf(v), params.digits) for v in work]
        b = [format_value(mp.mpf(v), params.digits) for v in check]
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if x != y:
            msg = (
                f"{what}[{i}]: {params.prec} bits give {x}, {params.check_prec} bits give {y}; "
                "raise the working precision"
            )
            raise GoldenError(msg)
    return a


def _quadrature_header(
    w: Callable[[str], object], params: Params, table: str, lines: Sequence[str]
) -> None:
    _header_start(w)
    w("# golden-change route and a new pin (TST-003, TST-006, ADR-0010).\n")
    w(f"# format: {FORMAT}\n")
    w(f"# table: {table}\n")
    for line in lines:
        w(f"# {line}\n")
    w(f"# tool: mpmath {mpmath.__version__} (BSD-3-Clause), backend {mpmath.libmp.BACKEND}\n")
    w(f"# working_precision_bits: {params.prec}\n")
    w(
        f"# check_precision_bits: {params.check_prec} (every rule recomputed from scratch; both "
        "results round to the same digits)\n"
    )
    w(f"# digits: {params.digits} significant, rounded to nearest (mpmath.nstr)\n")
    w("# seed: none (no sampling)\n")


def generate_kronrod(params: Params) -> str:
    """Return the complete ``gauss_kronrod`` table text (ADR-0010, ROADMAP 6.1)."""
    pairs: list[tuple[quadrature.KronrodPair, quadrature.KronrodPair]] = []
    try:
        for n in quadrature.KRONROD_N:
            pairs.append(
                (
                    quadrature.kronrod_pair(n, params.prec),
                    quadrature.kronrod_pair(n, params.check_prec),
                )
            )
    except quadrature.QuadratureError as exc:
        raise GoldenError(str(exc)) from exc
    out = io.StringIO()
    w = out.write
    _quadrature_header(
        w,
        params,
        GK_TABLE,
        [
            "function: the Gauss-Kronrod pairs G_n K_(2n+1) on [-1, 1] of ADR-0010, n = "
            + ", ".join(str(n) for n in quadrature.KRONROD_N),
            "definition: the Gauss nodes are the roots of the Legendre polynomial P_n; the Kronrod"
            " nodes add the n + 1 roots of the Stieltjes polynomial E_(n+1), orthogonal to x^k P_n"
            " on [-1, 1] for k = 0..n; the weights make the Kronrod rule exact for x^k, k = 0..2n,"
            " and the Gauss rule for k = 0..n - 1",
            "reference: E_(n+1) solved exactly in rational arithmetic (fractions.Fraction) in the"
            " Legendre basis, coefficients int P_j P_k P_n exact; Gauss nodes by Newton on P_n,"
            " Kronrod nodes by safeguarded Newton in their interlacing brackets; each root verified"
            " by a sign change across x +- 2^(16 - prec); weights from the exactness conditions in"
            " the Legendre basis by LU (tools/vectors_gen/quadrature.py)",
            "verification: at both precisions, nodes strictly increasing in (-1, 1) and"
            " interlacing, all weights positive, Kronrod rule exact for x^k up to k = 3n + 1 and"
            " Gauss rule up to k = 2n - 1 against the exact moments within 2^(24 - prec)"
            " sum|w x^k|, Gauss weights equal to 2/((1 - x^2) P_n'(x)^2) within 2^(24 - prec)",
            "vectors: tests/vectors/quadrature.toml QUAD-GK-TABLE-ROUNDING (the committed"
            " double-word tables against these references), QUAD-F64-GL-NODES-ERR and"
            " QUAD-DD-GL-NODES-ERR (the Gauss nodes for n = 7, 10, 15, 20, 25, 30)",
            "domain: [-1, 1]",
            "columns: pair (G<n>K<2n+1>), n, index (0-based, ascending nodes), node x, complement"
            " 1 - |x|, kronrod_weight, gauss_weight (on the Gauss nodes, the odd indices; empty"
            " on the other nodes)",
            f"rows: {sum(2 * n + 1 for n in quadrature.KRONROD_N)} (2n + 1 per pair: "
            + ", ".join(f"G{n}K{2 * n + 1} {2 * n + 1}" for n in quadrature.KRONROD_N)
            + ")",
        ],
    )
    w(f"# generator_source_sha256: {source_sha256()}\n")
    w(f"# command: {params.command()}\n")
    w("pair,n,index,node,complement,kronrod_weight,gauss_weight\n")
    for work, check in pairs:
        name = work.name
        nodes = _same_digits(f"{name} node", work.nodes, check.nodes, params)
        comp = _same_digits(f"{name} complement", work.complements, check.complements, params)
        wk = _same_digits(f"{name} kronrod weight", work.kronrod, check.kronrod, params)
        wg = _same_digits(f"{name} gauss weight", work.gauss, check.gauss, params)
        for i in range(2 * work.n + 1):
            gauss = wg[i // 2] if i % 2 else ""
            w(f"{name},{work.n},{i},{nodes[i]},{comp[i]},{wk[i]},{gauss}\n")
    return out.getvalue()


def generate_legendre(params: Params) -> str:
    """Return the complete ``gauss_legendre`` reference table text (ADR-0010, ROADMAP 6.1)."""
    return _legendre_text(params, quadrature.LEGENDRE_N)


def _legendre_text(params: Params, orders: Sequence[int]) -> str:
    """Return the ``gauss_legendre`` header (that of the full table) and the rows of ``orders``.

    With ``orders = quadrature.LEGENDRE_N`` this is the complete table; with a subset it is the
    part that :func:`check_legendre_subset` compares.
    """
    first, last = quadrature.LEGENDRE_N[0], quadrature.LEGENDRE_N[-1]
    rows = sum((n + 1) // 2 for n in quadrature.LEGENDRE_N)
    out = io.StringIO()
    w = out.write
    _quadrature_header(
        w,
        params,
        GL_TABLE,
        [
            f"function: the n-point Gauss-Legendre rules on [-1, 1], n = {first}..{last}"
            " (reference nodes and weights for the run-time rule of ADR-0010)",
            "definition: nodes x_j the roots of the Legendre polynomial P_n, weights"
            " w_j = 2/((1 - x_j^2) P_n'(x_j)^2)",
            "reference: Newton's method on P_n (three-term recurrence, starting values"
            " cos(pi (j - 1/4)/(n + 1/2)), Bailey, Jeyabalan & Li 2005, Section 3); each root"
            " verified by a sign change across x +- 2^(16 - prec), n distinct roots; weights by the"
            " closed form (tools/vectors_gen/quadrature.py)",
            "verification: at both precisions, the rule exact for x^k, k = 0..2n - 1, against the"
            " exact moments within 2^(24 - prec) sum|w x^k|",
            "vectors: tests/vectors/quadrature.toml QUAD-F64-GL-NODES-ERR, QUAD-DD-GL-NODES-ERR,"
            " QUAD-F64-GL-WEIGHTS-ERR, QUAD-DD-GL-WEIGHTS-ERR",
            "domain: [0, 1): the nodes x >= 0 only; the rule is symmetric (node -x has the weight"
            " of x), and for odd n the first row of each n is x = 0",
            "columns: n, index (0-based position in the full ascending rule of n nodes), node x,"
            " weight",
            f"rows: {rows} (ceil(n/2) per n)",
        ],
    )
    w(f"# generator_source_sha256: {source_sha256()}\n")
    w(f"# command: {params.command()}\n")
    w("n,index,node,weight\n")
    try:
        for n in orders:
            work = quadrature.gauss_legendre(n, params.prec)
            check = quadrature.gauss_legendre(n, params.check_prec)
            nodes = _same_digits(
                f"n = {n} node", [x for x, _ in work], [x for x, _ in check], params
            )
            weights = _same_digits(
                f"n = {n} weight", [v for _, v in work], [v for _, v in check], params
            )
            for i, (x, v) in enumerate(zip(nodes, weights, strict=True)):
                w(f"{n},{n // 2 + i},{x},{v}\n")
    except quadrature.QuadratureError as exc:
        raise GoldenError(str(exc)) from exc
    return out.getvalue()


def generate_lsq(
    params: Params, *, small: bool = False, select: Callable[[str], bool] | None = None
) -> str:
    """Return a least-squares table of ADR-0011 (ROADMAP 7.1; :mod:`vectors_gen.lsq_tables`).

    ``small`` restricts the table to the pytest subset of its problems (a different text, never
    written to ``tests/vectors/golden/``; its command line is that of the full table). ``select``
    keeps the data rows of the accepted problems only (the fast pin check of ROADMAP 7.2).
    """
    spec = lsq_tables.TableSpec(params.table, params.prec, params.check_prec, params.digits)
    try:
        problems, body = lsq_tables.table_body(spec, small=small, select=select)
    except lsq_tables.TableError as exc:
        raise GoldenError(str(exc)) from exc
    out = io.StringIO()
    w = out.write
    _header_start(w)
    w("# golden-change route and a new pin (TST-003, TST-006, ADR-0011).\n")
    w(f"# format: {FORMAT}\n")
    for line in lsq_tables.header_lines(spec):
        w(line + "\n")
    for line in problems:
        w(line + "\n")
    w(f"# generator_source_sha256: {source_sha256()}\n")
    w(f"# command: {params.command()}\n")
    w(lsq_tables.COLUMNS + "\n")
    w(body)
    return out.getvalue()


def data_rows(text: str) -> int:
    """Count the data rows of a table: lines that are neither comments nor the column header."""
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    return max(len(lines) - 1, 0)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, as the pinning vector's ``source`` records it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def params_from_table(text: str) -> Params:
    """Recover the :class:`Params` from a table's recorded ``# command:`` line."""
    for line in text.splitlines():
        if line.startswith("# command: "):
            cmd = line.removeprefix("# command: ")
            if not cmd.startswith(COMMAND_PREFIX + " "):
                break
            args = build_parser().parse_args(shlex.split(cmd.removeprefix(COMMAND_PREFIX)))
            if args.cmd != "generate":
                break
            return _params(args)
    msg = "table has no recognised '# command:' line"
    raise GoldenError(msg)


def check_any(path: Path) -> list[str]:
    """Check one golden table: the tables of the ``*-vectors`` modes by their own regeneration.

    The dual tables (ROADMAP 11.2) and the committed FFT table (ROADMAP 8.2) are written by the
    dual-vectors and fft-vectors modes, whose header ``command:`` line is not a ``generate``
    command; they are regenerated and compared byte for byte, as the pin check does.
    """
    if path.name in (dual_vectors.DERIV_TABLE, dual_vectors.COMPOSE_TABLE):
        return dual_vectors.table_findings(path)
    if path.name == fft_vectors.TABLE:
        return fft_vectors.table_findings(path)
    if path.name in rng_vectors.TABLES:
        return rng_vectors.table_findings(path)
    if path.name in interp_register.TABLES:
        return interp_register.table_findings(path)
    if path.name in geom_vectors.TABLES:
        return geom_vectors.table_findings(path)
    return check_table(path)


def check_table(path: Path) -> list[str]:
    """Regenerate ``path`` from its recorded command (dry mode); return the differences.

    The comparison is byte for byte except for the ``# generator_source_sha256:`` line, which
    records the generator that produced the table and stays valid history after a later edit of
    the generator that does not change its output (a refactor). Any change of output, header text
    included, is a difference.
    """
    text = path.read_bytes().decode("utf-8")  # no newline translation: compare bytes
    fresh = generate(params_from_table(text))
    if lsq_vectors.SUBSET_FULL_RE.search(text) is not None:
        # a committed subset of a least-squares table (ROADMAP 7.2): the rows the rule keeps
        return lsq_vectors.subset_findings(str(path), text, fresh)
    recorded = SOURCE_HASH_RE.search(text)
    if recorded is not None:
        fresh = SOURCE_HASH_RE.sub(lambda _m: recorded.group(0), fresh, count=1)
    if fresh == text:
        return []
    old, new = text.splitlines(), fresh.splitlines()
    for i, (a, b) in enumerate(zip(old, new, strict=False), start=1):
        if a != b:
            return [f"{path}:{i}: committed {a!r} != regenerated {b!r}"]
    return [f"{path}: committed {len(old)} lines, regenerated {len(new)}"]


def check_legendre_subset(path: Path, orders: Sequence[int]) -> list[str]:
    """Regenerate the ``gauss_legendre`` header and the rows of ``orders`` only; compare them.

    The fast form of :func:`check_table` for the pytest pin check (TST-006): the header, column
    line included, is compared byte for byte (except the generator hash line, as there) and so
    are the committed rows of each order in ``orders``, which must be orders of the table. The
    full byte-for-byte check stays ``vectors_gen check`` on the file, which CI runs separately.
    """
    text = path.read_bytes().decode("utf-8")
    params = params_from_table(text)
    if params.table != GL_TABLE:
        msg = f"{path.name}: the subset check applies to {GL_TABLE} only, not {params.table}"
        raise GoldenError(msg)
    unknown = sorted(set(orders) - set(quadrature.LEGENDRE_N))
    if unknown:
        msg = f"{path.name}: orders {unknown} are not in the table"
        raise GoldenError(msg)
    fresh = _legendre_text(params, orders)
    recorded = SOURCE_HASH_RE.search(text)
    if recorded is not None:
        fresh = SOURCE_HASH_RE.sub(lambda _m: recorded.group(0), fresh, count=1)
    wanted = {str(n) for n in orders}
    lines = text.splitlines(keepends=True)
    split = next(i for i, ln in enumerate(lines) if not ln.startswith("#")) + 1
    committed = lines[:split] + [ln for ln in lines[split:] if ln.split(",", 1)[0] in wanted]
    old, new = committed, fresh.splitlines(keepends=True)
    if old == new:
        return []
    for a, b in zip(old, new, strict=False):
        if a != b:
            return [f"{path}: committed {a!r} != regenerated {b!r}"]
    return [f"{path}: committed {len(old)} lines of the subset, regenerated {len(new)}"]


#: Least-squares tables whose fast pin check regenerates no row: every problem of
#: ``lsq_trendharm`` has more than 128 rows, so pytest compares its hash pin only and the CI job
#: ``lsq generator`` regenerates it (ROADMAP 7.2).
LSQ_FAST_SKIP = ("lsq_trendharm",)


def check_lsq_fast(path: Path) -> list[str]:
    """Run the fast pin check of a committed least-squares table (ROADMAP 7.2; TST-006).

    Regenerates the header (every ``# problem:`` line included) and the data rows of the problems
    with at most :data:`vectors_gen.lsq_vectors.LARGE_M` rows and of every Cholesky and eigen
    problem, and compares them byte for byte with the committed file (except the generator hash
    line, as :func:`check_table`; the ``# subset...`` lines of a subset are compared by
    :func:`check_table`, which regenerates the whole table). The rows of the larger problems are
    regenerated by ``vectors_gen lsq-verify`` (CI job ``lsq generator``), as the whole of
    :data:`LSQ_FAST_SKIP`; the SHA-256 pin still covers every byte.
    """
    text = path.read_bytes().decode("utf-8")
    params = params_from_table(text)
    if params.table not in LSQ_TABLES:
        msg = f"{path.name}: the fast check applies to the least-squares tables only"
        raise GoldenError(msg)
    if params.table in LSQ_FAST_SKIP:
        return []
    problems = [
        lsq_vectors.parse_problem_line(ln)
        for ln in text.splitlines()
        if ln.startswith("# problem: ")
    ]
    small = {p.name for p in problems if not p.large}
    if len(small) == len(problems):
        with mp.workprec(53):  # nothing large: the whole table is cheap
            return check_table(path)
    with mp.workprec(53):  # the CLI's default precision, which the constructions assume
        fresh = generate_lsq(params, select=small.__contains__)
    recorded = SOURCE_HASH_RE.search(text)
    if recorded is not None:
        fresh = SOURCE_HASH_RE.sub(lambda _m: recorded.group(0), fresh, count=1)
    head = [ln for ln in text.splitlines(keepends=True) if ln.startswith("#")]
    head = [ln for ln in head if not ln.startswith("# subset")]
    fresh_lines = fresh.splitlines(keepends=True)
    fresh_head = [ln for ln in fresh_lines if ln.startswith("#")]
    if head != fresh_head:
        return [f"{path.name}: the header differs from the regenerated header"]
    keep = [
        ln
        for ln in text.splitlines(keepends=True)
        if not ln.startswith("#")
        and (ln.startswith("problem,quantity") or ln.split(",", 1)[0] in small)
    ]
    want = [ln for ln in fresh_lines if not ln.startswith("#")]
    if keep != want:
        for k, (a, b) in enumerate(zip(keep, want, strict=False)):
            if a != b:
                return [f"{path.name}: data row {k}: committed {a!r} != regenerated {b!r}"]
        return [f"{path.name}: {len(keep)} rows of the small problems, regenerated {len(want)}"]
    return []


def find_pins(
    vector_files: Sequence[list[dict[str, Any]]],
) -> dict[str, list[tuple[str, str, Any]]]:
    """Map each golden file name to the pins naming it, as ``(vector id, sha256, value)``.

    A pin is a vector whose ``source`` contains ``tests/vectors/golden/<file>.csv sha256:<hex>``.
    """
    pins: dict[str, list[tuple[str, str, Any]]] = {}
    for vectors in vector_files:
        for vec in vectors:
            for m in PIN_RE.finditer(str(vec.get("source", ""))):
                pins.setdefault(m["file"], []).append((str(vec["id"]), m["sha"], vec["value"]))
    return pins


def pin_findings(  # noqa: PLR0912 - one regeneration rule per table family
    golden_dir: Path,
    vector_files: Sequence[list[dict[str, Any]]],
    *,
    regenerate: bool = True,
    subsets: Mapping[str, Sequence[int]] | None = None,
    lsq_full: bool = False,
) -> list[str]:
    """TST-006 acceptance: every table is pinned once, by hash and row count, and reproducible.

    Checks that each ``*.csv`` under ``golden_dir`` is named by exactly one pinning vector whose
    SHA-256 matches the file's bytes and whose ``value`` is its row count, that every pin names an
    existing table, and (``regenerate``) that re-running the recorded command reproduces the file
    byte for byte (:func:`check_table`). ``subsets`` maps a file name of the ``gauss_legendre``
    table to the orders whose rows are regenerated instead of the whole file
    (:func:`check_legendre_subset`); the hash pin still covers every byte, and the full
    regeneration is ``vectors_gen check``. A least-squares table (ADR-0011, ROADMAP 7.2) gets
    :func:`check_lsq_fast` unless ``lsq_full``: its full regeneration takes minutes (the m = 512
    and m = 12 500 problems) and runs in ``vectors_gen lsq-verify`` (CI job ``lsq generator``),
    as the maintainer decided for the size of those tables (ADR-0011, Evidence).
    """
    pins = find_pins(vector_files)
    tables = sorted(golden_dir.glob("*.csv")) if golden_dir.is_dir() else []
    findings: list[str] = []
    for path in tables:
        named = pins.get(path.name, [])
        if len(named) != 1:
            ids = [vid for vid, _, _ in named]
            findings.append(f"{path.name}: pinned by {len(named)} vectors {ids}, need exactly 1")
            continue
        vid, sha, value = named[0]
        if sha != file_sha256(path):
            findings.append(f"{path.name}: {vid} pins sha256 {sha}, file has {file_sha256(path)}")
        rows = data_rows(path.read_bytes().decode("utf-8"))
        if value != rows:
            findings.append(f"{path.name}: {vid} value {value!r} != row count {rows}")
        if regenerate:
            try:
                if subsets is not None and path.name in subsets:
                    findings += check_legendre_subset(path, subsets[path.name])
                elif path.stem in LSQ_TABLES and not lsq_full:
                    findings += check_lsq_fast(path)
                elif path.name in (dual_vectors.DERIV_TABLE, dual_vectors.COMPOSE_TABLE):
                    # ADR-0013, ROADMAP 11.2: regenerated by the dual-vectors mode (seconds).
                    findings += dual_vectors.table_findings(path)
                elif path.name == fft_vectors.TABLE:
                    # ADR-0015, ROADMAP 8.2: the committed subset, regenerated in seconds.
                    findings += fft_vectors.table_findings(path)
                elif path.name in rng_vectors.TABLES:
                    # ADR-0016, ROADMAP 9.2: regenerated by the rng-vectors mode (seconds).
                    findings += rng_vectors.table_findings(path)
                elif path.name in geom_vectors.TABLES:
                    # ADR-0020, ROADMAP 14.2: regenerated by the geom-vectors mode (seconds).
                    findings += geom_vectors.table_findings(path)
                else:
                    # ADR-0019, ROADMAP 13.2: check_any regenerates the interp tables by the
                    # interp-vectors mode (seconds), every other table by its recorded command.
                    findings += check_any(path)
            except GoldenError as exc:
                findings.append(f"{path.name}: {exc}")
    names = {p.name for p in tables}
    findings += [
        f"{name}: pinned by {[vid for vid, _, _ in pins[name]]} but no such table in {golden_dir}"
        for name in sorted(set(pins) - names)
    ]
    return findings


def closed_form_findings(*, verbose: bool = False) -> list[str]:
    """Recompute every closed form of ``quadrature.toml`` by ``mpmath.quad`` (ADR-0010).

    Each integral is evaluated by tanh-sinh at :data:`quadrature.CLOSED_FORM_DPS` digits and must
    agree with its closed form to :data:`quadrature.CLOSED_FORM_DIGITS` significant digits.
    """
    findings: list[str] = []
    for case in quadrature.closed_forms():
        closed, numeric = quadrature.check_closed_form(case)
        with mp.workdps(quadrature.CLOSED_FORM_DPS):
            rel = abs(numeric - closed) / abs(closed)
            ok = rel <= mp.mpf(10) ** -quadrature.CLOSED_FORM_DIGITS
            if verbose:
                print(f"{case.vector_id}: relative difference {mp.nstr(rel, 3)}")
            if not ok:
                findings.append(
                    f"{case.vector_id}: closed form {mp.nstr(closed, 50)} != quadrature "
                    f"{mp.nstr(numeric, 50)}"
                )
    return findings


def _params(args: argparse.Namespace) -> Params:
    if args.table in UNSAMPLED and (args.rows is not None or args.seed is not None):
        msg = f"{args.table} has no sampled rows: --rows and --seed do not apply"
        raise GoldenError(msg)
    return Params(
        table=args.table,
        rows=DEFAULT_ROWS if args.rows is None else args.rows,
        seed=DEFAULT_SEED if args.seed is None else args.seed,
        prec=args.prec,
        check_prec=args.check_prec,
        digits=args.digits,
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(prog="vectors_gen", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list the tables")
    gen = sub.add_parser("generate", help="generate one table")
    gen.add_argument("table", choices=TABLES)
    gen.add_argument(
        "--rows",
        type=int,
        help=f"sampled rows, plus edges (default {DEFAULT_ROWS}; not for {', '.join(UNSAMPLED)})",
    )
    gen.add_argument(
        "--seed", type=int, help=f"base seed (default {DEFAULT_SEED}; not for unsampled tables)"
    )
    gen.add_argument("--prec", type=int, default=DEFAULT_PREC, help="working precision, bits")
    gen.add_argument("--check-prec", type=int, default=DEFAULT_CHECK_PREC, help="check, bits")
    gen.add_argument("--digits", type=int, default=DEFAULT_DIGITS, help="significant digits")
    gen.add_argument("--out", type=Path, help="output file (default: standard output)")
    chk = sub.add_parser("check", help="regenerate tables from their header and compare")
    chk.add_argument("paths", nargs="+", type=Path)
    sub.add_parser(
        "closed-forms", help="check every closed form of quadrature.toml by mpmath quadrature"
    )
    model = sub.add_parser(
        "lsq-model", help="run the ADR-0011 calibration model (one line per run)"
    )
    model.add_argument("--only", default="", help="run only ids containing this substring")
    model.add_argument("--small", action="store_true", help="the pytest subset of problems")
    nist_p = sub.add_parser(
        "lsq-nist", help="verify and certificate-check the committed NIST StRD data sets"
    )
    nist_p.add_argument(
        "--download-check",
        action="store_true",
        help="also download each file from NIST and compare it with its pin (network)",
    )
    appx = sub.add_parser("lsq-appendix-a", help="numerical check of ADR-0011 Appendix A")
    appx.add_argument("--quick", action="store_true", help="the smaller pytest matrices")
    sub.add_parser("lsq-figures", help="recompute ADR-0011's stated figures")
    verify = sub.add_parser(
        "lsq-verify", help="generate every least-squares table and run every lsq check"
    )
    verify.add_argument("--small", action="store_true", help="the pytest subset")
    subset = sub.add_parser(
        "lsq-subset", help="write the committed form of a full least-squares table (ROADMAP 7.2)"
    )
    subset.add_argument("full", type=Path, help="a full table from `generate lsq_*`")
    subset.add_argument("--out", type=Path, help="output file (default: standard output)")
    vec = sub.add_parser(
        "lsq-vectors", help="assemble tests/vectors/least-squares.toml (ROADMAP 7.2)"
    )
    vec.add_argument(
        "--generated-by",
        required=True,
        action="append",
        help="tools/vectors_gen@<commit> of the generator that produced the tables; repeat as "
        "<table>=tools/vectors_gen@<commit> for a table that another commit's generator produced",
    )
    vec.add_argument(
        "--tables",
        type=Path,
        default=lsq_vectors.GOLDEN_DIR,
        help="directory of the ten tables, full or committed (default: tests/vectors/golden)",
    )
    vec.add_argument("--out", type=Path, help="output file (default: standard output)")
    ode_cli.add_parsers(sub)
    dual_cli.add_parsers(sub)
    fft_cli.add_parsers(sub)
    rng_cli.add_parsers(sub)
    interp_cli.add_parsers(sub)
    geom_cli.add_parsers(sub)
    battery_cli.add_parsers(sub)
    harness_cli.add_parsers(sub)
    rust = sub.add_parser(
        "rust-kronrod", help="write the Rust double-word Kronrod tables from the reference table"
    )
    rust.add_argument("reference", type=Path, help=f"the {GK_TABLE} reference table (CSV)")
    dest = rust.add_mutually_exclusive_group()
    dest.add_argument("--out", type=Path, help="output file (default: standard output)")
    dest.add_argument("--check", type=Path, help="compare a committed Rust file (dry mode)")
    return parser


def _rust_kronrod(args: argparse.Namespace) -> list[str]:
    """Write (or, with ``--check``, compare) the Rust Kronrod tables; return the differences."""
    if args.check is not None:
        return kronrod_rust.check(args.reference, args.check, source_sha256())
    text = kronrod_rust.render(args.reference.read_bytes().decode("utf-8"), source_sha256())
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_bytes(text.encode("utf-8"))
    return []


def lsq_model_runs(
    *, only: str = "", small: bool = False, verbose: bool = True
) -> tuple[list[str], list[tuple[lsq_tables.Registered, lsq_tables.Run]]]:
    """Run the calibration model on every registered run; findings (underflow, overflow, D)."""
    runs = []
    for reg in lsq_tables.registered_runs(small=small):
        if only not in reg.run_id:
            continue
        run = lsq_tables.execute(reg)
        runs.append((reg, run))
        if verbose:
            print(lsq_tables.format_run(reg, run), flush=True)
    found = lsq_tables.underflow_findings(runs) + lsq_tables.equilibration_findings(runs)
    return found, runs


def lsq_model_findings(*, only: str = "", small: bool = False, verbose: bool = True) -> list[str]:
    """Run the calibration model on every registered run; return the findings."""
    return lsq_model_runs(only=only, small=small, verbose=verbose)[0]


def lsq_nist_findings(*, verbose: bool = True, download_check: bool = False) -> list[str]:
    """Check every committed StRD file (pinned SHA-256) and every certified value.

    ``download_check`` also downloads each file and compares it with its pin (network).
    """
    findings: list[str] = []
    for ds in lsq_nist.DATASETS:
        if download_check:
            findings += lsq_nist.download_check(ds)
        chk = lsq_nist.certificate_check(ds, lsq_nist.load(ds).decode("utf-8"))
        findings += chk.failures
        if verbose:
            state = "ok" if not chk.failures else "FAILED"
            print(f"{ds.name}: sha256 {ds.sha256}; {chk.checked} certified values {state}; "
                  f"QR at 256 bits equal to the exact solution to 45 digits: "
                  f"{chk.qr_digits_agree}", flush=True)  # fmt: skip
    return findings


def lsq_appendix_findings(*, quick: bool, verbose: bool = True) -> list[str]:
    """ADR-0011 Appendix A, numerically: every observed/bound ratio below 1."""
    return lsq_appendix_worst(quick=quick, verbose=verbose)[0]


def lsq_appendix_worst(*, quick: bool, verbose: bool = True) -> tuple[list[str], dict[str, float]]:
    """Run the Appendix A check; return the findings and the worst ratios."""
    results, worst = lsq_appendix.run(quick=quick)
    if verbose:
        for name, r in results:
            print(f"{name}: " + ", ".join(f"{k} {v:.3g}" for k, v in r.items()), flush=True)
        print("worst observed/bound: " + ", ".join(f"{k} {v:.3g}" for k, v in worst.items()))
    return [f"Appendix A: {k} ratio {v:.3g} >= 1" for k, v in worst.items() if v >= 1], worst


def lsq_verify_findings(*, small: bool) -> list[str]:
    """Every least-squares check of ROADMAP 7.1 (the CI step runs the full form)."""
    findings = lsq_nist_findings()
    computed = lsq_figures.cheap_values()
    found, worst = lsq_appendix_worst(quick=small)
    findings += found
    computed |= lsq_figures.appendix_values(worst, quick=small)
    if not small:
        computed |= lsq_figures.appendix_values(lsq_appendix_worst(quick=True)[1], quick=True)
    found, runs = lsq_model_runs(small=small, verbose=False)
    findings += found
    if not small:
        computed |= lsq_figures.ops_values(runs)
    # the full form checks every figure ADR-0011 quotes from the generator
    findings += lsq_figures.findings(computed, require_all=not small)
    committed: dict[str, str] = {}
    full_tables: dict[str, str] = {}
    for table in LSQ_TABLES:
        params = Params(table=table)
        try:
            with mp.workprec(53):  # the command line's precision, which some references assume
                text = generate_lsq(params, small=small)
        except GoldenError as exc:
            findings.append(f"{table}: {exc}")
            continue
        print(f"{table}: {data_rows(text)} rows, all references agree", flush=True)
        if not small:
            full_tables[table] = text
            findings += _committed_lsq_findings(table, text, committed)
    if not small:
        findings += _vector_file_findings(runs, committed, full_tables)
    return findings


def _committed_lsq_findings(table: str, full: str, committed: dict[str, str]) -> list[str]:
    """ROADMAP 7.2: the committed table is exactly the rule's rows of the regenerated full table.

    Records the committed form of the regenerated table (with the committed generator hash line)
    in ``committed``, for the vector file's pins.
    """
    path = lsq_vectors.GOLDEN_DIR / f"{table}.csv"
    if not path.is_file():
        return [f"{table}: not committed under {GOLDEN_REL}"]
    text = path.read_bytes().decode("utf-8")
    findings = lsq_vectors.subset_findings(path.name, text, full)
    fresh = lsq_vectors.subset_text(full)
    recorded = SOURCE_HASH_RE.search(text)
    if recorded is not None:
        fresh = SOURCE_HASH_RE.sub(lambda _m: recorded.group(0), fresh, count=1)
    committed[table] = fresh
    rows, sha = lsq_vectors.data_rows(full), lsq_vectors.content_sha256(full)
    kind = " (subset)" if lsq_vectors.SUBSET_FULL_RE.search(fresh) else " (whole)"
    print(f"{table}: full table {rows} rows, content sha256 {sha}; committed "
          f"{data_rows(fresh)} rows{kind}", flush=True)  # fmt: skip
    return findings


def _vector_file_findings(
    runs: Sequence[tuple[lsq_tables.Registered, lsq_tables.Run]],
    committed: Mapping[str, str],
    full_tables: Mapping[str, str],
) -> list[str]:
    """ROADMAP 7.2: tests/vectors/least-squares.toml regenerated from every run, byte for byte.

    The model's outputs are then checked against the error rows with the full tables' references
    (the committed subsets lack those of the problems not sampled).
    """
    path = lsq_vectors.VECTOR_FILE
    if not path.is_file() or set(committed) != set(LSQ_TABLES):
        return [f"{path.name}: missing, or a table is missing"]
    text = path.read_bytes().decode("utf-8")
    try:
        ctx = lsq_vectors.Context(
            lsq_vectors.model_sha256(), lsq_vectors.committed_generated_by(text)
        )
        rows = lsq_vectors.all_rows(runs, committed, ctx)
    except lsq_vectors.VectorError as exc:
        return [f"{path.name}: {exc}"]
    fresh = lsq_vectors.render(rows)
    found = lsq_vectors.toml_findings(text, fresh)
    print(f"{path.name}: {len(rows)} rows regenerated", flush=True)
    # the model's own outputs within every registered error row (a sanity check, not a test of
    # the Rust: no bound or target may already fail in the model's arithmetic)
    by_id = {str(row["id"]): row for row in rows}
    tables = {name: lsq_vectors.parse_table(t) for name, t in full_tables.items()}
    for reg, run in runs:
        found += lsq_vectors.model_findings(reg, run, tables, by_id)
    print(f"{path.name}: the model's outputs checked against the error rows", flush=True)
    return found


def lsq_vectors_text(generated_by: Sequence[str], tables: Path) -> str:
    """Assemble tests/vectors/least-squares.toml from every model run and the tables in ``tables``.

    ``tables`` holds the ten tables, full or in their committed form (the rows do not depend on
    which: the subset keeps every reference they read).
    """
    committed = {}
    for table in LSQ_TABLES:
        text = (tables / f"{table}.csv").read_bytes().decode("utf-8")
        committed[table] = lsq_vectors.subset_text(text)
    _, runs = lsq_model_runs(verbose=False)
    ctx = lsq_vectors.Context(
        lsq_vectors.model_sha256(), lsq_vectors.generated_by_map(generated_by, LSQ_TABLES)
    )
    return lsq_vectors.render(lsq_vectors.all_rows(runs, committed, ctx))


def _lsq_command(args: argparse.Namespace) -> list[str]:
    """Run one of the ``lsq-*`` commands of ROADMAP 7.1; return the findings."""
    if args.cmd == "lsq-model":
        return lsq_model_findings(only=args.only, small=args.small)
    if args.cmd == "lsq-nist":
        return lsq_nist_findings(download_check=args.download_check)
    if args.cmd == "lsq-appendix-a":
        return lsq_appendix_findings(quick=args.quick)
    if args.cmd == "lsq-figures":
        for line in lsq_figures.render(lsq_figures.cheap_values()):
            print(line)
        return []
    if args.cmd in ("lsq-subset", "lsq-vectors"):
        if args.cmd == "lsq-subset":
            text = lsq_vectors.subset_text(args.full.read_bytes().decode("utf-8"))
        else:
            text = lsq_vectors_text(args.generated_by, args.tables)
        if args.out is None:
            sys.stdout.write(text)
        else:
            args.out.write_bytes(text.encode("utf-8"))
        return []
    return lsq_verify_findings(small=args.small)


def _prefixed_command(args: argparse.Namespace) -> list[str]:  # noqa: PLR0911
    """Run a prefixed mode (lsq, ode, dual, fft, rng, interp, geom, battery or harness).

    Return the findings.
    """
    if args.cmd.startswith("ode-"):
        check_mpmath()
        return ode_cli.run(args, source_sha256())
    if args.cmd.startswith("dual-"):
        check_mpmath()
        return dual_cli.run(args, source_sha256())
    if args.cmd.startswith("fft-"):
        check_mpmath()
        return fft_cli.run(args, source_sha256())
    if args.cmd.startswith("rng-"):
        check_mpmath()
        return rng_cli.run(args, source_sha256())
    if args.cmd.startswith("interp-"):
        check_mpmath()
        return interp_cli.run(args, source_sha256())
    if args.cmd.startswith("geom-"):
        check_mpmath()
        return geom_cli.run(args, source_sha256())
    if args.cmd.startswith("battery-"):
        check_mpmath()
        return battery_cli.run(args, source_sha256())
    if args.cmd.startswith("harness-"):
        return harness_cli.run(args, source_sha256())
    return _lsq_command(args)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "list":
            for name, spec in SPECS.items():
                print(f"{name}: {spec.function}; domain {spec.domain}")
            cases = ", ".join(c.case for c in roots.TABLE_CASES)
            print(f"{ROOTS_TABLE}: roots of APS 1995 Table I problems ({cases}); no sampling")
            pairs = ", ".join(f"G{n}K{2 * n + 1}" for n in quadrature.KRONROD_N)
            print(f"{GK_TABLE}: Gauss-Kronrod pairs {pairs} on [-1, 1]; no sampling")
            first, last = quadrature.LEGENDRE_N[0], quadrature.LEGENDRE_N[-1]
            print(f"{GL_TABLE}: Gauss-Legendre nodes and weights, n = {first}..{last}; no sampling")
            for table in LSQ_TABLES:
                print(f"{table}: {lsq_tables.DESCRIPTION[table]}; committed in ROADMAP 7.2")
            print(f"{FIXED_TABLE}: fixed-point references, exact rationals (ADR-0007); no options")
            print(
                "ode_tableaus, ode_references: ODE coefficients and references (ADR-0012, "
                "ROADMAP 10.1; modes ode-tableaus, ode-references, ode-model, ode-verify); "
                "tests/vectors/ode.toml by mode ode-vectors (ROADMAP 10.2)"
            )
            print(
                "dual derivative tables: per-operation exact derivatives and weights (ADR-0013, "
                "ROADMAP 11.1; modes dual-tables, dual-model, dual-compose, dual-conventions, "
                "dual-verify); tests/vectors/dual.toml, dual_derivatives.csv and "
                "dual_compositions.csv by mode dual-vectors (ROADMAP 11.2)"
            )
            print(
                "fft golden DFTs, plans and calibration model (ADR-0015, ROADMAP 8.1; modes "
                "fft-tables, fft-plans, fft-model, fft-bounds, fft-verify); tests/vectors/fft.toml "
                "and fft_transforms.csv by mode fft-vectors (ROADMAP 8.2)"
            )
            print(
                "rng known answers, cross-checks and models (ADR-0016, ROADMAP 9.1; modes "
                "rng-kat, rng-streams, rng-keys, rng-conversions, rng-integers, rng-normal, "
                "rng-verify); tests/vectors/rng.toml, rng_uniforms.csv, rng_integers.csv and "
                "rng_normals.csv by mode rng-vectors (ROADMAP 9.2)"
            )
            print(
                "interp cases, bounds, enclosures, behaviour and truncation (ADR-0019, ROADMAP "
                "13.1; modes interp-cases, interp-bounds, interp-behaviour, interp-truncation, "
                "interp-entry-checks, interp-verify); tests/vectors/interp.toml, interp_cases.csv "
                "and interp_behaviour.csv by mode interp-vectors (ROADMAP 13.2)"
            )
            print(
                "geom error model of ADR-0020 (ROADMAP 14.1; modes geom-bounds, "
                "geom-conventions, geom-dot2, geom-model, geom-sources, geom-verify); "
                "tests/vectors/geom.toml, geom_cases.csv, geom_behaviour.csv and geom_dual.csv "
                "by mode geom-vectors (ROADMAP 14.2)"
            )
            print(
                "vector-harness parser edge cases, digest primitives and recipes (ADR-0018, "
                "ROADMAP 3.1a; modes harness-parsers, harness-frames, harness-inputs, "
                "harness-verify); tests/vectors/vectors-harness.toml in ROADMAP 3.1b"
            )
            return 0
        if args.cmd == "generate":
            text = generate(_params(args))
            if args.out is None:
                sys.stdout.write(text)
            else:
                args.out.write_bytes(text.encode("utf-8"))
            return 0
        if args.cmd == "closed-forms":
            findings = closed_form_findings(verbose=True)
        elif args.cmd == "rust-kronrod":
            findings = _rust_kronrod(args)
        elif args.cmd.startswith(
            ("lsq-", "ode-", "dual-", "fft-", "rng-", "interp-", "geom-", "battery-", "harness-")
        ):
            findings = _prefixed_command(args)
        else:
            findings = [f for p in args.paths for f in check_any(p)]
    except (
        GoldenError,
        kronrod_rust.RustTableError,
        lsq_nist.NistError,
        lsq_vectors.VectorError,
        ArithmeticError,
        OSError,
    ) as exc:
        print(f"vectors_gen: {exc}", file=sys.stderr)
        return 2
    for f in findings:
        print(f"vectors_gen: {f}", file=sys.stderr)
    return 1 if findings else 0
