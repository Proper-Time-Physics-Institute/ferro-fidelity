# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Golden-table generator for the special functions of ADR-0008 and the roots of ADR-0009 (TST-006).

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
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shlex
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath
from mpmath import mp

from vectors_gen import roots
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
# (at most 5e-45 |d| < 2^-147.4 |d|), so the interval contains the unrounded root, and it is 2^-42
# of the double-double resolution EPSILON |d| = 2^-104 |d| (ADR-0009).
ROOTS_EPS_LOG2 = -146
TABLES = (*sorted(SPECS), ROOTS_TABLE)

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
        if self.table == ROOTS_TABLE and (self.rows, self.seed) != (DEFAULT_ROWS, DEFAULT_SEED):
            msg = f"{ROOTS_TABLE} has no sampled rows: --rows and --seed do not apply"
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
        if self.table == ROOTS_TABLE:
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


def check_table(path: Path) -> list[str]:
    """Regenerate ``path`` from its recorded command (dry mode); return the differences.

    The comparison is byte for byte except for the ``# generator_source_sha256:`` line, which
    records the generator that produced the table and stays valid history after a later edit of
    the generator that does not change its output (a refactor). Any change of output, header text
    included, is a difference.
    """
    text = path.read_bytes().decode("utf-8")  # no newline translation: compare bytes
    fresh = generate(params_from_table(text))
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


def pin_findings(
    golden_dir: Path,
    vector_files: Sequence[list[dict[str, Any]]],
    *,
    regenerate: bool = True,
) -> list[str]:
    """TST-006 acceptance: every table is pinned once, by hash and row count, and reproducible.

    Checks that each ``*.csv`` under ``golden_dir`` is named by exactly one pinning vector whose
    SHA-256 matches the file's bytes and whose ``value`` is its row count, that every pin names an
    existing table, and (``regenerate``) that re-running the recorded command reproduces the file
    byte for byte (:func:`check_table`).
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
                findings += check_table(path)
            except GoldenError as exc:
                findings.append(f"{path.name}: {exc}")
    names = {p.name for p in tables}
    findings += [
        f"{name}: pinned by {[vid for vid, _, _ in pins[name]]} but no such table in {golden_dir}"
        for name in sorted(set(pins) - names)
    ]
    return findings


def _params(args: argparse.Namespace) -> Params:
    if args.table == ROOTS_TABLE and (args.rows is not None or args.seed is not None):
        msg = f"{ROOTS_TABLE} has no sampled rows: --rows and --seed do not apply"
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
        "--rows", type=int, help=f"sampled rows, plus edges (default {DEFAULT_ROWS}; not for roots)"
    )
    gen.add_argument("--seed", type=int, help=f"base seed (default {DEFAULT_SEED}; not for roots)")
    gen.add_argument("--prec", type=int, default=DEFAULT_PREC, help="working precision, bits")
    gen.add_argument("--check-prec", type=int, default=DEFAULT_CHECK_PREC, help="check, bits")
    gen.add_argument("--digits", type=int, default=DEFAULT_DIGITS, help="significant digits")
    gen.add_argument("--out", type=Path, help="output file (default: standard output)")
    chk = sub.add_parser("check", help="regenerate tables from their header and compare")
    chk.add_argument("paths", nargs="+", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "list":
            for name, spec in SPECS.items():
                print(f"{name}: {spec.function}; domain {spec.domain}")
            cases = ", ".join(c.case for c in roots.TABLE_CASES)
            print(f"{ROOTS_TABLE}: roots of APS 1995 Table I problems ({cases}); no sampling")
            return 0
        if args.cmd == "generate":
            text = generate(_params(args))
            if args.out is None:
                sys.stdout.write(text)
            else:
                args.out.write_bytes(text.encode("utf-8"))
            return 0
        findings = [f for p in args.paths for f in check_table(p)]
    except GoldenError as exc:
        print(f"vectors_gen: {exc}", file=sys.stderr)
        return 2
    for f in findings:
        print(f"vectors_gen: {f}", file=sys.stderr)
    return 1 if findings else 0
