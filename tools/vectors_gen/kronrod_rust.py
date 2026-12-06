# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Rust double-word Gauss-Kronrod tables from the 45-digit references (ADR-0010, NUM-016).

ADR-0010 (option B1) commits the Gauss-Kronrod pairs to ``ferro-fidelity-quad`` as normalised
double-word pairs, each "the normalised double-word pair nearest to a 45-digit reference"
(QUAD-GK-TABLE-ROUNDING). This module turns the reference table ``gauss_kronrod`` (a
``ferro-fidelity-golden-csv/1`` file written by :mod:`vectors_gen.golden`) into that Rust source:
every decimal entry is read as an exact rational (:class:`fractions.Fraction`), ``hi`` is the
binary64 nearest it and ``lo`` the binary64 nearest the remainder (both correctly rounded integer
divisions), so ``|lo| <= ulp(hi)/2`` and ``hi + lo`` is within 2^-106 relative of the reference.
The header of the Rust file records the reference table's SHA-256, the command and the generator's
source hash. Usage (from ``tools/``)::

    uv run python -m vectors_gen rust-kronrod REF --out RS
    uv run python -m vectors_gen rust-kronrod REF --check RS

with ``REF = ../tests/vectors/golden/gauss_kronrod.csv`` and
``RS = ../crates/ferro-fidelity-quad/src/kronrod_tables.rs``.

The Rust file is committed with the crate (ROADMAP 6.2), after the reference table it is made
from (TST-006).
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

DW = tuple[float, float]
RUST_OUT_REL = "crates/ferro-fidelity-quad/src/kronrod_tables.rs"
REFERENCE_REL = "tests/vectors/golden/gauss_kronrod.csv"
DIGIT_GROUP = 3
RUST_HASH_RE = re.compile(r"^//! \* generator_source_sha256: [0-9a-f]{64}$", re.MULTILINE)
COLUMNS = ["pair", "n", "index", "node", "complement", "kronrod_weight", "gauss_weight"]


class RustTableError(ValueError):
    """The reference table cannot be read or the Rust file does not match it."""


def double_word(decimal: str) -> DW:
    """``(hi, lo)`` nearest the decimal string: hi nearest the value, lo nearest the remainder."""
    exact = Fraction(decimal)
    hi = float(exact)  # Fraction -> float is a correctly rounded integer division
    lo = float(exact - Fraction(hi))
    return hi, lo


def rust_float(x: float) -> str:
    """Return a Rust literal for x: the shortest round-trip digits, grouped by underscores.

    The same rendering as ``tools/gamma_coeffs.py`` (repeated here so that this package's
    source hash covers it).
    """
    if x == 0.0:
        return "-0.0" if str(x).startswith("-") else "0.0"
    text = repr(x)
    sign = "-" if text.startswith("-") else ""
    mant, _, exp = text.lstrip("-").partition("e")
    ip, _, fp = mant.partition(".")
    fp = fp or "0"
    left = [ip[max(0, i - DIGIT_GROUP) : i] for i in range(len(ip), 0, -DIGIT_GROUP)]
    right = [fp[i : i + DIGIT_GROUP] for i in range(0, len(fp), DIGIT_GROUP)]
    lit = f"{sign}{'_'.join(reversed(left))}.{'_'.join(right)}"
    if exp:
        lit += f"e{int(exp)}"
    return lit


@dataclass
class PairRows:
    """The decimal entries of one pair, in table order."""

    name: str
    n: int
    nodes: list[str] = field(default_factory=list)
    complements: list[str] = field(default_factory=list)
    kronrod: list[str] = field(default_factory=list)
    gauss: list[str] = field(default_factory=list)


def parse_reference(text: str) -> list[PairRows]:
    """Read the pairs of a ``gauss_kronrod`` reference table, checking its structure."""
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if not lines or lines[0].split(",") != COLUMNS:
        msg = f"not a gauss_kronrod reference table (columns {COLUMNS})"
        raise RustTableError(msg)
    pairs: list[PairRows] = []
    for row in csv.DictReader(io.StringIO("\n".join(lines))):
        n, index = int(row["n"]), int(row["index"])
        if not pairs or pairs[-1].name != row["pair"]:
            pairs.append(PairRows(row["pair"], n))
        p = pairs[-1]
        if row["pair"] != f"G{n}K{2 * n + 1}" or p.n != n or index != len(p.nodes):
            msg = f"row {row} out of order"
            raise RustTableError(msg)
        p.nodes.append(row["node"])
        p.complements.append(row["complement"])
        p.kronrod.append(row["kronrod_weight"])
        if (row["gauss_weight"] != "") != (index % 2 == 1):
            msg = f"row {row}: a Gauss weight belongs exactly to the odd indices"
            raise RustTableError(msg)
        if row["gauss_weight"]:
            p.gauss.append(row["gauss_weight"])
    for p in pairs:
        if len(p.nodes) != 2 * p.n + 1:
            msg = f"{p.name}: {len(p.nodes)} nodes, need {2 * p.n + 1}"
            raise RustTableError(msg)
    return pairs


def _array(w: Callable[[str], object], name: str, doc: str, entries: list[str]) -> None:
    w(f"/// {doc}\n")
    w(f"pub(crate) const {name}: [(f64, f64); {len(entries)}] = [\n")
    for e in entries:
        hi, lo = double_word(e)
        w(f"    ({rust_float(hi)}, {rust_float(lo)}),\n")
    w("];\n")


def render(reference_text: str, source_sha: str) -> str:
    """Return the Rust source for the reference table text."""
    pairs = parse_reference(reference_text)
    ref_sha = hashlib.sha256(reference_text.encode("utf-8")).hexdigest()
    out = io.StringIO()
    w = out.write
    # REUSE-IgnoreStart (these lines write the header of the generated file)
    w("// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute\n")
    w("// SPDX-License-Identifier: Apache-2.0\n")
    # REUSE-IgnoreEnd
    w("//! Gauss-Kronrod tables of ADR-0010 (NUM-016), generated by `tools/vectors_gen`\n")
    w(f"//! (`rust-kronrod`) from the reference table `{REFERENCE_REL}`;\n")
    w("//! never edit by hand.\n")
    w("//!\n")
    w("//! Every entry is a double word `(hi, lo)`: `hi` is the binary64 nearest the 45-digit\n")
    w("//! reference and `lo` the binary64 nearest the remainder, both rounded exactly, so\n")
    w("//! `|lo| <= ulp(hi)/2` and `hi + lo` is within 2^-106 relative of the reference.\n")
    w("//! f64 uses the leading words. Nodes ascend in (-1, 1); the complements are `1 - |x|`;\n")
    w("//! the Gauss weights belong to the odd-indexed nodes (0-based), the Gauss nodes.\n")
    w("//!\n")
    w(f"//! * reference: `{REFERENCE_REL}` sha256:{ref_sha}\n")
    w(
        "//! * command: `cd tools && uv run python -m vectors_gen rust-kronrod "
        f"../{REFERENCE_REL} --out ../{RUST_OUT_REL}`\n"
    )
    w(f"//! * generator_source_sha256: {source_sha}\n")
    for p in pairs:
        m = 2 * p.n + 1
        w("\n")
        _array(w, f"{p.name}_NODES", f"{p.name}: the {m} Kronrod nodes, ascending.", p.nodes)
        w("\n")
        _array(w, f"{p.name}_COMPLEMENTS", f"{p.name}: `1 - |x|` for each node.", p.complements)
        w("\n")
        _array(w, f"{p.name}_KRONROD_WEIGHTS", f"{p.name}: the Kronrod weights.", p.kronrod)
        w("\n")
        _array(
            w,
            f"{p.name}_GAUSS_WEIGHTS",
            f"{p.name}: the {p.n} Gauss weights, on the nodes of odd index.",
            p.gauss,
        )
    return out.getvalue()


def check(reference: Path, rust: Path, source_sha: str) -> list[str]:
    """Regenerate the Rust file from ``reference`` and compare (all but the generator hash)."""
    fresh = render(reference.read_bytes().decode("utf-8"), source_sha)
    text = rust.read_bytes().decode("utf-8")
    recorded = RUST_HASH_RE.search(text)
    if recorded is not None:
        fresh = RUST_HASH_RE.sub(lambda _m: recorded.group(0), fresh, count=1)
    if fresh == text:
        return []
    for i, (a, b) in enumerate(zip(text.splitlines(), fresh.splitlines(), strict=False), 1):
        if a != b:
            return [f"{rust}:{i}: committed {a!r} != regenerated {b!r}"]
    return [f"{rust}: committed and regenerated files differ in length"]
