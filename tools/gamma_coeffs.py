# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Generator of the constant table of ln Gamma in ferro-fidelity-special (ADR-0008, TST-006).

ADR-0008 (table (b), row 5) has the coefficients of ln Gamma "produced once by a committed mpmath
generator that lands with the implementation". This script is that generator. It writes
``crates/ferro-fidelity-special/src/gamma_coeffs.rs``, a Rust source file of double-word
constants ``(hi, lo)`` (``hi`` the binary64 nearest the value, ``lo`` the binary64 nearest the
remainder, both rounded exactly from the mpmath value through ``fractions.Fraction``):

* ``ONE_MINUS_EULER_GAMMA``: ``1 - gamma``, the coefficient of ``z`` in DLMF 5.7.3;
* ``ZETA_SERIES``: ``(-1)^k (zeta(k) - 1)/k`` for ``k = 2, ..., 53``, the 52 coefficients of
  ``z^k`` in DLMF 5.7.3 (each rounded once as a quotient, so that the Rust code does not divide);
  for ``|z| <= 1/2`` the neglected tail is below ``2^-113`` (checked here);
* ``STIRLING``: ``B_2k/(2k(2k - 1))`` for ``k = 1, ..., 15``, the coefficients of
  ``z^-(2k - 1)`` in DLMF 5.11.1; the first neglected term is below ``2^-110`` at ``z = 20``
  (checked here), and bounds the remainder for real positive ``z`` (DLMF 5.11(ii));
* ``HALF_LN_2PI``: ``ln(2 pi)/2`` of DLMF 5.11.1.

mpmath (BSD-3-Clause, pinned in ``tools/pyproject.toml`` and checked at run time) is used as a
black box through its public API (``zeta``, ``euler``, ``bernoulli``, ``log``, ``pi``); its
source is not read (clean room, ADR-0004). Every value is computed at 256 bits and again at
384 bits, and generation fails unless both give the same double word. The header of the
generated file records the tool, its version, both precisions, the command and the SHA-256 of
this script; ``tools/tests/test_gamma_coeffs.py`` regenerates the file and compares it byte for
byte with the committed one.

Usage (from ``tools/``)::

    uv run python gamma_coeffs.py --out ../crates/ferro-fidelity-special/src/gamma_coeffs.rs
    uv run python gamma_coeffs.py --check ../crates/ferro-fidelity-special/src/gamma_coeffs.rs
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath
from mpmath import mp

PINNED_MPMATH = "1.4.1"
PREC = 256
CHECK_PREC = 384
ZETA_FIRST = 2
ZETA_LAST = 53
STIRLING_TERMS = 15
# Truncation targets recorded in ADR-0008 / SPECIAL-DD-LNGAMMA-ERR (log2 of the bound).
ZETA_TAIL_LOG2_MAX = -110
STIRLING_TAIL_LOG2_MAX = -110
STIRLING_FROM = 20
ZETA_Z_MAX = Fraction(1, 2)
TAIL_TERMS = 400
SCRIPT = Path(__file__).resolve()
OUT_REL = "crates/ferro-fidelity-special/src/gamma_coeffs.rs"
COMMAND = f"cd tools && uv run python gamma_coeffs.py --out ../{OUT_REL}"
DIGIT_GROUP = 3
MAX_WIDTH = 100  # rustfmt.toml

DW = tuple[float, float]
# An mpmath real (mpmath.mpf); mpmath has no type information.
MpReal = Any


class CoeffError(RuntimeError):
    """The table cannot be generated (unpinned tool or a failed check)."""


def script_sha256() -> str:
    """SHA-256 of this script's bytes."""
    return hashlib.sha256(SCRIPT.read_bytes()).hexdigest()


def to_fraction(v: MpReal) -> Fraction:
    """Return the exact value of an mpmath real (``man_exp`` holds the magnitude only)."""
    man, exp = v.man_exp  # no arithmetic here: it would round at the current precision
    magnitude = Fraction(int(man)) * (Fraction(2) ** int(exp))
    return -magnitude if v < 0 else magnitude


def double_word(v: MpReal) -> DW:
    """``(hi, lo)``: hi the binary64 nearest v, lo the binary64 nearest v - hi (exact rounding)."""
    exact = to_fraction(v)
    hi = float(exact)
    lo = float(exact - Fraction(hi))
    return hi, lo


def _zeta_coeff(k: int) -> MpReal:
    return (-1) ** k * (mp.zeta(k) - 1) / k


def _stirling_coeff(k: int) -> MpReal:
    return mp.bernoulli(2 * k) / (2 * k * (2 * k - 1))


def values() -> dict[str, list[MpReal]]:
    """Return the table at the current mpmath precision."""
    return {
        "ONE_MINUS_EULER_GAMMA": [1 - mp.euler],
        "ZETA_SERIES": [_zeta_coeff(k) for k in range(ZETA_FIRST, ZETA_LAST + 1)],
        "STIRLING": [_stirling_coeff(k) for k in range(1, STIRLING_TERMS + 1)],
        "HALF_LN_2PI": [mp.log(2 * mp.pi) / 2],
    }


def tails() -> tuple[float, float]:
    """log2 of the neglected tails: DLMF 5.7.3 at |z| = 1/2, DLMF 5.11.1's next term at z = 20."""
    z = mp.mpf(ZETA_Z_MAX.numerator) / ZETA_Z_MAX.denominator
    zeta_tail = mp.fsum(
        abs(_zeta_coeff(k)) * z**k for k in range(ZETA_LAST + 1, ZETA_LAST + 1 + TAIL_TERMS)
    )
    k = STIRLING_TERMS + 1
    stirling_next = abs(_stirling_coeff(k)) / mp.mpf(STIRLING_FROM) ** (2 * k - 1)
    return float(mp.log(zeta_tail, 2)), float(mp.log(stirling_next, 2))


def table() -> dict[str, list[DW]]:
    """Return the double words, computed at PREC and confirmed at CHECK_PREC."""
    if mpmath.__version__ != PINNED_MPMATH:
        msg = f"mpmath {mpmath.__version__} found; the generator is pinned to {PINNED_MPMATH}"
        raise CoeffError(msg)
    out: dict[str, list[DW]] = {}
    with mp.workprec(PREC):
        work = {name: [double_word(v) for v in vs] for name, vs in values().items()}
        zeta_tail, stirling_next = tails()
    with mp.workprec(CHECK_PREC):
        check = {name: [double_word(v) for v in vs] for name, vs in values().items()}
    for name, words in work.items():
        if words != check[name]:
            msg = f"{name}: the {PREC}-bit and {CHECK_PREC}-bit double words differ"
            raise CoeffError(msg)
        out[name] = words
    if zeta_tail >= ZETA_TAIL_LOG2_MAX or stirling_next >= STIRLING_TAIL_LOG2_MAX:
        msg = f"truncation not below target: 2^{zeta_tail:.2f}, 2^{stirling_next:.2f}"
        raise CoeffError(msg)
    return out


def rust_float(x: float) -> str:
    """Return a Rust literal for x: the shortest round-trip digits, grouped by underscores."""
    if x == 0.0:
        return "-0.0" if str(x).startswith("-") else "0.0"
    text = repr(x)
    sign = "-" if text.startswith("-") else ""
    text = text.lstrip("-")
    mant, _, exp = text.partition("e")
    ip, _, fp = mant.partition(".")
    fp = fp or "0"

    def group_left(s: str) -> str:
        parts = [s[max(0, i - DIGIT_GROUP) : i] for i in range(len(s), 0, -DIGIT_GROUP)]
        return "_".join(reversed(parts))

    def group_right(s: str) -> str:
        return "_".join(s[i : i + DIGIT_GROUP] for i in range(0, len(s), DIGIT_GROUP))

    lit = f"{sign}{group_left(ip)}.{group_right(fp)}"
    if exp:
        lit += f"e{int(exp)}"
    return lit


def _pair(w: DW) -> str:
    return f"({rust_float(w[0])}, {rust_float(w[1])})"


def _const(w: Callable[[str], None], name: str, pair: DW) -> None:
    """Write a ``(f64, f64)`` constant, broken after ``=`` as rustfmt does when it is too long."""
    head = f"pub(crate) const {name}: (f64, f64) ="
    line = f"{head} {_pair(pair)};"
    if len(line) <= MAX_WIDTH:
        w(line)
    else:
        w(head)
        w(f"    {_pair(pair)};")


def render(words: dict[str, list[DW]]) -> str:
    """Return the Rust source of the table."""
    lines: list[str] = []
    w: Callable[[str], None] = lines.append
    # REUSE-IgnoreStart (these lines write the header of the generated file)
    w("// SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute")
    w("// SPDX-License-Identifier: Apache-2.0")
    # REUSE-IgnoreEnd
    w("//! Constant table of ln Gamma (ADR-0008 table (b), row 5; NUM-011), generated by")
    w("//! `tools/gamma_coeffs.py`; never edit by hand (`tools/tests/test_gamma_coeffs.py`")
    w("//! regenerates this file and compares it byte for byte).")
    w("//!")
    w("//! Every constant is a double word `(hi, lo)`: `hi` is the binary64 nearest the value and")
    w("//! `lo` the binary64 nearest the remainder, both rounded exactly from the mpmath value.")
    w("//!")
    w(f"//! * tool: mpmath {mpmath.__version__} (BSD-3-Clause), used as a black box")
    w(f"//! * working precision: {PREC} bits; check precision: {CHECK_PREC} bits")
    w("//!   (both give the same double words)")
    w(f"//! * command: `{COMMAND}`")
    w(f"//! * generator_sha256: {script_sha256()}")
    w("")
    w("/// `1 - gamma`, the coefficient of `z` in DLMF 5.7.3 (Euler's constant, `mpmath.euler`).")
    _const(w, "ONE_MINUS_EULER_GAMMA", words["ONE_MINUS_EULER_GAMMA"][0])
    w("")
    n_zeta = ZETA_LAST - ZETA_FIRST + 1
    w(
        f"/// `(-1)^k (zeta(k) - 1)/k` for `k = {ZETA_FIRST}, ..., {ZETA_LAST}`"
        f" (index `k - {ZETA_FIRST}`),"
    )
    w("/// the coefficients of `z^k` in DLMF 5.7.3 (`mpmath.zeta`); for `|z| <= 1/2` the neglected")
    w("/// tail is below `2^-113`.")
    w(f"pub(crate) const ZETA_SERIES: [(f64, f64); {n_zeta}] = [")
    for pair in words["ZETA_SERIES"]:
        w(f"    {_pair(pair)},")
    w("];")
    w("")
    w(
        f"/// `B_2k/(2k(2k - 1))` for `k = 1, ..., {STIRLING_TERMS}` (index `k - 1`),"
        " the coefficients"
    )
    w("/// of `z^-(2k-1)` in DLMF 5.11.1 (`mpmath.bernoulli`); the first neglected term is below")
    w("/// `2^-110` at `z = 20` and bounds the remainder for real positive `z` (DLMF 5.11(ii)).")
    w(f"pub(crate) const STIRLING: [(f64, f64); {STIRLING_TERMS}] = [")
    for pair in words["STIRLING"]:
        w(f"    {_pair(pair)},")
    w("];")
    w("")
    w("/// `ln(2 pi)/2` of DLMF 5.11.1.")
    _const(w, "HALF_LN_2PI", words["HALF_LN_2PI"][0])
    return "\n".join(lines) + "\n"


def generate() -> str:
    """Generate the Rust source."""
    return render(table())


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, help="write the Rust source here (default: stdout)")
    group.add_argument("--check", type=Path, help="compare a committed file with a fresh run")
    args = parser.parse_args(argv)
    try:
        text = generate()
    except CoeffError as exc:
        print(f"gamma_coeffs: {exc}", file=sys.stderr)
        return 2
    if args.check is not None:
        if args.check.read_bytes() != text.encode("utf-8"):
            print(f"gamma_coeffs: {args.check} is not current; regenerate it", file=sys.stderr)
            return 1
        return 0
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_bytes(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
