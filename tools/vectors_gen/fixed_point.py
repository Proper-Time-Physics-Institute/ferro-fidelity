# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Fixed-point golden table ``fixed_point`` (ADR-0007; NUM-027, NUM-028, NUM-029).

Exact references for the operations of ``ferro-fidelity-fixed`` on Q formats of 8 to 64 bits,
computed with Python's :mod:`fractions` (exact rational arithmetic) and integers only; no
floating-point arithmetic touches a reference except :func:`to_f64`, which rounds an exact
rational to binary64 and is checked against its neighbours exactly.

Definitions (ADR-0007). A Q format ``S<I>.<F>`` is signed two's complement with ``W = I + F``
bits, ``I >= 1`` integer bits including the sign bit (``S1.15`` is 16 bits and spans
``[-1, 1 - 2^-15]``); ``U<I>.<F>`` is unsigned. The value of raw integer ``r`` is ``r / 2^F``.
A result with exact rational value ``x`` is rounded to the raw integer ``R(x * 2^F)``, where
for a rational ``t`` with ``q0 = floor(t)`` and ``rho = t - q0``:

* ``floor``: ``q0``;
* ``trunc`` (toward zero): ``q0 + 1`` if ``t < 0`` and ``rho != 0``, else ``q0``;
* ``half_even``: ``q0`` if ``rho < 1/2``, ``q0 + 1`` if ``rho > 1/2``, on a tie the even one;
* ``half_away``: as ``half_even``, but a tie goes to ``q0 + 1`` if ``t > 0``, else ``q0``.

Overflow: ``checked`` is the raw integer or ``none``; ``saturating`` clamps to the range;
``wrapping`` is the raw integer congruent to the rounded result modulo ``2^W``. Division by
zero: checked ``none``, saturating ``MAX``/``MIN``/``0`` by the sign of the dividend (the
registered convention of NUM-028, not mathematics). Division has no wrapping form (``-``).

Every rounding is computed twice, by :func:`round_rational` (through ``floor`` of a
``Fraction``) and by :func:`round_divmod` (sign and magnitude, integer ``divmod``), and
generation fails unless both agree: the counterpart of the check precision of the mpmath tables.
"""

from __future__ import annotations

import io
import math
import random
import struct
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction

TABLE = "fixed_point"
#: Seed of the sampled raw integers and binary64 inputs (fixed per construction, like the
#: least-squares tables: the table takes no --rows or --seed).
SEED = 20261212
MODES = ("floor", "trunc", "half_even", "half_away")
#: Formats of the table: 8, 16, 32 and 64 bits, signed and unsigned, with the extreme splits.
FORMATS = (
    "S1.7",
    "S4.4",
    "U0.8",
    "U8.0",
    "S1.15",
    "S16.16",
    "U16.16",
    "S1.31",
    "S8.24",
    "S32.32",
    "U32.32",
    "S1.63",
    "S64.0",
    "S2.62",
    "U0.64",
    "U64.0",
)
#: Random raw integers per format (besides the edge values).
RANDOM_RAWS = 4
#: Requantization targets per source format (the next formats of FORMATS, cyclically).
REQUANT_TARGETS = 4
COLUMNS = "op,mode,fmt,fmt_out,a,b,checked,saturating,wrapping"


class FixedError(RuntimeError):
    """The two formulations of a reference disagree, or an input is malformed."""


@dataclass(frozen=True)
class Fmt:
    """A Q format: signedness, integer bits (sign included), fractional bits."""

    signed: bool
    int_bits: int
    frac: int

    @property
    def width(self) -> int:
        """Return the total width ``W = I + F``."""
        return self.int_bits + self.frac

    @property
    def lo(self) -> int:
        """Return the smallest raw integer."""
        return -(1 << (self.width - 1)) if self.signed else 0

    @property
    def hi(self) -> int:
        """Return the largest raw integer."""
        return (1 << (self.width - 1)) - 1 if self.signed else (1 << self.width) - 1

    @property
    def name(self) -> str:
        """Return the format's name, ``S<I>.<F>`` or ``U<I>.<F>``."""
        return f"{'S' if self.signed else 'U'}{self.int_bits}.{self.frac}"


def parse_format(name: str) -> Fmt:
    """Parse ``S<I>.<F>`` (``I >= 1``, the sign bit) or ``U<I>.<F>``, ``1 <= I + F <= 64``."""
    if name[:1] not in ("S", "U") or "." not in name:
        msg = f"bad format {name!r}"
        raise FixedError(msg)
    i, f = (int(p) for p in name[1:].split("."))
    if i < 0 or f < 0 or not 1 <= i + f <= 64 or (name[0] == "S" and i < 1):
        msg = f"bad format {name!r}"
        raise FixedError(msg)
    return Fmt(name[0] == "S", i, f)


def round_rational(t: Fraction, mode: str) -> int:
    """``R(t)`` by the definitions of the module docstring (through the floor)."""
    q0 = math.floor(t)
    rho = t - q0
    half = Fraction(1, 2)
    if mode == "floor":
        return q0
    if mode == "trunc":
        return q0 + 1 if t < 0 and rho != 0 else q0
    if mode not in ("half_even", "half_away"):
        msg = f"unknown mode {mode!r}"
        raise FixedError(msg)
    if rho < half:
        return q0
    if rho > half:
        return q0 + 1
    if mode == "half_even":
        return q0 if q0 % 2 == 0 else q0 + 1
    return q0 + 1 if t > 0 else q0


def round_divmod(n: int, d: int, mode: str) -> int:
    """``R(n / d)`` for ``d > 0`` on sign and magnitude (the independent formulation)."""
    if d <= 0:
        msg = "denominator must be positive"
        raise FixedError(msg)
    neg = n < 0
    q, r = divmod(abs(n), d)
    twice = 2 * r
    if mode == "floor":
        up = neg and r != 0
    elif mode == "trunc":
        up = False
    elif mode == "half_even":
        up = twice > d or (twice == d and q % 2 == 1)
    elif mode == "half_away":
        up = twice >= d
    else:
        msg = f"unknown mode {mode!r}"
        raise FixedError(msg)
    m = q + 1 if up else q
    return -m if neg else m


def round_checked(t: Fraction, mode: str) -> int:
    """``R(t)`` by both formulations; fail unless they agree."""
    a = round_rational(t, mode)
    b = round_divmod(t.numerator, t.denominator, mode)
    if a != b:
        msg = f"R({t}) in mode {mode}: {a} (floor form) != {b} (divmod form)"
        raise FixedError(msg)
    return a


def place(fmt: Fmt, v: int) -> tuple[str, int, int]:
    """Return ``(checked, saturating, wrapping)`` for the exact integer ``v`` in ``fmt``."""
    checked = str(v) if fmt.lo <= v <= fmt.hi else "none"
    saturating = min(max(v, fmt.lo), fmt.hi)
    wrapping = (v - fmt.lo) % (1 << fmt.width) + fmt.lo
    return checked, saturating, wrapping


def value(fmt: Fmt, raw: int) -> Fraction:
    """Return the exact value of raw integer ``raw`` of ``fmt``."""
    return Fraction(raw, 1 << fmt.frac)


def f64_bits(x: float) -> str:
    """Write a binary64 number as ``f64:<16 hex digits>`` (its bit pattern)."""
    return "f64:" + struct.pack(">d", x).hex()


def f64_from_bits(text: str) -> float:
    """Inverse of :func:`f64_bits`."""
    if not text.startswith("f64:") or len(text) != 4 + 16:
        msg = f"bad binary64 field {text!r}"
        raise FixedError(msg)
    return float(struct.unpack(">d", bytes.fromhex(text[4:]))[0])


def to_f64(x: Fraction, mode: str) -> float:
    """``x`` rounded once to binary64 with ``mode`` (finite, normal-range ``x`` only).

    CPython's ``float(Fraction)`` divides two integers, which is correctly rounded to nearest
    even; the neighbours are then compared with ``x`` exactly to apply ``mode`` and to check that
    nearest-even result.
    """
    y = float(x)
    if Fraction(y) == x:
        return y
    if Fraction(y) < x:
        lo, hi = y, math.nextafter(y, math.inf)
    else:
        lo, hi = math.nextafter(y, -math.inf), y
    if not Fraction(lo) < x < Fraction(hi):
        msg = f"float({x}) = {y!r} is not a neighbour of the value"
        raise FixedError(msg)
    d_lo, d_hi = x - Fraction(lo), Fraction(hi) - x
    if mode == "floor":
        return lo
    if mode == "trunc":
        return lo if x > 0 else hi
    if d_lo != d_hi:
        nearest = lo if d_lo < d_hi else hi
        if nearest != y:
            msg = f"float({x}) = {y!r} is not the nearest binary64 number"
            raise FixedError(msg)
        return nearest
    if mode == "half_even":
        even = lo if significand(lo) % 2 == 0 else hi
        if even != y:
            msg = f"float({x}) = {y!r} does not break the tie to even"
            raise FixedError(msg)
        return y
    if mode == "half_away":
        return lo if abs(lo) > abs(hi) else hi
    msg = f"unknown mode {mode!r}"
    raise FixedError(msg)


def significand(y: float) -> int:
    """Return the integer significand of a finite non-zero binary64 number."""
    m, _ = math.frexp(y)
    return abs(int(math.ldexp(m, 53)))


def edge_raws(fmt: Fmt) -> list[int]:
    """Return the raw integers at and next to the ends, zero, one LSB and half the range."""
    cands = [fmt.lo, fmt.lo + 1, -1, 0, 1, 2, 3, fmt.hi - 1, fmt.hi, fmt.hi // 2, fmt.lo // 2]
    out: list[int] = []
    for r in cands:
        if fmt.lo <= r <= fmt.hi and r not in out:
            out.append(r)
    return out


def raws(fmt: Fmt, rng: random.Random) -> list[int]:
    """Edge raws, then random raws over the whole range."""
    out = edge_raws(fmt)
    for _ in range(RANDOM_RAWS):
        out.append(fmt.lo + rng.getrandbits(fmt.width))
    return out


def f64_inputs(fmt: Fmt, rng: random.Random) -> list[float]:
    """Binary64 inputs for ``from_f64``: ties, ends, specials and random values."""
    lsb = math.ldexp(1.0, -fmt.frac)
    top = math.ldexp(1.0, fmt.int_bits - (1 if fmt.signed else 0))
    xs = [
        0.0,
        -0.0,
        lsb / 2,
        -lsb / 2,
        3 * lsb / 2,
        -3 * lsb / 2,
        lsb / 4,
        -lsb / 4,
        top,
        -top,
        top - lsb / 2,
        -top - lsb / 2,
        math.inf,
        -math.inf,
        math.nan,
        math.ldexp(1.0, -1074),
        -math.ldexp(1.0, 1023),
    ]
    for _ in range(RANDOM_RAWS):
        mant = rng.getrandbits(53) | (1 << 52)
        exp = rng.randint(-fmt.frac - 4, fmt.int_bits + 1) - 52
        x = math.ldexp(float(mant), exp)
        xs.append(-x if rng.getrandbits(1) else x)
    return xs


def _row(*fields: object) -> str:
    return ",".join(str(f) for f in fields)


def rows() -> Iterator[str]:
    """Every data row of the table, in order."""
    rng = random.Random(SEED)  # noqa: S311 (reproducible sampling, not cryptography)
    fmts = [parse_format(n) for n in FORMATS]
    for k, fmt in enumerate(fmts):
        rs = raws(fmt, rng)
        pairs = [(a, b) for a in rs for b in rs]
        rng.shuffle(pairs)
        pairs = pairs[: 2 * len(rs)]
        for a, b in pairs:
            for op, v in (("add", a + b), ("sub", a - b)):
                yield _row(op, "-", fmt.name, "-", a, b, *place(fmt, v))
        for a in rs:
            yield _row("neg", "-", fmt.name, "-", a, "-", *place(fmt, -a))
        for mode in MODES:
            for a, b in pairs:
                prod = Fraction(a * b, 1 << (2 * fmt.frac))
                v = round_checked(prod * (1 << fmt.frac), mode)
                yield _row("mul", mode, fmt.name, "-", a, b, *place(fmt, v))
            for a, b in pairs:
                if b == 0:
                    sat = fmt.hi if a > 0 else fmt.lo if a < 0 else 0
                    yield _row("div", mode, fmt.name, "-", a, b, "none", sat, "-")
                    continue
                v = round_checked(Fraction(a, b) * (1 << fmt.frac), mode)
                checked, sat, _ = place(fmt, v)
                yield _row("div", mode, fmt.name, "-", a, b, checked, sat, "-")
            for a in rs:
                r = round_checked(value(fmt, a), mode)
                yield _row("to_int", mode, fmt.name, "-", a, "-", r, "-", "-")
                y = to_f64(value(fmt, a), mode) if a != 0 else 0.0
                yield _row("to_f64", mode, fmt.name, "-", a, "-", f64_bits(y), "-", "-")
            for x in f64_inputs(fmt, rng):
                yield from_f64_row(fmt, x, mode)
            for j in range(1, REQUANT_TARGETS + 1):
                dst = fmts[(k + j) % len(fmts)]
                for a in rs:
                    v = round_checked(value(fmt, a) * (1 << dst.frac), mode)
                    yield _row("requant", mode, fmt.name, dst.name, a, "-", *place(dst, v))


def from_f64_row(fmt: Fmt, x: float, mode: str) -> str:
    """Return the ``from_f64`` row of ``x``: NaN gives none and 0; an infinity none and an end."""
    if math.isnan(x):
        return _row("from_f64", mode, fmt.name, "-", f64_bits(x), "-", "none", 0, "-")
    if math.isinf(x):
        sat = fmt.hi if x > 0 else fmt.lo
        return _row("from_f64", mode, fmt.name, "-", f64_bits(x), "-", "none", sat, "-")
    v = round_checked(Fraction(x) * (1 << fmt.frac), mode)
    checked, sat, _ = place(fmt, v)
    return _row("from_f64", mode, fmt.name, "-", f64_bits(x), "-", checked, sat, "-")


def generate_text(header: Callable[[Callable[[str], object], int], None]) -> str:
    """Return the table: ``header(write, row_count)`` writes the comment header, then the rows."""
    body = list(rows())
    out = io.StringIO()
    header(out.write, len(body))
    out.write(COLUMNS + "\n")
    for line in body:
        out.write(line + "\n")
    return out.getvalue()


DESCRIPTION = (
    "# fixed-point references (ADR-0007): exact rational arithmetic (Python fractions), every\n"
    "# rounding computed twice (floor form and divmod form) and required to agree\n"
    "# formats: S<I>.<F> signed two's complement, I integer bits including the sign bit; U<I>.<F>\n"
    "# unsigned; W = I + F bits; value of raw integer r is r / 2^F\n"
    "# modes: floor (toward -inf), trunc (toward zero), half_even, half_away (ties away from 0)\n"
    "# ops: add, sub, neg (exact); mul, div (rounded once); requant (fmt -> fmt_out, rounded\n"
    "# once); to_int (rounded to an integer, column checked); to_f64 (rounded once to binary64,\n"
    "# column checked); from_f64 (a binary64 input, rounded once; NaN: none and 0; infinity: none\n"
    "# and the end of its sign; no wrapping)\n"
    "# raw integers in decimal; binary64 numbers as f64:<16 hex digits of the bit pattern>\n"
    "# overflow: checked = raw or none; saturating = clamped; wrapping = congruent modulo 2^W;\n"
    "# division by zero: none, saturating MAX/MIN/0 by the sign of the dividend; div has no\n"
    "# wrapping form (-); signed formats have I >= 1 (S1.15 is 16 bits, [-1, 1 - 2^-15])\n"
    f"# formats ({len(FORMATS)}): {' '.join(FORMATS)}\n"
    f"# sampling: random.Random({SEED}); per format the edge raws and {RANDOM_RAWS} random raws, "
    f"2 x (raws) shuffled pairs, {REQUANT_TARGETS} requantization targets\n"
    "# tool: Python fractions and integers; mpmath is not used, --prec/--check-prec/--digits do "
    "not apply\n"
)


if __name__ == "__main__":  # pragma: no cover - use ``python -m vectors_gen``
    sys.exit("use: uv run python -m vectors_gen generate fixed_point --out ...")
