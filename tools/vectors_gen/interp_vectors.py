# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Interpolation generator model (ROADMAP 13.1; ADR-0019; NUM-046, NUM-047; TST-006).

ROADMAP 13.2 registers ``tests/vectors/interp.toml`` and the golden tables ``interp_cases.csv``
and ``interp_behaviour.csv`` from it (:mod:`vectors_gen.interp_register`). Every method of
ADR-0019 is written **once**, as a fixed operation order over an abstract arithmetic
(:class:`Arith`), and run on five arithmetics:

* :class:`Exact`: exact rationals, the reference for dyadic data (every registered input is a
  binary64 value, so the exact interpolant is a rational number);
* :class:`Rounded`: every operation rounded to p bits, to nearest even, with no exponent limit
  (p = 53 is binary64 in its normal range; underflow below the backend floor is flagged);
* :class:`Native`: Python's own binary64 arithmetic (no FMA), an independent check of
  ``Rounded(53)``;
* :class:`Perturbed`: the calibration model of ADR-0019, "Calibrated targets": the exact result of
  every operation moved by ``sign x`` its registered bound (sampled sign patterns, so the observed
  errors are lower bounds of the worst case);
* :class:`Interval`: every operation enclosed with the relative error interval [1 - e, 1 + e] of
  its registered bound (outward-rounded mpmath intervals). The enclosure contains every result the
  standard model allows, so a stated bound at or above the enclosure's error is **proved** for
  that case; this is how 13.1 checks every derived bound (ADR-0019 amendment of 2026-12-26).

The stated bounds (:func:`horner_bound`, :func:`lagrange_bound`, :func:`hermite_bound`,
:func:`spline_bound`, :func:`bilinear_bound`) are coded separately from the methods, from the
derivations in the ADR-0019 amendment of 2026-12-26. Truncation rows use mpmath at
:data:`REF_BITS` bits on registered smooth functions. Validation follows ADR-0019's
"Validation and edges" order (:func:`validate`). The dual-number abscissa rows are calibrated on
:class:`DualX` over the perturbed model (ROADMAP 13.2; ADR-0019 "Dual numbers": calibrated only).

References (AGENTS.md rule 7): N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd
ed., SIAM 2002 (the standard model, Lemma 3.1 on products of (1 + delta), the gamma_k notation;
the bounds of §5.1-5.3 and Theorem 9.12 are re-derived here, not copied); N. J. Higham 2004, IMA J.
Numer. Anal. 24, 547-556 (barycentric forms; the gamma_{5n+5} bound re-derived here); N. J. Higham
1990, SIAM J. Matrix Anal. Appl. 11(4) (tridiagonal elimination; the solve's backward error
re-derived here); C. A. Hall
and W. W. Meyer 1976, J. Approx. Theory 16, 105-122 (the 5/384 constant); M. Joldes, J.-M. Muller
and V. Popescu 2017, ACM TOMS 44(2) (the double-word operation bounds, through the registered
REAL-DD-* rows); mpmath's interval arithmetic for the enclosures. No GPL, LGPL, Hipparchus or
Orekit source was read.
"""

from __future__ import annotations

import itertools
import math
import random
import tomllib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

import mpmath
from mpmath import iv, mp, mpf

ROOT = Path(__file__).resolve().parents[2]
REAL_ROWS = ROOT / "tests" / "vectors" / "real-backends.toml"

#: Bits of the mpmath references (truncation rows, decimal printing).
REF_BITS = 256
#: Bits of the interval enclosures.
IV_BITS = 320
BACKENDS = ("F64", "DD")
#: Precision of the correctly rounded model per backend.
PREC = {"F64": 53, "DD": 106}
#: Smallest magnitude for which the registered operation bounds are stated: the binary64 normal
#: range, and 2^-960 for double-double (REAL-DD-RANGE-MISMATCHES, as in ADR-0015).
FLOOR = {"F64": Fraction(1, 2**1022), "DD": Fraction(1, 2**960)}
#: Registered double-word bounds, in u^2 = 2^-106 (read from these rows).
DD_ROWS = {
    "add": "REAL-DD-ADD-REL-ERR",
    "sub": "REAL-DD-SUB-REL-ERR",
    "mul": "REAL-DD-MUL-REL-ERR",
    "div": "REAL-DD-DIV-REL-ERR",
}
OPS = ("add", "sub", "mul", "div")
#: Largest j with j! exactly representable: binary64 (its odd part fits 53 bits) and double-double
#: (106 bits) (ADR-0019 1. and 3.; the double-double limit stated at 13.1).
EXACT_FACT = {"F64": 22, "DD": 36}
EXACT_FACT_F64 = EXACT_FACT["F64"]
#: Smallest positive normal binary64 value (validation floor of the weights).
FLOOR_F64 = math.ldexp(1.0, -1022)
#: IntermediateRange's floor for every partial product of l(x), per backend: the range the stated
#: bounds assume (binary64 normal, 2^-960 for double-double; ADR-0019 amendment of 2026-12-29).
ELL_FLOOR = {b: float(q) for b, q in FLOOR.items()}
#: Largest derivative order whose factorial is finite in binary64.
MAX_FACT_F64 = 170
#: Sign patterns of the calibration model (lower bounds: sampled, not enumerated).
PATTERNS = ("plus", "minus", "alt", "r0", "r1", "r2", "r3", "u0", "u1")
#: Engineering target: this many times the largest model error, rounded up to two digits.
TARGET_FACTOR = 4

Num = Fraction
#: A value of one arithmetic: a Fraction, a float, an mpmath mpf or interval (untyped).
Val = Any


# --- registered unit bounds -------------------------------------------------------------------


def dd_bounds() -> dict[str, Fraction]:
    """Return the double-double operations' registered relative bounds (``abs`` x 2^-106)."""
    with REAL_ROWS.open("rb") as fh:
        rows = {r["id"]: r for r in tomllib.load(fh)["vector"]}
    unit = Fraction(1, 2**106)
    return {op: Fraction(str(rows[rid]["tolerance"]["abs"])) * unit for op, rid in DD_ROWS.items()}


def op_bounds(backend: str) -> dict[str, Fraction]:
    """Relative bound of each operation: u = 2^-53 (f64), the registered rows (double-double)."""
    if backend == "F64":
        return dict.fromkeys(OPS, Fraction(1, 2**53))
    return dd_bounds()


def unit(backend: str) -> Fraction:
    """Return the e of gamma_k(e) for a backend: its largest operation bound (ADR-0019)."""
    return max(op_bounds(backend).values())


def gamma(k: int, e: Fraction) -> Fraction:
    """gamma_k = k e / (1 - k e) (Higham 2002, Lemma 3.1), exactly; gamma_0 = 0."""
    if k < 0:
        raise ValueError(f"gamma of a negative count {k}")
    if k * e >= 1:
        raise ValueError(f"gamma_{k} undefined for e = {e}")
    return k * e / (1 - k * e)


# --- binary rounding ---------------------------------------------------------------------------


def exponent(q: Fraction) -> int:
    """Return the e with 2^e <= |q| < 2^(e + 1) (q nonzero)."""
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if a < Fraction(2) ** e:
        e -= 1
    return e


def round_frac(q: Fraction, p: int) -> Fraction:
    """Round q to p significant bits, to nearest even, with an unbounded exponent."""
    if q == 0:
        return Fraction(0)
    sign = -1 if q < 0 else 1
    a = abs(q)
    scale = Fraction(2) ** (exponent(a) - p + 1)
    m = a / scale
    fl = m.numerator // m.denominator
    rem = m - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 1):
        fl += 1
    return sign * fl * scale


def is_f64(q: Fraction) -> bool:
    """Whether q is a finite binary64 value (normal or zero; no subnormal input is registered)."""
    return q == 0 or (float(q) == q and math.isfinite(float(q)) and abs(q) >= FLOOR["F64"])


# --- arithmetics -------------------------------------------------------------------------------


class Arith(Protocol):
    """One arithmetic: the operations every method uses, in the method's fixed order."""

    prec: int | None

    def c(self, q: Fraction) -> Val:  # noqa: D102 - an exact input
        ...

    def add(self, a: Val, b: Val) -> Val:  # noqa: D102
        ...

    def sub(self, a: Val, b: Val) -> Val:  # noqa: D102
        ...

    def mul(self, a: Val, b: Val) -> Val:  # noqa: D102
        ...

    def div(self, a: Val, b: Val) -> Val:  # noqa: D102
        ...

    def pow2(self, a: Val, k: int) -> Val:
        """Return a x 2^k, exact in every backend (no rounding, no perturbation)."""
        ...

    def val(self, a: Val) -> Fraction:
        """Return the value as a rational (an interval: its midpoint; see :meth:`Interval.err`)."""
        ...


class Exact:
    """Exact rational arithmetic."""

    #: Precision of the backend constants (j!); None: exact.
    prec: int | None = None

    def c(self, q: Fraction) -> Fraction:  # noqa: D102
        return Fraction(q)

    def add(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return a + b

    def sub(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return a - b

    def mul(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return a * b

    def div(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return a / b

    def pow2(self, a: Fraction, k: int) -> Fraction:  # noqa: D102
        return a * Fraction(2) ** k

    def val(self, a: Fraction) -> Fraction:  # noqa: D102
        return a


class Rounded(Exact):
    """Every operation rounded to p bits (nearest even); results below ``floor`` are counted."""

    def __init__(self, p: int, floor: Fraction) -> None:
        self.p = p
        self.prec = p
        self.floor = floor
        self.tiny = 0

    def _r(self, q: Fraction) -> Fraction:
        out = round_frac(q, self.p)
        if out != 0 and abs(out) < self.floor:
            self.tiny += 1
        return out

    def add(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return self._r(a + b)

    def sub(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return self._r(a - b)

    def mul(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return self._r(a * b)

    def div(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return self._r(a / b)


class Native:
    """Python binary64 arithmetic (IEEE 754 round to nearest even, no FMA)."""

    prec: int | None = 53

    def c(self, q: Fraction) -> float:  # noqa: D102
        return float(q)

    def add(self, a: float, b: float) -> float:  # noqa: D102
        return a + b

    def sub(self, a: float, b: float) -> float:  # noqa: D102
        return a - b

    def mul(self, a: float, b: float) -> float:  # noqa: D102
        return a * b

    def div(self, a: float, b: float) -> float:  # noqa: D102
        return a / b

    def pow2(self, a: float, k: int) -> float:  # noqa: D102
        return math.ldexp(a, k)

    def val(self, a: float) -> Fraction:  # noqa: D102
        return Fraction(a)


class Signs:
    """The sign of each perturbation, in operation order, for one named pattern."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.i = 0
        self.rng = random.Random(f"interp:{name}")  # noqa: S311 - reproducible, not security

    def next(self) -> Fraction:
        """Return the next factor in [-1, 1]."""
        self.i += 1
        if self.name == "plus":
            return Fraction(1)
        if self.name == "minus":
            return Fraction(-1)
        if self.name == "alt":
            return Fraction(1 if self.i % 2 else -1)
        if self.name.startswith("r"):
            return Fraction(self.rng.choice((-1, 1)))
        return Fraction(self.rng.randint(-(2**20), 2**20), 2**20)


class Perturbed(Exact):
    """Every operation's exact result moved by sign x its registered bound (the model)."""

    def __init__(self, bounds: dict[str, Fraction], pattern: str, prec: int | None = None) -> None:
        self.prec = prec
        self.bounds = bounds
        self.signs = Signs(pattern)

    def _m(self, op: str, q: Fraction) -> Fraction:
        return q * (1 + self.signs.next() * self.bounds[op])

    def add(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return self._m("add", a + b)

    def sub(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return self._m("sub", a - b)

    def mul(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return self._m("mul", a * b)

    def div(self, a: Fraction, b: Fraction) -> Fraction:  # noqa: D102
        return self._m("div", a / b)


def raw_to_frac(raw: tuple[int, int, int, int]) -> Fraction:
    """Convert an mpmath raw mpf tuple (sign, mantissa, exponent, bitcount) exactly."""
    sign, man, exp, _ = raw
    if man == 0:
        return Fraction(0)
    v = Fraction(man) * Fraction(2) ** exp
    return -v if sign else v


class Interval:
    """Every operation enclosed: (exact op on intervals) x [1 - e, 1 + e], rounded outward.

    Use inside :func:`iv_prec` (mpmath's interval context has a global precision).
    """

    def __init__(self, bounds: dict[str, Fraction], prec: int | None = None) -> None:
        self.prec = prec
        self.bounds = bounds
        self.factor: dict[str, Any] = {}

    def _f(self, op: str) -> Val:
        if op not in self.factor:
            e = self.bounds[op]
            ei = iv.mpf(e.numerator) / iv.mpf(e.denominator)
            lo, hi = 1 - ei, 1 + ei
            self.factor[op] = iv.mpf([lo.a, hi.b])
        return self.factor[op]

    def c(self, q: Fraction) -> Val:  # noqa: D102
        return iv.mpf(q.numerator) / iv.mpf(q.denominator)

    def add(self, a: Val, b: Val) -> Val:  # noqa: D102
        return (a + b) * self._f("add")

    def sub(self, a: Val, b: Val) -> Val:  # noqa: D102
        return (a - b) * self._f("sub")

    def mul(self, a: Val, b: Val) -> Val:  # noqa: D102
        return (a * b) * self._f("mul")

    def div(self, a: Val, b: Val) -> Val:  # noqa: D102
        lo, hi = Interval.ends(b)
        if lo <= 0 <= hi:
            raise ArithmeticError("interval division by an interval containing 0")
        return (a / b) * self._f("div")

    def pow2(self, a: Val, k: int) -> Val:  # noqa: D102
        return a * iv.mpf(2) ** k

    def val(self, a: Val) -> Fraction:  # noqa: D102
        lo, hi = Interval.ends(a)
        return (lo + hi) / 2

    @staticmethod
    def ends(a: Val) -> tuple[Fraction, Fraction]:
        """Return the exact endpoints of an interval."""
        return raw_to_frac(a._mpi_[0]), raw_to_frac(a._mpi_[1])

    @staticmethod
    def err(a: Val, exact: Fraction) -> Fraction:
        """Largest |v - exact| over the enclosure a (an upper bound of the worst-case error)."""
        lo, hi = Interval.ends(a)
        return max(abs(lo - exact), abs(hi - exact))


class iv_prec:  # noqa: N801 - used as a context manager
    """Set mpmath's interval precision for a block and restore it."""

    def __init__(self, bits: int) -> None:
        self.bits = bits
        self.saved = 0

    def __enter__(self) -> None:  # noqa: D105
        self.saved = iv.prec
        iv.prec = self.bits

    def __exit__(self, *exc: object) -> None:  # noqa: D105
        iv.prec = self.saved


def interval(backend: str) -> Interval:
    """Return an enclosure arithmetic for a backend (use inside ``iv_prec(IV_BITS)``)."""
    return Interval(op_bounds(backend), PREC[backend])


def fact_const(A: Arith, j: int) -> Fraction:
    """Return the backend constant j!: exact up to EXACT_FACT, else j! rounded to the backend.

    For 23 <= j <= 170 (binary64) and 37 <= j (double-double) j! is not representable; the method
    multiplies by its correctly rounded value (a constant, never a running product). That adds one
    rounding to a path of at most 2n - j, so the stated gamma_{2n+1} still holds (amendment).
    """
    f = Fraction(math.factorial(j))
    prec = getattr(A, "prec", None)
    return f if prec is None else round_frac(f, prec)


# --- the methods (each in its pinned operation order, ADR-0019 and the 2026-12-26 amendment) ----


def horner(A: Arith, coeffs: Sequence[Fraction], x: Fraction) -> Val:
    """p(x) = sum a_i x^i: y = a_n, then y = x*y + a_i for i = n-1 .. 0 (mul, then add)."""
    xa = A.c(x)
    y = A.c(coeffs[-1])
    for a in reversed(coeffs[:-1]):
        y = A.add(A.mul(xa, y), A.c(a))
    return y


def horner_derivs(A: Arith, coeffs: Sequence[Fraction], x: Fraction, k: int) -> list[Any]:
    """p^(j)(x), j = 0..k, by the synthetic-division scheme (Higham 2002 §5.2).

    y_j holds p^(j)/j!. For i = n-1 .. 0: for j = min(k, n - i) .. 1 (descending),
    y_j = x*y_j + y_{j-1}; then y_0 = x*y_0 + a_i. Output j! y_j: exact for j <= 2 (x1, x2), one
    rounded product for j >= 3. Orders above n are exact zeros.
    """
    n = len(coeffs) - 1
    xa = A.c(x)
    y: list[Any] = [A.c(coeffs[-1])] + [None] * k
    for i in range(n - 1, -1, -1):
        for j in range(min(k, n - i), 0, -1):
            prev = y[j]
            y[j] = y[j - 1] if prev is None else A.add(A.mul(xa, prev), y[j - 1])
        y[0] = A.add(A.mul(xa, y[0]), A.c(coeffs[i]))
    out: list[Any] = []
    for j in range(k + 1):
        if y[j] is None:
            out.append(A.c(Fraction(0)))
        elif j <= 1:
            out.append(y[j])
        elif j == 2:
            out.append(A.pow2(y[j], 1))
        else:
            out.append(A.mul(A.c(fact_const(A, j)), y[j]))
    return out


def lagrange_weights(A: Arith, nodes: Sequence[Fraction]) -> list[Any]:
    """w_j = 1 / prod_{k != j} (x_j - x_k), k ascending; the first difference starts the product."""
    ws: list[Any] = []
    for j, xj in enumerate(nodes):
        p: Val = None
        for k, xk in enumerate(nodes):
            if k == j:
                continue
            d = A.sub(A.c(xj), A.c(xk))
            p = d if p is None else A.mul(p, d)
        ws.append(A.c(Fraction(1)) if p is None else A.div(A.c(Fraction(1)), p))
    return ws


def lagrange_eval(
    A: Arith, nodes: Sequence[Fraction], values: Sequence[Fraction], x: Fraction
) -> Val:
    """First barycentric form l(x) sum_j (w_j f_j)/(x - x_j); x equal to a node returns f_j."""
    for xj, fj in zip(nodes, values, strict=True):
        if x == xj:
            return A.c(fj)
    ws = lagrange_weights(A, nodes)
    l_: Val = None
    for xj in nodes:
        d = A.sub(A.c(x), A.c(xj))
        l_ = d if l_ is None else A.mul(l_, d)
    s: Val = None
    for xj, fj, wj in zip(nodes, values, ws, strict=True):
        t = A.div(A.mul(wj, A.c(fj)), A.sub(A.c(x), A.c(xj)))
        s = t if s is None else A.add(s, t)
    return A.mul(l_, s)


def expand(nodes: Sequence[Fraction], mult: Sequence[int]) -> list[Fraction]:
    """Return the confluent node sequence: x_i repeated m_i times, in the caller's order."""
    return [x for x, m in zip(nodes, mult, strict=True) for _ in range(m)]


def hermite_coeffs(
    A: Arith, nodes: Sequence[Fraction], mult: Sequence[int], data: Sequence[Fraction]
) -> list[Any]:
    """Newton coefficients by confluent divided differences, in place, in the caller's order.

    ``data`` holds per node f, f', ..., f^(m_i - 1). Depth d = 1 .. N-1, i = N-1 .. d (descending):
    if z_i == z_{i-d} then c_i = f^(d)(z_i)/d! (division by the exact d!: none for d <= 2, the d = 2
    halving exact), else c_i = (c_i - c_{i-1})/(z_i - z_{i-d}).
    """
    z = expand(nodes, mult)
    first = [0]
    for m in mult[:-1]:
        first.append(first[-1] + m)
    deriv: dict[tuple[int, int], Fraction] = {}
    pos = 0
    for idx, m in enumerate(mult):
        for r in range(m):
            deriv[(idx, r)] = data[pos + r]
        pos += m
    owner = [i for i, m in enumerate(mult) for _ in range(m)]
    c = [A.c(deriv[(owner[i], 0)]) for i in range(len(z))]
    for d in range(1, len(z)):
        for i in range(len(z) - 1, d - 1, -1):
            if z[i] == z[i - d]:
                f = A.c(deriv[(owner[i], d)])
                if d == 1:
                    c[i] = f
                elif d == 2:
                    c[i] = A.pow2(f, -1)
                else:
                    c[i] = A.div(f, A.c(Fraction(math.factorial(d))))
            else:
                c[i] = A.div(A.sub(c[i], c[i - 1]), A.sub(A.c(z[i]), A.c(z[i - d])))
    return c


def hermite_eval(
    A: Arith, z: Sequence[Fraction], coeffs: Sequence[Any], x: Fraction, k: int
) -> list[Any]:
    """p^(j)(x), j = 0..k, from the Newton form by the nested scheme.

    y_j holds p^(j)/j!; y_0 = c_{N-1}. For level l = N-2 .. 0: d = x - z_l; for j = min(k, N-1-l)
    .. 1 (descending), y_j = d*y_j + y_{j-1}; then y_0 = d*y_0 + c_l. Output as in
    :func:`horner_derivs`.
    """
    nn = len(z)
    xa = A.c(x)
    y: list[Any] = [coeffs[-1]] + [None] * k
    for lv in range(nn - 2, -1, -1):
        d = A.sub(xa, A.c(z[lv]))
        for j in range(min(k, nn - 1 - lv), 0, -1):
            prev = y[j]
            y[j] = y[j - 1] if prev is None else A.add(A.mul(d, prev), y[j - 1])
        y[0] = A.add(A.mul(d, y[0]), coeffs[lv])
    out: list[Any] = []
    for j in range(k + 1):
        if y[j] is None:
            out.append(A.c(Fraction(0)))
        elif j <= 1:
            out.append(y[j])
        elif j == 2:
            out.append(A.pow2(y[j], 1))
        else:
            out.append(A.mul(A.c(fact_const(A, j)), y[j]))
    return out


@dataclass(frozen=True)
class End:
    """Spline end condition: natural (left = right = None) or clamped with the end slopes."""

    left: Fraction | None = None
    right: Fraction | None = None

    @property
    def clamped(self) -> bool:  # noqa: D102
        return self.left is not None


def spline_system(
    A: Arith, xs: Sequence[Fraction], ys: Sequence[Fraction], end: End
) -> tuple[list[Any], list[Any], list[Any], list[Any], list[int]]:
    """Build the moment system: sub-, main and super-diagonal, right-hand side, unknown indices.

    h_i = x_{i+1} - x_i; d_i = (y_{i+1} - y_i)/h_i; interior row i: h_{i-1}, 2(h_{i-1} + h_i), h_i,
    rhs 6(d_i - d_{i-1}) (difference, then x6); clamped rows 0 and n: 2h_0, h_0, 6(d_0 - f'_0) and
    h_{n-1}, 2h_{n-1}, 6(f'_n - d_{n-1}).
    """
    n = len(xs) - 1
    six = A.c(Fraction(6))
    h = [A.sub(A.c(xs[i + 1]), A.c(xs[i])) for i in range(n)]
    d = [A.div(A.sub(A.c(ys[i + 1]), A.c(ys[i])), h[i]) for i in range(n)]
    sub_: list[Any] = []
    dia: list[Any] = []
    sup: list[Any] = []
    rhs: list[Any] = []
    rows = list(range(n + 1)) if end.clamped else list(range(1, n))
    for i in rows:
        if end.clamped and i == 0:
            sub_.append(None)
            dia.append(A.pow2(h[0], 1))
            sup.append(h[0])
            rhs.append(A.mul(six, A.sub(d[0], A.c(end.left or Fraction(0)))))
        elif end.clamped and i == n:
            sub_.append(h[n - 1])
            dia.append(A.pow2(h[n - 1], 1))
            sup.append(None)
            rhs.append(A.mul(six, A.sub(A.c(end.right or Fraction(0)), d[n - 1])))
        else:
            sub_.append(h[i - 1])
            dia.append(A.pow2(A.add(h[i - 1], h[i]), 1))
            sup.append(h[i])
            rhs.append(A.mul(six, A.sub(d[i], d[i - 1])))
    return sub_, dia, sup, rhs, rows


def thomas(A: Arith, sub_: list[Any], dia: list[Any], sup: list[Any], rhs: list[Any]) -> list[Any]:
    """Tridiagonal elimination without pivoting (pinned order).

    l_i = a_i / u_{i-1}; u_i = b_i - l_i c_{i-1}; z_i = r_i - l_i z_{i-1};
    back: M_last = z_last / u_last; M_i = (z_i - c_i M_{i+1}) / u_i.
    """
    m = len(dia)
    u = [dia[0]]
    z = [rhs[0]]
    for i in range(1, m):
        li = A.div(sub_[i], u[i - 1])
        u.append(A.sub(dia[i], A.mul(li, sup[i - 1])))
        z.append(A.sub(rhs[i], A.mul(li, z[i - 1])))
    out: list[Any] = [None] * m
    out[m - 1] = A.div(z[m - 1], u[m - 1])
    for i in range(m - 2, -1, -1):
        out[i] = A.div(A.sub(z[i], A.mul(sup[i], out[i + 1])), u[i])
    return out


def spline_moments(A: Arith, xs: Sequence[Fraction], ys: Sequence[Fraction], end: End) -> list[Any]:
    """Return the moments M_0 .. M_n (natural: M_0 = M_n = 0 exactly)."""
    n = len(xs) - 1
    sub_, dia, sup, rhs, rows = spline_system(A, xs, ys, end)
    full: list[Any] = [A.c(Fraction(0))] * (n + 1)
    if rows:
        for i, v in zip(rows, thomas(A, sub_, dia, sup, rhs), strict=True):
            full[i] = v
    return full


def cell(axis: Sequence[Fraction], x: Fraction) -> int:
    """Return the interval index of x (ADR-0019 "Cell search").

    Bisection; a tie at an interior knot goes right; the last knot and anything above use the last
    interval; anything below uses the first.
    """
    lo, hi = 0, len(axis) - 1
    if x >= axis[hi]:
        return hi - 1
    if x < axis[0]:
        return 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x >= axis[mid]:
            lo = mid
        else:
            hi = mid
    return lo


def spline_eval(
    A: Arith, xs: Sequence[Fraction], ys: Sequence[Fraction], moments: Sequence[Any], x: Fraction
) -> tuple[Any, Any, Any]:
    """s, s', s'' on the cell of x (pinned orders: ADR-0019 4., amendment 2026-12-26)."""
    i = cell(xs, x)
    x0, x1, y0, y1 = A.c(xs[i]), A.c(xs[i + 1]), A.c(ys[i]), A.c(ys[i + 1])
    m0, m1 = moments[i], moments[i + 1]
    xa, six = A.c(x), A.c(Fraction(6))
    h = A.sub(x1, x0)
    a = A.sub(xa, x0)
    b = A.sub(x1, xa)
    b3 = A.mul(A.mul(b, b), b)
    a3 = A.mul(A.mul(a, a), a)
    t1 = A.div(A.add(A.mul(m0, b3), A.mul(m1, a3)), A.mul(six, h))
    c0 = A.sub(A.div(y0, h), A.div(A.mul(m0, h), six))
    c1 = A.sub(A.div(y1, h), A.div(A.mul(m1, h), six))
    s = A.add(A.add(t1, A.mul(c0, b)), A.mul(c1, a))
    t = A.sub(A.mul(m1, A.mul(a, a)), A.mul(m0, A.mul(b, b)))
    big = A.div(t, A.pow2(h, 1))
    dd = A.div(A.sub(y1, y0), h)
    t3 = A.div(A.mul(A.sub(m1, m0), h), six)
    s1 = A.sub(A.add(big, dd), t3)
    s2 = A.div(A.add(A.mul(m0, b), A.mul(m1, a)), h)
    return s, s1, s2


def bilinear(  # noqa: PLR0913, PLR0917 - the method's own inputs
    A: Arith,
    xs: Sequence[Fraction],
    ys: Sequence[Fraction],
    grid: Sequence[Fraction],
    x: Fraction,
    y: Fraction,
) -> tuple[Any, Any, Any]:
    """f, f_x, f_y on the cell of (x, y); grid row-major, grid[iy * nx + ix] = f(x_ix, y_iy).

    hx = x1 - x0, t = (x - x0)/hx, tb = (x1 - x)/hx (direct, never 1 - t); likewise s, sb.
    f = ((tb*sb*f00 + t*sb*f10) + tb*s*f01) + t*s*f11, each weight the product of its two factors;
    f_x = (sb*(f10 - f00) + s*(f11 - f01))/hx; f_y = (tb*(f01 - f00) + t*(f11 - f10))/hy.
    """
    nx = len(xs)
    ix, iy = cell(xs, x), cell(ys, y)
    x0, x1, y0, y1 = A.c(xs[ix]), A.c(xs[ix + 1]), A.c(ys[iy]), A.c(ys[iy + 1])
    f00 = A.c(grid[iy * nx + ix])
    f10 = A.c(grid[iy * nx + ix + 1])
    f01 = A.c(grid[(iy + 1) * nx + ix])
    f11 = A.c(grid[(iy + 1) * nx + ix + 1])
    xa, ya = A.c(x), A.c(y)
    hx = A.sub(x1, x0)
    hy = A.sub(y1, y0)
    t = A.div(A.sub(xa, x0), hx)
    tb = A.div(A.sub(x1, xa), hx)
    s = A.div(A.sub(ya, y0), hy)
    sb = A.div(A.sub(y1, ya), hy)
    v = A.mul(A.mul(tb, sb), f00)
    v = A.add(v, A.mul(A.mul(t, sb), f10))
    v = A.add(v, A.mul(A.mul(tb, s), f01))
    v = A.add(v, A.mul(A.mul(t, s), f11))
    fx = A.div(A.add(A.mul(sb, A.sub(f10, f00)), A.mul(s, A.sub(f11, f01))), hx)
    fy = A.div(A.add(A.mul(tb, A.sub(f01, f00)), A.mul(t, A.sub(f11, f10))), hy)
    return v, fx, fy


# --- the stated bounds (derived; ADR-0019 amendment of 2026-12-26) -----------------------------


def horner_abs(coeffs: Sequence[Fraction], x: Fraction, j: int) -> Fraction:
    """S_j = sum_{i >= j} C(i, j) |a_i| |x|^(i-j) (the absolute polynomial of y_j = p^(j)/j!)."""
    return sum(
        (math.comb(i, j) * abs(a) * abs(x) ** (i - j) for i, a in enumerate(coeffs) if i >= j),
        Fraction(0),
    )


def horner_bound(coeffs: Sequence[Fraction], x: Fraction, k: int, e: Fraction) -> list[Fraction]:
    """|p^(j) - computed| <= j! gamma_{2n} S_j for j <= 2, j! gamma_{2n+1} S_j for j >= 3."""
    n = len(coeffs) - 1
    out = []
    for j in range(k + 1):
        if j > n:
            out.append(Fraction(0))
            continue
        cnt = 2 * n + (1 if j >= 3 else 0)
        out.append(math.factorial(j) * gamma(cnt, e) * horner_abs(coeffs, x, j))
    return out


def lagrange_basis(nodes: Sequence[Fraction], x: Fraction) -> list[Fraction]:
    """Return the exact Lagrange basis values l_j(x)."""
    out = []
    for j, xj in enumerate(nodes):
        v = Fraction(1)
        for k, xk in enumerate(nodes):
            if k != j:
                v *= (x - xk) / (xj - xk)
        out.append(v)
    return out


def lagrange_bound(
    nodes: Sequence[Fraction], values: Sequence[Fraction], x: Fraction, e: Fraction
) -> Fraction:
    """gamma_{5n+5} sum_j |l_j(x) f_j| (n + 1 nodes); 0 at a node (the exact-hit branch)."""
    if x in nodes:
        return Fraction(0)
    n = len(nodes) - 1
    s = sum(
        (abs(lj * fj) for lj, fj in zip(lagrange_basis(nodes, x), values, strict=True)),
        Fraction(0),
    )
    return gamma(5 * n + 5, e) * s


def hermite_abs_table(
    nodes: Sequence[Fraction], mult: Sequence[int], data: Sequence[Fraction]
) -> list[Fraction]:
    """|T|: the divided-difference table of |data| with its entries added (independent loop).

    Confluent: |f^(d)|/d!; otherwise (T_i + T_{i-1})/|z_i - z_{i-d}|; returns the top entry of
    every depth (the coefficients' absolute counterparts).
    """
    z = expand(nodes, mult)
    owner = [i for i, m in enumerate(mult) for _ in range(m)]
    first = [sum(mult[:i]) for i in range(len(mult))]
    t = [abs(data[first[owner[i]]]) for i in range(len(z))]
    for d in range(1, len(z)):
        for i in range(len(z) - 1, d - 1, -1):
            if z[i] == z[i - d]:
                t[i] = abs(data[first[owner[i]] + d]) / math.factorial(d)
            else:
                t[i] = (t[i] + t[i - 1]) / abs(z[i] - z[i - d])
    return t


def table_count(d: int) -> int:
    """Return ADR-0019 §3's count for a depth-d coefficient: 3 a level, +1 for a d! division.

    Valid but loose by one (the longest path has 3d roundings); the stated bounds use the exact
    longest-path counts of :func:`table_counts` instead (amendment of 2026-12-26).
    """
    return 3 * d + 1


def table_counts(nodes: Sequence[Fraction], mult: Sequence[int]) -> list[int]:
    """Return the longest rounding path into every Newton coefficient, by the table's recurrence.

    Depth 0: 0. A confluent entry f^(d)/d!: 0 for d <= 2 (exact), 1 for d >= 3 (one division). A
    non-confluent entry: 3 (node difference, value difference, division) plus the longer of its two
    inputs. At most 3d for a depth-d coefficient.
    """
    z = expand(nodes, mult)
    cnt = [0] * len(z)
    for d in range(1, len(z)):
        for i in range(len(z) - 1, d - 1, -1):
            if z[i] == z[i - d]:
                cnt[i] = 0 if d <= 2 else 1
            else:
                cnt[i] = 3 + max(cnt[i], cnt[i - 1])
    return cnt


def eval_count(k: int, nn: int) -> int:
    """Count roundings on a path from c_k into y_j: 3 a level, +1 for adding c_k (not the top)."""
    return 3 * (nn - 1) if k == nn - 1 else 3 * k + 1


def elementary(values: Sequence[Fraction], r: int) -> Fraction:
    """Return the elementary symmetric polynomial e_r of the values (e_0 = 1)."""
    poly = [Fraction(1)]
    for v in values:
        nxt = [*poly, Fraction(0)]
        for i in range(len(poly), 0, -1):
            nxt[i] += nxt[i - 1] * v
        poly = nxt
    return poly[r] if 0 <= r < len(poly) else Fraction(0)


def hermite_bound(  # noqa: PLR0913, PLR0917 - the method's own inputs
    nodes: Sequence[Fraction],
    mult: Sequence[int],
    data: Sequence[Fraction],
    x: Fraction,
    k: int,
    e: Fraction,
) -> list[Fraction]:
    """|p^(j) - computed| <= j! sum_k gamma_{P_k + o_j} |T|_k e_{k-j}(|x - z_0| .. |x - z_{k-1}|).

    P_k = table_counts()[k] + eval_count(k, N); o_j = 1 for the rounded j! product (j >= 3).
    """
    z = expand(nodes, mult)
    nn = len(z)
    tab = hermite_abs_table(nodes, mult, data)
    tc = table_counts(nodes, mult)
    dist = [abs(x - zi) for zi in z]
    out = []
    for j in range(k + 1):
        tot = Fraction(0)
        for kk in range(j, nn):
            cnt = tc[kk] + eval_count(kk, nn) + (1 if j >= 3 else 0)
            tot += gamma(cnt, e) * tab[kk] * elementary(dist[:kk], kk - j)
        out.append(math.factorial(j) * tot)
    return out


def hermite_coeff_bound(
    nodes: Sequence[Fraction], mult: Sequence[int], data: Sequence[Fraction], e: Fraction
) -> list[Fraction]:
    """Return gamma_{c_d} |T|_d per Newton coefficient; c_d its longest path (<= 3d)."""
    tab = hermite_abs_table(nodes, mult, data)
    tc = table_counts(nodes, mult)
    return [gamma(c, e) * t for c, t in zip(tc, tab, strict=True)]


@dataclass(frozen=True)
class SplineBound:
    """The derived spline bounds: moment error and the three evaluation bounds."""

    delta_m: Fraction
    s: Fraction
    s1: Fraction
    s2: Fraction


def spline_bound(
    xs: Sequence[Fraction], ys: Sequence[Fraction], end: End, x: Fraction, e: Fraction
) -> SplineBound:
    """Return the ADR-0019 amendment's spline bound (exact moments from the exact solve).

    delta_M = (2R + 3 eta_A ||M||) / (1 - 3 eta_A),
    eta_A = gamma_2 + gamma_4 (1 + gamma_2)/(1 - gamma_1),
    R = max_i gamma_5 rho_i / D_ii; then per-term gamma counts of s (12, 8, 7), s' (9, 5, 5) and
    s'' (5), with |M_i| replaced by |M_i| + delta_M, plus delta_M times the moments' |coefficients|.
    """
    n = len(xs) - 1
    mom = spline_moments(Exact(), xs, ys, end)
    h = [xs[i + 1] - xs[i] for i in range(n)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n)]
    g1, g2, g4, g5 = gamma(1, e), gamma(2, e), gamma(4, e), gamma(5, e)
    eta = g2 + g4 * (1 + g2) / (1 - g1)
    rows = list(range(n + 1)) if end.clamped else list(range(1, n))
    big_r = Fraction(0)
    for i in rows:
        if end.clamped and i == 0:
            rho, dii = 6 * (abs(d[0]) + abs(end.left or Fraction(0))), 2 * h[0]
        elif end.clamped and i == n:
            rho, dii = 6 * (abs(d[n - 1]) + abs(end.right or Fraction(0))), 2 * h[n - 1]
        else:
            rho, dii = 6 * (abs(d[i]) + abs(d[i - 1])), 2 * (h[i - 1] + h[i])
        big_r = max(big_r, g5 * rho / dii)
    norm_m = max((abs(v) for v in mom), default=Fraction(0))
    dm = Fraction(0) if not rows else (2 * big_r + 3 * eta * norm_m) / (1 - 3 * eta)
    s, s1, s2 = spline_eval_bound(xs, ys, mom, dm, x, e)
    return SplineBound(dm, s, s1, s2)


def spline_eval_bound(  # noqa: PLR0913, PLR0917 - the evaluation's own inputs
    xs: Sequence[Fraction],
    ys: Sequence[Fraction],
    mom: Sequence[Fraction],
    dm: Fraction,
    x: Fraction,
    e: Fraction,
) -> tuple[Fraction, Fraction, Fraction]:
    """Return the bounds of s, s' and s'' given the exact moments and a moment error dm.

    Per-term counts s (12, 8, 7), s' (9, 5, 5), s'' (5); |M_i| replaced by |M_i| + dm; plus dm times
    the moments' |coefficients|. With dm = 0 (the moments given exactly) this is the evaluation
    alone (the SPLINE-EVAL cases).
    """
    i = cell(xs, x)
    hh = xs[i + 1] - xs[i]
    a, b = abs(x - xs[i]), abs(xs[i + 1] - x)
    m0, m1 = abs(mom[i]) + dm, abs(mom[i + 1]) + dm
    y0, y1 = abs(ys[i]), abs(ys[i + 1])
    bs = (
        gamma(12, e) * (m0 * b**3 + m1 * a**3) / (6 * hh)
        + gamma(8, e) * (y0 / hh + m0 * hh / 6) * b
        + gamma(7, e) * (y1 / hh + m1 * hh / 6) * a
        + dm * ((b**3 + a**3) / (6 * hh) + hh * (a + b) / 6)
    )
    bs1 = (
        gamma(9, e) * (m1 * a**2 + m0 * b**2) / (2 * hh)
        + gamma(5, e) * abs(ys[i + 1] - ys[i]) / hh
        + gamma(5, e) * (m1 + m0) * hh / 6
        + dm * ((a**2 + b**2) / (2 * hh) + hh / 3)
    )
    bs2 = gamma(5, e) * (m0 * b + m1 * a) / hh + dm * (a + b) / hh
    return bs, bs1, bs2


def bilinear_weights(
    xs: Sequence[Fraction], ys: Sequence[Fraction], x: Fraction, y: Fraction
) -> tuple[int, int, Fraction, Fraction, Fraction, Fraction]:
    """Cell indices and exact t, tb, s, sb."""
    ix, iy = cell(xs, x), cell(ys, y)
    hx, hy = xs[ix + 1] - xs[ix], ys[iy + 1] - ys[iy]
    return (
        ix,
        iy,
        (x - xs[ix]) / hx,
        (xs[ix + 1] - x) / hx,
        (y - ys[iy]) / hy,
        (ys[iy + 1] - y) / hy,
    )


def bilinear_bound(  # noqa: PLR0913, PLR0917 - the method's own inputs
    xs: Sequence[Fraction],
    ys: Sequence[Fraction],
    grid: Sequence[Fraction],
    x: Fraction,
    y: Fraction,
    e: Fraction,
) -> tuple[Fraction, Fraction, Fraction]:
    """Return gamma_11 sum |w_k f_k| and gamma_8 per partial (re-derived; the ADR said gamma_9)."""
    nx = len(xs)
    ix, iy, t, tb, s, sb = bilinear_weights(xs, ys, x, y)
    f00, f10 = grid[iy * nx + ix], grid[iy * nx + ix + 1]
    f01, f11 = grid[(iy + 1) * nx + ix], grid[(iy + 1) * nx + ix + 1]
    hx, hy = xs[ix + 1] - xs[ix], ys[iy + 1] - ys[iy]
    val = gamma(11, e) * (
        abs(tb * sb * f00) + abs(t * sb * f10) + abs(tb * s * f01) + abs(t * s * f11)
    )
    fx = gamma(8, e) * (abs(sb) * (abs(f10) + abs(f00)) + abs(s) * (abs(f11) + abs(f01))) / abs(hx)
    fy = gamma(8, e) * (abs(tb) * (abs(f01) + abs(f00)) + abs(t) * (abs(f11) + abs(f10))) / abs(hy)
    return val, fx, fy


# --- cases -------------------------------------------------------------------------------------


def seeded(label: str, count: int, lo: float = -1.0, hi: float = 1.0) -> list[Fraction]:
    """Seeded binary64 values in [lo, hi) (every bit random), as exact rationals."""
    rng = random.Random(f"interp-data:{label}")  # noqa: S311 - reproducible data
    return [Fraction(lo + (hi - lo) * rng.random()) for _ in range(count)]


def dy(num: int, den_exp: int) -> Fraction:
    """Return the dyadic num / 2^den_exp."""
    return Fraction(num, 2**den_exp)


@dataclass(frozen=True)
class Case:
    """A registered bound case: one method on exact binary64 inputs, both or one backend."""

    cid: str
    method: str
    backends: tuple[str, ...]
    inputs: dict[str, Any] = field(hash=False)
    note: str = ""


def _horner_cases() -> list[Case]:
    rng_c = seeded("horner-8", 9)
    cancel = [Fraction(math.comb(5, i)) * Fraction(-1, 2) ** (5 - i) for i in range(6)]
    out = [
        Case("HORNER-DYADIC-3", "horner", BACKENDS,
             {"coeffs": [dy(3, 2), dy(-1, 1), dy(5, 3), dy(1, 2)], "x": dy(3, 3), "k": 3}),
        Case("HORNER-SEEDED-8", "horner", BACKENDS,
             {"coeffs": rng_c, "x": seeded("horner-8-x", 1)[0], "k": 4}),
        Case("HORNER-LEADING-8", "horner", BACKENDS,
             {"coeffs": [Fraction(0)] * 8 + [Fraction(1)], "x": dy(3, 2), "k": 2},
             "x^8: the leading coefficient's path has all 2n roundings"),
        Case("HORNER-CANCEL-5", "horner", BACKENDS,
             {"coeffs": cancel, "x": dy(1, 1) + dy(1, 10), "k": 5},
             "(x - 1/2)^5 expanded, near its root"),
    ]  # fmt: skip
    # ROADMAP 13.2 (review of 13.1): the rounded j! constant, j >= 23 in binary64 and j >= 37 in
    # double-double, on a degree-38 polynomial with every derivative requested.
    out.append(
        Case("HORNER-ROUNDED-FACT-38", "horner", BACKENDS,
             {"coeffs": seeded("horner-38", 39), "x": seeded("horner-38-x", 1)[0], "k": 38},
             "j! rounded for j >= 23 (f64) and j >= 37 (double-double)")
    )  # fmt: skip
    for n in (8, 16):
        co = [Fraction(0)] * (n + 1)
        co[n] = Fraction(3, 4) * Fraction(1, 2**52)
        co[n - 1] = Fraction(1)
        out.append(
            Case(
                f"HORNER-DERIV-REPRO-{n}",
                "horner",
                ("F64",),
                {"coeffs": co, "x": Fraction(1), "k": n - 1},
                "refuting check of 008bf63: the former gamma_{2(n-j)} fails",
            )
        )
    return out


def _lagrange_cases() -> list[Case]:
    equi = [dy(k, 3) for k in range(6)]
    cheb = [Fraction(math.cos((2 * k + 1) * math.pi / 18)) for k in range(9)]
    return [
        Case("LAGRANGE-EQUI-5", "lagrange", BACKENDS,
             {"nodes": equi, "values": seeded("lag-equi", 6), "x": dy(13, 5)}),
        Case("LAGRANGE-CHEB-8", "lagrange", BACKENDS,
             {"nodes": cheb, "values": seeded("lag-cheb", 9), "x": dy(-7, 4)}),
        Case("LAGRANGE-CALLER-ORDER-4", "lagrange", BACKENDS,
             {"nodes": [dy(3, 2), dy(0, 0), dy(1, 1), dy(-1, 1), dy(5, 2)],
              "values": [dy(1, 0), dy(-3, 1), dy(5, 2), dy(7, 3), dy(-1, 2)], "x": dy(9, 4)}),
        Case("LAGRANGE-NODE-HIT", "lagrange", BACKENDS,
             {"nodes": equi, "values": seeded("lag-equi", 6), "x": dy(3, 3)},
             "x equal to a node returns that node's value exactly (bound 0)"),
    ]  # fmt: skip


def _hermite_cases() -> list[Case]:
    return [
        Case("HERMITE-M2-3", "hermite", BACKENDS,
             {"nodes": [dy(0, 0), dy(1, 1), dy(1, 0)], "mult": [2, 2, 2],
              "data": seeded("herm-m2", 6), "x": dy(5, 4), "k": 2}),
        Case("HERMITE-MIXED-3", "hermite", BACKENDS,
             {"nodes": [dy(0, 0), dy(3, 2), dy(1, 0)], "mult": [3, 1, 2],
              "data": seeded("herm-mixed", 6), "x": dy(9, 4), "k": 3}),
        Case("HERMITE-DUAL-PRIME-4", "hermite", BACKENDS,
             {"nodes": [dy(0, 0), dy(1, 0), dy(2, 0), dy(3, 0)], "mult": [1, 1, 1, 1],
              "data": [dy(1, 0), dy(3, 0), dy(-2, 0), dy(5, 0)], "x": dy(1, 0), "k": 1},
             "Lagrange's Dual-at-node case: p'(1) = -14/3 from Hermite with every m_i = 1"),
        Case("HERMITE-EVAL-C0", "hermite", BACKENDS,
             {"nodes": [dy(3, 2)], "mult": [2], "data": [Fraction(1), Fraction(0)],
              "x": dy(5, 1), "k": 0},
             "f = 1, f' = 0: only c_0's evaluation path (the add, count 1)"),
        Case("HERMITE-EVAL-TOP", "hermite", BACKENDS,
             {"nodes": [dy(3, 2)], "mult": [2], "data": [Fraction(0), Fraction(1)],
              "x": dy(5, 1), "k": 1},
             "f = 0, f' = 1: only the top coefficient's path, 3 (N - 1)"),
        Case("HERMITE-COEFFS-M4", "hermite-coeffs", BACKENDS,
             {"nodes": [dy(3, 2)], "mult": [4],
              "data": [Fraction(1), dy(-1, 1), dy(3, 2), dy(5, 1)], "x": dy(3, 2), "k": 0},
             "one node of multiplicity 4: c_3, the third derivative over 3!, is one division"),
        hermite_repro_two_nodes(),
        hermite_repro_confluent(),
        # ROADMAP 13.2 (review of 13.1): the rounded j! output constant and the largest exact
        # r! divisions: multiplicity 23 (r! exact up to 22!, f64's limit) and 37 (36!, DD's).
        Case("HERMITE-ROUNDED-FACT-M23", "hermite", BACKENDS,
             {"nodes": [dy(0, 0), dy(1, 0)], "mult": [23, 15], "data": seeded("herm-m23", 38),
              "x": dy(3, 3), "k": 37},
             "multiplicity 23 (r! up to 22!); outputs j >= 23 (f64) and j = 37 (double-double) "
             "use the rounded j!"),
        Case("HERMITE-ROUNDED-FACT-M37-DD", "hermite", ("DD",),
             {"nodes": [dy(0, 0), dy(1, 1)], "mult": [37, 1], "data": seeded("herm-m37", 38),
              "x": dy(1, 2), "k": 37},
             "multiplicity 37 (r! up to 36!, double-double only: f64 refuses it); output j = 37 "
             "uses the rounded 37!"),
    ]  # fmt: skip


def _search(
    label: str, draws: int, fn: Callable[[random.Random], tuple[float, dict[str, Any]]]
) -> dict[str, Any]:
    """Return the seeded draw with the largest ratio fn returns."""
    rng = random.Random(f"interp-search:{label}")  # noqa: S311 - reproducible search
    best: tuple[float, dict[str, Any]] = (-1.0, {})
    for _ in range(draws):
        r, inp = fn(rng)
        if r > best[0]:
            best = (r, inp)
    return best[1]


#: Seeded draws of the two divided-difference reproducer searches.
SEARCH_DRAWS = 4000


def _two_nodes(rng: random.Random) -> tuple[float, dict[str, Any]]:
    f0, f1 = -rng.uniform(1, 2), rng.uniform(1, 2)
    x0, x1 = rng.uniform(0.1, 0.2), rng.uniform(0.3, 0.7)
    c = (f1 - f0) / (x1 - x0)
    exact = (Fraction(f1) - Fraction(f0)) / (Fraction(x1) - Fraction(x0))
    scale = (abs(Fraction(f0)) + abs(Fraction(f1))) / abs(Fraction(x1) - Fraction(x0))
    ratio = float(abs(Fraction(c) - exact) / scale * 2**53)
    inp = {"nodes": [Fraction(x0), Fraction(x1)], "mult": [1, 1],
           "data": [Fraction(f0), Fraction(f1)], "x": Fraction(x0), "k": 0}  # fmt: skip
    return ratio, inp


def hermite_repro_two_nodes() -> Case:
    """Return the two-node divided-difference case (the former gamma_K undercounted)."""
    inp = _search("two-nodes", SEARCH_DRAWS, _two_nodes)
    return Case("HERMITE-DD-REPRO-2NODES", "hermite-coeffs", BACKENDS, inp,
                "refuting check of 008bf63: c1 = (f1 - f0)/(x1 - x0) beyond gamma_1")  # fmt: skip


def _confluent(rng: random.Random) -> tuple[float, dict[str, Any]]:
    f0, g0, f1 = rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2)
    x0, x1 = rng.uniform(0.1, 0.2), rng.uniform(0.3, 0.7)
    nodes, mult = [Fraction(x0), Fraction(x1)], [2, 1]
    data = [Fraction(f0), Fraction(g0), Fraction(f1)]
    c = hermite_coeffs(Native(), nodes, mult, data)
    exact = hermite_coeffs(Exact(), nodes, mult, data)
    tab = hermite_abs_table(nodes, mult, data)
    ratio = float(abs(Fraction(c[2]) - exact[2]) / tab[2] * 2**53) if tab[2] else 0.0
    return ratio, {"nodes": nodes, "mult": mult, "data": data, "x": Fraction(x0), "k": 0}


def hermite_repro_confluent() -> Case:
    """Return the (x0, x0, x1) case of the refuting check (depth 2 beyond gamma_2)."""
    inp = _search("confluent", SEARCH_DRAWS, _confluent)
    return Case(
        "HERMITE-DD-REPRO-CONFLUENT",
        "hermite-coeffs",
        ("F64",),
        inp,
        "refuting check of 008bf63: depth-2 coefficient of (x0, x0, x1) beyond gamma_2",
    )


#: The bilinear complement reproducer of the refuting check (ADR-0019 5.).
BILIN_REPRO = {
    "x0": 0.10107761905709256,  # lint: allow-literal(registered reproducer)
    "x1": 3.0033228968137826,  # lint: allow-literal(registered reproducer)
    "x": 3.00332289681152,  # lint: allow-literal(registered reproducer)
    "f00": 1e20,  # lint: allow-literal(registered reproducer)
}


def _spline_cases() -> list[Case]:
    xs = [dy(0, 0), dy(1, 2), dy(5, 3), dy(1, 0), dy(3, 1), dy(9, 2), dy(5, 0)]
    ys = seeded("spline-y", 7)
    return [
        Case("SPLINE-NATURAL-6", "spline", BACKENDS,
             {"xs": xs, "ys": ys, "end": End(), "x": dy(23, 4)}),
        Case("SPLINE-CLAMPED-6", "spline", BACKENDS,
             {"xs": xs, "ys": ys, "end": End(dy(1, 1), dy(-3, 2)), "x": dy(7, 3)}),
        Case("SPLINE-NATURAL-1", "spline", BACKENDS,
             {"xs": [dy(0, 0), dy(3, 1)], "ys": [dy(1, 0), dy(-1, 2)], "end": End(),
              "x": dy(3, 2)}, "one interval: the moments are exact zeros"),
        Case("SPLINE-TIE-KNOT", "spline", BACKENDS,
             {"xs": xs, "ys": ys, "end": End(dy(1, 1), dy(-3, 2)), "x": dy(1, 0)},
             "x at an interior knot uses the interval to its right"),
        Case("SPLINE-EVAL-M1-NEAR-X0", "spline-eval", BACKENDS,
             {"xs": [dy(1, 1), dy(7, 2)], "ys": [Fraction(0), Fraction(0)],
              "moments": [Fraction(0), Fraction(1)], "x": dy(33, 6)},
             "given moments: the 7-count term of s, the 5-count t3 of s', the 5 of s''"),
        Case("SPLINE-EVAL-M0-NEAR-X1", "spline-eval", BACKENDS,
             {"xs": [dy(1, 1), dy(7, 2)], "ys": [Fraction(0), Fraction(0)],
              "moments": [Fraction(1), Fraction(0)], "x": dy(111, 6)},
             "given moments: the 8-count term of s"),
        Case("SPLINE-EVAL-M1-EXTRAPOLATE", "spline-eval", BACKENDS,
             {"xs": [dy(1, 1), dy(7, 2)], "ys": [Fraction(0), Fraction(0)],
              "moments": [Fraction(0), Fraction(1)], "x": dy(19, 1)},
             "given moments, x = x1 + 2h (Domain::Extrapolate): the 12 of s and the 9 of s'"),
        Case("SPLINE-EVAL-VALUES", "spline-eval", BACKENDS,
             {"xs": [dy(1, 1), dy(7, 2)], "ys": [dy(3, 2), dy(-5, 3)],
              "moments": [Fraction(0), Fraction(0)], "x": dy(11, 4)},
             "given zero moments: the 5-count data term of s'"),
        Case("SPLINE-MOMENTS-ALT-CLAMPED-32", "spline-moments", BACKENDS,
             {"xs": [Fraction(i) for i in range(33)],
              "ys": [Fraction((-1) ** i) for i in range(33)], "end": End(Fraction(0), Fraction(0))},
             "alternating data: the moment error reaches 3/4 of delta_M"),
        Case("SPLINE-MOMENTS-QUAD-CLAMPED-32", "spline-moments", BACKENDS,
             {"xs": [Fraction(i) for i in range(33)],
              "ys": [Fraction(i * i) for i in range(33)], "end": End(Fraction(0), Fraction(64))},
             "x^2 data: constant moments, the 3 eta ||M|| term dominant"),
        Case("SPLINE-COMPLEMENT-REPRO", "spline", ("F64",),
             {"xs": [Fraction(BILIN_REPRO["x0"]), Fraction(BILIN_REPRO["x1"])],
              "ys": [Fraction(BILIN_REPRO["f00"]), Fraction(0)], "end": End(),
              "x": Fraction(BILIN_REPRO["x"])},
             "the bilinear reproducer's data on a spline: b = h - a would miss the bound"),
    ]  # fmt: skip


def _bilinear_cases() -> list[Case]:
    xs = [dy(0, 0), dy(3, 2), dy(5, 2)]
    ys = [dy(-1, 0), dy(1, 2), dy(2, 0)]
    r = BILIN_REPRO
    rx = [Fraction(r["x0"]), Fraction(r["x1"])]
    return [
        Case("BILINEAR-3X3", "bilinear", BACKENDS,
             {"xs": xs, "ys": ys, "grid": seeded("bil-grid", 9), "x": dy(13, 3), "y": dy(3, 3)}),
        Case("BILINEAR-COMPLEMENT-REPRO", "bilinear", ("F64",),
             {"xs": rx, "ys": [dy(0, 0), dy(1, 0)],
              "grid": [Fraction(r["f00"]), Fraction(0), Fraction(0), Fraction(0)],
              "x": Fraction(r["x"]), "y": dy(0, 0)},
             "refuting check of 008bf63: 1 - t from the rounded t gives 2.4e12 u"),
    ]  # fmt: skip


def cases() -> list[Case]:
    """Every registered bound case, in registration order."""
    return [
        *_horner_cases(),
        *_lagrange_cases(),
        *_hermite_cases(),
        *_spline_cases(),
        *_bilinear_cases(),
    ]


# --- running a case ------------------------------------------------------------------------------


def run(A: Arith, case: Case) -> list[Any]:  # noqa: PLR0911 - one return per method
    """Return the case's outputs under one arithmetic (value, then derivatives)."""
    p = case.inputs
    if case.method == "horner":
        # The value from ``horner`` (the API's value-only entry), the derivatives from
        # ``horner_derivs``; both follow the same order for the value.
        return [horner(A, p["coeffs"], p["x"]), *horner_derivs(A, p["coeffs"], p["x"], p["k"])[1:]]
    if case.method == "lagrange":
        return [lagrange_eval(A, p["nodes"], p["values"], p["x"])]
    if case.method == "hermite":
        z = expand(p["nodes"], p["mult"])
        co = hermite_coeffs(A, p["nodes"], p["mult"], p["data"])
        return hermite_eval(A, z, co, p["x"], p["k"])
    if case.method == "hermite-coeffs":
        return hermite_coeffs(A, p["nodes"], p["mult"], p["data"])
    if case.method == "spline-moments":
        return spline_moments(A, p["xs"], p["ys"], p["end"])
    if case.method == "spline-eval":
        given = [A.c(m) for m in p["moments"]]
        return list(spline_eval(A, p["xs"], p["ys"], given, p["x"]))
    if case.method == "spline":
        mom = spline_moments(A, p["xs"], p["ys"], p["end"])
        return list(spline_eval(A, p["xs"], p["ys"], mom, p["x"]))
    if case.method == "bilinear":
        return list(bilinear(A, p["xs"], p["ys"], p["grid"], p["x"], p["y"]))
    raise ValueError(f"unknown method {case.method}")


def stated(case: Case, backend: str) -> list[Fraction]:  # noqa: PLR0911 - one per method
    """Return the stated bound of each output of a case on a backend."""
    p = case.inputs
    e = unit(backend)
    if case.method == "horner":
        return horner_bound(p["coeffs"], p["x"], p["k"], e)
    if case.method == "lagrange":
        return [lagrange_bound(p["nodes"], p["values"], p["x"], e)]
    if case.method == "hermite":
        return hermite_bound(p["nodes"], p["mult"], p["data"], p["x"], p["k"], e)
    if case.method == "hermite-coeffs":
        return hermite_coeff_bound(p["nodes"], p["mult"], p["data"], e)
    if case.method == "spline-moments":
        dm = spline_bound(p["xs"], p["ys"], p["end"], p["xs"][0], e).delta_m
        natural = not p["end"].clamped
        last = len(p["xs"]) - 1
        return [Fraction(0) if natural and i in (0, last) else dm for i in range(last + 1)]
    if case.method == "spline-eval":
        return list(spline_eval_bound(p["xs"], p["ys"], p["moments"], Fraction(0), p["x"], e))
    if case.method == "spline":
        b = spline_bound(p["xs"], p["ys"], p["end"], p["x"], e)
        return [b.s, b.s1, b.s2]
    if case.method == "bilinear":
        return list(bilinear_bound(p["xs"], p["ys"], p["grid"], p["x"], p["y"], e))
    raise ValueError(f"unknown method {case.method}")


def round_up_2(v: Fraction) -> Fraction:
    """Round v up to two significant decimal digits (0 stays 0)."""
    if v <= 0:
        return Fraction(0)
    e10 = math.floor(math.log10(float(v))) - 1
    scale = Fraction(10) ** e10
    q = v / scale
    out = math.ceil(q) * scale
    while out / scale >= 100:
        scale *= 10
        out = math.ceil(v / scale) * scale
    return out


@dataclass(frozen=True)
class Outcome:
    """One case on one backend: exact outputs, bounds, enclosure, model and rounded errors."""

    case: Case
    backend: str
    exact: list[Fraction]
    bound: list[Fraction]
    enclosure: list[Fraction]
    model: list[Fraction]
    target: list[Fraction]
    rounded: list[Fraction]
    tiny: int
    #: Whether each correctly rounded result lies inside its enclosure.
    inside: list[bool]


def outcome(case: Case, backend: str) -> Outcome:
    """Run every arithmetic on one case and backend."""
    exact = [Exact().val(v) for v in run(Exact(), case)]
    with iv_prec(IV_BITS):
        boxes = [Interval.ends(v) for v in run(interval(backend), case)]
    enc = [max(abs(lo - ex), abs(hi - ex)) for (lo, hi), ex in zip(boxes, exact, strict=True)]
    bounds = op_bounds(backend)
    model = [Fraction(0)] * len(exact)
    for pat in PATTERNS:
        vals = run(Perturbed(bounds, pat, PREC[backend]), case)
        model = [max(m, abs(v - ex)) for m, v, ex in zip(model, vals, exact, strict=True)]
    rnd_ar = Rounded(PREC[backend], FLOOR[backend])
    rnd_vals = run(rnd_ar, case)
    rounded = [abs(v - ex) for v, ex in zip(rnd_vals, exact, strict=True)]
    inside = [lo <= v <= hi for v, (lo, hi) in zip(rnd_vals, boxes, strict=True)]
    return Outcome(
        case,
        backend,
        exact,
        stated(case, backend),
        enc,
        model,
        [round_up_2(TARGET_FACTOR * m) for m in model],
        rounded,
        rnd_ar.tiny,
        inside,
    )


def outcomes() -> Iterator[Outcome]:
    """Every case on every one of its backends."""
    for case in cases():
        for b in case.backends:
            yield outcome(case, b)


# --- reproducer checks: the former (false) bounds ------------------------------------------------


def former_horner_bound(coeffs: Sequence[Fraction], x: Fraction, j: int) -> Fraction:
    """Return the withdrawn gamma_{2(n-j)} S_j of the 3e0338e draft (reproducer rows only)."""
    n = len(coeffs) - 1
    return gamma(2 * (n - j), Fraction(1, 2**53)) * horner_abs(coeffs, x, j)


def former_bilinear_value(case: Case) -> Fraction:
    """Return the binary64 value with 1 - t taken from the rounded t (the withdrawn order).

    For the complement reproducer only: y on the lower axis (s = 0, sb = 1) and f10 = f01 = f11 = 0,
    so the value is (1 - t) f00.
    """
    p = case.inputs
    x0, x1, x, f00 = (float(p["xs"][0]), float(p["xs"][1]), float(p["x"]), float(p["grid"][0]))
    t = (x - x0) / (x1 - x0)
    return Fraction((1.0 - t) * 1.0 * f00)


# --- validation (ADR-0019 "Validation and edges", in its order) ---------------------------------


def _finite(q: Val) -> bool:
    return isinstance(q, Fraction) or (isinstance(q, float) and math.isfinite(q))


def _f(q: Val) -> float:
    return float(q)


#: The pinned validation order per method (ADR-0019 amendments of 2026-12-26 and 2026-12-29); the
#: first error wins. BufferShort concerns the constructors' caller buffers (weights, Newton
#: coefficients, moments and work), checked after the input lengths (amendment of 2026-12-29).
ORDER: dict[str, tuple[str, ...]] = {
    "horner": ("Empty", "NotFinite", "TooManyDerivatives"),
    "lagrange": ("Empty", "LengthMismatch", "BufferShort", "NotFinite", "DuplicateNode", "SpanOverflow", "WeightRange", "OutOfRange", "IntermediateRange"),  # noqa: E501 - one line per method
    "hermite": ("Empty", "LengthMismatch", "BufferShort", "NotFinite", "ZeroMultiplicity", "TooManyDerivatives", "DuplicateNode", "SpanOverflow", "OutOfRange"),  # noqa: E501 - one line per method
    "spline": ("Empty", "LengthMismatch", "BufferShort", "NotFinite", "NotIncreasing", "SpanOverflow", "OutOfRange"),  # noqa: E501 - one line per method
    "bilinear": ("Empty", "LengthMismatch", "NotFinite", "NotIncreasing", "SpanOverflow", "OutOfRange"),  # noqa: E501 - one line per method
}  # fmt: skip


def _nodes(p: dict[str, Any]) -> list[float]:
    return [_f(v) for v in p["nodes"]]


def _axes(method: str, p: dict[str, Any]) -> list[list[Any]]:
    return [p["xs"]] if method == "spline" else [p["xs"], p["ys"]]


def _pts(method: str, p: dict[str, Any]) -> list[Any]:
    return [p["x"]] if method == "spline" else [p["x"], p["y"]]


def _weights_bad(nodes: list[float]) -> bool:
    for j, xj in enumerate(nodes):
        w = 1.0
        for k, xk in enumerate(nodes):
            if k != j:
                w *= xj - xk
        if abs(w) < FLOOR_F64 or not math.isfinite(w) or not math.isfinite(1.0 / w):
            return True  # 0, subnormal (the no-underflow hypothesis) or inf
    return False


def _lagrange_intermediate(p: dict[str, Any]) -> bool:
    nodes, x = _nodes(p), _f(p["x"])
    if x in nodes:
        return False
    # The product starts from its first difference. A subnormal l(x) is refused (founder decision
    # 2026-12-29); every partial product counts, since one below the floor rounds with an absolute
    # error the bounds do not cover even when the final l(x) is normal, and the floor is the
    # backend's (maintainer engineering choices, accepted by the founder 2026-12-30; ADR-0019
    # amendment of 2026-12-29). The model forms l(x) in binary64. On the floor rows of double-double
    # (nodes 1, 0) that gives the double-double result only because its low word underflows:
    # x - 1 = -1 + x is exact in double-double, and the product's low word x^2 = 2^-1920 is below
    # 2^-1074, so it flushes to 0 and the computed l(x) is -x, the same as binary64's.
    floor = ELL_FLOOR[p.get("backend", "F64")]
    ell, low = 1.0, False
    for v in nodes:
        ell *= x - v
        low = low or abs(ell) < floor
    if low or not math.isfinite(ell):
        return True  # a partial product below the floor (l(x) = 0 included), or l(x) not finite
    tot = 0.0
    for j, (xj, fj) in enumerate(zip(nodes, p["values"], strict=True)):
        w = 1.0
        for k, xk in enumerate(nodes):
            if k != j:
                w *= xj - xk
        tot += (1.0 / w) * _f(fj) / (x - xj)
    return not math.isfinite(tot) or not math.isfinite(ell * tot)  # the sum or the result


def _fails(method: str, err: str, p: dict[str, Any]) -> bool:  # noqa: PLR0911, PLR0912
    """Whether one check of the pinned order fires on an input set."""
    inside = p.get("domain", "Inside") == "Inside"
    if method == "horner":
        if err == "Empty":
            return not p["coeffs"]
        if err == "NotFinite":
            return not _finite(p["x"])
        return bool(p["k"] > MAX_FACT_F64)
    if method in ("lagrange", "hermite"):
        if err == "Empty":
            return not p["nodes"]
        if err == "LengthMismatch":
            vals = p["values"] if method == "lagrange" else p["mult"]
            return len(vals) != len(p["nodes"]) or (
                method == "hermite" and len(p["data"]) != sum(p["mult"])
            )
        if err == "BufferShort":
            need = len(p["nodes"]) if method == "lagrange" else sum(p["mult"])
            key = "weights_len" if method == "lagrange" else "coeffs_len"
            return bool(p.get(key, need) < need)
        if err == "NotFinite":
            return not all(_finite(v) for v in p["nodes"]) or not _finite(p["x"])
        if err == "ZeroMultiplicity":
            return any(m == 0 for m in p["mult"])
        if err == "TooManyDerivatives":
            return bool(max(p["mult"]) - 1 > EXACT_FACT[p.get("backend", "F64")])
        nodes = _nodes(p)
        if err == "DuplicateNode":
            return len(set(nodes)) != len(nodes)  # +0.0 == -0.0 as floats
        if err == "SpanOverflow":
            return not math.isfinite(max(nodes) - min(nodes))
        if err == "WeightRange":
            return _weights_bad(nodes)
        if err == "OutOfRange":
            return inside and not min(nodes) <= _f(p["x"]) <= max(nodes)
        return _lagrange_intermediate(p)
    axes, pts = _axes(method, p), _pts(method, p)
    if err == "Empty":
        return any(len(ax) < 2 for ax in axes)
    if err == "LengthMismatch":
        expect = len(p["xs"]) if method == "spline" else len(p["xs"]) * len(p["ys"])
        return len(p["ys"] if method == "spline" else p["grid"]) != expect
    if err == "BufferShort":
        k = len(p["xs"])  # knots
        need = spline_work_len(k) or 0  # k >= 2 here: Empty runs first
        return bool(p.get("moments_len", k) < k or p.get("work_len", need) < need)
    if err == "NotFinite":
        return not all(_finite(v) for ax in axes for v in ax) or not all(_finite(v) for v in pts)
    if err == "NotIncreasing":
        return any(_f(a) >= _f(b) for ax in axes for a, b in itertools.pairwise(ax))
    if err == "SpanOverflow":
        return any(not math.isfinite(_f(ax[-1]) - _f(ax[0])) for ax in axes)
    return inside and any(
        not _f(ax[0]) <= _f(v) <= _f(ax[-1]) for ax, v in zip(axes, pts, strict=True)
    )


def spline_work_len(knots: int) -> int | None:
    """Return the work length ``CubicSpline::new`` needs: one entry per knot, None below 2 knots.

    The elimination's pivots; its right-hand side lives in the moments buffer (ADR-0019 amendment
    of 2026-12-29).
    """
    return knots if knots >= 2 else None


def validate(method: str, p: dict[str, Any]) -> str | None:
    """Return the error variant ADR-0019 assigns to an input set, or None.

    Inputs are floats (non-finite allowed) or Fractions; the checks run in :data:`ORDER`.
    """
    if method not in ORDER:
        raise ValueError(f"unknown method {method}")
    return next((err for err in ORDER[method] if _fails(method, err, p)), None)


#: Behaviour inputs (ADR-0019 "Validation and edges"); their outcomes are registered in 13.2 and
#: checked in the tests against a table written from the ADR, not from :func:`validate`.
INF = math.inf
NAN = math.nan
TINY = math.ldexp(1.0, -1074)
#: Finite values whose difference overflows binary64, and one above them (span edges).
HUGE = 1.5e308  # lint: allow-literal(edge)
HUGER = 1.7e308  # lint: allow-literal(edge)
#: The abscissa of the subnormal l(x) row (review of 13.1): 1.2345 x 2^-1040, itself subnormal.
ELL_SUBNORMAL_X = math.ldexp(1.2345, -1040)  # lint: allow-literal(edge)
BEHAVIOUR: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("HORNER-EMPTY", "horner", {"coeffs": [], "x": 0.5, "k": 0}),
    ("HORNER-K171", "horner", {"coeffs": [1.0, 2.0], "x": 0.5, "k": 171}),
    ("HORNER-K170", "horner", {"coeffs": [1.0, 2.0], "x": 0.5, "k": 170}),
    ("HORNER-X-NAN", "horner", {"coeffs": [1.0], "x": NAN, "k": 0}),
    ("HORNER-X-NAN-K171", "horner", {"coeffs": [1.0], "x": NAN, "k": 171}),
    ("HORNER-EMPTY-X-NAN", "horner", {"coeffs": [], "x": NAN, "k": 0}),
    ("LAGRANGE-EMPTY-LENGTH", "lagrange", {"nodes": [], "values": [1.0], "x": 0.0}),
    ("LAGRANGE-LENGTH-NAN", "lagrange", {"nodes": [0.0, NAN], "values": [1.0], "x": 0.5}),
    # The NaN is a node, so Lagrange::new refuses it before evaluation sees x (ROADMAP 13.2: the
    # constructor's checks run before eval's; 13.1 had the NaN in x).
    ("LAGRANGE-NAN-DUPLICATE", "lagrange",
     {"nodes": [0.0, 0.0, NAN], "values": [1.0, 2.0, 3.0], "x": 0.5}),
    ("LAGRANGE-DUPLICATE-SPAN", "lagrange",
     {"nodes": [-HUGE, HUGE, HUGE], "values": [1.0, 2.0, 3.0],
      "x": 0.0}),
    ("LAGRANGE-WEIGHT-OUT", "lagrange",
     {"nodes": [0.0, math.ldexp(1.0, -600), math.ldexp(1.0, -599)], "values": [1.0, 2.0, 3.0],
      "x": 1.0}),
    ("LAGRANGE-OUT-ELL", "lagrange", {"nodes": [0.0, 0.5, 0.25], "values": [1.0, 2.0, 3.0],
                                       "x": -TINY}),
    ("LAGRANGE-SUM-OVERFLOW", "lagrange",
     {"nodes": [0.0, 1.0], "values": [1e300, 1e300], "x": 1e-10}),
    # The node difference 2^-1023 is subnormal while its reciprocal 2^1023 is finite, so only the
    # no-underflow floor refuses it; x is a node, so nothing at evaluation intervenes.
    ("LAGRANGE-WEIGHT-SUBNORMAL", "lagrange",
     {"nodes": [0.0, math.ldexp(1.0, -1023)], "values": [1.0, 2.0], "x": 0.0}),
    ("HERMITE-EMPTY-LENGTH", "hermite", {"nodes": [], "mult": [1], "data": [1.0], "x": 0.0}),
    ("HERMITE-LENGTH-NAN", "hermite", {"nodes": [NAN], "mult": [1, 1], "data": [1.0], "x": 0.0}),
    ("HERMITE-NAN-ZERO-MULT", "hermite",
     {"nodes": [NAN, 1.0], "mult": [1, 0], "data": [1.0], "x": 0.5}),
    ("HERMITE-ZERO-MULT-24", "hermite",
     {"nodes": [0.0, 1.0], "mult": [24, 0], "data": [1.0] * 24, "x": 0.5}),
    ("HERMITE-MULT-24-DUPLICATE", "hermite",
     {"nodes": [0.0, 0.0], "mult": [24, 1], "data": [1.0] * 25, "x": 0.0}),
    ("HERMITE-DUPLICATE-SPAN", "hermite",
     {"nodes": [-HUGE, HUGE, HUGE], "mult": [1, 1, 1],
      "data": [1.0, 2.0, 3.0], "x": 0.0}),
    ("HERMITE-SPAN-OUT", "hermite",
     {"nodes": [-HUGE, HUGE], "mult": [1, 1], "data": [1.0, 2.0],
      "x": HUGER}),
    ("SPLINE-EMPTY-LENGTH", "spline", {"xs": [0.0], "ys": [1.0, 2.0], "x": 0.0}),
    ("SPLINE-LENGTH-NAN", "spline", {"xs": [0.0, NAN], "ys": [1.0], "x": 0.5}),
    ("SPLINE-NAN-NOT-INCREASING", "spline", {"xs": [1.0, 0.0, NAN], "ys": [1.0] * 3, "x": 0.5}),
    ("SPLINE-NOT-INCREASING-SPAN", "spline",
     {"xs": [-HUGE, HUGE, HUGE], "ys": [1.0] * 3, "x": 0.0}),
    ("SPLINE-SPAN-OUT", "spline",
     {"xs": [-HUGE, HUGE], "ys": [1.0, 2.0], "x": HUGER}),
    ("BILINEAR-EMPTY-LENGTH", "bilinear",
     {"xs": [0.0], "ys": [0.0, 1.0], "grid": [1.0] * 3, "x": 0.0, "y": 0.5}),
    ("BILINEAR-LENGTH-NAN", "bilinear",
     {"xs": [0.0, 1.0], "ys": [0.0, 1.0], "grid": [1.0] * 3, "x": 0.5, "y": NAN}),
    ("BILINEAR-NAN-NOT-INCREASING", "bilinear",
     {"xs": [0.0, 1.0], "ys": [1.0, 0.0], "grid": [1.0] * 4, "x": NAN, "y": 0.5}),
    ("BILINEAR-NOT-INCREASING-SPAN", "bilinear",
     {"xs": [-HUGE, HUGE, HUGE], "ys": [0.0, 1.0], "grid": [1.0] * 6,
      "x": 0.0, "y": 0.5}),
    ("BILINEAR-SPAN-OUT", "bilinear",
     {"xs": [-HUGE, HUGE], "ys": [0.0, 1.0], "grid": [1.0] * 4,
      "x": 0.0, "y": 2.0}),
    ("LAGRANGE-EMPTY", "lagrange", {"nodes": [], "values": [], "x": 0.0}),
    ("LAGRANGE-LENGTH", "lagrange", {"nodes": [0.0, 1.0], "values": [1.0], "x": 0.5}),
    ("LAGRANGE-NODE-NAN", "lagrange", {"nodes": [0.0, NAN], "values": [1.0, 2.0], "x": 0.5}),
    ("LAGRANGE-X-INF-EXTRAP", "lagrange",
     {"nodes": [0.0, 1.0], "values": [1.0, 2.0], "x": INF, "domain": "Extrapolate"}),
    ("LAGRANGE-X-NAN", "lagrange", {"nodes": [0.0, 1.0], "values": [1.0, 2.0], "x": NAN}),
    ("LAGRANGE-SIGNED-ZERO-NODES", "lagrange",
     {"nodes": [0.0, -0.0], "values": [1.0, 2.0], "x": 0.0}),
    ("LAGRANGE-SPAN", "lagrange",
     {"nodes": [-HUGE, HUGE], "values": [1.0, 2.0], "x": 0.0}),
    ("LAGRANGE-WEIGHT-RANGE", "lagrange",
     {"nodes": [0.0, math.ldexp(1.0, -600), math.ldexp(1.0, -599)], "values": [1.0, 2.0, 3.0],
      "x": math.ldexp(1.0, -601)}),
    ("LAGRANGE-ELL-UNDERFLOW", "lagrange",
     {"nodes": [0.0, 0.5, 0.25], "values": [1.0, 2.0, 3.0], "x": TINY}),
    # l(x) = TINY * (TINY - 0.5) * (TINY - 0.25) rounds to -0 while the sum stays finite (the
    # value at the node 0 is 0), so only the l(x) floor check (l(x) = 0) refuses it.
    ("LAGRANGE-ELL-UNDERFLOW-SUM-FINITE", "lagrange",
     {"nodes": [0.0, 0.5, 0.25], "values": [0.0, 2.0, 3.0], "x": TINY}),
    ("LAGRANGE-OUT-OF-RANGE", "lagrange", {"nodes": [0.0, 1.0], "values": [1.0, 2.0], "x": 2.0}),
    ("LAGRANGE-EXTRAPOLATE", "lagrange",
     {"nodes": [0.0, 1.0], "values": [1.0, 2.0], "x": 2.0, "domain": "Extrapolate"}),
    ("HERMITE-ZERO-MULT", "hermite",
     {"nodes": [0.0, 1.0], "mult": [1, 0], "data": [1.0], "x": 0.5}),
    ("HERMITE-MULT-24", "hermite", {"nodes": [0.0], "mult": [24], "data": [1.0] * 24, "x": 0.0}),
    ("HERMITE-MULT-23", "hermite", {"nodes": [0.0], "mult": [23], "data": [1.0] * 23, "x": 0.0}),
    ("HERMITE-MULT-37-DD", "hermite",
     {"nodes": [0.0], "mult": [37], "data": [1.0] * 37, "x": 0.0, "backend": "DD"}),
    ("HERMITE-MULT-38-DD", "hermite",
     {"nodes": [0.0], "mult": [38], "data": [1.0] * 38, "x": 0.0, "backend": "DD"}),
    ("HERMITE-REPEATED-NODE", "hermite",
     {"nodes": [0.0, 0.0], "mult": [1, 1], "data": [1.0, 2.0], "x": 0.0}),
    ("HERMITE-DATA-LENGTH", "hermite",
     {"nodes": [0.0, 1.0], "mult": [2, 1], "data": [1.0, 2.0], "x": 0.5}),
    ("SPLINE-ONE-KNOT", "spline", {"xs": [0.0], "ys": [1.0], "x": 0.0}),
    ("SPLINE-NOT-INCREASING", "spline", {"xs": [0.0, 1.0, 1.0], "ys": [1.0, 2.0, 3.0], "x": 0.5}),
    ("SPLINE-DECREASING", "spline", {"xs": [1.0, 0.0], "ys": [1.0, 2.0], "x": 0.5}),
    ("SPLINE-X-NAN", "spline", {"xs": [0.0, 1.0], "ys": [1.0, 2.0], "x": NAN}),
    ("SPLINE-OUT-OF-RANGE", "spline", {"xs": [0.0, 1.0], "ys": [1.0, 2.0], "x": -0.5}),
    ("SPLINE-EXTRAPOLATE", "spline",
     {"xs": [0.0, 1.0], "ys": [1.0, 2.0], "x": -0.5, "domain": "Extrapolate"}),
    ("SPLINE-LAST-KNOT", "spline", {"xs": [0.0, 1.0], "ys": [1.0, 2.0], "x": 1.0}),
    ("BILINEAR-GRID-LENGTH", "bilinear",
     {"xs": [0.0, 1.0], "ys": [0.0, 1.0], "grid": [1.0, 2.0, 3.0], "x": 0.5, "y": 0.5}),
    ("BILINEAR-Y-OUT", "bilinear",
     {"xs": [0.0, 1.0], "ys": [0.0, 1.0], "grid": [1.0] * 4, "x": 0.5, "y": 1.5}),
    ("BILINEAR-SPAN", "bilinear",
     {"xs": [-HUGE, HUGE], "ys": [0.0, 1.0], "grid": [1.0] * 4,
      "x": 0.0, "y": 0.5}),
    ("BILINEAR-Y-INF", "bilinear",
     {"xs": [0.0, 1.0], "ys": [0.0, 1.0], "grid": [1.0] * 4, "x": 0.5, "y": -INF}),
    # ROADMAP 13.2. A subnormal l(x) = x (x - 1/2)(x - 1/4), x = 1.2345 2^-1040: l(x) is non-zero
    # and finite, the sum (f_0 = 0) and the result are finite, so only the subnormal check refuses
    # it (founder decision 2026-12-29; the result's relative error would be about 1.9e-10).
    # The partial-product rule and the per-backend floors below are maintainer engineering
    # choices, accepted by the founder on 2026-12-30.
    ("LAGRANGE-ELL-SUBNORMAL", "lagrange",
     {"nodes": [0.0, 0.5, 0.25], "values": [0.0, 2.0, 3.0], "x": ELL_SUBNORMAL_X}),
    # Review of 13.2: the partial product (x - 0.3) x is subnormal while the final l(x), about
    # 4e-284, is normal; a check of the final l(x) alone accepts it (relative error 6.3e-11).
    ("LAGRANGE-ELL-PARTIAL-SUBNORMAL", "lagrange",
     {"nodes": [0.3, 0.0, math.ldexp(1.0, 100)], "values": [0.0, 2.0, 3.0],
      "x": ELL_SUBNORMAL_X}),
    # The floor itself, l(x) = (x - 1) x with x at the floor (accepted) and one binary64 value
    # below it (refused), in binary64 (2^-1022) and in double-double (2^-960). The exact l(x) is
    # x^2 - x, just inside the floor; the computed l(x) is -x, so at the floor, only by rounding:
    # in binary64 x - 1 rounds to -1; in double-double x - 1 = -1 + x is exact and the product's
    # low word x^2 = 2^-1920 underflows to 0 (below 2^-1074). A double-double product that kept
    # that low word would give |l(x)| = 2^-960 - 2^-1920 and refuse AT-FLOOR-DD.
    ("LAGRANGE-ELL-AT-FLOOR", "lagrange",
     {"nodes": [1.0, 0.0], "values": [2.0, 1.0], "x": math.ldexp(1.0, -1022)}),
    ("LAGRANGE-ELL-BELOW-FLOOR", "lagrange",
     {"nodes": [1.0, 0.0], "values": [2.0, 1.0], "x": math.nextafter(math.ldexp(1.0, -1022), 0.0)}),
    ("LAGRANGE-ELL-AT-FLOOR-DD", "lagrange",
     {"nodes": [1.0, 0.0], "values": [2.0, 1.0], "x": math.ldexp(1.0, -960), "backend": "DD"}),
    ("LAGRANGE-ELL-BELOW-FLOOR-DD", "lagrange",
     {"nodes": [1.0, 0.0], "values": [2.0, 1.0], "x": math.nextafter(math.ldexp(1.0, -960), 0.0),
      "backend": "DD"}),
    # Caller buffers (amendment of 2026-12-29): BufferShort after LengthMismatch, before NotFinite.
    ("LAGRANGE-LENGTH-WEIGHTS-SHORT", "lagrange",
     {"nodes": [0.0, 1.0], "values": [1.0], "x": 0.5, "weights_len": 1}),
    ("LAGRANGE-WEIGHTS-SHORT-NAN", "lagrange",
     {"nodes": [0.0, NAN], "values": [1.0, 2.0], "x": 0.5, "weights_len": 1}),
    ("LAGRANGE-WEIGHTS-SHORT", "lagrange",
     {"nodes": [0.0, 1.0], "values": [1.0, 2.0], "x": 0.5, "weights_len": 1}),
    ("HERMITE-LENGTH-COEFFS-SHORT", "hermite",
     {"nodes": [0.0], "mult": [1, 1], "data": [1.0], "x": 0.0, "coeffs_len": 0}),
    ("HERMITE-COEFFS-SHORT-NAN", "hermite",
     {"nodes": [NAN, 1.0], "mult": [1, 1], "data": [1.0, 2.0], "x": 0.5, "coeffs_len": 1}),
    ("HERMITE-COEFFS-SHORT", "hermite",
     {"nodes": [0.0, 1.0], "mult": [2, 1], "data": [1.0, 2.0, 3.0], "x": 0.5, "coeffs_len": 2}),
    ("SPLINE-LENGTH-MOMENTS-SHORT", "spline",
     {"xs": [0.0, 1.0], "ys": [1.0], "x": 0.5, "moments_len": 1}),
    ("SPLINE-WORK-SHORT-NAN", "spline",
     {"xs": [0.0, NAN], "ys": [1.0, 2.0], "x": 0.5, "work_len": 1}),
    ("SPLINE-MOMENTS-SHORT", "spline",
     {"xs": [0.0, 1.0, 2.0], "ys": [1.0, 2.0, 3.0], "x": 0.5, "moments_len": 2}),
    ("SPLINE-WORK-SHORT", "spline",
     {"xs": [0.0, 1.0, 2.0], "ys": [1.0, 2.0, 3.0], "x": 0.5, "work_len": 2}),
    ("SPLINE-BUFFERS-EXACT", "spline",
     {"xs": [0.0, 1.0, 2.0], "ys": [1.0, 2.0, 3.0], "x": 0.5, "moments_len": 3, "work_len": 3}),
)  # fmt: skip


def behaviour() -> list[tuple[str, str | None]]:
    """Return (id, error variant or None) for every behaviour input."""
    return [(bid, validate(m, p)) for bid, m, p in BEHAVIOUR]


def lagrange_dual_at_node() -> tuple[Fraction, Fraction]:
    """Return (the Lagrange branch's derivative at x = x_1, the exact p'(x_1)) for nodes 0..3.

    The exact-hit branch returns f_1 with derivative part 0 (ADR-0019 "Dual numbers"); the exact
    derivative comes from the exact Hermite (every m_i = 1) interpolant.
    """
    case = next(c for c in cases() if c.cid == "HERMITE-DUAL-PRIME-4")
    exact = run(Exact(), case)
    return Fraction(0), Exact().val(exact[1])


def underflow_edge_inputs() -> dict[str, Any]:
    """Return the inputs of the bilinear underflow edge (registered in ``interp_behaviour.csv``)."""
    return {
        "xs": [-(Fraction(2) ** 600), Fraction(2) ** -600],
        "ys": [Fraction(0), Fraction(1)],
        "grid": [Fraction(2) ** 700, Fraction(0), Fraction(0), Fraction(0)],
        "x": Fraction(0),
        "y": Fraction(0),
    }


def bilinear_underflow_edge() -> tuple[Fraction, Fraction, Fraction, int]:
    """Return (exact, binary64 result, stated bound, tiny count) of the underflow edge.

    xs = [-2^600, 2^-600], ys = [0, 1], f00 = 2^700, other corners 0, (x, y) = (0, 0): the
    complement tb = 2^-600/(2^600 + 2^-600) is below the binary64 range, the computed weight is 0,
    and the stated gamma_11 bound (which assumes no underflow) fails. The row records the edge.
    """
    p = underflow_edge_inputs()
    xs, ys, grid, x, y = p["xs"], p["ys"], p["grid"], p["x"], p["y"]
    exact = Exact().val(bilinear(Exact(), xs, ys, grid, x, y)[0])
    ar = Rounded(53, FLOOR["F64"])
    got = bilinear(ar, xs, ys, grid, x, y)[0]
    native = Fraction(bilinear(Native(), xs, ys, grid, x, y)[0])
    rounded = native if native == 0 else got
    bound = bilinear_bound(xs, ys, grid, x, y, unit("F64"))[0]
    return exact, rounded, bound, ar.tiny


# --- dual-number abscissae (ADR-0019 "Dual numbers": calibrated only; ROADMAP 13.2) -------------


class Seed(Fraction):
    """The abscissa that carries the derivative part 1 (a marker type; the value is unchanged)."""

    __slots__ = ()


class DualX:
    """One-direction dual numbers over a base arithmetic, ADR-0013's zero-direction rule applied.

    A value is ``(v, d)`` with ``d`` None for a zero derivative part (a term with a zero part is
    skipped, never computed). Only the abscissa (a :class:`Seed`) has a non-zero part, so no
    divisor carries one in the methods modelled (every divisor is a node, knot or grid difference);
    a divisor with a derivative part raises. Products: d = a.d b.v + a.v b.d, each operation of
    the base arithmetic (so the perturbed model moves each by its registered bound).
    """

    def __init__(self, base: Arith) -> None:
        self.b = base
        self.prec = base.prec

    def c(self, q: Fraction) -> tuple[Val, Val]:  # noqa: D102
        return self.b.c(q), (self.b.c(Fraction(1)) if isinstance(q, Seed) else None)

    def _sum(self, x: Val, y: Val, op: Callable[[Val, Val], Val], neg: bool) -> Val:
        if x is None and y is None:
            return None
        if y is None:
            return x
        if x is None:
            return -y if neg else y
        return op(x, y)

    def add(self, a: tuple[Val, Val], b: tuple[Val, Val]) -> tuple[Val, Val]:  # noqa: D102
        return self.b.add(a[0], b[0]), self._sum(a[1], b[1], self.b.add, neg=False)

    def sub(self, a: tuple[Val, Val], b: tuple[Val, Val]) -> tuple[Val, Val]:  # noqa: D102
        return self.b.sub(a[0], b[0]), self._sum(a[1], b[1], self.b.sub, neg=True)

    def mul(self, a: tuple[Val, Val], b: tuple[Val, Val]) -> tuple[Val, Val]:  # noqa: D102
        left = None if a[1] is None else self.b.mul(a[1], b[0])
        right = None if b[1] is None else self.b.mul(a[0], b[1])
        return self.b.mul(a[0], b[0]), self._sum(left, right, self.b.add, neg=False)

    def div(self, a: tuple[Val, Val], b: tuple[Val, Val]) -> tuple[Val, Val]:  # noqa: D102
        if b[1] is not None:
            raise ValueError("a divisor with a derivative part is not modelled")
        return self.b.div(a[0], b[0]), (None if a[1] is None else self.b.div(a[1], b[0]))

    def pow2(self, a: tuple[Val, Val], k: int) -> tuple[Val, Val]:  # noqa: D102
        return self.b.pow2(a[0], k), (None if a[1] is None else self.b.pow2(a[1], k))

    def val(self, a: tuple[Val, Val]) -> Fraction:  # noqa: D102
        return self.b.val(a[0])


#: The methods with a dual-number abscissa row, and the abscissae seeded (ADR-0019: horner, Hermite,
#: CubicSpline and bilinear; Lagrange does not support one).
DUAL_X_METHODS = {"horner": ("x",), "hermite": ("x",), "spline": ("x",), "bilinear": ("x", "y")}


def _dual_run(A: Arith, case: Case, var: str) -> Val:
    """Return the dual value of the case's first output with ``var`` seeded (value entry)."""
    p = dict(case.inputs)
    p[var] = Seed(p[var])
    D = DualX(A)
    if case.method == "horner":
        return horner(D, p["coeffs"], p["x"])
    if case.method == "hermite":
        z = expand(p["nodes"], p["mult"])
        return hermite_eval(D, z, hermite_coeffs(D, p["nodes"], p["mult"], p["data"]), p["x"], 0)[0]
    if case.method == "spline":
        mom = spline_moments(D, p["xs"], p["ys"], p["end"])
        return spline_eval(D, p["xs"], p["ys"], mom, p["x"])[0]
    return bilinear(D, p["xs"], p["ys"], p["grid"], p["x"], p["y"])[0]


@dataclass(frozen=True)
class DualOutcome:
    """One dual-abscissa row: the exact derivative, the model's error and the target."""

    case: Case
    backend: str
    var: str
    exact: Fraction
    model: Fraction
    target: Fraction


def _dpart(v: tuple[Val, Val]) -> Fraction:
    d = v[1]
    return Fraction(0) if d is None else Fraction(d)


def dual_outcome(case: Case, backend: str, var: str) -> DualOutcome:
    """Exact d/d(var) of the first output and the model's largest error (sampled patterns)."""
    exact = _dpart(_dual_run(Exact(), case, var))
    bounds = op_bounds(backend)
    model = Fraction(0)
    for pat in PATTERNS:
        got = _dpart(_dual_run(Perturbed(bounds, pat, PREC[backend]), case, var))
        model = max(model, abs(got - exact))
    return DualOutcome(case, backend, var, exact, model, round_up_2(TARGET_FACTOR * model))


def dual_outcomes() -> Iterator[DualOutcome]:
    """Every dual-abscissa row: each case of a supported method, backend and seeded abscissa."""
    for case in cases():
        for var in DUAL_X_METHODS.get(case.method, ()):
            for b in case.backends:
                yield dual_outcome(case, b, var)


# --- truncation (documented remainders, ADR-0019; mpmath at REF_BITS) ----------------------------


@dataclass(frozen=True)
class Truncation:
    """A truncation row: the sup of |f - interpolant| on sample points and its remainder bound."""

    tid: str
    observed: Val
    remainder: Val  # None where no remainder is claimed (the Runge rows)


class MpArith:
    """mpmath arithmetic at the working precision (the truncation interpolants)."""

    prec: int | None = None

    def c(self, q: Val) -> Val:  # noqa: D102
        return mpf(q.numerator) / q.denominator if isinstance(q, Fraction) else mpf(q)

    def add(self, a: Val, b: Val) -> Val:  # noqa: D102
        return a + b

    def sub(self, a: Val, b: Val) -> Val:  # noqa: D102
        return a - b

    def mul(self, a: Val, b: Val) -> Val:  # noqa: D102
        return a * b

    def div(self, a: Val, b: Val) -> Val:  # noqa: D102
        return a / b

    def pow2(self, a: Val, k: int) -> Val:  # noqa: D102
        return mpmath.ldexp(a, k)

    def val(self, a: Val) -> Fraction:  # noqa: D102
        return raw_to_frac(mpf(a)._mpf_)


#: Sample points per interval of a truncation row.
SAMPLES = 64


def _grid(lo: Val, hi: Val, n: int) -> list[Any]:
    return [lo + (hi - lo) * mpf(i) / n for i in range(n + 1)]


def _node_prod(nodes: Sequence[Any], x: Val) -> Val:
    out = mpf(1)
    for v in nodes:
        out *= x - v
    return out


def truncation_rows() -> list[Truncation]:
    """Return the truncation rows (sin, exp, Runge, x^4; Lagrange, Hermite, spline, bilinear)."""
    A = MpArith()
    rows: list[Truncation] = []
    with mp.workprec(REF_BITS):

        def runge(x: Val) -> Val:
            return 1 / (1 + 25 * x * x)

        def lag(tid: str, fn: Callable[[Any], Any], nodes: list[Any], dmax: Val) -> None:
            n = len(nodes)
            fv = [fn(v) for v in nodes]
            lo, hi = min(nodes), max(nodes)
            obs, rem = mpf(0), mpf(0)
            for x in _grid(lo, hi, SAMPLES * n):
                if x in nodes:
                    continue
                pv = lagrange_mp(A, nodes, fv, x)
                obs = max(obs, abs(fn(x) - pv))
                if dmax is not None:
                    rem = max(rem, dmax / mpmath.factorial(n) * abs(_node_prod(nodes, x)))
            rows.append(Truncation(tid, obs, rem if dmax is not None else None))

        equi8 = [mpf(i) / 8 for i in range(9)]
        cheb8 = [mpmath.cos((2 * i + 1) * mpmath.pi / 18) for i in range(9)]
        lag("TRUNC-LAGRANGE-SIN-EQUI-8", mpmath.sin, equi8, mpf(1))
        lag("TRUNC-LAGRANGE-EXP-CHEB-8", mpmath.exp, cheb8, mpmath.e)
        equi12 = [-1 + mpf(i) / 6 for i in range(13)]
        cheb12 = [mpmath.cos((2 * i + 1) * mpmath.pi / 26) for i in range(13)]
        lag("TRUNC-LAGRANGE-RUNGE-EQUI-12", runge, equi12, None)
        lag("TRUNC-LAGRANGE-RUNGE-CHEB-12", runge, cheb12, None)

        # Hermite, m = 2 at 4 nodes on [0, 1]: remainder max|f^(8)|/8! prod (x - x_i)^2.
        hn = [mpf(i) / 3 for i in range(4)]
        obs, rem = mpf(0), mpf(0)
        z = [v for v in hn for _ in range(2)]
        data = [w for v in hn for w in (mpmath.sin(v), mpmath.cos(v))]
        co = hermite_mp(A, hn, [2] * 4, data)
        for x in _grid(hn[0], hn[-1], SAMPLES * 4):
            if x in hn:
                continue
            pv = hermite_eval(A, z, co, x, 0)[0]
            obs = max(obs, abs(mpmath.sin(x) - pv))
            rem = max(rem, abs(_node_prod(z, x)) / mpmath.factorial(8))
        rows.append(Truncation("TRUNC-HERMITE-SIN-M2-4", obs, rem))

        # Clamped splines, 8 uniform intervals on [0, 2]: (5/384) h^4 max|f''''|.
        for tid, fn, d1, d4 in (
            ("TRUNC-SPLINE-CLAMPED-SIN-8", mpmath.sin, mpmath.cos, mpf(1)),
            ("TRUNC-SPLINE-CLAMPED-X4-8", lambda v: v**4, lambda v: 4 * v**3, mpf(24)),
        ):
            xs = [mpf(i) / 4 for i in range(9)]
            ys = [fn(v) for v in xs]
            mom = spline_mp(A, xs, ys, d1(xs[0]), d1(xs[-1]))
            obs = mpf(0)
            for x in _grid(xs[0], xs[-1], SAMPLES * 8):
                s = spline_eval(A, xs, ys, mom, x)[0]
                obs = max(obs, abs(fn(x) - s))
            rows.append(Truncation(tid, obs, mpf(5) / 384 * (xs[1] - xs[0]) ** 4 * d4))

        # Bilinear, f = sin(x) cos(y) on one cell: (hx^2 max|f_xx| + hy^2 max|f_yy|)/8.
        hx, hy = mpf(1) / 2, mpf(1) / 4
        bx, by = [mpf(0), hx], [mpf(0), hy]
        g = [mpmath.sin(a) * mpmath.cos(b) for b in by for a in bx]
        obs = mpf(0)
        for x in _grid(bx[0], bx[1], SAMPLES):
            for y in _grid(by[0], by[1], SAMPLES // 4):
                v = bilinear(A, bx, by, g, x, y)[0]
                obs = max(obs, abs(mpmath.sin(x) * mpmath.cos(y) - v))
        rows.append(Truncation("TRUNC-BILINEAR-SINCOS", obs, (hx**2 + hy**2) / 8))
    return rows


def lagrange_mp(A: MpArith, nodes: Sequence[Any], values: Sequence[Any], x: Val) -> Val:
    """:func:`lagrange_eval` on mpmath values (truncation rows)."""
    ws = []
    for j, xj in enumerate(nodes):
        p = mpf(1)
        for k, xk in enumerate(nodes):
            if k != j:
                p *= xj - xk
        ws.append(1 / p)
    l_ = _node_prod(nodes, x)
    return l_ * sum(w * f / (x - xj) for w, f, xj in zip(ws, values, nodes, strict=True))


def hermite_mp(
    A: MpArith, nodes: Sequence[Any], mult: Sequence[int], data: Sequence[Any]
) -> list[Any]:
    """:func:`hermite_coeffs` on mpmath values (truncation rows)."""
    z = [v for v, m in zip(nodes, mult, strict=True) for _ in range(m)]
    owner = [i for i, m in enumerate(mult) for _ in range(m)]
    first = [sum(mult[:i]) for i in range(len(mult))]
    c = [data[first[owner[i]]] for i in range(len(z))]
    for d in range(1, len(z)):
        for i in range(len(z) - 1, d - 1, -1):
            if z[i] == z[i - d]:
                c[i] = data[first[owner[i]] + d] / mpmath.factorial(d)
            else:
                c[i] = (c[i] - c[i - 1]) / (z[i] - z[i - d])
    return c


def spline_mp(A: MpArith, xs: Sequence[Any], ys: Sequence[Any], left: Val, right: Val) -> list[Any]:
    """Clamped moments on mpmath values (truncation rows), by :func:`thomas`."""
    n = len(xs) - 1
    h = [xs[i + 1] - xs[i] for i in range(n)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n)]
    sub_ = [None, *h[:-1], h[-1]]
    dia = [2 * h[0]] + [2 * (h[i - 1] + h[i]) for i in range(1, n)] + [2 * h[-1]]
    sup = [h[0], *h[1:], None]
    rhs = [6 * (d[0] - left)] + [6 * (d[i] - d[i - 1]) for i in range(1, n)] + [6 * (right - d[-1])]
    return thomas(A, sub_, dia, sup, rhs)


# --- verification --------------------------------------------------------------------------------


def outcome_findings(o: Outcome) -> list[str]:
    """Stated bound at or above the enclosure and the model; no underflow; the rounded result in."""
    out = []
    tag = f"{o.case.cid} {o.backend}"
    for j, (b, enc, mod, rnd) in enumerate(
        zip(o.bound, o.enclosure, o.model, o.rounded, strict=True)
    ):
        if enc > b:
            out.append(
                f"{tag} output {j}: enclosure {float(enc):.3e} above the bound {float(b):.3e}"
            )
        if mod > b:
            out.append(f"{tag} output {j}: model {float(mod):.3e} above the stated bound")
        if rnd > b:
            out.append(f"{tag} output {j}: rounded result {float(rnd):.3e} above the stated bound")
    out += [f"{tag} output {j}: rounded result outside its enclosure"
            for j, ok in enumerate(o.inside) if not ok]  # fmt: skip
    if o.tiny:
        out.append(f"{tag}: {o.tiny} rounded results below the backend floor (bounds not stated)")
    return out


def native_findings(case: Case) -> list[str]:
    """Rounded(53) equal to Python's binary64 on every output (an independent arithmetic).

    Only for cases registered in binary64: a double-double-only case (multiplicity 37) is refused
    in binary64, whose model would divide by an inexact 36!.
    """
    if "F64" not in case.backends:
        return []
    a = [Exact().val(v) for v in run(Rounded(53, FLOOR["F64"]), case)]
    b = [Native().val(v) for v in run(Native(), case)]
    return [] if a == b else [f"{case.cid}: Rounded(53) {a} differs from binary64 {b}"]


def input_findings(case: Case) -> list[str]:
    """Every registered input is a binary64 value (the reference is exact for these data)."""
    vals: list[Fraction] = []
    for v in case.inputs.values():
        if isinstance(v, Fraction):
            vals.append(v)
        elif isinstance(v, list):
            vals.extend(q for q in v if isinstance(q, Fraction))
        elif isinstance(v, End):
            vals.extend(q for q in (v.left, v.right) if q is not None)
    bad = [q for q in vals if not is_f64(q)]
    return [f"{case.cid}: input {float(q)!r} is not a binary64 value" for q in bad]


def truncation_findings(rows: Sequence[Truncation]) -> list[str]:
    """Every claimed remainder at or above its observed sup."""
    return [
        f"{r.tid}: observed {mpmath.nstr(r.observed, 6)} above the remainder"
        for r in rows
        if r.remainder is not None and r.observed > r.remainder
    ]


def verify() -> list[str]:
    """Every check of the 13.1 generator; an empty list means no finding."""
    found: list[str] = []
    for case in cases():
        found += input_findings(case)
        found += native_findings(case)
    for o in outcomes():
        found += outcome_findings(o)
    found += truncation_findings(truncation_rows())
    return found


# --- entry checks of the cited constants (ADR-0019 "Source checks") ------------------------------

#: Status of every constant ADR-0019 marked "entry check", as resolved at 13.1 (2026-12-26).
ENTRY_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("Horner forward error gamma_2n (Higham 2002 eq. 5.3)",
     "derived here",
     "primary text not readable at 13.1; derived (one product and one sum per step, a_n sees 2n) "
     "and proved per case by the enclosure; the secondary confirmation of 2026-12-24 agrees"),
    ("Horner derivatives gamma_2n uniform in j (Higham 2002 §5.2)",
     "derived here",
     "at most two roundings per pass on any path, n passes; enclosure-proved per case"),
    ("Barycentric first form gamma_{5n+5} (Higham 2004)",
     "derived here",
     "weights 2n, terms +3, the sum n, l(x) 2n+1, the final product 1: 5n+5; enclosure-proved"),
    ("Tridiagonal solve, Theorem 9.12 constant (Higham 2002)",
     "derived here",
     "|Delta A| <= gamma_4 |L||U| re-derived for the pinned Thomas order; |L||U| = LU entrywise "
     "for "
     "the positive moment matrix, so <= |A_hat|/(1 - gamma_1)"),
    ("Divided differences, order-3n constant (Higham 2002 §5.3)",
     "derived here",
     "three roundings per level, one per confluent division for r >= 3: the exact longest path "
     "c_d <= 3d (gamma_{3d+1} valid, loose by one); enclosure-proved"),
)  # fmt: skip


def entry_lines() -> list[str]:
    """Return the entry-check table."""
    return [f"{item}: {status}: {how}" for item, status, how in ENTRY_CHECKS]
