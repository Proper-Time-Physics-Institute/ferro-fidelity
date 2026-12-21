# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Calibration model of the ADR-0013 dual-number derivative rules (ROADMAP 11.1; NUM-035).

The constants ``k_FN`` and the composition targets that ROADMAP 11.2 registers in
``tests/vectors/dual.toml`` are engineering targets calibrated on this model before any Rust exists
(ADR-0013, "Stated accuracy" and "Oracle and evidence"), as :mod:`vectors_gen.ode_model` does for
ADR-0012. The model is **not** the Rust implementation and produces no golden value; the exact
derivatives come from the closed forms of :mod:`vectors_gen.dual_ops`.

One set of rules (:data:`RULES`) is written against a small arithmetic interface and run on two
arithmetics:

* :class:`ModelArith` -- mpmath at 53 bits (``"F64"``) or 106 bits (``"DD"``), each operation
  formed exactly and rounded once: an approximation of binary64 and of double-word arithmetic, not
  a bit-exact model of either (the exponent range is unbounded, so overflow and underflow are not
  modelled; the grids keep every value in the normal range). In ``mode="worst"`` every operation
  whose registered ADR-0008 bound is wider than a correct rounding (every double-word operation,
  every f64 elementary function) is moved by its whole bound, in a sign chosen by the caller, before
  the rounding: the bounds are read from the rows of ``tests/vectors/real-backends.toml`` and
  ``tests/vectors/elementary-functions.toml`` (:func:`base_bounds`). Enumerating the signs gives
  the error the rule can reach if every base operation is at its bound; the correctly rounded mode
  gives the rounding part alone.
* :class:`FloatArith` -- IEEE binary64 on Python floats, with signed zeros, infinities and NaN, for
  the convention cases of ADR-0013 D1 (exact behaviour rows ``DUAL-CONV-*``). With
  ``backend="DD"`` it takes double-double's ``powf`` as ``exp(y ln x)`` (as ``dd.rs`` does) and
  records whether an intermediate divided by zero or met an infinite operand, where the
  double-double arithmetic of ``ferro-fidelity-real`` is known to give NaN (issue #26).

The rules follow ADR-0013: f'(v) evaluated with R's own functions at the value, reusing the computed
value where the ADR's examples do (sqrt, exp; and tan, cbrt, sin_cos here); a term whose direction
component is exactly zero (+0 or -0) is skipped and its coefficient is not formed; a component all
of whose terms are skipped is +0; the conventions of D1 at the non-differentiable points. Where
ADR-0013 does not fix the formula of a rule, the formula below is this model's proposal, written so
that no new cancellation appears, and is listed as a finding for ROADMAP 11.2 (ROADMAP 11.1 status).

mpmath (BSD-3-Clause) is used through its public API only. The rules are textbook calculus
(Griewank and Walther 2008, Ch. 3, recalled); no automatic-differentiation library was read.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Protocol

import mpmath
from mpmath import mp, mpf

Num = Any

#: Precision of the two model backends (bits) and their unit (u = 2^-53; u^2 = 2^-106).
PREC = {"F64": 53, "DD": 106}
UNIT_BITS = {"F64": 53, "DD": 106}
BACKENDS = ("F64", "DD")
#: Working precision of the exact operations before rounding (products of two 106-bit numbers
#: are exact well below it).
WORK_PREC = 640
#: Precision of the elementary functions before rounding to the backend.
FN_PREC = 320
#: i32::MIN, the exponent of the DUAL-CONV-POWI-MIN rule (powi(x, n)/x instead of x^(n - 1)).
I32_MIN = -(2**31)

REPO = Path(__file__).resolve().parents[2]
REAL_FILES = (
    REPO / "tests" / "vectors" / "real-backends.toml",
    REPO / "tests" / "vectors" / "elementary-functions.toml",
)

#: The registered bound row of each base operation per backend (ADR-0008). f64 arithmetic, sqrt,
#: recip and mul_add are correctly rounded (0.5 ulp rows) and are not perturbed.
BOUND_ROWS: dict[str, dict[str, str]] = {
    "F64": {
        "sin": "REAL-F64-SIN-ULP",
        "cos": "REAL-F64-COS-ULP",
        "tan": "REAL-F64-TAN-ULP",
        "asin": "REAL-F64-ASIN-ULP",
        "acos": "REAL-F64-ACOS-ULP",
        "atan": "REAL-F64-ATAN-ULP",
        "atan2": "REAL-F64-ATAN2-ULP",
        "exp": "REAL-F64-EXP-ULP",
        "exp_m1": "REAL-F64-EXPM1-ULP",
        "exp2": "REAL-F64-EXP2-ULP",
        "ln": "REAL-F64-LN-ULP",
        "ln_1p": "REAL-F64-LN1P-ULP",
        "log2": "REAL-F64-LOG2-ULP",
        "log10": "REAL-F64-LOG10-ULP",
        "powf": "REAL-F64-POWF-ULP",
        "hypot": "REAL-F64-HYPOT-ULP",
        "sinh": "REAL-F64-SINH-ULP",
        "cosh": "REAL-F64-COSH-ULP",
        "tanh": "REAL-F64-TANH-ULP",
        "asinh": "REAL-F64-ASINH-ULP",
        "acosh": "REAL-F64-ACOSH-ULP",
        "atanh": "REAL-F64-ATANH-ULP",
        "cbrt": "REAL-F64-CBRT-ULP",
    },
    "DD": {
        "add": "REAL-DD-ADD-REL-ERR",
        "sub": "REAL-DD-SUB-REL-ERR",
        "mul": "REAL-DD-MUL-REL-ERR",
        "scale": "REAL-DD-SCALE-REL-ERR",
        "div": "REAL-DD-DIV-REL-ERR",
        "recip": "REAL-DD-RECIP-REL-ERR",
        "sqrt": "REAL-DD-SQRT-REL-ERR",
        "mul_add": "REAL-DD-MULADD-ERR",
        "exp": "REAL-DD-EXP-REL-ERR",
        "exp_m1": "REAL-DD-EXPM1-REL-ERR",
        "ln": "REAL-DD-LN-REL-ERR",
        "ln_1p": "REAL-DD-LN1P-REL-ERR",
        "powf": "REAL-DD-POWF-REL-ERR",
        "sin": "REAL-DD-SIN-ABS-ERR",
        "sin_small": "REAL-DD-SIN-SMALL-REL-ERR",
        "cos": "REAL-DD-COS-ABS-ERR",
        "atan2": "REAL-DD-ATAN2-ABS-ERR",
        "asin": "REAL-DD-ASIN-ABS-ERR",
        "acos": "REAL-DD-ACOS-ABS-ERR",
        "hypot": "REAL-DD-HYPOT-REL-ERR",
        "tan": "REAL-DD-TAN-NORM-ERR",
        "atan": "REAL-DD-ATAN-REL-ERR",
        "sinh": "REAL-DD-SINH-REL-ERR",
        "cosh": "REAL-DD-COSH-REL-ERR",
        "tanh": "REAL-DD-TANH-REL-ERR",
        "asinh": "REAL-DD-ASINH-REL-ERR",
        "acosh": "REAL-DD-ACOSH-REL-ERR",
        "atanh": "REAL-DD-ATANH-REL-ERR",
        "cbrt": "REAL-DD-CBRT-REL-ERR",
        "exp2": "REAL-DD-EXP2-REL-ERR",
        "log2": "REAL-DD-LOG2-REL-ERR",
        "log10": "REAL-DD-LOG10-REL-ERR",
    },
}
#: Kind of each double-word bound: relative, absolute, tan's error/(1 + tan^2), or mul_add's
#: error/(|ab| + |c|). Every f64 bound is in ulp of the exact result.
DD_ABSOLUTE = frozenset({"sin", "cos", "atan2", "asin", "acos"})


@cache
def base_bounds() -> dict[str, dict[str, float]]:
    """Return the registered bound (tolerance ``abs``) of each base operation, per backend."""
    rows: dict[str, float] = {}
    for path in REAL_FILES:
        with path.open("rb") as fh:
            for row in tomllib.load(fh)["vector"]:
                rows[row["id"]] = float(row["tolerance"]["abs"])
    return {b: {op: rows[rid] for op, rid in m.items()} for b, m in BOUND_ROWS.items()}


def rnd(x: Num, prec: int) -> Num:
    """``x`` rounded to ``prec`` bits (round to nearest even)."""
    with mp.workprec(prec):
        return +x


def ulp53(x: Num) -> Num:
    """Return the binary64 ulp of a nonzero normal ``x``: 2^(e - 52) for 2^e <= |x| < 2^(e + 1)."""
    _, e = mpmath.frexp(x)  # x = m 2^e, 0.5 <= |m| < 1
    return mpmath.ldexp(mpf(1), int(e) - 53)


def exact_fn(name: str, args: Sequence[Num], prec: int = FN_PREC) -> Num:  # noqa: PLR0911, PLR0912
    """Return the exact (``prec``-bit, FN_PREC by default) value of a base function of the model."""
    with mp.workprec(prec):
        x = args[0]
        if name == "sin":
            return mpmath.sin(x)
        if name == "cos":
            return mpmath.cos(x)
        if name == "tan":
            return mpmath.tan(x)
        if name == "asin":
            return mpmath.asin(x)
        if name == "acos":
            return mpmath.acos(x)
        if name == "atan":
            return mpmath.atan(x)
        if name == "atan2":
            return mpmath.atan2(x, args[1])
        if name == "exp":
            return mpmath.exp(x)
        if name == "exp_m1":
            return mpmath.expm1(x)
        if name == "exp2":
            return mpmath.power(2, x)
        if name == "ln":
            return mpmath.log(x)
        if name == "ln_1p":
            return mpmath.log1p(x)
        if name == "log2":
            return mpmath.log(x, 2)
        if name == "log10":
            return mpmath.log10(x)
        if name == "powf":
            return mpmath.power(x, args[1])
        if name == "hypot":
            return mpmath.hypot(x, args[1])
        if name == "sinh":
            return mpmath.sinh(x)
        if name == "cosh":
            return mpmath.cosh(x)
        if name == "tanh":
            return mpmath.tanh(x)
        if name == "asinh":
            return mpmath.asinh(x)
        if name == "acosh":
            return mpmath.acosh(x)
        if name == "atanh":
            return mpmath.atanh(x)
        if name == "cbrt":
            return mpmath.sign(x) * mpmath.cbrt(abs(x))
    msg = f"no base function {name}"
    raise ValueError(msg)


class Arith(Protocol):
    """The arithmetic the rules are written against (R's operations on values)."""

    backend: str

    def add(self, a: Num, b: Num) -> Num: ...  # noqa: D102
    def sub(self, a: Num, b: Num) -> Num: ...  # noqa: D102
    def mul(self, a: Num, b: Num) -> Num: ...  # noqa: D102
    def div(self, a: Num, b: Num) -> Num: ...  # noqa: D102
    def recip(self, a: Num) -> Num: ...  # noqa: D102
    def scale(self, a: Num, k: Num) -> Num: ...  # noqa: D102
    def mul_add(self, a: Num, b: Num, c: Num) -> Num: ...  # noqa: D102
    def sqrt(self, a: Num) -> Num: ...  # noqa: D102
    def fn(self, name: str, *args: Num) -> Num: ...  # noqa: D102
    def const(self, name: str) -> Num: ...  # noqa: D102
    def num(self, x: float | int) -> Num: ...  # noqa: D102
    def floor_quot(self, x: Num, y: Num) -> Num: ...  # noqa: D102
    def floor(self, x: Num) -> Num: ...  # noqa: D102
    def round(self, x: Num) -> Num: ...  # noqa: D102
    def is_nan(self, x: Num) -> bool: ...  # noqa: D102
    def is_neg_zero(self, x: Num) -> bool: ...  # noqa: D102


@dataclass
class ModelArith:
    """mpmath arithmetic at the backend's precision, correctly rounded or moved by its bound.

    ``mode`` is ``"cr"`` (every operation correctly rounded), ``"count"`` (as ``"cr"``, counting the
    operations that ``"worst"`` would move) or ``"worst"`` (each such operation moved by its whole
    registered bound with the next sign of ``signs``, +1 when they run out).
    """

    backend: str
    mode: str = "cr"
    signs: Sequence[int] = ()
    used: int = 0

    @property
    def prec(self) -> int:
        """Bits of the backend."""
        return PREC[self.backend]

    def _out(self, kind: str, exact: Num, arg: Num = None, scale: Num = None) -> Num:
        bound = base_bounds()[self.backend].get(kind)
        if bound is None or self.mode == "cr":
            return rnd(exact, self.prec)
        k = self.used
        self.used += 1
        if self.mode == "count":
            return rnd(exact, self.prec)
        s = self.signs[k] if k < len(self.signs) else 1
        with mp.workprec(WORK_PREC):
            if self.backend == "F64":
                moved = exact + s * bound * ulp53(exact) if exact != 0 else exact
            elif kind == "sin" and arg is not None and abs(arg) <= mpmath.pi / 4:
                small = base_bounds()["DD"]["sin_small"]
                moved = exact * (1 + s * small * mpmath.ldexp(1, -106))
            elif kind in DD_ABSOLUTE:
                moved = exact + s * bound * mpmath.ldexp(1, -106)
            elif kind == "tan":
                moved = exact + s * bound * mpmath.ldexp(1, -106) * (1 + exact * exact)
            elif kind == "mul_add":
                moved = exact + s * bound * mpmath.ldexp(1, -106) * scale
            else:
                moved = exact * (1 + s * bound * mpmath.ldexp(1, -106))
        return rnd(moved, self.prec)

    def add(self, a: Num, b: Num) -> Num:  # noqa: D102
        with mp.workprec(WORK_PREC):
            e = a + b
        return self._out("add", e)

    def sub(self, a: Num, b: Num) -> Num:  # noqa: D102
        with mp.workprec(WORK_PREC):
            e = a - b
        return self._out("sub", e)

    def mul(self, a: Num, b: Num) -> Num:  # noqa: D102
        with mp.workprec(WORK_PREC):
            e = a * b
        return self._out("mul", e)

    def div(self, a: Num, b: Num) -> Num:  # noqa: D102
        with mp.workprec(WORK_PREC):
            e = a / b
        return self._out("div", e)

    def recip(self, a: Num) -> Num:  # noqa: D102
        with mp.workprec(WORK_PREC):
            e = 1 / a
        return self._out("recip", e)

    def scale(self, a: Num, k: Num) -> Num:  # noqa: D102
        with mp.workprec(WORK_PREC):
            e = a * k
        return self._out("scale", e)

    def mul_add(self, a: Num, b: Num, c: Num) -> Num:  # noqa: D102
        with mp.workprec(WORK_PREC):
            e = a * b + c
            sc = abs(a * b) + abs(c)
        return self._out("mul_add", e, scale=sc)

    def sqrt(self, a: Num) -> Num:  # noqa: D102
        with mp.workprec(WORK_PREC):
            e = mpmath.sqrt(a)
        return self._out("sqrt", e)

    def fn(self, name: str, *args: Num) -> Num:  # noqa: D102
        return self._out(name, exact_fn(name, args), arg=args[0])

    def const(self, name: str) -> Num:
        """Return a constant of R (correctly rounded to the backend; ``ln10`` see the findings)."""
        with mp.workprec(FN_PREC):
            v = {"ln2": mpmath.ln2, "ln10": mpmath.ln10}[name]
            v = +v
        return rnd(v, self.prec)

    def num(self, x: float | int) -> Num:
        """Return an exact small number (``from_i32`` or a binary64 literal)."""
        return mpf(x)

    def floor_quot(self, x: Num, y: Num) -> Num:
        """Return the integer quotient n = floor(x/y) of ``rem_euclid`` (y > 0), exact."""
        with mp.workprec(WORK_PREC):
            return mpmath.floor(x / y)

    def floor(self, x: Num) -> Num:  # noqa: D102
        return mpmath.floor(x)

    def round(self, x: Num) -> Num:
        """Nearest integer, ties away from zero (R's ``round``)."""
        return mpmath.sign(x) * mpmath.floor(abs(x) + mpf(1) / 2)

    def is_nan(self, x: Num) -> bool:  # noqa: D102
        return bool(mpmath.isnan(x))

    def is_neg_zero(self, x: Num) -> bool:  # noqa: D102
        return False  # mpmath has no signed zero; the precision grids hold no zero


def _ieee_div(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _ieee_log(fn: Callable[[float], float], x: float, pole: float = 0.0) -> float:
    if math.isnan(x):
        return x
    if x == pole:
        return -math.inf
    if x < pole:
        return math.nan
    if math.isinf(x):
        return math.inf
    return fn(x)


def _ieee_pow(x: float, y: float) -> float:
    try:
        return math.pow(x, y)
    except (ValueError, ZeroDivisionError):
        if x == 0.0 and y < 0:
            odd = y == math.floor(y) and int(y) % 2 == 1
            return math.copysign(math.inf, x) if odd else math.inf
        return math.nan
    except OverflowError:
        return math.inf


def _ieee_unary(name: str, x: float) -> float:  # noqa: PLR0911 - special values per function
    if name in ("ln", "log2", "log10"):
        f = {"ln": math.log, "log2": math.log2, "log10": math.log10}[name]
        return _ieee_log(f, x)
    if name == "ln_1p":
        return _ieee_log(math.log1p, x, pole=-1.0)
    if name == "atanh":
        if abs(x) == 1.0:
            return math.copysign(math.inf, x)
        return math.atanh(x) if abs(x) < 1.0 else math.nan
    if name == "acosh":
        return math.acosh(x) if x >= 1.0 else math.nan
    if name in ("asin", "acos") and abs(x) > 1.0:
        return math.nan
    if name in ("exp", "exp2", "exp_m1", "sinh", "cosh"):
        f2 = {"exp": math.exp, "exp2": lambda t: math.pow(2.0, t), "exp_m1": math.expm1,
              "sinh": math.sinh, "cosh": math.cosh}[name]  # fmt: skip
        try:
            return f2(x)
        except OverflowError:
            return math.copysign(math.inf, x) if name == "sinh" else math.inf
    table: dict[str, Callable[[float], float]] = {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "tanh": math.tanh,
        "asinh": math.asinh,
        "cbrt": math.cbrt,
    }
    if math.isnan(x):
        return x
    return table[name](x)


@dataclass
class FloatArith:
    """IEEE binary64 on Python floats: the convention model (signed zeros, infinities, NaN).

    ``backend="DD"`` is the same model: since the fix of issue #26 (PR #87) the double-double
    arithmetic and ``powf`` give these IEEE 754 results (checked in Rust by the row
    REAL-DD-DUAL-BASE-OPS-MISMATCHES, which checks their class and sign). ``nonfinite`` records an
    operation that divides by zero or has an infinite operand, as information. ``inexact``
    (double-double only) records a ``powf`` whose finite nonzero result is not one of the exact
    special cases (y = 0, y = 1, x = 1): double-double powf is not correctly rounded, so for
    example powf(-2, 3) is -8 - 6.0e-32 (review of ROADMAP 11.2), and a value computed from it is
    within the registered bound, not exact.
    """

    backend: str = "F64"
    nonfinite: bool = False
    inexact: bool = False

    def _note(self, *xs: float) -> None:
        if any(math.isinf(x) for x in xs):
            self.nonfinite = True

    def add(self, a: float, b: float) -> float:  # noqa: D102
        self._note(a, b)
        return a + b

    def sub(self, a: float, b: float) -> float:  # noqa: D102
        self._note(a, b)
        return a - b

    def mul(self, a: float, b: float) -> float:  # noqa: D102
        self._note(a, b)
        return a * b

    def div(self, a: float, b: float) -> float:  # noqa: D102
        self._note(a, b)
        if b == 0.0:
            self.nonfinite = True
        return _ieee_div(a, b)

    def recip(self, a: float) -> float:  # noqa: D102
        return self.div(1.0, a)

    def scale(self, a: float, k: float) -> float:  # noqa: D102
        return self.mul(a, k)

    def mul_add(self, a: float, b: float, c: float) -> float:  # noqa: D102
        self._note(a, b, c)
        fma = getattr(math, "fma", None)  # Python >= 3.13
        return float(fma(a, b, c)) if fma is not None else a * b + c

    def sqrt(self, a: float) -> float:  # noqa: D102
        if math.isnan(a) or a < 0.0:
            return math.nan
        return math.sqrt(a)

    def fn(self, name: str, *args: float) -> float:  # noqa: D102
        if name == "powf":
            x, y = args
            r = _ieee_pow(x, y)
            exact_case = y in {0.0, 1.0} or x == 1.0
            if self.backend == "DD" and math.isfinite(r) and r != 0.0 and not exact_case:
                self.inexact = True
            return r
        if name == "atan2":
            return math.atan2(args[0], args[1])
        if name == "hypot":
            return math.hypot(args[0], args[1])
        return _ieee_unary(name, args[0])

    def const(self, name: str) -> float:  # noqa: D102
        return {"ln2": math.log(2.0), "ln10": math.log(10.0)}[name]

    def num(self, x: float | int) -> float:  # noqa: D102
        return float(x)

    def floor_quot(self, x: float, y: float) -> float:  # noqa: D102
        return float(math.floor(x / y))

    def floor(self, x: float) -> float:  # noqa: D102
        return float(math.floor(x)) if math.isfinite(x) else x

    def round(self, x: float) -> float:  # noqa: D102
        if not math.isfinite(x):
            return x
        return math.copysign(math.floor(abs(x) + 0.5), x)

    def is_nan(self, x: float) -> bool:  # noqa: D102
        return math.isnan(x)

    def is_neg_zero(self, x: float) -> bool:  # noqa: D102
        return x == 0.0 and math.copysign(1.0, x) < 0


def zero(d: Num) -> bool:
    """Return a direction component that is exactly zero (+0 or -0): its term is skipped."""
    return bool(d == 0)


def _sum(A: Arith, terms: Sequence[Num | None]) -> Num:
    """Left-to-right sum of the terms that were not skipped (``None``); +0 when all were."""
    acc = None
    for t in terms:
        if t is None:
            continue
        acc = t if acc is None else A.add(acc, t)
    return A.num(0.0) if acc is None else acc


def _neg(x: Num) -> Num:
    return -x


Values = Sequence[Num]
Dirs = Sequence[Num]
ValueFn = Callable[[Arith, Values, Any], Num]
DerivFn = Callable[[Arith, Values, Num, Dirs, Any], Num]


@dataclass(frozen=True)
class Rule:
    """One operation of ``Real`` on duals: its value and its derivative rule for one component."""

    arity: int
    value: ValueFn
    deriv: DerivFn
    formula: str
    adr_given: bool = False  # the formula is stated in ADR-0013 (otherwise a model proposal)


def _unary(coef: Callable[[Arith, Num, Num], Num]) -> DerivFn:
    """Rule c(v, f(v)) * dx, the coefficient formed only when dx is nonzero."""

    def d(A: Arith, v: Values, val: Num, dirs: Dirs, _p: Num) -> Num:
        if zero(dirs[0]):
            return A.num(0.0)
        return A.mul(coef(A, v[0], val), dirs[0])

    return d


def _over(den: Callable[[Arith, Num, Num], Num]) -> DerivFn:
    """Rule dx / den(v, f(v)), the denominator formed only when dx is nonzero."""

    def d(A: Arith, v: Values, val: Num, dirs: Dirs, _p: Num) -> Num:
        if zero(dirs[0]):
            return A.num(0.0)
        return A.div(dirs[0], den(A, v[0], val))

    return d


def _fn1(name: str) -> ValueFn:
    return lambda A, v, _p: A.fn(name, v[0])


def _mul_d(A: Arith, v: Values, _val: Num, d: Dirs, _p: Num) -> Num:
    return _sum(A, [None if zero(d[1]) else A.mul(v[0], d[1]),
                    None if zero(d[0]) else A.mul(v[1], d[0])])  # fmt: skip


def _div_d(A: Arith, v: Values, q: Num, d: Dirs, _p: Num) -> Num:
    if zero(d[0]) and zero(d[1]):
        return A.num(0.0)
    if zero(d[1]):
        num = d[0]
    else:
        t = A.mul(q, d[1])
        num = _neg(t) if zero(d[0]) else A.sub(d[0], t)
    return A.div(num, v[1])


def _recip_d(A: Arith, v: Values, r: Num, d: Dirs, _p: Num) -> Num:
    if zero(d[0]):
        return A.num(0.0)
    return _neg(A.div(A.mul(r, d[0]), v[0]))


def _hypot_d(A: Arith, v: Values, h: Num, d: Dirs, _p: Num) -> Num:
    if zero(d[0]) and zero(d[1]):
        return A.num(0.0)
    if v[0] == 0 and v[1] == 0:
        return A.num(0.0)  # D1: hypot(0, 0), nonzero directions: derivative 0
    num = _sum(A, [None if zero(d[0]) else A.mul(v[0], d[0]),
                   None if zero(d[1]) else A.mul(v[1], d[1])])  # fmt: skip
    return A.div(num, h)


def _atan2_d(A: Arith, v: Values, _val: Num, d: Dirs, _p: Num) -> Num:
    # self = y (v[0], dy = d[0]), argument x (v[1], dx = d[1]); ((x/h) dy - (y/h) dx)/h.
    y, x = v
    dy, dx = d
    if zero(dy) and zero(dx):
        return A.num(0.0)
    if y == 0 and x == 0:
        return A.num(0.0)  # D1: atan2(0, 0), nonzero directions: derivative 0
    h = A.fn("hypot", x, y)
    t1 = None if zero(dy) else A.mul(A.div(x, h), dy)
    t2 = None if zero(dx) else A.mul(A.div(y, h), dx)
    if t1 is None:
        num = _neg(t2)
    elif t2 is None:
        num = t1
    else:
        num = A.sub(t1, t2)
    return A.div(num, h)


def _mul_add_d(A: Arith, v: Values, _val: Num, d: Dirs, _p: Num) -> Num:
    x, a, _b = v
    return _sum(A, [None if zero(d[0]) else A.mul(a, d[0]),
                    None if zero(d[1]) else A.mul(x, d[1]),
                    None if zero(d[2]) else d[2]])  # fmt: skip


def _abs_d(A: Arith, v: Values, _val: Num, d: Dirs, _p: Num) -> Num:
    if zero(d[0]):
        return A.num(0.0)
    if A.is_nan(v[0]):
        return A.mul(v[0], d[0])  # NaN value: IEEE arithmetic of the rule
    return _neg(d[0]) if v[0] < 0 else d[0]  # D1: at +-0, sign(+0) dx = dx


def _sel(take_second: Callable[[Arith, Num, Num], bool]) -> DerivFn:
    def d(A: Arith, v: Values, _val: Num, dirs: Dirs, _p: Num) -> Num:
        return dirs[1] if take_second(A, v[0], v[1]) else dirs[0]

    return d


def _max_value(A: Arith, v: Values, _p: Num) -> Num:
    a, b = v
    if A.is_nan(a) or b > a or (a == b and A.is_neg_zero(a)):  # R's max (+0 above -0)
        return b
    return a


def _min_value(A: Arith, v: Values, _p: Num) -> Num:
    a, b = v
    if A.is_nan(a) or b < a or (a == b and A.is_neg_zero(b)):  # R's min (-0 below +0)
        return b
    return a


def _max_second(A: Arith, a: Num, b: Num) -> bool:
    # D1: unequal values -> the selected argument; a tie (incl. +0 vs -0) -> self; one NaN -> the
    # argument R returns.
    if A.is_nan(a) or A.is_nan(b):
        return A.is_nan(a)
    return bool(b > a)


def _min_second(A: Arith, a: Num, b: Num) -> bool:
    if A.is_nan(a) or A.is_nan(b):
        return A.is_nan(a)
    return bool(b < a)


def _zero_d(A: Arith, _v: Values, _val: Num, _d: Dirs, _p: Num) -> Num:
    return A.num(0.0)  # D1: floor, round: derivative 0 (+0)


def _rem_value(A: Arith, v: Values, _p: Num) -> Num:
    x, y = v
    return A.sub(x, A.mul(y, A.floor_quot(x, y)))


def _rem_d(A: Arith, v: Values, _val: Num, d: Dirs, _p: Num) -> Num:
    # D1: dx - n dy, n the integer quotient used for the value.
    x, y = v
    t2 = None if zero(d[1]) else A.mul(A.floor_quot(x, y), d[1])
    if t2 is None:
        return A.num(0.0) if zero(d[0]) else d[0]
    return _neg(t2) if zero(d[0]) else A.sub(d[0], t2)


def powi_value(A: Arith, x: Num, n: int) -> Num:
    """R's ``powi``: repeated squaring, then ``recip`` for n < 0 (``dd::powi_by_squaring``)."""
    base, k, acc = x, abs(n), A.num(1.0)
    first = True
    while k > 0:
        if k & 1:
            acc = base if first else A.mul(acc, base)
            first = False
        k >>= 1
        if k > 0:
            base = A.mul(base, base)
    return A.recip(acc) if n < 0 else acc


def _powi_d(A: Arith, v: Values, p: Num, d: Dirs, n: int) -> Num:
    if zero(d[0]) or n == 0:
        return A.num(0.0)  # D1: powi(x, 0): the dx-term is 0 for every x (x^0 = 1)
    if n == I32_MIN:
        c = A.mul(A.num(n), A.div(p, v[0]))  # x^(n-1) as powi(x, n)/x (DUAL-CONV-POWI-MIN)
    else:
        c = A.mul(A.num(n), powi_value(A, v[0], n - 1))
    return A.mul(c, d[0])


#: The two forms of powf's dx-coefficient y x^(y-1) the model measures: ``"reuse"``
#: (``y * (powf(x, y)/x)``, the computed value reused as for powi at i32::MIN), the rule adopted by
#: ADR-0013 as amended 2026-12-20 (founder decision; x = 0 by D1, the formula's limits), and
#: ``"literal"`` (``y * powf(x, y - 1)``), kept only as a reported comparison: it rounds y - 1.
POWF_FORMS = ("reuse", "literal")
#: The adopted form (ADR-0013 as amended 2026-12-20).
POWF_RULE = "reuse"


def _powf_d(A: Arith, v: Values, p: Num, d: Dirs, form: str) -> Num:
    x, y = v
    t1: Num | None = None
    t2: Num | None = None
    if not zero(d[0]) and y != 0:  # D1: powf(x, 0): the dx-term is 0 for every x
        if x == 0 and y == 1:
            t1 = d[0]  # D1: powf(0, 1): dx (the formula's limit)
        else:
            if form == "reuse" and x != 0:
                c = A.mul(y, A.div(p, x))
            # x = 0 (D1: the formula's limits, which IEEE pow gives for powf(0, y - 1)) and the
            # literal comparison form.
            else:
                c = A.mul(y, A.fn("powf", x, A.sub(y, A.num(1.0))))
            t1 = A.mul(c, d[0])
    if not zero(d[1]):
        if x == 0 and y > 0:
            t2 = None  # D1: powf(0, y), y > 0: the dy-term is 0 (0^y = 0 there)
        elif x < 0:
            t2 = A.num(math.nan)  # D1: x < 0, dy != 0: NaN (no real derivative along y)
        else:
            t2 = A.mul(A.mul(A.fn("ln", x), p), d[1])
    return _sum(A, [t1, t2])


def _square(A: Arith, c: Num) -> Num:
    return A.mul(c, c)


def _sin_cos_value(part: str) -> ValueFn:
    return lambda A, v, _p: A.fn(part, v[0])


RULES: dict[str, Rule] = {
    "add": Rule(2, lambda A, v, _p: A.add(v[0], v[1]),
                lambda A, _v, _r, d, _p: _sum(A, [None if zero(d[0]) else d[0],
                                                  None if zero(d[1]) else d[1]]),
                "dx + dy", adr_given=True),
    "sub": Rule(2, lambda A, v, _p: A.sub(v[0], v[1]),
                lambda A, _v, _r, d, _p: (A.num(0.0) if zero(d[0]) and zero(d[1]) else
                                          _neg(d[1]) if zero(d[0]) else
                                          d[0] if zero(d[1]) else A.sub(d[0], d[1])),
                "dx - dy", adr_given=True),
    "neg": Rule(1, lambda _A, v, _p: _neg(v[0]),
                lambda A, _v, _r, d, _p: A.num(0.0) if zero(d[0]) else _neg(d[0]),
                "-dx", adr_given=True),
    "mul": Rule(2, lambda A, v, _p: A.mul(v[0], v[1]), _mul_d, "x dy + y dx", adr_given=True),
    "div": Rule(2, lambda A, v, _p: A.div(v[0], v[1]), _div_d, "(dx - (x/y) dy)/y",
                adr_given=True),
    "recip": Rule(1, lambda A, v, _p: A.recip(v[0]), _recip_d, "-((1/x) dx)/x"),
    "scale": Rule(1, lambda A, v, k: A.scale(v[0], k),
                  lambda A, _v, _r, d, k: A.num(0.0) if zero(d[0]) else A.scale(d[0], k),
                  "k dx (scale by the same binary64 k)", adr_given=True),
    "mul_add": Rule(3, lambda A, v, _p: A.mul_add(v[0], v[1], v[2]), _mul_add_d,
                    "(a dx + x da) + db", adr_given=True),
    # D1 (ADR-0013 as amended 2026-12-20): at x = -0 the derivative treats -0 as +0, so dx != 0
    # gives +-inf with the sign of dx, as at +0; the value sqrt(-0) = -0 is unchanged.
    "sqrt": Rule(1, lambda A, v, _p: A.sqrt(v[0]),
                 _over(lambda A, _x, s: A.num(0.0) if zero(s) else A.add(s, s)),
                 "dx/(2 sqrt(x)), sqrt(x) reused; at -0 as at +0", adr_given=True),
    "cbrt": Rule(1, _fn1("cbrt"),
                 _over(lambda A, _x, c: A.mul(A.num(3.0), A.mul(c, c))),
                 "dx/(3 (c c)), c = cbrt(x) reused"),
    "hypot": Rule(2, lambda A, v, _p: A.fn("hypot", v[0], v[1]), _hypot_d,
                  "(x dx + y dy)/hypot(x, y)", adr_given=True),
    "abs": Rule(1, lambda _A, v, _p: abs(v[0]), _abs_d, "sign(x) dx, sign(+-0) = +1",
                adr_given=True),
    "exp": Rule(1, _fn1("exp"), _unary(lambda _A, _x, e: e), "exp(x) dx, exp(x) reused",
                adr_given=True),
    "exp_m1": Rule(1, _fn1("exp_m1"), _unary(lambda A, x, _e: A.fn("exp", x)), "exp(x) dx",
                   adr_given=True),
    "exp2": Rule(1, _fn1("exp2"), _unary(lambda A, _x, e: A.mul(e, A.const("ln2"))),
                 "(exp2(x) LN_2) dx, exp2(x) reused"),
    "ln": Rule(1, _fn1("ln"), _over(lambda _A, x, _l: x), "dx/x", adr_given=True),
    "ln_1p": Rule(1, _fn1("ln_1p"), _over(lambda A, x, _l: A.add(A.num(1.0), x)), "dx/(1 + x)"),
    "log2": Rule(1, _fn1("log2"), _over(lambda A, x, _l: A.mul(x, A.const("ln2"))),
                 "dx/(x LN_2)"),
    "log10": Rule(1, _fn1("log10"), _over(lambda A, x, _l: A.mul(x, A.const("ln10"))),
                  "dx/(x ln 10), ln 10 rounded to the backend"),
    "powf": Rule(2, lambda A, v, _p: A.fn("powf", v[0], v[1]), _powf_d,
                 "(y (x^y/x)) dx + (ln(x) x^y) dy, x^y reused; x = 0 by D1", adr_given=True),
    "powi": Rule(1, lambda A, v, n: powi_value(A, v[0], n), _powi_d,
                 "(n x^(n-1)) dx; i32::MIN: n (powi(x, n)/x)", adr_given=True),
    "sin": Rule(1, _fn1("sin"), _unary(lambda A, x, _s: A.fn("cos", x)), "cos(x) dx",
                adr_given=True),
    "cos": Rule(1, _fn1("cos"), _unary(lambda A, x, _c: _neg(A.fn("sin", x))), "-sin(x) dx"),
    "sin_cos.sin": Rule(1, _sin_cos_value("sin"), _unary(lambda A, x, _s: A.fn("cos", x)),
                        "cos(x) dx, the pair's cos reused"),
    "sin_cos.cos": Rule(1, _sin_cos_value("cos"),
                        _unary(lambda A, x, _c: _neg(A.fn("sin", x))),
                        "-sin(x) dx, the pair's sin reused"),
    "tan": Rule(1, _fn1("tan"), _unary(lambda A, _x, t: A.add(A.num(1.0), A.mul(t, t))),
                "(1 + t t) dx, t = tan(x) reused"),
    "asin": Rule(1, _fn1("asin"),
                 _over(lambda A, x, _a: A.sqrt(A.mul(A.sub(A.num(1.0), x),
                                                     A.add(A.num(1.0), x)))),
                 "dx/sqrt((1 - x)(1 + x))"),
    "acos": Rule(1, _fn1("acos"),
                 lambda A, v, val, d, p: (A.num(0.0) if zero(d[0]) else
                                          _neg(RULES["asin"].deriv(A, v, val, d, p))),
                 "-dx/sqrt((1 - x)(1 + x))"),
    "atan": Rule(1, _fn1("atan"),
                 _over(lambda A, x, _a: A.add(A.num(1.0), A.mul(x, x))), "dx/(1 + x x)"),
    "atan2": Rule(2, lambda A, v, _p: A.fn("atan2", v[0], v[1]), _atan2_d,
                  "((x/h) dy - (y/h) dx)/h, h = hypot(x, y)", adr_given=True),
    "sinh": Rule(1, _fn1("sinh"), _unary(lambda A, x, _s: A.fn("cosh", x)), "cosh(x) dx"),
    "cosh": Rule(1, _fn1("cosh"), _unary(lambda A, x, _c: A.fn("sinh", x)), "sinh(x) dx"),
    "tanh": Rule(1, _fn1("tanh"),
                 _over(lambda A, x, _t: _square(A, A.fn("cosh", x))),
                 "dx/(c c), c = cosh(x)"),
    "asinh": Rule(1, _fn1("asinh"), _over(lambda A, x, _a: A.fn("hypot", A.num(1.0), x)),
                  "dx/hypot(1, x)"),
    "acosh": Rule(1, _fn1("acosh"),
                  _over(lambda A, x, _a: A.mul(A.sqrt(A.sub(x, A.num(1.0))),
                                               A.sqrt(A.add(x, A.num(1.0))))),
                  "dx/(sqrt(x - 1) sqrt(x + 1))"),
    "atanh": Rule(1, _fn1("atanh"),
                  _over(lambda A, x, _a: A.mul(A.sub(A.num(1.0), x), A.add(A.num(1.0), x))),
                  "dx/((1 - x)(1 + x))"),
    "floor": Rule(1, lambda A, v, _p: A.floor(v[0]), _zero_d, "0", adr_given=True),
    "round": Rule(1, lambda A, v, _p: A.round(v[0]), _zero_d, "0", adr_given=True),
    "rem_euclid": Rule(2, _rem_value, _rem_d, "dx - n dy, n = floor(x/y) (y > 0)",
                       adr_given=True),
    "max": Rule(2, _max_value, _sel(_max_second), "the selected argument's; a tie: self's",
                adr_given=True),
    "min": Rule(2, _min_value, _sel(_min_second), "the selected argument's; a tie: self's",
                adr_given=True),
}  # fmt: skip


@dataclass
class Result:
    """Value and derivative components of one operation on duals."""

    value: Num
    derivs: list[Num] = field(default_factory=list)


def apply(A: Arith, name: str, vals: Values, dirs: Sequence[Dirs], param: Num = None) -> Result:
    """Evaluate ``name`` on duals: the value once, then each component's rule (``dirs[j][i]``)."""
    rule = RULES[name]
    # Implicit mpmath operations (negation, abs, floor, comparisons) are exact at WORK_PREC; every
    # rounding to the backend is explicit (ModelArith).
    with mp.workprec(WORK_PREC):
        val = rule.value(A, vals, param)
        return Result(val, [rule.deriv(A, vals, val, d, param) for d in dirs])


def sign_patterns(k: int, cap: int = 8, extra: int = 64) -> Iterator[tuple[int, ...]]:
    """Yield the sign patterns of the operations that may move.

    Every pattern of length k if k <= cap; else all +, all -, alternating, and ``extra`` patterns
    from a fixed bit generator (the enumeration is then sampled; reported as such).
    """
    if k <= cap:
        for m in range(1 << k):
            yield tuple(1 if (m >> i) & 1 else -1 for i in range(k))
        return
    yield tuple(1 for _ in range(k))
    yield tuple(-1 for _ in range(k))
    yield tuple(1 if i % 2 else -1 for i in range(k))
    state = 0x9E3779B97F4A7C15
    for _ in range(extra):
        bits = []
        for _i in range(k):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            bits.append(1 if state >> 63 else -1)
        yield tuple(bits)


def worst_component(  # noqa: PLR0913, PLR0917
    backend: str, name: str, vals: Values, d: Dirs, param: Num, exact: Num
) -> tuple[Num, Num, bool]:
    """Correctly rounded and worst-over-signs derivative of one component.

    Returns ``(cr_result, worst_abs_error, sampled)``; the error is |computed - exact| maximised
    over the sign patterns of the operations that the registered bounds allow to move.
    """
    cr = apply(ModelArith(backend), name, vals, [d], param).derivs[0]
    counter = ModelArith(backend, mode="count")
    apply(counter, name, vals, [d], param)
    k = counter.used
    worst = abs(cr - exact)
    for signs in sign_patterns(k):
        r = apply(ModelArith(backend, mode="worst", signs=signs), name, vals, [d], param)
        with mp.workprec(WORK_PREC):
            worst = max(worst, abs(r.derivs[0] - exact))
    return cr, worst, k > 8
