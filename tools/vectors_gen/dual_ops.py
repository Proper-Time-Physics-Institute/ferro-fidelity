# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Per-operation derivative golden tables of the dual-number backend (ROADMAP 11.1; ADR-0013).

For every operation of ``Real`` (the methods of ADR-0008's list and the operators), a deterministic
grid on the operation's domain (:data:`DOMAINS`, inside the stated domain of its base functions in
``tests/vectors/real-backends.toml`` and ``tests/vectors/elementary-functions.toml``), each point
with several derivative directions (components), among them, for every multi-term rule, directions
of exact and of near cancellation of the rule's terms (ADR-0013, "Oracle and evidence"). For each
component:

* the **exact derivative** sum_i f'_i(v) d_i from the closed-form partial derivatives
  (:data:`PARTIALS`) at the exact input, at :data:`PREC` bits, and the same at :data:`CHECK_PREC`
  bits (the two must agree to :data:`AGREE_REL`); the closed forms are cross-checked against
  ``mpmath.diff`` of the function itself (:func:`diff_crosscheck`), an independent method;
* the **weight** W = sum_i w_i of ADR-0013's normalised bound: w_i = |f'_i d_i|, except c_i |d_i|
  (c = 1) where the double-double coefficient comes from a base function with an absolute bound
  (``cos`` and ``sin`` in the rules of sin, cos and sin_cos);
* the calibration model's derivative (:mod:`vectors_gen.dual_model`), correctly rounded and with
  every base operation at its registered bound, and its error normalised by u W (u = 2^-53 in f64,
  u^2 = 2^-106 in double-double): the measurement behind the ``k_FN`` that ROADMAP 11.2 registers.

Inputs are binary64 numbers (f64) and double words hi + lo (double-double; :mod:`sampling`), drawn
from a seed derived from the operation's name (:func:`seed_of`), so every table is the same on every
platform. Nothing here is committed in ROADMAP 11.1.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mpmath
from mpmath import mp, mpf, nstr

from vectors_gen import dual_model as dm
from vectors_gen import sampling as sp

Num = Any
Pair = tuple[float, float]

PREC = 256
CHECK_PREC = 384
#: Relative agreement required of the exact derivative at PREC and CHECK_PREC bits.
AGREE_REL = mpf("1e-70")
#: Relative agreement required of a closed-form partial with mpmath.diff (at CHECK_PREC bits).
DIFF_REL = mpf("1e-40")
DIGITS = 40
#: Grid points per operation and backend (full and pytest subset).
POINTS = 48
SMALL_POINTS = 6
#: Relative offset of the near-cancellation directions.
NEAR = mpf(2) ** -20
#: powi exponents of the precision grid (n = 0 and i32::MIN are convention rows).
POWI_EXPONENTS = (-7, -2, -1, 1, 2, 3, 5, 17, 31)

Sampler = Callable[[Any], float]


def _u(a: float, b: float) -> Sampler:
    return lambda rng: sp.uniform(rng, a, b)


def _l(e_lo: int, e_hi: int, *, signed: bool = True) -> Sampler:
    def s(rng: Num) -> float:
        x = sp.log_uniform(rng, e_lo, e_hi)
        return sp.signed(rng, x) if signed else x

    return s


def _near_one(k_lo: int, k_hi: int, *, signed: bool = True, above: bool = False) -> Sampler:
    def s(rng: Num) -> float:
        k = k_lo + sp.below(rng, k_hi - k_lo + 1)
        x = 1.0 + math.ldexp(1.0, -k) if above else 1.0 - math.ldexp(1.0, -k)
        return sp.signed(rng, x) if signed else x

    return s


def _ln_near(rng: Num) -> float:
    return 1.0 + sp.signed(rng, sp.log_uniform(rng, -60, -4))


@dataclass(frozen=True)
class Domain:
    """The samplers of each argument (one strategy per row, used in turn) and a citation."""

    strategies: tuple[tuple[Sampler, ...], ...]
    source: str


def _d(source: str, *strategies: tuple[Sampler, ...]) -> Domain:
    return Domain(tuple(strategies), source)


_ARITH = "REAL-*-ADD/SUB/MUL/DIV-*: |exponent| <= 60"
_TRIG = "REAL-F64-SIN/COS/TAN-ULP all finite; REAL-DD-SIN/COS-ABS-ERR, -TAN-NORM-ERR |x| <= 1e4"

#: Per operation and backend: the grid's samplers (a subset of the base functions' stated
#: domains, chosen so that every derivative is in the normal range; ROADMAP 11.1 findings).
DOMAINS: dict[str, dict[str, Domain]] = {}


def _both(name: str, dom: Domain) -> None:
    DOMAINS[name] = {"F64": dom, "DD": dom}


for _n in ("add", "sub", "mul", "div", "max", "min"):
    _both(_n, _d(_ARITH, (_l(-60, 60), _l(-60, 60))))
_both("mul_add", _d(_ARITH + "; REAL-DD-MULADD-ERR", (_l(-60, 60),) * 3))
for _n in ("neg", "recip", "scale", "abs"):
    _both(_n, _d(_ARITH, (_l(-60, 60),)))
_both("sqrt", _d("REAL-DD-SQRT-REL-ERR |exponent| <= 200", (_l(-200, 200, signed=False),)))
_both("cbrt", _d("REAL-*-CBRT-*", (_l(-300, 300),)))
_both("hypot", _d("REAL-DD-HYPOT-REL-ERR |exponent| <= 200", (_l(-200, 200), _l(-200, 200))))
DOMAINS["exp"] = {
    "F64": _d("REAL-F64-EXP-ULP [-708, 709.7]", (_u(-700, 700),), (_l(-30, 5),)),
    "DD": _d("REAL-DD-EXP-REL-ERR [-600, 700]", (_u(-600, 700),), (_l(-30, 5),)),
}
DOMAINS["exp_m1"] = {
    "F64": _d("REAL-F64-EXPM1-ULP [-40, 709.7]", (_u(-40, 700),), (_l(-40, -1),)),
    "DD": _d("REAL-DD-EXPM1-REL-ERR [-30, 30]", (_u(-30, 30),), (_l(-40, -1),)),
}
DOMAINS["exp2"] = {
    "F64": _d("REAL-F64-EXP2-ULP [-1022, 1023.9]", (_u(-1000, 1000),)),
    "DD": _d("REAL-DD-EXP2-REL-ERR [-900, 1023]", (_u(-900, 1000),)),
}
for _n in ("ln", "log2", "log10"):
    _both(_n, _d("REAL-*-LN/LOG2/LOG10-*: x = m 2^k, |k| <= 500, and 1 + d",
                 (_l(-500, 500, signed=False),), (_ln_near,)))  # fmt: skip
_both("ln_1p", _d("REAL-DD-LN1P-REL-ERR (-0.9, 100)", (_u(-0.9, 100),), (_l(-40, -1),)))
DOMAINS["powf"] = {
    "F64": _d("REAL-F64-POWF-ULP x in [2^-20, 2^20], y in [-50, 50]",
              (_l(-20, 19, signed=False), _u(-50, 50))),
    "DD": _d("REAL-DD-POWF-REL-ERR x in [1e-3, 1e3], y in [-20, 20]",
             (_l(-9, 8, signed=False), _u(-20, 20))),
}  # fmt: skip
_both("powi", _d("x in +-[0.5, 2] (no powi row in ADR-0008; finding)", (_u(0.5, 2.0),)))
for _n in ("sin", "cos", "sin_cos.sin", "sin_cos.cos", "tan"):
    _both(_n, _d(_TRIG, (_u(-1e4, 1e4),), (_l(-30, 1),)))
for _n in ("asin", "acos", "atanh"):
    _both(_n, _d("REAL-F64-ASIN/ACOS-ULP [-1, 1], REAL-DD-ASIN/ACOS-ABS-ERR [-0.999, 0.999], "
                 "-ATANH-*; near +-1 for the coefficient", (_u(-0.999, 0.999),),
                 (_near_one(11, 50),)))  # fmt: skip
_both("atan", _d("REAL-*-ATAN-* all finite (|x| <= 2^500: 1 + x^2 finite)", (_l(-500, 500),)))
DOMAINS["atan2"] = {
    "F64": _d("REAL-F64-ATAN2-ULP all finite; REAL-F64-HYPOT-ULP",
              (_l(-200, 200), _l(-200, 200))),
    "DD": _d("REAL-DD-ATAN2-ABS-ERR y, x in [-1e3, 1e3]", (_u(-1e3, 1e3), _u(-1e3, 1e3)),
             (_l(-30, 9), _l(-30, 9))),
}  # fmt: skip
DOMAINS["sinh"] = DOMAINS["cosh"] = {
    "F64": _d("REAL-F64-SINH/COSH-ULP |x| <= 709", (_u(-709, 709),), (_l(-30, 1),)),
    "DD": _d("REAL-DD-SINH/COSH-REL-ERR |x| <= 600", (_u(-600, 600),), (_l(-30, 1),)),
}
_both("tanh", _d("REAL-*-TANH-*; cosh(x)^2 finite: |x| <= 300", (_u(-300, 300),), (_l(-30, 1),)))
DOMAINS["asinh"] = {
    "F64": _d("REAL-F64-ASINH-ULP all finite", (_l(-500, 500),)),
    "DD": _d("REAL-DD-ASINH-REL-ERR; REAL-DD-HYPOT-REL-ERR |exponent| <= 200", (_l(-200, 200),)),
}
_both("acosh", _d("REAL-*-ACOSH-* [1, 2^1000]", (_l(0, 500, signed=False),),
                  (_near_one(1, 40, signed=False, above=True),)))  # fmt: skip
_both("floor", _d("all finite", (_u(-1e6, 1e6),)))
_both("round", _d("all finite", (_u(-1e6, 1e6),)))
_both("rem_euclid", _d("rhs > 0 (Real::rem_euclid)", (_u(-1e6, 1e6), _l(-5, 10, signed=False))))

#: Operations whose rule has more than one term (ADR-0013's list, and add, sub).
MULTI_TERM = ("add", "sub", "mul", "div", "atan2", "hypot", "mul_add", "powf", "rem_euclid")
#: Operations whose double-double coefficient comes from a base function with an absolute bound
#: (c = 1, ADR-0013 "Stated accuracy").
DD_ABS_WEIGHT = frozenset({"sin", "cos", "sin_cos.sin", "sin_cos.cos"})
OPS = tuple(DOMAINS)


def seed_of(name: str, backend: str) -> int:
    """Return the grid seed of an operation and backend (SHA-256 of ``dual:<name>:<backend>``)."""
    digest = hashlib.sha256(f"dual:{name}:{backend}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def value(p: Pair) -> Num:
    """Return the exact value hi + lo of a pair."""
    with mp.workprec(dm.WORK_PREC):
        return mpf(p[0]) + mpf(p[1])


def to_pair(x: Num, backend: str) -> Pair:
    """``x`` as an exact pair (lo = 0 in f64): unchanged if it is one, else rounded first.

    A double word hi + lo can span more than 106 bits, so a direction equal to an argument (the
    exact-cancellation directions) is kept exactly rather than rounded to 106 bits.
    """
    with mp.workprec(dm.WORK_PREC):
        hi0 = float(x)
        lo0 = float(x - mpf(hi0))
        if mpf(hi0) + mpf(lo0) == x and (backend == "DD" or lo0 == 0.0):
            return (hi0, lo0)
    r = dm.rnd(x, dm.PREC[backend])
    hi = float(r)
    with mp.workprec(dm.WORK_PREC):
        lo = float(r - mpf(hi))
        if mpf(hi) + mpf(lo) != r:
            msg = f"{nstr(x, 20)} is not a double word"
            raise ValueError(msg)
    return (hi, lo)


@dataclass(frozen=True)
class Case:
    """One grid point: arguments, parameter (k, n, powf form) and the direction components."""

    name: str
    backend: str
    index: int
    args: tuple[Pair, ...]
    param: Any
    dirs: tuple[tuple[Pair, ...], ...]


def _cancel(name: str, v: Sequence[Num], rng: Num, backend: str) -> list[tuple[Num, ...]]:  # noqa: PLR0911
    """Directions of exact and near cancellation of a multi-term rule's terms (exact values)."""
    one = mpf(1)
    with mp.workprec(dm.WORK_PREC):
        if name == "add":
            return [(one, -one), (one, -(one + NEAR))]
        if name == "sub":
            return [(one, one), (one, one + NEAR)]
        if name == "mul":
            return [(v[0], -v[1]), (v[0], -v[1] * (1 + NEAR))]
        if name == "div":
            return [(v[0], v[1]), (v[0], v[1] * (1 + NEAR))]
        if name == "hypot":
            return [(v[1], -v[0]), (v[1], -v[0] * (1 + NEAR))]
        if name == "atan2":  # args (y, x); x dy - y dx = 0 along (dy, dx) = (y, x)
            return [(v[0], v[1]), (v[0], v[1] * (1 + NEAR))]
        if name == "mul_add":
            return [(one, mpf(0), -v[1]), (one, mpf(0), -v[1] * (1 + NEAR))]
        if name == "rem_euclid":
            n = mpmath.floor(v[0] / v[1])
            return [(n, one), (n * (1 + NEAR), one)]
        if name == "powf":  # no exact cancellation with representable directions (finding)
            return [(v[0] * mpmath.log(v[0]), -v[1])]
    del rng, backend
    return []


def _dir(rng: Num, backend: str) -> Pair:
    hi = sp.signed(rng, sp.log_uniform(rng, -4, 4))
    return (hi, sp.low_word(rng, hi) if backend == "DD" else 0.0)


def grid(name: str, backend: str, points: int, powf_form: str = "literal") -> list[Case]:
    """Return the deterministic grid of one operation and backend."""
    rng = sp.make_rng(seed_of(name, backend))
    dom = DOMAINS[name][backend]
    arity = dm.RULES[name].arity
    out: list[Case] = []
    i = 0
    while len(out) < points:
        strat = dom.strategies[i % len(dom.strategies)]
        his = tuple(s(rng) for s in strat)
        args = sp.to_dd(rng, his, with_lo=backend == "DD")
        i += 1
        param: Any = None
        if name == "scale":
            param = sp.signed(rng, sp.log_uniform(rng, -20, 20))
        elif name == "powi":
            param = POWI_EXPONENTS[sp.below(rng, len(POWI_EXPONENTS))]
            args = ((sp.signed(rng, args[0][0]), args[0][1]),)
        elif name == "powf":
            param = powf_form
        vals = [value(a) for a in args]
        if name in ("max", "min") and vals[0] == vals[1]:
            continue
        if name == "rem_euclid" and abs(vals[0] / vals[1]) > 2**40:
            continue
        unit = [tuple((1.0, 0.0) if j == k else (0.0, 0.0) for j in range(arity))
                for k in range(arity)]  # fmt: skip
        rand = [tuple(_dir(rng, backend) for _ in range(arity))]
        cancel = [tuple(to_pair(c, backend) for c in comp)
                  for comp in _cancel(name, vals, rng, backend)]  # fmt: skip
        dirs = tuple(unit + rand + cancel)
        out.append(Case(name, backend, len(out), tuple(args), param, dirs))
    return out


def exact_fn(name: str, v: Sequence[Num], param: Num) -> Num:  # noqa: PLR0911
    """Return the exact function value (mpmath, current precision), for ``mpmath.diff``."""
    base = name.removeprefix("sin_cos.")
    if name in ("add", "sub", "mul", "div"):
        return {"add": v[0] + v[1], "sub": v[0] - v[1], "mul": v[0] * v[1],
                "div": v[0] / v[1]}[name]  # fmt: skip
    if name == "neg":
        return -v[0]
    if name == "recip":
        return 1 / v[0]
    if name == "scale":
        return v[0] * param
    if name == "mul_add":
        return v[0] * v[1] + v[2]
    if name == "sqrt":
        return mpmath.sqrt(v[0])
    if name == "abs":
        return abs(v[0])
    if name == "powi":
        return v[0] ** param
    if name in ("floor", "round"):
        return mpmath.floor(v[0]) if name == "floor" else mpmath.nint(v[0])
    if name == "rem_euclid":
        return v[0] - v[1] * mpmath.floor(v[0] / v[1])
    if name in ("max", "min"):
        return mpmath.mpf(max(v) if name == "max" else min(v))
    return dm.exact_fn(base, list(v), prec=mp.prec)


def partials(name: str, v: Sequence[Num], param: Num) -> list[Num]:  # noqa: PLR0911, PLR0912
    """Return the closed-form partial derivatives f'_i at the exact input (current precision)."""
    x = v[0]
    if name == "add":
        return [mpf(1), mpf(1)]
    if name == "sub":
        return [mpf(1), mpf(-1)]
    if name == "neg":
        return [mpf(-1)]
    if name == "mul":
        return [v[1], v[0]]
    if name == "div":
        return [1 / v[1], -v[0] / v[1] ** 2]
    if name == "recip":
        return [-1 / x**2]
    if name == "scale":
        return [mpf(param)]
    if name == "mul_add":
        return [v[1], v[0], mpf(1)]
    if name == "sqrt":
        return [1 / (2 * mpmath.sqrt(x))]
    if name == "cbrt":
        return [1 / (3 * mpmath.cbrt(abs(x)) ** 2)]
    if name == "hypot":
        h = mpmath.hypot(v[0], v[1])
        return [v[0] / h, v[1] / h]
    if name == "abs":
        return [mpmath.sign(x)]
    if name in ("exp", "exp_m1"):
        return [mpmath.exp(x)]
    if name == "exp2":
        return [mpmath.power(2, x) * mpmath.ln2]
    if name == "ln":
        return [1 / x]
    if name == "ln_1p":
        return [1 / (1 + x)]
    if name == "log2":
        return [1 / (x * mpmath.ln2)]
    if name == "log10":
        return [1 / (x * mpmath.ln10)]
    if name == "powf":
        y = v[1]
        return [y * mpmath.power(x, y - 1), mpmath.log(x) * mpmath.power(x, y)]
    if name == "powi":
        return [param * x ** (param - 1)]
    if name in ("sin", "sin_cos.sin"):
        return [mpmath.cos(x)]
    if name in ("cos", "sin_cos.cos"):
        return [-mpmath.sin(x)]
    if name == "tan":
        return [1 + mpmath.tan(x) ** 2]
    if name in ("asin", "acos"):
        s = 1 / mpmath.sqrt((1 - x) * (1 + x))
        return [s if name == "asin" else -s]
    if name == "atan":
        return [1 / (1 + x**2)]
    if name == "atan2":  # f(y, x) = atan2(y, x)
        y, xx = v
        r2 = xx**2 + y**2
        return [xx / r2, -y / r2]
    if name == "sinh":
        return [mpmath.cosh(x)]
    if name == "cosh":
        return [mpmath.sinh(x)]
    if name == "tanh":
        return [1 / mpmath.cosh(x) ** 2]
    if name == "asinh":
        return [1 / mpmath.sqrt(1 + x**2)]
    if name == "acosh":
        return [1 / mpmath.sqrt((x - 1) * (x + 1))]
    if name == "atanh":
        return [1 / ((1 - x) * (1 + x))]
    if name in ("floor", "round"):
        return [mpf(0)]
    if name == "rem_euclid":
        return [mpf(1), -mpmath.floor(v[0] / v[1])]
    if name == "max":
        return [mpf(1), mpf(0)] if v[0] > v[1] else [mpf(0), mpf(1)]
    if name == "min":
        return [mpf(1), mpf(0)] if v[0] < v[1] else [mpf(0), mpf(1)]
    msg = f"no partials for {name}"
    raise ValueError(msg)


def exact_derivative(case: Case, comp: int, prec: int) -> tuple[Num, Num]:
    """(exact derivative sum_i f'_i d_i, weight W) of one component at ``prec`` bits."""
    with mp.workprec(prec):
        v = [value(a) for a in case.args]
        d = [value(p) for p in case.dirs[comp]]
        f = partials(case.name, v, case.param)
        exact = mpf(0)
        weight = mpf(0)
        for fi, di in zip(f, d, strict=True):
            if di == 0:
                continue  # a skipped term: contributes exactly 0 (ADR-0013)
            exact += fi * di
            absw = case.backend == "DD" and case.name in DD_ABS_WEIGHT
            weight += abs(di) if absw else abs(fi * di)
        return exact, weight


def diff_crosscheck(case: Case) -> Num:
    """Largest relative difference of the closed-form partials from ``mpmath.diff``."""
    worst = mpf(0)
    with mp.workprec(CHECK_PREC):
        v = [value(a) for a in case.args]
        f = partials(case.name, v, case.param)
        for i in range(len(v)):

            def g(t: Num, i: int = i) -> Num:
                w = list(v)
                w[i] = t
                return exact_fn(case.name, w, case.param)

            num = mpmath.diff(g, v[i])
            worst = max(worst, abs(num - f[i]) / max(abs(f[i]), mpf(1)))
    return worst


@dataclass
class Measure:
    """The model's largest normalised errors over one grid."""

    name: str
    backend: str
    cr: Num = 0
    worst: Num = 0
    cr_at: str = ""
    worst_at: str = ""
    components: int = 0
    sampled: int = 0
    agree: Num = 0


def measure(name: str, backend: str, points: int, powf_form: str = "literal") -> Measure:
    """Run the model on the grid; normalised errors |model - exact| / (u W)."""
    m = Measure(name, backend)
    unit = mpmath.ldexp(1, -dm.UNIT_BITS[backend])
    for case in grid(name, backend, points, powf_form):
        vals = [value(a) for a in case.args]
        for comp, dpairs in enumerate(case.dirs):
            exact, weight = exact_derivative(case, comp, PREC)
            check, _ = exact_derivative(case, comp, CHECK_PREC)
            with mp.workprec(dm.WORK_PREC):
                m.agree = max(m.agree, abs(exact - check) / max(abs(check), weight, mpf(1)))
            d = [value(p) for p in dpairs]
            cr, worst, sampled = dm.worst_component(backend, name, vals, d, case.param, exact)
            m.components += 1
            m.sampled += int(sampled)
            with mp.workprec(dm.WORK_PREC):
                if weight == 0:  # every term skipped: the result must be exactly 0
                    e_cr = mpf(0) if cr == exact else mpf("inf")
                    e_w = mpf(0) if worst == 0 else mpf("inf")
                else:
                    e_cr = abs(cr - exact) / (unit * weight)
                    e_w = worst / (unit * weight)
            where = f"{case.index}/{comp}"
            if e_cr > m.cr:
                m.cr, m.cr_at = e_cr, where
            if e_w > m.worst:
                m.worst, m.worst_at = e_w, where
    return m


def _hex(p: Pair, backend: str) -> str:
    return p[0].hex() if backend == "F64" else f"{p[0].hex()}:{p[1].hex()}"


def table_text(names: Sequence[str], backends: Sequence[str], points: int, header: str) -> str:
    """Return the golden table (CSV) of the given operations: exact derivatives and weights."""
    lines = [header.rstrip("\n"),
             "op,backend,case,component,args,param,directions,exact_derivative,weight"]  # fmt: skip
    for name in names:
        for backend in backends:
            for case in grid(name, backend, points):
                args = ";".join(_hex(a, backend) for a in case.args)
                param = "" if case.param is None else str(case.param)
                if isinstance(case.param, float):
                    param = case.param.hex()
                if name == "powf":
                    param = ""
                for comp, dirs in enumerate(case.dirs):
                    exact, weight = exact_derivative(case, comp, PREC)
                    check, _ = exact_derivative(case, comp, CHECK_PREC)
                    if nstr(exact, DIGITS) != nstr(check, DIGITS) and abs(exact - check) > (
                        AGREE_REL * max(abs(check), weight)
                    ):
                        msg = f"{name} {backend} {case.index}/{comp}: precisions disagree"
                        raise ValueError(msg)
                    ds = ";".join(_hex(p, backend) for p in dirs)
                    lines.append(f"{name},{backend},{case.index},{comp},{args},{param},{ds},"
                                 f"{nstr(exact, DIGITS)},{nstr(weight, 20)}")  # fmt: skip
    return "\n".join(lines) + "\n"
