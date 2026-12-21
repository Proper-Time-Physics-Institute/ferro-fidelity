# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Composition functions of ADR-0013's evidence and their derivatives (ROADMAP 11.1; NUM-035).

ADR-0013 ("Oracle and evidence", composition rows) registers four closed-form test functions
evaluated on duals: a rational function, a product of transcendentals, the inverse-square law with
its Jacobian, and an Arenstorf-type right-hand side. Each is written once against an operation set
(:class:`Ops`) and evaluated

* in mpmath at high precision (:class:`ExactOps`): the function itself, for the numerical
  derivative (the independent check of the closed-form Jacobians) and for the central differences;
* on the calibration model's duals (:class:`ModelOps`, :mod:`vectors_gen.dual_model`), correctly
  rounded at 53 and 106 bits: the Jacobian whose error calibrates the targets of ROADMAP 11.2.

The **exact Jacobians** are closed forms (:data:`FUNCTIONS`), checked against
:func:`vectors_gen.dual_ops.numeric_derivative`. The
error measure is row-normalised: for output i, max_j |J_model_ij - J_ij| / (u max_j |J_ij|), in u
(2^-53) or u^2 (2^-106). The **central-difference smoke check** uses the step h = eps^(1/3)
max(1, |x_j|) of ADR-0013 (eps the backend's EPSILON, 2^-52 or 2^-104, h rounded to the backend)
and reports max |CD_ij - J_ij| / max_j |J_ij| (relative, not in units of u): the measurement behind
the agreement band that ROADMAP 11.2 registers. Neither the measure nor the band is fixed by
ADR-0013; both are this generator's proposal.

The Arenstorf-type right-hand side is the planar restricted three-body problem in a rotating frame
(Hairer, Norsett and Wanner, Solving ODEs I, 2nd ed., Sec. II.0, recalled; mu = 0.012277471 as a
binary64 constant and mu' = 1 - mu rounded once to binary64), used only as a generic test function
stated in mathematical terms.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import mpmath
from mpmath import mp, mpf

from vectors_gen import dual_model as dm
from vectors_gen import dual_ops as do
from vectors_gen import sampling as sp

Num = Any
MU = 0.012277471
MUP = 1.0 - MU  # binary64 rounding of 1 - mu: a constant of the test function, exact as given
EXACT_PREC = 256
POINTS = 8
#: Central differences agree with the exact Jacobian to about h^2 = eps^(2/3) (truncation and
#: rounding balanced); the registered functions' derivative scales keep the deviation below
#: CD_FACTOR h^2 (a sanity ceiling of the tests, not a registered band).
CD_FACTOR = 1024
SMALL_POINTS = 2


class Ops(Protocol):
    """Operations a composition function is written with."""

    def c(self, x: float) -> Num: ...  # noqa: D102
    def add(self, a: Num, b: Num) -> Num: ...  # noqa: D102
    def sub(self, a: Num, b: Num) -> Num: ...  # noqa: D102
    def mul(self, a: Num, b: Num) -> Num: ...  # noqa: D102
    def div(self, a: Num, b: Num) -> Num: ...  # noqa: D102
    def neg(self, a: Num) -> Num: ...  # noqa: D102
    def f(self, name: str, *a: Num) -> Num: ...  # noqa: D102


class ExactOps:
    """mpmath at the current precision."""

    def c(self, x: float) -> Num:  # noqa: D102
        return mpf(x)

    def add(self, a: Num, b: Num) -> Num:  # noqa: D102
        return a + b

    def sub(self, a: Num, b: Num) -> Num:  # noqa: D102
        return a - b

    def mul(self, a: Num, b: Num) -> Num:  # noqa: D102
        return a * b

    def div(self, a: Num, b: Num) -> Num:  # noqa: D102
        return a / b

    def neg(self, a: Num) -> Num:  # noqa: D102
        return -a

    def f(self, name: str, *a: Num) -> Num:  # noqa: D102
        if name == "sqrt":
            return mpmath.sqrt(a[0])
        return dm.exact_fn(name, list(a), prec=mp.prec)


@dataclass
class MDual:
    """A dual of the model: value and derivative components."""

    v: Num
    d: list[Num] = field(default_factory=list)


@dataclass
class ModelOps:
    """Duals of the calibration model with ``n`` directions.

    Correctly rounded by default; with ``arith`` every operation of the whole evaluation goes
    through that one :class:`vectors_gen.dual_model.ModelArith` (``mode="count"`` counts the
    operations that may move, ``mode="worst"`` moves each by its registered bound with the next
    sign of one pattern for the whole evaluation).
    """

    backend: str
    n: int
    arith: dm.ModelArith | None = None
    calls: int = 0

    def _ap(self, name: str, *args: MDual) -> MDual:
        self.calls += 1
        A = self.arith if self.arith is not None else dm.ModelArith(self.backend)
        dirs = [tuple(a.d[j] for a in args) for j in range(self.n)]
        r = dm.apply(A, name, [a.v for a in args], dirs)
        return MDual(r.value, r.derivs)

    def c(self, x: float) -> MDual:  # noqa: D102
        return MDual(mpf(x), [mpf(0)] * self.n)

    def add(self, a: MDual, b: MDual) -> MDual:  # noqa: D102
        return self._ap("add", a, b)

    def sub(self, a: MDual, b: MDual) -> MDual:  # noqa: D102
        return self._ap("sub", a, b)

    def mul(self, a: MDual, b: MDual) -> MDual:  # noqa: D102
        return self._ap("mul", a, b)

    def div(self, a: MDual, b: MDual) -> MDual:  # noqa: D102
        return self._ap("div", a, b)

    def neg(self, a: MDual) -> MDual:  # noqa: D102
        return self._ap("neg", a)

    def f(self, name: str, *a: MDual) -> MDual:  # noqa: D102
        return self._ap(name, *a)


def rat(o: Ops, x: Sequence[Any]) -> list[Any]:
    """(x^2 y - 3x + 1)/(1 + x^2 + y^2)."""
    xx = o.mul(x[0], x[0])
    num = o.add(o.sub(o.mul(xx, x[1]), o.mul(o.c(3.0), x[0])), o.c(1.0))
    den = o.add(o.add(o.c(1.0), xx), o.mul(x[1], x[1]))
    return [o.div(num, den)]


def trans(o: Ops, x: Sequence[Any]) -> list[Any]:
    """exp(sin x) atan2(y, x) sqrt(1 + y^2)."""
    e = o.f("exp", o.f("sin", x[0]))
    a = o.f("atan2", x[1], x[0])
    s = o.f("sqrt", o.add(o.c(1.0), o.mul(x[1], x[1])))
    return [o.mul(o.mul(e, a), s)]


def isq(o: Ops, r: Sequence[Any]) -> list[Any]:
    """Return the inverse-square law -r/|r|^3 (attraction)."""
    s = o.add(o.add(o.mul(r[0], r[0]), o.mul(r[1], r[1])), o.mul(r[2], r[2]))
    n3 = o.mul(s, o.f("sqrt", s))
    return [o.neg(o.div(ri, n3)) for ri in r]


def aren(o: Ops, z: Sequence[Any]) -> list[Any]:
    """Arenstorf-type right-hand side (x, y, vx, vy) -> (vx, vy, ax, ay)."""
    x, y, vx, vy = z
    mu, mup = o.c(MU), o.c(MUP)
    a1 = o.add(x, mu)
    a2 = o.sub(x, mup)
    yy = o.mul(y, y)
    s1 = o.add(o.mul(a1, a1), yy)
    s2 = o.add(o.mul(a2, a2), yy)
    d1 = o.mul(s1, o.f("sqrt", s1))
    d2 = o.mul(s2, o.f("sqrt", s2))
    two = o.c(2.0)
    ax = o.sub(o.sub(o.add(x, o.mul(two, vy)), o.div(o.mul(mup, a1), d1)),
               o.div(o.mul(mu, a2), d2))  # fmt: skip
    ay = o.sub(o.sub(o.sub(y, o.mul(two, vx)), o.div(o.mul(mup, y), d1)),
               o.div(o.mul(mu, y), d2))  # fmt: skip
    return [vx, vy, ax, ay]


def jac_rat(x: Sequence[Num]) -> list[list[Num]]:
    """Return closed form of rat's Jacobian."""
    a, b = x
    n = a * a * b - 3 * a + 1
    d = 1 + a * a + b * b
    return [[((2 * a * b - 3) * d - 2 * a * n) / d**2, (a * a * d - 2 * b * n) / d**2]]


def jac_trans(x: Sequence[Num]) -> list[list[Num]]:
    """Return closed form of trans's Jacobian."""
    a, b = x
    e = mpmath.exp(mpmath.sin(a))
    t = mpmath.atan2(b, a)
    s = mpmath.sqrt(1 + b * b)
    r2 = a * a + b * b
    return [[e * mpmath.cos(a) * t * s - e * (b / r2) * s, e * (a / r2) * s + e * t * b / s]]


def jac_isq(r: Sequence[Num]) -> list[list[Num]]:
    """3 r r^T/|r|^5 - I/|r|^3, the Jacobian of -r/|r|^3."""
    n = mpmath.sqrt(sum(ri * ri for ri in r))
    return [[3 * r[i] * r[j] / n**5 - (1 if i == j else 0) / n**3 for j in range(3)]
            for i in range(3)]  # fmt: skip


def _pq(x: Num, y: Num, a: Num) -> tuple[Num, Num, Num, Num]:
    """Return partials of P = (x + a)/r^3 and Q = y/r^3, r^2 = (x + a)^2 + y^2: (Px, Py, Qx, Qy)."""
    u = x + a
    r = mpmath.sqrt(u * u + y * y)
    r3, r5 = r**3, r**5
    return 1 / r3 - 3 * u * u / r5, -3 * u * y / r5, -3 * u * y / r5, 1 / r3 - 3 * y * y / r5


def jac_aren(z: Sequence[Num]) -> list[list[Num]]:
    """Return closed form of aren's Jacobian."""
    x, y, _vx, _vy = z
    mu, mup = mpf(MU), mpf(MUP)
    p1x, p1y, q1x, q1y = _pq(x, y, mu)
    p2x, p2y, q2x, q2y = _pq(x, y, -mup)
    zero, one, two = mpf(0), mpf(1), mpf(2)
    return [
        [zero, zero, one, zero],
        [zero, zero, zero, one],
        [1 - mup * p1x - mu * p2x, -mup * p1y - mu * p2y, zero, two],
        [-mup * q1x - mu * q2x, 1 - mup * q1y - mu * q2y, -two, zero],
    ]


Sampler = Callable[[Any], tuple[float, ...]]


def _rat_pt(rng: Num) -> tuple[float, ...]:
    return (sp.uniform(rng, -3.0, 3.0), sp.uniform(rng, -3.0, 3.0))


def _trans_pt(rng: Num) -> tuple[float, ...]:
    return (sp.uniform(rng, 0.2, 3.0), sp.uniform(rng, -3.0, 3.0))


def _isq_pt(rng: Num) -> tuple[float, ...]:
    while True:
        r = tuple(sp.uniform(rng, -2.0, 2.0) for _ in range(3))
        if sum(t * t for t in r) >= 0.25:
            return r


def _aren_pt(rng: Num) -> tuple[float, ...]:
    while True:
        x, y = sp.uniform(rng, -1.2, 1.2), sp.uniform(rng, -1.0, 1.0)
        if math.hypot(x + MU, y) >= 0.1 and math.hypot(x - MUP, y) >= 0.1:
            return (x, y, sp.uniform(rng, -2.0, 2.0), sp.uniform(rng, -2.0, 2.0))


@dataclass(frozen=True)
class Function:
    """One registered composition function."""

    fid: str
    expr: Callable[[Ops, Sequence[Any]], list[Any]]
    jac: Callable[[Sequence[Num]], list[list[Num]]]
    sample: Sampler
    description: str


FUNCTIONS = (
    Function("RAT", rat, jac_rat, _rat_pt, "rational: (x^2 y - 3x + 1)/(1 + x^2 + y^2)"),
    Function("TRANS", trans, jac_trans, _trans_pt,
             "product of transcendentals: exp(sin x) atan2(y, x) sqrt(1 + y^2)"),
    Function("ISQ", isq, jac_isq, _isq_pt, "inverse-square law -r/|r|^3, Jacobian "
             "3 r r^T/|r|^5 - I/|r|^3"),
    Function("AREN", aren, jac_aren, _aren_pt, "Arenstorf-type right-hand side, mu = 0.012277471"),
)  # fmt: skip


def points(fn: Function, backend: str, n: int) -> list[tuple[do.Pair, ...]]:
    """Deterministic inputs (double words with low words in double-double)."""
    rng = sp.make_rng(do.seed_of(f"compose:{fn.fid}", backend))
    return [sp.to_dd(rng, fn.sample(rng), with_lo=backend == "DD") for _ in range(n)]


def exact_eval(fn: Function, x: Sequence[Num]) -> list[Num]:
    """Return the function at the exact input (current precision)."""
    return list(fn.expr(ExactOps(), x))


def diff_crosscheck(fn: Function, x: Sequence[Num]) -> Num:
    """Largest difference of the closed-form Jacobian from a numerical one, row-normalised."""
    with mp.workprec(do.CHECK_PREC):
        jac = fn.jac(x)
        worst = mpf(0)
        for i, row in enumerate(jac):
            scale = max(*(abs(t) for t in row), mpf(1))
            for j in range(len(x)):

                def g(t: Num, i: int = i, j: int = j) -> Num:
                    w = list(x)
                    w[j] = t
                    return exact_eval(fn, w)[i]

                num = do.numeric_derivative(g, x[j])
                worst = max(worst, abs(num - row[j]) / scale)
    return worst


@dataclass
class ComposeMeasure:
    """Largest row-normalised dual error (in u) and central-difference deviation (relative)."""

    fid: str
    backend: str
    dual: Num = 0
    cd: Num = 0
    diff: Num = 0
    points: int = 0


def model_jacobian(
    fn: Function, backend: str, x: Sequence[Num], arith: dm.ModelArith | None = None
) -> list[list[Num]]:
    """Return the Jacobian the model's duals give (directions seeded as variable(v, j))."""
    n = len(x)
    o = ModelOps(backend, n, arith)
    duals = [MDual(x[j], [mpf(1) if k == j else mpf(0) for k in range(n)]) for j in range(n)]
    return [out.d for out in fn.expr(o, duals)]


def model_value(
    fn: Function, backend: str, x: Sequence[Num], arith: dm.ModelArith | None = None
) -> list[Num]:
    """Return the function's values on the model (no directions)."""
    o = ModelOps(backend, 0, arith)
    return [out.v for out in fn.expr(o, [MDual(t, []) for t in x])]


def cd_step(backend: str, xj: Num) -> Num:
    """ADR-0013's step h = eps^(1/3) max(1, |x|), eps the backend's EPSILON, rounded once."""
    eps_bits = {"F64": 52, "DD": 104}[backend]
    with mp.workprec(dm.WORK_PREC):
        h = mpmath.cbrt(mpmath.ldexp(1, -eps_bits)) * max(mpf(1), abs(xj))
    return dm.rnd(h, dm.PREC[backend])


def measure(fn: Function, backend: str, n_points: int) -> ComposeMeasure:
    """Dual and central-difference errors of the model on the function's points."""
    m = ComposeMeasure(fn.fid, backend)
    unit = mpmath.ldexp(1, -dm.UNIT_BITS[backend])
    for pt in points(fn, backend, n_points):
        x = [do.value(p) for p in pt]
        m.points += 1
        with mp.workprec(EXACT_PREC):
            jac = fn.jac(x)
        m.diff = max(m.diff, diff_crosscheck(fn, x))
        got = model_jacobian(fn, backend, x)
        cd_cols = []
        for j in range(len(x)):
            h = cd_step(backend, x[j])
            plus = list(x)
            minus = list(x)
            with mp.workprec(dm.WORK_PREC):
                plus[j] = dm.rnd(x[j] + h, dm.PREC[backend])
                minus[j] = dm.rnd(x[j] - h, dm.PREC[backend])
            fp, fm = model_value(fn, backend, plus), model_value(fn, backend, minus)
            A = dm.ModelArith(backend)
            two_h = A.add(h, h)
            cd_cols.append([A.div(A.sub(a, b), two_h) for a, b in zip(fp, fm, strict=True)])
        with mp.workprec(dm.WORK_PREC):
            for i, row in enumerate(jac):
                scale = max(abs(t) for t in row)
                if scale == 0:
                    continue
                for j in range(len(x)):
                    m.dual = max(m.dual, abs(got[i][j] - row[j]) / (unit * scale))
                    m.cd = max(m.cd, abs(cd_cols[j][i] - row[j]) / scale)
    return m


#: Random sign patterns per point of the at-bound composition measure, besides all +, all - and
#: alternating (:func:`vectors_gen.dual_model.sign_patterns` with the enumeration switched off: a
#: composition has dozens of moving operations, so the at-bound figure is a lower bound).
COMPOSE_PATTERNS = 32
#: EPSILON of each backend (Real::EPSILON), for the central differences' rounding floor.
EPS_BITS = {"F64": 52, "DD": 104}


@dataclass
class AtBoundMeasure:
    """Composition figures with every base operation at its registered bound (ROADMAP 11.2).

    ``dual_cr`` and ``dual``: the largest row-normalised Jacobian error (in u, or u^2), correctly
    rounded and over the sampled sign patterns (a lower bound of the worst case). ``cd_cr`` and
    ``cd``: the central differences' largest relative deviation, correctly rounded and with the
    function values at the bounds (each sampled pattern at x + h, its opposite at x - h, so that
    the two values' errors add). ``floor``: the largest rounding floor of the central differences,
    :func:`cd_floor`. ``moving``: the largest number of operations a pattern moves.
    """

    fid: str
    backend: str
    dual_cr: Num = 0
    dual: Num = 0
    cd_cr: Num = 0
    cd: Num = 0
    floor: Num = 0
    points: int = 0
    patterns: int = 0
    moving: int = 0


def cd_floor(backend: str, n_ops: int, y: Num, h: Num, scale: Num) -> Num:
    """Return the central difference's rounding floor of one entry, relative to the row scale.

    2 sqrt(N) EPSILON Y / h / max_j |J_ij|: N the operations of one evaluation of f (each rounds),
    Y = max(|f_i(x + h e_j)|, |f_i(x - h e_j)|), h the step of column j. It is ADR-0012's floor of
    the forward differences (2 sqrt(N) EPSILON Y / delta, amendment of 2026-12-19) applied to the
    central difference, whose two rounded values are divided by 2 h.
    """
    with mp.workprec(dm.WORK_PREC):
        eps = mpmath.ldexp(1, -EPS_BITS[backend])
        return 2 * mpmath.sqrt(max(n_ops, 1)) * eps * y / h / scale


def measure_at_bounds(fn: Function, backend: str, n_points: int) -> AtBoundMeasure:
    """Jacobian error at the bounds (sampled patterns) and the central differences with floor."""
    m = AtBoundMeasure(fn.fid, backend)
    unit = mpmath.ldexp(1, -dm.UNIT_BITS[backend])
    for pt in points(fn, backend, n_points):
        x = [do.value(p) for p in pt]
        m.points += 1
        with mp.workprec(EXACT_PREC):
            jac = fn.jac(x)
        counter = dm.ModelArith(backend, mode="count")
        cr = model_jacobian(fn, backend, x, counter)
        k = counter.used
        m.moving = max(m.moving, k)
        results = [cr]
        for signs in dm.sign_patterns(k, cap=-1, extra=COMPOSE_PATTERNS):
            m.patterns += 1
            results.append(model_jacobian(fn, backend, x, dm.ModelArith(backend, "worst", signs)))
        ops = ModelOps(backend, 0)
        fn.expr(ops, [MDual(t, []) for t in x])  # N: every rounded operation of one evaluation
        cols = []
        for j in range(len(x)):
            h = cd_step(backend, x[j])
            plus, minus = list(x), list(x)
            with mp.workprec(dm.WORK_PREC):
                plus[j] = dm.rnd(x[j] + h, dm.PREC[backend])
                minus[j] = dm.rnd(x[j] - h, dm.PREC[backend])
            fp, fm = model_value(fn, backend, plus), model_value(fn, backend, minus)
            A = dm.ModelArith(backend)
            two_h = A.add(h, h)
            cds = [[A.div(A.sub(a, b), two_h) for a, b in zip(fp, fm, strict=True)]]
            vc = dm.ModelArith(backend, mode="count")
            model_value(fn, backend, plus, vc)
            for signs in dm.sign_patterns(vc.used, cap=-1, extra=COMPOSE_PATTERNS):
                opposite = tuple(-t for t in signs)
                wp = model_value(fn, backend, plus, dm.ModelArith(backend, "worst", signs))
                wm = model_value(fn, backend, minus, dm.ModelArith(backend, "worst", opposite))
                cds.append([A.div(A.sub(a, b), two_h) for a, b in zip(wp, wm, strict=True)])
            cols.append((h, fp, fm, cds))
        with mp.workprec(dm.WORK_PREC):
            for i, row in enumerate(jac):
                scale = max(abs(t) for t in row)
                if scale == 0:
                    continue
                for j in range(len(x)):
                    m.dual_cr = max(m.dual_cr, abs(cr[i][j] - row[j]) / (unit * scale))
                    for got in results:
                        m.dual = max(m.dual, abs(got[i][j] - row[j]) / (unit * scale))
                    h, fp, fm, cds = cols[j]
                    m.cd_cr = max(m.cd_cr, abs(cds[0][i] - row[j]) / scale)
                    for cd in cds:
                        m.cd = max(m.cd, abs(cd[i] - row[j]) / scale)
                    y = max(abs(fp[i]), abs(fm[i]))
                    m.floor = max(m.floor, cd_floor(backend, ops.calls, y, h, scale))
    return m
