# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Calibration model of the ADR-0010 quadrature algorithms (NUM-016 to NUM-019).

The evaluation targets and the "estimate must cover the error" flags of
``tests/vectors/quadrature.toml`` are engineering targets calibrated on this model, before any Rust
implementation exists (ADR-0010, "Calibration"). This module makes that calibration reproducible:
``uv run python quad_calibration.py`` (from ``tools/``) prints one line per registered run, and
each calibrated row records this file's SHA-256 and that command
(``tools/tests/test_quad_calibration.py`` checks the hash and re-runs a subset).

The model is **not** the Rust implementation and produces no golden table. It follows ADR-0010:

* Gauss-Kronrod pairs from the Stieltjes polynomial solved exactly in rational arithmetic
  (:class:`fractions.Fraction`), its roots and those of P_n by mpmath's ``polyroots`` at 80 digits,
  the weights from the exactness conditions; nodes are rounded to the working precision when used.
* The globally adaptive Gauss-Kronrod driver: E = |K - G| + (m + 2) EPSILON hw sum|w f|, segments
  as offsets from the nearer end, the stopping tests in the order of ADR-0010, the map
  x = a + (1 - s)/s formed from the distance 1 - s.
* Tanh-sinh: nodes t = k 2^-m, complements and weights from exp, nodes used while q >= EPSILON^2,
  E_m = |S_m - S_(m-1)| + the outermost terms + 64 EPSILON h hw sum|terms|, convergence from
  level 3.

Arithmetic is mpmath at 53 bits (the f64 model, EPSILON = 2^-52) or 106 bits (the double-double
model, EPSILON = 2^-104), each operation correctly rounded: an approximation of binary64 and of
double-word arithmetic, not a bit-exact model of either. mpmath (BSD-3-Clause) is used as a black
box through its public API; its source is not read (clean room, ADR-0004).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Any

from mpmath import mp, mpf, polyroots

Mp = Any
Plain = Callable[[Mp], Mp]
PointF = Callable[[Mp, Mp, Mp], Mp]

INF = mpf("inf")
KRONROD_DPS = 80
GK_PAIR = {"F64": 7, "DD": 15}
PREC = {"F64": 53, "DD": 106}
EPS_BITS = {"F64": 52, "DD": 104}
MAX_LEVEL = {"F64": 8, "DD": 10}
REL = {"F64": "1e-12", "DD": "1e-28"}
DEFAULT_CAPACITY = 256
CALLER_CAPACITY = 1024
MIN_LEVEL = 3
RESOLUTION_FACTOR = 2**12
RESOLUTION_FLOOR_EXP = -960
ABS_FLOOR_EXP = -1022
TS_ROUNDING = 64


# ---------------------------------------------------------------- Gauss-Kronrod tables
def legendre(n: int) -> list[Fraction]:
    """Coefficients (ascending) of the Legendre polynomial P_n, exactly."""
    p0, p1 = [Fraction(1)], [Fraction(0), Fraction(1)]
    if n == 0:
        return p0
    for k in range(1, n):
        xp = [Fraction(0), *p1]
        pm = p0 + [Fraction(0)] * (len(xp) - len(p0))
        p0, p1 = p1, [((2 * k + 1) * a - k * b) / (k + 1) for a, b in zip(xp, pm, strict=True)]
    return p1


def _moment(m: int) -> Fraction:
    return Fraction(0) if m % 2 else Fraction(2, m + 1)


def _solve_exact(rows: list[list[Fraction]], unknowns: int) -> list[Fraction]:
    """Solve a consistent rational system (augmented rows) by elimination."""
    basis: list[tuple[int, list[Fraction]]] = []
    for original in rows:
        r = original[:]
        for piv, pr in basis:
            if r[piv] != 0:
                factor = r[piv] / pr[piv]
                r = [a - factor * b for a, b in zip(r, pr, strict=True)]
        nonzero = [i for i in range(unknowns) if r[i] != 0]
        if nonzero:
            basis.append((nonzero[0], r))
        elif r[unknowns] != 0:
            msg = "inconsistent system"
            raise ArithmeticError(msg)
    if len(basis) != unknowns:
        msg = "singular system"
        raise ArithmeticError(msg)
    sol = [Fraction(0)] * unknowns
    for piv, r in sorted(basis, key=lambda t: -t[0]):
        rest = sum((r[i] * sol[i] for i in range(unknowns) if i != piv), Fraction(0))
        sol[piv] = (r[unknowns] - rest) / r[piv]
    return sol


def stieltjes(n: int) -> list[Fraction]:
    """Monic E_(n+1), orthogonal to x^k P_n for k = 0..n on [-1, 1], exactly (ascending)."""
    pn = legendre(n)
    top = n + 1

    def inner(j: int, k: int) -> Fraction:
        return sum((c * _moment(i + j + k) for i, c in enumerate(pn)), Fraction(0))

    js = [j for j in range(top) if (j - top) % 2 == 0]
    rows = [[inner(j, k) for j in js] + [-inner(top, k)] for k in range(top)]
    sol = _solve_exact(rows, len(js))
    coeffs = [Fraction(0)] * top + [Fraction(1)]
    for j, v in zip(js, sol, strict=True):
        coeffs[j] = v
    return coeffs


def _real_roots(coeffs: Sequence[Fraction]) -> list[Mp]:
    asc = [mpf(c.numerator) / c.denominator for c in coeffs]
    roots = polyroots(asc, maxsteps=2000, extraprec=2000, asc=True)
    return sorted((r.real for r in roots), key=float)


def _exact_weights(nodes: Sequence[Mp], count: int) -> list[Mp]:
    a = mp.matrix([[x**k for x in nodes] for k in range(count)])
    b = mp.matrix([mpf(_moment(k).numerator) / _moment(k).denominator for k in range(count)])
    return list(mp.lu_solve(a, b))


@dataclass(frozen=True)
class KronrodTable:
    """A Gauss-Kronrod pair on [-1, 1] as decimal strings (80 digits)."""

    n: int
    nodes: tuple[str, ...]  # 2n + 1 Kronrod nodes, ascending
    kronrod: tuple[str, ...]  # Kronrod weights
    gauss: tuple[str, ...]  # Gauss weights on the odd-indexed nodes


@cache
def kronrod_table(n: int) -> KronrodTable:
    """Compute the pair G_n K_(2n+1) (exact Stieltjes polynomial, roots at 80 digits)."""
    with mp.workdps(KRONROD_DPS):
        g = list(_real_roots(legendre(n)))
        e = list(_real_roots(stieltjes(n)))
        xs = sorted(g + e, key=float)
        wk = _exact_weights(xs, len(xs))
        wg = _exact_weights(g, n)
        return KronrodTable(
            n,
            tuple(mp.nstr(x, KRONROD_DPS) for x in xs),
            tuple(mp.nstr(w, KRONROD_DPS) for w in wk),
            tuple(mp.nstr(w, KRONROD_DPS) for w in wg),
        )


# ---------------------------------------------------------------- test integrals
@dataclass(frozen=True)
class Case:
    """One test integral of tests/vectors/quadrature.toml."""

    name: str
    a: Callable[[], Mp]
    b: Callable[[], Mp]
    f: Plain
    exact: Callable[[], Mp]
    point: PointF | None = None


def _c(v: object) -> Callable[[], Mp]:
    return lambda: mpf(v)


def _half_pi() -> Mp:
    return +(mp.pi / 2)


def _apsidal3_b() -> Mp:
    return 1 + mpf(2) ** -20


_DISC_C = Fraction(6004799503160661, 2**54)
_PEAK_C = Fraction(5, 16)


def _cases() -> dict[str, Case]:
    pi = mp.pi
    one, zero = _c(1), _c(0)
    disc = mpf(_DISC_C.numerator) / _DISC_C.denominator
    peak = mpf(_PEAK_C.numerator) / _PEAK_C.denominator
    width2 = mpf(2) ** -20
    cases = [
        Case("BJL01", zero, one, lambda t: t * mp.log1p(t), lambda: mpf(1) / 4),
        Case(
            "BJL02", zero, one, lambda t: t * t * mp.atan(t), lambda: (pi - 2 + 2 * mp.log(2)) / 12
        ),
        Case(
            "BJL03",
            zero,
            _half_pi,
            lambda t: mp.exp(t) * mp.cos(t),
            lambda: (mp.exp(pi / 2) - 1) / 2,
        ),
        Case(
            "BJL04",
            zero,
            one,
            lambda t: mp.atan(mp.sqrt(2 + t * t)) / ((1 + t * t) * mp.sqrt(2 + t * t)),
            lambda: 5 * pi**2 / 96,
        ),
        Case("BJL05", zero, one, lambda t: mp.sqrt(t) * mp.log(t), lambda: mpf(-4) / 9),
        Case(
            "BJL06",
            zero,
            one,
            lambda t: mp.sqrt((1 - t) * (1 + t)),
            lambda: pi / 4,
            lambda x, _da, db: mp.sqrt(db * (1 + x)),
        ),
        Case(
            "BJL07",
            zero,
            one,
            lambda t: mp.sqrt(t) / mp.sqrt((1 - t) * (1 + t)),
            lambda: 2 * mp.sqrt(pi) * mp.gamma(mpf(3) / 4) / mp.gamma(mpf(1) / 4),
            lambda x, _da, db: mp.sqrt(x) / mp.sqrt(db * (1 + x)),
        ),
        Case("BJL08", zero, one, lambda t: mp.log(t) ** 2, lambda: mpf(2)),
        Case("BJL09", zero, _half_pi, lambda u: mp.log(mp.sin(u)), lambda: -pi * mp.log(2) / 2),
        Case(
            "BJL10",
            zero,
            _half_pi,
            lambda u: mp.sqrt(mp.cos(u) / mp.sin(u)),
            lambda: pi * mp.sqrt(2) / 2,
        ),
        Case("BJL11", zero, lambda: INF, lambda t: 1 / (1 + t * t), lambda: pi / 2),
        Case("BJL12", zero, lambda: INF, lambda t: mp.exp(-t) / mp.sqrt(t), lambda: mp.sqrt(pi)),
        Case("BJL13", zero, lambda: INF, lambda t: mp.exp(-t * t / 2), lambda: mp.sqrt(pi / 2)),
        Case("BJL14", zero, lambda: INF, lambda t: mp.exp(-t) * mp.cos(t), lambda: mpf(1) / 2),
        Case(
            "APSIDAL1",
            one,
            _c(3),
            lambda x: 1 / mp.sqrt((x - 1) * (3 - x)),
            lambda: pi,
            lambda _x, da, db: 1 / mp.sqrt(da * db),
        ),
        Case(
            "APSIDAL2",
            one,
            _c(3),
            lambda x: 1 / (x * mp.sqrt((x - 1) * (3 - x))),
            lambda: pi / mp.sqrt(3),
            lambda x, da, db: 1 / (x * mp.sqrt(da * db)),
        ),
        Case(
            "APSIDAL3",
            one,
            _apsidal3_b,
            lambda x: 1 / (x * mp.sqrt((x - 1) * (_apsidal3_b() - x))),
            lambda: pi / mp.sqrt(_apsidal3_b()),
            lambda x, da, db: 1 / (x * mp.sqrt(da * db)),
        ),
        Case(
            "PEAK",
            zero,
            one,
            lambda x: 1 / ((x - peak) ** 2 + width2),
            lambda: 2**10 * (mp.atan(2**10 * (1 - peak)) + mp.atan(2**10 * peak)),
        ),
        Case(
            "OSC",
            zero,
            one,
            lambda x: mp.exp(x) * mp.cos(100 * x),
            lambda: ((mp.e * mp.cos(100) - 1) + 100 * mp.e * mp.sin(100)) / (1 + 10**4),
        ),
        Case("RUNGE", _c(-1), one, lambda x: 1 / (1 + 25 * x * x), lambda: 2 * mp.atan(5) / 5),
        Case("GAUSS2", lambda: -INF, lambda: INF, lambda x: mp.exp(-x * x), lambda: mp.sqrt(pi)),
        Case("DISC", zero, one, lambda x: mpf(1) if x >= disc else mpf(0), lambda: 1 - disc),
    ]
    return {c.name: c for c in cases}


BUDGET = 100  # the caller's budget of the QUAD-*-BUDGET-* rows


def _bump() -> Case:
    """Return the blind bump exp(-((x - 5/16)/2^-20)^2/2) on [-1, 1] (BLIND-BUMP rows)."""
    centre = mpf(_PEAK_C.numerator) / _PEAK_C.denominator
    sigma = mpf(2) ** -20
    return Case(
        "BUMP",
        _c(-1),
        _c(1),
        lambda x: mp.exp(-(((x - centre) / sigma) ** 2) / 2),
        lambda: sigma * mp.sqrt(2 * mp.pi),
    )


SINGULAR = frozenset(
    {"BJL05", "BJL06", "BJL07", "BJL08", "BJL09", "BJL10", "BJL12",
     "APSIDAL1", "APSIDAL2", "APSIDAL3"}
)  # fmt: skip


# ---------------------------------------------------------------- the problem in pieces
@dataclass(frozen=True)
class Piece:
    """A finite piece of the integration variable: 'fin' [a, b], or 's' in (0, 1] for a ray."""

    kind: str  # "fin", "ray+" (x = a + (1 - s)/s) or "ray-" (x = a - (1 - s)/s)
    a: Mp
    b: Mp
    half: Mp  # H = b/2 - a/2, finite for any finite ends (ADR-0010, as ADR-0009)

    @property
    def length(self) -> Mp:
        """2H, used only as the root segment's upper offset."""
        return 2 * self.half

    def far(self, u: Mp) -> Mp:
        """Distance to the far end, (H - u) + H, never forming b - a."""
        return (self.half - u) + self.half


def _round53(v: Mp) -> Mp:
    """Round v to the nearest binary64 number (ties to even, subnormals included)."""
    if v == 0:
        return v
    with mp.workprec(53):
        r = +v
    if abs(r) < mpf(2) ** -1022:
        quantum = mpf(2) ** -1074
        with mp.workprec(2000):
            r = mp.nint(v / quantum) * quantum
    return r


def represent(v: Mp, precision: str) -> Mp:
    """Return the abscissa as the backend holds it: binary64, or the nearest double-word.

    In double-double a plain closure's node is cut when this double-word equals the end (ADR-0010).
    For an end with a zero low word, two_sum keeps d in the low word (to 53 bits) until d
    underflows; for an end with a non-zero low word (FRAC_PI_2) the cut comes once d is below about
    half an ulp of that low word.
    """
    with mp.workprec(4000):
        exact = +v
        hi = _round53(exact)
        if precision == "F64":
            return hi
        return hi + _round53(exact - hi)


class Problem:
    """The integrand with an evaluation counter, split into pieces (ADR-0010, F1)."""

    def __init__(self, case: Case, cfg: Config, use_point: bool, stop_at_end: bool) -> None:
        """Split [a, b] of ``case`` into pieces."""
        self.case, self.cfg = case, cfg
        self.use_point, self.stop_at_end = use_point, stop_at_end
        self.evaluations = 0
        self.cut = False  # a plain sweep stopped at a resolved end (tanh-sinh)
        a, b = case.a(), case.b()
        if a != -INF and b != INF:
            self.pieces = [Piece("fin", a, b, b / 2 - a / 2)]
        elif a != -INF:
            self.pieces = [Piece("ray+", a, INF, mpf(1) / 2)]
        else:
            half = mpf(1) / 2
            self.pieces = [Piece("ray-", mpf(0), INF, half), Piece("ray+", mpf(0), INF, half)]

    def is_cut(self, p: Piece, to_a: Mp, to_b: Mp) -> bool:
        """Whether a plain closure's abscissa is not distinct from an end (the sweep stops)."""
        if p.kind != "fin" or self.use_point or not self.stop_at_end:
            return False
        with mp.workprec(4000):
            exact = p.a + to_a if to_a <= to_b else p.b - to_b
        x = represent(exact, self.cfg.precision)
        return bool(x <= p.a or x >= p.b)

    def call(self, p: Piece, to_a: Mp, to_b: Mp) -> Mp | None:
        """Evaluate at distances (to_a, to_b) from the piece's ends; None ends a plain sweep."""
        point = self.case.point if self.use_point else None
        if p.kind == "fin":
            if self.is_cut(p, to_a, to_b):
                return None
            with mp.workprec(4000):
                exact = p.a + to_a if to_a <= to_b else p.b - to_b
            x = represent(exact, self.cfg.precision)
            self.evaluations += 1
            return point(x, to_a, to_b) if point is not None else self.case.f(x)
        self.evaluations += 1
        off = to_b / to_a  # (1 - s)/s from s = to_a and 1 - s = to_b
        with mp.workprec(4000):
            exact = p.a + off if p.kind == "ray+" else p.a - off
        x = represent(exact, self.cfg.precision)
        jac = 1 / (to_a * to_a)
        if point is not None and p.kind == "ray+":
            return point(x, off, INF) * jac
        return self.case.f(x) * jac


@dataclass(frozen=True)
class Run:
    """One registered run of the model."""

    termination: str
    evaluations: int
    segments_or_level: int
    err_over_tau: Mp
    est_over_err: Mp


@dataclass(frozen=True)
class Config:
    """Precision, tolerance and limits of a run."""

    precision: str
    rel: Mp
    capacity: int = DEFAULT_CAPACITY
    max_evals: int = 0  # 0: the default, the method's guaranteed bound

    @property
    def eps(self) -> Mp:
        """EPSILON of the modelled backend."""
        return mpf(2) ** -EPS_BITS[self.precision]

    def tau(self, value: Mp) -> Mp:
        """Tolerance in force: abs' + rel'|I_hat| with abs = 0."""
        return mpf(2) ** ABS_FLOOR_EXP + max(self.rel, 4 * self.eps) * abs(value)


# ---------------------------------------------------------------- Gauss-Kronrod driver
@dataclass
class Segment:
    """Offsets [u0, u1] from the origin end ('R' root, 'A' left, 'B' right) of a piece."""

    piece: Piece
    origin: str
    u0: Mp
    u1: Mp
    k: Mp = 0
    err: Mp = 0
    diff: Mp = 0
    rho: Mp = 0


def _node_distances(s: Segment, x: Mp, c: Mp, hw: Mp) -> tuple[Mp, Mp]:
    p = s.piece
    if s.origin == "R":
        if x < 0:
            return hw * c, p.far(hw * c)
        if x > 0:
            return p.far(hw * c), hw * c
        return hw, p.far(hw)
    d = s.u0 + hw * c if x < 0 else (s.u1 - hw * c if x > 0 else s.u0 / 2 + s.u1 / 2)
    return (d, p.far(d)) if s.origin == "A" else (p.far(d), d)


def _apply_pair(problem: Problem, s: Segment, n: int, eps: Mp) -> None:
    table = kronrod_table(n)
    xs = [mpf(v) for v in table.nodes]
    wk = [mpf(v) for v in table.kronrod]
    wg = [mpf(v) for v in table.gauss]
    hw = s.u1 / 2 - s.u0 / 2
    k = g = asum = mpf(0)
    for i, (x, w) in enumerate(zip(xs, wk, strict=True)):
        to_a, to_b = _node_distances(s, x, 1 - abs(x), hw)
        v = problem.call(s.piece, to_a, to_b)
        if v is None:  # unreachable: the driver never stops a sweep
            msg = "no value"
            raise ArithmeticError(msg)
        k += w * v
        asum += w * abs(v)
        if i % 2 == 1:
            g += wg[i // 2] * v
    s.k, s.diff = hw * k, abs(hw * k - hw * g)
    s.rho = (len(xs) + 2) * eps * hw * asum
    s.err = s.diff + s.rho


def _resolution_limit(problem: Problem, s: Segment, eps: Mp) -> Mp:
    p = s.piece
    if p.kind == "fin" and not problem.use_point:
        if s.origin == "R":
            pos = max(abs(p.a), abs(p.b))
        elif s.origin == "A":
            pos = max(abs(p.a + s.u0), abs(p.a + s.u1))
        else:
            pos = max(abs(p.b - s.u0), abs(p.b - s.u1))
        return RESOLUTION_FACTOR * eps * pos
    return RESOLUTION_FACTOR * eps * s.u0


_ORIGIN_RANK = {"R": 0, "A": 1, "B": 2}


def _priority(problem: Problem, s: Segment) -> tuple[Mp, int, int, Mp]:
    """Return the heap order key of ADR-0010 (the larger key is bisected first).

    The larger estimate; on equal estimates the lower piece, then the segment measured from the
    lower end ('A' before 'B'; the whole piece 'R' first), then the smaller offset.
    """
    return (s.err, -problem.pieces.index(s.piece), -_ORIGIN_RANK[s.origin], -s.u0)


def _stop_reason(problem: Problem, top: Segment, segs: int, cfg: Config) -> str | None:
    hw = top.u1 / 2 - top.u0 / 2
    if top.diff <= top.rho:
        return "RoundoffLimited"
    if hw <= _resolution_limit(problem, top, cfg.eps) or hw < mpf(2) ** RESOLUTION_FLOOR_EXP:
        return "IntervalResolution"
    if segs >= cfg.capacity:
        return "CapacityExhausted"
    rule = 2 * GK_PAIR[cfg.precision] + 1
    if cfg.max_evals and problem.evaluations + 2 * rule > cfg.max_evals:
        return "EvaluationBudget"
    return None


def gauss_kronrod(case: Case, cfg: Config, use_point: bool) -> tuple[Run, Mp, Mp]:
    """Run the adaptive Gauss-Kronrod model; returns the run, the value and the estimate."""
    n = GK_PAIR[cfg.precision]
    problem = Problem(case, cfg, use_point, stop_at_end=False)
    segs: list[Segment] = []
    for p in problem.pieces:
        s = Segment(p, "R", mpf(0), p.length)
        _apply_pair(problem, s, n, cfg.eps)
        segs.append(s)
    while True:
        value = mp.fsum(s.k for s in segs)
        est = mp.fsum(s.err for s in segs)
        if est <= cfg.tau(value):
            return _finish("Converged", problem, len(segs), value, est)
        top = max(segs, key=lambda s: _priority(problem, s))
        reason = _stop_reason(problem, top, len(segs), cfg)
        if reason is not None:
            return _finish(reason, problem, len(segs), value, est)
        segs.remove(top)
        if top.origin == "R":
            half = top.piece.half
            kids = [Segment(top.piece, "A", mpf(0), half), Segment(top.piece, "B", mpf(0), half)]
        else:
            mid = top.u0 / 2 + top.u1 / 2
            kids = [Segment(top.piece, top.origin, top.u0, mid),
                    Segment(top.piece, top.origin, mid, top.u1)]  # fmt: skip
        for kid in kids:
            _apply_pair(problem, kid, n, cfg.eps)
            segs.append(kid)


def _finish(reason: str, problem: Problem, count: int, value: Mp, est: Mp) -> tuple[Run, Mp, Mp]:
    tau = problem.cfg.tau(value)
    with mp.workprec(256):
        err = abs(value - problem.case.exact())
        ratio = est / err if err else INF
        return Run(reason, problem.evaluations, count, err / tau, ratio), value, est


# ---------------------------------------------------------------- tanh-sinh
def _ts_node(t: Mp) -> tuple[Mp, Mp, Mp]:
    """Complement 1 - |x|, weight and q = exp(-pi sinh|t|) of the node t."""
    e = mp.exp(abs(t))
    half_pi = mp.pi / 2
    q = mp.exp(-2 * half_pi * ((e - 1 / e) / 2))
    weight = half_pi * ((e + 1 / e) / 2) * 4 * q / (1 + q) ** 2
    return 2 * q / (1 + q), weight, q


def _ts_term(problem: Problem, p: Piece, t: Mp) -> Mp | None:
    hw = p.half
    if t == 0:
        comp, weight, to_a, to_b = mpf(1), mp.pi / 2, hw, p.far(hw)
    else:
        comp, weight, _ = _ts_node(t)
        d = hw * comp
        to_a, to_b = (p.far(d), d) if t > 0 else (d, p.far(d))
    v = problem.call(p, to_a, to_b)
    return None if v is None else hw * weight * v


def _ts_sweep(problem: Problem, p: Piece, h: Mp, first: int, step: int) -> Iterator[Mp | bool]:
    """Terms of one side's sweep, outwards; ends at q < EPSILON^2 or at a resolved end.

    After each side's terms a bool says whether that side was cut at a resolved end.
    """
    eps = problem.cfg.eps
    for sign in (1, -1):
        k = first
        cut = False
        while _ts_node(sign * k * h)[2] >= eps * eps:
            v = _ts_term(problem, p, sign * k * h)
            if v is None:
                problem.cut = cut = True
                break
            yield v
            k += step
        yield cut  # side separator (outermost term follows the previous yield)


def _ts_level_count(problem: Problem, h: Mp, level: int) -> int:
    """Nodes a level would evaluate, found without evaluating f (q test and end test only)."""
    eps = problem.cfg.eps
    count = 0
    for p in problem.pieces:
        count += 1 if level == 0 else 0
        for sign in (1, -1):
            k = 1
            while _ts_node(sign * k * h)[2] >= eps * eps:
                d = p.half * _ts_node(sign * k * h)[0]
                to_a, to_b = (p.far(d), d) if sign > 0 else (d, p.far(d))
                if problem.is_cut(p, to_a, to_b):
                    break
                count += 1
                k += 1 if level == 0 else 2
    return count


def tanh_sinh(case: Case, cfg: Config, use_point: bool) -> tuple[Run, Mp, Mp]:
    """Run the tanh-sinh model; returns the run, the value and the estimate."""
    problem = Problem(case, cfg, use_point, stop_at_end=True)
    sums = [mpf(0)] * len(problem.pieces)
    asums = [mpf(0)] * len(problem.pieces)
    previous = None
    value = est = mpf(0)
    for level in range(MAX_LEVEL[cfg.precision] + 1):
        h = mpf(2) ** -level
        if cfg.max_evals and problem.evaluations + _ts_level_count(problem, h, level) > (
            cfg.max_evals
        ):
            return _finish("EvaluationBudget", problem, level - 1, value, est)
        edge = cut_edge = mpf(0)
        for i, p in enumerate(problem.pieces):
            if level == 0:
                v = _ts_term(problem, p, mpf(0))
                if v is None:  # the center is never at an end
                    msg = "no value"
                    raise ArithmeticError(msg)
                sums[i] += v
                asums[i] += abs(v)
            last = mpf(0)
            for v in _ts_sweep(problem, p, h, 1, 1 if level == 0 else 2):
                if isinstance(v, bool):
                    edge += h * last
                    if v:
                        cut_edge += h * last
                    last = mpf(0)
                    continue
                sums[i] += v
                asums[i] += abs(v)
                last = abs(v)
        value = mp.fsum(h * s for s in sums)
        if previous is not None:
            est = abs(value - previous) + edge + TS_ROUNDING * cfg.eps * h * mp.fsum(asums)
            if level >= MIN_LEVEL and est <= cfg.tau(value):
                return _finish("Converged", problem, level, value, est)
        else:
            est = INF  # level 0 has no estimate: a stop right after it reports +inf (ADR-0010)
        previous = value
    # A cut sweep is the reason only when the outermost terms of the cut sides alone exceed tau
    # (ADR-0010); the uncut sides' terms are not summed.
    resolved = problem.cut and cut_edge > problem.cfg.tau(value)
    reason = "IntervalResolution" if resolved else "LevelLimit"
    return _finish(reason, problem, MAX_LEVEL[cfg.precision], value, est)


# ---------------------------------------------------------------- Gauss-Legendre (binary64)
def _legendre_f64(n: int, x: float) -> tuple[float, float]:
    p0, p1 = 1.0, x
    for k in range(1, n):
        p0, p1 = p1, ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
    return p1, n * (p0 - x * p1) / ((1 - x) * (1 + x))


def gauss_legendre_f64(n: int) -> list[tuple[float, float]]:
    """Positive nodes and weights by Newton on P_n in binary64 floats (ADR-0010)."""
    out = []
    for j in range(1, n // 2 + 1):
        x = math.cos(math.pi * (j - 0.25) / (n + 0.5))
        for _ in range(100):
            p, dp = _legendre_f64(n, x)
            dx = p / dp
            x -= dx
            if abs(dx) <= 2 * 2.0**-52 * abs(x):
                p, dp = _legendre_f64(n, x)
                x -= p / dp
                break
        _, dp = _legendre_f64(n, x)
        out.append((x, 2 / ((1 - x) * (1 + x) * dp * dp)))
    return out


def gauss_legendre_errors(n: int) -> tuple[Mp, Mp]:
    """Largest node error / EPSILON and weight relative error / EPSILON of the binary64 model."""
    eps = mpf(2) ** -52
    with mp.workdps(50):
        worst_x = worst_w = mpf(0)
        for j, (x, w) in enumerate(gauss_legendre_f64(n), start=1):
            r = mp.cos(mp.pi * (j - mpf(1) / 4) / (n + mpf(1) / 2))
            for _ in range(100):
                dr = mp.legendre(n, r) / (n * (r * mp.legendre(n, r) - mp.legendre(n - 1, r)))
                dr *= r * r - 1
                r -= dr
                if abs(dr) < mpf(10) ** -45:
                    break
            dp = n * (r * mp.legendre(n, r) - mp.legendre(n - 1, r)) / (r * r - 1)
            wr = 2 / ((1 - r) * (1 + r) * dp * dp)
            worst_x = max(worst_x, abs(mpf(x) - r) / eps)
            worst_w = max(worst_w, abs(mpf(w) - wr) / wr / eps)
        return worst_x, worst_w


_GL_RULE_CASES: dict[str, tuple[Callable[[float], float], float, float, str]] = {
    "POLY": (lambda t: t**38, -1.0, 1.0, "POLY"),
    "BJL01": (lambda t: t * math.log1p(t), 0.0, 1.0, "BJL01"),
    "BJL02": (lambda t: t * t * math.atan(t), 0.0, 1.0, "BJL02"),
    "BJL03": (lambda t: math.exp(t) * math.cos(t), 0.0, math.pi / 2, "BJL03"),
    "BJL04": (
        lambda t: math.atan(math.sqrt(2 + t * t)) / ((1 + t * t) * math.sqrt(2 + t * t)),
        0.0,
        1.0,
        "BJL04",
    ),
}


def gauss_legendre_rule_error(name: str, n: int = 20) -> Mp:
    """|S - I| / (EPSILON int|f|) of one binary64 n-point rule on a positive test integrand."""
    f, a, b, key = _GL_RULE_CASES[name]
    nodes = gauss_legendre_f64(n)
    c, hw = a / 2 + b / 2, b / 2 - a / 2
    total = 0.0
    for x, w in nodes:
        total += w * f(c - hw * x) + w * f(c + hw * x)
    total *= hw
    with mp.workdps(50):
        exact = mpf(2) / 39 if key == "POLY" else _cases()[key].exact()
        return abs(mpf(total) - exact) / (abs(exact) * mpf(2) ** -52)


# ---------------------------------------------------------------- registered runs
@dataclass(frozen=True)
class Registered:
    """A registered run: the vector id prefix and how to run it."""

    run_id: str
    method: str  # "gk" or "ts"
    case: str
    precision: str
    use_point: bool
    capacity: int
    max_evals: int = 0


def registered_runs() -> list[Registered]:
    """Every calibrated run of tests/vectors/quadrature.toml, in file order."""
    cases = _cases()
    runs = []
    for prec in ("F64", "DD"):
        for name, case in cases.items():
            point = case.point is not None
            cap = CALLER_CAPACITY if (prec == "DD" and name in SINGULAR) else DEFAULT_CAPACITY
            runs.append(Registered(f"QUAD-{prec}-{name}-GK", "gk", name, prec, point, cap))
            runs.append(Registered(f"QUAD-{prec}-{name}-TS", "ts", name, prec, point, 0))
        for name in ("APSIDAL1", "BJL07"):
            cap = CALLER_CAPACITY if prec == "DD" else DEFAULT_CAPACITY
            runs.append(Registered(f"QUAD-{prec}-{name}-GKPLAIN", "gk", name, prec, False, cap))
            runs.append(Registered(f"QUAD-{prec}-{name}-TSPLAIN", "ts", name, prec, False, 0))
    runs.append(Registered("QUAD-DD-APSIDAL1-GK256", "gk", "APSIDAL1", "DD", True, 256))
    for prec in ("F64", "DD"):  # behaviour rows: the blind bump and a caller's budget
        for m in ("gk", "ts"):
            tag = m.upper()
            runs.append(Registered(f"QUAD-{prec}-BLIND-BUMP-{tag}", m, "BUMP", prec, False, 256))
            runs.append(
                Registered(f"QUAD-{prec}-BUDGET-{tag}", m, "PEAK", prec, False, 256, BUDGET)
            )
    return runs


def execute(reg: Registered) -> Run:
    """Run one registered configuration at its working precision."""
    case = _cases()[reg.case] if reg.case != "BUMP" else _bump()
    with mp.workprec(PREC[reg.precision]):
        cap = reg.capacity or DEFAULT_CAPACITY
        cfg = Config(reg.precision, mpf(REL[reg.precision]), cap, reg.max_evals)
        if reg.method == "gk":
            run, _, _ = gauss_kronrod(case, cfg, reg.use_point)
        else:
            run, _, _ = tanh_sinh(case, cfg, reg.use_point)
    return run


def format_run(reg: Registered, run: Run) -> str:
    """One output line: id, termination, evaluations, segments or level, ratios."""
    return (
        f"{reg.run_id} termination={run.termination} evaluations={run.evaluations} "
        f"{'segments' if reg.method == 'gk' else 'level'}={run.segments_or_level} "
        f"err/tau={mp.nstr(run.err_over_tau, 3)} est/err={mp.nstr(run.est_over_err, 3)}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Print the calibration table (all registered runs, or those whose id contains --only)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--only", default="", help="run only ids containing this substring")
    parser.add_argument("--gauss-legendre", action="store_true", help="print GL node errors")
    args = parser.parse_args(argv)
    if args.gauss_legendre:
        for n in (5, 10, 20, 40, 64, 100, 128):
            ex, ew = gauss_legendre_errors(n)
            sys.stdout.write(f"GL n={n} node/EPS={mp.nstr(ex, 3)} weight/EPS={mp.nstr(ew, 3)}\n")
        for name in _GL_RULE_CASES:
            err = gauss_legendre_rule_error(name)
            sys.stdout.write(f"GL20 {name} err/(EPS int|f|)={mp.nstr(err, 3)}\n")
        return 0
    for reg in registered_runs():
        if args.only in reg.run_id:
            sys.stdout.write(format_run(reg, execute(reg)) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
