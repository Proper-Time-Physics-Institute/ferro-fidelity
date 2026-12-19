# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Test problems of ADR-0012 and their references (ROADMAP 10.1; NUM-030 to NUM-032, TST-006).

Every problem is stated in mathematical terms (ADR-0001 as amended 2026-12-13: nothing
astrodynamical). Every input (t0, t_end, y0, parameters) is a binary64 value, so the f64 and
double-double runs of ROADMAP 10.3 integrate exactly the problem the reference solves. The
right-hand sides are written once, for mpmath numbers, and serve both the references (at 256
and 384 bits) and the calibration model (:mod:`vectors_gen.ode_model`, at 53 and 106 bits).

Families:

* **Closed forms** (``odefun_reference = False``): the harmonic oscillator HO (y'' = -omega^2 y
  as a first-order system, with its state-transition matrix, d y / d omega and zero crossings in
  closed form; Hamiltonian, so det Phi = 1), a linear system LIN3 y' = A y with closed-form
  exp(A t) (mpmath ``expm``), and three scalar problems: SQR y' = -2 t y^2 (y = 1/(1 + t^2)),
  ECOS y' = y cos t (y = exp(sin t), crossings of y = 2 at asin(ln 2) + 2 k pi and
  pi - asin(ln 2) + 2 k pi) and LOGI y' = y (1 - y) (logistic; y = 3/4 at t = ln 3).
* **Nonlinear problems without a closed form** (``odefun_reference = True``), each stated by
  its own literature and with parameters, spans and initial values chosen **here**: LORENZ
  (Lorenz 1963, sigma = 10, rho = 28, beta = 8/3 rounded to binary64, over a short span),
  BRUSSEL (the two-component Brusselator of Prigogine & Lefever 1968, A = 1, B = 3) and RIGID
  (Euler's equations of a free rigid body). ADR-0012 recalled these, with the Arenstorf orbit
  and the Pleiades, as the problems of Hairer, Norsett & Wanner I's numerical comparisons; that
  list was never checked against the book, so these problems do **not** claim to be HNW I's
  published problems (renamed in ROADMAP 10.2 from the names HNW I uses for its own problems).
  The Arenstorf orbit and the Pleiades are **not** included: both are orbit problems, which
  ADR-0012 keeps with the consumer. Their references come from mpmath's ``odefun`` (Taylor
  series; BSD-3-Clause, used as a black box).

References: a closed form where one exists, else ``odefun``; each at 256 bits and again at 384
bits, and generation fails unless both round to the same 45 significant digits (ADR-0008's
rule). For the closed-form problems, ``odefun`` is used as an independent cross-check of the
closed form itself (:func:`closed_form_crosscheck`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from mpmath import asin, cos, exp, expm, log, matrix, mp, mpf, nstr, odefun, pi, sin

Num = Any
Vec = list[Num]
Rhs = Callable[[Num, Vec], Vec]

REF_PREC = 256
REF_CHECK_PREC = 384
REF_DIGITS = 45


def _f(x: float) -> Fraction:
    """Return a binary64 value, exactly."""
    return Fraction(x)


def _m(x: Fraction) -> Num:
    """Return an exact Fraction as an mpf at the current precision (binary64 inputs are exact)."""
    return mpf(x.numerator) / x.denominator


@dataclass(frozen=True)
class Event:
    """A switching function g(t, y) with its closed-form crossings in (t0, t_end]."""

    name: str
    g: Callable[[Num, Vec], Num]
    direction: int  # +1 rising, -1 falling, 0 both
    crossings: Callable[[], list[tuple[Num, int]]]  # (time, direction), at mp precision


@dataclass(frozen=True)
class Problem:
    """An initial-value problem y' = f(t, y), y(t0) = y0, on [t0, t_end]."""

    pid: str
    description: str
    source: str
    odefun_reference: bool  # no closed form: the reference is mpmath's odefun
    t0: Fraction
    t_end: Fraction
    y0: tuple[Fraction, ...]
    rhs: Rhs
    exact: Callable[[Num], Vec] | None = None
    jac: Callable[[Num, Vec], list[Vec]] | None = None  # df/dy, row-major n x n
    dfdp: Callable[[Num, Vec], Vec] | None = None  # df/dp for one parameter p
    stm: Callable[[Num], list[Vec]] | None = None  # closed-form Phi(t, t0)
    sens: Callable[[Num], Vec] | None = None  # closed-form dy/dp
    hamiltonian: bool = False
    events: tuple[Event, ...] = field(default_factory=tuple)

    @property
    def dim(self) -> int:
        """The dimension n."""
        return len(self.y0)


# ---------------------------------------------------------------------------------- HO
OMEGA = Fraction(1)
HO_T_END = Fraction(10)


def _ho_rhs(t: Num, y: Vec) -> Vec:
    w = _m(OMEGA)
    return [y[1], -w * w * y[0]]


def _ho_exact(t: Num) -> Vec:
    w = _m(OMEGA)
    return [cos(w * t), -w * sin(w * t)]


def _ho_jac(t: Num, y: Vec) -> list[Vec]:
    w = _m(OMEGA)
    return [[mpf(0), mpf(1)], [-w * w, mpf(0)]]


def _ho_dfdp(t: Num, y: Vec) -> Vec:
    return [mpf(0), -2 * _m(OMEGA) * y[0]]


def _ho_stm(t: Num) -> list[Vec]:
    w = _m(OMEGA)
    c, s = cos(w * t), sin(w * t)
    return [[c, s / w], [-w * s, c]]


def _ho_sens(t: Num) -> Vec:
    w = _m(OMEGA)
    return [-t * sin(w * t), -sin(w * t) - w * t * cos(w * t)]


def _ho_crossings() -> list[tuple[Num, int]]:
    # y = cos(t) (omega = 1) vanishes at pi/2 + k pi; falling for even k, rising for odd k.
    out = []
    k = 0
    while pi / 2 + k * pi <= _m(HO_T_END):
        out.append((pi / 2 + k * pi, -1 if k % 2 == 0 else 1))
        k += 1
    return out


# ---------------------------------------------------------------------------------- LIN3
# A non-normal matrix with a complex pair -1/2 +- 2i and a real eigenvalue -1/4; binary64 exact.
LIN3_A = (
    (Fraction(-1, 2), Fraction(2), Fraction(1)),
    (Fraction(-2), Fraction(-1, 2), Fraction(3, 4)),
    (Fraction(0), Fraction(0), Fraction(-1, 4)),
)
LIN3_T_END = Fraction(5)


def _lin3_matrix() -> Num:
    return matrix([[_m(x) for x in row] for row in LIN3_A])


def _lin3_rhs(t: Num, y: Vec) -> Vec:
    return [sum((_m(a) * yj for a, yj in zip(row, y, strict=True)), mpf(0)) for row in LIN3_A]


def _lin3_stm(t: Num) -> list[Vec]:
    e = expm(_lin3_matrix() * t)
    return [[e[i, j] for j in range(3)] for i in range(3)]


def _lin3_exact(t: Num) -> Vec:
    phi = _lin3_stm(t)
    y0 = [_m(v) for v in LIN3_Y0]
    return [sum((p * v for p, v in zip(row, y0, strict=True)), mpf(0)) for row in phi]


def _lin3_jac(t: Num, y: Vec) -> list[Vec]:
    return [[_m(a) for a in row] for row in LIN3_A]


LIN3_Y0 = (Fraction(1), Fraction(0), Fraction(1))


# ---------------------------------------------------------------------------------- scalars
def _sqr_rhs(t: Num, y: Vec) -> Vec:
    return [-2 * t * y[0] * y[0]]


def _sqr_exact(t: Num) -> Vec:
    return [1 / (1 + t * t)]


def _sqr_jac(t: Num, y: Vec) -> list[Vec]:
    return [[-4 * t * y[0]]]


def _ecos_rhs(t: Num, y: Vec) -> Vec:
    return [y[0] * cos(t)]


def _ecos_exact(t: Num) -> Vec:
    return [exp(sin(t))]


def _ecos_jac(t: Num, y: Vec) -> list[Vec]:
    return [[cos(t)]]


ECOS_T_END = Fraction(10)


def _ecos_crossings() -> list[tuple[Num, int]]:
    # exp(sin t) = 2 <=> sin t = ln 2: rising at asin(ln 2) + 2 k pi, falling at pi - asin(ln 2).
    base = asin(log(2))
    out = []
    for k in range(4):
        out.append((base + 2 * k * pi, 1))
        out.append((pi - base + 2 * k * pi, -1))
    return sorted((t, d) for t, d in out if t <= _m(ECOS_T_END))


def _logi_rhs(t: Num, y: Vec) -> Vec:
    return [y[0] * (1 - y[0])]


def _logi_exact(t: Num) -> Vec:
    return [1 / (1 + exp(-t))]


def _logi_jac(t: Num, y: Vec) -> list[Vec]:
    return [[1 - 2 * y[0]]]


# ---------------------------------------------------------------------------------- odefun
LORENZ_SIGMA = Fraction(10)
LORENZ_RHO = Fraction(28)
LORENZ_BETA = _f(8 / 3)  # 8/3 rounded to binary64: the problem integrated in every precision


def _lorenz_rhs(t: Num, y: Vec) -> Vec:
    s, r, b = _m(LORENZ_SIGMA), _m(LORENZ_RHO), _m(LORENZ_BETA)
    return [s * (y[1] - y[0]), y[0] * (r - y[2]) - y[1], y[0] * y[1] - b * y[2]]


def _lorenz_jac(t: Num, y: Vec) -> list[Vec]:
    s, r, b = _m(LORENZ_SIGMA), _m(LORENZ_RHO), _m(LORENZ_BETA)
    return [[-s, s, mpf(0)], [r - y[2], mpf(-1), -y[0]], [y[1], y[0], -b]]


def _brussel_rhs(t: Num, y: Vec) -> Vec:
    return [1 + y[0] * y[0] * y[1] - 4 * y[0], 3 * y[0] - y[0] * y[0] * y[1]]


def _brussel_jac(t: Num, y: Vec) -> list[Vec]:
    return [[2 * y[0] * y[1] - 4, y[0] * y[0]], [3 - 2 * y[0] * y[1], -y[0] * y[0]]]


RIGID_I = (Fraction(1, 2), Fraction(2), Fraction(3))


def _rigid_rhs(t: Num, y: Vec) -> Vec:
    i1, i2, i3 = (_m(v) for v in RIGID_I)
    return [
        (i2 - i3) / i1 * y[1] * y[2],
        (i3 - i1) / i2 * y[2] * y[0],
        (i1 - i2) / i3 * y[0] * y[1],
    ]


def _rigid_jac(t: Num, y: Vec) -> list[Vec]:
    i1, i2, i3 = (_m(v) for v in RIGID_I)
    p, q, r = (i2 - i3) / i1, (i3 - i1) / i2, (i1 - i2) / i3
    return [
        [mpf(0), p * y[2], p * y[1]],
        [q * y[2], mpf(0), q * y[0]],
        [r * y[1], r * y[0], mpf(0)],
    ]


LORENZ_SOURCE = (
    "Lorenz, E. N. 1963, Deterministic nonperiodic flow, J. Atmos. Sci. 20, 130-141 (the system "
    "and sigma = 10, rho = 28, beta = 8/3); span and initial values chosen in ROADMAP 10.1"
)
BRUSSEL_SOURCE = (
    "Prigogine, I. & Lefever, R. 1968, Symmetry breaking instabilities in dissipative systems II, "
    "J. Chem. Phys. 48, 1695-1700 (the Brusselator); A = 1, B = 3, span and initial values chosen "
    "in ROADMAP 10.1"
)
RIGID_SOURCE = (
    "Euler's equations of a torque-free rigid body (any mechanics text); moments of inertia, span "
    "and initial values chosen in ROADMAP 10.1"
)

PROBLEMS: tuple[Problem, ...] = (
    Problem(
        "HO",
        "harmonic oscillator y'' = -omega^2 y, omega = 1, as (y, y')",
        "closed form",
        False,
        Fraction(0),
        HO_T_END,
        (Fraction(1), Fraction(0)),
        _ho_rhs,
        _ho_exact,
        _ho_jac,
        _ho_dfdp,
        _ho_stm,
        _ho_sens,
        True,
        (Event("HO-Y0", lambda t, y: y[0], 0, _ho_crossings),),
    ),
    Problem(
        "LIN3",
        "y' = A y, A non-normal 3x3 (eigenvalues -1/2 +- 2i, -1/4)",
        "closed form expm",
        False,
        Fraction(0),
        LIN3_T_END,
        LIN3_Y0,
        _lin3_rhs,
        _lin3_exact,
        _lin3_jac,
        None,
        _lin3_stm,
    ),
    Problem(
        "SQR",
        "y' = -2 t y^2, y(0) = 1; y = 1/(1 + t^2)",
        "closed form",
        False,
        Fraction(0),
        Fraction(4),
        (Fraction(1),),
        _sqr_rhs,
        _sqr_exact,
        _sqr_jac,
    ),
    Problem(
        "ECOS",
        "y' = y cos t, y(0) = 1; y = exp(sin t)",
        "closed form",
        False,
        Fraction(0),
        ECOS_T_END,
        (Fraction(1),),
        _ecos_rhs,
        _ecos_exact,
        _ecos_jac,
        events=(Event("ECOS-Y2", lambda t, y: y[0] - 2, 0, _ecos_crossings),),
    ),
    Problem(
        "LOGI",
        "y' = y (1 - y), y(0) = 1/2; y = 1/(1 + exp(-t))",
        "closed form",
        False,
        Fraction(0),
        Fraction(10),
        (Fraction(1, 2),),
        _logi_rhs,
        _logi_exact,
        _logi_jac,
        events=(Event("LOGI-Y34", lambda t, y: y[0] - mpf(3) / 4, 1, lambda: [(log(3), 1)]),),
    ),
    Problem(
        "LORENZ",
        "Lorenz, sigma 10, rho 28, beta binary64(8/3), y0 (-8, 8, 27), t in [0, 1]",
        LORENZ_SOURCE,
        True,
        Fraction(0),
        Fraction(1),
        (Fraction(-8), Fraction(8), Fraction(27)),
        _lorenz_rhs,
        None,
        _lorenz_jac,
    ),
    Problem(
        "BRUSSEL",
        "Brusselator y1' = 1 + y1^2 y2 - 4 y1, y2' = 3 y1 - y1^2 y2, y0 (3/2, 3)",
        BRUSSEL_SOURCE,
        True,
        Fraction(0),
        Fraction(10),
        (Fraction(3, 2), Fraction(3)),
        _brussel_rhs,
        None,
        _brussel_jac,
    ),
    Problem(
        "RIGID",
        "free rigid body, I = (1/2, 2, 3), y0 (1, 0, 7/8), unforced",
        RIGID_SOURCE,
        True,
        Fraction(0),
        Fraction(10),
        (Fraction(1), Fraction(0), Fraction(7, 8)),
        _rigid_rhs,
        None,
        _rigid_jac,
    ),
)
BY_ID = {p.pid: p for p in PROBLEMS}


class OdeReferenceError(ArithmeticError):
    """A reference whose two precisions disagree."""


def solution(p: Problem, t: Fraction, prec: int) -> Vec:
    """y(t) at ``prec`` bits: the closed form, else mpmath's ``odefun`` from t0."""
    with mp.workprec(prec):
        if p.exact is not None:
            return [+v for v in p.exact(_m(t))]
        sol = odefun(p.rhs, _m(p.t0), [_m(v) for v in p.y0])
        return [+v for v in sol(_m(t))]


def fmt(v: Num, digits: int = REF_DIGITS) -> str:
    """``v`` rounded to nearest at ``digits`` significant digits (``0`` for an exact zero)."""
    if v == 0:
        return "0"
    return str(nstr(v, digits, min_fixed=1, max_fixed=0))


def reference(p: Problem, t: Fraction) -> list[str]:
    """45-digit y(t), equal at 256 and 384 bits, or :class:`OdeReferenceError`."""
    lo = solution(p, t, REF_PREC)
    hi = solution(p, t, REF_CHECK_PREC)
    out = []
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        with mp.workprec(REF_CHECK_PREC):
            sa, sb = fmt(a), fmt(b)
        if sa != sb:
            msg = f"{p.pid} y[{k}]({t}): {sa} at {REF_PREC} bits, {sb} at {REF_CHECK_PREC}"
            raise OdeReferenceError(msg)
        out.append(sb)
    return out


def closed_form_crosscheck(p: Problem, t: Fraction, prec: int = REF_PREC) -> Num:
    """Max |closed form - odefun| at ``t`` (independent check of a closed form)."""
    if p.exact is None:
        msg = f"{p.pid} has no closed form"
        raise ValueError(msg)
    with mp.workprec(prec):
        sol = odefun(p.rhs, _m(p.t0), [_m(v) for v in p.y0])
        num = sol(_m(t))
        return max(abs(a - b) for a, b in zip(p.exact(_m(t)), num, strict=True))


def stm_crosscheck(p: Problem, t: Fraction, prec: int = REF_PREC) -> Num:
    """Max |closed-form Phi - Phi from the variational equations by odefun| (and dy/dp)."""
    if p.stm is None or p.jac is None:
        msg = f"{p.pid} has no closed-form STM"
        raise ValueError(msg)
    n = p.dim
    jac, dfdp = p.jac, p.dfdp

    def aug(tt: Num, z: Vec) -> Vec:
        y = z[:n]
        j = jac(tt, y)
        out = list(p.rhs(tt, y))
        for r in range(n):
            for c in range(n):
                out.append(sum((j[r][k] * z[n + k * n + c] for k in range(n)), mpf(0)))
        if dfdp is not None:
            fp = dfdp(tt, y)
            for r in range(n):
                s = sum((j[r][k] * z[n + n * n + k] for k in range(n)), mpf(0))
                out.append(s + fp[r])
        return out

    with mp.workprec(prec):
        z0 = [_m(v) for v in p.y0]
        z0 += [mpf(1) if r == c else mpf(0) for r in range(n) for c in range(n)]
        if dfdp is not None:
            z0 += [mpf(0)] * n
        num = odefun(aug, _m(p.t0), z0)(_m(t))
        phi = p.stm(_m(t))
        worst = max(abs(phi[r][c] - num[n + r * n + c]) for r in range(n) for c in range(n))
        if p.sens is not None:
            sens = p.sens(_m(t))
            worst = max(worst, *(abs(sens[r] - num[n + n * n + r]) for r in range(n)))
        return worst


def crossing_check(p: Problem, prec: int = REF_PREC) -> Num:
    """Max |g(t_c, y(t_c))| over the closed-form crossings (closed-form problems only)."""
    worst = mpf(0)
    with mp.workprec(prec):
        for ev in p.events:
            for tc, _d in ev.crossings():
                if p.exact is None:
                    continue
                worst = max(worst, abs(ev.g(tc, p.exact(tc))))
    return worst


def references_text(problems: Sequence[Problem], source_sha: str) -> str:
    """Return the reference table: y(t_end) per problem, plus Phi and dy/dp where closed (CSV)."""
    lines = [
        "# format: ferro-fidelity-golden-csv/1",
        "# table: ode_references (ROADMAP 10.1; committed with ROADMAP 10.2)",
        "# function: y(t_end) of the ADR-0012 test problems; Phi(t_end, t0) and dy/dp where closed",
        f"# precision: {REF_PREC} bits, check {REF_CHECK_PREC} bits, {REF_DIGITS} digits",
        "# tool: mpmath (closed forms; expm; odefun for problems without a closed form)",
        f"# generator_source_sha256: {source_sha}",
        "problem,odefun,quantity,index,t,value",
    ]
    for p in problems:
        cand = "1" if p.odefun_reference else "0"
        for k, v in enumerate(reference(p, p.t_end)):
            lines.append(f"{p.pid},{cand},y,{k},{p.t_end},{v}")
        if p.stm is not None:
            for prec_rows in _closed_rows(p):
                lines.append(prec_rows)
        for ev in p.events:
            with mp.workprec(REF_CHECK_PREC):
                hi = [(fmt(t), d) for t, d in ev.crossings()]
            with mp.workprec(REF_PREC):
                lo = [(fmt(t), d) for t, d in ev.crossings()]
            if hi != lo:
                msg = f"{ev.name}: crossings differ between precisions"
                raise OdeReferenceError(msg)
            for k, (t, d) in enumerate(hi):
                lines.append(f"{p.pid},{cand},event:{ev.name}:{d:+d},{k},,{t}")
    return "\n".join(lines) + "\n"


def _closed_rows(p: Problem) -> list[str]:
    assert p.stm is not None  # noqa: S101 - caller checked
    rows = []
    n = p.dim
    vals: dict[int, list[str]] = {}
    for prec in (REF_PREC, REF_CHECK_PREC):
        with mp.workprec(prec):
            phi = p.stm(_m(p.t_end))
            flat = [phi[r][c] for r in range(n) for c in range(n)]
            if p.sens is not None:
                flat += list(p.sens(_m(p.t_end)))
        with mp.workprec(REF_CHECK_PREC):
            vals[prec] = [fmt(v) for v in flat]
    if vals[REF_PREC] != vals[REF_CHECK_PREC]:
        msg = f"{p.pid}: Phi or dy/dp differ between precisions"
        raise OdeReferenceError(msg)
    for k, v in enumerate(vals[REF_CHECK_PREC]):
        quantity = "phi" if k < n * n else "dy/dp"
        idx = k if k < n * n else k - n * n
        rows.append(f"{p.pid},0,{quantity},{idx},{p.t_end},{v}")
    return rows
