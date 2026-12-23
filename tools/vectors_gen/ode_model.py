# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Calibration model of the ADR-0012 ODE solvers (ROADMAP 10.1; NUM-030 to NUM-032).

The windows, factors, bands and counts that ROADMAP 10.2 registers in ``tests/vectors/ode.toml``
are engineering targets calibrated on this model before any Rust exists (ADR-0012, Evidence,
"Calibration"), as ``quad_calibration.py`` does for ADR-0010. The model is **not** the Rust
implementation and produces no golden table. It follows ADR-0012:

* DOPRI5 and DOP853 from :mod:`vectors_gen.ode_tableaus`, each coefficient rounded once to the
  backend (binary64; the double word hi + lo for the 106-bit model);
* the scaled RMS norm err = sqrt((1/m) sum (e_i / sc_i)^2), sc_i = atol_i + rtol_i max(|y0_i|,
  |y1_i|), over the m controlled components (the state; the sensitivities too only when
  ``include_sensitivities``);
* DOPRI5: e = h sum (b_i - bhat_i) k_i, err = ||e||, exponent 1/5; DOP853: E5 = ||sum e5_i k_i||,
  E3 = ||sum e3_i k_i|| (without h), err = |h| E5^2 / sqrt(E5^2 + 0.01 E3^2) (0 when both are 0),
  exponent 1/8;
* **controller in f64**: the norms are formed in the backend and converted to binary64; the
  step factor min(facmax, max(facmin, fac err^-alpha)) and every step size are binary64; no
  growth on the step after a rejection; a plain controller (beta = 0: the Lund-stabilisation
  exponent of Hairer's DOPRI5 code, default 0.04 there, is not used; registered in
  ``tests/vectors/ode.toml``, ROADMAP 10.2);
* the starting step of HNW I Sec. II.4 as ADR-0012 states it (one Euler step, order exponent 5 or
  8), counting one extra evaluation;
* the last step shortened to land on t_end exactly;
* evaluations per attempted step: 6 (DOPRI5) and 12 (DOP853), the evaluation at the new point
  reused as the first stage of the next step (first same as last), plus one at t0;
  ``rhs_evaluations`` does not count the three extra DOP853 stages that dense output evaluates;
* the variational augmentation of ADR-0012 C1 (Phi' = J Phi, S' = J S + df/dp) in the same
  stages and steps, excluded from the norm by default;
* dense output in the nested form of :mod:`vectors_gen.ode_tableaus` (order 4 and 7), never fed
  back into the step; events located on it by bisection to a time tolerance after a sign change
  between the ends of an accepted step (ADR-0012 E1 uses ``ferro-fidelity-roots``; the model only
  needs the located time).

The controller constants (fac, facmin, facmax per method: DOPRI5 0.9, 0.2, 10; DOP853 0.9, 0.333,
6) are the defaults documented for WORK(2) to WORK(4) in the headers of Hairer & Wanner's codes
dopri5.f and dop853.f (BSD-style licence; the codes described in HNW I), registered with that
provenance in ``tests/vectors/ode.toml`` (ROADMAP 10.2), where a pytest check ties them to
:data:`DEFAULT_CONTROLLER`; this model takes them as
parameters (:class:`Controller`). Arithmetic is mpmath at 53 bits (EPSILON = 2^-52) or 106 bits
(EPSILON = 2^-104), each operation correctly rounded: an approximation of binary64 and of
double-word arithmetic, not a bit-exact model of either. mpmath (BSD-3-Clause) is a black box
through its public API; no ODE code (GPL, LGPL or otherwise) and no Hipparchus source was read.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from typing import Any

from mpmath import mp, mpf, sqrt

from vectors_gen import ode_problems as op
from vectors_gen import ode_tableaus as ot

Num = Any
Vec = list[Num]

PREC = {"F64": 53, "DD": 106}
EPS_BITS = {"F64": 52, "DD": 104}
#: StepSizeUnderflow when a step other than the last (the one landing on t_end) has h = 0 or
#: |h| <= UNDERFLOW_FACTOR EPSILON |t| (row ODE-CTRL-UNDERFLOW-FACTOR).
UNDERFLOW_FACTOR = 16


class Method(enum.Enum):
    """The two methods of ADR-0012 (A1)."""

    DOPRI5 = "DOPRI5"
    DOP853 = "DOP853"


ORDER = {Method.DOPRI5: 5, Method.DOP853: 8}
DENSE_ORDER = {Method.DOPRI5: 4, Method.DOP853: 7}
EVALS_PER_STEP = {Method.DOPRI5: 6, Method.DOP853: 12}


class Termination(enum.Enum):
    """ADR-0012's terminations that the model can reach."""

    REACHED = "Reached"
    TERMINAL_EVENT = "TerminalEvent"
    STEP_BUDGET = "StepBudget"
    REJECTION_LIMIT = "RejectionLimit"
    STEP_SIZE_UNDERFLOW = "StepSizeUnderflow"
    NAN_ENCOUNTERED = "NanEncountered"
    NON_FINITE_VALUE = "NonFiniteValue"
    INVALID_INPUT = "InvalidInput"


@dataclass(frozen=True)
class Controller:
    """Step-size controller constants (registered with provenance in ``tests/vectors/ode.toml``)."""

    fac: float
    facmin: float
    facmax: float


DEFAULT_CONTROLLER = {
    Method.DOPRI5: Controller(0.9, 0.2, 10.0),
    Method.DOP853: Controller(0.9, 0.333, 6.0),
}


@dataclass(frozen=True)
class Scheme:
    """A method's coefficients rounded to one backend (mpf values)."""

    method: Method
    stages: int  # stages of a step, the evaluation at the new point included
    c: list[Num]
    a: list[dict[int, Num]]
    b: dict[int, Num]
    err: list[dict[int, Num]]  # DOPRI5: [b - bhat]; DOP853: [e5, e3]
    dense_extra_c: list[Num]
    dense_extra_a: list[dict[int, Num]]
    dense_terms: list[dict[int, Num]]  # F3.. (per h) over all stages incl. the extra ones


def _round(x: Num, backend: str) -> Num:
    """``x`` (Fraction or mpf) rounded once: binary64, or the double word hi + lo (exact mpf)."""
    hi, lo = ot.double_word(x)
    if backend == "F64":
        return mpf(hi)
    with mp.workprec(256):
        return mpf(hi) + mpf(lo)


@cache
def scheme(method: Method, backend: str) -> Scheme:
    """Return the coefficients of ``method`` rounded to ``backend``."""

    def r(x: Num) -> Num:
        return _round(x, backend)

    def rd(d: dict[int, Num]) -> dict[int, Num]:
        return {j: r(v) for j, v in d.items()}

    if method is Method.DOPRI5:
        err = {j: ot.DOPRI5_B.get(j, Fraction(0)) - ot.DOPRI5_BHAT.get(j, Fraction(0))
               for j in range(7)}  # fmt: skip
        return Scheme(
            method, 7, [r(c) for c in ot.DOPRI5_C], [rd(row) for row in ot.DOPRI5_A],
            rd(ot.DOPRI5_B), [rd(err)], [], [], [rd(ot.DOPRI5_D)],
        )  # fmt: skip
    t = ot.dop853()
    with mp.workprec(ot.WORK_PREC):
        c = t.c()
        a = t.a(16)
        b = t.b()
        e3 = {j: b.get(j, mpf(0)) - v for j, v in t.bhat3().items()}
        for j, v in b.items():
            e3.setdefault(j, v)
        e5 = t.e5()
        d = t.d()
    return Scheme(
        method, 13, [r(x) for x in c[:13]], [rd(row) for row in a[:13]], rd(b),
        [rd(e5), rd(e3)], [r(x) for x in c[13:]], [rd(row) for row in a[13:]], [rd(x) for x in d],
    )  # fmt: skip


@dataclass
class Step:
    """One accepted step, with what dense output needs."""

    t: Num
    h: float
    y0: Vec
    y1: Vec
    k: list[Vec]  # stages 0..s-1 (stage s-1 = f(t + h, y1))


@dataclass
class Run:
    """Result of one model run."""

    termination: Termination
    t: Num
    y: Vec
    steps_accepted: int = 0
    steps_rejected: int = 0
    rhs_evaluations: int = 0
    h_last: float = 0.0
    error_norm_last: float = 0.0
    hs: list[float] = field(default_factory=list)  # accepted step sizes
    norms: list[float] = field(default_factory=list)  # f64 norm of every attempted step
    attempted: list[float] = field(default_factory=list)  # size of every attempted step
    events: list[tuple[str, Num, int]] = field(default_factory=list)
    underflow: bool = False  # a nonzero intermediate fell below the binary64 normal range


@dataclass(frozen=True)
class Options:
    """Model options (ADR-0012's ``Options`` subset the calibration needs)."""

    method: Method
    rtol: float
    atol: float
    h0: float | None = None
    h_max: float | None = None
    max_steps: int = 100_000
    max_consecutive_rejections: int = 64
    fixed_steps: int | None = None  # fixed-step mode: N equal steps, no control
    # frozen-step mode: these steps, no control; the last is the N-th or the first that would
    # reach or pass t_end, and lands on t_end (ADR-0012 as amended 2026-12-23)
    step_sizes: tuple[float, ...] | None = None
    sensitivities: bool = False
    include_sensitivities: bool = False
    dense: bool = False
    event_tol: float = 0.0  # 0: the backend's resolution
    controller: Controller | None = None


def _augmented(p: op.Problem, opts: Options) -> tuple[Callable[[Num, Vec], Vec], int, int]:
    """Return the right-hand side (variational equations included if asked), size, controlled m."""
    n = p.dim
    if not opts.sensitivities:
        return p.rhs, n, n
    if p.jac is None:
        msg = f"{p.pid} has no Jacobian"
        raise ValueError(msg)
    jac, dfdp = p.jac, p.dfdp
    extra = n if dfdp is not None else 0

    def f(t: Num, z: Vec) -> Vec:
        y = z[:n]
        j = jac(t, y)
        out = list(p.rhs(t, y))
        for r in range(n):
            for c in range(n):
                out.append(sum((j[r][k] * z[n + k * n + c] for k in range(n)), mpf(0)))
        if dfdp is not None:
            fp = dfdp(t, y)
            for r in range(n):
                out.append(sum((j[r][k] * z[n + n * n + k] for k in range(n)), mpf(0)) + fp[r])
        return out

    size = n + n * n + extra
    return f, size, size if opts.include_sensitivities else n


def initial_state(p: op.Problem, opts: Options) -> Vec:
    """y0, then Phi = I and S = 0 when sensitivities are integrated."""
    n = p.dim
    z = [op._m(v) for v in p.y0]
    if opts.sensitivities:
        z += [mpf(1) if r == c else mpf(0) for r in range(n) for c in range(n)]
        if p.dfdp is not None:
            z += [mpf(0)] * n
    return z


def _norm(e: Vec, y0: Vec, y1: Vec, m: int, opts: Options) -> float:
    """Scaled RMS norm over the first m components, formed in the backend, returned as f64."""
    acc = mpf(0)
    for i in range(m):
        sc = opts.atol + opts.rtol * max(abs(y0[i]), abs(y1[i]))
        q = e[i] / sc
        acc += q * q
    return float(sqrt(acc / m))


def _combo(coef: dict[int, Num], k: list[Vec], size: int) -> Vec:
    return [sum((v * k[j][i] for j, v in coef.items()), mpf(0)) for i in range(size)]


def _finite(v: Vec) -> bool:
    return all(mp.isfinite(x) for x in v)


def _has_nan(v: Vec) -> bool:
    return any(mp.isnan(x) for x in v)


def _first_bad(vectors: Sequence[Vec]) -> Termination | None:
    """NaN or non-finite among the stages (in order), else in the new state; None if all finite."""
    *stages, y1 = vectors
    for group in (stages, [y1]):
        if any(_has_nan(v) for v in group):
            return Termination.NAN_ENCOUNTERED
        if not all(_finite(v) for v in group):
            return Termination.NON_FINITE_VALUE
    return None


def _small(v: Vec) -> bool:
    tiny = mpf(2) ** -1022
    return any(x != 0 and abs(x) < tiny for x in v)


def dense_eval(sch: Scheme, f: Callable[[Num, Vec], Vec], st: Step, theta: Num) -> Vec:
    """Return the continuous extension at t + theta h (DOP853 evaluates its three extra stages)."""
    k = list(st.k)
    size = len(st.y0)
    if sch.method is Method.DOP853:
        for cx, ax in zip(sch.dense_extra_c, sch.dense_extra_a, strict=True):
            yy = [st.y0[i] + st.h * sum((v * k[j][i] for j, v in ax.items()), mpf(0))
                  for i in range(size)]  # fmt: skip
            k.append(f(st.t + cx * st.h, yy))
    fsal = sch.stages - 1
    terms = ot.nested_terms(sch.b, fsal, sch.dense_terms, mpf(1))
    acc = [mpf(0)] * size
    for r in range(len(terms) - 1, -1, -1):
        acc = [x + st.h * sum((v * k[j][i] for j, v in terms[r].items()), mpf(0))
               for i, x in enumerate(acc)]  # fmt: skip
        factor = theta if r % 2 == 0 else 1 - theta
        acc = [x * factor for x in acc]
    return [a + b for a, b in zip(st.y0, acc, strict=True)]


def _initial_step(  # noqa: PLR0913, PLR0917 - the quantities of HNW I's algorithm
    f: Callable[[Num, Vec], Vec], t0: Num, y0: Vec, f0: Vec, m: int, direction: int, o: Options
) -> float:
    k = ORDER[o.method]
    d0 = _norm(y0, y0, y0, m, o)
    d1 = _norm(f0, y0, y0, m, o)
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
    if o.h_max is not None:
        h0 = min(h0, o.h_max)
    y1 = [y + direction * h0 * fy for y, fy in zip(y0, f0, strict=True)]
    f1 = f(t0 + direction * h0, y1)
    d2 = _norm([a - b for a, b in zip(f1, f0, strict=True)], y0, y0, m, o) / h0
    big = max(d1, d2)
    h1 = max(1e-6, h0 * 1e-3) if big <= 1e-15 else (0.01 / big) ** (1.0 / k)
    h = min(100 * h0, h1)
    if o.h_max is not None:
        h = min(h, o.h_max)
    return direction * h


def integrate(p: op.Problem, opts: Options, backend: str) -> Run:  # noqa: PLR0912, PLR0915
    """Run the model of ADR-0012 on problem ``p`` in ``backend`` (``F64`` or ``DD``)."""
    with mp.workprec(PREC[backend]):
        sch = scheme(opts.method, backend)
        ctl = opts.controller or DEFAULT_CONTROLLER[opts.method]
        f, size, m = _augmented(p, opts)
        t0, t_end = op._m(p.t0), op._m(p.t_end)
        y = initial_state(p, opts)
        run = Run(Termination.REACHED, t0, y)
        if opts.rtol < 0 or opts.atol < 0 or math.isnan(opts.rtol) or math.isnan(opts.atol):
            run.termination = Termination.INVALID_INPUT
            return run
        if t_end == t0:
            return run
        direction = 1 if t_end > t0 else -1
        t = t0
        fy = f(t, y)
        run.rhs_evaluations = 1
        frozen = opts.fixed_steps is not None or opts.step_sizes is not None
        n_frozen = opts.fixed_steps if opts.step_sizes is None else len(opts.step_sizes)
        if opts.step_sizes is not None:
            h = opts.step_sizes[0]
        elif opts.fixed_steps is not None:
            h = float((t_end - t0) / opts.fixed_steps)
        elif opts.h0 is not None:
            h = direction * abs(opts.h0)
        else:
            h = _initial_step(f, t, y, fy, m, direction, opts)
            run.rhs_evaluations += 1
        alpha = 1.0 / ORDER[opts.method]
        rejected_last = False
        consecutive = 0
        prev_g = {ev.name: ev.g(t, y[: p.dim]) for ev in p.events}
        while True:
            if run.steps_accepted >= opts.max_steps:
                run.termination = Termination.STEP_BUDGET
                break
            last = False
            if frozen:
                last = run.steps_accepted + 1 == n_frozen
                if opts.step_sizes is not None:
                    h = opts.step_sizes[run.steps_accepted]
                    # A frozen size that would reach or pass t_end makes its step the last, as
                    # in adaptive mode; the remaining sizes are not used (ADR-0012 as amended
                    # 2026-12-23, issue #82: otherwise the N-th step t_end - t has the wrong
                    # sign once the sizes add up past t_end).
                    last = last or (t + h - t_end) * direction >= 0
            else:
                last = (t + h - t_end) * direction >= 0
            if last:
                # The last step lands on t_end exactly: its size is t_end - t in the backend. It
                # is never tested for underflow: t_end - t may be far below the threshold (a
                # remainder of an ulp of t), and the step is taken, so the run ends at t_end.
                h = t_end - t
            elif h == 0 or abs(h) <= UNDERFLOW_FACTOR * 2.0 ** (-EPS_BITS[backend]) * abs(t):
                run.termination = Termination.STEP_SIZE_UNDERFLOW
                break
            k: list[Vec] = [fy]
            for i in range(1, sch.stages):
                ti = t + sch.c[i] * h if i < sch.stages - 1 else (t_end if last else t + h)
                yi = [y[q] + h * sum((v * k[j][q] for j, v in sch.a[i].items()), mpf(0))
                      for q in range(size)]  # fmt: skip
                k.append(f(ti, yi))
            run.rhs_evaluations += EVALS_PER_STEP[opts.method]
            y1 = [y[q] + h * sum((v * k[j][q] for j, v in sch.b.items()), mpf(0))
                  for q in range(size)]  # fmt: skip
            run.underflow = run.underflow or any(_small(kk) for kk in k) or _small(y1)
            # The values of f decide first (a NaN, then an infinity among the stages), then the
            # new state; so +-inf from f is NonFiniteValue even where the weights turn it into a
            # NaN of y1 (ROADMAP 10.2, ODE-*-BEHAV-POSINF and -NEGINF).
            bad = _first_bad([*k, y1])
            if bad is not None:
                run.termination = bad
                break
            if frozen:
                err = 0.0  # fixed- and frozen-step modes: no error estimate
            elif opts.method is Method.DOPRI5:
                e = [h * x for x in _combo(sch.err[0], k, size)]
                err = _norm(e, y, y1, m, opts)
            else:
                e5 = _norm(_combo(sch.err[0], k, size), y, y1, m, opts)
                e3 = _norm(_combo(sch.err[1], k, size), y, y1, m, opts)
                den = e5 * e5 + 0.01 * e3 * e3
                err = 0.0 if den == 0 else abs(h) * e5 * e5 / math.sqrt(den)
            run.norms.append(err)
            run.attempted.append(float(h))
            if not frozen and err > 1.0:
                run.steps_rejected += 1
                consecutive += 1
                if consecutive >= opts.max_consecutive_rejections:
                    run.termination = Termination.REJECTION_LIMIT
                    break
                h = h * max(ctl.facmin, ctl.fac * err ** (-alpha))
                rejected_last = True
                continue
            consecutive = 0
            st = Step(t, h, y, y1, k)
            t_new = t_end if last else t + h
            for ev in p.events:
                g1 = ev.g(t_new, y1[: p.dim])
                g0 = prev_g[ev.name]
                if (g0 < 0 < g1 and ev.direction >= 0) or (g0 > 0 > g1 and ev.direction <= 0):
                    tc = _locate(sch, f, st, ev, g0, opts, backend, p.dim)
                    run.events.append((ev.name, tc, 1 if g1 > 0 else -1))
                prev_g[ev.name] = g1
            run.steps_accepted += 1
            run.hs.append(float(h))
            run.h_last = float(h)
            run.error_norm_last = err
            t, y, fy = t_new, y1, k[-1]
            if last:
                break
            if not frozen:
                fac = (
                    ctl.facmax
                    if err == 0
                    else min(ctl.facmax, max(ctl.facmin, ctl.fac * err ** (-alpha)))
                )
                if rejected_last:
                    fac = min(1.0, fac)
                h = h * fac
                if opts.h_max is not None and abs(h) > opts.h_max:
                    h = direction * opts.h_max
            rejected_last = False
        run.t, run.y = t, y
        run.events.sort(key=lambda e: (e[1], e[0]))
        return run


def _locate(  # noqa: PLR0913, PLR0917 - the step's whole context
    sch: Scheme,
    f: Callable[[Num, Vec], Vec],
    st: Step,
    ev: op.Event,
    g0: Num,
    opts: Options,
    backend: str,
    n: int,
) -> Num:
    """Bisection on the continuous extension in theta until the time interval is resolved."""
    lo, hi = mpf(0), mpf(1)
    tol = opts.event_tol if opts.event_tol > 0 else 2.0 ** (-EPS_BITS[backend])
    s0 = g0 > 0
    while abs(hi - lo) * abs(st.h) > tol * max(1.0, float(abs(st.t))):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        ym = dense_eval(sch, f, st, mid)
        if (ev.g(st.t + mid * st.h, ym[:n]) > 0) == s0:
            lo = mid
        else:
            hi = mid
    return st.t + (lo + hi) / 2 * st.h


# ---------------------------------------------------------------------------------- measures
def global_error(p: op.Problem, run: Run, prec: int = op.REF_PREC) -> float:
    """max_i |y_i - y_i(t_end)| / max(1, |y_i(t_end)|) of a run that reached t_end."""
    ref = op.solution(p, p.t_end, prec)
    with mp.workprec(prec):
        return float(max(abs(a - b) / max(1, abs(b)) for a, b in zip(run.y, ref, strict=True)))


def observed_order(errors: Sequence[float], steps: Sequence[int]) -> list[float]:
    """Slopes -d log(error) / d log(N) between successive fixed-step runs."""
    return [
        math.log(errors[i] / errors[i + 1]) / math.log(steps[i + 1] / steps[i])
        for i in range(len(errors) - 1)
    ]


def fixed_step_order(method: Method, backend: str, steps: Sequence[int]) -> list[float]:
    """Observed global order on HO in fixed-step mode (ADR-0012 Evidence, Order)."""
    p = op.BY_ID["HO"]
    errs = [
        global_error(p, integrate(p, Options(method, 0.0, 0.0, fixed_steps=n), backend))
        for n in steps
    ]
    return observed_order(errs, steps)


def dense_order(method: Method, backend: str, steps: Sequence[int]) -> list[float]:
    """Observed order of the interpolation error at theta = 1/2 of every step on HO.

    The error of the interpolant at mid-step, against the exact solution, includes the global
    error of the step's start; its order is min(order, dense order + 1) locally and the global
    error's order overall, so the measure here is the local interpolation error: the
    interpolant is compared with the exact solution started from the step's computed y0.
    """
    p = op.BY_ID["HO"]
    errs: list[float] = []
    for n in steps:
        with mp.workprec(PREC[backend]):
            sch = scheme(method, backend)
            h = float((op._m(p.t_end) - op._m(p.t0)) / n)
            # one step from the exact state at t = 1 (a generic point), scaled by h
            t = mpf(1)
            y = list(p.exact(t)) if p.exact else []
            k: list[Vec] = [p.rhs(t, y)]
            for i in range(1, sch.stages):
                yi = [y[q] + h * sum((v * k[j][q] for j, v in sch.a[i].items()), mpf(0))
                      for q in range(p.dim)]  # fmt: skip
                k.append(p.rhs(t + sch.c[i] * h, yi))
            y1 = [y[q] + h * sum((v * k[j][q] for j, v in sch.b.items()), mpf(0))
                  for q in range(p.dim)]  # fmt: skip
            st = Step(t, h, y, y1, k)
            ym = dense_eval(sch, p.rhs, st, mpf(1) / 2)
        with mp.workprec(op.REF_PREC):
            ex = p.exact(t + mpf(h) / 2) if p.exact else []
            worst = float(max(abs(a - b) for a, b in zip(ym, ex, strict=True)))
        errs.append(worst)
    return observed_order(errs, steps)


# ---------------------------------------------------------------------------------- runs
@dataclass(frozen=True)
class Registered:
    """One calibration run."""

    run_id: str
    problem: str
    backend: str
    opts: Options


TOLS = {
    ("F64", Method.DOPRI5): (1e-4, 1e-6, 1e-8, 1e-10),
    ("F64", Method.DOP853): (1e-6, 1e-8, 1e-10, 1e-12),
    ("DD", Method.DOPRI5): (1e-8, 1e-10),
    ("DD", Method.DOP853): (1e-12, 1e-16, 1e-20, 1e-24),
}


def _tol_tag(tol: float) -> str:
    return f"T{-round(math.log10(tol)):02d}"


def registered_runs(*, small: bool = False) -> list[Registered]:
    """Return the accuracy runs: every problem x method x tolerance x backend."""
    out: list[Registered] = []
    problems = [p for p in op.PROBLEMS if not (small and p.odefun_reference)]
    for p in problems:
        for (backend, method), tols in TOLS.items():
            use = tols[:2] if small else tols
            if small and backend == "DD":
                continue
            for tol in use:
                rid = f"ODE-{backend}-{method.value}-{p.pid}-{_tol_tag(tol)}"
                out.append(Registered(rid, p.pid, backend, Options(method, tol, tol)))
    return out


def format_run(reg: Registered, run: Run, err: float | None) -> str:
    """One report line."""
    e = "-" if err is None else f"{err:.3e}"
    ratio = "-" if err is None else f"{err / reg.opts.rtol:.3e}"
    return (
        f"{reg.run_id}: {run.termination.value} accepted {run.steps_accepted} rejected "
        f"{run.steps_rejected} evals {run.rhs_evaluations} err {e} err/tol {ratio} "
        f"underflow {int(run.underflow)}"
    )


def proportionality_slope(errors: Sequence[float], tols: Sequence[float]) -> float:
    """Least-squares slope of log(error) against log(tol)."""
    xs = [math.log(t) for t in tols]
    ys = [math.log(max(e, 1e-300)) for e in errors]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (yv - my) for x, yv in zip(xs, ys, strict=True))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den


def recompute_steps(  # noqa: PLR0913 - the registered constants, passed explicitly
    hs0: float,
    norms: Sequence[float],
    *,
    fac: float,
    facmin: float,
    facmax: float,
    alpha: float,
) -> list[float]:
    """Step sizes recomputed from the recorded f64 norms by an independent f64 formula.

    The NUM-033 controller test: the step sequence depends only on the f64 norms. Every constant
    is passed by the caller (the check of :mod:`vectors_gen.ode_cli` takes them from the rows of
    ``tests/vectors/ode.toml``), so neither :data:`ORDER` nor :data:`DEFAULT_CONTROLLER` is read
    here. Used on runs without a shortened last step; returns the attempted step sizes.
    """
    out = [hs0]
    h = hs0
    rejected = False
    for err in norms[:-1]:
        if err > 1.0:
            h = h * max(facmin, fac * err ** (-alpha))
            rejected = True
        else:
            f = facmax if err == 0 else min(facmax, max(facmin, fac * err ** (-alpha)))
            h = h * (min(1.0, f) if rejected else f)
            rejected = False
        out.append(h)
    return out
