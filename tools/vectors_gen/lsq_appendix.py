# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Numerical check of ADR-0011 Appendix A (ROADMAP 7.1; evidence, not proof; NUM-021).

The least-squares algorithm is run in binary64 by the calibration model
(:func:`vectors_gen.lsq_model.householder_qr` with an :class:`~vectors_gen.lsq_model.Observer`, and
the model's back substitution), and every computed quantity is compared at 256 bits with the
exact reflector P_k = I - beta v v^T of the computed pivot column of step k (sigma exact, v exact):

* ``step``: one reflector application, ||y^' - P_k y||_2 / (gamma_(5L+31) ||y||_2) (Lemma A4);
* ``pivot``: the stored pivot column, |sigma^ - sigma| / (gamma_(5L+31) sigma) (Lemma A4, step 7);
* ``qr_col``: column j of the final R, ||Q R^_j - a_j||_2 / (gamma_(j(5m+31)) ||a_j||_2) (A7.2);
* ``b``: the transformed data, ||Q c^ - b||_2 / (gamma_(n(5m+31)) ||b||_2) (A7.2);
* ``backsub``: the Oettli-Prager componentwise backward error of the back substitution / gamma_n
  (Lemma A6);
* ``ls_total``: (||da_j||_2 + omega ||r^_j||_2) / (gamma_(n(5m+32)) ||a_j||_2), the whole solve
  (Theorem A7, without the weights' +2).

Every ratio must stay below 1 (the bound); ADR-0011 reports the largest observed values (0.16,
0.034, 0.016, 0.015, 0.23, 0.0081). The matrices follow the ADR's description; the "Gaussian"
matrices of the ADR's check are replaced by uniform entries in [-1, 1) (seeded,
platform-independent), and sin/cos entries are mpmath's correctly rounded values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from mpmath import mp, mpf

from vectors_gen.lsq_model import (
    F64,
    Observer,
    back_substitute,
    equilibration_exponent,
    gamma,
    householder_qr,
)
from vectors_gen.lsq_problems import problem_seed, to_fraction, trendharm_grid
from vectors_gen.sampling import below, make_rng, uniform

Num = Any
PREC = 256
RATIOS = ("step", "pivot", "qr_col", "b", "backsub", "ls_total")


def _g(k: int) -> Num:
    q = gamma(k, "F64")
    return mpf(q.numerator) / q.denominator


def _norm(x: Sequence[Num]) -> Num:
    return mp.sqrt(mp.fsum(v * v for v in x))


@dataclass(frozen=True)
class Case:
    """A test matrix (columns) and data of the check."""

    name: str
    cols: list[list[float]]
    b: list[float]


def check_case(case: Case) -> dict[str, float]:  # noqa: PLR0915 - the measured quantities
    """Run the binary64 algorithm on ``case`` and return the six observed/bound ratios."""
    ar = F64()
    m, n = len(case.b), len(case.cols)
    cols = []
    for c in case.cols:
        e = equilibration_exponent(ar.norm2(c))
        cols.append([math.ldexp(v, -e) for v in c])
    obs = Observer()
    work = [list(c) for c in cols]
    rank, perm, rcols, cb = householder_qr(ar, work, list(case.b), 0.0, obs)
    if rank < n:
        msg = f"{case.name}: rank {rank} < {n}"
        raise ArithmeticError(msg)
    with mp.workprec(PREC):
        refl: dict[int, tuple[list[Num], Num, Num]] = {}
        worst_pivot = mpf(0)
        for k, x, sig in obs.pivots:
            xm = [mpf(v) for v in x]
            sm = _norm(xm)
            vm = [xm[0] + (1 if x[0] >= 0 else -1) * sm, *xm[1:]]
            refl[k] = (vm, 1 / (sm * abs(vm[0])), sm)
            worst_pivot = max(worst_pivot, abs(mpf(sig) - sm) / (_g(5 * (m - k) + 31) * sm))
        worst_step = mpf(0)
        for k, _x, y, new in obs.calls:
            vm, bm, _ = refl[k]
            ym = [mpf(v) for v in y]
            d = bm * mp.fsum(a * c for a, c in zip(vm, ym, strict=True))
            ex = [a - d * c for a, c in zip(ym, vm, strict=True)]
            err = _norm([mpf(h) - e for h, e in zip(new, ex, strict=True)])
            ny = _norm(ym)
            if ny:
                worst_step = max(worst_step, err / (_g(5 * (m - k) + 31) * ny))

        def q_apply(z: list[Num]) -> list[Num]:
            z = list(z)
            for k in sorted(refl, reverse=True):
                vm, bm, _ = refl[k]
                d = bm * mp.fsum(vm[i] * z[k + i] for i in range(len(vm)))
                for i in range(len(vm)):
                    z[k + i] -= d * vm[i]
            return z

        a_s = [[mpf(v) for v in c] for c in cols]
        worst_col = mpf(0)
        da = []
        for j in range(n):
            aj = a_s[perm[j]]
            rec = q_apply([mpf(v) for v in rcols[j]])
            d = _norm([rec[i] - aj[i] for i in range(m)])
            da.append(d / _norm(aj))
            worst_col = max(worst_col, d / (_g((j + 1) * (5 * m + 31)) * _norm(aj)))
        b0 = [mpf(v) for v in case.b]
        recb = q_apply([mpf(v) for v in cb])
        worst_b = _norm([recb[i] - b0[i] for i in range(m)]) / _norm(b0) / _g(n * (5 * m + 31))
        xs = back_substitute(ar, rcols, cb, n)
        omega = mpf(0)
        for i in range(n):
            res = mpf(cb[i]) - mp.fsum(mpf(rcols[j][i]) * mpf(xs[j]) for j in range(i, n))
            den = mp.fsum(abs(mpf(rcols[j][i]) * mpf(xs[j])) for j in range(i, n))
            if den:
                omega = max(omega, abs(res) / den)
        worst_ls = mpf(0)
        for j in range(n):
            rn = _norm([mpf(v) for v in rcols[j]])
            tot = da[j] + omega * rn / _norm(a_s[perm[j]])
            worst_ls = max(worst_ls, tot / _g(n * (5 * m + 32)))
        values = (worst_step, worst_pivot, worst_col, worst_b, omega / _g(n), worst_ls)
        return {k: float(v) for k, v in zip(RATIOS, values, strict=True)}


def _uniform_cols(name: str, m: int, n: int) -> tuple[list[list[float]], list[float]]:
    rng = make_rng(problem_seed(name))
    cols = [[uniform(rng, -1.0, 1.0) for _ in range(m)] for _ in range(n)]
    return cols, [uniform(rng, -1.0, 1.0) for _ in range(m)]


def _rn(v: Num) -> float:
    return float(to_fraction(v))


def cases(*, quick: bool) -> list[Case]:
    """Return the matrices of ADR-0011's check (``quick``: smaller sizes for the pytest subset)."""
    out = []
    sizes = ((20, 5), (100, 10)) if quick else ((20, 5), (100, 10), (512, 31), (2000, 31))
    for m, n in sizes:
        out.append(Case(f"uniform {m}x{n}", *_uniform_cols(f"APPA-UNIFORM-{m}X{n}", m, n)))
    m = 82
    t = [float(-9 + Fraction(6 * i, m - 1)) for i in range(m)]
    with mp.workprec(PREC):
        mono = [[_rn(mpf(x) ** k) for x in t] for k in range(11)]
        out.append(Case("monomial 82x11 on [-9, -3]", mono, [_rn(mp.sin(x)) for x in t]))
        mh = 256 if quick else 2000
        th = trendharm_grid(mh)
        nus = [3.0 + 7.1 * i for i in range(14)]
        nus[5] = nus[4] * 1.000001
        nus[9] = nus[8] * 1.0000001
        tcols = [[1.0] * mh, list(th), [x * x for x in th]]
        for nu in nus:
            tcols.append([_rn(mp.sin(mp.fmul(nu, x, exact=True))) for x in th])
            tcols.append([_rn(mp.cos(mp.fmul(nu, x, exact=True))) for x in th])
        tb = _uniform_cols("APPA-TH-B", mh, 1)[1]
        out.append(Case(f"trend+harmonics {mh}x31", tcols, tb))
        ms, ns = (60, 6) if quick else (200, 8)
        base, bb = _uniform_cols("APPA-STIFF", ms, ns)
        sw = [_rn(mp.sqrt(mpf(10) ** (12 - mpf(24) * i / (ms - 1)))) for i in range(ms)]
    graded = [[sw[i] * c[i] for i in range(ms)] for c in base]
    gb = [sw[i] * bb[i] for i in range(ms)]
    out.append(Case(f"stiff rows sorted {ms}x{ns}", graded, gb))
    out.append(Case(f"stiff rows reversed {ms}x{ns}", [c[::-1] for c in graded], gb[::-1]))
    with mp.workprec(PREC):
        kn = 30
        s, c = mp.sin(mpf("0.344")), mp.cos(mpf("0.344"))
        kah = [[_rn((1 - mpf("1e-10") * i) * s**i * (1 if i == j else -c if i < j else 0))
                for i in range(kn)] for j in range(kn)]  # fmt: skip
    out.append(Case("Kahan 30x30", kah, [1.0] * kn))
    me, ne = (200, 6) if quick else (1000, 6)
    eq = [[1.0 + j * 2.0**-52 for _ in range(me)] for j in range(ne)]
    for j in range(ne):
        eq[j][j] += 1e-3 * (j + 1)
    out.append(Case(f"near-equal columns {me}x{ne}", eq, [1.0 + 2.0**-40 * i for i in range(me)]))
    rng = make_rng(problem_seed("APPA-KU"))
    mk = 300 if quick else 1500
    adv = [[(1.0 + 2.0**-52 * below(rng, 1 << 20)) * (-1) ** (i * j) for i in range(mk)]
           for j in range(8)]  # fmt: skip
    out.append(Case(f"1 + k u entries {mk}x8", adv, [1.0 - 2.0**-53 * i for i in range(mk)]))
    mz = 100 if quick else 300
    z, zb = _uniform_cols("APPA-ZERO", mz, 10)
    for j in range(10):
        z[j][j] = 0.0
    out.append(Case(f"zero leading entries {mz}x10", z, zb))
    out.append(_random_search(40 if quick else 200))
    return out


def _random_search(tries: int) -> Case:
    """Return the 12 x 4 matrix with the largest per-step ratio among ``tries`` seeded draws."""
    rng = make_rng(problem_seed("APPA-SEARCH"))
    choices = (1.0, 1.0 + 2.0**-52, 1.0 - 2.0**-53, 3.0, 1.0 / 3.0)
    best: tuple[float, Case] | None = None
    for t in range(tries):
        cols = [[choices[below(rng, 5)] * (1 - 2 * (rng.getrandbits(1))) for _ in range(12)]
                for _ in range(4)]  # fmt: skip
        b = [(1.0, 1.0 / 3.0, 0.1)[below(rng, 3)] for _ in range(12)]
        case = Case(f"random-search draw {t} 12x4", cols, b)
        try:
            r = check_case(case)
        except ArithmeticError:
            continue
        if best is None or r["step"] > best[0]:
            best = (r["step"], case)
    if best is None:
        msg = "no full-rank draw"
        raise ArithmeticError(msg)
    return best[1]


def run(*, quick: bool) -> tuple[list[tuple[str, dict[str, float]]], dict[str, float]]:
    """Every case's ratios and the worst of each ratio."""
    results = [(c.name, check_case(c)) for c in cases(quick=quick)]
    worst = {k: max(r[k] for _, r in results) for k in RATIOS}
    return results, worst
