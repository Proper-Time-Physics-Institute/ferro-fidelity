# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The test problems of ADR-0011's families (ROADMAP 7.1; TST-006, NUM-021 to NUM-025).

Every problem is built deterministically: its pseudo-random draws come from
:func:`vectors_gen.sampling.make_rng` seeded with the first 8 bytes of
SHA-256("<LSQ_SEED>:<construction name>") and exact binary64 operations only; every exact value is
formed in mpmath at :data:`BUILD_PREC` bits (or exactly, in rational arithmetic) and then rounded
**once** to the data the solver receives: binary64 for the f64 problems, the nearest double word
(``hi = RN(x)``, ``lo = RN(x - hi)``) for the double-double problems. A problem whose data are the
same in both precisions (integers, or the binary64 trend-plus-harmonics design) has precision
``BOTH``. The families are ADR-0011's (Evidence, "Test families"); the NIST data sets are in
:mod:`vectors_gen.lsq_nist`.
"""

from __future__ import annotations

import hashlib
import math
import random
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any

from mpmath import mp, mpf

from vectors_gen.lsq_model import EPS_LOG2, gamma, mpf_fraction
from vectors_gen.sampling import DD, below, make_rng, uniform

Num = Any
LSQ_SEED = 20261207
BUILD_PREC = 320
REPO = Path(__file__).resolve().parents[2]
REAL_BACKENDS = REPO / "tests" / "vectors" / "real-backends.toml"


class ProblemError(ValueError):
    """A problem cannot be built as specified."""


@dataclass(frozen=True)
class LsqProblem:
    """A least-squares problem: column-major m x n design, data, optional weights or V."""

    name: str
    family: str
    precision: str  # "F64", "DD" or "BOTH"
    m: int
    n: int
    a: tuple[DD, ...]
    b: tuple[DD, ...]
    weights: tuple[DD, ...] | None = None
    cov: tuple[DD, ...] | None = None
    note: str = ""
    integer: bool = False


@dataclass(frozen=True)
class MatrixProblem:
    """A symmetric n x n matrix (column-major, both triangles) for Cholesky or Jacobi."""

    name: str
    family: str
    precision: str
    n: int
    a: tuple[DD, ...]
    b: tuple[DD, ...] = ()
    note: str = ""
    integer: bool = False


def problem_seed(name: str) -> int:
    """Seed of one construction: the first 8 bytes of SHA-256("<LSQ_SEED>:<name>")."""
    return int.from_bytes(hashlib.sha256(f"{LSQ_SEED}:{name}".encode()).digest()[:8], "big")


def to_fraction(v: Num) -> Fraction:
    """Exact value of an mpf, int or Fraction."""
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v)
    return mpf_fraction(v)


def round_to(v: Num, precision: str) -> DD:
    """Round once to binary64 (``F64``) or to the nearest double word (``DD``)."""
    q = to_fraction(v)
    hi = float(q)  # correctly rounded
    if precision == "F64" or not math.isfinite(hi):
        return (hi, 0.0)
    return (hi, float(q - Fraction(hi)))


def dd_value(x: DD) -> Fraction:
    """Exact value hi + lo."""
    return Fraction(x[0]) + Fraction(x[1])


def exact(x: int | Fraction) -> DD:
    """Return an exactly representable binary64 input."""
    v = float(x)
    if Fraction(v) != Fraction(x):
        msg = f"{x} is not a binary64 number"
        raise ProblemError(msg)
    return (v, 0.0)


# ------------------------------------------------------------------------ constructions
def _reflect(vec: Sequence[Num], cols: list[list[Num]]) -> None:
    """Apply H = I - 2 u u^T / u^T u to every column of ``cols`` (exactly orthogonal at BUILD)."""
    uu = mp.fsum(u * u for u in vec)
    for c in cols:
        t = 2 * mp.fsum(u * x for u, x in zip(vec, c, strict=True)) / uu
        c[:] = [x - t * u for x, u in zip(c, vec, strict=True)]


@dataclass(frozen=True)
class Exact:
    """A designed problem in mpmath before rounding (columns, x, residual direction)."""

    cols: list[list[Num]]
    x: list[Num]
    perp: list[Num]  # unit vector orthogonal to the exact range


def designed(name: str, m: int, n: int, sigmas: Sequence[Num]) -> Exact:
    """Return A = H(u1) H(u2) [diag(sigma) H(w2) H(w1); 0] with reflectors from seeded vectors.

    Also a coefficient vector x (entries uniform in [-1, 1)) and a unit vector orthogonal to the
    range of the exact A (H(u1) H(u2) applied to a seeded vector with zeros in rows 1..n).
    """
    rng = make_rng(problem_seed(name))
    with mp.workprec(BUILD_PREC):
        u1 = [mpf(uniform(rng, -1.0, 1.0)) for _ in range(m)]
        u2 = [mpf(uniform(rng, -1.0, 1.0)) for _ in range(m)]
        w1 = [mpf(uniform(rng, -1.0, 1.0)) for _ in range(n)]
        w2 = [mpf(uniform(rng, -1.0, 1.0)) for _ in range(n)]
        # columns of V^T = H(w2) H(w1): apply to the identity's columns
        vt = [[mpf(1) if i == j else mpf(0) for i in range(n)] for j in range(n)]
        _reflect(w1, vt)
        _reflect(w2, vt)
        cols = [[sigmas[i] * vt[j][i] for i in range(n)] + [mpf(0)] * (m - n) for j in range(n)]
        z = [mpf(0)] * n + [mpf(uniform(rng, -1.0, 1.0)) for _ in range(m - n)]
        work = [*cols, z]
        _reflect(u2, work)
        _reflect(u1, work)
        nz = mp.sqrt(mp.fsum(v * v for v in work[n]))
        perp = [v / nz for v in work[n]]
        x = [mpf(uniform(rng, -1.0, 1.0)) for _ in range(n)]
        return Exact(work[:n], x, perp)


def geometric(kappa: Num, n: int) -> list[Num]:
    """sigma_i = kappa^(-(i - 1)/(n - 1)), i = 1..n."""
    with mp.workprec(BUILD_PREC):
        return [mpf(kappa) ** (-mpf(i) / (n - 1)) for i in range(n)]


def round_cols(cols: Sequence[Sequence[Num]], precision: str) -> tuple[DD, ...]:
    """Column-major rounded data."""
    return tuple(round_to(v, precision) for c in cols for v in c)


def data_for(
    a: tuple[DD, ...], shape: tuple[int, int], ex: Exact, *, ratio: Fraction, precision: str
) -> tuple[DD, ...]:
    """Return b = RN(A^ x + c perp), ||c perp|| = ratio ||A^ x|| / sqrt(1 - ratio^2), A^ rounded."""
    m, n = shape
    with mp.workprec(BUILD_PREC):
        ax = [mp.fsum(mpf(dd_value(a[j * m + i])) * ex.x[j] for j in range(n)) for i in range(m)]
        if ratio == 0:
            return tuple(round_to(v, precision) for v in ax)
        nax = mp.sqrt(mp.fsum(v * v for v in ax))
        rq = mpf(ratio.numerator) / ratio.denominator
        c = rq * nax / mp.sqrt(1 - rq * rq)
        return tuple(round_to(v + c * p, precision) for v, p in zip(ax, ex.perp, strict=True))


#: WELL: sizes, condition numbers per precision (log10), data kinds (label, ||r||/||b||).
WELL_SIZES = ((20, 5), (100, 10), (512, 31))
WELL_KAPPA_LOG10 = {"F64": (1, 4, 8), "DD": (1, 4, 8, 12, 20)}
DATA_KINDS = (("R0", Fraction(0)), ("R1E-3", Fraction(1, 1000)), ("R5E-1", Fraction(1, 2)))


def well_matrix(m: int, n: int, k10: int) -> Exact:
    """Return the exact WELL matrix of size m x n and kappa_2 = 10^k10."""
    return designed(f"WELL-{m}X{n}-K1E{k10}", m, n, geometric(mpf(10) ** k10, n))


def well_problems(sizes: Sequence[tuple[int, int]] = WELL_SIZES) -> list[LsqProblem]:
    """WELL: A = U diag(sigma) V^T, consistent and inconsistent data (ADR-0011)."""
    out = []
    for m, n in sizes:
        for prec in ("F64", "DD"):
            for k10 in WELL_KAPPA_LOG10[prec]:
                ex = well_matrix(m, n, k10)
                a = round_cols(ex.cols, prec)
                for label, ratio in DATA_KINDS:
                    out.append(
                        LsqProblem(
                            f"WELL-{m}X{n}-K1E{k10}-{label}-{prec}", "WELL", prec, m, n, a,
                            data_for(a, (m, n), ex, ratio=ratio, precision=prec),
                            note=f"kappa_2 = 1e{k10} by construction; ||r||/||b|| ~ {ratio}",
                        )
                    )  # fmt: skip
    return out


GRADED_SIZES = ((20, 5), (100, 10))
GRADED_KAPPA_LOG10 = (4, 8)
GRADED_COL_EXP = 40
GRADED_ROW_LOG10 = 12


def _scaled(x: DD, e: int) -> DD:
    return (math.ldexp(x[0], e), math.ldexp(x[1], e))


def graded_problems(sizes: Sequence[tuple[int, int]] = GRADED_SIZES) -> list[LsqProblem]:
    """GRADED: WELL with columns scaled by 2^(-40..40) and with stiff weights 10^(12..-12)."""
    out = []
    label, ratio = DATA_KINDS[1]
    for m, n in sizes:
        for prec in ("F64", "DD"):
            for k10 in GRADED_KAPPA_LOG10:
                ex = well_matrix(m, n, k10)
                a = round_cols(ex.cols, prec)
                b = data_for(a, (m, n), ex, ratio=ratio, precision=prec)
                exps = [round(-GRADED_COL_EXP + 2 * GRADED_COL_EXP * j / (n - 1)) for j in range(n)]
                ac = tuple(_scaled(a[j * m + i], exps[j]) for j in range(n) for i in range(m))
                base = f"GRADED-{m}X{n}-K1E{k10}"
                out.append(LsqProblem(
                    f"{base}-COLS-{prec}", "GRADED", prec, m, n, ac, b,
                    note=f"WELL {label} with column j scaled by 2^{exps}",
                ))  # fmt: skip
                with mp.workprec(BUILD_PREC):
                    w = tuple(
                        round_to(mpf(10) ** (GRADED_ROW_LOG10 - mpf(2 * GRADED_ROW_LOG10) * i
                                             / (m - 1)), "F64")
                        for i in range(m)
                    )  # fmt: skip
                out.append(LsqProblem(
                    f"{base}-ROWS-SORTED-{prec}", "GRADED", prec, m, n, a, b, weights=w,
                    note="weights RN(10^(12 - 24 i/(m - 1))), rows in decreasing weight",
                ))  # fmt: skip
                rev_a = tuple(a[j * m + (m - 1 - i)] for j in range(n) for i in range(m))
                out.append(LsqProblem(
                    f"{base}-ROWS-REVERSED-{prec}", "GRADED", prec, m, n, rev_a, b[::-1],
                    weights=w[::-1], note="the sorted problem with its rows reversed",
                ))  # fmt: skip
    return out


NEARRANK_SIZES = ((20, 5), (100, 10))


def nearrank_problems(
    sizes: Sequence[tuple[int, int]] = NEARRANK_SIZES,
    sigma_ratio: Callable[[tuple[DD, ...], int, int], Num] | None = None,
) -> list[LsqProblem]:
    """NEARRANK: sigma_min/sigma_max of A_s near 10 tau_r (full rank) and tau_r/10 (rank n - 1).

    Columns 1..n-1 have entries k 2^-10 (k a seeded integer, 0 < |k| < 1024); column n is
    column 1 + column 2 + delta s_i with s_i = +-1 seeded and delta = q 2^-p (q an integer in
    [8, 15], or fewer bits where the data need it) chosen from the measured ratio at a trial
    delta, so that the data are exactly representable (binary64, or a double word for the
    double-double problems) and the achieved ratio is within a factor 2 of the target.
    ``sigma_ratio`` measures sigma_min/sigma_max of the equilibrated design (default:
    :func:`vectors_gen.lsq_reference.sigma_ratio`).
    """
    if sigma_ratio is None:
        from vectors_gen.lsq_reference import sigma_ratio as default_ratio  # noqa: PLC0415

        sigma_ratio = default_ratio
    out = []
    for m, n in sizes:
        base, signs, b = nearrank_parts(f"NEARRANK-{m}X{n}", m, n)
        for prec in ("F64", "DD"):
            tau = max(m, n) * Fraction(2) ** EPS_LOG2[prec]
            for label, target in (("FULL", 10 * tau), ("DEF", tau / 10)):
                name = f"NEARRANK-{m}X{n}-{label}-{prec}"
                trial = Fraction(1, 2**20)
                got = to_fraction(sigma_ratio(_nearrank(name, base, signs, trial, prec), m, n))
                a, delta = _representable(name, base, signs, trial * target / got, prec)
                achieved = to_fraction(sigma_ratio(a, m, n))
                if not target / 2 <= achieved <= target * 2:
                    msg = f"NEARRANK-{m}X{n}-{label}-{prec}: ratio {float(achieved):.3g}"
                    raise ProblemError(msg)
                out.append(LsqProblem(
                    f"NEARRANK-{m}X{n}-{label}-{prec}", "NEARRANK", prec, m, n, a, b,
                    note=(f"sigma_min/sigma_max(A_s) = {float(achieved):.3g} against the target "
                          f"{float(target):.3g} (tau_r = {float(tau):.3g}); delta = {delta}"),
                ))  # fmt: skip
    return out


def nearrank_parts(
    name: str, m: int, n: int
) -> tuple[list[list[Fraction]], list[int], tuple[DD, ...]]:
    """Return the seeded columns k 2^-10, the signs s_i and the data b of a NEARRANK design."""
    rng = make_rng(problem_seed(name))
    base = [[Fraction(_nonzero(rng, 1023), 1024) for _ in range(m)] for _ in range(n - 1)]
    signs = [1 if rng.getrandbits(1) else -1 for _ in range(m)]
    b = tuple(exact(Fraction(_nonzero(rng, 1023), 1024)) for _ in range(m))
    return base, signs, b


def nearrank_design(
    name: str, base: list[list[Fraction]], signs: list[int], delta: Fraction, prec: str
) -> tuple[DD, ...]:
    """Return the NEARRANK design for ``delta`` (exactly representable, else ProblemError)."""
    return _nearrank(name, base, signs, delta, prec)


def _nearrank(
    name: str, base: list[list[Fraction]], signs: list[int], delta: Fraction, prec: str
) -> tuple[DD, ...]:
    """Return the columns of ``base``, then column 1 + column 2 + delta s, exactly rounded."""
    last = [base[0][i] + base[1][i] + delta * s for i, s in enumerate(signs)]
    out = []
    for c in [*base, last]:
        for v in c:
            r = round_to(v, prec)
            if dd_value(r) != v:
                msg = f"{name}: {v} is not representable"
                raise ProblemError(msg)
            out.append(r)
    return tuple(out)


def _nonzero(rng: random.Random, k: int) -> int:
    """Return a seeded integer in [-k, k] other than 0."""
    while True:
        v = below(rng, 2 * k + 1) - k
        if v:
            return v


def _round_bits(q: Fraction, bits: int) -> Fraction:
    """Return q rounded down to ``bits`` significant bits (an integer < 2^bits times 2^e)."""
    e = q.numerator.bit_length() - q.denominator.bit_length() - bits
    while Fraction(2) ** (e + bits) <= q:
        e += 1
    while Fraction(2) ** (e + bits - 1) > q:
        e -= 1
    return Fraction(math.floor(q / Fraction(2) ** e)) * Fraction(2) ** e


def _representable(
    name: str, base: list[list[Fraction]], signs: list[int], delta: Fraction, prec: str
) -> tuple[tuple[DD, ...], Fraction]:
    """Return the design and delta rounded down to 4 significant bits, or fewer if needed.

    Fewer bits (down to 1) are used when the data would not be exactly representable.
    """
    for bits in (4, 3, 2, 1):
        d = _round_bits(delta, bits)
        try:
            return _nearrank(name, base, signs, d, prec), d
        except ProblemError:
            continue
    msg = f"{name}: no representable delta near {float(delta):.3g}"
    raise ProblemError(msg)


RANKDEF_M, RANKDEF_N = 20, 5


def rankdef_problems() -> list[LsqProblem]:
    """RANKDEF: integer designs with an exact dependency; exact rank by rational arithmetic."""
    out = []
    m, n = RANKDEF_M, RANKDEF_N
    for kind in ("SUM", "DUP", "ZERO"):
        rng = make_rng(problem_seed(f"RANKDEF-{kind}"))
        cols = [[_nonzero(rng, 9) for _ in range(m)] for _ in range(n)]
        if kind == "SUM":
            cols[4] = [x + y for x, y in zip(cols[0], cols[1], strict=True)]
        elif kind == "DUP":
            cols[3] = list(cols[1])
        else:
            cols[2] = [0] * m
        b = tuple(exact(_nonzero(rng, 9)) for _ in range(m))
        out.append(LsqProblem(
            f"RANKDEF-{kind}-BOTH", "RANKDEF", "BOTH", m, n,
            tuple(exact(v) for c in cols for v in c), b, integer=True,
            note={"SUM": "column 5 = column 1 + column 2", "DUP": "column 4 = column 2",
                  "ZERO": "column 3 = 0"}[kind],
        ))  # fmt: skip
    rng = make_rng(problem_seed("RANKDEF-ZW"))
    mz = 8
    cols = [[_nonzero(rng, 9) for _ in range(mz)] for _ in range(n)]
    w = tuple(exact(1 if i < 3 else 0) for i in range(mz))
    out.append(LsqProblem(
        "RANKDEF-ZW-BOTH", "RANKDEF", "BOTH", mz, n, tuple(exact(v) for c in cols for v in c),
        tuple(exact(_nonzero(rng, 9)) for _ in range(mz)), weights=w, integer=True,
        note="weights 1 on rows 1..3 and 0 on rows 4..8: m_used = 3 < n",
    ))  # fmt: skip
    return out


KAHAN_N = 30
#: Kahan's parameter theta per precision and the row-scaling perturbation rho (rows scaled by
#: 1 - rho (i - 1)), which keeps the column order under pivoting without moving sigma_min. theta
#: puts the smallest pivot s^29 at about 3 tau_r, so every pivot passes the rank test while
#: sigma_min/sigma_max of the rounded data is about 1e-8 tau_r (2.9e-23 in f64, 2.8e-39 in
#: double-double; checked by the tests and the adr-figures block of ADR-0011).
KAHAN_THETA = {"F64": "0.344", "DD": "0.0974"}
KAHAN_RHO = "1e-10"


def kahan_problems() -> list[LsqProblem]:
    """KAHAN: R = diag(1 - rho(i - 1)) diag(s^(i-1)) (I - c strict-upper ones), n = 30."""
    out = []
    n = KAHAN_N
    for prec in ("F64", "DD"):
        with mp.workprec(BUILD_PREC):
            th = mpf(KAHAN_THETA[prec])
            s, c, rho = mp.sin(th), mp.cos(th), mpf(KAHAN_RHO)
            cols = [
                [(1 - rho * i) * s**i * (1 if i == j else -c if i < j else 0) for i in range(n)]
                for j in range(n)
            ]
        out.append(LsqProblem(
            f"KAHAN-N{n}-{prec}", "KAHAN", prec, n, n, round_cols(cols, prec),
            tuple(exact(1) for _ in range(n)),
            note=f"theta = {KAHAN_THETA[prec]}, rows scaled by 1 - {KAHAN_RHO} (i - 1); b = 1",
        ))  # fmt: skip
    return out


TRENDHARM_M = (512, 12500)
#: The 14 frequencies (binary64); pairs 5-6 and 9-10 nearly equal (relative 1e-5 and 1e-6).
TRENDHARM_NU = (
    "3.0", "7.5", "12.25", "20.0", "31.5", "31.5e0*1.00001", "47.0", "66.25", "90.5",
    "90.5e0*1.000001", "121.0", "160.75", "211.5", "280.0",
)  # fmt: skip
TRENDHARM_NOISE = Fraction(1, 100)


def trendharm_nu() -> list[float]:
    """Return the frequencies as binary64 (a product written "a*b" is RN(a b))."""
    out = []
    for text in TRENDHARM_NU:
        if "*" in text:
            x, y = text.split("*")
            out.append(float(x) * float(y))
        else:
            out.append(float(text))
    return out


def trendharm_grid(m: int) -> list[float]:
    """t_j = RN((2j - (m - 1))/(m - 1)), j = 0..m-1: symmetric, endpoints +-1, no zero (m even)."""
    return [float(Fraction(2 * j - (m - 1), m - 1)) for j in range(m)]


@cache
def dd_trig_bound() -> Fraction:
    """Return the registered absolute bound of the double-double sin and cos, in units of 2^-106."""
    with REAL_BACKENDS.open("rb") as fh:
        rows = {v["id"]: v for v in tomllib.load(fh)["vector"]}
    bound = max(Fraction(rows[k]["tolerance"]["abs"]) for k in
                ("REAL-DD-SIN-ABS-ERR", "REAL-DD-COS-ABS-ERR"))  # fmt: skip
    return bound / 2**106


def boundary_margin(value: Num) -> Fraction:
    """Distance of an exact value from the nearest binary64 rounding boundary (midpoint)."""
    q = to_fraction(value)
    y = float(q)
    lo = (Fraction(y) + Fraction(math.nextafter(y, -math.inf))) / 2
    hi = (Fraction(y) + Fraction(math.nextafter(y, math.inf))) / 2
    return min(q - lo, hi - q)


def trendharm_design(m: int) -> tuple[list[list[float]], list[str]]:
    """Return the binary64 design 1, t, RN(t^2), RN(sin nu_i t), RN(cos nu_i t), and failures.

    The argument nu_i t_j is the exact product (a double word). Each correctly rounded entry must
    lie farther from a binary64 rounding boundary than the registered double-double sin/cos bound
    plus 2^-150 (the reference's own error at 192 bits), so that the leading word of the
    double-double sin/cos is the same binary64 number (ADR-0011, TRENDHARM).
    """
    t = trendharm_grid(m)
    cols: list[list[float]] = [[1.0] * m, list(t), [x * x for x in t]]
    bad: list[str] = []
    allowed = dd_trig_bound() + Fraction(1, 2**150)
    with mp.workprec(192):
        for i, nu in enumerate(trendharm_nu()):
            sc: list[float] = []
            cc: list[float] = []
            for j, x in enumerate(t):
                arg = mp.fmul(nu, x, exact=True)
                for fn, out, label in ((mp.sin, sc, "sin"), (mp.cos, cc, "cos")):
                    v = fn(arg)
                    if boundary_margin(v) <= allowed:
                        bad.append(f"{label}(nu_{i + 1} t_{j})")
                    out.append(float(to_fraction(v)))
            cols += [sc, cc]
    return cols, bad


def trendharm_problems(sizes: Sequence[int] = TRENDHARM_M) -> list[LsqProblem]:
    """TRENDHARM: the consumer's shape, n = 31, binary64 data for both precisions."""
    out = []
    for m in sizes:
        cols, bad = trendharm_design(m)
        if bad:
            msg = f"TRENDHARM m = {m}: entries too close to a rounding boundary: {bad[:5]}"
            raise ProblemError(msg)
        n = len(cols)
        rng = make_rng(problem_seed(f"TRENDHARM-M{m}"))
        x = [uniform(rng, -1.0, 1.0) for _ in range(n)]
        with mp.workprec(BUILD_PREC):
            ax = [mp.fsum(mpf(cols[j][i]) * x[j] for j in range(n)) for i in range(m)]
            scale = mp.sqrt(mp.fsum(v * v for v in ax) / m)
            noise = mpf(TRENDHARM_NOISE.numerator) / TRENDHARM_NOISE.denominator
            b = tuple(round_to(v + noise * scale * uniform(rng, -1.0, 1.0), "F64") for v in ax)
        out.append(LsqProblem(
            f"TRENDHARM-M{m}-BOTH", "TRENDHARM", "BOTH", m, n,
            tuple((v, 0.0) for c in cols for v in c), b,
            note="columns 1, t, t^2, sin, cos of 14 frequencies; b = A x + 1 % noise, binary64",
        ))  # fmt: skip
    return out


GLS_M, GLS_N = 64, 4
GLS_RHO = ("0.5", "0.9", "0.999")
#: The non-positive-definite V: AR(1) with rho = 0.5 and V_kk = 1/8 at k = 20 (1-based).
GLS_NOTPD_COLUMN = 20


def ar1(rho: str, m: int, precision: str) -> tuple[DD, ...]:
    """V_ij = rho^|i - j| (rho the exact decimal), each entry rounded once."""
    r = Fraction(rho)
    return tuple(round_to(r ** abs(i - j), precision) for j in range(m) for i in range(m))


def gls_problems(*, small: bool = False) -> list[LsqProblem]:
    """GLS: m = 64, n = 4, AR(1) observation covariances and a non-positive-definite V.

    ``small`` (the pytest subset): the f64 problems with rho = 0.5 and the non-definite V only.
    """
    out = []
    m, n = GLS_M, GLS_N
    ex = designed(f"GLS-{m}X{n}", m, n, geometric(10, n))
    for prec in ("F64",) if small else ("F64", "DD"):
        a = round_cols(ex.cols, prec)
        b = data_for(a, (m, n), ex, ratio=Fraction(1, 10), precision=prec)
        for rho in GLS_RHO[:1] if small else GLS_RHO:
            out.append(LsqProblem(
                f"GLS-RHO{rho}-{prec}", "GLS", prec, m, n, a, b, cov=ar1(rho, m, prec),
                note=f"V_ij = {rho}^|i - j| rounded once; A WELL-type, kappa_2 = 10",
            ))  # fmt: skip
        v = list(ar1("0.5", m, prec))
        k = GLS_NOTPD_COLUMN - 1
        v[k * m + k] = exact(Fraction(1, 8))
        out.append(LsqProblem(
            f"GLS-NOTPD-{prec}", "GLS", prec, m, n, a, b, cov=tuple(v),
            note=f"AR(1) rho = 0.5 with V_kk = 1/8 at k = {GLS_NOTPD_COLUMN}: breakdown there",
        ))  # fmt: skip
    return out


# ------------------------------------------------------------------------ CHOL and EIG
def _sym(n: int, f: Callable[[int, int], Num], precision: str) -> tuple[DD, ...]:
    return tuple(round_to(f(i, j), precision) for j in range(n) for i in range(n))


def _times_ones(a: tuple[DD, ...], n: int, precision: str) -> tuple[DD, ...]:
    return tuple(
        round_to(sum(dd_value(a[j * n + i]) for j in range(n)), precision) for i in range(n)
    )


def spectral(name: str, lams: Sequence[Num]) -> list[list[Num]]:
    """Q diag(lambda) Q^T with Q = H(w1) H(w2) from seeded vectors (exact at BUILD_PREC)."""
    n = len(lams)
    rng = make_rng(problem_seed(name))
    with mp.workprec(BUILD_PREC):
        w1 = [mpf(uniform(rng, -1.0, 1.0)) for _ in range(n)]
        w2 = [mpf(uniform(rng, -1.0, 1.0)) for _ in range(n)]
        q = [[mpf(1) if i == j else mpf(0) for i in range(n)] for j in range(n)]
        _reflect(w2, q)
        _reflect(w1, q)  # columns of Q
        return [[mp.fsum(q[k][i] * lams[k] * q[k][j] for k in range(n)) for i in range(n)]
                for j in range(n)]  # fmt: skip


CHOL_SPD_N = 10
CHOL_KAPPA_LOG10 = {"F64": (1, 4, 8, 12), "DD": (1, 4, 8, 12, 16, 20, 24)}
THM107_N = 10
THM107_MARGIN = Fraction(3, 2)


def _ldl(rows: Sequence[Sequence[Fraction]]) -> tuple[list[Fraction], int]:
    """Exact d_j of A = L D L^T until the first d_j <= 0 (returned 1-based, else 0)."""
    n = len(rows)
    a = [list(r) for r in rows]
    ds: list[Fraction] = []
    for j in range(n):
        d = a[j][j]
        ds.append(d)
        if d <= 0:
            return ds, j + 1
        for i in range(j + 1, n):
            f = a[i][j] / d
            for k in range(j + 1, n):
                a[i][k] -= f * a[j][k]
    return ds, 0


def chol_problems(*, small: bool = False) -> list[MatrixProblem]:
    """CHOL: Pascal, Hilbert, WELL-type SPD, Theorem 10.7's boundary, breakdowns, a zero pivot."""
    out = []
    pascal = range(4, 7) if small else range(4, 17)
    for n in pascal:
        a = _sym(n, lambda i, j: math.comb(i + j, i), "F64")
        out.append(
            MatrixProblem(
                f"CHOL-PASCAL-N{n}-BOTH",
                "CHOL",
                "BOTH",
                n,
                a,
                _times_ones(a, n, "F64"),
                "P_ij = C(i + j, i)",
                integer=True,
            )
        )
    for n in range(4, 7) if small else range(4, 13):
        for prec in ("F64", "DD"):
            a = _sym(n, lambda i, j: Fraction(1, i + j + 1), prec)
            out.append(
                MatrixProblem(
                    f"CHOL-HILBERT-N{n}-{prec}",
                    "CHOL",
                    prec,
                    n,
                    a,
                    _times_ones(a, n, prec),
                    "H_ij = 1/(i + j + 1) rounded",
                )
            )
    for prec in ("F64", "DD"):
        for k10 in CHOL_KAPPA_LOG10[prec][:2] if small else CHOL_KAPPA_LOG10[prec]:
            exm = spectral(f"CHOL-SPD-K1E{k10}", geometric(mpf(10) ** k10, CHOL_SPD_N))
            a = tuple(round_to(v, prec) for c in exm for v in c)
            out.append(
                MatrixProblem(
                    f"CHOL-SPD-K1E{k10}-{prec}",
                    "CHOL",
                    prec,
                    CHOL_SPD_N,
                    a,
                    _times_ones(a, CHOL_SPD_N, prec),
                    f"Q diag(lambda) Q^T, kappa_2 = 1e{k10}",
                )
            )
        out.append(thm107_problem(prec))
    for name, ds in (("INDEF-N6", (1, 2, 1, -1, 3, 1)), ("INDEF-N8", (1, 1, 2, 1, 1, 1, -2, 1)),
                     ("ZEROPIV-N5", (1, 1, 0, 1, 1))):  # fmt: skip
        n = len(ds)
        rng = make_rng(problem_seed(f"CHOL-{name}"))
        low = [[1 if i == j else (below(rng, 7) - 3 if i > j else 0) for j in range(n)]
               for i in range(n)]  # fmt: skip
        full = [[sum(low[i][k] * ds[k] * low[j][k] for k in range(n)) for j in range(n)]
                for i in range(n)]  # fmt: skip
        a = tuple(exact(full[i][j]) for j in range(n) for i in range(n))
        col = next(k + 1 for k, d in enumerate(ds) if d <= 0)
        out.append(
            MatrixProblem(
                f"CHOL-{name}-BOTH",
                "CHOL",
                "BOTH",
                n,
                a,
                _times_ones(a, n, "F64"),
                f"L diag{ds} L^T, breakdown at column {col}",
                integer=True,
            )
        )
    return out


def thm107_problem(precision: str) -> MatrixProblem:
    """H = I + t E (E seeded, symmetric, zero diagonal), lambda_min(H) = 1.5 n gamma/(1 - gamma).

    gamma = gamma_(n+1) of ``precision``: just inside Higham's Theorem 10.7 (n = 10). The exact
    lambda_min of the rounded matrix is checked by :mod:`vectors_gen.lsq_reference`.
    """
    n = THM107_N
    rng = make_rng(problem_seed("CHOL-THM107"))
    g = gamma(n + 1, precision)
    target = THM107_MARGIN * n * g / (1 - g)
    with mp.workprec(BUILD_PREC):
        e = [[mpf(0)] * n for _ in range(n)]
        for j in range(n):
            for i in range(j):
                e[i][j] = e[j][i] = mpf(uniform(rng, -1.0, 1.0))
        lam = min(mp.eigsy(mp.matrix(e), eigvals_only=True))
        t = (1 - mpf(target.numerator) / target.denominator) / (-lam)
        a = tuple(round_to(1 if i == j else t * e[i][j], precision) for j in range(n)
                  for i in range(n))  # fmt: skip
    return MatrixProblem(
        f"CHOL-THM107-N{n}-{precision}",
        "CHOL",
        precision,
        n,
        a,
        _times_ones(a, n, precision),
        "unit diagonal, lambda_min = 1.5 n gamma_(n+1)/(1 - gamma_(n+1))",
    )


EIG_GRADED_N = (8, 16)
EIG_GRADED_LOG10 = 10
EIG_TRIDIAG_N = (8, 32, 64)
EIG_INDEF = ("-4", "-2.5", "-1", "-0.5", "0.25", "0.5", "1", "2", "3", "5")
EIG_DIAG = ("3", "-1", "2", "0.5", "7", "-4")
#: Hilbert eigenproblems (added 2026-12-09, issue #38: NUM-025's acceptance names Hilbert); last in
#: the family so that the rows of the earlier problems keep their place in ``lsq_eig``.
EIG_HILBERT_N = (4, 8, 12)


def eig_problems(*, small: bool = False) -> list[MatrixProblem]:
    """EIG: graded SPD, 1-2-1, W21+, I + u u^T, indefinite, diagonal, n = 1, 2, 64, Hilbert."""
    out = []
    for n in EIG_GRADED_N[:1] if small else EIG_GRADED_N:
        base = spectral(f"EIG-GRADED-N{n}", geometric(10, n))
        with mp.workprec(BUILD_PREC):
            d = [mpf(10) ** (-EIG_GRADED_LOG10 + mpf(2 * EIG_GRADED_LOG10) * i / (n - 1))
                 for i in range(n)]  # fmt: skip
            h = [[d[i] * base[j][i] * d[j] for i in range(n)] for j in range(n)]
        for prec in ("F64", "DD"):
            a = tuple(round_to(v, prec) for c in h for v in c)
            out.append(
                MatrixProblem(
                    f"EIG-GRADED-N{n}-{prec}",
                    "EIG",
                    prec,
                    n,
                    a,
                    (),
                    "D A D, D_ii = 10^(-10..10), A SPD with kappa 10",
                )
            )
    for n in EIG_TRIDIAG_N[:1] if small else EIG_TRIDIAG_N:
        a = _sym(n, lambda i, j: 2 if i == j else -1 if abs(i - j) == 1 else 0, "F64")
        out.append(
            MatrixProblem(
                f"EIG-TRIDIAG121-N{n}-BOTH",
                "EIG",
                "BOTH",
                n,
                a,
                (),
                "2 on the diagonal, -1 next to it",
                integer=True,
            )
        )
    a = _sym(21, lambda i, j: abs(10 - i) if i == j else 1 if abs(i - j) == 1 else 0, "F64")
    out.append(
        MatrixProblem(
            "EIG-WILKINSON21-BOTH",
            "EIG",
            "BOTH",
            21,
            a,
            (),
            "W21+: |10 - i| on the diagonal, 1 next to it",
            integer=True,
        )
    )
    rng = make_rng(problem_seed("EIG-RANKONE-N8"))
    u = [1 + below(rng, 3) for _ in range(8)]
    a = _sym(8, lambda i, j: (i == j) + u[i] * u[j], "F64")
    out.append(
        MatrixProblem(
            "EIG-RANKONE-N8-BOTH", "EIG", "BOTH", 8, a, (), f"I + u u^T, u = {u}", integer=True
        )
    )
    lams = [mpf(Fraction(v).numerator) / Fraction(v).denominator for v in EIG_INDEF]
    h = spectral("EIG-INDEF-N10", lams)
    for prec in ("F64", "DD"):
        out.append(
            MatrixProblem(
                f"EIG-INDEF-N10-{prec}",
                "EIG",
                prec,
                10,
                tuple(round_to(v, prec) for c in h for v in c),
                (),
                f"Q diag({', '.join(EIG_INDEF)}) Q^T",
            )
        )
    dg = [Fraction(v) for v in EIG_DIAG]
    out.append(
        MatrixProblem(
            "EIG-DIAG-N6-BOTH",
            "EIG",
            "BOTH",
            6,
            _sym(6, lambda i, j: dg[i] if i == j else 0, "F64"),
            (),
            "diagonal: no rotation",
            integer=False,
        )
    )
    out.append(
        MatrixProblem("EIG-N1-BOTH", "EIG", "BOTH", 1, (exact(Fraction(5, 2)),), (), "n = 1")
    )
    out.append(
        MatrixProblem(
            "EIG-N2-BOTH",
            "EIG",
            "BOTH",
            2,
            _sym(2, lambda i, j: (2, 1, 1, 3)[2 * i + j], "F64"),
            (),
            "n = 2",
            integer=True,
        )
    )
    for n in EIG_HILBERT_N[:1] if small else EIG_HILBERT_N:
        for prec in ("F64", "DD"):
            out.append(
                MatrixProblem(
                    f"EIG-HILBERT-N{n}-{prec}",
                    "EIG",
                    prec,
                    n,
                    _sym(n, lambda i, j: Fraction(1, i + j + 1), prec),
                    (),
                    "H_ij = 1/(i + j + 1) rounded",
                )
            )
    return out


def exact_rank(cols: Sequence[Sequence[Fraction]]) -> int:
    """Rank of a rational matrix given by columns (Gaussian elimination, exact)."""
    rows = [list(r) for r in zip(*cols, strict=True)]
    rank = 0
    ncol = len(cols)
    for c in range(ncol):
        piv = next((r for r in range(rank, len(rows)) if rows[r][c] != 0), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][c] != 0:
                f = rows[r][c] / rows[rank][c]
                rows[r] = [x - f * y for x, y in zip(rows[r], rows[rank], strict=True)]
        rank += 1
    return rank


def exact_ldl(p: MatrixProblem) -> tuple[list[Fraction], int]:
    """Exact pivots d_j of the rounded matrix and its breakdown column (0 if positive definite)."""
    n = p.n
    rows = [[dd_value(p.a[j * n + i]) for j in range(n)] for i in range(n)]
    return _ldl(rows)
