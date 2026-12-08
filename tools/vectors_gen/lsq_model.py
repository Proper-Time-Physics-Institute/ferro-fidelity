# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Calibration model of the ADR-0011 algorithms (ROADMAP 7.1; TST-006, NUM-021 to NUM-025).

The statuses, ranks, Jacobi sweep counts, condition-estimator ratios and operation counts that no
theorem fixes are registered from this model (ADR-0011, "Evidence"), as ADR-0010's
``tools/quad_calibration.py`` does for quadrature. Each calibrated row records this file's SHA-256
and the command ``cd tools && uv run python -m vectors_gen lsq-model``. The model is **not** the
Rust implementation and produces no golden table. It follows ADR-0011 operation by operation:

* **Least squares (A1, B1, C1, D1, E1):** diagonal weights by ``fl(fl(sqrt(w_i)) a_ij)``, rows of
  zero weight left out, the weighted rows sorted by decreasing infinity-norm of the design row
  (stable, original index as tie-break); power-of-two column equilibration; Householder QR with
  column pivoting and the column norms recomputed at every step by the two-pass scaled sum; the
  rank test ``|r_kk| > fl(tau_r |r_11|)``; the reflector exactly as specified
  (``v_1 = x_1 + sign(x_1) sigma``, ``beta = 1/(sigma |v_1|)``, ``s = v^T y``, ``t = beta s``,
  ``y_i - t v_i``); back substitution in the stated order; residuals ``b - A x`` from the original
  data; ``rss`` as the square of the scaled two-pass norm; Hager's estimator in Higham's form with
  the alternative vector; the covariance ``R^-1 R^-T`` by column-oriented back substitution.
* **Whitening (B1):** Cholesky of ``V`` (F1), then forward substitution ``R_V^T [A~, b~] = [A, b]``.
* **Cholesky (F1)**, its solve and the estimator on ``A^-1`` by solves with ``R``.
* **Jacobi (G1):** cyclic by rows, Demmel & Veselic's stopping test, Rutishauser's rotation with
  the ``|zeta| <= 2^500`` switch, ``c = 1/sqrt(1 + t^2)``, ``s = c t``, the plain rotation of rows
  and columns, eigenvalues sorted ascending.

**Arithmetic.** f64: Python floats (IEEE binary64, round to nearest even, correctly rounded
``math.sqrt``), which equal mpmath at 53 bits with every operation correctly rounded whenever no
result underflows or overflows (the tests compare the two). Double-double: mpmath at 106 bits,
every operation correctly rounded (an approximation of double-word arithmetic, not a bit-exact
model; inputs are read rounded to 106 bits, although a double word can need up to 107 bits or
more). Its double-double statuses, ranks, sweep and iteration counts are therefore calibrated on
an approximation, which ROADMAP 7.2 verifies against the Rust double-double output. Every
operation +, -, x, / and sqrt is counted, as
the test-only counting backend of ADR-0011's ``-OPS`` rows counts them (multiplications by a power
of two included; comparisons, ``|x|`` and negation are free). Every result is checked against the
model's underflow threshold (f64: a nonzero result below 2^-1022 in magnitude, or a zero product
or quotient of nonzero operands; double-double: a nonzero result below 2^-969, where the low word
of a double word becomes subnormal) and overflow threshold (f64: an infinite result;
double-double: above 2^1023), so that assumption (N) of ADR-0011 Appendix A can be checked on
every registered row.

mpmath (BSD-3-Clause) is used as a black box through its public API; its source is not read, and
no LAPACK, LINPACK, EISPACK or other linear-algebra source was read (clean room, ADR-0004).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from mpmath import mp, mpf

Num = Any
DD = tuple[float, float]
Solver = Callable[[Sequence[Num]], list[Num]]

PRECISIONS = ("F64", "DD")
#: Significand bits of the model arithmetic.
MODEL_PREC = {"F64": 53, "DD": 106}
#: log2 EPSILON of each backend (f64::EPSILON = 2^-52; double-double EPSILON = 2^-104).
EPS_LOG2 = {"F64": -52, "DD": -104}
#: The unit roundoff of ADR-0011's arithmetic model: 2^-53 (f64), 10 * 2^-106 (double-double).
UNIT_ROUNDOFF = {"F64": Fraction(1, 2**53), "DD": Fraction(10, 2**106)}
#: Underflow threshold exponents (results nonzero and below 2^e in magnitude underflow).
UNDERFLOW_LOG2 = {"F64": -1022, "DD": -969}
OVERFLOW_LOG2 = 1023
#: Hager-Higham estimator: at most this many iterations (ADR-0011, D1).
ESTIMATOR_MAX_ITER = 5
#: Jacobi default sweep cap (ADR-0011, G1) and the |zeta| switch 2^500.
DEFAULT_MAX_SWEEPS = 50
ZETA_SWITCH_LOG2 = 500
#: The eigen-solver's order cap N (maintainer decision DP-3).
EIGEN_MAX_N = 64
#: Working precision of the model's exact post-processing (ratios against exact quantities).
EXACT_PREC = 256

F64_TINY = math.ldexp(1.0, -1022)


class ModelError(ArithmeticError):
    """A model run cannot be carried out."""


# ------------------------------------------------------------------------------- arithmetic
class Arith:
    """Counted, monitored arithmetic of one backend (abstract base)."""

    precision: str = ""

    def __init__(self) -> None:
        """Start with zero counts."""
        self.ops = 0
        self.underflows = 0
        self.overflows = 0
        self.first_underflow = ""

    # conversions (not counted)
    def num(self, x: float | Fraction | DD | int) -> Num:  # pragma: no cover - abstract
        """Convert an input to the backend's number type."""
        raise NotImplementedError

    def zero(self) -> Num:
        """Return 0."""
        return self.num(0)

    def one(self) -> Num:
        """Return 1."""
        return self.num(1)

    def ldexp_const(self, e: int) -> Num:
        """Return the exact constant 2^e (a literal of the implementation, not an operation)."""
        return self.num(Fraction(2) ** e)

    def _note(self, what: str) -> None:
        self.underflows += 1
        if not self.first_underflow:
            self.first_underflow = what

    # counted operations
    def add(self, a: Num, b: Num) -> Num:  # pragma: no cover - abstract
        """Return fl(a + b)."""
        raise NotImplementedError

    def sub(self, a: Num, b: Num) -> Num:  # pragma: no cover - abstract
        """Return fl(a - b)."""
        raise NotImplementedError

    def mul(self, a: Num, b: Num) -> Num:  # pragma: no cover - abstract
        """Return fl(a * b)."""
        raise NotImplementedError

    def div(self, a: Num, b: Num) -> Num:  # pragma: no cover - abstract
        """Return fl(a / b)."""
        raise NotImplementedError

    def sqrt(self, a: Num) -> Num:  # pragma: no cover - abstract
        """Return fl(sqrt(a))."""
        raise NotImplementedError

    def to_fraction(self, x: Num) -> Fraction:  # pragma: no cover - abstract
        """Return the exact value of a backend number."""
        raise NotImplementedError

    # composite operations, every rounding counted
    def dot(self, xs: Sequence[Num], ys: Sequence[Num]) -> Num:
        """Return s_1 = x_1 y_1, s_i = s_(i-1) + x_i y_i (increasing index; Lemma A2(i))."""
        s = self.mul(xs[0], ys[0])
        for x, y in zip(xs[1:], ys[1:], strict=True):
            s = self.add(s, self.mul(x, y))
        return s

    def sub_dot(self, c: Num, xs: Sequence[Num], ys: Sequence[Num]) -> Num:
        """Return s_0 = c, s_j = s_(j-1) - x_j y_j (increasing index; Lemma A2(ii))."""
        s = c
        for x, y in zip(xs, ys, strict=True):
            s = self.sub(s, self.mul(x, y))
        return s

    def norm2(self, xs: Sequence[Num]) -> Num:
        """Two-pass scaled 2-norm (Lemma A3): M = max |x_i|, q_i = x_i/M, sqrt(sum q_i^2) * M."""
        big = max((abs(x) for x in xs), default=self.zero())
        if big == 0:
            return self.zero()
        s = self.zero()
        for i, x in enumerate(xs):
            q = self.div(x, big)
            sq = self.mul(q, q)
            s = sq if i == 0 else self.add(s, sq)
        return self.mul(self.sqrt(s), big)


class F64(Arith):
    """IEEE binary64 by Python floats; underflow and overflow are monitored, not suffered."""

    precision = "F64"

    def num(self, x: float | Fraction | DD | int) -> Num:
        """Return the binary64 input (a double-word input must have a zero low word)."""
        if isinstance(x, tuple):
            if x[1] != 0.0:
                msg = "an f64 model input has a nonzero low word"
                raise ModelError(msg)
            return float(x[0])
        if isinstance(x, Fraction):
            v = float(x)
            if Fraction(v) != x:
                msg = f"{x} is not a binary64 number"
                raise ModelError(msg)
            return v
        return float(x)

    def _chk(self, r: float, what: str) -> float:
        a = abs(r)
        if a < F64_TINY and r != 0.0:
            self._note(what)
        elif a == math.inf:
            self.overflows += 1
        return r

    def add(self, a: Num, b: Num) -> Num:
        """Return fl(a + b)."""
        self.ops += 1
        return self._chk(a + b, "add")

    def sub(self, a: Num, b: Num) -> Num:
        """Return fl(a - b)."""
        self.ops += 1
        return self._chk(a - b, "sub")

    def mul(self, a: Num, b: Num) -> Num:
        """Return fl(a * b)."""
        self.ops += 1
        r = a * b
        if r == 0.0 and a != 0.0 and b != 0.0:
            self._note("mul to zero")
        return self._chk(r, "mul")

    def div(self, a: Num, b: Num) -> Num:
        """Return fl(a / b) (b must be nonzero)."""
        self.ops += 1
        r = a / b
        if r == 0.0 and a != 0.0:
            self._note("div to zero")
        return self._chk(r, "div")

    def sqrt(self, a: Num) -> Num:
        """Return the correctly rounded square root."""
        self.ops += 1
        return math.sqrt(a)

    def to_fraction(self, x: Num) -> Fraction:
        """Return the exact value."""
        return Fraction(x)


class MpArith(Arith):
    """mpmath at a fixed precision with every operation correctly rounded (unbounded exponent)."""

    def __init__(self, precision: str, prec: int | None = None) -> None:
        """Model ``precision`` ("DD", or "F64" at 53 bits for the equivalence test)."""
        super().__init__()
        self.precision = precision
        self.prec = MODEL_PREC[precision] if prec is None else prec
        self.tiny = mpf(2) ** UNDERFLOW_LOG2[precision]
        self.huge = mpf(2) ** OVERFLOW_LOG2

    def num(self, x: float | Fraction | DD | int) -> Num:
        """Return the input rounded to the model precision."""
        with mp.workprec(self.prec):
            if isinstance(x, tuple):
                return +mp.fadd(x[0], x[1], exact=True)
            if isinstance(x, Fraction):
                return mpf(x.numerator) / x.denominator
            return +mpf(x)

    def _chk(self, r: Num, what: str) -> Num:
        a = abs(r)
        if a < self.tiny and r != 0:
            self._note(what)
        elif a > self.huge:
            self.overflows += 1
        return r

    def add(self, a: Num, b: Num) -> Num:
        """Return fl(a + b)."""
        self.ops += 1
        return self._chk(mp.fadd(a, b, prec=self.prec), "add")

    def sub(self, a: Num, b: Num) -> Num:
        """Return fl(a - b)."""
        self.ops += 1
        return self._chk(mp.fsub(a, b, prec=self.prec), "sub")

    def mul(self, a: Num, b: Num) -> Num:
        """Return fl(a * b)."""
        self.ops += 1
        return self._chk(mp.fmul(a, b, prec=self.prec), "mul")

    def div(self, a: Num, b: Num) -> Num:
        """Return fl(a / b)."""
        self.ops += 1
        return self._chk(mp.fdiv(a, b, prec=self.prec), "div")

    def sqrt(self, a: Num) -> Num:
        """Return the correctly rounded square root."""
        self.ops += 1
        with mp.workprec(self.prec):
            return self._chk(mp.sqrt(a), "sqrt")

    def to_fraction(self, x: Num) -> Fraction:
        """Return the exact value of an mpf."""
        return mpf_fraction(x)


def mpf_fraction(x: Num) -> Fraction:
    """Return the exact rational value of a finite mpf."""
    num, den = x.as_integer_ratio()
    return Fraction(int(num), int(den))


def make_arith(precision: str) -> Arith:
    """Return a fresh arithmetic of the model for ``precision`` ("F64" or "DD")."""
    if precision == "F64":
        return F64()
    if precision == "DD":
        return MpArith("DD")
    msg = f"unknown precision {precision!r}"
    raise ModelError(msg)


# --------------------------------------------------------------------------- constants
def gamma(k: float | int | Fraction, precision: str) -> Fraction:
    """gamma_k = k u / (1 - k u) of ADR-0011 (exact rational; k u < 1 required)."""
    ku = Fraction(k) * UNIT_ROUNDOFF[precision]
    if ku >= 1:
        msg = f"gamma_{k} undefined: k u >= 1"
        raise ModelError(msg)
    return ku / (1 - ku)


def n_total(m: int, n: int) -> int:
    """N_T = n(5m + 32) + 2 of ADR-0011 Appendix A (Theorem A7)."""
    return n * (5 * m + 32) + 2


def eps_t(m: int, n: int, precision: str) -> Num:
    """epsilon_T = sqrt(n) gamma_(N_T) at 256 bits, or +inf when N_T u > 1/2 (ADR-0011)."""
    big_n = n_total(m, n)
    with mp.workprec(EXACT_PREC):
        if big_n * UNIT_ROUNDOFF[precision] > Fraction(1, 2):
            return mp.inf
        g = gamma(big_n, precision)
        return mp.sqrt(n) * mpf(g.numerator) / g.denominator


def default_rank_tol(m: int, n: int, precision: str) -> Fraction:
    """tau_r = max(m, n) EPSILON (maintainer decision DP-1)."""
    return max(m, n) * Fraction(2) ** EPS_LOG2[precision]


def ops_formula(m: int, n: int, *, weighted: bool, covariance: bool, whitening: bool) -> Fraction:
    """F of the ``-OPS`` rows: every term of order mn^2, n^3, m^2 n and mn (ADR-0011 Evidence)."""
    f = Fraction(2 * m * n * n) - Fraction(2 * n**3, 3)  # reflector application
    f += Fraction(3 * m * n * n, 2) - Fraction(n**3, 2)  # recomputed norms
    f += 4 * m * n + 2 * m * n  # Q^T b and the residual
    if weighted:
        f += 2 * m * n
    if covariance:
        f += Fraction(2 * n**3, 3)
    if whitening:
        # Cholesky of V and the whitening, then the estimator of kappa_1(R_V): at most 12
        # triangular solves of order m, m^2 operations each (ADR-0011 as corrected after 7.1)
        f += Fraction(m**3, 3) + m * m * n + 12 * m * m
    return f


def ops_bound(m: int, n: int, f: Fraction) -> Fraction:
    """Return the ``-OPS`` bound 1.25 F + 64 (m + n^2)."""
    return Fraction(5, 4) * f + 64 * (m + n * n)


# ---------------------------------------------------------------------- triangular solves
def back_substitute(ar: Arith, r: list[list[Num]], c: Sequence[Num], k: int) -> list[Num]:
    """Solve R x = c, R upper (``r[j][i]`` = r_ij, column-major), order of Lemma A6."""
    x = [ar.zero()] * k
    for i in range(k - 1, -1, -1):
        s = ar.sub_dot(c[i], [r[j][i] for j in range(i + 1, k)], x[i + 1 : k])
        x[i] = ar.div(s, r[i][i])
    return x


def forward_substitute_transpose(
    ar: Arith, r: list[list[Num]], c: Sequence[Num], k: int
) -> list[Num]:
    """Solve R^T x = c, R upper (column-major ``r[j][i]``), sums in increasing index."""
    x = [ar.zero()] * k
    for i in range(k):
        s = ar.sub_dot(c[i], r[i][:i], x[:i])
        x[i] = ar.div(s, r[i][i])
    return x


def _sign(v: Num) -> int:
    return -1 if v < 0 else 1


def _norm1(ar: Arith, v: Sequence[Num]) -> Num:
    s = abs(v[0])
    for t in v[1:]:
        s = ar.add(s, abs(t))
    return s


@dataclass
class Estimate:
    """Hager-Higham estimate of ||M^-1||_1 (ADR-0011, D1)."""

    value: Num
    iterations: int


def hager_estimate(
    ar: Arith,
    k: int,
    solve: Solver,
    solve_t: Solver,
) -> Estimate:
    """Estimate ||M^-1||_1 for a k x k matrix M given ``solve`` (M^-1 x) and ``solve_t``.

    x = (1/k, ..., 1/k); at most 5 times: y = M^-1 x, xi = sign(y) (sign(0) = +1),
    z = M^-T xi; stop if ||z||_inf <= z^T x or xi repeats, else x = e_j (j the first index of the
    largest |z_j|); est = ||y||_1. Then Higham's alternative x_i = (-1)^(i+1) (1 + (i-1)/(k-1))
    with est_2 = 2 ||M^-1 x||_1 / (3k), and est = max(est, est_2).
    """
    x = [ar.div(ar.one(), ar.num(k))] * k
    prev: list[int] | None = None
    est = ar.zero()
    it = 0
    while it < ESTIMATOR_MAX_ITER:
        it += 1
        y = solve(x)
        xi = [_sign(v) for v in y]
        z = solve_t([ar.num(s) for s in xi])
        est = _norm1(ar, y)
        if prev is not None and xi == prev:
            break
        zinf = max(abs(v) for v in z)
        if zinf <= ar.dot(z, x):
            break
        j = next(i for i, v in enumerate(z) if abs(v) == zinf)
        x = [ar.zero()] * k
        x[j] = ar.one()
        prev = xi
    if k == 1:
        alt = [ar.one()]
    else:
        km1 = ar.num(k - 1)
        alt = []
        for i in range(k):
            v = ar.add(ar.one(), ar.div(ar.num(i), km1))
            alt.append(v if i % 2 == 0 else -v)
    ya = solve(alt)
    est2 = ar.div(ar.mul(ar.num(2), _norm1(ar, ya)), ar.num(3 * k))
    return Estimate(max(est, est2), it)


def norm1_upper(ar: Arith, r: list[list[Num]], k: int) -> Num:
    """||R||_1 of the leading k x k upper triangle: the largest column sum of |r_ij|."""
    return max(_norm1(ar, [r[j][i] for i in range(j + 1)]) for j in range(k))


# ---------------------------------------------------------------------------- Cholesky
@dataclass
class CholeskyRun:
    """A model run of ADR-0011's Cholesky (F1)."""

    precision: str
    status: str
    column: int  # 1-based breakdown column, 0 if factored
    pivot: Num
    min_pivot_ratio: Num
    cond_estimate: Num
    estimator_iterations: int
    r: list[list[Num]]  # column-major upper factor (column j: rows 0..j)
    ops: int
    underflows: int
    overflows: int


def cholesky_factor(ar: Arith, a: list[list[Num]], n: int) -> tuple[list[list[Num]], int, Num]:
    """Factor the upper triangle of ``a`` (column-major) in place order of F1.

    Returns (R, breakdown column 1-based or 0, failing pivot d_j or NaN).
    """
    r: list[list[Num]] = [[ar.zero()] * (j + 1) for j in range(n)]
    for j in range(n):
        for i in range(j):
            s = ar.sub_dot(a[j][i], [r[i][p] for p in range(i)], [r[j][p] for p in range(i)])
            r[j][i] = ar.div(s, r[i][i])
        d = ar.sub_dot(a[j][j], r[j][:j], r[j][:j])
        if not (d > 0) or not _finite(d):
            return r, j + 1, d
        r[j][j] = ar.sqrt(d)
    return r, 0, mp.nan


def _finite(v: Num) -> bool:
    return bool(mp.isfinite(v)) if not isinstance(v, float) else math.isfinite(v)


def cholesky(precision: str, a_in: Sequence[DD], n: int) -> CholeskyRun:
    """Run F1 on the n x n column-major input ``a_in`` (upper triangle read)."""
    ar = make_arith(precision)
    with mp.workprec(MODEL_PREC[precision]):
        a = [[ar.num(a_in[j * n + i]) for i in range(n)] for j in range(n)]
        r, col, piv = cholesky_factor(ar, a, n)
        if col:
            return CholeskyRun(
                precision, "NotPositiveDefinite", col, piv, mp.nan, mp.nan, 0, r,
                ar.ops, ar.underflows, ar.overflows,
            )  # fmt: skip
        ratio = min(ar.div(ar.mul(r[j][j], r[j][j]), a[j][j]) for j in range(n))

        def solve(x: Sequence[Num]) -> list[Num]:
            return back_substitute(ar, r, forward_substitute_transpose(ar, r, x, n), n)

        anorm = max(_norm1(ar, [a[max(i, j)][min(i, j)] for i in range(n)]) for j in range(n))
        est = hager_estimate(ar, n, solve, solve)
        cond = ar.mul(anorm, est.value)
        return CholeskyRun(
            precision, "Factored", 0, mp.nan, ratio, cond, est.iterations, r,
            ar.ops, ar.underflows, ar.overflows,
        )  # fmt: skip


def cholesky_solve(precision: str, run: CholeskyRun, b_in: Sequence[DD]) -> list[Num]:
    """Solve A x = b with a factor from :func:`cholesky` (R^T y = b, R x = y)."""
    ar = make_arith(precision)
    n = len(run.r)
    with mp.workprec(MODEL_PREC[precision]):
        b = [ar.num(v) for v in b_in]
        return back_substitute(ar, run.r, forward_substitute_transpose(ar, run.r, b, n), n)


# -------------------------------------------------------------------------- least squares
@dataclass
class LsqRun:
    """A model run of ADR-0011's least-squares solver."""

    precision: str
    status: str
    rank: int
    rows_used: int
    dof: int
    pivots: list[int]
    exponents: list[int]  # e_j: column j scaled by 2^-e_j
    x: list[Num]
    x_scaled: list[Num]  # x_s in pivot order (accepted columns)
    residuals: list[Num]
    rss: Num
    residual_variance: Num
    cond_estimate: Num
    estimator_iterations: int
    kappa1_r: Num  # exact kappa_1 of the computed R_s (256 bits)
    covariance: list[list[Num]] | None
    r_factor: list[list[Num]]
    v_breakdown_column: int
    cov_cond_estimate: Num
    ops: int
    ops_formula: Fraction
    underflows: int
    overflows: int
    first_underflow: str
    eps_t: Num
    rank_tol: Fraction
    sorted_rows: list[int] = field(default_factory=list)


def equilibration_exponent(norm: Num) -> int:
    """Return e with norm 2^-e in [3/4, 3/2) (ADR-0011, corrected after ROADMAP 7.1).

    With norm = f 2^p, f in [1/2, 1) (the floating-point exponent), e = p when f >= 3/4, else
    p - 1: an exponent extraction and one exact comparison of the significand with 3/4, no
    rounded operation. Column j is scaled by 2^-e_j. A zero norm gives e = 0 (d = 1).
    """
    if norm == 0:
        return 0
    q = norm if isinstance(norm, Fraction) else Fraction(norm) if isinstance(norm, float) else (
        mpf_fraction(norm))  # fmt: skip
    k = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** k > q:
        k -= 1
    # 2^k <= q < 2^(k+1): p = k + 1, f = q / 2^p in [1/2, 1)
    return k + 1 if q >= Fraction(3, 4) * Fraction(2) ** (k + 1) else k


@dataclass
class Observer:
    """Optional hook on every reflector application (the Appendix A check)."""

    calls: list[tuple[int, list[Num], list[Num], list[Num]]] = field(default_factory=list)
    pivots: list[tuple[int, list[Num], Num]] = field(default_factory=list)


def householder_qr(
    ar: Arith,
    cols: list[list[Num]],
    bvec: list[Num],
    tau: Num,
    observer: Observer | None = None,
) -> tuple[int, list[int], list[list[Num]], list[Num]]:
    """Column-pivoted Householder QR of ADR-0011 on ``cols`` (modified in place) and ``bvec``.

    Returns (rank k, the column permutation, the transformed columns, the transformed b).
    """
    m = len(bvec)
    n = len(cols)
    perm = list(range(n))
    thr = ar.zero()
    rank = 0
    for k in range(min(m, n)):
        norms = [ar.norm2(cols[j][k:]) for j in range(k, n)]
        best = max(norms)
        p = k + next(i for i, v in enumerate(norms) if v == best)
        cols[k], cols[p] = cols[p], cols[k]
        perm[k], perm[p] = perm[p], perm[k]
        sigma = best
        if k == 0:
            if sigma == 0:
                break
            thr = ar.mul(tau, sigma)
        if not sigma > thr:
            break
        x = cols[k][k:]
        sx = _sign(x[0])
        v = [ar.add(x[0], sigma if sx > 0 else -sigma), *x[1:]]
        beta = ar.div(ar.one(), ar.mul(sigma, abs(v[0])))
        if observer is not None:
            observer.pivots.append((k, list(x), sigma))
        targets = [cols[j] for j in range(k + 1, n)] + [bvec]
        for y in targets:
            seg = y[k:]
            t = ar.mul(beta, ar.dot(v, seg))
            new = [ar.sub(yi, ar.mul(t, vi)) for yi, vi in zip(seg, v, strict=True)]
            if observer is not None:
                observer.calls.append((k, list(x), list(seg), list(new)))
            y[k:] = new
        cols[k][k:] = [-sigma if sx > 0 else sigma] + [ar.zero()] * (m - k - 1)
        rank = k + 1
    return rank, perm, cols, bvec


def _exact_kappa1_upper(ar: Arith, r: list[list[Num]], k: int) -> Num:
    """kappa_1 of the computed k x k upper triangular R, at 256 bits from its exact entries."""
    if k == 0:
        return mp.nan
    with mp.workprec(EXACT_PREC):
        mat = mp.matrix(k, k)
        for j in range(k):
            for i in range(j + 1):
                q = ar.to_fraction(r[j][i])
                mat[i, j] = mpf(q.numerator) / q.denominator
        inv = mp.inverse(mat)
        n1 = max(mp.fsum(abs(mat[i, j]) for i in range(k)) for j in range(k))
        n2 = max(mp.fsum(abs(inv[i, j]) for i in range(k)) for j in range(k))
        return n1 * n2


def solve_lsq(  # noqa: PLR0912, PLR0913, PLR0915 - one routine, in the order of ADR-0011
    precision: str,
    m: int,
    n: int,
    a_in: Sequence[DD],
    b_in: Sequence[DD],
    *,
    weights: Sequence[DD] | None = None,
    cov: Sequence[DD] | None = None,
    rank_tol: Fraction | None = None,
    covariance: bool = True,
    observer: Observer | None = None,
    arith: Arith | None = None,
) -> LsqRun:
    """Run the ADR-0011 least-squares solver on column-major ``a_in`` (m x n) and ``b_in``.

    ``arith`` replaces the backend's arithmetic (the tests run the f64 model on mpmath at 53 bits).
    """
    ar = make_arith(precision) if arith is None else arith
    with mp.workprec(MODEL_PREC[precision]):
        a0 = [[ar.num(a_in[j * m + i]) for i in range(m)] for j in range(n)]
        b0 = [ar.num(v) for v in b_in]
        rows = list(range(m))
        sw: list[Num] | None = None
        breakdown = 0
        cov_cond = mp.nan
        if cov is not None:
            vmat = [[ar.num(cov[j * m + i]) for i in range(m)] for j in range(m)]
            rv, breakdown, _piv = cholesky_factor(ar, vmat, m)
            if breakdown:
                return _failed(ar, precision, (m, n), "CovarianceNotPositiveDefinite", breakdown)
            work = [forward_substitute_transpose(ar, rv, col, m) for col in a0]
            bw = forward_substitute_transpose(ar, rv, b0, m)
            whitened = ([list(c) for c in work], list(bw))

            def vsolve(x: Sequence[Num]) -> list[Num]:
                return back_substitute(ar, rv, x, m)

            def vsolve_t(x: Sequence[Num]) -> list[Num]:
                return forward_substitute_transpose(ar, rv, x, m)

            est_v = hager_estimate(ar, m, vsolve, vsolve_t)
            cov_cond = ar.mul(norm1_upper(ar, rv, m), est_v.value)
        elif weights is not None:
            w = [ar.num(v) for v in weights]
            rows = [i for i in range(m) if w[i] > 0]
            sw = [ar.zero()] * m
            for i in rows:
                sw[i] = ar.sqrt(w[i])
            wrows = {i: [ar.mul(sw[i], a0[j][i]) for j in range(n)] for i in rows}
            wb = {i: ar.mul(sw[i], b0[i]) for i in rows}
            rows.sort(key=lambda i: (-max(abs(v) for v in wrows[i]), i))
            work = [[wrows[i][j] for i in rows] for j in range(n)]
            bw = [wb[i] for i in rows]
        else:
            work = [list(c) for c in a0]
            bw = list(b0)
        mu = len(rows) if cov is None else m
        tau = default_rank_tol(mu, n, precision) if rank_tol is None else rank_tol
        exps = []
        for col in work:
            e = equilibration_exponent(ar.norm2(col))
            exps.append(e)
            if e:
                d = ar.ldexp_const(-e)
                col[:] = [ar.mul(v, d) for v in col]
        rank, perm, rcols, cb = householder_qr(ar, work, bw, ar.num(tau), observer)
        xs = back_substitute(ar, rcols, cb, rank)
        x = [ar.zero()] * n
        for i in range(rank):
            j = perm[i]
            x[j] = ar.mul(xs[i], ar.ldexp_const(-exps[j])) if exps[j] else xs[i]
        res = [ar.sub_dot(b0[i], [a0[j][i] for j in range(n)], x) for i in range(m)]
        if cov is not None:
            wres = [ar.sub_dot(whitened[1][i], [whitened[0][j][i] for j in range(n)], x)
                    for i in range(m)]  # fmt: skip
        elif sw is not None:
            wres = [ar.mul(sw[i], res[i]) for i in sorted(rows)]
        else:
            wres = res
        rn = ar.norm2(wres)
        rss = ar.mul(rn, rn)
        dof = mu - rank
        s2 = ar.div(rss, ar.num(dof)) if dof > 0 else mp.nan
        if rank:

            def rsolve(v: Sequence[Num]) -> list[Num]:
                return back_substitute(ar, rcols, v, rank)

            def rsolve_t(v: Sequence[Num]) -> list[Num]:
                return forward_substitute_transpose(ar, rcols, v, rank)

            est = hager_estimate(ar, rank, rsolve, rsolve_t)
            cond = ar.mul(norm1_upper(ar, rcols, rank), est.value)
            iters = est.iterations
        else:
            cond, iters = mp.inf, 0
        epst = eps_t(mu, n, precision)
        if rank < n:
            status = "RankDeficient"
        else:
            with mp.workprec(EXACT_PREC):
                status = "FullRank" if cond * epst < mpf(1) / 2 else "IllConditioned"
        cmat = _covariance(ar, rcols, rank, perm, exps) if covariance and rank else None
        k1 = _exact_kappa1_upper(ar, rcols, rank)
        return LsqRun(
            precision=precision, status=status, rank=rank, rows_used=mu, dof=dof, pivots=perm,
            exponents=exps, x=x, x_scaled=xs, residuals=res, rss=rss, residual_variance=s2,
            cond_estimate=cond, estimator_iterations=iters, kappa1_r=k1, covariance=cmat,
            r_factor=rcols, v_breakdown_column=breakdown, cov_cond_estimate=cov_cond,
            ops=ar.ops,
            ops_formula=ops_formula(mu, n, weighted=weights is not None and cov is None,
                                    covariance=covariance, whitening=cov is not None),
            underflows=ar.underflows, overflows=ar.overflows,
            first_underflow=ar.first_underflow, eps_t=epst, rank_tol=tau, sorted_rows=rows,
        )  # fmt: skip


def _failed(ar: Arith, precision: str, shape: tuple[int, int], status: str, column: int) -> LsqRun:
    m, n = shape
    nan = mp.nan
    return LsqRun(
        precision=precision, status=status, rank=0, rows_used=m, dof=0, pivots=list(range(n)),
        exponents=[0] * n, x=[nan] * n, x_scaled=[], residuals=[nan] * m, rss=nan,
        residual_variance=nan, cond_estimate=nan, estimator_iterations=0, kappa1_r=nan,
        covariance=None, r_factor=[], v_breakdown_column=column, cov_cond_estimate=nan,
        ops=ar.ops, ops_formula=Fraction(0), underflows=ar.underflows, overflows=ar.overflows,
        first_underflow=ar.first_underflow, eps_t=nan, rank_tol=Fraction(0),
    )  # fmt: skip


def _covariance(
    ar: Arith, r: list[list[Num]], k: int, perm: list[int], exps: list[int]
) -> list[list[Num]]:
    """C = P D (R_s^T R_s)^-1 D P^T for the accepted columns (NaN elsewhere), E1."""
    n = len(exps)
    xinv: list[list[Num]] = []  # column j of R^-1 (rows 0..j)
    for j in range(k):
        col = [ar.zero()] * (j + 1)
        col[j] = ar.div(ar.one(), r[j][j])
        for i in range(j - 1, -1, -1):
            s = ar.sub_dot(ar.zero(), [r[t][i] for t in range(i + 1, j + 1)], col[i + 1 : j + 1])
            col[i] = ar.div(s, r[i][i])
        xinv.append(col)
    out = [[mp.nan] * n for _ in range(n)]
    for i in range(k):
        for j in range(i, k):
            # (X X^T)_ij = sum over l >= j of X_il X_jl (X upper triangular)
            terms_i = [xinv[t][i] for t in range(j, k)]
            terms_j = [xinv[t][j] for t in range(j, k)]
            cij = ar.dot(terms_i, terms_j)
            e = exps[perm[i]] + exps[perm[j]]
            if e:
                cij = ar.mul(cij, ar.ldexp_const(-e))
            out[perm[i]][perm[j]] = cij
            out[perm[j]][perm[i]] = cij
    return out


# ------------------------------------------------------------------------------- Jacobi
@dataclass
class EigenRun:
    """A model run of ADR-0011's cyclic Jacobi (G1)."""

    precision: str
    status: str
    sweeps: int
    rotations: int
    off_measure: Num
    values: list[Num]
    vectors: list[list[Num]] | None  # column-major, columns permuted with the values
    ops: int
    underflows: int
    overflows: int


def jacobi(  # noqa: PLR0912, PLR0915 - one routine, in the order of ADR-0011
    precision: str,
    a_in: Sequence[DD],
    n: int,
    *,
    vectors: bool = True,
    max_sweeps: int = DEFAULT_MAX_SWEEPS,
) -> EigenRun:
    """Run G1 on the symmetric n x n column-major input (upper triangle read)."""
    ar = make_arith(precision)
    if n > EIGEN_MAX_N:
        return EigenRun(precision, "DimensionTooLarge", 0, 0, mp.nan, [], None, 0, 0, 0)
    with mp.workprec(MODEL_PREC[precision]):
        h = [[ar.num(a_in[max(i, j) * n + min(i, j)]) for j in range(n)] for i in range(n)]
        v = [[ar.one() if i == j else ar.zero() for j in range(n)] for i in range(n)]
        tol = ar.ldexp_const(EPS_LOG2[precision])
        switch = ar.ldexp_const(ZETA_SWITCH_LOG2)
        two = ar.num(2)
        sweeps = 0
        rotations = 0
        converged = n <= 1
        while not converged and sweeps < max_sweeps:
            sweeps += 1
            rotated = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    hij = h[i][j]
                    if hij == 0:
                        continue
                    lim = ar.mul(ar.mul(tol, ar.sqrt(abs(h[i][i]))), ar.sqrt(abs(h[j][j])))
                    if abs(hij) <= lim:
                        continue
                    rotated = True
                    rotations += 1
                    zeta = ar.div(ar.sub(h[j][j], h[i][i]), ar.mul(two, hij))
                    if abs(zeta) <= switch:
                        root = ar.sqrt(ar.add(ar.one(), ar.mul(zeta, zeta)))
                        t = ar.div(ar.num(_sign(zeta)), ar.add(abs(zeta), root))
                    else:
                        t = ar.div(ar.one(), ar.mul(two, zeta))
                    c = ar.div(ar.one(), ar.sqrt(ar.add(ar.one(), ar.mul(t, t))))
                    s = ar.mul(c, t)
                    th = ar.mul(t, hij)
                    h[i][i] = ar.sub(h[i][i], th)
                    h[j][j] = ar.add(h[j][j], th)
                    h[i][j] = h[j][i] = ar.zero()
                    for k in range(n):
                        if k in (i, j):
                            continue
                        hik, hjk = h[i][k], h[j][k]
                        nik = ar.sub(ar.mul(c, hik), ar.mul(s, hjk))
                        njk = ar.add(ar.mul(s, hik), ar.mul(c, hjk))
                        h[i][k] = h[k][i] = nik
                        h[j][k] = h[k][j] = njk
                    if vectors:
                        for k in range(n):
                            vki, vkj = v[k][i], v[k][j]
                            v[k][i] = ar.sub(ar.mul(c, vki), ar.mul(s, vkj))
                            v[k][j] = ar.add(ar.mul(s, vki), ar.mul(c, vkj))
            if not rotated:
                converged = True
        off = ar.zero()
        with mp.workprec(EXACT_PREC):
            for i in range(n):
                for j in range(i + 1, n):
                    if h[i][j] != 0:
                        den = mp.sqrt(abs(h[i][i] * h[j][j]))
                        off = max(off, abs(h[i][j]) / den if den else mp.inf)
        diag = [h[i][i] for i in range(n)]
        order = sorted(range(n), key=lambda i: (diag[i], i))
        vals = [diag[i] for i in order]
        vecs = [[v[k][i] for k in range(n)] for i in order] if vectors else None
        status = "Converged" if converged else "SweepLimit"
        return EigenRun(
            precision, status, sweeps, rotations, off, vals, vecs,
            ar.ops, ar.underflows, ar.overflows,
        )  # fmt: skip
