# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Gauss-Kronrod and Gauss-Legendre references and the closed forms of ADR-0010 (TST-006, NUM-016).

ROADMAP sub-step 6.1. This module holds the mathematics of the tables ``gauss_kronrod`` and
``gauss_legendre`` (written by :mod:`vectors_gen.golden`) and the numerical check of every closed
form of ``tests/vectors/quadrature.toml``. Method (ADR-0010, "Rules and their nodes"):

* **Gauss nodes** x_j of P_n: Newton's method on P_n (three-term recurrence; starting values
  cos(pi (j - 1/4)/(n + 1/2)), as stated in Bailey, Jeyabalan & Li 2005, Section 3) at the
  working precision; each root is then verified by a sign change of P_n across
  [x - eps, x + eps], eps = 2^(16 - prec), and the n verified roots must be distinct, so they are
  all the roots. Only the roots x > 0 are computed; the others are their negatives (and 0 for odd
  n), so the tables are exactly symmetric.
* **Stieltjes polynomial** E_(n+1) (Kronrod 1965, Monegato 1976/1982; not opened): the
  polynomial of degree n + 1 orthogonal to every polynomial of degree <= n with respect to the
  sign-changing weight P_n on [-1, 1]. It is solved **exactly in rational arithmetic**
  (:class:`fractions.Fraction`) in the Legendre basis: E = P_(n+1) + sum a_j P_j
  (j < n + 1, j = n + 1 mod 2) with the conditions
  int E P_k P_n = 0 for k = 0..n, whose coefficients are the exact rationals int P_j P_k P_n of
  :func:`legendre_triple` (the classical product formula, checked against exact polynomial
  integration by the tests). E is a constant multiple of the monic E_(n+1) of ADR-0010; the tests
  check it against the calibration model's monomial-basis solve, exactly.
* **Kronrod nodes**: the roots of E are expected to interlace with the Gauss nodes (the
  classical result for the Legendre weight), so each is sought in one bracket (g_i, g_(i+1)) or
  (g_last, 1); each bracket must show a sign change of E (else generation fails), and the root is
  found there by safeguarded Newton (bisection fallback) and verified like a Gauss node. n + 1
  verified roots of a polynomial of degree n + 1 are all its roots, so the interlacing and the
  reality of the nodes are established by the construction, not assumed.
* **Weights** from the exactness conditions (ADR-0010), written in the Legendre basis:
  sum_i w_i P_k(x_i) = int P_k = 2 delta_k0 for k = 0..2n (Kronrod, 2n + 1 nodes) and k = 0..n - 1
  (Gauss, n nodes), solved by LU decomposition at the working precision. The Legendre basis spans
  the same polynomials as x^k and is far better conditioned than the Vandermonde matrix.
* **Checks** (:func:`verify_pair`, at the precision of the computation): Kronrod and Gauss
  weights positive; nodes strictly increasing in (-1, 1) and interlacing; exactness for x^k,
  k = 0..3n + 1 (Kronrod) and k = 0..2n - 1 (Gauss), against the exact rational moments
  2/(k + 1), within 2^(24 - prec) sum |w x^k|; the Gauss weights equal to the closed form
  2/((1 - x^2) P_n'(x)^2) within 2^(24 - prec) relative.

Every table is computed at the working precision (256 bits) and again, from scratch, at the
check precision (384 bits); both must round to the same 45 significant digits (:mod:`golden`).
Kronrod 1965, Laurie 1997 and Monegato 1976/1982 were not opened: the method above uses only the
defining orthogonality conditions and the interlacing theorem; no claim rests on those papers.
mpmath is used as a black box through its public API; its source is not read (clean room,
ADR-0004).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import factorial

from mpmath import mp

from vectors_gen.specs import MpReal

#: The Gauss-Kronrod pairs G_n K_(2n+1) of ADR-0010.
KRONROD_N: tuple[int, ...] = (7, 10, 15, 20, 25, 30)
#: The orders of the Gauss-Legendre reference table (ROADMAP 6.1).
LEGENDRE_N: tuple[int, ...] = tuple(range(5, 129))
#: Half-width of the sign-change verification interval of a root, as 2^(VERIFY_LOG2 - prec).
VERIFY_LOG2 = 16
#: Residual allowance of the exactness and closed-form checks, as 2^(CHECK_LOG2 - prec).
CHECK_LOG2 = 24
NEWTON_MAX = 200


class QuadratureError(ArithmeticError):
    """A rule cannot be computed or fails one of its checks."""


# --- exact rational part ---------------------------------------------------------------------


def legendre_triple(j: int, k: int, n: int) -> Fraction:
    """Return int_{-1}^{1} P_j P_k P_n dx exactly.

    With 2s = j + k + n: zero unless 2s is even and j, k, n satisfy the triangle inequalities;
    otherwise 2 (2s - 2j)! (2s - 2k)! (2s - 2n)! / (2s + 1)! * (s! / ((s - j)! (s - k)! (s - n)!))^2
    (the square of the Wigner 3j symbol with zero projections, times 2).
    """
    total = j + k + n
    if total % 2 or j > k + n or k > j + n or n > j + k:
        return Fraction(0)
    s = total // 2
    f = factorial
    ratio = Fraction(f(s), f(s - j) * f(s - k) * f(s - n))
    return (
        2
        * Fraction(f(2 * s - 2 * j) * f(2 * s - 2 * k) * f(2 * s - 2 * n), f(2 * s + 1))
        * (ratio * ratio)
    )


def solve_rational(matrix: Sequence[Sequence[Fraction]], rhs: Sequence[Fraction]) -> list[Fraction]:
    """Solve a square non-singular rational system exactly (Gaussian elimination)."""
    size = len(rhs)
    rows = [[*map(Fraction, row), Fraction(b)] for row, b in zip(matrix, rhs, strict=True)]
    for col in range(size):
        piv = next((r for r in range(col, size) if rows[r][col] != 0), None)
        if piv is None:
            msg = "singular rational system"
            raise QuadratureError(msg)
        rows[col], rows[piv] = rows[piv], rows[col]
        p = rows[col]
        for r in range(size):
            if r != col and rows[r][col] != 0:
                factor = rows[r][col] / p[col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], p, strict=True)]
    return [rows[i][size] / rows[i][i] for i in range(size)]


def stieltjes_legendre(n: int) -> list[Fraction]:
    """Coefficients b_0..b_(n+1) of E_(n+1) = sum b_j P_j with b_(n+1) = 1, exactly.

    E_(n+1) is orthogonal to x^k P_n for k = 0..n on [-1, 1], equivalently to P_k P_n. By parity
    only b_j with j = n + 1 mod 2 are non-zero and only the conditions with odd k are non-trivial;
    the system is square (floor((n + 1)/2) unknowns and equations).
    """
    if n < 1:
        msg = "n must be at least 1"
        raise QuadratureError(msg)
    js = list(range(n - 1, -1, -2))
    ks = list(range(1, n + 1, 2))
    matrix = [[legendre_triple(j, k, n) for j in js] for k in ks]
    rhs = [-legendre_triple(n + 1, k, n) for k in ks]
    coeffs = [Fraction(0)] * (n + 2)
    coeffs[n + 1] = Fraction(1)
    for j, v in zip(js, solve_rational(matrix, rhs), strict=True):
        coeffs[j] = v
    return coeffs


def legendre_monomial(n: int) -> list[Fraction]:
    """Ascending monomial coefficients of P_n, exactly (three-term recurrence)."""
    p0, p1 = [Fraction(1)], [Fraction(0), Fraction(1)]
    if n == 0:
        return p0
    for k in range(1, n):
        xp = [Fraction(0), *p1]
        pm = p0 + [Fraction(0)] * (len(xp) - len(p0))
        p0, p1 = p1, [((2 * k + 1) * a - k * b) / (k + 1) for a, b in zip(xp, pm, strict=True)]
    return p1


def to_monomial(legendre_coeffs: Sequence[Fraction]) -> list[Fraction]:
    """Convert Legendre-basis coefficients to ascending monomial coefficients, exactly."""
    out = [Fraction(0)] * len(legendre_coeffs)
    for j, c in enumerate(legendre_coeffs):
        if c:
            for i, p in enumerate(legendre_monomial(j)):
                out[i] += c * p
    return out


def moment(k: int) -> Fraction:
    """Return int_{-1}^{1} x^k dx exactly."""
    return Fraction(0) if k % 2 else Fraction(2, k + 1)


# --- multiprecision part ---------------------------------------------------------------------


def _mpq(q: Fraction) -> MpReal:
    return mp.mpf(q.numerator) / q.denominator


def legendre_values(x: MpReal, m: int) -> tuple[list[MpReal], list[MpReal]]:
    """Return P_0..P_m and P_0'..P_m' at x (recurrences; P'_(k+1) = P'_(k-1) + (2k + 1) P_k)."""
    p = [mp.one, x]
    d = [mp.zero, mp.one]
    for k in range(1, m):
        p.append(((2 * k + 1) * x * p[k] - k * p[k - 1]) / (k + 1))
        d.append(d[k - 1] + (2 * k + 1) * p[k])
    return p[: m + 1], d[: m + 1]


def _verify_root(f: Callable[[MpReal], MpReal], x: MpReal, prec: int, what: str) -> None:
    eps = mp.ldexp(1, VERIFY_LOG2 - prec)
    if x == 0:
        lo, hi = -eps, eps
    else:
        lo, hi = x - eps, x + eps
    if mp.sign(f(lo)) * mp.sign(f(hi)) >= 0:
        msg = f"{what}: no sign change across {mp.nstr(x, 20)} +- 2^({VERIFY_LOG2} - {prec})"
        raise QuadratureError(msg)


def _newton_bracketed(
    fdf: Callable[[MpReal], tuple[MpReal, MpReal]], lo: MpReal, hi: MpReal, prec: int, what: str
) -> MpReal:
    """Root of f in (lo, hi), where f changes sign: Newton, bisection when a step leaves."""
    f_lo, _ = fdf(lo)
    f_hi, _ = fdf(hi)
    if mp.sign(f_lo) * mp.sign(f_hi) >= 0:
        msg = f"{what}: no sign change on ({mp.nstr(lo, 20)}, {mp.nstr(hi, 20)})"
        raise QuadratureError(msg)
    s_lo = mp.sign(f_lo)
    tiny = mp.ldexp(1, 8 - prec)
    x = (lo + hi) / 2
    for _ in range(NEWTON_MAX + 4 * prec):
        fx, dfx = fdf(x)
        if fx == 0:
            return x
        if mp.sign(fx) == s_lo:
            lo = x
        else:
            hi = x
        nxt = x - fx / dfx if dfx != 0 else (lo + hi) / 2
        if not lo < nxt < hi:
            nxt = (lo + hi) / 2
        if abs(nxt - x) <= tiny or hi - lo <= tiny:
            return nxt
        x = nxt
    msg = f"{what}: Newton did not converge"
    raise QuadratureError(msg)


def gauss_nodes(n: int, prec: int) -> list[MpReal]:
    """Return the n roots of P_n, ascending, at ``prec`` bits (verified, exactly symmetric)."""
    with mp.workprec(prec):
        tiny = mp.ldexp(1, 8 - prec)

        def pn(x: MpReal) -> MpReal:
            return legendre_values(x, n)[0][n]

        positive: list[MpReal] = []
        for j in range(1, n // 2 + 1):
            x = mp.cos(mp.pi * (j - mp.mpf(1) / 4) / (n + mp.mpf(1) / 2))
            for _ in range(NEWTON_MAX):
                p, d = legendre_values(x, n)
                step = p[n] / d[n]
                x -= step
                if abs(step) <= tiny:
                    p, d = legendre_values(x, n)
                    x -= p[n] / d[n]  # one more step, as ADR-0010's run-time rule
                    break
            else:
                msg = f"P_{n}: Newton did not converge at root {j}"
                raise QuadratureError(msg)
            _verify_root(pn, x, prec, f"P_{n} root {j}")
            positive.append(x)
        positive.sort()
        if any(not 0 < a < b for a, b in zip(positive, [*positive[1:], mp.one], strict=True)):
            msg = f"P_{n}: roots not distinct in (0, 1)"
            raise QuadratureError(msg)
        middle = [mp.zero] if n % 2 else []
        if middle:
            _verify_root(pn, mp.zero, prec, f"P_{n} root 0")
        return [-x for x in reversed(positive)] + middle + positive


def stieltjes_nodes(n: int, gauss: Sequence[MpReal], prec: int) -> list[MpReal]:
    """Return the n + 1 roots of E_(n+1), ascending, each in its bracket between Gauss nodes."""
    coeffs = stieltjes_legendre(n)
    with mp.workprec(prec):
        b = [_mpq(c) for c in coeffs]

        def fdf(x: MpReal) -> tuple[MpReal, MpReal]:
            p, d = legendre_values(x, n + 1)
            return mp.fsum(c * v for c, v in zip(b, p, strict=True)), mp.fsum(
                c * v for c, v in zip(b, d, strict=True)
            )

        def f(x: MpReal) -> MpReal:
            return fdf(x)[0]

        g_pos = [mp.mpf(g) for g in gauss if g > 0]
        # n odd: brackets (0, g1), (g1, g2), ..., (g_last, 1); n even: 0 is a root of the odd E.
        ends = ([mp.zero] if n % 2 else []) + g_pos + [mp.one]
        positive = [
            _newton_bracketed(fdf, lo, hi, prec, f"E_{n + 1} on bracket {i}")
            for i, (lo, hi) in enumerate(itertools.pairwise(ends))
        ]
        for i, x in enumerate(positive):
            _verify_root(f, x, prec, f"E_{n + 1} root {i}")
        middle = [] if n % 2 else [mp.zero]
        if middle:
            _verify_root(f, mp.zero, prec, f"E_{n + 1} root 0")
        return [-x for x in reversed(positive)] + middle + positive


def exactness_weights(nodes: Sequence[MpReal], prec: int) -> list[MpReal]:
    """Weights with sum w_i P_k(x_i) = 2 delta_k0 for k = 0..len(nodes) - 1, at ``prec`` bits."""
    m = len(nodes)
    with mp.workprec(prec):
        cols = [legendre_values(mp.mpf(x), m - 1)[0] for x in nodes]
        a = mp.matrix([[cols[i][k] for i in range(m)] for k in range(m)])
        rhs = mp.matrix([2 if k == 0 else 0 for k in range(m)])
        return [+w for w in mp.lu_solve(a, rhs)]


def gauss_weight_closed_form(n: int, x: MpReal, prec: int) -> MpReal:
    """Return 2/((1 - x)(1 + x) P_n'(x)^2) at ``prec`` bits."""
    with mp.workprec(prec):
        d = legendre_values(mp.mpf(x), n)[1][n]
        return 2 / ((1 - x) * (1 + x) * d * d)


@dataclass(frozen=True)
class KronrodPair:
    """The pair G_n K_(2n+1) on [-1, 1] at one precision (mpmath values)."""

    n: int
    prec: int
    nodes: tuple[MpReal, ...]  # the 2n + 1 Kronrod nodes, ascending
    complements: tuple[MpReal, ...]  # 1 - |x|
    kronrod: tuple[MpReal, ...]  # Kronrod weights
    gauss: tuple[MpReal, ...]  # Gauss weights, on the odd-indexed nodes (0-based)

    @property
    def name(self) -> str:
        """``G<n>K<2n+1>``, as in ADR-0010."""
        return f"G{self.n}K{2 * self.n + 1}"


def kronrod_pair(n: int, prec: int) -> KronrodPair:
    """Compute and verify G_n K_(2n+1) at ``prec`` bits (module docstring)."""
    g = gauss_nodes(n, prec)
    e = stieltjes_nodes(n, g, prec)
    with mp.workprec(prec):
        nodes = [e[i // 2] if i % 2 == 0 else g[i // 2] for i in range(2 * n + 1)]
        pair = KronrodPair(
            n=n,
            prec=prec,
            nodes=tuple(nodes),
            complements=tuple(1 - abs(x) for x in nodes),
            kronrod=tuple(exactness_weights(nodes, prec)),
            gauss=tuple(exactness_weights(g, prec)),
        )
    verify_pair(pair)
    return pair


def exactness_residual(
    nodes: Sequence[MpReal], weights: Sequence[MpReal], k: int, prec: int
) -> MpReal:
    """Return |sum w x^k - int x^k| / sum |w x^k| at ``prec`` bits."""
    with mp.workprec(prec):
        terms = [mp.mpf(w) * mp.mpf(x) ** k for x, w in zip(nodes, weights, strict=True)]
        scale = mp.fsum(abs(t) for t in terms)
        return abs(mp.fsum(terms) - _mpq(moment(k))) / scale


def verify_pair(pair: KronrodPair) -> None:
    """Raise :class:`QuadratureError` unless ``pair`` passes the checks of the module docstring."""
    n, prec = pair.n, pair.prec
    with mp.workprec(prec):
        bound = mp.ldexp(1, CHECK_LOG2 - prec)
        x = pair.nodes
        g = x[1::2]
        if len(x) != 2 * n + 1 or len(pair.gauss) != n or len(pair.kronrod) != 2 * n + 1:
            msg = f"{pair.name}: wrong table sizes"
            raise QuadratureError(msg)
        if not all(a < b for a, b in zip([mp.mpf(-1), *x], [*x, mp.one], strict=True)):
            msg = f"{pair.name}: nodes not strictly increasing in (-1, 1)"
            raise QuadratureError(msg)
        if any(w <= 0 for w in (*pair.kronrod, *pair.gauss)):
            msg = f"{pair.name}: a weight is not positive"
            raise QuadratureError(msg)
        for k in range(3 * n + 2):
            if exactness_residual(x, pair.kronrod, k, prec) > bound:
                msg = f"{pair.name}: Kronrod rule not exact for x^{k}"
                raise QuadratureError(msg)
        for k in range(2 * n):
            if exactness_residual(g, pair.gauss, k, prec) > bound:
                msg = f"{pair.name}: Gauss rule not exact for x^{k}"
                raise QuadratureError(msg)
        for xi, w in zip(g, pair.gauss, strict=True):
            if abs(w / gauss_weight_closed_form(n, xi, prec) - 1) > bound:
                msg = f"{pair.name}: Gauss weight at {mp.nstr(xi, 20)} != closed form"
                raise QuadratureError(msg)


def gauss_legendre(n: int, prec: int) -> list[tuple[MpReal, MpReal]]:
    """Return the nodes x >= 0 of the n-point Gauss-Legendre rule, ascending, with weights.

    The weights are the closed form 2/((1 - x^2) P_n'(x)^2); the rule is checked for exactness
    up to degree 2n - 1 (all nodes, by symmetry) within 2^(24 - prec).
    """
    nodes = gauss_nodes(n, prec)
    with mp.workprec(prec):
        weights = [gauss_weight_closed_form(n, x, prec) for x in nodes]
        bound = mp.ldexp(1, CHECK_LOG2 - prec)
        for k in range(2 * n):
            if exactness_residual(nodes, weights, k, prec) > bound:
                msg = f"Gauss-Legendre n = {n}: not exact for x^{k}"
                raise QuadratureError(msg)
        return [(x, w) for x, w in zip(nodes, weights, strict=True) if x >= 0]


# --- closed forms of tests/vectors/quadrature.toml -------------------------------------------


@dataclass(frozen=True)
class ClosedForm:
    """One -VALUE row of tests/vectors/quadrature.toml: an integral and its closed form.

    ``breaks`` are the points (ends included, possibly +-inf) handed to ``mpmath.quad`` (tanh-sinh)
    for the numerical check: the ends, any interior feature, and subdivisions for the oscillatory
    and decaying cases. ``point`` is the same integrand written with the distances to the ends,
    f(x, x - a, b - x), for the cases with inverse-square-root singularities at both ends: the
    check integrates it over each half in the offset from the nearer end, so no node rounds onto
    an end (ADR-0010's point closure).
    """

    vector_id: str
    quantity: str
    f: Callable[[MpReal], MpReal]
    breaks: Callable[[], list[MpReal]]
    closed: Callable[[], MpReal]
    point: Callable[[MpReal, MpReal, MpReal], MpReal] | None = None


def _q(num: int, den: int = 1) -> MpReal:
    return mp.mpf(num) / den


_DISC_C = Fraction(6004799503160661, 2**54)
_PEAK_C = Fraction(5, 16)
_HALF_PI_NOTE = " (b = FRAC_PI_2 rounded to T)"
_U_NOTE = (
    ", written with u = pi/2 - t as the integral of {}, so the singularity is at the exact end 0"
)


def _grid(a: MpReal, b: MpReal, pieces: int) -> list[MpReal]:
    return [a + (b - a) * i / pieces for i in range(pieces + 1)]


def _zero_one() -> list[MpReal]:
    return [mp.zero, mp.one]


def _zero_half_pi() -> list[MpReal]:
    return [mp.zero, mp.pi / 2]


def _zero_inf() -> list[MpReal]:
    return [mp.zero, mp.inf]


def _one_three() -> list[MpReal]:
    return [mp.one, mp.mpf(2), mp.mpf(3)]


def _apsidal3_b() -> MpReal:
    return 1 + mp.ldexp(1, -20)


def _disc() -> MpReal:
    return _q(_DISC_C.numerator, _DISC_C.denominator)


def _peak() -> MpReal:
    return _q(_PEAK_C.numerator, _PEAK_C.denominator)


def _bjl(
    problem: int,
    quantity: str,
    f: Callable[[MpReal], MpReal],
    breaks: Callable[[], list[MpReal]],
    closed: Callable[[], MpReal],
) -> ClosedForm:
    return ClosedForm(f"QUAD-BJL{problem:02d}-VALUE", quantity, f, breaks, closed)


def _value(text: str) -> str:
    return f"exact value I of the integral of {text}"


def _bjl_forms() -> list[ClosedForm]:
    """Return Bailey, Jeyabalan & Li 2005, Section 6, problems 1-14 (closed forms as printed)."""
    pi = mp.pi
    return [
        _bjl(
            1,
            _value("t ln_1p(t) over [0, 1]"),
            lambda t: t * mp.log1p(t),
            _zero_one,
            lambda: _q(1, 4),
        ),
        _bjl(
            2,
            _value("t^2 atan(t) over [0, 1]"),
            lambda t: t * t * mp.atan(t),
            _zero_one,
            lambda: (pi - 2 + 2 * mp.log(2)) / 12,
        ),
        _bjl(
            3,
            _value(
                "exp(t) cos(t) over [0, pi/2] (b = FRAC_PI_2 rounded to T; f(pi/2) = 0, so the"
                " rounding of b moves the integral by O(delta^2))"
            ),
            lambda t: mp.exp(t) * mp.cos(t),
            _zero_half_pi,
            lambda: (mp.exp(pi / 2) - 1) / 2,
        ),
        _bjl(
            4,
            _value("atan(sqrt(2 + t^2))/((1 + t^2) sqrt(2 + t^2)) over [0, 1]"),
            lambda t: mp.atan(mp.sqrt(2 + t * t)) / ((1 + t * t) * mp.sqrt(2 + t * t)),
            _zero_one,
            lambda: 5 * pi**2 / 96,
        ),
        _bjl(
            5,
            _value("sqrt(t) ln(t) over [0, 1]"),
            lambda t: mp.sqrt(t) * mp.log(t),
            _zero_one,
            lambda: _q(-4, 9),
        ),
        _bjl(
            6,
            _value("sqrt((1 - t)(1 + t)) over [0, 1]"),
            lambda t: mp.sqrt((1 - t) * (1 + t)),
            _zero_one,
            lambda: pi / 4,
        ),
        _bjl(
            7,
            _value("sqrt(t)/sqrt((1 - t)(1 + t)) over [0, 1]"),
            lambda t: mp.sqrt(t) / mp.sqrt((1 - t) * (1 + t)),
            _zero_one,
            lambda: 2 * mp.sqrt(pi) * mp.gamma(_q(3, 4)) / mp.gamma(_q(1, 4)),
        ),
        _bjl(8, _value("ln(t)^2 over [0, 1]"), lambda t: mp.log(t) ** 2, _zero_one, lambda: _q(2)),
        _bjl(
            9,
            _value("ln(sin(u)) over [0, pi/2]" + _HALF_PI_NOTE + _U_NOTE.format("ln(sin u)")),
            lambda u: mp.log(mp.sin(u)),
            _zero_half_pi,
            lambda: -pi * mp.log(2) / 2,
        ),
        _bjl(
            10,
            _value(
                "sqrt(cos(u)/sin(u)) over [0, pi/2]"
                + _HALF_PI_NOTE
                + _U_NOTE.format("sqrt(cos u/sin u)")
            ),
            lambda u: mp.sqrt(mp.cos(u) / mp.sin(u)),
            _zero_half_pi,
            lambda: pi * mp.sqrt(2) / 2,
        ),
        _bjl(
            11,
            _value("1/(1 + t^2) over [0, inf)"),
            lambda t: 1 / (1 + t * t),
            _zero_inf,
            lambda: pi / 2,
        ),
        _bjl(
            12,
            _value("exp(-t)/sqrt(t) over [0, inf)"),
            lambda t: mp.exp(-t) / mp.sqrt(t),
            lambda: [mp.zero, mp.one, mp.inf],
            lambda: mp.sqrt(pi),
        ),
        _bjl(
            13,
            _value("exp(-t^2/2) over [0, inf)"),
            lambda t: mp.exp(-t * t / 2),
            _zero_inf,
            lambda: mp.sqrt(pi / 2),
        ),
        _bjl(
            14,
            _value("exp(-t) cos(t) over [0, inf)"),
            lambda t: mp.exp(-t) * mp.cos(t),
            lambda: [*_grid(mp.zero, mp.mpf(64), 64), mp.inf],
            lambda: _q(1, 2),
        ),
    ]


def _adr_forms() -> list[ClosedForm]:
    """Return the integrals chosen in ADR-0010 and the blind bump (closed forms derived there)."""
    pi = mp.pi
    return [
        ClosedForm(
            "QUAD-APSIDAL1-VALUE",
            _value("1/sqrt((x - 1)(3 - x)) over [1, 3]"),
            lambda x: 1 / mp.sqrt((x - 1) * (3 - x)),
            _one_three,
            lambda: +pi,
            lambda _x, da, db: 1 / mp.sqrt(da * db),
        ),
        ClosedForm(
            "QUAD-APSIDAL2-VALUE",
            _value("1/(x sqrt((x - 1)(3 - x))) over [1, 3]"),
            lambda x: 1 / (x * mp.sqrt((x - 1) * (3 - x))),
            _one_three,
            lambda: pi / mp.sqrt(3),
            lambda x, da, db: 1 / (x * mp.sqrt(da * db)),
        ),
        ClosedForm(
            "QUAD-APSIDAL3-VALUE",
            _value(
                "1/(x sqrt((x - 1)((1 + 2^-20) - x))) over [1, 1 + 2^-20] (both ends exact in"
                " binary64)"
            ),
            lambda x: 1 / (x * mp.sqrt((x - 1) * (_apsidal3_b() - x))),
            lambda: [mp.one, 1 + mp.ldexp(1, -21), _apsidal3_b()],
            lambda: pi / mp.sqrt(_apsidal3_b()),
            lambda x, da, db: 1 / (x * mp.sqrt(da * db)),
        ),
        ClosedForm(
            "QUAD-PEAK-VALUE",
            _value("1/((x - 5/16)^2 + 2^-20) over [0, 1]"),
            lambda x: 1 / ((x - _peak()) ** 2 + mp.ldexp(1, -20)),
            lambda: [mp.zero, _peak(), mp.one],
            lambda: 2**10 * (mp.atan(2**10 * (1 - _peak())) + mp.atan(2**10 * _peak())),
        ),
        ClosedForm(
            "QUAD-OSC-VALUE",
            _value("exp(x) cos(100 x) over [0, 1]"),
            lambda x: mp.exp(x) * mp.cos(100 * x),
            lambda: _grid(mp.zero, mp.one, 64),
            lambda: ((mp.e * mp.cos(100) - 1) + 100 * mp.e * mp.sin(100)) / 10001,
        ),
        ClosedForm(
            "QUAD-RUNGE-VALUE",
            _value("1/(1 + 25 x^2) over [-1, 1]"),
            lambda x: 1 / (1 + 25 * x * x),
            lambda: [-mp.one, mp.zero, mp.one],
            lambda: 2 * mp.atan(5) / 5,
        ),
        ClosedForm(
            "QUAD-GAUSS2-VALUE",
            _value("exp(-x^2) over (-inf, inf)"),
            lambda x: mp.exp(-x * x),
            lambda: [-mp.inf, mp.zero, mp.inf],
            lambda: mp.sqrt(pi),
        ),
        ClosedForm(
            "QUAD-DISC-VALUE",
            _value(
                "0 for x < c, 1 for x >= c, with c = 6004799503160661/2^54 (the binary64 number"
                " nearest 1/3, exact in both precisions) over [0, 1]"
            ),
            lambda x: mp.one if x >= _disc() else mp.zero,
            lambda: [mp.zero, _disc(), mp.one],
            lambda: 1 - _disc(),
        ),
        ClosedForm(
            "QUAD-BLIND-BUMP-VALUE",
            "exact value of the integral of the blind bump f(x) = exp(-((x - 5/16)/2^-20)^2/2)"
            " over [-1, 1] (the tails outside [-1, 1] are below 1e-1000000)",
            lambda x: mp.exp(-(((x - _peak()) / mp.ldexp(1, -20)) ** 2) / 2),
            lambda: [-mp.one, *(_peak() + k * mp.ldexp(1, -18) for k in range(-16, 17)), mp.one],
            lambda: mp.ldexp(1, -20) * mp.sqrt(2 * pi),
        ),
    ]


def closed_forms() -> tuple[ClosedForm, ...]:
    """Every -VALUE row of the vector file, with its integrand, closed form and breaks."""
    return (*_bjl_forms(), *_adr_forms())


#: Working precision of the closed-form check, in decimal digits. At an inverse-square-root end
#: tanh-sinh in mpmath gains about half the working digits (x - a is formed by subtraction), so
#: 100 digits leave more than 50 for the plain integrands; 45 are required.
CLOSED_FORM_DPS = 100
CLOSED_FORM_DIGITS = 45


def check_closed_form(case: ClosedForm, dps: int = CLOSED_FORM_DPS) -> tuple[MpReal, MpReal]:
    """Return (closed form, ``mpmath.quad`` tanh-sinh estimate) of ``case`` at ``dps`` digits."""
    with mp.workdps(dps):
        closed = +case.closed()
        point = case.point
        if point is None:
            return closed, mp.quad(case.f, case.breaks(), method="tanh-sinh")
        ends = case.breaks()
        a, b = ends[0], ends[-1]
        length = b - a
        half = length / 2
        left = mp.quad(lambda u: point(a + u, u, length - u), [0, half], method="tanh-sinh")
        right = mp.quad(lambda v: point(b - v, length - v, v), [0, half], method="tanh-sinh")
        return closed, left + right
