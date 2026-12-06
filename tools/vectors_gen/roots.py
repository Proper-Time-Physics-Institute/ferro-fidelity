# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Reference roots of the APS 1995 test problems for ferro-fidelity-roots (TST-006, ADR-0009).

ADR-0009 pre-registers the root finders against the test problems of Alefeld, Potra & Shi 1995,
"Algorithm 748: Enclosing zeros of continuous functions", ACM TOMS 21(3), 327-344,
doi:10.1145/210089.210111, Table I (page 341), at the parameter sets of
``tests/vectors/root-finding.toml``. Roots with a closed form are registered there; this module
computes the others (problems 1, 2, 6, 8, 9, 10 and 14) for the golden table ``aps_roots``
(ROADMAP sub-step 5.1), and also defines the closed-form cases so that the tests can check the
solver and the problem definitions against the registered closed forms.

Every case is a bracket [a, b] with a sign change; the reference root is found by **bisection
in mpmath** (:func:`bisect`): exact signs of f at the midpoints, no interpolation, no use of
mpmath's own root finders, so the only mpmath functions involved are the elementary functions in
f. The run stops when the bracket is at most ``2^-(prec - 8)`` of the larger |end| wide (or
``2^-2prec`` of the initial width, for a root at 0), and returns the midpoint.

The problem definitions were transcribed from the page image of Table I in the copy recorded in
the vector file's citations (sha256 7284306e...308a6), not from extracted text, which garbles
problems 2, 13, 14 and 15. Each case also has an independent formulation of f (``alt``: other
mpmath functions or another algebraic form) and, where f is rational, an exact evaluation in
:class:`fractions.Fraction` (``exact``); the tests compare them. mpmath is used as a black box
through its public API; its source is not read (clean room, ADR-0004).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import comb

from mpmath import mp

from vectors_gen.specs import MpReal

Fn = Callable[[MpReal], MpReal]


class RootError(ArithmeticError):
    """A case has no sign change on its bracket, or the bisection did not terminate."""


@dataclass(frozen=True)
class Case:
    """One APS 1995 Table I problem at one parameter set, on its bracket."""

    case: str  # the case label of the vector ids, e.g. "P02N2" in ROOTS-F64-APS-P02N2-ERR
    problem: int
    parameters: str  # as in the vector quantities, e.g. "n = 2"; "" when there is none
    formula: str  # f as written in the vector quantities
    bracket: str  # the bracket as written in the vector quantities
    lo: Callable[[], MpReal]  # the bracket ends, evaluated at the caller's working precision
    hi: Callable[[], MpReal]
    f: Fn
    alt: Fn  # an independent formulation of f
    exact: Callable[[Fraction], Fraction] | None = None  # exact f for rational f
    closed_form: bool = False  # registered as a ROOTS-APS-<case>-ROOT row

    @property
    def vectors(self) -> str:
        """The vector ids whose x* is this case's root."""
        return f"ROOTS-F64-APS-{self.case}-ERR" + (
            f" (x* registered as ROOTS-APS-{self.case}-ROOT)" if self.closed_form else ""
        )


def _sin_alt(x: MpReal) -> MpReal:
    """Return sin x as the imaginary part of exp(ix) (Euler's formula)."""
    return mp.im(mp.exp(mp.mpc(0, x)))


def _exp_alt(x: MpReal) -> MpReal:
    """Return e^x as a power of the constant e."""
    return mp.power(mp.e, x)


def _horner(coeffs: list[int], x: MpReal) -> MpReal:
    """Evaluate integer coefficients (highest degree first) at x by Horner's rule."""
    acc = mp.zero
    for c in coeffs:
        acc = acc * x + c
    return acc


def _mpq(num: int, den: int = 1) -> MpReal:
    return mp.mpf(num) / den


def _ten(e: int) -> MpReal:
    return mp.power(10, e)


# --- the problems (APS 1995 Table I) ---------------------------------------------------------


def _p01() -> Case:
    return Case(
        case="P01",
        problem=1,
        parameters="",
        formula="f(x) = sin x - x/2",
        bracket="[pi/2, pi]",
        lo=lambda: mp.pi / 2,
        hi=lambda: +mp.pi,  # unary plus: an mpf at the working precision
        f=lambda x: mp.sin(x) - x / 2,
        alt=lambda x: _sin_alt(x) - x * _mpq(1, 2),
    )


def _p02(n: int) -> Case:
    def f(x: MpReal) -> MpReal:
        return -2 * mp.fsum((2 * i - 5) ** 2 / (x - i * i) ** 3 for i in range(1, 21))

    def alt(x: MpReal) -> MpReal:
        # Summed in the opposite order, each term as a product with the power -3.
        total = mp.zero
        for i in range(20, 0, -1):
            total += mp.power(2 * i - 5, 2) * mp.power(x - i**2, -3)
        return -2 * total

    def exact(x: Fraction) -> Fraction:
        return -2 * sum(
            (Fraction((2 * i - 5) ** 2) / (x - i * i) ** 3 for i in range(1, 21)), Fraction(0)
        )

    return Case(
        case=f"P02N{n}",
        problem=2,
        parameters=f"n = {n}",
        formula="f(x) = -2 sum_{i=1}^{20} (2i - 5)^2/(x - i^2)^3",
        bracket=f"[{n * n} + 1e-9, {(n + 1) ** 2} - 1e-9]",
        lo=lambda: n * n + _ten(-9),
        hi=lambda: (n + 1) ** 2 - _ten(-9),
        f=f,
        alt=alt,
        exact=exact,
    )


def _p03(a: int, b: int) -> Case:
    return Case(
        case="P03",
        problem=3,
        parameters=f"a = {a}, b = {b}",
        formula="f(x) = a x e^(b x)",
        bracket="[-9, 31]",
        lo=lambda: mp.mpf(-9),
        hi=lambda: mp.mpf(31),
        f=lambda x: a * x * mp.exp(b * x),
        alt=lambda x: a * x / _exp_alt(-b * x),
        closed_form=True,
    )


def _p04(n: int, a: int) -> Case:
    return Case(
        case=f"P04N{n}",
        problem=4,
        parameters=f"n = {n}, a = {a}",
        formula="f(x) = x^n - a",
        bracket="[0, 5]",
        lo=lambda: mp.zero,
        hi=lambda: mp.mpf(5),
        f=lambda x: x**n - a,
        alt=lambda x: mp.fprod([x] * n) - a,
        exact=lambda x: x**n - a,
        closed_form=True,
    )


def _p05() -> Case:
    return Case(
        case="P05",
        problem=5,
        parameters="",
        formula="f(x) = sin x - 0.5",
        bracket="[0, 1.5]",
        lo=lambda: mp.zero,
        hi=lambda: _mpq(3, 2),
        f=lambda x: mp.sin(x) - mp.mpf("0.5"),
        alt=lambda x: _sin_alt(x) - _mpq(1, 2),
        closed_form=True,
    )


def _p06(n: int) -> Case:
    return Case(
        case=f"P06N{n}",
        problem=6,
        parameters=f"n = {n}",
        formula="f(x) = 2x e^(-n) - 2e^(-nx) + 1",
        bracket="[0, 1]",
        lo=lambda: mp.zero,
        hi=lambda: mp.one,
        f=lambda x: 2 * x * mp.exp(-n) - 2 * mp.exp(-n * x) + 1,
        alt=lambda x: 2 * x / _exp_alt(n) - 2 / _exp_alt(n * x) + 1,
    )


def _p07(n: int) -> Case:
    def exact(x: Fraction) -> Fraction:
        # Expanded: [1 + (1 - n)^2] x - 1 + 2nx - n^2 x^2.
        return (1 + (1 - n) ** 2 + 2 * n) * x - 1 - n * n * x * x

    return Case(
        case=f"P07N{n}",
        problem=7,
        parameters=f"n = {n}",
        formula="f(x) = [1 + (1 - n)^2] x - (1 - nx)^2",
        bracket="[0, 1]",
        lo=lambda: mp.zero,
        hi=lambda: mp.one,
        f=lambda x: (1 + (1 - n) ** 2) * x - (1 - n * x) ** 2,
        alt=lambda x: _horner([-(n * n), 1 + (1 - n) ** 2 + 2 * n, -1], x),
        exact=exact,
        closed_form=True,
    )


def _p08(n: int) -> Case:
    def expanded(x: Fraction) -> Fraction:
        # x^2 - sum_k C(n, k) (-x)^k (binomial theorem).
        return x * x - sum((comb(n, k) * (-x) ** k for k in range(n + 1)), Fraction(0))

    return Case(
        case=f"P08N{n}",
        problem=8,
        parameters=f"n = {n}",
        formula="f(x) = x^2 - (1 - x)^n",
        bracket="[0, 1]",
        lo=lambda: mp.zero,
        hi=lambda: mp.one,
        f=lambda x: x**2 - (1 - x) ** n,
        alt=lambda x: (x * x - mp.exp(n * mp.log1p(-x))) if x < 1 else x * x,
        exact=expanded,
    )


def _p09(n: int) -> Case:
    def expanded(x: Fraction) -> Fraction:
        return (1 + (1 - n) ** 4) * x - sum(
            (comb(4, k) * (-n * x) ** k for k in range(5)), Fraction(0)
        )

    return Case(
        case=f"P09N{n}",
        problem=9,
        parameters=f"n = {n}",
        formula="f(x) = [1 + (1 - n)^4] x - (1 - nx)^4",
        bracket="[0, 1]",
        lo=lambda: mp.zero,
        hi=lambda: mp.one,
        f=lambda x: (1 + (1 - n) ** 4) * x - (1 - n * x) ** 4,
        alt=lambda x: _horner([-(n**4), 4 * n**3, -6 * n * n, 4 * n + 1 + (1 - n) ** 4, -1], x),
        exact=expanded,
    )


def _p10(n: int) -> Case:
    return Case(
        case=f"P10N{n}",
        problem=10,
        parameters=f"n = {n}",
        formula="f(x) = e^(-nx)(x - 1) + x^n",
        bracket="[0, 1]",
        lo=lambda: mp.zero,
        hi=lambda: mp.one,
        f=lambda x: mp.exp(-n * x) * (x - 1) + x**n,
        alt=lambda x: (x - 1) / _exp_alt(n * x) + mp.fprod([x] * n),
    )


def _p11(n: int) -> Case:
    return Case(
        case=f"P11N{n}",
        problem=11,
        parameters=f"n = {n}",
        formula="f(x) = (nx - 1)/((n - 1)x)",
        bracket="[0.01, 1]",
        lo=lambda: _ten(-2),
        hi=lambda: mp.one,
        f=lambda x: (n * x - 1) / ((n - 1) * x),
        alt=lambda x: _mpq(n, n - 1) - 1 / ((n - 1) * x),
        exact=lambda x: (n * x - 1) / ((n - 1) * x),
        closed_form=True,
    )


def _p12(n: int) -> Case:
    return Case(
        case=f"P12N{n}",
        problem=12,
        parameters=f"n = {n}",
        formula="f(x) = x^(1/n) - n^(1/n)",
        bracket="[1, 100]",
        lo=lambda: mp.one,
        hi=lambda: mp.mpf(100),
        f=lambda x: mp.root(x, n) - mp.root(n, n),
        alt=lambda x: mp.exp(mp.log(x) / n) - mp.exp(mp.log(n) / n),
        closed_form=True,
    )


def _p13() -> Case:
    return Case(
        case="P13",
        problem=13,
        parameters="",
        formula="f(x) = x e^(-1/x^2) (0 at x = 0)",
        bracket="[-1, 4]",
        lo=lambda: mp.mpf(-1),
        hi=lambda: mp.mpf(4),
        f=lambda x: mp.zero if x == 0 else x * mp.exp(-1 / x**2),
        alt=lambda x: mp.zero if x == 0 else x / _exp_alt(mp.power(x, -2)),
        closed_form=True,
    )


def _p14(n: int) -> Case:
    def f(x: MpReal) -> MpReal:
        if x >= 0:
            return n * (x / mp.mpf("1.5") + mp.sin(x) - 1) / 20
        return mp.mpf(-n) / 20

    def alt(x: MpReal) -> MpReal:
        if x < 0:
            return -_mpq(n, 20)
        return _mpq(n, 20) * (2 * x / 3 + _sin_alt(x) - 1)

    return Case(
        case=f"P14N{n}",
        problem=14,
        parameters=f"n = {n}",
        formula="f(x) = (n/20)(x/1.5 + sin x - 1) for x >= 0, -n/20 for x < 0",
        bracket="[-1e4, pi/2]",
        lo=lambda: -_ten(4),
        hi=lambda: mp.pi / 2,
        f=f,
        alt=alt,
    )


def _p15(n: int) -> Case:
    def f(x: MpReal) -> MpReal:
        c = mp.mpf("1.859")
        if x < 0:
            return mp.mpf("-0.859")
        if x > 2 * _ten(-3) / (1 + n):
            return mp.e - c
        return mp.exp((n + 1) * x / 2 * _ten(3)) - c

    def alt(x: MpReal) -> MpReal:
        c = _mpq(1859, 1000)
        if x < 0:
            return 1 - c
        return _exp_alt(min(500 * (n + 1) * x, mp.one)) - c

    return Case(
        case=f"P15N{n}",
        problem=15,
        parameters=f"n = {n}",
        formula="f(x) = e^(((n + 1)x/2) 10^3) - 1.859 on [0, 2e-3/(1 + n)], e - 1.859 above it",
        bracket="[-1e4, 1e-4]",
        lo=lambda: -_ten(4),
        hi=lambda: _ten(-4),
        f=f,
        alt=alt,
        closed_form=True,
    )


#: Every case of the vector file, in the order of APS 1995 Table I.
CASES: tuple[Case, ...] = (
    _p01(),
    _p02(2),
    _p03(-100, -2),
    _p04(4, 1),
    _p05(),
    _p06(20),
    _p07(10),
    _p08(10),
    _p09(1),
    _p10(5),
    _p11(20),
    _p12(3),
    _p13(),
    _p14(10),
    _p14(30),
    _p15(30),
    _p15(500),
)
#: The cases of the ``aps_roots`` table: those without a closed form.
TABLE_CASES: tuple[Case, ...] = tuple(c for c in CASES if not c.closed_form)
BY_CASE: dict[str, Case] = {c.case: c for c in CASES}


# --- solver and verification -----------------------------------------------------------------


def _sign(v: MpReal) -> int:
    if not mp.isfinite(v):
        msg = f"f returned {v!r}"
        raise RootError(msg)
    return int(mp.sign(v))


def bisect(case: Case, prec: int) -> MpReal:
    """Return the reference root of ``case`` at ``prec`` bits (see the module docstring).

    The bracket ends are evaluated at ``prec`` bits; their signs must differ (an exact zero at an
    end or a midpoint is returned as the root). The loop halves the bracket until its width is at
    most ``2^-(prec - 8) max(|lo|, |hi|)`` or ``2^-2prec`` times the initial width, at most
    ``4 prec`` times (a root at 0 needs about ``2 prec + log2(b - a)`` halvings).
    """
    with mp.workprec(prec):
        lo, hi = case.lo(), case.hi()
        s_lo, s_hi = _sign(case.f(lo)), _sign(case.f(hi))
        if s_lo == 0:
            return lo
        if s_hi == 0:
            return hi
        if s_lo == s_hi:
            msg = f"{case.case}: f has the same sign at both ends of {case.bracket}"
            raise RootError(msg)
        rel = mp.ldexp(1, 8 - prec)
        floor = mp.ldexp(hi - lo, -2 * prec)
        for _ in range(4 * prec):
            if hi - lo <= max(rel * max(abs(lo), abs(hi)), floor):
                return (lo + hi) / 2
            mid = (lo + hi) / 2
            s = _sign(case.f(mid))
            if s == 0:
                return mid
            if s == s_lo:
                lo = mid
            else:
                hi = mid
    msg = f"{case.case}: bisection did not reach its width after {4 * prec} halvings"
    raise RootError(msg)


def verify_sign_change(case: Case, root: MpReal, eps_log2: int, prec: int) -> None:
    """Check at ``prec`` bits that f changes sign across [root - eps, root + eps].

    ``eps = 2^eps_log2 |root|``. The ends of the bracket must give the same signs as on either
    side of the root (so the sign change is the bracket's), and ``root +- eps`` must lie inside
    the bracket. Raises :class:`RootError` otherwise.
    """
    with mp.workprec(prec):
        x = mp.mpf(root)
        if x == 0:
            msg = f"{case.case}: the root is 0, where a relative eps is meaningless"
            raise RootError(msg)
        eps = mp.ldexp(abs(x), eps_log2)
        left, right = x - eps, x + eps
        lo, hi = case.lo(), case.hi()
        if not lo < left < right < hi:
            msg = f"{case.case}: root {x} +- eps is not inside {case.bracket}"
            raise RootError(msg)
        signs = [_sign(case.f(v)) for v in (lo, left, right, hi)]
        if 0 in signs or signs[0] != signs[1] or signs[2] != signs[3] or signs[1] == signs[2]:
            msg = f"{case.case}: no sign change across root +- 2^{eps_log2} |root| ({signs})"
            raise RootError(msg)
