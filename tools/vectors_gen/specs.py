# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""The golden-table registry: one :class:`Spec` per special function of ADR-0008's golden list.

ADR-0008 (option D1) takes reference values from astro-float at test time for the elementary
functions, R_C, K and E(k), and from committed mpmath golden tables for the rest: erf, erfc, Phi,
Phi^-1, ln Gamma, Gamma, R_F, R_D, R_J on general arguments, F, E(phi, k) and Pi. Each spec states
the function, its definition (DLMF), the mpmath call used as a black box (its source is not read,
ADR-0004), the domain of the pre-registered bound in ``tests/vectors/special-functions.toml``, the
fixed edge inputs and the sampling strata. Domain membership is decided exactly on the value
``hi + lo`` of each double-word input (``fractions.Fraction``; comparisons with pi/2 at 640 bits,
which is exact for a number of at most 160 significant bits and a power-of-two denominator).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from mpmath import mp

from vectors_gen.sampling import DD, below, log_uniform, signed, uniform

Exact = tuple[Fraction, ...]
# An mpmath real (mpmath.mpf). mpmath has no type information, so this is Any to mypy.
MpReal = Any
Draw = Callable[[random.Random], tuple[float, ...]]
DrawDD = Callable[[random.Random], tuple[DD, ...]]

TWO = Fraction(2)
HALF_PI_F64 = math.pi / 2  # the binary64 nearest pi/2, which is below pi/2
ONE_M_2M53 = 1.0 - math.ldexp(1.0, -53)  # largest binary64 below 1
PI_N_MAX = 1.0 - math.ldexp(1.0, -20)  # Pi: alpha^2 <= 1 - 2^-20


@dataclass(frozen=True)
class Stratum:
    """A sampling region: its weight in the sampled rows, a description and a draw.

    ``draw`` returns high words (low words are attached by the sampler); ``draw_dd``, when set,
    returns complete double-word pairs instead and ``draw`` is None.
    """

    weight: int
    text: str
    draw: Draw | None
    # A draw that returns complete double-word pairs (its own low words) instead of high words.
    draw_dd: DrawDD | None = None


@dataclass(frozen=True)
class Spec:
    """One golden table: the function, its domain, its inputs and its reference evaluation."""

    name: str
    function: str
    definition: str
    reference: str
    vectors: str
    domain: str
    args: tuple[str, ...]
    output: str
    edges: tuple[tuple[float, ...], ...]
    strata: tuple[Stratum, ...]
    in_domain: Callable[[Exact], bool]
    evaluate: Callable[[Sequence[Any]], Any]


# --- exact domain predicates ------------------------------------------------------------------


def _pow2(e: int) -> Fraction:
    return TWO**e


def _carlson_arg(v: Fraction) -> bool:
    """``v`` in {0} U [2^-100, 2^100]."""
    return v == 0 or _pow2(-100) <= v <= _pow2(100)


def _carlson_pos(v: Fraction) -> bool:
    """``v`` in [2^-100, 2^100]."""
    return _pow2(-100) <= v <= _pow2(100)


def _at_most_one_zero(vs: Sequence[Fraction]) -> bool:
    return sum(1 for v in vs if v == 0) <= 1


def _le_half_pi(v: Fraction) -> bool:
    with mp.workprec(640):
        return bool(mp.mpf(v.numerator) / v.denominator <= mp.pi / 2)


def _far_from_integer(v: Fraction) -> bool:
    """Distance from ``v`` to the nearest integer is at least 2^-30."""
    return abs(v - round(v)) >= _pow2(-30)


def _legendre_ok(phi: Fraction, k: Fraction) -> bool:
    return phi >= 0 and _le_half_pi(phi) and k * k <= 1 - _pow2(-100)


# --- reference evaluations (mpmath black box, at the caller's working precision) -------------


def _ncdf_inv(p: MpReal) -> MpReal:
    """Phi^-1(p): Newton's method on ln Phi(x) = ln q in the lower half, with symmetry above.

    The seed x0 = -sqrt(-2 ln q) lies left of the root (Phi(x0) = erfc(|x0| / sqrt 2) / 2 <
    exp(-x0^2 / 2) = q, by the bound erfc(z) < exp(-z^2) for z > 0, DLMF section 7.8), and ln Phi
    is increasing and concave (log-concavity of Phi), so the iteration increases monotonically to
    the root. It stops when the step is below 2^-(prec - 8) relative.
    """
    half = mp.mpf(1) / 2
    if p == half:
        return mp.zero
    q = p if p < half else mp.fsub(1, p, exact=True)  # exact: p near 1 may need ~950 bits
    target = mp.log(q)
    x = -mp.sqrt(-2 * target)
    tol = mp.ldexp(1, 8 - mp.prec)
    for _ in range(400):
        cdf = mp.ncdf(x)
        step = (mp.log(cdf) - target) * cdf / mp.npdf(x)
        x -= step
        if abs(step) <= tol * abs(x):
            return x if p < half else -x
    msg = f"Phi^-1 Newton iteration did not converge for p = {p}"
    raise ArithmeticError(msg)


def _ln_abs_gamma(x: MpReal) -> MpReal:
    if x > 0:
        return mp.loggamma(x)
    return mp.log(abs(mp.gamma(x)))


# --- strata helpers ---------------------------------------------------------------------------


def _carlson_draws(n: int, zero_slots: int) -> tuple[Stratum, ...]:
    """Strata for an n-argument Carlson integral whose first ``zero_slots`` may be zero."""

    def all_log(rng: random.Random) -> tuple[float, ...]:
        return tuple(log_uniform(rng, -100, 99) for _ in range(n))

    def one_zero(rng: random.Random) -> tuple[float, ...]:
        vals = list(all_log(rng))
        vals[below(rng, zero_slots)] = 0.0
        return tuple(vals)

    def near_equal(rng: random.Random) -> tuple[float, ...]:
        s = log_uniform(rng, -20, 19)
        d = math.ldexp(1.0, -10)
        return tuple(s * (1.0 + uniform(rng, -d, d)) for _ in range(n))

    def moderate(rng: random.Random) -> tuple[float, ...]:
        return tuple(uniform(rng, 0.5, 2.0) for _ in range(n))

    return (
        Stratum(4, "every argument log-uniform in [2^-100, 2^100)", all_log),
        Stratum(2, f"one of the first {zero_slots} arguments zero, the rest log-uniform", one_zero),
        Stratum(2, "near-equal arguments s(1 + d), s in [2^-20, 2^20), |d| <= 2^-10", near_equal),
        Stratum(2, "every argument uniform in [1/2, 2]", moderate),
    )


def _legendre_draws(with_n: bool) -> tuple[Stratum, ...]:
    """Strata over (phi, k) or (phi, alpha^2, k)."""

    def n_any(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, -1.0, PI_N_MAX),) if with_n else ()

    def mk(phi: float, k: float, n: tuple[float, ...]) -> tuple[float, ...]:
        return (phi, *n, k)

    def base(rng: random.Random) -> tuple[float, ...]:
        return mk(uniform(rng, 0.0, HALF_PI_F64), unit_k(rng), n_any(rng))

    def unit_k(rng: random.Random) -> float:
        return uniform(rng, 0.0, 1.0)

    def phi_top(rng: random.Random) -> tuple[float, ...]:
        return mk(HALF_PI_F64 - log_uniform(rng, -52, -3), unit_k(rng), n_any(rng))

    def k_top(rng: random.Random) -> tuple[float, ...]:
        phi = uniform(rng, 0.0, HALF_PI_F64)
        return mk(phi, 1.0 - log_uniform(rng, -53, -3), n_any(rng))

    def corner(rng: random.Random) -> tuple[float, ...]:
        phi = HALF_PI_F64 - log_uniform(rng, -52, -3)
        return mk(phi, 1.0 - log_uniform(rng, -53, -3), n_any(rng))

    def phi_small(rng: random.Random) -> tuple[float, ...]:
        return mk(log_uniform(rng, -60, -2), unit_k(rng), n_any(rng))

    def k_neg(rng: random.Random) -> tuple[float, ...]:
        return mk(uniform(rng, 0.0, HALF_PI_F64), -unit_k(rng), n_any(rng))

    def phi_quarter(rng: random.Random) -> tuple[float, ...]:
        d = math.ldexp(1.0, -8)
        return mk(math.pi / 4 + uniform(rng, -d, d), unit_k(rng), n_any(rng))

    nt = ", alpha^2 uniform in [-1, 1 - 2^-20]" if with_n else ""
    strata = [
        Stratum(3, f"phi uniform in [0, pi/2], k uniform in [0, 1){nt}", base),
        Stratum(2, f"phi = pi/2 - d, d log-uniform in [2^-52, 2^-2){nt}", phi_top),
        Stratum(2, f"k = 1 - d, d log-uniform in [2^-53, 2^-2){nt}", k_top),
        Stratum(1, f"phi near pi/2 and k near 1 together{nt}", corner),
        Stratum(1, f"phi log-uniform in [2^-60, 2^-1){nt}", phi_small),
        Stratum(1, f"k uniform in (-1, 0]{nt}", k_neg),
        Stratum(
            1, f"phi within 2^-8 of pi/4 (the cos phi = sin(pi/2 - phi) switch){nt}", phi_quarter
        ),
    ]
    if with_n:

        def n_top(rng: random.Random) -> tuple[float, ...]:
            n = PI_N_MAX - log_uniform(rng, -60, -4)
            return mk(uniform(rng, 0.0, HALF_PI_F64), unit_k(rng), (n,))

        def n_neg(rng: random.Random) -> tuple[float, ...]:
            return mk(uniform(rng, 0.0, HALF_PI_F64), unit_k(rng), (uniform(rng, -1.0, -0.5),))

        def n_half(rng: random.Random) -> tuple[float, ...]:
            d = math.ldexp(1.0, -10)
            n = -0.5 + uniform(rng, -d, d)
            return mk(uniform(rng, 0.0, HALF_PI_F64), unit_k(rng), (n,))

        strata += [
            Stratum(2, "alpha^2 = (1 - 2^-20) - d, d log-uniform in [2^-60, 2^-3)", n_top),
            Stratum(2, "alpha^2 uniform in [-1, -1/2) (the wider-bound sub-domain)", n_neg),
            Stratum(1, "alpha^2 within 2^-10 of -1/2 (the sub-domain boundary)", n_half),
        ]
    return tuple(strata)


def _gamma_draws(
    x_max_exp: int, x_hi: float, neg_min: int, *, stirling_log: bool
) -> tuple[Stratum, ...]:
    """Strata for ln Gamma / Gamma: positive range up to ``x_hi``, negative down to ``-neg_min``.

    ``stirling_log`` adds a log-uniform stratum on [20, 2^20], where ln Gamma uses the Stirling
    series and the uniform and wide log-uniform strata put few points.
    """

    def pos_log(rng: random.Random) -> tuple[float, ...]:
        return (log_uniform(rng, -1000, x_max_exp),)

    def pos_core(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, 0.0, 3.0),)

    def near_zeros(rng: random.Random) -> tuple[float, ...]:
        base = 1.0 + float(rng.getrandbits(1))
        return (base + signed(rng, log_uniform(rng, -60, -2)),)

    def pos_mid(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, 3.0, min(30.0, x_hi)),)

    def pos_high(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, 20.0, x_hi),)

    def neg_uniform(rng: random.Random) -> tuple[float, ...]:
        return (-uniform(rng, 0.0, float(neg_min)),)

    def neg_near_int(rng: random.Random) -> tuple[float, ...]:
        n = float(below(rng, neg_min + 1))
        return (-n + signed(rng, log_uniform(rng, -30, -3)),)

    def neg_small(rng: random.Random) -> tuple[float, ...]:
        return (-log_uniform(rng, -60, -1),)

    def stirling(rng: random.Random) -> tuple[float, ...]:
        while True:  # rejection keeps the draw exact: log-uniform on [2^4, 2^20), x >= 20
            x = log_uniform(rng, 4, 19)
            if x >= 20.0:
                return (x,)

    extra = (
        (Stratum(2, "x log-uniform in [20, 2^20) (Stirling region)", stirling),)
        if stirling_log
        else ()
    )
    return (
        *extra,
        Stratum(
            3, f"x log-uniform in [2^-1000, 2^{x_max_exp + 1}), clipped to the domain", pos_log
        ),
        Stratum(2, "x uniform in [0, 3]", pos_core),
        Stratum(2, "x = 1 + d or 2 + d (the zeros of ln Gamma), |d| in [2^-60, 2^-1)", near_zeros),
        Stratum(1, "x uniform in [3, 30] (downward recurrence region)", pos_mid),
        Stratum(1, "x uniform in [20, x_max] (Stirling region)", pos_high),
        Stratum(2, f"x uniform in [-{neg_min}, 0]", neg_uniform),
        Stratum(2, f"x = -n + d, n in [0, {neg_min}], |d| in [2^-30, 2^-2)", neg_near_int),
        Stratum(1, "x = -d, d log-uniform in [2^-60, 2^0)", neg_small),
    )


# --- the registry -----------------------------------------------------------------------------

_P100 = math.ldexp(1.0, 100)
_M100 = math.ldexp(1.0, -100)
_MAXF = 1.7976931348623157e308


def _erf_specs() -> list[Spec]:
    def erf_draw_core(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, -6.0, 6.0),)

    def erf_draw_wide(rng: random.Random) -> tuple[float, ...]:
        return (signed(rng, log_uniform(rng, -900, 1023)),)

    def erf_draw_switch(rng: random.Random) -> tuple[float, ...]:
        return (signed(rng, uniform(rng, 1.875, 2.125)),)

    def erf_draw_small(rng: random.Random) -> tuple[float, ...]:
        return (signed(rng, log_uniform(rng, -60, -1)),)

    def erfc_draw_core(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, -6.0, 6.0),)

    def erfc_draw_tail(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, 6.0, 25.0),)

    def erfc_draw_switch(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, 0.375, 0.625),)

    def erfc_draw_neg(rng: random.Random) -> tuple[float, ...]:
        return (-log_uniform(rng, -60, 1023),)

    def erfc_draw_small(rng: random.Random) -> tuple[float, ...]:
        return (log_uniform(rng, -60, 2),)

    return [
        Spec(
            name="erf",
            function="erf(x)",
            definition="DLMF 7.2.1",
            reference="mpmath.erf(x)",
            vectors="SPECIAL-DD-ERF-REL-ERR, SPECIAL-F64-ERF-ULP",
            domain="x = 0 or 2^-900 <= |x| <= max finite",
            args=("x",),
            output="erf",
            edges=(
                (0.0,),
                (_M100**9,),
                (-(_M100**9),),
                (2.0,),
                (-2.0,),
                (6.0,),
                (26.0,),
                (_MAXF,),
                (-_MAXF,),
                (1.0,),
                (0.5,),
            ),
            strata=(
                Stratum(4, "x uniform in [-6, 6]", erf_draw_core),
                Stratum(2, "|x| log-uniform in [2^-900, 2^1024), random sign", erf_draw_wide),
                Stratum(
                    1,
                    "|x| uniform in [15/8, 17/8] (the series / 1 - erfc switch at 2)",
                    erf_draw_switch,
                ),
                Stratum(1, "|x| log-uniform in [2^-60, 2^0), random sign", erf_draw_small),
            ),
            in_domain=lambda a: a[0] == 0 or abs(a[0]) >= _pow2(-900),
            evaluate=lambda a: mp.erf(a[0]),
        ),
        Spec(
            name="erfc",
            function="erfc(x)",
            definition="DLMF 7.2.2",
            reference="mpmath.erfc(x)",
            vectors="SPECIAL-DD-ERFC-REL-ERR, SPECIAL-DD-ERFC-TAIL-REL-ERR, SPECIAL-F64-ERFC-ULP",
            domain="x <= 25 (bound 512 u^2 for x <= 6, 8192 u^2 for 6 < x <= 25)",
            args=("x",),
            output="erfc",
            edges=(
                (0.0,),
                (0.476936,),
                (6.0,),
                (math.nextafter(6.0, 7.0),),
                (25.0,),
                (-6.0,),
                (-_MAXF,),
                (1.0,),
                (_M100**9,),
            ),
            strata=(
                Stratum(4, "x uniform in [-6, 6]", erfc_draw_core),
                Stratum(3, "x uniform in [6, 25] (the tail bound)", erfc_draw_tail),
                Stratum(
                    1,
                    "x uniform in [3/8, 5/8] (the 1 - erf / continued-fraction switch)",
                    erfc_draw_switch,
                ),
                Stratum(1, "x = -d, d log-uniform in [2^-60, 2^1024)", erfc_draw_neg),
                Stratum(1, "x log-uniform in [2^-60, 2^3), clipped to x <= 25", erfc_draw_small),
            ),
            in_domain=lambda a: a[0] <= 25,
            evaluate=lambda a: mp.erfc(a[0]),
        ),
    ]


def _ncdf_specs() -> list[Spec]:
    def core(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, -8.0, 8.0),)

    def tail(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, -35.0, -8.0),)

    def far_tail(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, -35.0, -30.0),)

    def high(rng: random.Random) -> tuple[float, ...]:
        return (log_uniform(rng, 3, 1023),)

    def small(rng: random.Random) -> tuple[float, ...]:
        return (signed(rng, log_uniform(rng, -60, -1)),)

    def p_low(rng: random.Random) -> tuple[float, ...]:
        return (log_uniform(rng, -890, -2),)

    def p_any(rng: random.Random) -> tuple[float, ...]:
        return (uniform(rng, 0.0, 1.0),)

    def p_high(rng: random.Random) -> tuple[float, ...]:
        return (1.0 - log_uniform(rng, -53, -2),)

    def p_tail_high(rng: random.Random) -> tuple[DD, ...]:
        # p = 1 - q as the double word (1, -q), q in [2^-890, 2^-55): |lo| < ulp(1)/4, so the
        # pair is normalised, and 1 - p = q exactly, down to the lower tail's depth.
        return ((1.0, -log_uniform(rng, -890, -56)),)

    def p_mid(rng: random.Random) -> tuple[float, ...]:
        return (0.5 + signed(rng, log_uniform(rng, -53, -3)),)

    def p_ok(a: Exact) -> bool:
        p = a[0]
        return 0 < p < 1 and min(p, 1 - p) >= _pow2(-890)

    return [
        Spec(
            name="ncdf",
            function="Phi(x) = erfc(-x / sqrt 2) / 2",
            definition=(
                "Phi(x) = (2 pi)^(-1/2) int_-inf^x exp(-s^2/2) ds; DLMF 7.2.2 by substitution"
            ),
            reference="mpmath.ncdf(x)",
            vectors="SPECIAL-DD-NCDF-REL-ERR, SPECIAL-DD-NCDF-TAIL-REL-ERR, SPECIAL-F64-NCDF-ULP",
            domain="x >= -35 (bound 2048 u^2 for x >= -8, 32768 u^2 for -35 <= x < -8)",
            args=("x",),
            output="ncdf",
            edges=(
                (0.0,),
                (-8.0,),
                (math.nextafter(-8.0, -9.0),),
                (-35.0,),
                (8.0,),
                (_MAXF,),
                (1.0,),
                (-1.0,),
            ),
            strata=(
                Stratum(4, "x uniform in [-8, 8]", core),
                Stratum(3, "x uniform in [-35, -8] (the tail bound)", tail),
                Stratum(1, "x uniform in [-35, -30]", far_tail),
                Stratum(1, "x log-uniform in [2^3, 2^1024)", high),
                Stratum(1, "|x| log-uniform in [2^-60, 2^0), random sign", small),
            ),
            in_domain=lambda a: a[0] >= -35,
            evaluate=lambda a: mp.ncdf(a[0]),
        ),
        Spec(
            name="ncdf_inv",
            function="Phi^-1(p)",
            definition="inverse of Phi (above); Phi^-1(1 - q) = -Phi^-1(q)",
            reference=(
                "Newton's method on mpmath.log(mpmath.ncdf(x)) = log(min(p, 1 - p)) with "
                "mpmath.npdf, seed -sqrt(-2 log q), to 2^-(prec - 8) relative"
            ),
            vectors="SPECIAL-DD-NCDFINV-REL-ERR, SPECIAL-F64-NCDFINV-ULP",
            domain="0 < p < 1, min(p, 1 - p) >= 2^-890; Phi^-1(1/2) = 0",
            args=("p",),
            output="ncdf_inv",
            edges=(
                (math.ldexp(1.0, -890),),
                (0.5,),
                (math.nextafter(0.5, 1.0),),
                (math.nextafter(0.5, 0.0),),
                (ONE_M_2M53,),
                (0.25,),
                (0.975,),
            ),
            strata=(
                Stratum(4, "p log-uniform in [2^-890, 2^-1)", p_low),
                Stratum(3, "p uniform in [0, 1)", p_any),
                Stratum(2, "p = 1 - d, d log-uniform in [2^-53, 2^-1)", p_high),
                Stratum(1, "p = 1/2 + d, |d| log-uniform in [2^-53, 2^-2)", p_mid),
                Stratum(
                    2,
                    "p = 1 - q as the double word (1, -q), q log-uniform in [2^-890, 2^-55)",
                    None,
                    draw_dd=p_tail_high,
                ),
            ),
            in_domain=p_ok,
            evaluate=lambda a: _ncdf_inv(a[0]),
        ),
    ]


def _gamma_specs() -> list[Spec]:
    def lngamma_ok(a: Exact) -> bool:
        x = a[0]
        if x > 0:
            return _pow2(-1000) <= x <= _pow2(1000)
        return -1000 <= x < 0 and _far_from_integer(x)

    def gamma_ok(a: Exact) -> bool:
        x = a[0]
        if x > 0:
            return _pow2(-1000) <= x <= 169
        return -150 <= x < 0 and _far_from_integer(x)

    tiny = math.ldexp(1.0, -1000)
    near = math.ldexp(1.0, -30)
    return [
        Spec(
            name="lngamma",
            function="ln |Gamma(x)|",
            definition="DLMF 5.2.1 (Gamma), the real logarithm of its modulus",
            reference="mpmath.loggamma(x) for x > 0; mpmath.log(abs(mpmath.gamma(x))) for x < 0",
            vectors="SPECIAL-DD-LNGAMMA-ERR, SPECIAL-DD-LNGAMMA-NEG-ERR, SPECIAL-F64-LNGAMMA-ULP",
            domain=(
                "2^-1000 <= x <= 2^1000, and -1000 <= x < 0 at distance >= 2^-30 from an integer"
            ),
            args=("x",),
            output="lngamma",
            edges=(
                (1.0,),
                (2.0,),
                (0.5,),
                (1.5,),
                (20.0,),
                (tiny,),
                (math.ldexp(1.0, 1000),),
                (-0.5,),
                (-1000.0 + 0.5,),
                (-1.0 + near,),
                (-1.0 - near,),
                (-999.0 - near,),
            ),
            strata=_gamma_draws(999, math.ldexp(1.0, 1000), 1000, stirling_log=True),
            in_domain=lngamma_ok,
            evaluate=lambda a: _ln_abs_gamma(a[0]),
        ),
        Spec(
            name="gamma",
            function="Gamma(x)",
            definition="DLMF 5.2.1",
            reference="mpmath.gamma(x)",
            vectors=(
                "SPECIAL-DD-GAMMA-NORM-ERR, SPECIAL-DD-GAMMA-NEG-NORM-ERR, SPECIAL-F64-GAMMA-ULP"
            ),
            domain="2^-1000 <= x <= 169, and -150 <= x < 0 at distance >= 2^-30 from an integer",
            args=("x",),
            output="gamma",
            edges=(
                (1.0,),
                (2.0,),
                (0.5,),
                (1.5,),
                (10.0,),
                (169.0,),
                (tiny,),
                (-0.5,),
                (-149.5,),
                (-1.0 + near,),
                (-1.0 - near,),
                (-149.0 - near,),
            ),
            strata=_gamma_draws(7, 169.0, 150, stirling_log=False),
            in_domain=gamma_ok,
            evaluate=lambda a: mp.gamma(a[0]),
        ),
    ]


def _carlson_specs() -> list[Spec]:
    return [
        Spec(
            name="carlson_rf",
            function="R_F(x, y, z)",
            definition="DLMF 19.16.1",
            reference="mpmath.elliprf(x, y, z)",
            vectors="SPECIAL-DD-RF-REL-ERR, SPECIAL-F64-RF-ULP",
            domain="x, y, z in {0} U [2^-100, 2^100], at most one of them zero",
            args=("x", "y", "z"),
            output="rf",
            edges=(
                (1.0, 1.0, 1.0),
                (0.0, 1.0, 2.0),
                (1.0, 2.0, 0.0),
                (2.0, 3.0, 4.0),
                (_M100, _M100, _P100),
                (_P100, _P100, _M100),
                (0.0, _M100, _P100),
                (_P100, 0.0, _M100),
            ),
            strata=_carlson_draws(3, 3),
            in_domain=lambda a: all(_carlson_arg(v) for v in a) and _at_most_one_zero(a),
            evaluate=lambda a: mp.elliprf(a[0], a[1], a[2]),
        ),
        Spec(
            name="carlson_rd",
            function="R_D(x, y, z)",
            definition="DLMF 19.16.5",
            reference="mpmath.elliprd(x, y, z)",
            vectors="SPECIAL-DD-RD-REL-ERR, SPECIAL-F64-RD-ULP",
            domain="x, y in {0} U [2^-100, 2^100] with at most one zero, z in [2^-100, 2^100]",
            args=("x", "y", "z"),
            output="rd",
            edges=(
                (1.0, 1.0, 1.0),
                (0.0, 2.0, 1.0),
                (2.0, 3.0, 4.0),
                (0.0, _M100, _P100),
                (_P100, _P100, _M100),
                (_M100, _M100, _P100),
                (_P100, 0.0, _M100),
            ),
            strata=_carlson_draws(3, 2),
            in_domain=lambda a: (
                _carlson_arg(a[0])
                and _carlson_arg(a[1])
                and _at_most_one_zero(a[:2])
                and _carlson_pos(a[2])
            ),
            evaluate=lambda a: mp.elliprd(a[0], a[1], a[2]),
        ),
        Spec(
            name="carlson_rj",
            function="R_J(x, y, z, p)",
            definition="DLMF 19.16.2 (p > 0, no Cauchy principal value)",
            reference="mpmath.elliprj(x, y, z, p)",
            vectors="SPECIAL-DD-RJ-REL-ERR, SPECIAL-F64-RJ-ULP",
            domain=("x, y, z in {0} U [2^-100, 2^100] with at most one zero, p in [2^-100, 2^100]"),
            args=("x", "y", "z", "p"),
            output="rj",
            edges=(
                (1.0, 1.0, 1.0, 1.0),
                (0.0, 1.0, 2.0, 3.0),
                (2.0, 3.0, 4.0, 5.0),
                (_M100, _P100, 1.0, _M100),
                (0.0, _M100, _P100, 1.0),
                (1.0, 1.0, 1.0, _M100),
                (1.0, 1.0, 1.0, _P100),
                (_P100, _P100, 0.0, _P100),
            ),
            strata=_carlson_draws(4, 3),
            in_domain=lambda a: (
                all(_carlson_arg(v) for v in a[:3])
                and _at_most_one_zero(a[:3])
                and _carlson_pos(a[3])
            ),
            evaluate=lambda a: mp.elliprj(a[0], a[1], a[2], a[3]),
        ),
    ]


def _legendre_specs() -> list[Spec]:
    edges2 = (
        (0.0, 0.5),
        (HALF_PI_F64, 0.0),
        (HALF_PI_F64, 0.5),
        (HALF_PI_F64, ONE_M_2M53),
        (1.0, 0.0),
        (1.0, 0.5),
        (math.ldexp(1.0, -60), 0.9),
        (math.pi / 4, -0.75),
    )
    domain2 = "0 <= phi <= pi/2, k^2 <= 1 - 2^-100 (k is the modulus; mpmath takes m = k^2)"
    return [
        Spec(
            name="ellip_f",
            function="F(phi, k)",
            definition="DLMF 19.2.4",
            reference="mpmath.ellipf(phi, k^2)",
            vectors="SPECIAL-DD-ELLIPF-REL-ERR, SPECIAL-F64-ELLIPF-ULP",
            domain=domain2,
            args=("phi", "k"),
            output="ellip_f",
            edges=edges2,
            strata=_legendre_draws(with_n=False),
            in_domain=lambda a: _legendre_ok(a[0], a[1]),
            evaluate=lambda a: mp.ellipf(a[0], a[1] * a[1]),
        ),
        Spec(
            name="ellip_einc",
            function="E(phi, k)",
            definition="DLMF 19.2.5",
            reference="mpmath.ellipe(phi, k^2)",
            vectors="SPECIAL-DD-ELLIPEINC-ERR, SPECIAL-F64-ELLIPEINC-ULP",
            domain=domain2,
            args=("phi", "k"),
            output="ellip_einc",
            edges=edges2,
            strata=_legendre_draws(with_n=False),
            in_domain=lambda a: _legendre_ok(a[0], a[1]),
            evaluate=lambda a: mp.ellipe(a[0], a[1] * a[1]),
        ),
        Spec(
            name="ellip_pi",
            function="Pi(phi, alpha^2, k)",
            definition="DLMF 19.2.7",
            reference="mpmath.ellippi(alpha^2, phi, k^2)",
            vectors=(
                "SPECIAL-DD-ELLIPPI-REL-ERR, SPECIAL-DD-ELLIPPI-NEG-REL-ERR, "
                "SPECIAL-F64-ELLIPPI-ULP"
            ),
            domain=(
                "0 <= phi <= pi/2, k^2 <= 1 - 2^-100, -1 <= alpha^2 <= 1 - 2^-20 "
                "(alpha^2 is the characteristic; bound 2048 u^2 for alpha^2 >= -1/2, "
                "4096 u^2 below)"
            ),
            args=("phi", "alpha2", "k"),
            output="ellip_pi",
            edges=(
                (HALF_PI_F64, 0.0, 0.5),
                (HALF_PI_F64, PI_N_MAX, ONE_M_2M53),
                (HALF_PI_F64, -1.0, 0.5),
                (1.0, -0.5, 0.5),
                (0.0, 0.5, 0.5),
                (1.0, PI_N_MAX, 0.0),
                (HALF_PI_F64, -1.0, ONE_M_2M53),
            ),
            strata=_legendre_draws(with_n=True),
            in_domain=lambda a: _legendre_ok(a[0], a[2]) and -1 <= a[1] <= 1 - _pow2(-20),
            evaluate=lambda a: mp.ellippi(a[1], a[0], a[2] * a[2]),
        ),
    ]


SPECS: dict[str, Spec] = {
    s.name: s
    for s in (*_carlson_specs(), *_legendre_specs(), *_erf_specs(), *_ncdf_specs(), *_gamma_specs())
}
