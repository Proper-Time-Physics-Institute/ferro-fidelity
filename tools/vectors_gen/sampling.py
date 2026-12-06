# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Deterministic binary64 and double-word sampling for the golden tables (TST-006).

Every draw is built from :meth:`random.Random.getrandbits` and exact IEEE binary64 operations
(``math.ldexp``, one rounded ``+``/``-``/``*`` where stated), so a given seed yields the same
inputs on every platform and every supported Python version. ``random.Random`` is seeded with an
integer, whose seeding algorithm and ``getrandbits`` stream are stable across CPython releases;
the higher-level helpers (``randrange``, ``uniform``, ``choice``) are deliberately not used.

A double-word input is a pair ``(hi, lo)`` of binary64 numbers with ``|lo| < ulp(hi) / 4``, so
that ``hi + lo`` rounds to ``hi`` (the pair is normalised) also when ``hi`` is a power of two. Its
value is ``hi + lo`` exactly.
"""

from __future__ import annotations

import math
import random

DD = tuple[float, float]

# Below this magnitude the low word of a double-word number would be subnormal: no low word.
LO_FLOOR = math.ldexp(1.0, -900)


def make_rng(seed: int) -> random.Random:
    """Return the generator's pseudo-random source (not for security: test-input sampling)."""
    return random.Random(seed)  # noqa: S311 - reproducible test inputs, not a security use


def below(rng: random.Random, n: int) -> int:
    """Return a uniform integer in ``[0, n)`` by rejection on ``getrandbits``."""
    if n <= 0:
        msg = f"below() needs a positive bound, got {n}"
        raise ValueError(msg)
    bits = (n - 1).bit_length()
    while True:
        r = rng.getrandbits(bits) if bits else 0
        if r < n:
            return r


def unit(rng: random.Random) -> float:
    """Return a uniform binary64 in ``[0, 1)`` with 53 random bits (exact)."""
    return math.ldexp(float(rng.getrandbits(53)), -53)


def uniform(rng: random.Random, a: float, b: float) -> float:
    """Return ``a + (b - a) * u`` with ``u`` from :func:`unit` (binary64, round to nearest)."""
    return a + (b - a) * unit(rng)


def log_uniform(rng: random.Random, e_lo: int, e_hi: int) -> float:
    """Return a positive binary64 in ``[2**e_lo, 2**(e_hi + 1))``: uniform exponent and mantissa."""
    e = e_lo + below(rng, e_hi - e_lo + 1)
    return math.ldexp(1.0 + math.ldexp(float(rng.getrandbits(52)), -52), e)


def signed(rng: random.Random, x: float) -> float:
    """Return ``x`` or ``-x`` with equal probability."""
    return -x if rng.getrandbits(1) else x


def low_word(rng: random.Random, hi: float) -> float:
    """Return a random low word for ``hi`` with ``|lo| < ulp(hi) / 4`` (0 for tiny or zero hi)."""
    if hi == 0.0 or abs(hi) < LO_FLOOR or not math.isfinite(hi):
        return 0.0
    e = math.frexp(hi)[1] - 1  # 2**e <= |hi| < 2**(e + 1); ulp(hi) = 2**(e - 52)
    mant = float(rng.getrandbits(53))  # < 2**53
    return signed(rng, math.ldexp(mant, e - 54 - 53))


def to_dd(rng: random.Random, his: tuple[float, ...], *, with_lo: bool) -> tuple[DD, ...]:
    """Attach low words to every component of ``his`` (or zero low words)."""
    return tuple((h, low_word(rng, h) if with_lo else 0.0) for h in his)
