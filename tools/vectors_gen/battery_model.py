# SPDX-FileCopyrightText: 2026 Proper-Time Physics Institute
# SPDX-License-Identifier: Apache-2.0
"""Statistical-battery model of ADR-0017 (ROADMAP 12.1; TST-006, TST-008, NUM-044).

Everything here is exact integer or rational arithmetic, or mpmath at :data:`REF_BITS` bits. It is
the independent side of the battery's evidence: ROADMAP 12.2 registers
``tests/vectors/battery.toml`` from it, before any Rust (TST-006).

* **Null distributions** at small registered parameters, each from a closed form or recurrence and
  checked against exhaustive enumeration: the binomial count of ones (monobit), the collision count
  of n balls in k urns (Knuth 1997, section 3.3.2 I; occupancy recurrence) and its convolution over
  sub-runs, the GF(2) rank of an L x K matrix (Kovalenko 1972 product formula), the linear
  complexity of an M-bit block (Rueppel 1986) and its seven classes of NIST SP 800-22 section 2.10,
  gap lengths (Knuth section 3.3.2 C) and the final position and maximum excursion of a +-1 walk.
* **Tails** (ADR-0017 B1): the log-space sums and series a p-value is built from, modelled step by
  step at :data:`REF_BITS` bits with the stop and drop rules, against mpmath's regularized
  incomplete gamma and exact binomial sums; and the stated error bound on ln p from the registered
  double-double bounds.
* **NIST SP 800-22 Rev. 1a worked examples** (the publication text only): the raw counts recomputed
  from the printed inputs, and the printed derived statistics and p-values through a test-only
  reference path of NIST's own formulas (:class:`NistRef`).
* **The size-to-parameter map**, the validity conditions and the caps per family; the run-time and
  memory cost model; the seeds, the follow-up keys and the calibration criterion.
* **Canaries**: the weak generators of ADR-0017 with LSB-first packing, and a small Python probe of
  the cheap families that shows at which size each canary is caught.

Clean room (ADR-0004, AGENTS.md rule 7): written from the papers and publication text cited in
ADR-0017. No source code of TestU01, PractRand, Dieharder or the NIST STS was read.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

import mpmath
from mpmath import mp, mpf

from vectors_gen import rng_model as rm

#: Working precision of every mpmath reference and of the B1 model.
REF_BITS = 256

# --- Registered double-double bounds the p-values inherit (ADR-0008; real-backends.toml) ---------

#: REAL-DD-EXP-REL-ERR, REAL-DD-LN-REL-ERR, REAL-DD-ADD-REL-ERR, REAL-DD-MUL-REL-ERR (u^2 relative)
#: and SPECIAL-DD-LNGAMMA-ERR (u^2, error over max(1, |ln Gamma|)).
DD_EXP, DD_LN, DD_ADD, DD_MUL, DD_LNGAMMA = 128.0, 128.0, 3.0, 5.0, 256.0
#: The rows those numbers are read from (the tests check each against its registered tolerance).
BOUND_ROWS = (
    "REAL-DD-EXP-REL-ERR",
    "REAL-DD-LN-REL-ERR",
    "REAL-DD-ADD-REL-ERR",
    "REAL-DD-MUL-REL-ERR",
    "SPECIAL-DD-LNGAMMA-ERR",
)
#: Registered domain of the double-double exp (REAL-DD-EXP-REL-ERR).
EXP_DOMAIN = (-600, 700)
#: Registered domain of the double-double ln (REAL-DD-LN-REL-ERR): x = m 2^k, k in [-500, 500];
#: and x = 1 + d with |d| in [2^-60, 0.1].
LN_EXP_CAP = 500
LN_NEAR_ONE = Fraction(1, 1 << 60)
#: Registered domain of the double-double ln Gamma (SPECIAL-DD-LNGAMMA-ERR): 2^-1000 <= x <= 2^1000.
LNGAMMA_CAP = 1000

# --- B1 summation rules (ADR-0017) ----------------------------------------------------------------

#: A series stops when its remainder bound is at most STOP times the partial sum; a term below
#: STOP times the largest term is dropped (its mass bounded and counted).
STOP_EXP = 110
#: Every summation exp argument stays in [-EXP_SPAN, 0] (ln 2^-110 = -76.2, so -77 suffices).
EXP_SPAN = 77
#: Cap on the number of terms of one tail (finite sums and series).
TERM_CAP = 1 << 26
#: Factorials ln k! come from the recurrence up to this k, from ln Gamma(k + 1) above it.
LNFACT_RECURRENCE_LIMIT = 1 << 12
#: Caps on the chi^2 parameters (even nu only) and on the statistic.
NU_CAP = 1 << 16
CHI2_X_CAP = Fraction(1 << 24)
#: The report shows p itself only when ln p >= P_SHOWN (ADR-0017 Accuracy).
P_SHOWN = -600


def u2() -> mpf:
    """Return u^2 = 2^-106 at the working precision."""
    return mpf(2) ** -106


#: Parameters fixed by this model (12.2 registers them).
BLOCK_COUNT = 64  # block frequency: N = 64 blocks (nu = 64), M = n / 64
SERIAL_M = (3, 8, 16)
GAP_P, GAP_T = Fraction(1, 8), 16  # p = 1/8 on the top 32 bits of a word; 17 cells, nu = 16
BIRTHDAY_LAMBDA_RUN, BIRTHDAY_E = 4, (12, 22)  # n = 2^e, d = 3e - 4 bits, lambda = n^3/(4 2^d)
COLLISION_N, COLLISION_K, COLLISION_RUNS_CAP = 1 << 14, 1 << 20, 1 << 10
RANK_SHAPES = ((32, 32), (64, 64))
LC_BLOCK = 1024
WALK_LENGTH = 1024


# --- Exact null distributions ---------------------------------------------------------------------


def binomial_pmf(n: int) -> list[Fraction]:
    """Return P(number of ones = k) for n fair bits, k = 0..n."""
    den = 1 << n
    return [Fraction(math.comb(n, k), den) for k in range(n + 1)]


def monobit_exhaustive(n: int) -> list[Fraction]:
    """Count the ones of every n-bit string (the enumeration side of :func:`binomial_pmf`)."""
    counts = [0] * (n + 1)
    for w in range(1 << n):
        counts[w.bit_count()] += 1
    return [Fraction(c, 1 << n) for c in counts]


def occupancy(n: int, k: int) -> list[Fraction]:
    """Return P(exactly j urns occupied), j = 0..n, for n balls thrown into k urns.

    The recurrence of Knuth 1997, section 3.3.2 I: a new ball lands in an occupied urn with
    probability j/k and in an empty one with probability (k - j)/k.
    """
    p = [Fraction(0)] * (n + 1)
    p[0] = Fraction(1)
    for balls in range(n):
        q = [Fraction(0)] * (n + 1)
        for j in range(balls + 1):
            if p[j]:
                q[j] += p[j] * Fraction(j, k)
                if j + 1 <= n:
                    q[j + 1] += p[j] * Fraction(k - j, k)
        p = q
    return p


def collision_pmf(n: int, k: int) -> dict[int, Fraction]:
    """Return P(C = c) for the collision count C = n - (number of occupied urns)."""
    return {n - j: pj for j, pj in enumerate(occupancy(n, k)) if pj}


def collision_exhaustive(n: int, k: int) -> dict[int, Fraction]:
    """Enumerate all k^n placements of n balls (the enumeration side of :func:`collision_pmf`)."""
    counts: dict[int, int] = {}
    for placement in itertools.product(range(k), repeat=n):
        c = n - len(set(placement))
        counts[c] = counts.get(c, 0) + 1
    total = k**n
    return {c: Fraction(m, total) for c, m in sorted(counts.items())}


def convolve(a: dict[int, Fraction], b: dict[int, Fraction]) -> dict[int, Fraction]:
    """Return the distribution of the sum of two independent integer variables."""
    out: dict[int, Fraction] = {}
    for x, px in a.items():
        for y, py in b.items():
            out[x + y] = out.get(x + y, Fraction(0)) + px * py
    return out


def convolve_power(a: dict[int, Fraction], r: int) -> dict[int, Fraction]:
    """Return the distribution of the sum of r independent copies (binary powering)."""
    result: dict[int, Fraction] = {0: Fraction(1)}
    base = a
    while r:
        if r & 1:
            result = convolve(result, base)
        r >>= 1
        if r:
            base = convolve(base, base)
    return result


def gf2_rank_prob(rows: int, cols: int, r: int) -> Fraction:
    """P(rank = r) of a uniform rows x cols matrix over GF(2) (Kovalenko 1972 product formula).

    The number of rank-r matrices is prod_{i<r} (2^rows - 2^i)(2^cols - 2^i) / (2^r - 2^i).
    """
    if r < 0 or r > min(rows, cols):
        return Fraction(0)
    num = 1
    for i in range(r):
        num *= ((1 << rows) - (1 << i)) * ((1 << cols) - (1 << i))
    den = 1
    for i in range(r):
        den *= (1 << r) - (1 << i)
    return Fraction(num // den, 1 << (rows * cols))


def gf2_rank(row_words: Sequence[int]) -> int:
    """Rank over GF(2) of a matrix given as row bit masks (Gaussian elimination)."""
    rows = list(row_words)
    rank = 0
    while rows:
        pivot = rows.pop()
        if pivot:
            rank += 1
            low = pivot & -pivot
            rows = [x ^ pivot if x & low else x for x in rows]
    return rank


def gf2_rank_exhaustive(rows: int, cols: int) -> list[Fraction]:
    """Enumerate every rows x cols matrix and return P(rank = r), r = 0..min(rows, cols)."""
    counts = [0] * (min(rows, cols) + 1)
    mask = (1 << cols) - 1
    for m in range(1 << (rows * cols)):
        counts[gf2_rank([(m >> (cols * i)) & mask for i in range(rows)])] += 1
    return [Fraction(c, 1 << (rows * cols)) for c in counts]


def rank_classes(rows: int, cols: int) -> list[Fraction]:
    """Return the three rank classes: full rank, full rank - 1, and lower (nu = 2)."""
    full = min(rows, cols)
    p_full = gf2_rank_prob(rows, cols, full)
    p_minus = gf2_rank_prob(rows, cols, full - 1)
    return [p_full, p_minus, 1 - p_full - p_minus]


def berlekamp_massey(bits: Sequence[int]) -> int:
    """Linear complexity of a bit sequence (Berlekamp-Massey over GF(2))."""
    n = len(bits)
    c = [0] * (n + 1)
    b = [0] * (n + 1)
    c[0] = b[0] = 1
    lc, m = 0, -1
    for i in range(n):
        d = bits[i]
        for j in range(1, lc + 1):
            d ^= c[j] & bits[i - j]
        if d:
            t = c[:]
            shift = i - m
            for j in range(n + 1 - shift):
                c[j + shift] ^= b[j]
            if 2 * lc <= i:
                lc, m, b = i + 1 - lc, i, t
    return lc


def lc_count(n: int, lc: int) -> int:
    """Count the n-bit sequences of linear complexity lc (Rueppel 1986, Theorem 4.3).

    N_n(0) = 1 and N_n(L) = 2^min(2L - 1, 2(n - L)) for 1 <= L <= n.
    """
    if lc == 0:
        return 1
    if not 1 <= lc <= n:
        return 0
    return 1 << min(2 * lc - 1, 2 * (n - lc))


def lc_exhaustive(n: int) -> list[int]:
    """Enumerate every n-bit sequence and count it by linear complexity."""
    counts = [0] * (n + 1)
    for w in range(1 << n):
        counts[berlekamp_massey([(w >> i) & 1 for i in range(n)])] += 1
    return counts


def lc_mean(m: int) -> Fraction:
    """Return the mean linear complexity of an m-bit block (NIST SP 800-22, section 2.10.4)."""
    return (
        Fraction(m, 2)
        + Fraction(9 + (-1) ** (m + 1), 36)
        - (Fraction(m, 3) + Fraction(2, 9)) / (1 << m)
    )


#: Class bounds of T = (-1)^M (L - mu) + 2/9 (NIST SP 800-22, section 2.10.4 step 5): class 0 is
#: T <= -2.5, class i is (b_{i-1}, b_i], class 6 is T > 2.5.
LC_BOUNDS = (
    Fraction(-5, 2),
    Fraction(-3, 2),
    Fraction(-1, 2),
    Fraction(1, 2),
    Fraction(3, 2),
    Fraction(5, 2),
)


def lc_class(m: int, lc: int) -> int:
    """Class index 0..6 of a block of linear complexity lc."""
    t = (-1) ** m * (lc - lc_mean(m)) + Fraction(2, 9)
    for i, b in enumerate(LC_BOUNDS):
        if t <= b:
            return i
    return len(LC_BOUNDS)


@functools.cache
def lc_class_probs(m: int) -> list[Fraction]:
    """Exact class probabilities for finite m from Rueppel's count (not NIST's limiting values)."""
    probs = [Fraction(0)] * (len(LC_BOUNDS) + 1)
    for lc in range(m + 1):
        probs[lc_class(m, lc)] += Fraction(lc_count(m, lc), 1 << m)
    return probs


def gap_probs(p: Fraction, t: int) -> list[Fraction]:
    """Gap-length cell probabilities (Knuth section 3.3.2 C): r = 0..t-1, then r >= t."""
    q = 1 - p
    return [p * q**r for r in range(t)] + [q**t]


def first_gap_exhaustive(d: int, a: int, n: int) -> list[Fraction]:
    """P(the first visit to the a-symbol set is preceded by exactly r others), alphabet size d.

    Enumerates all d^n strings; returns r = 0..n-1 (strings with no visit are not counted).
    """
    counts = [0] * n
    for s in itertools.product(range(d), repeat=n):
        for r, x in enumerate(s):
            if x < a:
                counts[r] += 1
                break
    return [Fraction(c, d**n) for c in counts]


def walk_joint(length: int) -> dict[tuple[int, int], int]:
    """Count (final position H, maximum excursion max_k |S_k|) over all 2^length +-1 walks."""
    states: dict[tuple[int, int], int] = {(0, 0): 1}
    for _ in range(length):
        nxt: dict[tuple[int, int], int] = {}
        for (s, mx), c in states.items():
            for step in (-1, 1):
                key = (s + step, max(mx, abs(s + step)))
                nxt[key] = nxt.get(key, 0) + c
        states = nxt
    return states


def _walk_marginals_dp(length: int) -> tuple[dict[int, Fraction], dict[int, Fraction]]:
    """Return the marginals of :func:`walk_joint` (the recurrence side, small lengths)."""
    total = 1 << length
    h: dict[int, Fraction] = {}
    m: dict[int, Fraction] = {}
    for (s, mx), c in walk_joint(length).items():
        h[s] = h.get(s, Fraction(0)) + Fraction(c, total)
        m[mx] = m.get(mx, Fraction(0)) + Fraction(c, total)
    return dict(sorted(h.items())), dict(sorted(m.items()))


def walk_exhaustive(length: int) -> dict[tuple[int, int], int]:
    """Enumerate all 2^length walks (the enumeration side of :func:`walk_joint`)."""
    out: dict[tuple[int, int], int] = {}
    for w in range(1 << length):
        s = mx = 0
        for i in range(length):
            s += 1 if (w >> i) & 1 else -1
            mx = max(mx, abs(s))
        out[(s, mx)] = out.get((s, mx), 0) + 1
    return out


def walk_marginals(length: int) -> tuple[dict[int, Fraction], dict[int, Fraction]]:
    """Return the exact distributions of H (binomial) and of the maximum excursion (reflection)."""
    total = 1 << length
    h = {2 * k - length: Fraction(math.comb(length, k), total) for k in range(length + 1)}
    below = [walk_reflection_max(length, z) for z in range(1, length + 2)]
    m = {
        z - 1: below[z - 1] - (below[z - 2] if z >= 2 else Fraction(0))
        for z in range(1, length + 2)
    }
    return h, {k: v for k, v in m.items() if v}


@functools.cache
def _combs(n: int) -> tuple[int, ...]:
    return tuple(math.comb(n, k) for k in range(n + 1))


def walk_reflection_max(length: int, z: int) -> Fraction:
    """P(max_k |S_k| < z) by the reflection principle (Feller vol. 1, ch. III).

    Paths staying strictly inside (-z, z) and ending at x number
    sum_j [N(x + 4jz) - N(2z - x + 4jz)], with N(y) = C(n, (n + y)/2); summed over x.
    """
    n = length
    if z > n:
        return Fraction(1)
    combs = _combs(n)

    def count(y: int) -> int:
        return combs[(n + y) // 2] if abs(y) <= n and (n + y) % 2 == 0 else 0

    jmax = n // (4 * z) + 2
    total = 0
    for x in range(-z + 1, z):
        if (n + x) % 2:
            continue
        for j in range(-jmax, jmax + 1):
            total += count(x + 4 * j * z) - count(2 * z - x + 4 * j * z)
    return Fraction(total, 1 << n)


def merge_cells(probs: Sequence[Fraction], count: int, min_expected: int = 5) -> list[Fraction]:
    """Merge extreme cells until every expected count is >= min_expected and the count is odd.

    Each end accumulates inward until its expected count reaches min_expected; then, while the
    number of cells is even (odd nu) or a cell is still too small, the smaller end is merged.
    """
    lo, hi = 0, len(probs) - 1
    left, right = probs[lo], probs[hi]
    while left * count < min_expected and lo + 1 < hi:
        lo += 1
        left += probs[lo]
    while right * count < min_expected and hi - 1 > lo:
        hi -= 1
        right += probs[hi]
    cells = [left, *probs[lo + 1 : hi], right] if hi > lo else [left]
    while len(cells) > 1 and (min(cells) * count < min_expected or len(cells) % 2 == 0):
        if cells[0] <= cells[-1]:
            cells[1] += cells[0]
            cells.pop(0)
        else:
            cells[-2] += cells[-1]
            cells.pop()
    return cells


def single_walk_max_tail(n: int, z: int) -> Fraction:
    """P(max_{1<=k<=n} |S_k| >= z) for one n-step walk (the exact cusum null), by counting."""
    inside = {0: 1}
    for _ in range(n):
        nxt: dict[int, int] = {}
        for s, c in inside.items():
            for t in (s - 1, s + 1):
                if abs(t) < z:
                    nxt[t] = nxt.get(t, 0) + c
        inside = nxt
    return 1 - Fraction(sum(inside.values()), 1 << n)


def null_failures() -> list[str]:  # noqa: PLR0912
    """Compare every closed form with exhaustive enumeration at the small registered parameters."""
    found = []
    for n in SMALL_MONOBIT:
        if binomial_pmf(n) != monobit_exhaustive(n):
            found.append(f"monobit n={n}: binomial != enumeration")
    for n, k in SMALL_COLLISION:
        if collision_pmf(n, k) != collision_exhaustive(n, k):
            found.append(f"collision n={n} k={k}: recurrence != enumeration")
        two = convolve_power(collision_pmf(n, k), 2)
        brute = convolve(collision_exhaustive(n, k), collision_exhaustive(n, k))
        if two != brute or sum(two.values()) != 1:
            found.append(f"collision n={n} k={k}: convolution of 2 sub-runs wrong")
    for rows, cols in SMALL_RANK:
        formula = [gf2_rank_prob(rows, cols, r) for r in range(min(rows, cols) + 1)]
        if formula != gf2_rank_exhaustive(rows, cols):
            found.append(f"rank {rows}x{cols}: product formula != enumeration")
    for n in SMALL_LC:
        if [lc_count(n, lc) for lc in range(n + 1)] != lc_exhaustive(n):
            found.append(f"linear complexity n={n}: Rueppel != Berlekamp-Massey enumeration")
    for d, a, n in SMALL_GAP:
        p = Fraction(a, d)
        want = [p * (1 - p) ** r for r in range(n)]
        if first_gap_exhaustive(d, a, n) != want:
            found.append(f"gap d={d} a={a} n={n}: geometric != enumeration")
    for length in SMALL_WALK:
        if walk_joint(length) != walk_exhaustive(length):
            found.append(f"walk length={length}: recurrence != enumeration")
        _, mx = _walk_marginals_dp(length)
        for z in range(1, length + 2):
            below = sum((p for m, p in mx.items() if m < z), Fraction(0))
            if walk_reflection_max(length, z) != below:
                found.append(f"walk length={length} z={z}: reflection != recurrence")
            if single_walk_max_tail(length, z) != 1 - below:
                found.append(f"walk length={length} z={z}: single-walk tail != recurrence")
        h_dp, m_dp = _walk_marginals_dp(length)
        if walk_marginals(length) != (h_dp, m_dp):
            found.append(f"walk length={length}: closed-form marginals != recurrence")
    for m in (LC_BLOCK,):
        if sum(lc_class_probs(m)) != 1:
            found.append(f"linear complexity M={m}: class probabilities do not sum to 1")
    for rows, cols in RANK_SHAPES:
        if sum(rank_classes(rows, cols)) != 1 or min(rank_classes(rows, cols)) <= 0:
            found.append(f"rank {rows}x{cols}: classes not a distribution")
    return found


#: Small parameters at which every closed form is checked by enumeration (12.2 registers them).
SMALL_MONOBIT = (1, 2, 5, 10, 16)
SMALL_COLLISION = ((3, 3), (4, 5), (5, 4), (6, 7), (7, 8))
SMALL_RANK = ((1, 1), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4))
SMALL_LC = (1, 2, 3, 5, 8, 10, 13, 16)
SMALL_GAP = ((2, 1, 8), (4, 1, 7), (5, 2, 6), (8, 3, 5))
SMALL_WALK = (1, 2, 3, 6, 10, 14)

# --- Tails: the B1 log-space construction modelled at REF_BITS bits -------------------------------


@dataclass
class Tail:
    """The result of one B1 tail: ln p, the number of terms summed, and the bounds used."""

    ln_p: mpf
    terms: int
    remainder: mpf  # registered remainder bound, relative to the sum
    dropped: mpf  # bound on the dropped mass, relative to the sum
    max_abs_ln_a: mpf = field(default_factory=lambda: mpf(0))  # largest |ln a| in a recurrence


def _ln(x: Fraction | int | mpf) -> mpf:
    """Ln at the working precision, refusing arguments outside the registered ln domain."""
    q = Fraction(x) if isinstance(x, Fraction | int) else None
    v = mpf(x.numerator) / x.denominator if isinstance(x, Fraction) else mpf(x)
    if v <= 0:
        raise ValueError("ln of a non-positive value")
    _m, e = mpmath.frexp(v)
    near_one = abs(q - 1) < LN_NEAR_ONE if q is not None else abs(v - 1) < mpf(2) ** -60
    if (q != 1 if q is not None else v != 1) and (abs(e) > LN_EXP_CAP or near_one):
        raise ValueError(f"ln argument {mpmath.nstr(v, 8)} outside REAL-DD-LN-REL-ERR's domain")
    return mpmath.log(v)


def ln_factorial(k: int) -> mpf:
    """Ln k!: the recurrence below LNFACT_RECURRENCE_LIMIT, ln Gamma(k + 1) above it."""
    if k <= LNFACT_RECURRENCE_LIMIT:
        return mpmath.fsum(_ln(j) for j in range(2, k + 1))
    if k + 1 > mpf(2) ** LNGAMMA_CAP:
        raise ValueError("ln Gamma argument above its registered domain")
    return mpmath.loggamma(k + 1)


def _sum_logspace(
    ln_first: mpf, ln_ratio: Callable[[int], mpf], count: int | None, ratio: Callable[[int], mpf]
) -> Tail:
    """Sum t_0, t_1, ... from ln t_0 and the log-ratios ln(t_{j+1}/t_j) (ADR-0017 B1).

    count is the number of terms of a finite sum, or None for a series. The sum stops at the
    first j where the ratio is below 1, has not increased since the previous step and the
    geometric remainder t_j r_j / (1 - r_j) is at most 2^-110 of the partial sum (finding F-1:
    ADR-0017 states the rule for ratios of at most 1/2; it is sound for any non-increasing ratio
    below 1, which the binomial tails need). Terms below e^-77 of the running largest are dropped;
    their number times e^-77 bounds their mass.
    """
    stop = mpf(2) ** -STOP_EXP
    ln_max = cur = ln_first
    s = mpf(1)  # partial sum in units of exp(ln_max)
    terms, dropped, j = 1, 0, 0
    remainder = mpf(0)
    prev_r = ratio(0)
    while count is None or terms < count:
        if terms > TERM_CAP:
            raise ValueError("term cap exceeded")
        r = ratio(j)
        t_rel = mpmath.exp(cur - ln_max)
        if r < 1 and r <= prev_r and t_rel * r / (1 - r) <= stop * s:
            remainder = t_rel * r / (1 - r) / s
            break
        prev_r = r
        cur = cur + ln_ratio(j)
        j += 1
        terms += 1
        if cur > ln_max:
            s = s * mpmath.exp(ln_max - cur) + 1
            ln_max = cur
        elif cur - ln_max >= -EXP_SPAN:
            s += mpmath.exp(cur - ln_max)
        else:
            dropped += 1
    return Tail(ln_max + mpmath.log(s), terms, remainder, dropped * mpmath.exp(-EXP_SPAN) / s)


def chi2_right(nu: int, x: Fraction) -> Tail:
    """Q(nu, x) = e^(-x/2) sum_{j<nu/2} (x/2)^j / j!, even nu (a finite sum)."""
    _check_chi2(nu, x)
    a = x / 2
    if a == 0:
        return Tail(mpf(0), 1, mpf(0), mpf(0))
    ln_a = _ln(a)
    t = _sum_logspace(
        -mpf(a.numerator) / a.denominator,
        lambda j: ln_a - _ln(j + 1),
        nu // 2,
        lambda j: mpf(a.numerator) / a.denominator / (j + 1),
    )
    t.max_abs_ln_a = abs(ln_a)
    return t


def chi2_left(nu: int, x: Fraction) -> Tail:
    """P(nu, x) = e^(-x/2) sum_{j>=0} (x/2)^(nu/2+j) / (nu/2 + j)!, even nu (a series)."""
    _check_chi2(nu, x)
    a = x / 2
    if a == 0:
        raise ValueError("chi^2 left tail at x = 0 is 0: reported as below e^-600 (open point F-3)")
    ln_a = _ln(a)
    h = nu // 2
    av = mpf(a.numerator) / a.denominator
    t = _sum_logspace(
        -av + h * ln_a - ln_factorial(h),
        lambda j: ln_a - _ln(h + j + 1),
        None,
        lambda j: av / (h + j + 1),
    )
    t.max_abs_ln_a = abs(ln_a)
    return t


def _check_chi2(nu: int, x: Fraction) -> None:
    if nu % 2 or nu <= 0 or nu > NU_CAP:
        raise ValueError(f"nu = {nu}: odd, non-positive or above the cap")
    if x < 0 or x > CHI2_X_CAP:
        raise ValueError("chi^2 statistic outside [0, cap]")


def poisson_left(lam: Fraction, k: int) -> Tail:
    """P(X <= k) = sum_{j<=k} e^-lam lam^j / j!, summed from j = k downwards (a finite sum)."""
    ln_l = _ln(lam)
    lv = mpf(lam.numerator) / lam.denominator
    t = _sum_logspace(
        -lv + k * ln_l - ln_factorial(k),
        lambda j: _ln(k - j) - ln_l,
        k + 1,
        lambda j: (k - j) / lv,
    )
    t.max_abs_ln_a = abs(ln_l)
    return t


def poisson_right(lam: Fraction, k: int) -> Tail:
    """P(X >= k) = sum_{j>=k} e^-lam lam^j / j! (a series)."""
    ln_l = _ln(lam)
    lv = mpf(lam.numerator) / lam.denominator
    t = _sum_logspace(
        -lv + k * ln_l - ln_factorial(k),
        lambda j: ln_l - _ln(k + j + 1),
        None,
        lambda j: lv / (k + j + 1),
    )
    t.max_abs_ln_a = abs(ln_l)
    return t


def binomial_right(n: int, k: int) -> Tail:
    """P(X >= k) for X ~ Binomial(n, 1/2), summed from j = k upwards (finite, may stop early)."""
    ln_first = ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k) - n * mpmath.log(2)
    return _sum_logspace(
        ln_first,
        lambda j: _ln(n - k - j) - _ln(k + j + 1),
        n - k + 1,
        lambda j: mpf(n - k - j) / (k + j + 1),
    )


def binomial_left(n: int, k: int) -> Tail:
    """P(X <= k) for X ~ Binomial(n, 1/2), by symmetry P(X >= n - k)."""
    return binomial_right(n, n - k)


def ln_p_bound(t: Tail, stat_sensitivity: mpf | None = None) -> mpf:
    """Stated absolute error bound of ln p (u^2), from the registered double-double bounds.

    Each term's ln comes from j recurrence steps, each adding one ln (|ln a| and ln(j + 1) times
    DD_LN) and two additions (2 DD_ADD times the running |ln t|); one exp per term (DD_EXP);
    J additions (J DD_ADD); the final ln of the sum (DD_LN, relative to |ln S| <= ln J); the
    remainder and dropped-mass bounds; and the statistic's error amplified by the tail's
    sensitivity (ADR-0017 B1). An engineering bound, as ADR-0008's are.
    """
    j = mpf(t.terms)
    ln_j = mpmath.log(j + 1)
    run = t.max_abs_ln_a + ln_j
    lnt_max = abs(t.ln_p) + j * run
    per_term = j * (run * DD_LN + 2 * DD_ADD * lnt_max)
    total = per_term + DD_EXP + j * DD_ADD + DD_LN * ln_j
    extra = mpf(0) if stat_sensitivity is None else stat_sensitivity
    return total + (t.remainder + t.dropped) / u2() + extra


def chi2_ref(nu: int, x: Fraction, side: str) -> mpf:
    """Mpmath's regularized incomplete gamma: the chi^2 right (Q) or left (P) tail."""
    a = mpf(nu) / 2
    xv = mpf(x.numerator) / x.denominator / 2
    if side == "right":
        return mpmath.gammainc(a, xv, mpmath.inf, regularized=True)
    return mpmath.gammainc(a, 0, xv, regularized=True)


def poisson_ref(lam: Fraction, k: int, side: str) -> mpf:
    """Poisson tails from the regularized incomplete gamma: P(X <= k) = Q(k + 1, lam)."""
    lv = mpf(lam.numerator) / lam.denominator
    if side == "left":
        return mpmath.gammainc(k + 1, lv, mpmath.inf, regularized=True)
    return mpmath.gammainc(k, 0, lv, regularized=True) if k > 0 else mpf(1)


def binomial_ref(n: int, k: int, side: str) -> Fraction:
    """Exact binomial tails (for the moderate n of the checks)."""
    pmf = binomial_pmf(n)
    return sum(pmf[k:], Fraction(0)) if side == "right" else sum(pmf[: k + 1], Fraction(0))


#: Grid of tail checks: (kind, parameters, statistic) at sizes where both sides are tractable.
TAIL_GRID: list[tuple[str, int | Fraction, Fraction | int]] = [
    *[("chi2", nu, Fraction(x, 4)) for nu in (2, 4, 16, 256) for x in (1, 7, 40, 200, 4000)],
    ("chi2", 2, Fraction(1, 1 << 40)),
    ("chi2", 65536, Fraction(65536 + 3 * 362)),  # nu cap, about 3 sigma above the mean
    *[("poisson", Fraction(lam), k) for lam in (1, 8, 16) for k in (0, 3, 8, 30)],
    ("poisson", Fraction(1, 1 << 20), 2),
    ("poisson", Fraction(1 << 17), (1 << 17) + 2000),
    *[("binomial", n, k) for n in (10, 100, 1000) for k in (0, n // 2, n // 2 + 3, (9 * n) // 10)],
]


def tail_failures() -> tuple[list[str], list[tuple[str, str, mpf, int, mpf]]]:
    """Run every grid point both ways; return findings and (case, side, error, terms, bound)."""
    found: list[str] = []
    rows: list[tuple[str, str, mpf, int, mpf]] = []
    with mp.workprec(REF_BITS):
        for kind, par, stat in TAIL_GRID:
            for side in ("right", "left"):
                label = f"{kind}({par}, {stat}) {side}"
                try:
                    if kind == "chi2":
                        assert isinstance(par, int)  # noqa: S101
                        assert isinstance(stat, Fraction)  # noqa: S101
                        t = (chi2_right if side == "right" else chi2_left)(par, stat)
                        ref = chi2_ref(par, stat, side)
                    elif kind == "poisson":
                        assert isinstance(par, Fraction)  # noqa: S101
                        assert isinstance(stat, int)  # noqa: S101
                        t = (poisson_right if side == "right" else poisson_left)(par, stat)
                        ref = poisson_ref(par, stat, side)
                    else:
                        assert isinstance(par, int)  # noqa: S101
                        assert isinstance(stat, int)  # noqa: S101
                        t = (binomial_right if side == "right" else binomial_left)(par, stat)
                        exact = binomial_ref(par, stat, side)
                        ref = mpf(exact.numerator) / exact.denominator
                except ValueError as exc:
                    rows.append((label, f"refused: {exc}", mpf(0), 0, mpf(0)))
                    continue
                err = abs(t.ln_p - mpmath.log(ref))
                allowed = 2 * (t.remainder + t.dropped) + mpf(2) ** -200
                rows.append((label, "ok", err, t.terms, ln_p_bound(t)))
                if err > allowed:
                    found.append(f"{label}: model ln p off by {mpmath.nstr(err, 5)}")
    return found, rows


# --- NIST SP 800-22 Rev. 1a worked examples (publication text, the reference path) ----------------

#: The publication the examples are read from (its text only, ADR-0004).
NIST_URL = "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-22r1a.pdf"
NIST_SHA256 = "38aba1b34a7fa52c440790d6e0cabf498e4b525177b3b6cebb399ab8ccf031d2"
NIST_RETRIEVED = "2026-12-24"
#: The 100-bit input printed in sections 2.1.8, 2.2.8, 2.12.8 and 2.13.8.
NIST_EPS100 = (
    "11001001000011111101101010100010001000010110100011"
    "00001000110100110001001100011001100010100010111000"
)


@dataclass(frozen=True)
class NistExample:
    """One worked example: section, test, input, parameters, printed counts and printed values."""

    section: str
    test: str
    eps: str
    params: tuple[int, ...]
    counts: tuple[int, ...]
    printed: tuple[str, ...]  # printed derived statistics and p-values, as printed


NIST_EXAMPLES = (
    NistExample("2.1.4", "monobit", "1011010101", (), (2,), ("0.632455532", "0.527089")),
    NistExample("2.1.8", "monobit", NIST_EPS100, (), (-16,), ("1.6", "0.109599")),
    NistExample("2.2.4", "block", "0110011010", (3,), (2, 1, 2), ("1", "0.801252")),
    NistExample("2.2.8", "block", NIST_EPS100, (10,), (), ("7.2", "0.706438")),
    NistExample("2.5.4", "rank", "01011001001010101101", (3, 3), (2, 3), ("0.596953", "0.741948")),
    NistExample("2.10.4", "lc", "1101011110001", (13,), (4,), ("6.777222", "2.999444")),
    NistExample(
        "2.11.4", "serial", "0011011101", (3,), (), ("2.8", "1.2", "0.4", "0.808792", "0.670320")
    ),
    NistExample("2.13.4", "cusum", "1011010111", (0,), (4,), ("0.4116588",)),
    NistExample("2.13.8", "cusum", NIST_EPS100, (0,), (16,), ("1.6", "0.219194")),
    NistExample("2.13.8", "cusum", NIST_EPS100, (1,), (19,), ("1.9", "0.114866")),
)
#: Printed in section 2.11.4 step (5) but inconsistent with the section's own formula and with its
#: conclusion (2.11.6 prints 0.808792 and 0.670320): recorded, not matched (finding F-4).
NIST_SERIAL_STEP5 = ("0.9057", "0.8805")
#: NIST's 32 x 32 rank class constants and its limiting linear-complexity class probabilities.
NIST_RANK = (Fraction(2888, 10000), Fraction(5776, 10000), Fraction(1336, 10000))
NIST_LC_PI = tuple(
    Fraction(x) for x in ("0.010417", "0.03125", "0.125", "0.5", "0.25", "0.0625", "0.020833")
)


def _bits(eps: str) -> list[int]:
    return [int(c) for c in eps]


def _rows(eps: str, m: int, q: int) -> list[list[int]]:
    b = _bits(eps)
    return [
        [
            int("".join(map(str, b[k * m * q + i * q : k * m * q + (i + 1) * q])), 2)
            for i in range(m)
        ]
        for k in range(len(b) // (m * q))
    ]


class NistRef:
    """NIST's own formulas, for the worked examples only (never a verdict; ADR-0017 Validation)."""

    @staticmethod
    def monobit(eps: str) -> tuple[int, mpf, mpf]:
        """S_n, s_obs = |S_n|/sqrt(n) and p = erfc(s_obs / sqrt 2)."""
        s = sum(2 * x - 1 for x in _bits(eps))
        s_obs = abs(s) / mpmath.sqrt(len(eps))
        return s, s_obs, mpmath.erfc(s_obs / mpmath.sqrt(2))

    @staticmethod
    def block(eps: str, m: int) -> tuple[list[int], Fraction, mpf]:
        """Ones per block, chi^2 = 4M sum (pi_i - 1/2)^2 and p = igamc(N/2, chi^2/2)."""
        b = _bits(eps)
        n_blocks = len(b) // m
        ones = [sum(b[i * m : (i + 1) * m]) for i in range(n_blocks)]
        chi2 = 4 * m * sum(((Fraction(o, m) - Fraction(1, 2)) ** 2 for o in ones), Fraction(0))
        p = mpmath.gammainc(
            mpf(n_blocks) / 2,
            mpf(chi2.numerator) / chi2.denominator / 2,
            mpmath.inf,
            regularized=True,
        )
        return ones, chi2, p

    @staticmethod
    def rank(
        eps: str, m: int, q: int, probs: Sequence[Fraction]
    ) -> tuple[list[int], Fraction, mpf]:
        """Ranks, chi^2 over (full, full - 1, rest) with given class probabilities, p."""
        ranks = [gf2_rank(rows) for rows in _rows(eps, m, q)]
        n = len(ranks)
        f = [ranks.count(m), ranks.count(m - 1)]
        f.append(n - f[0] - f[1])
        chi2 = sum(
            ((fi - p * n) ** 2 / (p * n) for fi, p in zip(f, probs, strict=True)), Fraction(0)
        )
        return ranks, chi2, mpmath.exp(-mpf(chi2.numerator) / chi2.denominator / 2)

    @staticmethod
    def lc(eps: str, m: int) -> tuple[int, Fraction, Fraction]:
        """L of the block, mu and T = (-1)^M (L - mu) + 2/9."""
        lc = berlekamp_massey(_bits(eps))
        mu = lc_mean(m)
        return lc, mu, (-1) ** m * (lc - mu) + Fraction(2, 9)

    @staticmethod
    def psi2(eps: str, m: int) -> Fraction:
        """psi^2_m over the sequence extended by its first m - 1 bits (section 2.11.4)."""
        if m <= 0:
            return Fraction(0)
        ext = eps + eps[: m - 1]
        n = len(eps)
        counts: dict[str, int] = {}
        for i in range(n):
            w = ext[i : i + m]
            counts[w] = counts.get(w, 0) + 1
        return Fraction(1 << m, n) * sum(c * c for c in counts.values()) - n

    @staticmethod
    def cusum(eps: str, mode: int) -> tuple[int, mpf]:
        """Z = max |S_k| and NIST's normal-series p-value (section 2.13.4 step 4)."""
        xs = [2 * x - 1 for x in _bits(eps)]
        if mode:
            xs.reverse()
        s = z = 0
        for x in xs:
            s += x
            z = max(z, abs(s))
        n = len(xs)
        phi = mpmath.ncdf
        sq = mpmath.sqrt(n)
        total = mpf(1)
        # The summation bounds use truncation toward zero (as C integer division), which is what
        # reproduces the printed p-values; floor gives 0.4115847 for section 2.13.4 (finding F-5).
        hi = math.trunc(Fraction(Fraction(n, z) - 1, 4))
        for k in range(math.trunc(Fraction(Fraction(-n, z) + 1, 4)), hi + 1):
            total -= phi((4 * k + 1) * z / sq) - phi((4 * k - 1) * z / sq)
        for k in range(math.trunc(Fraction(Fraction(-n, z) - 3, 4)), hi + 1):
            total += phi((4 * k + 3) * z / sq) - phi((4 * k + 1) * z / sq)
        return z, total


def to_mp(value: mpf | Fraction | int) -> mpf:
    """Return a Fraction, int or mpf as an mpf at the working precision."""
    return mpf(value.numerator) / value.denominator if isinstance(value, Fraction) else mpf(value)


#: Printed values the reference path reproduces only to a stated wider tolerance (finding F-5:
#: section 2.13.4 prints 0.4116588; NIST's formula with truncated bounds gives 0.41165862).
NIST_WIDER = {("2.13.4", "0.4116588"): Fraction(2, 10**7)}


def _matches(value: mpf | Fraction | int, printed: str, section: str = "") -> bool:
    """Agree with the printed decimal within half a unit of its last digit (or NIST_WIDER)."""
    digits = len(printed.split(".")[1]) if "." in printed else 0
    tol = NIST_WIDER.get((section, printed), Fraction(1, 2 * 10**digits))
    return bool(abs(to_mp(value) - mpf(printed)) <= to_mp(tol))


def nist_lines() -> tuple[list[str], list[str]]:  # noqa: PLR0915
    """Recompute every worked example: raw counts exactly, printed values via the reference path."""
    lines = [f"BATTERY-NIST source {NIST_URL} sha256 {NIST_SHA256} retrieved {NIST_RETRIEVED}"]
    found = []
    with mp.workprec(REF_BITS):
        for ex in NIST_EXAMPLES:
            tag = f"BATTERY-NIST {ex.section} {ex.test}"
            got: list[mpf | Fraction | int] = []
            exact = ""
            if ex.test == "monobit":
                s, s_obs, p = NistRef.monobit(ex.eps)
                counts: tuple[int, ...] = (s,)
                got = [s_obs, p]
                ones = ex.eps.count("1")
                n = len(ex.eps)
                pr = binomial_ref(n, ones, "right")
                pl = binomial_ref(n, ones, "left")
                exact = f"exact null: pR = {pr} pL = {pl}"
            elif ex.test == "block":
                block_ones, chi2, p = NistRef.block(ex.eps, ex.params[0])
                counts = tuple(block_ones) if ex.counts else ()
                got = [chi2, p]
                parity = "odd: below the gate" if len(block_ones) % 2 else "even"
                exact = f"nu = {len(block_ones)} ({parity})"
            elif ex.test == "rank":
                rm_, rq_ = ex.params
                ranks, chi2, p = NistRef.rank(ex.eps, rm_, rq_, NIST_RANK)
                counts = tuple(ranks)
                got = [chi2, p]
                _, chi2x, px = NistRef.rank(ex.eps, rm_, rq_, rank_classes(rm_, rq_))
                exact = (
                    f"exact 3x3 classes {[str(c) for c in rank_classes(*ex.params)]}: chi2 = "
                    f"{mpmath.nstr(mpf(chi2x.numerator) / chi2x.denominator, 7)} p = "
                    f"{mpmath.nstr(px, 7)} (different formula)"
                )
            elif ex.test == "lc":
                lc, mu, t = NistRef.lc(ex.eps, ex.params[0])
                counts = (lc,)
                got = [mu, t]
            elif ex.test == "serial":
                m = ex.params[0]
                psis = [NistRef.psi2(ex.eps, m - i) for i in range(3)]
                d1 = psis[0] - psis[1]
                d2 = psis[0] - 2 * psis[1] + psis[2]
                p1 = mpmath.gammainc(
                    mpf(1 << (m - 2)),
                    mpf(d1.numerator) / d1.denominator / 2,
                    mpmath.inf,
                    regularized=True,
                )
                p2 = mpmath.gammainc(
                    mpf(1 << (m - 3)),
                    mpf(d2.numerator) / d2.denominator / 2,
                    mpmath.inf,
                    regularized=True,
                )
                counts = ()
                got = [*psis, p1, p2]
                for printed, val in zip(NIST_SERIAL_STEP5, (p1, p2), strict=True):
                    if _matches(val, printed):
                        found.append(f"{tag}: step-5 printed {printed} unexpectedly matches")
                exact = f"step (5) prints {NIST_SERIAL_STEP5}, inconsistent (finding F-4)"
            else:
                z, p = NistRef.cusum(ex.eps, ex.params[0])
                counts = (z,)
                n = len(ex.eps)
                got = [mpf(z) / mpmath.sqrt(n), p] if len(ex.printed) == 2 else [p]
                exact = f"exact null P(max|S_k| >= {z}) = {single_walk_max_tail(n, z)}"
            if ex.counts and counts != ex.counts:
                found.append(f"{tag}: raw counts {counts} != printed {ex.counts}")
            for printed, val in zip(ex.printed, got, strict=True):
                if not _matches(val, printed, ex.section):
                    found.append(
                        f"{tag}: reference {mpmath.nstr(to_mp(val), 12)} != printed {printed}"
                    )
            lines.append(f"{tag}: counts {counts or '-'}; printed {', '.join(ex.printed)}; {exact}")
    return lines, found


# --- Sizes, parameters, validity and the cost model -----------------------------------------------

#: Progressive sizes in bytes (ADR-0017 E1): 2^20 .. 2^34 in CI, .. 2^40 for a release.
SIZE_EXPS = tuple(range(20, 41))
CI_SIZE_EXPS = tuple(range(20, 35))
#: Caps of ADR-0017 (Evidence: the run-time budget).
LC_SIZE_CAP_EXP = 30  # linear complexity reads at most 2^30 bytes
BIRTHDAY_SORT_CAP = 1 << 24  # values per birthday-spacing sort
MEMORY_CAP = 1 << 30  # bytes
CI_MINUTES = 300


@dataclass(frozen=True)
class Params:
    """The parameters of one family at one size, and what it consumes."""

    family: str
    size_exp: int
    values: dict[str, int]
    bytes_read: int
    nu: int | None
    min_expected: Fraction | None


def size_params(family: str, size_exp: int) -> Params:  # noqa: PLR0911
    """Apply the size-to-parameter rule of a family (raw-word input form)."""
    size = 1 << size_exp
    bits = size * 8
    words = size // 8
    if family == "monobit":
        return Params(family, size_exp, {"n": bits}, size, None, None)
    if family == "block":
        nb = BLOCK_COUNT
        return Params(family, size_exp, {"N": nb, "M": bits // nb}, size, nb, None)
    if family.startswith("serial"):
        m = int(family[6:])
        return Params(
            family, size_exp, {"m": m, "n": bits}, size, 1 << (m - 1), Fraction(bits, 1 << m)
        )
    if family == "gap":
        p, t = GAP_P, GAP_T
        gaps = words * p.numerator // p.denominator
        probs = gap_probs(p, t)
        return Params(family, size_exp, {"t": t, "gaps": gaps}, size, t, min(probs) * gaps)
    if family == "birthday":
        lam_run = BIRTHDAY_LAMBDA_RUN
        e = max(BIRTHDAY_E[0], min(BIRTHDAY_E[1], size_exp - 3 - 10))
        runs = words >> e
        d = 3 * e - 4
        return Params(
            family,
            size_exp,
            {"n": 1 << e, "d": d, "runs": runs, "lambda_run": lam_run},
            runs << (e + 3),
            None,
            None,
        )
    if family == "collision":
        n, k, cap = COLLISION_N, COLLISION_K, COLLISION_RUNS_CAP
        runs = min(words // n, cap)
        return Params(family, size_exp, {"n": n, "k": k, "runs": runs}, runs * n * 8, None, None)
    if family.startswith("rank"):
        dim = int(family[4:])
        mats = bits // (dim * dim)
        p_low = rank_classes(dim, dim)[2]
        return Params(family, size_exp, {"L": dim, "K": dim, "N": mats}, size, 2, p_low * mats)
    if family == "lc":
        m = LC_BLOCK
        read = min(size, 1 << LC_SIZE_CAP_EXP)
        blocks = read * 8 // m
        probs = lc_class_probs(m)
        return Params(family, size_exp, {"M": m, "N": blocks}, read, 6, min(probs) * blocks)
    if family == "walk":
        ell = WALK_LENGTH
        walks = bits // ell
        h, mx = walk_marginals_cached(ell)
        cells_h = merge_cells(list(h.values()), walks)
        cells_m = merge_cells(list(mx.values()), walks)
        return Params(
            family,
            size_exp,
            {"l": ell, "walks": walks, "cells_H": len(cells_h), "cells_M": len(cells_m)},
            size,
            len(cells_h) - 1,
            min(*cells_h, *cells_m) * walks,
        )
    raise ValueError(family)


_WALK_CACHE: dict[int, tuple[dict[int, Fraction], dict[int, Fraction]]] = {}


def walk_marginals_cached(length: int) -> tuple[dict[int, Fraction], dict[int, Fraction]]:
    """:func:`walk_marginals` with a cache (length 1024 costs a few seconds)."""
    if length not in _WALK_CACHE:
        _WALK_CACHE[length] = walk_marginals(length)
    return _WALK_CACHE[length]


FAMILIES = (
    "monobit",
    "block",
    "serial3",
    "serial8",
    "serial16",
    "gap",
    "birthday",
    "collision",
    "rank32",
    "rank64",
    "lc",
    "walk",
)


def statistics(family: str) -> int:
    """Return the number of judged statistics of a family (each judged on both sides)."""
    return {"serial3": 2, "serial8": 2, "serial16": 2, "walk": 2}.get(family, 1)


def validity_failures(p: Params) -> list[str]:
    """Check the validity conditions of ADR-0017 (Validation) at one size."""
    out = []
    tag = f"{p.family} at 2^{p.size_exp} bytes"
    if p.nu is not None and (p.nu % 2 or p.nu > NU_CAP):
        out.append(f"{tag}: nu = {p.nu} odd or above the cap")
    if p.min_expected is not None and p.min_expected < 5:
        out.append(f"{tag}: smallest expected cell count {float(p.min_expected):.3g} < 5")
    v = p.values
    if p.family == "birthday":
        lam_total = v["runs"] * v["lambda_run"]
        if v["n"] > BIRTHDAY_SORT_CAP or v["d"] > 64 or lam_total > 1 << 20:
            out.append(f"{tag}: birthday parameters outside the caps")
        if Fraction(v["n"] ** 3, 4 << v["d"]) != v["lambda_run"]:
            out.append(f"{tag}: lambda per run != n^3 / (4 2^d)")
    if p.family == "collision" and v["runs"] < 1:
        out.append(f"{tag}: no collision sub-run fits")
    if p.family == "monobit" and v["n"] < 100:
        out.append(f"{tag}: n < 100")
    if p.family == "block" and v["M"] < 20:
        out.append(f"{tag}: block length below 20")
    return out


def cost(p: Params) -> tuple[int, int]:
    """Cost model of ADR-0017 (Evidence): (word operations, peak memory in bytes)."""
    words = p.bytes_read // 8
    v = p.values
    if p.family == "lc":
        return words * v["M"] // 64 * 64, v["M"] // 4
    if p.family == "birthday":
        e = v["n"].bit_length() - 1
        return v["runs"] * v["n"] * e, 16 * v["n"]
    if p.family == "collision":
        return v["runs"] * v["n"], v["k"] // 8
    if p.family.startswith("serial"):
        return words * 64, 8 << v["m"]
    if p.family.startswith("rank"):
        return v["N"] * v["L"] * v["L"] // 64 * v["L"], v["L"] * v["L"] // 8
    return words * 4, 1 << 12


def size_lines() -> tuple[list[str], list[str]]:
    """Every family at every size: parameters, validity, cost; and the judgement counts."""
    lines, found = [], []
    for fam in FAMILIES:
        for e in SIZE_EXPS:
            p = size_params(fam, e)
            found += validity_failures(p)
            ops, mem = cost(p)
            if mem > MEMORY_CAP:
                found.append(f"{fam} at 2^{e}: memory {mem} above the cap")
            if e in (20, 34, 40):
                lines.append(
                    f"BATTERY-SIZE {fam} 2^{e} B: {p.values} read {p.bytes_read} B nu {p.nu} "
                    f"min expected {float(p.min_expected) if p.min_expected else '-'} "
                    f"ops {ops:.3e} memory {mem}"
                )
    lines.append(
        f"BATTERY-JUDGEMENTS per size {judgements_per_size()}; CI K = "
        f"{judgements(CI_SIZE_EXPS)}; release K = {judgements(SIZE_EXPS)}"
    )
    return lines, found


def judgements_per_size() -> int:
    """Judgements at one size for the raw-word input form: statistics x 2 sides."""
    return sum(2 * statistics(f) for f in FAMILIES)


def judgements(size_exps: Sequence[int], forms: int = 1) -> int:
    """K of ADR-0017 D1 over the given sizes and input forms."""
    return judgements_per_size() * len(size_exps) * forms


# --- Seeds, follow-up keys and calibration --------------------------------------------------------


def _seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")


#: Key::from_seed(seed, i): run keys, calibration keys and follow-up keys use distinct seeds.
RUN_SEED = _seed("ferro-fidelity battery run")
CAL_SEED = _seed("ferro-fidelity battery calibration")
FOLLOWUP_SEED = _seed("ferro-fidelity battery follow-up")
#: Calibration: R keys, one run per key at CAL_SIZE_EXP; the acceptance quantile level.
CAL_KEYS = 128
CAL_SIZE_EXP = 24
CAL_LEVEL = Fraction(1, 1000)
#: Input forms of a release run (ADR-0017 G1): raw words, f64, DD, below(s), normals.
FORMS = 5


def binomial_quantile(r: int, p: Fraction, level: Fraction) -> int:
    """Smallest q with P(Binomial(r, p) <= q) >= 1 - level (exact)."""
    acc = Fraction(0)
    for q in range(r + 1):
        acc += math.comb(r, q) * p**q * (1 - p) ** (r - q)
        if acc >= 1 - level:
            return q
    return r


def calibration() -> tuple[int, Fraction, int]:
    """K_c, the per-key window probability min(1, K_c 10^-4) and the acceptance quantile."""
    k_c = judgements(tuple(range(20, CAL_SIZE_EXP + 1)))
    p = min(Fraction(1), k_c * Fraction(1, 10**4))
    return k_c, p, binomial_quantile(CAL_KEYS, p, CAL_LEVEL)


def key_failures() -> list[str]:
    """Disjoint seeds, hence distinct keys (from_seed is injective): checked on every index used."""
    found = []
    if len({RUN_SEED, CAL_SEED, FOLLOWUP_SEED}) != 3:
        found.append("battery seeds not distinct")
    k_release = judgements(SIZE_EXPS, FORMS)
    keys = [rm.key_from_seed(CAL_SEED, i) for i in range(CAL_KEYS)]
    keys += [rm.key_from_seed(FOLLOWUP_SEED, i) for i in range(k_release)]
    keys += [rm.key_from_seed(RUN_SEED, i) for i in range(16)]
    if len(set(keys)) != len(keys):
        found.append("battery keys collide")
    return found


# --- Canaries -------------------------------------------------------------------------------------


def pack_lsb(values: Iterator[int], width: int) -> Iterator[int]:
    """Pack w-bit outputs LSB first into a bit stream, read back as u64 words (ADR-0017)."""
    acc = 0
    have = 0
    mask = (1 << width) - 1
    for v in values:
        acc |= (v & mask) << have
        have += width
        while have >= 64:
            yield acc & rm.MASK64
            acc >>= 64
            have -= 64


def philox_words(rounds: int, key: tuple[int, int] = (0, 0)) -> Iterator[int]:
    """Philox4x64-R on counters 0, 1, 2, ... (NumPy's first block is at counter + 1; irrelevant)."""
    for c in itertools.count():
        yield from rm.philox4x64([c & rm.MASK64, c >> 64, 0, 0], key, rounds)


def counter_words() -> Iterator[int]:
    """Return a plain 64-bit counter."""
    return itertools.count()


#: 32-bit LCG x <- 69069 x + 1 mod 2^32 (multiplier from Knuth 1997, section 3.3.4, Table 1);
#: its low 16 bits are packed.
LCG_A, LCG_C = 69069, 1


def lcg_low_words(seed: int = 1) -> Iterator[int]:
    """Return the low 16 bits of the 32-bit LCG, packed."""

    def gen() -> Iterator[int]:
        x = seed
        while True:
            x = (LCG_A * x + LCG_C) & 0xFFFFFFFF
            yield x

    return pack_lsb(gen(), 16)


def randu_words(seed: int = 1) -> Iterator[int]:
    """RANDU, x <- 65539 x mod 2^31 (Knuth 1997, section 3.3.4), 31-bit outputs packed."""

    def gen() -> Iterator[int]:
        x = seed
        while True:
            x = (65539 * x) & 0x7FFFFFFF
            yield x

    return pack_lsb(gen(), 31)


SHORT_PERIOD_WORDS = 1 << 12


def short_period_words() -> Iterator[int]:
    """Philox4x64-10's first 2^12 words, repeated."""
    first = list(itertools.islice(philox_words(10), SHORT_PERIOD_WORDS))
    return itertools.cycle(first)


CANARIES: dict[str, Callable[[], Iterator[int]]] = {
    "philox-1": lambda: philox_words(1),
    "philox-2": lambda: philox_words(2),
    "philox-3": lambda: philox_words(3),
    "philox-4": lambda: philox_words(4),
    "counter": counter_words,
    "lcg32-low16": lcg_low_words,
    "randu": randu_words,
    "short-period": short_period_words,
    "philox-10": lambda: philox_words(10),  # control: must not fail
}


def probe(words: Sequence[int]) -> dict[str, mpf]:
    """Return the right-tail p-values of the cheap families on a word list (Python probe)."""
    bits_n = 64 * len(words)
    ones = sum(w.bit_count() for w in words)
    out = {}
    with mp.workprec(REF_BITS):
        zn = (2 * ones - bits_n) / mpmath.sqrt(bits_n)
        out["monobit"] = mpmath.erfc(abs(zn) / mpmath.sqrt(2)) / 2
        bitstr = "".join(format(w, "064b")[::-1] for w in words)
        for m in (3, 8):
            mask = (1 << m) - 1
            counts = [0] * (1 << m)
            v = int(bitstr[: m - 1][::-1] or "0", 2)
            ext = bitstr + bitstr[: m - 1]
            v = 0
            for i, ch in enumerate(ext):
                v = ((v << 1) | (ch == "1")) & mask
                if i >= m - 1:
                    counts[v] += 1
            psi = [Fraction(0)] * 2
            for d in range(2):
                mm = m - d
                c2 = [0] * (1 << mm)
                for pat, c in enumerate(counts):
                    c2[pat >> d] += c
                psi[d] = Fraction(1 << mm, bits_n) * sum(c * c for c in c2) - bits_n
            out[f"serial{m}"] = chi2_ref(1 << (m - 1), psi[0] - psi[1], "right")
        ranks = [0, 0, 0]
        for k in range(len(words) // 16):
            rows = []
            for i in range(32):
                rows.append((words[16 * k + i // 2] >> (32 * (i % 2))) & 0xFFFFFFFF)
            r = gf2_rank(rows)
            ranks[0 if r == 32 else 1 if r == 31 else 2] += 1
        n = sum(ranks)
        probs = rank_classes(32, 32)
        chi2 = sum(
            ((Fraction(f) - p * n) ** 2 / (p * n) for f, p in zip(ranks, probs, strict=True)),
            Fraction(0),
        )
        out["rank32"] = chi2_ref(2, chi2, "right")
    return out


def canary_lines(size_exp: int) -> tuple[list[str], list[str]]:
    """Run the probe at 2^size_exp bytes on every canary; report the families that fail."""
    lines, found = [], []
    threshold = mpf(10) ** -10
    for name, make in CANARIES.items():
        words = list(itertools.islice(make(), (1 << size_exp) // 8))
        ps = probe(words)
        failing = [f for f, p in ps.items() if p < threshold]
        lines.append(
            f"BATTERY-CANARY {name} at 2^{size_exp} B: "
            + ", ".join(f"{f} {mpmath.nstr(p, 3)}" for f, p in ps.items())
            + f" -> {'fails ' + ', '.join(failing) if failing else 'not caught by the probe'}"
        )
        if name == "philox-10" and failing:
            found.append(f"control philox-10 fails {failing} at 2^{size_exp}")
    return lines, found
