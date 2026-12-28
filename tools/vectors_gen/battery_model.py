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
from dataclasses import dataclass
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


def first_gap_exhaustive(d: int, a: int, t: int) -> list[Fraction]:
    """Enumerate all d^t strings: P(first a-symbol after exactly r others), r < t, and P(none).

    The last cell, no visit among the first t symbols, is the gap test's tail cell r >= t.
    """
    counts = [0] * (t + 1)
    for s in itertools.product(range(d), repeat=t):
        r = next((i for i, x in enumerate(s) if x < a), t)
        counts[r] += 1
    return [Fraction(c, d**t) for c in counts]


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
        one = collision_exhaustive(n, k)
        brute = {0: Fraction(1)}
        for r in range(1, max(CONV_POWERS) + 1):
            brute = convolve(brute, one)
            if r in CONV_POWERS and convolve_power(collision_pmf(n, k), r) != brute:
                found.append(f"collision n={n} k={k}: sum of {r} sub-runs wrong")
    for rows, cols in SMALL_RANK:
        formula = [gf2_rank_prob(rows, cols, r) for r in range(min(rows, cols) + 1)]
        if formula != gf2_rank_exhaustive(rows, cols):
            found.append(f"rank {rows}x{cols}: product formula != enumeration")
    for n in SMALL_LC:
        counts = lc_exhaustive(n)
        if [lc_count(n, lc) for lc in range(n + 1)] != counts:
            found.append(f"linear complexity n={n}: Rueppel != Berlekamp-Massey enumeration")
        classes = [Fraction(0)] * (len(LC_BOUNDS) + 1)
        for lc, c in enumerate(counts):
            classes[lc_class(n, lc)] += Fraction(c, 1 << n)
        if lc_class_probs(n) != classes:
            found.append(f"linear complexity n={n}: class probabilities != enumeration")
    for d, a, n in SMALL_GAP:
        if gap_probs(Fraction(a, d), n) != first_gap_exhaustive(d, a, n):
            found.append(f"gap d={d} a={a} t={n}: gap_probs != enumeration (with the tail cell)")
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
#: Sub-run counts at which convolve_power is checked against repeated convolution.
CONV_POWERS = (2, 3, 4, 8, 37)

# --- Tails: the B1 log-space construction modelled at REF_BITS bits -------------------------------


#: Kinds of error term in the stated bound on ln p (Tail.parts): one per registered operation bound
#: ("sub" is the subtraction of ln t_max from each term, "sum" the additions of the final sum; both
#: are REAL-DD-ADD-REL-ERR), and the truncation and dropped-mass bounds.
KINDS = ("ln", "exp", "add", "sub", "mul", "lngamma", "sum", "remainder", "dropped")
#: Second-order allowance: the first-order bound is multiplied by 1 + 2^-40, plus 2^-200.
SLACK_REL_EXP, SLACK_ABS_EXP = 40, 200


@dataclass
class Tail:
    """The result of one B1 tail: ln p, the terms summed and the stated error bound.

    parts holds each kind's contribution to the bound on ln p, in units of u^2 (KINDS); err is
    their sum times 1 + 2^-40, plus 2^-200 (in u^2 units). remainder and dropped are the
    truncation and dropped-mass bounds relative to the sum (also parts["remainder"] and
    parts["dropped"]).
    """

    ln_p: mpf
    terms: int
    remainder: mpf
    dropped: mpf
    err: mpf
    dropped_terms: int = 0
    parts: dict[str, mpf] | None = None


def _zero() -> dict[str, mpf]:
    return {}


def _plus(*es: dict[str, mpf]) -> dict[str, mpf]:
    out: dict[str, mpf] = {}
    for e in es:
        for k, v in e.items():
            out[k] = out.get(k, mpf(0)) + v
    return out


def _scale(e: dict[str, mpf], c: mpf | int) -> dict[str, mpf]:
    return {k: c * v for k, v in e.items()}


@dataclass
class Val:
    """A computed value and the bound on its absolute error, split by kind (KINDS)."""

    v: mpf
    e: dict[str, mpf]


def _hash_sign(seed: int, i: int) -> int:
    return 1 if hashlib.sha256(f"{seed}:{i}".encode()).digest()[0] & 1 else -1


#: Perturbation patterns of the M2 check: every result moved by its full registered bound.
PATTERNS = ("plus", "minus", "alternate", "hash0", "hash1")


class Ops:
    """The arithmetic of the B1 model at REF_BITS bits, with the error bound carried along.

    Each operation returns a :class:`Val` whose error grows by that operation's registered bound,
    under the operation's kind: ln, exp, add and integer multiplication relative to their result
    (REAL-DD-LN/EXP/ADD/MUL-REL-ERR), ln Gamma absolute over max(1, |ln Gamma|)
    (SPECIAL-DD-LNGAMMA-ERR). With a pattern, each result is also moved by its full bound, with
    sign +, -, alternating or seeded; with only, just the operations of that kind are moved (the
    per-operation check). Without a pattern the arithmetic is exact at REF_BITS bits.
    """

    def __init__(self, pattern: str | None = None, only: str | None = None) -> None:
        """Create the exact arithmetic, or the one perturbed by a pattern of PATTERNS."""
        self.pattern = pattern
        self.only = only
        self.count = 0

    def delta(self, bound: float, kind: str) -> mpf:
        """Return the signed relative perturbation of one operation (0 when exact)."""
        if self.pattern is None or (self.only is not None and kind != self.only):
            return mpf(0)
        self.count += 1
        if self.pattern == "plus":
            s = 1
        elif self.pattern == "minus":
            s = -1
        elif self.pattern == "alternate":
            s = 1 if self.count % 2 else -1
        else:
            s = _hash_sign(int(self.pattern[4:]), self.count)
        return s * bound * u2()

    @staticmethod
    def exact(x: Fraction | int) -> Val:
        """Return an exact input (an integer or the dyadic statistic)."""
        return Val(to_mp(Fraction(x)), _zero())

    def ln(self, x: Fraction | int) -> Val:
        """Ln of an exact positive argument inside REAL-DD-LN-REL-ERR's domain."""
        v = _ln(x)
        return Val(v * (1 + self.delta(DD_LN, "ln")), {"ln": abs(v) * DD_LN * u2()})

    def add(self, x: Val, y: Val, sign: int = 1) -> Val:
        """Return x + sign y."""
        v = (x.v + sign * y.v) * (1 + self.delta(DD_ADD, "add"))
        return Val(v, _plus(x.e, y.e, {"add": abs(v) * DD_ADD * u2()}))

    def mul(self, k: int, x: Val) -> Val:
        """Return k x for an exact integer k."""
        v = k * x.v * (1 + self.delta(DD_MUL, "mul"))
        return Val(v, _plus(_scale(x.e, abs(k)), {"mul": abs(v) * DD_MUL * u2()}))

    def lngamma(self, k: int) -> Val:
        """Ln Gamma(k), k a positive integer inside SPECIAL-DD-LNGAMMA-ERR's domain."""
        if k > mpf(2) ** LNGAMMA_CAP:
            raise ValueError("ln Gamma argument above its registered domain")
        v = mpmath.loggamma(k)
        # SPECIAL-DD-LNGAMMA-ERR's registered form; here k = j + 1 > 4097, so |ln Gamma(k)| > 1
        # and the max(1, .) never binds (kept so the term reads as the row states it).
        b = DD_LNGAMMA * max(mpf(1), abs(v)) * u2()
        # The perturbation is formed independently of the bound term b, from the registered
        # form of SPECIAL-DD-LNGAMMA-ERR (error over max(1, |ln Gamma|)).
        moved = v + self.delta(DD_LNGAMMA, "lngamma") * max(mpf(1), abs(v))
        return Val(moved, {"lngamma": b})

    def ln_factorial(self, k: int) -> Val:
        """Ln k!: the ln recurrence up to LNFACT_RECURRENCE_LIMIT, ln Gamma(k + 1) above it."""
        if k > LNFACT_RECURRENCE_LIMIT:
            return self.lngamma(k + 1)
        acc = Val(mpf(0), _zero())
        for j in range(2, k + 1):
            acc = self.add(acc, self.ln(j))
        return acc


def _ln(x: Fraction | int | mpf) -> mpf:
    """Ln at the working precision, refusing arguments outside the registered ln domain."""
    q = Fraction(x) if isinstance(x, Fraction | int) else None
    v = to_mp(q) if q is not None else mpf(x)
    if v <= 0:
        raise ValueError("ln of a non-positive value")
    _m, e = mpmath.frexp(v)
    near_one = abs(q - 1) < LN_NEAR_ONE if q is not None else abs(v - 1) < mpf(2) ** -60
    if (q != 1 if q is not None else v != 1) and (abs(e) > LN_EXP_CAP or near_one):
        raise ValueError(f"ln argument {mpmath.nstr(v, 8)} outside REAL-DD-LN-REL-ERR's domain")
    return mpmath.log(v)


def ln_factorial(k: int) -> mpf:
    """Ln k! in exact arithmetic (the reference side of :meth:`Ops.ln_factorial`)."""
    return Ops().ln_factorial(k).v


def _stop(cur: mpf, ln_max: mpf, ln_s: mpf, r: mpf) -> bool:
    """Test the stop rule in log space: ln t_j + ln(r / (1 - r)) <= -110 ln 2 + ln S.

    It needs r < 1. ln(1 - r) is taken as -r when r < 2^-60 (its error r^2/2 is below 2^-121),
    so every ln argument stays in REAL-DD-LN-REL-ERR's domain; the comparison has slack 2^-10 in
    ln, absorbing the test's own rounding (the stop point only moves the remainder bound, which
    is computed and counted).
    """
    if r >= 1 or r <= 0:
        return bool(r <= 0)
    ln_1mr = -r if r < mpf(2) ** -60 else mpmath.log(1 - r)
    lhs = cur - ln_max + mpmath.log(r) - ln_1mr
    return bool(lhs <= -STOP_EXP * mpmath.log(2) + ln_s - mpf(2) ** -10)


def _sum_logspace(
    ops: Ops,
    first: Val,
    step: Callable[[int, Val], Val],
    count: int | None,
    ratio: Callable[[int], mpf],
) -> Tail:
    """Sum t_0, t_1, ... from ln t_0 and a step ln t_{j+1} = step(j, ln t_j) (ADR-0017 B1).

    count is the number of terms of a finite sum, or None for a series. The sum stops at the
    first j with t_j r_j / (1 - r_j) <= 2^-110 of the partial sum, where r_j = t_{j+1}/t_j < 1.
    That remainder bound needs r_i non-increasing for every i >= j; every B1 tail has that
    property by construction (finding F-1), and nothing here tests it. Pass 1 forms the ln t_j
    and decides the stop; pass 2 sums exp(ln t_j - ln t_max) over the terms within e^-77 of the
    largest (the others are dropped, their number times e^-77 bounding their mass) and returns
    ln t_max + ln S, clamped to <= 0.
    """
    lns = [first]
    ln_max = first.v
    ln_s = mpf(0)  # running ln of the partial sum in units of exp(ln_max), for the stop test
    remainder = mpf(0)
    j = 0
    while count is None or len(lns) < count:
        if len(lns) > TERM_CAP:
            raise ValueError("term cap exceeded")
        r = ratio(j)
        if _stop(lns[-1].v, ln_max, ln_s, r):
            remainder = 2 * mpmath.exp(lns[-1].v - ln_max + mpmath.log(r) - mpmath.log1p(-r) - ln_s)
            break
        nxt = step(j, lns[-1])
        lns.append(nxt)
        j += 1
        if nxt.v > ln_max:
            ln_s = mpmath.log(mpmath.exp(ln_s + ln_max - nxt.v) + 1)
            ln_max = nxt.v
        else:
            ln_s = mpmath.log(mpmath.exp(ln_s) + mpmath.exp(nxt.v - ln_max))
    top = max(lns, key=lambda x: x.v)
    kept: list[tuple[mpf, Val, mpf]] = []
    for x in lns:
        # The subtraction of ln t_max: its error relative to |d| <= 77 (the errors of ln t_max
        # itself cancel when it is added back; only the rounding of each step remains).
        dv = (x.v - top.v) * (1 + ops.delta(DD_ADD, "sub"))
        if dv < -EXP_SPAN:
            continue
        if not EXP_DOMAIN[0] <= dv <= EXP_DOMAIN[1]:
            raise ValueError("exp argument outside REAL-DD-EXP-REL-ERR's domain")
        kept.append((mpmath.exp(dv) * (1 + ops.delta(DD_EXP, "exp")), x, abs(dv)))
    s = kept[0][0]
    for t, _, _ in kept[1:]:
        s = (s + t) * (1 + ops.delta(DD_ADD, "sum"))
    dropped_terms = len(lns) - len(kept)
    dropped = dropped_terms * mpmath.exp(-EXP_SPAN) / s
    # ln S - ln S_exact <= sum_j w_j |eps_j| (to first order) with w_j = t_j / S: each term's
    # ln error, its subtraction's rounding and its exp; then the J - 1 additions of the sum.
    rel: dict[str, mpf] = {}
    for t, x, dabs in kept:
        w = t / s
        rel = _plus(
            rel, _scale(x.e, w), {"sub": w * dabs * DD_ADD * u2(), "exp": w * DD_EXP * u2()}
        )
    rel = _plus(rel, {"sum": max(len(kept) - 1, 0) * DD_ADD * u2()})
    t_minus_1 = s - 1
    if t_minus_1 < mpf(2) ** -60:
        ln_s = Val(t_minus_1 - t_minus_1**2 / 2, _plus(rel, {"add": 2 * DD_ADD * u2() * t_minus_1}))
    else:
        v = mpmath.log(s) * (1 + ops.delta(DD_LN, "ln"))
        ln_s = Val(v, _plus(rel, {"ln": abs(v) * DD_LN * u2()}))
    out_v = (top.v + ln_s.v) * (1 + ops.delta(DD_ADD, "add"))
    parts = _plus(ln_s.e, {"add": abs(out_v) * DD_ADD * u2()})
    parts = {k: v / u2() for k, v in parts.items()}
    parts["remainder"] = remainder / u2()
    parts["dropped"] = dropped / u2()
    err = (
        mpmath.fsum(parts.values()) * (1 + mpf(2) ** -SLACK_REL_EXP)
        + mpf(2) ** -SLACK_ABS_EXP / u2()
    )
    return Tail(min(out_v, mpf(0)), len(lns), remainder, dropped, err, dropped_terms, parts)


def chi2_right(nu: int, x: Fraction, ops: Ops | None = None) -> Tail:
    """Q(nu, x) = e^(-x/2) sum_{j<nu/2} (x/2)^j / j!, even nu (a finite sum)."""
    ops = ops or Ops()
    _check_chi2(nu, x)
    a = x / 2
    if a == 0:
        return Tail(mpf(0), 1, mpf(0), mpf(0), mpf(0), 0, {})
    ln_a = ops.ln(a)
    av = to_mp(a)
    return _sum_logspace(
        ops,
        Val(-av, _zero()),
        lambda j, t: ops.add(ops.add(t, ln_a), ops.ln(j + 1), -1),
        nu // 2,
        lambda j: av / (j + 1),
    )


def chi2_left(nu: int, x: Fraction, ops: Ops | None = None) -> Tail:
    """P(nu, x) = e^(-x/2) sum_{j>=0} (x/2)^(nu/2+j) / (nu/2 + j)!, even nu (a series)."""
    ops = ops or Ops()
    _check_chi2(nu, x)
    a = x / 2
    if a == 0:
        raise ValueError("chi^2 left tail at x = 0 is 0: reported as below e^-600 (open point F-3)")
    ln_a = ops.ln(a)
    h = nu // 2
    av = to_mp(a)
    first = ops.add(ops.add(Val(-av, _zero()), ops.mul(h, ln_a)), ops.ln_factorial(h), -1)
    return _sum_logspace(
        ops,
        first,
        lambda j, t: ops.add(ops.add(t, ln_a), ops.ln(h + j + 1), -1),
        None,
        lambda j: av / (h + j + 1),
    )


def _check_chi2(nu: int, x: Fraction) -> None:
    if nu % 2 or nu <= 0 or nu > NU_CAP:
        raise ValueError(f"nu = {nu}: odd, non-positive or above the cap")
    if x < 0 or x > CHI2_X_CAP:
        raise ValueError("chi^2 statistic outside [0, cap]")


def _poisson_first(ops: Ops, lam: Fraction, k: int) -> tuple[Val, mpf]:
    ln_l = ops.ln(lam)
    first = ops.add(ops.add(Val(-to_mp(lam), _zero()), ops.mul(k, ln_l)), ops.ln_factorial(k), -1)
    return first, to_mp(lam)


def poisson_left(lam: Fraction, k: int, ops: Ops | None = None) -> Tail:
    """P(X <= k) = sum_{j<=k} e^-lam lam^j / j!, summed from j = k downwards (a finite sum)."""
    ops = ops or Ops()
    first, lv = _poisson_first(ops, lam, k)
    ln_l = ops.ln(lam)
    return _sum_logspace(
        ops,
        first,
        lambda j, t: ops.add(ops.add(t, ops.ln(k - j)), ln_l, -1),
        k + 1,
        lambda j: (k - j) / lv,
    )


def poisson_right(lam: Fraction, k: int, ops: Ops | None = None) -> Tail:
    """P(X >= k) = sum_{j>=k} e^-lam lam^j / j! (a series)."""
    ops = ops or Ops()
    first, lv = _poisson_first(ops, lam, k)
    ln_l = ops.ln(lam)
    return _sum_logspace(
        ops,
        first,
        lambda j, t: ops.add(ops.add(t, ln_l), ops.ln(k + j + 1), -1),
        None,
        lambda j: lv / (k + j + 1),
    )


def binomial_right(n: int, k: int, ops: Ops | None = None) -> Tail:
    """P(X >= k) for X ~ Binomial(n, 1/2), summed from j = k upwards (finite, may stop early)."""
    ops = ops or Ops()
    first = ops.add(
        ops.add(ops.add(ops.ln_factorial(n), ops.ln_factorial(k), -1), ops.ln_factorial(n - k), -1),
        ops.mul(n, ops.ln(2)),
        -1,
    )
    return _sum_logspace(
        ops,
        first,
        lambda j, t: ops.add(ops.add(t, ops.ln(n - k - j)), ops.ln(k + j + 1), -1),
        n - k + 1,
        lambda j: mpf(n - k - j) / (k + j + 1),
    )


def binomial_left(n: int, k: int, ops: Ops | None = None) -> Tail:
    """P(X <= k) for X ~ Binomial(n, 1/2), by symmetry P(X >= n - k)."""
    return binomial_right(n, n - k, ops)


def ln_p_bound(t: Tail, stat_sensitivity: mpf | None = None) -> mpf:
    """Return the stated absolute error bound of ln p in u^2 (ADR-0017 B1; NUM-044).

    t.err carries every operation of the start term and the recurrence (ln, the integer
    multiplications, ln k! by the recurrence or ln Gamma, the additions), the subtraction of
    ln t_max, the exp of every kept term, the J - 1 additions of the sum, the final ln and the
    addition of ln t_max, and the remainder and dropped-mass bounds; stat_sensitivity adds the
    statistic's own error amplified by the tail (for chi^2, (x/2 + nu/2) eps_x). An engineering
    bound, as ADR-0008's are.
    """
    return t.err + (mpf(0) if stat_sensitivity is None else stat_sensitivity)


def chi2_sensitivity(nu: int, x: Fraction, eps_x_u2: mpf) -> mpf:
    """Return the amplified statistic error (x/2 + nu/2) eps_x of ADR-0017 B1, in u^2.

    eps_x_u2 is the statistic's relative error in u^2. |d ln Q / d ln x| and |d ln P / d ln x|
    are at most x/2 + nu/2 for the chi^2 tails with even nu (the generator checks it on its grid).
    12.2 supplies eps_x per family; 12.1 passes it only in the tests.
    """
    return (to_mp(x) / 2 + mpf(nu) / 2) * eps_x_u2


TAIL_FUNCS: dict[str, Callable[..., Tail]] = {
    "chi2-right": chi2_right,
    "chi2-left": chi2_left,
    "poisson-right": poisson_right,
    "poisson-left": poisson_left,
    "binomial-right": binomial_right,
    "binomial-left": binomial_left,
}


def perturbed_failures(cases: Sequence[tuple[str, tuple[object, ...]]]) -> list[str]:
    """M2: every case run with each operation moved by its full bound, error within the bound."""
    found = []
    with mp.workprec(REF_BITS):
        for name, args in cases:
            base = TAIL_FUNCS[name](*args)
            for pattern in PATTERNS:
                t = TAIL_FUNCS[name](*args, ops=Ops(pattern))
                # |t - base| <= |t - exact| + |base - exact| <= t.err + base's truncation and
                # dropped mass (base's arithmetic is exact at REF_BITS bits, so only those remain).
                err = abs(t.ln_p - base.ln_p) / u2()
                allowed = t.err + (base.remainder + base.dropped) / u2()
                if err > allowed:
                    found.append(
                        f"{name}{args} {pattern}: error {mpmath.nstr(err, 4)} u^2 above the "
                        f"stated {mpmath.nstr(allowed, 4)}"
                    )
    return found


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


#: Cases of the review of 760d1b3 where the earlier bound was understated (bound.py), run with
#: the grid through the perturbed arithmetic (M2).
BOUND_CASES: list[tuple[str, tuple[object, ...]]] = [
    ("binomial-right", (1 << 24, (9 << 24) // 10)),
    ("binomial-right", (1 << 24, (1 << 23) + 6 * 2048)),
    ("binomial-right", (1 << 30, (1 << 30) - 3)),
    ("chi2-left", (65536, Fraction(4))),
    ("chi2-left", (65536, Fraction(1, 1 << 20))),
    ("chi2-left", (8192, Fraction(2, 3))),
    ("poisson-right", (Fraction(1, 1 << 20), 5000)),
    ("poisson-right", (Fraction(1 << 17), 0)),
]


def perturb_cases() -> list[tuple[str, tuple[object, ...]]]:
    """Every TAIL_GRID case on both sides, then BOUND_CASES."""
    out: list[tuple[str, tuple[object, ...]]] = []
    for kind, par, stat in TAIL_GRID:
        for side in ("right", "left"):
            if kind == "chi2" and side == "left" and stat == 0:
                continue
            out.append((f"{kind}-{side}", (par, stat)))
    return out + BOUND_CASES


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
    if family.startswith("below"):
        cells = int(family[5:])
        draws = words  # one word per draw, rejections aside (Lemire rejects < 2^-62 of words)
        return Params(
            family, size_exp, {"s": cells, "draws": draws}, size, cells - 1, Fraction(draws, cells)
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


#: below(s) cell counts of the below form (odd, so nu = s - 1 is even).
BELOW_CELLS = (3, 1023)
#: Families per input form (ADR-0017 G1). f64 and double-double uniforms are read through their
#: 53- and 106-bit numerators packed LSB first, so they take every bit family; normal variates use
#: only the top 32 bits of the probability-integral transform and only the coarse families;
#: below(s) is judged by a chi^2 on its s cells.
FORM_FAMILIES: dict[str, tuple[str, ...]] = {
    "words": FAMILIES,
    "f64": FAMILIES,
    "dd": FAMILIES,
    "normal": ("monobit", "block", "serial3", "serial8", "gap", "collision"),
    "below": tuple(f"below{s}" for s in BELOW_CELLS),
}
#: The forms a run covers (CI and release alike); calibration runs all of them too.
FORMS = tuple(FORM_FAMILIES)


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
        if v["n"] > BIRTHDAY_SORT_CAP or v["d"] > 64 or lam_total > 1 << 17:
            out.append(f"{tag}: birthday parameters outside the caps")
        if Fraction(v["n"] ** 3, 4 << v["d"]) != v["lambda_run"]:
            out.append(f"{tag}: lambda per run != n^3 / (4 2^d)")
    if p.family == "collision" and v["runs"] < 1:
        out.append(f"{tag}: no collision sub-run fits")
    if p.family == "monobit" and v["n"] < 100:
        out.append(f"{tag}: n < 100")
    if p.family == "block" and v["M"] < 20:
        out.append(f"{tag}: block length below 20")
    if p.family == "walk" and (v["cells_H"] % 2 == 0 or v["cells_M"] % 2 == 0):
        out.append(f"{tag}: an even number of H or M cells (odd nu)")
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
    for fam in (*FAMILIES, *FORM_FAMILIES["below"]):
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
    per_form = ", ".join(f"{f} {judgements_per_size(f)}" for f in FORMS)
    lines.append(
        f"BATTERY-JUDGEMENTS per size: {per_form}; CI K = {judgements(CI_SIZE_EXPS, FORMS)}; "
        f"release K = {judgements(SIZE_EXPS, FORMS)} (raw words alone "
        f"{judgements(CI_SIZE_EXPS)} and {judgements(SIZE_EXPS)})"
    )
    return lines, found


def judgements_per_size(form: str = "words") -> int:
    """Return the judgements at one size for one input form: statistics x 2 sides."""
    return sum(2 * statistics(f) for f in FORM_FAMILIES[form])


def judgements(size_exps: Sequence[int], forms: Sequence[str] = ("words",)) -> int:
    """Return K of ADR-0017 D1 over the given sizes and input forms."""
    return sum(judgements_per_size(f) for f in forms) * len(size_exps)


def followup_index(form: str, family: str, statistic: int, size_exp: int, side: int) -> int:
    """Return the registered index i of Key::from_seed(FOLLOWUP_SEED, i) for one judgement.

    Judgements are ordered by size, then form (FORMS order), then family (FORM_FAMILIES order),
    statistic and side (0 right, 1 left); the indices run over 0 .. judgements(SIZE_EXPS, FORMS).
    """
    i = SIZE_EXPS.index(size_exp) * judgements((20,), FORMS)
    for f in FORMS[: FORMS.index(form)]:
        i += judgements_per_size(f)
    for fam in FORM_FAMILIES[form][: FORM_FAMILIES[form].index(family)]:
        i += 2 * statistics(fam)
    return i + 2 * statistic + side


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
    k_c = judgements(tuple(range(20, CAL_SIZE_EXP + 1)), FORMS)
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
